import json
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
from google import genai
from google.genai import types


DATA_DIR = Path("bench/data")
USERS_PATH = DATA_DIR / "clean_150_users.jsonl"
PROJECTS_PATH = DATA_DIR / "clean_150_projects.jsonl"
EMB_PATH = DATA_DIR / "clean_150_embeddings.npz"
PARAMS_PATH = DATA_DIR / "clean_150_fitted_params.json"
RESULTS_PATH = DATA_DIR / "clean_150_eval_results.json"

DIM = 64
BATCH_SIZE = 80  # <= 80 items/min safely under the 100 RPM Free Tier cap


def normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return x / norms


def bounded_cosine(mat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Maps cosine similarity from [-1, 1] to [0, 1] for unit vectors."""
    return np.clip((1.0 + (mat @ vec)) * 0.5, 0.0, 1.0)


def gaussian_sweet_spot(s_sim: np.ndarray, mu_s: float, sigma_s: float) -> np.ndarray:
    return np.exp(-((s_sim - mu_s) ** 2) / (2.0 * (sigma_s ** 2)))


def embed_texts(client: genai.Client, texts: list[str], dim: int = DIM) -> np.ndarray:
    all_vecs: list[list[float]] = []
    total = len(texts)
    for i in range(0, total, BATCH_SIZE):
        chunk = [t if t.strip() else "software engineering" for t in texts[i : i + BATCH_SIZE]]
        for attempt in range(4):
            try:
                resp = client.models.embed_content(
                    model="gemini-embedding-001",
                    contents=chunk,
                    config=types.EmbedContentConfig(output_dimensionality=dim),
                )
                for e in resp.embeddings:
                    all_vecs.append(e.values)
                print(f"  -> Embedded {len(all_vecs)}/{total}")
                break
            except Exception as exc:
                msg = str(exc)
                m = re.search(r"retry in (\d+(?:\.\d+)?)s", msg)
                wait = float(m.group(1)) + 5.0 if ("429" in msg and m) else 65.0
                print(f"[embed retry {attempt+1}] sleeping {wait:.1f}s ({type(exc).__name__}): {exc}")
                time.sleep(wait)
        else:
            raise RuntimeError(f"Failed at index {i}")

        # Full 62s cooldown guarantees the rolling 60s Free Tier window is completely clear
        if i + BATCH_SIZE < total:
            print("  [cooldown] Waiting 62s for Free Tier RPM window to reset...")
            time.sleep(62.0)

    return normalize_rows(np.array(all_vecs, dtype=np.float32))


def load_or_build_embeddings(users: list[dict[str, Any]], projects: list[dict[str, Any]]) -> dict[str, Any]:
    if EMB_PATH.exists():
        print(f"[cache] Loading existing embeddings from {EMB_PATH}")
        data = np.load(EMB_PATH, allow_pickle=True)
        return {
            "user_ids": list(data["user_ids"]),
            "e_domains": data["e_domains"],
            "e_skills": data["e_skills"],
            "v_self": data["v_self"],
            "project_ids": list(data["project_ids"]),
            "e_proj": data["e_proj"],
        }

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in environment.")
    client = genai.Client(api_key=api_key)

    user_ids = [u["user_id"] for u in users]
    domain_texts = [u.get("domain_text", "software engineering") for u in users]
    skill_texts = [u.get("skills_text", "Python") for u in users]
    project_ids = [p["project_id"] for p in projects]
    proj_texts = [p.get("sanitized_desc", "hackathon project") for p in projects]

    print(f"[embed] Embedding {len(users)} user domains ({DIM}D)...")
    e_domains = embed_texts(client, domain_texts, DIM)
    print(f"[embed] Embedding {len(users)} user skills ({DIM}D)...")
    e_skills = embed_texts(client, skill_texts, DIM)
    v_self = normalize_rows(np.concatenate([e_domains, e_skills], axis=1))

    print(f"[embed] Embedding {len(projects)} project descriptions ({DIM}D)...")
    e_proj = embed_texts(client, proj_texts, DIM)

    np.savez_compressed(
        EMB_PATH,
        user_ids=np.array(user_ids, dtype=object),
        e_domains=e_domains,
        e_skills=e_skills,
        v_self=v_self,
        project_ids=np.array(project_ids, dtype=object),
        e_proj=e_proj,
    )
    print(f"[cache] Saved embeddings to {EMB_PATH}")
    return {
        "user_ids": user_ids,
        "e_domains": e_domains,
        "e_skills": e_skills,
        "v_self": v_self,
        "project_ids": project_ids,
        "e_proj": e_proj,
    }


def compute_metrics(ranked_ids: list[str], true_ids: set[str]) -> dict[str, float]:
    r5 = len(set(ranked_ids[:5]) & true_ids) / len(true_ids)
    r10 = len(set(ranked_ids[:10]) & true_ids) / len(true_ids)

    mrr = 0.0
    for rank, uid in enumerate(ranked_ids, start=1):
        if uid in true_ids:
            mrr = 1.0 / rank
            break

    dcg = 0.0
    for rank, uid in enumerate(ranked_ids[:10], start=1):
        if uid in true_ids:
            dcg += 1.0 / np.log2(rank + 1)
    ideal_hits = min(len(true_ids), 10)
    idcg = sum(1.0 / np.log2(r + 1) for r in range(1, ideal_hits + 1))
    ndcg10 = dcg / idcg if idcg > 0 else 0.0

    return {"r5": r5, "r10": r10, "mrr": mrr, "ndcg10": ndcg10}


def score_method(
    method: str,
    ai: int,
    pi: int,
    e_domains: np.ndarray,
    e_skills: np.ndarray,
    v_self: np.ndarray,
    e_proj: np.ndarray,
    params: dict[str, float],
) -> np.ndarray:
    d_sim = bounded_cosine(e_domains, e_domains[ai])
    s_sim = bounded_cosine(e_skills, e_skills[ai])
    t_fit = bounded_cosine(e_skills, e_proj[pi])

    if method == "dense_cosine":
        return v_self @ v_self[ai]
    if method == "teamup_diversity":
        base = bounded_cosine(v_self, v_self[ai])
        return base - 0.35 * s_sim
    if method == "confit_unfactored":
        q = normalize_rows(np.concatenate([e_domains[ai : ai + 1], e_proj[pi : pi + 1]], axis=1))[0]
        return v_self @ q
    if method == "recon_reciprocal":
        ab = bounded_cosine(e_domains, e_proj[pi])
        ba = bounded_cosine(e_skills, e_domains[ai])
        denom = ab + ba
        return np.where(denom > 0, (2.0 * ab * ba) / denom, 0.0)
    if method == "brainchain_linear":
        w_core = np.sqrt(np.clip(d_sim * (1.0 - s_sim), 0.0, 1.0))
        gamma = params["gamma_target_fit_weight"]
        return (1.0 - gamma) * w_core + gamma * t_fit
    if method == "brainchain_sweet_spot":
        v_sweet = gaussian_sweet_spot(s_sim, params["mu_s"], params["sigma_s"])
        w_core = np.sqrt(np.clip(d_sim * v_sweet, 0.0, 1.0))
        gamma = params["gamma_target_fit_weight"]
        return (1.0 - gamma) * w_core + gamma * t_fit
    raise ValueError(f"Unknown method: {method}")


def evaluate_split(
    method: str,
    projects: list[dict[str, Any]],
    uid_to_idx: dict[str, int],
    pid_to_idx: dict[str, int],
    user_ids: list[str],
    e_domains: np.ndarray,
    e_skills: np.ndarray,
    v_self: np.ndarray,
    e_proj: np.ndarray,
    params: dict[str, float],
) -> dict[str, Any]:
    r5s, r10s, mrrs, ndcgs, latencies = [], [], [], [], []
    pass_count = 0
    total_pairs = 0
    tau_star = params["tau_star"]

    for proj in projects:
        anchor = proj["anchor_user_id"]
        if anchor not in uid_to_idx:
            continue
        true_ids = {t for t in proj["teammate_user_ids"] if t in uid_to_idx and t != anchor}
        if not true_ids:
            continue

        ai = uid_to_idx[anchor]
        pi = pid_to_idx[proj["project_id"]]

        t0 = time.perf_counter()
        scores = score_method(method, ai, pi, e_domains, e_skills, v_self, e_proj, params)
        order = np.argsort(-scores)
        latencies.append((time.perf_counter() - t0) * 1000.0)

        ranked_ids = [user_ids[i] for i in order if user_ids[i] != anchor]
        m = compute_metrics(ranked_ids, true_ids)
        r5s.append(m["r5"])
        r10s.append(m["r10"])
        mrrs.append(m["mrr"])
        ndcgs.append(m["ndcg10"])

        if method == "brainchain_sweet_spot":
            cand_scores = [scores[i] for i in order if user_ids[i] != anchor]
            pass_count += sum(1 for s in cand_scores if s >= tau_star)
            total_pairs += len(cand_scores)

    res = {
        "num_queries": len(r5s),
        "recall@5": round(float(np.mean(r5s)) * 100, 2),
        "recall@10": round(float(np.mean(r10s)) * 100, 2),
        "mrr": round(float(np.mean(mrrs)), 4),
        "ndcg@10": round(float(np.mean(ndcgs)), 4),
        "p50_ms": round(float(np.percentile(latencies, 50)), 2),
        "p95_ms": round(float(np.percentile(latencies, 95)), 2),
    }
    if method == "brainchain_sweet_spot" and total_pairs > 0:
        res["tier3_pass_rate_pct"] = round(pass_count / total_pairs * 100, 2)
    return res


def fit_on_train(
    train_projects: list[dict[str, Any]],
    uid_to_idx: dict[str, int],
    pid_to_idx: dict[str, int],
    user_ids: list[str],
    e_domains: np.ndarray,
    e_skills: np.ndarray,
    v_self: np.ndarray,
    e_proj: np.ndarray,
) -> dict[str, float]:
    best_ndcg = -1.0
    best_params = {"mu_s": 0.70, "sigma_s": 0.25, "gamma_target_fit_weight": 0.35, "tau_star": 0.72}

    for mu_s in (0.60, 0.70, 0.80):
        for sigma_s in (0.20, 0.30, 0.40):
            for gamma in (0.20, 0.35, 0.50):
                cand = {"mu_s": mu_s, "sigma_s": sigma_s, "gamma_target_fit_weight": gamma, "tau_star": 0.72}
                metrics = evaluate_split(
                    "brainchain_sweet_spot", train_projects, uid_to_idx, pid_to_idx,
                    user_ids, e_domains, e_skills, v_self, e_proj, cand,
                )
                if metrics["ndcg@10"] > best_ndcg:
                    best_ndcg = metrics["ndcg@10"]
                    best_params = cand

    # Calibrate tau_star on train to land near ~10-20% Tier-3 pass rate
    all_train_scores = []
    for proj in train_projects:
        if proj["anchor_user_id"] not in uid_to_idx:
            continue
        ai = uid_to_idx[proj["anchor_user_id"]]
        pi = pid_to_idx[proj["project_id"]]
        sc = score_method("brainchain_sweet_spot", ai, pi, e_domains, e_skills, v_self, e_proj, best_params)
        for i, uid in enumerate(user_ids):
            if uid != proj["anchor_user_id"]:
                all_train_scores.append(float(sc[i]))
    best_params["tau_star"] = round(float(np.percentile(all_train_scores, 85)), 3)
    return best_params


def main() -> None:
    users = [json.loads(l) for l in USERS_PATH.open(encoding="utf-8") if l.strip()]
    projects = [json.loads(l) for l in PROJECTS_PATH.open(encoding="utf-8") if l.strip()]

    emb = load_or_build_embeddings(users, projects)
    user_ids = emb["user_ids"]
    e_domains = emb["e_domains"]
    e_skills = emb["e_skills"]
    v_self = emb["v_self"]
    e_proj = emb["e_proj"]
    uid_to_idx = {u: i for i, u in enumerate(user_ids)}
    pid_to_idx = {p: i for i, p in enumerate(emb["project_ids"])}

    train_projs = [p for p in projects if p.get("split") == "train"]
    test_projs = [p for p in projects if p.get("split") == "test"]
    print(f"\n[split] train={len(train_projs)} | test={len(test_projs)} | users={len(user_ids)}")

    params = fit_on_train(train_projs, uid_to_idx, pid_to_idx, user_ids, e_domains, e_skills, v_self, e_proj)
    PARAMS_PATH.write_text(json.dumps(params, indent=2), encoding="utf-8")
    print(f"[fit] Best train params saved to {PARAMS_PATH}: {params}")

    methods = [
        "dense_cosine",
        "teamup_diversity",
        "confit_unfactored",
        "recon_reciprocal",
        "brainchain_linear",
        "brainchain_sweet_spot",
    ]
    results: dict[str, Any] = {}
    print("\n=== CLEAN 150-TEAM BENCHMARK RESULTS (45 HELD-OUT TEST TEAMS, 569 USERS) ===")
    print(f"{'Method':24s} {'R@5%':>7s} {'R@10%':>7s} {'MRR':>7s} {'nDCG@10':>8s} {'P50ms':>7s} {'P95ms':>7s} {'Pass%':>7s}")
    for m in methods:
        res = evaluate_split(m, test_projs, uid_to_idx, pid_to_idx, user_ids, e_domains, e_skills, v_self, e_proj, params)
        results[m] = res
        pass_str = f"{res.get('tier3_pass_rate_pct', 0.0):6.1f}%" if "tier3_pass_rate_pct" in res else "     -"
        print(
            f"{m:24s} {res['recall@5']:6.2f}% {res['recall@10']:6.2f}% "
            f"{res['mrr']:7.4f} {res['ndcg@10']:8.4f} {res['p50_ms']:7.2f} {res['p95_ms']:7.2f} {pass_str}"
        )

    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[done] Results saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
