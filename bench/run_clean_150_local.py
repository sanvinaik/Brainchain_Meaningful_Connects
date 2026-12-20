import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer


DATA_DIR = Path("bench/data")
USERS_PATH = DATA_DIR / "clean_150_users.jsonl"
PROJECTS_PATH = DATA_DIR / "clean_150_projects.jsonl"
EMB_PATH = DATA_DIR / "clean_150_embeddings_local.npz"
PARAMS_PATH = DATA_DIR / "clean_150_local_params.json"
RESULTS_PATH = DATA_DIR / "clean_150_local_eval_results.json"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DIM = 384  # Native MiniLM-L6-v2 dimension; change to 64 if slicing for exact parity


def normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return x / norms


def bounded_cosine(mat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Maps cosine similarity from [-1, 1] to [0, 1] for unit vectors."""
    return np.clip((1.0 + (mat @ vec)) * 0.5, 0.0, 1.0)


def gaussian_sweet_spot(s_sim: np.ndarray, mu_s: float, sigma_s: float) -> np.ndarray:
    return np.exp(-((s_sim - mu_s) ** 2) / (2.0 * (sigma_s ** 2)))


def load_or_build_embeddings(users: list[dict[str, Any]], projects: list[dict[str, Any]]) -> dict[str, Any]:
    if EMB_PATH.exists():
        print(f"[cache] Loading existing local embeddings from {EMB_PATH}")
        data = np.load(EMB_PATH, allow_pickle=True)
        return {
            "user_ids": list(data["user_ids"]),
            "e_domains": data["e_domains"],
            "e_skills": data["e_skills"],
            "v_self": data["v_self"],
            "project_ids": list(data["project_ids"]),
            "e_proj": data["e_proj"],
        }

    print(f"[embed] Loading local model: {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)

    user_ids = [u["user_id"] for u in users]
    domain_texts = [u.get("domain_text") or "software engineering" for u in users]
    skill_texts = [u.get("skills_text") or "Python" for u in users]
    project_ids = [p["project_id"] for p in projects]
    proj_texts = [p.get("sanitized_desc") or "hackathon project" for p in projects]

    def encode(texts: list[str]) -> np.ndarray:
        vecs = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)
        vecs = np.asarray(vecs, dtype=np.float32)
        if DIM < vecs.shape[1]:
            vecs = normalize_rows(vecs[:, :DIM])
        return vecs

    print(f"[embed] Encoding {len(users)} user domains ({DIM}D)...")
    e_domains = encode(domain_texts)
    print(f"[embed] Encoding {len(users)} user skills ({DIM}D)...")
    e_skills = encode(skill_texts)
    v_self = normalize_rows(np.concatenate([e_domains, e_skills], axis=1))

    print(f"[embed] Encoding {len(projects)} project descriptions ({DIM}D)...")
    e_proj = encode(proj_texts)

    np.savez_compressed(
        EMB_PATH,
        user_ids=np.array(user_ids, dtype=object),
        e_domains=e_domains,
        e_skills=e_skills,
        v_self=v_self,
        project_ids=np.array(project_ids, dtype=object),
        e_proj=e_proj,
    )
    print(f"[cache] Saved local embeddings to {EMB_PATH}")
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


def bootstrap_ci(vals: list[float], n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    arr = np.array(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = [float(np.mean(rng.choice(arr, size=len(arr), replace=True))) for _ in range(n_boot)]
    return round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)


def mmr_order(rel_scores: np.ndarray, v_self: np.ndarray, anchor_idx: int, top_k: int = 20, lam: float = 0.65) -> list[int]:
    """Maximal Marginal Relevance reranker balancing relevance and diversity."""
    pool = [i for i in np.argsort(-rel_scores) if i != anchor_idx][:100]
    selected: list[int] = []
    while pool and len(selected) < top_k:
        best_i = -1
        best_val = -1e9
        for cand in pool:
            div_pen = max((float(v_self[cand] @ v_self[s]) for s in selected), default=0.0)
            val = lam * float(rel_scores[cand]) - (1.0 - lam) * div_pen
            if val > best_val:
                best_val = val
                best_i = cand
        selected.append(best_i)
        pool.remove(best_i)
    selected.extend(pool)
    return selected


def score_method(
    method: str,
    ai: int,
    pi: int,
    e_domains: np.ndarray,
    e_skills: np.ndarray,
    v_self: np.ndarray,
    e_proj: np.ndarray,
    tfidf_mat: np.ndarray,
    params: dict[str, float],
    rng: np.random.Generator,
) -> np.ndarray:
    d_sim = bounded_cosine(e_domains, e_domains[ai])
    s_sim = bounded_cosine(e_skills, e_skills[ai])
    t_fit = bounded_cosine(e_skills, e_proj[pi])

    if method == "random":
        return rng.random(len(v_self), dtype=np.float32)
    if method == "tfidf_skills":
        return (tfidf_mat @ tfidf_mat[ai].T).toarray().ravel()
    if method in ("dense_cosine", "mmr"):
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
    tfidf_mat: np.ndarray,
    params: dict[str, float],
) -> dict[str, Any]:
    r5s, r10s, mrrs, ndcgs, latencies = [], [], [], [], []
    pass_count = 0
    total_pairs = 0
    zero_result_queries = 0
    tau_star = params["tau_star"]
    rng = np.random.default_rng(42)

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
        scores = score_method(method, ai, pi, e_domains, e_skills, v_self, e_proj, tfidf_mat, params, rng)
        if method == "mmr":
            order = mmr_order(scores, v_self, ai, top_k=20, lam=0.65)
            ranked_ids = [user_ids[i] for i in order]
        else:
            order = np.argsort(-scores)
            ranked_ids = [user_ids[i] for i in order if user_ids[i] != anchor]
        latencies.append((time.perf_counter() - t0) * 1000.0)

        m = compute_metrics(ranked_ids, true_ids)
        r5s.append(m["r5"])
        r10s.append(m["r10"])
        mrrs.append(m["mrr"])
        ndcgs.append(m["ndcg10"])

        if method == "brainchain_sweet_spot":
            cand_scores = [float(scores[i]) for i in order if user_ids[i] != anchor]
            passed = sum(1 for s in cand_scores if s >= tau_star)
            pass_count += passed
            total_pairs += len(cand_scores)
            if passed == 0:
                zero_result_queries += 1

    ndcg_lo, ndcg_hi = bootstrap_ci(ndcgs)
    res: dict[str, Any] = {
        "num_queries": len(r5s),
        "recall@5": round(float(np.mean(r5s)) * 100, 2),
        "recall@10": round(float(np.mean(r10s)) * 100, 2),
        "mrr": round(float(np.mean(mrrs)), 4),
        "ndcg@10": round(float(np.mean(ndcgs)), 4),
        "ndcg@10_ci95": [ndcg_lo, ndcg_hi],
        "p50_ms": round(float(np.percentile(latencies, 50)), 2),
        "p95_ms": round(float(np.percentile(latencies, 95)), 2),
    }
    if method == "brainchain_sweet_spot" and total_pairs > 0:
        res["tier3_pass_rate_pct"] = round(pass_count / total_pairs * 100, 2)
        res["zero_result_rate_pct"] = round(zero_result_queries / len(r5s) * 100, 2)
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
    tfidf_mat: np.ndarray,
) -> dict[str, float]:
    best_ndcg = -1.0
    best_params = {"mu_s": 0.80, "sigma_s": 0.25, "gamma_target_fit_weight": 0.35, "tau_star": 0.72}
    rng = np.random.default_rng(42)

    for mu_s in (0.70, 0.80, 0.85, 0.90):
        for sigma_s in (0.15, 0.25, 0.40):
            for gamma in (0.10, 0.20, 0.35, 0.50):
                cand = {"mu_s": mu_s, "sigma_s": sigma_s, "gamma_target_fit_weight": gamma, "tau_star": 0.72}
                metrics = evaluate_split(
                    "brainchain_sweet_spot", train_projects, uid_to_idx, pid_to_idx,
                    user_ids, e_domains, e_skills, v_self, e_proj, tfidf_mat, cand,
                )
                if metrics["ndcg@10"] > best_ndcg:
                    best_ndcg = metrics["ndcg@10"]
                    best_params = cand

    all_train_scores = []
    for proj in train_projects:
        if proj["anchor_user_id"] not in uid_to_idx:
            continue
        ai = uid_to_idx[proj["anchor_user_id"]]
        pi = pid_to_idx[proj["project_id"]]
        sc = score_method("brainchain_sweet_spot", ai, pi, e_domains, e_skills, v_self, e_proj, tfidf_mat, best_params, rng)
        for i, uid in enumerate(user_ids):
            if uid != proj["anchor_user_id"]:
                all_train_scores.append(float(sc[i]))
    best_params["tau_star"] = round(float(np.percentile(all_train_scores, 85)), 3)
    return best_params


def benchmark_scale_latency(params: dict[str, float]) -> None:
    print("\n=== TIER 1 + TIER 2 CPU LATENCY AT SCALE (EXCL. QUERY EMBEDDING) ===")
    rng = np.random.default_rng(0)
    for n in (569, 10_000, 100_000):
        ed = normalize_rows(rng.standard_normal((n, DIM)).astype(np.float32))
        es = normalize_rows(rng.standard_normal((n, DIM)).astype(np.float32))
        qd, qs, qp = ed[0], es[0], es[1]
        times = []
        for _ in range(10):
            t0 = time.perf_counter()
            d_sim = bounded_cosine(ed, qd)
            s_sim = bounded_cosine(es, qs)
            t_fit = bounded_cosine(es, qp)
            v_sweet = gaussian_sweet_spot(s_sim, params["mu_s"], params["sigma_s"])
            w_core = np.sqrt(np.clip(d_sim * v_sweet, 0.0, 1.0))
            _ = (1.0 - params["gamma_target_fit_weight"]) * w_core + params["gamma_target_fit_weight"] * t_fit
            times.append((time.perf_counter() - t0) * 1000.0)
        print(f"  N={n:>7,d} | P50={np.percentile(times, 50):6.2f} ms | P95={np.percentile(times, 95):6.2f} ms")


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

    # Build TF-IDF matrix over raw skill tags
    skill_docs = [" ".join(u.get("raw_skill_tags") or []) or "none" for u in users]
    tfidf_mat = TfidfVectorizer().fit_transform(skill_docs)

    train_projs = [p for p in projects if p.get("split") == "train"]
    test_projs = [p for p in projects if p.get("split") == "test"]
    print(f"\n[split] train={len(train_projs)} | test={len(test_projs)} | users={len(user_ids)}")

    params = fit_on_train(train_projs, uid_to_idx, pid_to_idx, user_ids, e_domains, e_skills, v_self, e_proj, tfidf_mat)
    PARAMS_PATH.write_text(json.dumps(params, indent=2), encoding="utf-8")
    print(f"[fit] Best train params saved to {PARAMS_PATH}: {params}")

    methods = [
        "random",
        "tfidf_skills",
        "dense_cosine",
        "mmr",
        "teamup_diversity",
        "confit_unfactored",
        "recon_reciprocal",
        "brainchain_linear",
        "brainchain_sweet_spot",
    ]
    results: dict[str, Any] = {}
    print("\n=== CLEAN 150-TEAM BENCHMARK (LOCAL MiniLM-L6-v2, 45 TEST TEAMS, 569 USERS) ===")
    print(f"{'Method':23s} {'R@5%':>7s} {'R@10%':>7s} {'MRR':>7s} {'nDCG@10':>8s} {'95% CI (nDCG)':>18s} {'P50ms':>7s}")
    for m in methods:
        res = evaluate_split(m, test_projs, uid_to_idx, pid_to_idx, user_ids, e_domains, e_skills, v_self, e_proj, tfidf_mat, params)
        results[m] = res
        ci_str = f"[{res['ndcg@10_ci95'][0]:.3f}, {res['ndcg@10_ci95'][1]:.3f}]"
        print(
            f"{m:23s} {res['recall@5']:6.2f}% {res['recall@10']:6.2f}% "
            f"{res['mrr']:7.4f} {res['ndcg@10']:8.4f} {ci_str:>18s} {res['p50_ms']:7.2f}"
        )
        if m == "brainchain_sweet_spot":
            print(f"   -> Tier-3 pass rate: {res.get('tier3_pass_rate_pct', 0):.2f}% | Zero-result queries: {res.get('zero_result_rate_pct', 0):.2f}%")

    benchmark_scale_latency(params)
    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[done] Results saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()