import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


DATA_DIR = Path("bench/data")
USERS_PATH = DATA_DIR / "clean_150_users.jsonl"
PROJECTS_PATH = DATA_DIR / "clean_150_projects.jsonl"
EMB_PATH = DATA_DIR / "clean_150_embeddings_local.npz"
PARAMS_PATH = DATA_DIR / "clean_150_local_params.json"
OUT_PATH = DATA_DIR / "full_evaluator_suite_results.json"


def normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(norms == 0, 1.0, norms)


def bounded_cosine(mat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    return np.clip((1.0 + (mat @ vec)) * 0.5, 0.0, 1.0)


def gaussian_sweet_spot(s_sim: np.ndarray, mu_s: float, sigma_s: float) -> np.ndarray:
    return np.exp(-((s_sim - mu_s) ** 2) / (2.0 * (sigma_s ** 2)))


def compute_ndcg10_r10(ranked_ids: list[str], true_ids: set[str]) -> tuple[float, float]:
    r10 = len(set(ranked_ids[:10]) & true_ids) / len(true_ids)
    dcg = sum(1.0 / np.log2(r + 1) for r, uid in enumerate(ranked_ids[:10], start=1) if uid in true_ids)
    ideal_hits = min(len(true_ids), 10)
    idcg = sum(1.0 / np.log2(r + 1) for r in range(1, ideal_hits + 1))
    return r10, (dcg / idcg if idcg > 0 else 0.0)


def score_method(
    method: str,
    ai: int,
    pi: int,
    e_domains: np.ndarray,
    e_skills: np.ndarray,
    v_self: np.ndarray,
    e_proj: np.ndarray,
    tfidf_mat: Any,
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
    if method == "dense_cosine":
        return v_self @ v_self[ai]
    if method == "teamup_diversity":
        return bounded_cosine(v_self, v_self[ai]) - 0.35 * s_sim
    if method == "brainchain_linear":
        w_core = np.sqrt(np.clip(d_sim * (1.0 - s_sim), 0.0, 1.0))
        g = params["gamma_target_fit_weight"]
        return (1.0 - g) * w_core + g * t_fit
    if method == "brainchain_sweet_spot":
        v_sweet = gaussian_sweet_spot(s_sim, params["mu_s"], params["sigma_s"])
        w_core = np.sqrt(np.clip(d_sim * v_sweet, 0.0, 1.0))
        g = params["gamma_target_fit_weight"]
        return (1.0 - g) * w_core + g * t_fit
    raise ValueError(f"Unknown method: {method}")


def eval_anchor_mode(
    mode: str,
    methods: list[str],
    test_projs: list[dict[str, Any]],
    uid_to_idx: dict[str, int],
    pid_to_idx: dict[str, int],
    user_ids: list[str],
    e_domains: np.ndarray,
    e_skills: np.ndarray,
    v_self: np.ndarray,
    e_proj: np.ndarray,
    tfidf_mat: Any,
    params: dict[str, float],
) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(123)
    out: dict[str, dict[str, float]] = {}

    for m in methods:
        r10s, ndcgs = [], []
        for p in test_projs:
            members = [u for u in ([p["anchor_user_id"]] + p["teammate_user_ids"]) if u in uid_to_idx]
            members = list(dict.fromkeys(members))
            if len(members) < 2:
                continue

            if mode == "default_anchor":
                anchors = [members[0]]
            elif mode == "last_member_proxy":
                anchors = [members[-1]]
            elif mode == "random_member":
                anchors = [members[int(rng.integers(0, len(members)))]]
            elif mode == "all_members_avg":
                anchors = members
            else:
                raise ValueError(mode)

            pi = pid_to_idx[p["project_id"]]
            for anchor in anchors:
                true_ids = {u for u in members if u != anchor}
                ai = uid_to_idx[anchor]
                scores = score_method(m, ai, pi, e_domains, e_skills, v_self, e_proj, tfidf_mat, params, rng)
                order = np.argsort(-scores)
                ranked_ids = [user_ids[i] for i in order if user_ids[i] != anchor]
                r10, ndcg = compute_ndcg10_r10(ranked_ids, true_ids)
                r10s.append(r10)
                ndcgs.append(ndcg)

        out[m] = {
            "n_queries": len(ndcgs),
            "r10_pct": round(float(np.mean(r10s)) * 100, 2),
            "ndcg10": round(float(np.mean(ndcgs)), 4),
        }
    return out


def threshold_sweep(
    train_projs: list[dict[str, Any]],
    test_projs: list[dict[str, Any]],
    uid_to_idx: dict[str, int],
    pid_to_idx: dict[str, int],
    user_ids: list[str],
    e_domains: np.ndarray,
    e_skills: np.ndarray,
    v_self: np.ndarray,
    e_proj: np.ndarray,
    tfidf_mat: Any,
    params: dict[str, float],
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(42)
    train_scores = []
    for p in train_projs:
        a = p["anchor_user_id"]
        if a not in uid_to_idx:
            continue
        sc = score_method("brainchain_sweet_spot", uid_to_idx[a], pid_to_idx[p["project_id"]],
                          e_domains, e_skills, v_self, e_proj, tfidf_mat, params, rng)
        for i, uid in enumerate(user_ids):
            if uid != a:
                train_scores.append(float(sc[i]))

    rows = []
    for pct in (70, 75, 80, 85, 90, 95):
        tau = float(np.percentile(train_scores, pct))
        passed_pairs, total_pairs, zero_q, total_q, r10_after = 0, 0, 0, 0, []
        for p in test_projs:
            a = p["anchor_user_id"]
            if a not in uid_to_idx:
                continue
            true_ids = {t for t in p["teammate_user_ids"] if t in uid_to_idx and t != a}
            if not true_ids:
                continue
            sc = score_method("brainchain_sweet_spot", uid_to_idx[a], pid_to_idx[p["project_id"]],
                              e_domains, e_skills, v_self, e_proj, tfidf_mat, params, rng)
            order = [i for i in np.argsort(-sc) if user_ids[i] != a]
            passing = [user_ids[i] for i in order if float(sc[i]) >= tau]
            passed_pairs += len(passing)
            total_pairs += len(order)
            total_q += 1
            if not passing:
                zero_q += 1
            r10_after.append(len(set(passing[:10]) & true_ids) / len(true_ids))
        rows.append({
            "train_pct": pct,
            "tau_star": round(tau, 3),
            "tier3_pass_rate_pct": round(passed_pairs / max(total_pairs, 1) * 100, 2),
            "zero_result_rate_pct": round(zero_q / max(total_q, 1) * 100, 2),
            "gated_r10_pct": round(float(np.mean(r10_after)) * 100, 2),
        })
    return rows


def hardened_synthetic_ablation() -> list[dict[str, Any]]:
    """Non-oracle synthetic stress test: noisy e_proj + mismatched mu_s (+0.10 off)."""
    rng = np.random.default_rng(7)
    n_users, n_teams, dim, n_domains = 1000, 200, 64, 10
    results = []

    for label, target_s, mu_used in [
        ("Complementary (target=0.45, mismatched mu=0.55)", 0.45, 0.55),
        ("Moderate (target=0.60, mismatched mu=0.50)", 0.60, 0.50),
        ("Homophilic (target=0.80, mismatched mu=0.70)", 0.80, 0.70),
    ]:
        dc = normalize_rows(rng.standard_normal((n_domains, dim)).astype(np.float32))
        sc = normalize_rows(rng.standard_normal((n_domains, dim)).astype(np.float32))
        ed = np.zeros((n_users, dim), dtype=np.float32)
        es = np.zeros((n_users, dim), dtype=np.float32)
        ep = np.zeros((n_teams, dim), dtype=np.float32)

        for i in range(n_users):
            d_id = i % n_domains
            ed[i] = dc[d_id] + 0.25 * rng.standard_normal(dim)
            es[i] = sc[d_id] + 0.25 * rng.standard_normal(dim)

        raw_cos = np.clip(2.0 * target_s - 1.0, -0.95, 0.95)
        pairs = []
        for t in range(n_teams):
            a, b, d_id = 2 * t, 2 * t + 1, t % n_domains
            ed[a] = dc[d_id] + 0.15 * rng.standard_normal(dim)
            ed[b] = dc[d_id] + 0.15 * rng.standard_normal(dim)
            sa = normalize_rows((sc[d_id] + 0.15 * rng.standard_normal(dim))[None, :])[0]
            ortho = rng.standard_normal(dim).astype(np.float32)
            ortho -= np.dot(ortho, sa) * sa
            ortho /= np.linalg.norm(ortho)
            sb = raw_cos * sa + np.sqrt(1.0 - raw_cos ** 2) * ortho
            es[a], es[b] = sa, sb
            # Heavily noisy LLM-1 proxy
            ep[t] = normalize_rows((sb + 0.45 * rng.standard_normal(dim))[None, :])[0]
            pairs.append((a, b))

        ed, es = normalize_rows(ed), normalize_rows(es)
        vs = normalize_rows(np.concatenate([ed, es], axis=1))
        row: dict[str, Any] = {"scenario": label}
        for m in ("dense_cosine", "teamup_diversity", "brainchain_linear", "brainchain_sweet_spot"):
            ndcgs = []
            for ti, (a, b) in enumerate(pairs):
                d_sim = bounded_cosine(ed, ed[a])
                s_sim = bounded_cosine(es, es[a])
                t_fit = bounded_cosine(es, ep[ti])
                if m == "dense_cosine":
                    s = vs @ vs[a]
                elif m == "teamup_diversity":
                    s = bounded_cosine(vs, vs[a]) - 0.35 * s_sim
                elif m == "brainchain_linear":
                    s = 0.65 * np.sqrt(np.clip(d_sim * (1.0 - s_sim), 0.0, 1.0)) + 0.35 * t_fit
                else:
                    v_sw = gaussian_sweet_spot(s_sim, mu_used, 0.18)
                    s = 0.65 * np.sqrt(np.clip(d_sim * v_sw, 0.0, 1.0)) + 0.35 * t_fit
                order = [int(i) for i in np.argsort(-s) if i != a]
                ndcgs.append(1.0 / np.log2(order.index(b) + 2) if b in order[:10] else 0.0)
            row[m] = round(float(np.mean(ndcgs)), 4)
        results.append(row)
    return results


def main() -> None:
    users = [json.loads(l) for l in USERS_PATH.open(encoding="utf-8") if l.strip()]
    projects = [json.loads(l) for l in PROJECTS_PATH.open(encoding="utf-8") if l.strip()]
    params = json.loads(PARAMS_PATH.read_text(encoding="utf-8"))
    emb = np.load(EMB_PATH, allow_pickle=True)

    user_ids = list(emb["user_ids"])
    e_domains, e_skills, v_self, e_proj = emb["e_domains"], emb["e_skills"], emb["v_self"], emb["e_proj"]
    uid_to_idx = {u: i for i, u in enumerate(user_ids)}
    pid_to_idx = {p: i for i, p in enumerate(emb["project_ids"])}
    tfidf_mat = TfidfVectorizer().fit_transform([" ".join(u.get("raw_skill_tags") or []) or "none" for u in users])

    train_projs = [p for p in projects if p.get("split") == "train"]
    test_projs = [p for p in projects if p.get("split") == "test"]
    methods = ["random", "tfidf_skills", "dense_cosine", "teamup_diversity", "brainchain_linear", "brainchain_sweet_spot"]

    print("\n=== 1. ANCHOR-PROXY ROBUSTNESS CHECK (45 TEST TEAMS, nDCG@10) ===")
    anchor_res = {}
    for mode in ("default_anchor", "last_member_proxy", "random_member", "all_members_avg"):
        anchor_res[mode] = eval_anchor_mode(
            mode, methods, test_projs, uid_to_idx, pid_to_idx, user_ids, e_domains, e_skills, v_self, e_proj, tfidf_mat, params
        )
        print(f"  [{mode}] (n={anchor_res[mode]['dense_cosine']['n_queries']})")
        for m in methods:
            r = anchor_res[mode][m]
            print(f"    {m:22s}: nDCG@10={r['ndcg10']:.4f} | R@10={r['r10_pct']:5.2f}%")

    print("\n=== 2. TIER-2 THRESHOLD (tau*) SENSITIVITY SWEEP (45 TEST TEAMS) ===")
    print(f"  {'Calib%':>6s} {'tau*':>7s} {'Pass%':>8s} {'ZeroQ%':>8s} {'Gated R@10%':>12s}")
    sweep = threshold_sweep(train_projs, test_projs, uid_to_idx, pid_to_idx, user_ids, e_domains, e_skills, v_self, e_proj, tfidf_mat, params)
    for row in sweep:
        print(f"  {row['train_pct']:6d} {row['tau_star']:7.3f} {row['tier3_pass_rate_pct']:7.2f}% {row['zero_result_rate_pct']:7.2f}% {row['gated_r10_pct']:11.2f}%")

    print("\n=== 3. HARDENED SYNTHETIC ABLATION (NOISY e_proj + MISMATCHED mu_s, nDCG@10) ===")
    synth = hardened_synthetic_ablation()
    for row in synth:
        print(f"  {row['scenario']}")
        print(
            f"    dense={row['dense_cosine']:.4f} | teamup={row['teamup_diversity']:.4f} | "
            f"linear={row['brainchain_linear']:.4f} | sweet_spot={row['brainchain_sweet_spot']:.4f}"
        )

    OUT_PATH.write_text(json.dumps({"anchor_robustness": anchor_res, "threshold_sweep": sweep, "hardened_synthetic": synth}, indent=2), encoding="utf-8")
    print(f"\n[done] Full evaluator suite saved to {OUT_PATH}")


if __name__ == "__main__":
    main()