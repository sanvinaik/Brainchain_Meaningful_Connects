import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


DATA_DIR = Path("bench/data")
USERS_PATH = DATA_DIR / "clean_150_users.jsonl"
PROJECTS_PATH = DATA_DIR / "clean_150_projects.jsonl"
EMB_PATH = DATA_DIR / "clean_150_embeddings_local.npz"
PARAMS_PATH = DATA_DIR / "clean_150_local_params.json"


ROLE_KEYWORDS = {
    "frontend": {"react", "vue", "angular", "html", "css", "javascript", "typescript", "nextjs", "ui", "ux", "tailwind", "svelte", "frontend"},
    "backend": {"python", "java", "go", "golang", "rust", "node", "django", "flask", "fastapi", "spring", "sql", "postgres", "mongodb", "api", "graphql", "backend", "ruby", "php"},
    "ml_data": {"pytorch", "tensorflow", "sklearn", "scikit", "pandas", "numpy", "ml", "ai", "nlp", "llm", "cv", "vision", "data", "keras", "jupyter", "machine-learning"},
    "systems": {"c", "c++", "cpp", "rust", "assembly", "linux", "kernel", "embedded", "cuda", "verilog", "fpga", "robotics", "ros", "systems"},
    "mobile": {"kotlin", "swift", "flutter", "dart", "react-native", "android", "ios", "mobile"},
    "devops": {"docker", "kubernetes", "aws", "gcp", "azure", "terraform", "ci", "cd", "devops", "bash", "shell", "nginx"},
}


def bounded_cosine(mat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    return np.clip((1.0 + (mat @ vec)) * 0.5, 0.0, 1.0)


def gaussian_sweet_spot(s_sim: np.ndarray, mu_s: float, sigma_s: float) -> np.ndarray:
    if np.isinf(sigma_s):
        return np.ones_like(s_sim, dtype=np.float32)
    return np.exp(-((s_sim - mu_s) ** 2) / (2.0 * (sigma_s ** 2)))


def infer_roles(tags: list[str]) -> set[str]:
    low = {t.lower().strip() for t in (tags or [])}
    roles = set()
    for role, kws in ROLE_KEYWORDS.items():
        if low & kws or any(any(kw in t for kw in kws) for t in low):
            roles.add(role)
    return roles if roles else {"general"}


def compute_ndcg10(ranked_ids: list[str], true_ids: set[str]) -> float:
    dcg = sum(1.0 / np.log2(r + 1) for r, uid in enumerate(ranked_ids[:10], start=1) if uid in true_ids)
    ideal_hits = min(len(true_ids), 10)
    idcg = sum(1.0 / np.log2(r + 1) for r in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def mmr_order(rel_scores: np.ndarray, v_self: np.ndarray, anchor_idx: int, top_k: int = 10, lam: float = 0.65) -> list[int]:
    pool = [i for i in np.argsort(-rel_scores) if i != anchor_idx][:100]
    selected: list[int] = []
    while pool and len(selected) < top_k:
        best_i, best_val = -1, -1e9
        for cand in pool:
            div_pen = max((float(v_self[cand] @ v_self[s]) for s in selected), default=0.0)
            val = lam * float(rel_scores[cand]) - (1.0 - lam) * div_pen
            if val > best_val:
                best_val, best_i = val, cand
        selected.append(best_i)
        pool.remove(best_i)
    return selected


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float, float]:
    diff = a - b
    obs = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_means = np.mean(diff[idx], axis=1)
    lo, hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))
    # Two-sided bootstrap p-value around 0
    p_val = float(2.0 * min(np.mean(boot_means >= 0), np.mean(boot_means <= 0)))
    return obs, lo, hi, min(p_val, 1.0)


def main() -> None:
    users = [json.loads(l) for l in USERS_PATH.open(encoding="utf-8") if l.strip()]
    projects = [json.loads(l) for l in PROJECTS_PATH.open(encoding="utf-8") if l.strip()]
    params = json.loads(PARAMS_PATH.read_text(encoding="utf-8"))
    emb = np.load(EMB_PATH, allow_pickle=True)

    user_ids = list(emb["user_ids"])
    e_domains, e_skills, v_self, e_proj = emb["e_domains"], emb["e_skills"], emb["v_self"], emb["e_proj"]
    uid_to_idx = {u: i for i, u in enumerate(user_ids)}
    pid_to_idx = {p: i for i, p in enumerate(emb["project_ids"])}
    user_roles = {u["user_id"]: infer_roles(u.get("raw_skill_tags", [])) for u in users}
    tfidf_mat = TfidfVectorizer().fit_transform([" ".join(u.get("raw_skill_tags") or []) or "none" for u in users])

    test_projs = [p for p in projects if p.get("split") == "test" and p["anchor_user_id"] in uid_to_idx]
    mu_s = params["mu_s"]
    gamma = params["gamma_target_fit_weight"]

    # 1. Empirical s_sim histogram percentiles & Flat-Gate Check
    all_s_sim = []
    for p in test_projs:
        ai = uid_to_idx[p["anchor_user_id"]]
        s = bounded_cosine(e_skills, e_skills[ai])
        all_s_sim.extend([float(s[i]) for i in range(len(user_ids)) if i != ai])
    s_arr = np.array(all_s_sim)
    p10, p50, p90 = np.percentile(s_arr, [10, 50, 90])

    print("=== 1. SIGMA_S SENSITIVITY & FLAT-GATE CHECK (45 TEST TEAMS) ===")
    print(f"Empirical s_sim band (10th / 50th / 90th pct): {p10:.3f} / {p50:.3f} / {p90:.3f}  (mu_s={mu_s})")
    print(f"{'sigma_s':>8s} {'v_sweet[p10..p90]':>20s} {'nDCG@10':>9s} {'RoleFill@5%':>12s} {'RoleFill@10%':>13s}")
    for sig in (0.05, 0.10, 0.15, 0.25, 0.40, float("inf")):
        v_lo = float(gaussian_sweet_spot(np.array([p10]), mu_s, sig)[0])
        v_hi = float(gaussian_sweet_spot(np.array([p90]), mu_s, sig)[0])
        ndcgs, rf5, rf10 = [], [], []
        for p in test_projs:
            a = p["anchor_user_id"]
            ai, pi = uid_to_idx[a], pid_to_idx[p["project_id"]]
            true_ids = {t for t in p["teammate_user_ids"] if t in uid_to_idx and t != a}
            if not true_ids:
                continue
            d_sim = bounded_cosine(e_domains, e_domains[ai])
            s_sim = bounded_cosine(e_skills, e_skills[ai])
            t_fit = bounded_cosine(e_skills, e_proj[pi])
            v_sw = gaussian_sweet_spot(s_sim, mu_s, sig)
            sc = (1.0 - gamma) * np.sqrt(np.clip(d_sim * v_sw, 0.0, 1.0)) + gamma * t_fit
            ranked = [user_ids[i] for i in np.argsort(-sc) if user_ids[i] != a]
            ndcgs.append(compute_ndcg10(ranked, true_ids))
            a_roles = user_roles[a]
            rf5.append(np.mean([1.0 if (user_roles[u] - a_roles) else 0.0 for u in ranked[:5]]))
            rf10.append(np.mean([1.0 if (user_roles[u] - a_roles) else 0.0 for u in ranked[:10]]))
        sig_label = "const" if np.isinf(sig) else f"{sig:.2f}"
        print(f"{sig_label:>8s}   [{v_lo:.3f}, {v_hi:.3f}]      {np.mean(ndcgs):8.4f} {np.mean(rf5)*100:11.2f}% {np.mean(rf10)*100:12.2f}%")

    # 2. Per-team nDCG@10 + Role-Coverage across key methods
    methods = ["dense_cosine", "mmr", "tfidf_skills", "teamup_diversity", "brainchain_sweet_spot", "brainchain_linear"]
    per_team_ndcg: dict[str, list[float]] = {m: [] for m in methods}
    role_cov_5: dict[str, list[float]] = {m: [] for m in methods}
    role_cov_10: dict[str, list[float]] = {m: [] for m in methods}

    for p in test_projs:
        a = p["anchor_user_id"]
        ai, pi = uid_to_idx[a], pid_to_idx[p["project_id"]]
        true_ids = {t for t in p["teammate_user_ids"] if t in uid_to_idx and t != a}
        if not true_ids:
            continue
        d_sim = bounded_cosine(e_domains, e_domains[ai])
        s_sim = bounded_cosine(e_skills, e_skills[ai])
        t_fit = bounded_cosine(e_skills, e_proj[pi])
        a_roles = user_roles[a]

        for m in methods:
            if m == "dense_cosine":
                sc = v_self @ v_self[ai]
                ranked = [user_ids[i] for i in np.argsort(-sc) if user_ids[i] != a]
            elif m == "mmr":
                sc = v_self @ v_self[ai]
                ranked = [user_ids[i] for i in mmr_order(sc, v_self, ai, top_k=10, lam=0.65)]
            elif m == "tfidf_skills":
                sc = (tfidf_mat @ tfidf_mat[ai].T).toarray().ravel()
                ranked = [user_ids[i] for i in np.argsort(-sc) if user_ids[i] != a]
            elif m == "teamup_diversity":
                sc = bounded_cosine(v_self, v_self[ai]) - 0.35 * s_sim
                ranked = [user_ids[i] for i in np.argsort(-sc) if user_ids[i] != a]
            elif m == "brainchain_sweet_spot":
                v_sw = gaussian_sweet_spot(s_sim, mu_s, params["sigma_s"])
                sc = (1.0 - gamma) * np.sqrt(np.clip(d_sim * v_sw, 0.0, 1.0)) + gamma * t_fit
                ranked = [user_ids[i] for i in np.argsort(-sc) if user_ids[i] != a]
            elif m == "brainchain_linear":
                sc = (1.0 - gamma) * np.sqrt(np.clip(d_sim * (1.0 - s_sim), 0.0, 1.0)) + gamma * t_fit
                ranked = [user_ids[i] for i in np.argsort(-sc) if user_ids[i] != a]
            per_team_ndcg[m].append(compute_ndcg10(ranked, true_ids))
            role_cov_5[m].append(float(np.mean([1.0 if (user_roles[u] - a_roles) else 0.0 for u in ranked[:5]])))
            role_cov_10[m].append(float(np.mean([1.0 if (user_roles[u] - a_roles) else 0.0 for u in ranked[:10]])))

    print("\n=== 2. COMPLEMENTARITY ROLE-COVERAGE METRIC (45 TEST TEAMS) ===")
    print(f"{'Method':23s} {'nDCG@10':>8s} {'RoleFill@5%':>12s} {'RoleFill@10%':>13s}")
    for m in methods:
        print(f"{m:23s} {np.mean(per_team_ndcg[m]):8.4f} {np.mean(role_cov_5[m])*100:11.2f}% {np.mean(role_cov_10[m])*100:12.2f}%")

    print("\n=== 3. PAIRED BOOTSTRAP: brainchain_sweet_spot MINUS BASELINE (nDCG@10, 10k resamples) ===")
    sw = np.array(per_team_ndcg["brainchain_sweet_spot"])
    for base in ("dense_cosine", "mmr", "tfidf_skills", "teamup_diversity", "brainchain_linear"):
        obs, lo, hi, pval = paired_bootstrap(sw, np.array(per_team_ndcg[base]))
        print(f"  vs {base:18s}: delta={obs:+.4f} | 95% CI [{lo:+.4f}, {hi:+.4f}] | p={pval:.4f}")


if __name__ == "__main__":
    main()