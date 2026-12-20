import json
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

DATA = Path("bench/data")
USERS_PATH = DATA / "clean_150_users.jsonl"
PROJECTS_PATH = DATA / "clean_150_projects.jsonl"
EMB_PATH = DATA / "clean_150_embeddings_local.npz"
PARAMS_PATH = DATA / "clean_150_local_params.json"

ROLE_KEYWORDS = {
    "frontend": {"react", "vue", "angular", "html", "css", "javascript", "typescript", "nextjs", "ui", "ux", "tailwind", "svelte", "frontend"},
    "backend": {"python", "java", "go", "golang", "rust", "node", "django", "flask", "fastapi", "spring", "sql", "postgres", "mongodb", "api", "graphql", "backend", "ruby", "php"},
    "ml_data": {"pytorch", "tensorflow", "sklearn", "scikit", "pandas", "numpy", "ml", "ai", "nlp", "llm", "cv", "vision", "data", "keras", "jupyter", "machine-learning"},
    "systems": {"c", "c++", "cpp", "rust", "assembly", "linux", "kernel", "embedded", "cuda", "verilog", "fpga", "robotics", "ros", "systems"},
    "mobile": {"kotlin", "swift", "flutter", "dart", "react-native", "android", "ios", "mobile"},
    "devops": {"docker", "kubernetes", "aws", "gcp", "azure", "terraform", "ci", "cd", "devops", "bash", "shell", "nginx"},
}


def bcos(mat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    return np.clip((1.0 + (mat @ vec)) * 0.5, 0.0, 1.0)


def gaussian(s_sim: np.ndarray, mu_s: float, sigma_s: float) -> np.ndarray:
    return np.exp(-((s_sim - mu_s) ** 2) / (2.0 * (sigma_s ** 2)))


def infer_roles(tags: list[str]) -> set[str]:
    low = {t.lower().strip() for t in (tags or [])}
    roles = {r for r, kws in ROLE_KEYWORDS.items() if (low & kws) or any(kw in t for kw in kws for t in low)}
    return roles if roles else {"general"}


def ndcg10(ranked: list[str], true_ids: set[str]) -> float:
    dcg = sum(1.0 / np.log2(r + 1) for r, u in enumerate(ranked[:10], 1) if u in true_ids)
    idcg = sum(1.0 / np.log2(r + 1) for r in range(1, min(len(true_ids), 10) + 1))
    return dcg / idcg if idcg > 0 else 0.0


def boot_ci(vals: list[float], n_boot: int = 5000, seed: int = 42) -> tuple[float, float, float]:
    arr = np.array(vals)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    bm = np.mean(arr[idx], axis=1)
    return float(np.mean(arr)), float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))


def main() -> None:
    users = [json.loads(l) for l in USERS_PATH.open(encoding="utf-8") if l.strip()]
    projects = [json.loads(l) for l in PROJECTS_PATH.open(encoding="utf-8") if l.strip()]
    params = json.loads(PARAMS_PATH.read_text(encoding="utf-8"))
    emb = np.load(EMB_PATH, allow_pickle=True)

    user_ids = list(emb["user_ids"])
    ed, es, vs, ep = emb["e_domains"], emb["e_skills"], emb["v_self"], emb["e_proj"]
    u2i = {u: i for i, u in enumerate(user_ids)}
    p2i = {p: i for i, p in enumerate(emb["project_ids"])}
    roles = {u["user_id"]: infer_roles(u.get("raw_skill_tags", [])) for u in users}
    tfidf = TfidfVectorizer().fit_transform([" ".join(u.get("raw_skill_tags") or []) or "none" for u in users])

    test_projs = [p for p in projects if p.get("split") == "test" and p["anchor_user_id"] in u2i]
    mu_s, sig_s, gamma = params["mu_s"], params["sigma_s"], params["gamma_target_fit_weight"]
    rng = np.random.default_rng(42)

    # Joint metric threshold: domain similarity >= median(0.613) from calibration random pairs
    dom_thresh = 0.613

    variants = [
        "random",
        "true_teammates",
        "dense_cosine",
        "teamup_diversity",
        "domain_only",
        "target_fit_only",
        "sweet_spot_no_tfit",     # gamma = 0
        "const_gate_with_tfit",   # v_sweet = 1.0
        "brainchain_sweet_spot",  # full v1
    ]

    print("=== GAMMA=0 / DOMAIN-ONLY ABLATION + RANDOM & TRUE-TEAMMATE ROLEFILL (45 TEST TEAMS) ===")
    print(f"{'Variant':23s} {'nDCG@10':>8s} {'RoleFill@5 (95% CI)':>24s} {'JointRF+Dom@5':>14s}")

    for v in variants:
        ndcgs, rf5s, jrf5s = [], [], []
        for p in test_projs:
            a = p["anchor_user_id"]
            ai, pi = u2i[a], p2i[p["project_id"]]
            true_ids = {t for t in p["teammate_user_ids"] if t in u2i and t != a}
            if not true_ids:
                continue
            d_sim = bcos(ed, ed[ai])
            s_sim = bcos(es, es[ai])
            t_fit = bcos(es, ep[pi])
            a_roles = roles[a]

            if v == "true_teammates":
                tlist = list(true_ids)
                rf5s.append(float(np.mean([1.0 if (roles[u] - a_roles) else 0.0 for u in tlist])))
                jrf5s.append(float(np.mean([1.0 if (roles[u] - a_roles and d_sim[u2i[u]] >= dom_thresh) else 0.0 for u in tlist])))
                continue

            if v == "random":
                sc = rng.random(len(user_ids))
            elif v == "dense_cosine":
                sc = vs @ vs[ai]
            elif v == "teamup_diversity":
                sc = bcos(vs, vs[ai]) - 0.35 * s_sim
            elif v == "domain_only":
                sc = d_sim
            elif v == "target_fit_only":
                sc = t_fit
            elif v == "sweet_spot_no_tfit":
                v_sw = gaussian(s_sim, mu_s, sig_s)
                sc = np.sqrt(np.clip(d_sim * v_sw, 0.0, 1.0))
            elif v == "const_gate_with_tfit":
                sc = (1.0 - gamma) * np.sqrt(np.clip(d_sim, 0.0, 1.0)) + gamma * t_fit
            elif v == "brainchain_sweet_spot":
                v_sw = gaussian(s_sim, mu_s, sig_s)
                sc = (1.0 - gamma) * np.sqrt(np.clip(d_sim * v_sw, 0.0, 1.0)) + gamma * t_fit

            ranked = [user_ids[i] for i in np.argsort(-sc) if user_ids[i] != a]
            ndcgs.append(ndcg10(ranked, true_ids))
            rf5s.append(float(np.mean([1.0 if (roles[u] - a_roles) else 0.0 for u in ranked[:5]])))
            jrf5s.append(float(np.mean([1.0 if (roles[u] - a_roles and d_sim[u2i[u]] >= dom_thresh) else 0.0 for u in ranked[:5]])))

        rf_m, rf_lo, rf_hi = boot_ci(rf5s)
        jrf_m = float(np.mean(jrf5s))
        ndcg_str = "   —    " if v == "true_teammates" else f"{np.mean(ndcgs):8.4f}"
        print(f"{v:23s} {ndcg_str}   {rf_m*100:5.2f}% [{rf_lo*100:4.1f}%, {rf_hi*100:4.1f}%]   {jrf_m*100:12.2f}%")


if __name__ == "__main__":
    main()