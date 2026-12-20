import json
from pathlib import Path
import numpy as np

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


def paired_boot(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float, float]:
    diff = a - b
    obs = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    bm = np.mean(diff[idx], axis=1)
    p = float(2.0 * min(np.mean(bm >= 0), np.mean(bm <= 0)))
    return obs, float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5)), min(p, 1.0)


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
    test_projs = [p for p in projects if p.get("split") == "test" and p["anchor_user_id"] in u2i]

    dom_thresh = 0.613
    mu_s, sig_s, gamma = params["mu_s"], params["sigma_s"], params["gamma_target_fit_weight"]
    rng = np.random.default_rng(42)

    rf5: dict[str, list[float]] = {k: [] for k in ("random_filtered_dom", "dense_cosine", "domain_only", "brainchain_sweet_spot")}
    jrf5: dict[str, list[float]] = {k: [] for k in rf5}

    for p in test_projs:
        a = p["anchor_user_id"]
        ai, pi = u2i[a], p2i[p["project_id"]]
        d_sim = bcos(ed, ed[ai])
        s_sim = bcos(es, es[ai])
        t_fit = bcos(es, ep[pi])
        a_roles = roles[a]

        # Fair null: random among candidates passing d_sim >= 0.613
        dom_pool = [i for i in range(len(user_ids)) if i != ai and float(d_sim[i]) >= dom_thresh]
        rand_dom_picks = [user_ids[i] for i in rng.choice(dom_pool, size=min(5, len(dom_pool)), replace=False)]

        scores = {
            "dense_cosine": vs @ vs[ai],
            "domain_only": d_sim,
            "brainchain_sweet_spot": (1.0 - gamma) * np.sqrt(np.clip(d_sim * gaussian(s_sim, mu_s, sig_s), 0.0, 1.0)) + gamma * t_fit,
        }

        for k in rf5:
            if k == "random_filtered_dom":
                top5 = rand_dom_picks
            else:
                top5 = [user_ids[i] for i in np.argsort(-scores[k]) if user_ids[i] != a][:5]
            rf5[k].append(float(np.mean([1.0 if (roles[u] - a_roles) else 0.0 for u in top5])))
            jrf5[k].append(float(np.mean([1.0 if (roles[u] - a_roles and d_sim[u2i[u]] >= dom_thresh) else 0.0 for u in top5])))

    print("=== FAIR NULL (random_filtered_dom, d_sim >= 0.613) vs METHODS (45 TEST TEAMS) ===")
    for k in rf5:
        print(f"  {k:23s} | RoleFill@5 = {np.mean(rf5[k])*100:5.2f}% | JointRF+Dom@5 = {np.mean(jrf5[k])*100:5.2f}%")

    print("\n=== PAIRED BOOTSTRAP (10k resamples): RoleFill@5 ===")
    for m in ("domain_only", "brainchain_sweet_spot"):
        for base in ("dense_cosine", "random_filtered_dom"):
            obs, lo, hi, p = paired_boot(np.array(rf5[m]), np.array(rf5[base]))
            print(f"  {m:22s} - {base:20s}: delta={obs*100:+6.2f} pp | 95% CI [{lo*100:+6.2f}, {hi*100:+6.2f}] | p={p:.4f}")

    print("\n=== PAIRED BOOTSTRAP (10k resamples): JointRF+Dom@5 ===")
    for m in ("domain_only", "brainchain_sweet_spot"):
        for base in ("dense_cosine", "random_filtered_dom"):
            obs, lo, hi, p = paired_boot(np.array(jrf5[m]), np.array(jrf5[base]))
            print(f"  {m:22s} - {base:20s}: delta={obs*100:+6.2f} pp | 95% CI [{lo*100:+6.2f}, {hi*100:+6.2f}] | p={p:.4f}")


if __name__ == "__main__":
    main()
