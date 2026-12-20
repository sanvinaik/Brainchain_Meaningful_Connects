import time
import numpy as np


def normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(norms == 0, 1.0, norms)


def bounded_cosine(mat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    return np.clip((1.0 + (mat @ vec)) * 0.5, 0.0, 1.0)


def gaussian_sweet_spot(s_sim: np.ndarray, mu_s: float, sigma_s: float) -> np.ndarray:
    return np.exp(-((s_sim - mu_s) ** 2) / (2.0 * (sigma_s ** 2)))


def compute_metrics(ranked: list[int], true_idx: int) -> tuple[float, float, float]:
    r5 = 1.0 if true_idx in ranked[:5] else 0.0
    r10 = 1.0 if true_idx in ranked[:10] else 0.0
    ndcg10 = 0.0
    if true_idx in ranked[:10]:
        rank = ranked.index(true_idx) + 1
        ndcg10 = 1.0 / np.log2(rank + 1)
    return r5, r10, ndcg10


def generate_synthetic_world(
    n_users: int = 1000,
    n_teams: int = 200,
    dim: int = 64,
    n_domains: int = 10,
    target_skill_sim: float = 0.45,
    noise: float = 0.18,
    seed: int = 42,
):
    """Generates N users across domains + planted complementary (Alpha, Beta) pairs."""
    rng = np.random.default_rng(seed)
    domain_centers = normalize_rows(rng.standard_normal((n_domains, dim)).astype(np.float32))
    base_skill_centers = normalize_rows(rng.standard_normal((n_domains, dim)).astype(np.float32))

    e_domains = np.zeros((n_users, dim), dtype=np.float32)
    e_skills = np.zeros((n_users, dim), dtype=np.float32)
    e_proj = np.zeros((n_teams, dim), dtype=np.float32)
    pairs = []

    # Generate background distractor pool (including same-domain homophily clones)
    for i in range(n_users):
        d_id = i % n_domains
        e_domains[i] = domain_centers[d_id] + noise * rng.standard_normal(dim)
        e_skills[i] = base_skill_centers[d_id] + noise * rng.standard_normal(dim)

    e_domains = normalize_rows(e_domains)
    e_skills = normalize_rows(e_skills)

    # Plant ground-truth complementary pairs: same domain, moderate skill overlap (sweet spot)
    # Cosine target for bounded_cosine = target_skill_sim -> raw cos = 2*target - 1
    raw_cos = np.clip(2.0 * target_skill_sim - 1.0, -0.95, 0.95)
    for t in range(n_teams):
        a = 2 * t
        b = 2 * t + 1
        d_id = t % n_domains

        e_domains[a] = domain_centers[d_id] + 0.08 * rng.standard_normal(dim)
        e_domains[b] = domain_centers[d_id] + 0.08 * rng.standard_normal(dim)

        sa = normalize_rows(base_skill_centers[d_id : d_id + 1] + 0.10 * rng.standard_normal((1, dim)))[0]
        ortho = rng.standard_normal(dim).astype(np.float32)
        ortho -= np.dot(ortho, sa) * sa
        ortho = ortho / np.linalg.norm(ortho)

        sb = raw_cos * sa + np.sqrt(1.0 - raw_cos ** 2) * ortho
        e_skills[a] = sa
        e_skills[b] = sb

        # Ideal target projection (LLM-1 proxy: slightly noisy version of Beta's missing toolkit)
        e_proj[t] = normalize_rows((sb + 0.12 * rng.standard_normal(dim))[None, :])[0]
        pairs.append((a, b))

    e_domains = normalize_rows(e_domains)
    e_skills = normalize_rows(e_skills)
    v_self = normalize_rows(np.concatenate([e_domains, e_skills], axis=1))
    return e_domains, e_skills, v_self, e_proj, pairs


def run_scenario(name: str, target_skill_sim: float):
    e_domains, e_skills, v_self, e_proj, pairs = generate_synthetic_world(
        target_skill_sim=target_skill_sim, seed=42
    )
    mu_s, sigma_s, gamma = target_skill_sim, 0.15, 0.35

    methods = [
        "dense_cosine",
        "teamup_diversity",
        "brainchain_linear",
        "brainchain_sweet_spot",
    ]
    print(f"\n=== {name} (planted teammate s_sim ~ {target_skill_sim:.2f}) ===")
    print(f"{'Method':24s} {'R@5%':>7s} {'R@10%':>7s} {'nDCG@10':>8s} {'P50ms':>7s}")

    for m in methods:
        r5s, r10s, ndcgs, lats = [], [], [], []
        for t_idx, (a, b) in enumerate(pairs):
            t0 = time.perf_counter()
            d_sim = bounded_cosine(e_domains, e_domains[a])
            s_sim = bounded_cosine(e_skills, e_skills[a])
            t_fit = bounded_cosine(e_skills, e_proj[t_idx])

            if m == "dense_cosine":
                scores = v_self @ v_self[a]
            elif m == "teamup_diversity":
                scores = bounded_cosine(v_self, v_self[a]) - 0.35 * s_sim
            elif m == "brainchain_linear":
                w_core = np.sqrt(np.clip(d_sim * (1.0 - s_sim), 0.0, 1.0))
                scores = (1.0 - gamma) * w_core + gamma * t_fit
            elif m == "brainchain_sweet_spot":
                v_sweet = gaussian_sweet_spot(s_sim, mu_s, sigma_s)
                w_core = np.sqrt(np.clip(d_sim * v_sweet, 0.0, 1.0))
                scores = (1.0 - gamma) * w_core + gamma * t_fit

            order = [int(i) for i in np.argsort(-scores) if i != a]
            lats.append((time.perf_counter() - t0) * 1000.0)
            r5, r10, ndcg = compute_metrics(order, b)
            r5s.append(r5)
            r10s.append(r10)
            ndcgs.append(ndcg)

        print(
            f"{m:24s} {np.mean(r5s)*100:6.2f}% {np.mean(r10s)*100:6.2f}% "
            f"{np.mean(ndcgs):8.4f} {np.percentile(lats, 50):7.2f}"
        )


if __name__ == "__main__":
    run_scenario("Scenario A: Complementary Sweet-Spot", target_skill_sim=0.45)
    run_scenario("Scenario B: Moderate Overlap (Cross-Domain)", target_skill_sim=0.60)
    run_scenario("Scenario C: Homophilic Teams (GitHub-like)", target_skill_sim=0.80)