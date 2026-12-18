import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def bounded_cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Maps cosine similarity from [-1, 1] to [0, 1] for unit vectors."""
    return np.clip((1.0 + (a @ b)) * 0.5, 0.0, 1.0)


def gaussian_sweet_spot(s_sim: np.ndarray, mu_s: float, sigma_s: float) -> np.ndarray:
    """Non-monotonic Gaussian bell-curve score centered at mu_s with bandwidth sigma_s."""
    return np.exp(-((s_sim - mu_s) ** 2) / (2.0 * (sigma_s ** 2)))


def ndcg_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int = 10) -> float:
    dcg = 0.0
    for i, uid in enumerate(ranked_ids[:k], start=1):
        if uid in relevant_ids:
            dcg += 1.0 / np.log2(i + 1)
    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / np.log2(i + 1) for i in range(1, ideal_hits + 1))
    return float(dcg / idcg) if idcg > 0 else 0.0


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("bench/data"))
    parser.add_argument("--embeddings", type=Path, default=Path("bench/data/embeddings.npz"))
    args = parser.parse_args()

    projects = [p for p in load_jsonl(args.data_dir / "projects.jsonl") if p.get("split") == "train"]
    emb = np.load(args.embeddings, allow_pickle=True)
    user_ids = list(emb["user_ids"])
    project_ids = list(emb["project_ids"])
    e_domains = emb["e_domains"]
    e_skills = emb["e_skills"]
    target_e_skills = emb["target_e_skills"]

    uid_to_idx = {u: i for i, u in enumerate(user_ids)}
    pid_to_idx = {p: i for i, p in enumerate(project_ids)}

    # Precompute matrices per train project
    precomp = []
    for p in projects:
        if p["project_id"] not in pid_to_idx or p["anchor_user_id"] not in uid_to_idx:
            continue
        ai = uid_to_idx[p["anchor_user_id"]]
        pi = pid_to_idx[p["project_id"]]
        d_sim = bounded_cosine(e_domains, e_domains[ai])
        s_sim = bounded_cosine(e_skills, e_skills[ai])
        t_fit = bounded_cosine(e_skills, target_e_skills[pi])
        relevant = set(p.get("teammate_user_ids", []))
        precomp.append((p["anchor_user_id"], d_sim, s_sim, t_fit, relevant))

    # Widened grid: allows broader Gaussian bell curves & lower gate thresholds
    mu_grid = [0.2, 0.3, 0.4, 0.5, 0.6]
    sigma_grid = [0.15, 0.25, 0.35, 0.5]
    gamma_grid = [0.2, 0.4, 0.6]
    tau_grid = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.72]

    best_params: dict[str, Any] = {}
    best_score = -1.0

    for mu_s in mu_grid:
        for sigma_s in sigma_grid:
            for gamma in gamma_grid:
                for tau_star in tau_grid:
                    ndcgs = []
                    total_cands = 0
                    passed_cands = 0
                    for anchor_id, d_sim, s_sim, t_fit, relevant in precomp:
                        v_sweet = gaussian_sweet_spot(s_sim, mu_s, sigma_s)
                        w_core = np.sqrt(np.clip(d_sim * v_sweet, 0.0, 1.0))
                        scores = (1.0 - gamma) * w_core + gamma * t_fit

                        # Track Tier-3 passthrough excluding anchor
                        mask = np.array([u != anchor_id for u in user_ids])
                        total_cands += int(mask.sum())
                        passed_cands += int((scores[mask] >= tau_star).sum())

                        order = [user_ids[i] for i in np.argsort(-scores) if user_ids[i] != anchor_id]
                        ndcgs.append(ndcg_at_k(order, relevant, k=10))

                    mean_ndcg = float(np.mean(ndcgs)) if ndcgs else 0.0
                    pass_rate = (passed_cands / total_cands) if total_cands > 0 else 0.0

                    # Enforce a healthy Tier-3 passthrough window (2% to 15%) for cost control
                    if 0.02 <= pass_rate <= 0.15 and mean_ndcg > best_score:
                        best_score = mean_ndcg
                        best_params = {
                            "mu_s": mu_s,
                            "sigma_s": sigma_s,
                            "gamma_target_fit_weight": gamma,
                            "tau_star": tau_star,
                            "train_ndcg_at_10": round(mean_ndcg, 4),
                            "tier3_passthrough_rate": round(pass_rate, 4),
                        }

    out_path = args.data_dir / "fitted_params.json"
    out_path.write_text(json.dumps(best_params, indent=2), encoding="utf-8")
    print(f"Fitted sweet-spot parameters saved to {out_path}:")
    print(json.dumps(best_params, indent=2))


if __name__ == "__main__":
    main()