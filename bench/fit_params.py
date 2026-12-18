import argparse
import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def bounded_cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    cos_val = float(np.dot(a, b) / denom)
    return max(0.0, min(1.0, (cos_val + 1.0) * 0.5))


def gaussian_sweet_spot(sim: float, mu_s: float, sigma_s: float) -> float:
    return math.exp(-((sim - mu_s) ** 2) / (2.0 * (sigma_s ** 2)))


def ndcg_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int = 10) -> float:
    dcg = 0.0
    for idx, uid in enumerate(ranked_ids[:k], start=1):
        if uid in relevant_ids:
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(len(relevant_ids), k)
    if ideal_hits == 0:
        return 0.0
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def score_candidate(
    alpha_e_dom: np.ndarray,
    alpha_e_sk: np.ndarray,
    target_e_sk: np.ndarray,
    cand_e_dom: np.ndarray,
    cand_e_sk: np.ndarray,
    mu_s: float,
    sigma_s: float,
    gamma: float,
) -> float:
    dom_align = bounded_cosine(alpha_e_dom, cand_e_dom)
    m_target = bounded_cosine(target_e_sk, cand_e_sk)
    s_overlap = bounded_cosine(alpha_e_sk, cand_e_sk)
    v_sweet = gaussian_sweet_spot(s_overlap, mu_s=mu_s, sigma_s=sigma_s)
    skill_term = (gamma * m_target) + ((1.0 - gamma) * v_sweet)
    return math.sqrt(max(0.0, dom_align * skill_term))


def fit_sweet_spot_params(
    data_dir: Path,
    embeddings_path: Path,
    output_path: Path,
    max_passthrough_rate: float = 0.15,
) -> dict[str, Any]:
    projects = [p for p in load_jsonl(data_dir / "projects.jsonl") if p["split"] == "train"]
    if not projects:
        raise ValueError("No train split projects found in projects.jsonl")

    emb_data = np.load(embeddings_path, allow_pickle=True)
    user_ids = list(emb_data["user_ids"])
    uid_to_idx = {uid: i for i, uid in enumerate(user_ids)}
    e_domains = emb_data["e_domains"]
    e_skills = emb_data["e_skills"]

    target_skills_map: dict[str, np.ndarray] = {}
    if "project_ids" in emb_data and "target_e_skills" in emb_data:
        for pid, vec in zip(emb_data["project_ids"], emb_data["target_e_skills"]):
            target_skills_map[str(pid)] = vec

    mu_grid = [0.20, 0.30, 0.40, 0.50]
    sigma_grid = [0.15, 0.25, 0.35]
    gamma_grid = [0.40, 0.55, 0.65, 0.80]
    tau_grid = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.72, 0.75, 0.80]

    best_score = -1.0
    best_params: dict[str, Any] = {}

    for mu_s, sigma_s, gamma in itertools.product(mu_grid, sigma_grid, gamma_grid):
        ndcgs = []
        all_scores = []

        for p in projects:
            anchor_id = p["anchor_user_id"]
            if anchor_id not in uid_to_idx:
                continue
            a_idx = uid_to_idx[anchor_id]
            relevant = {uid for uid in p["teammate_user_ids"] if uid in uid_to_idx}
            if not relevant:
                continue

            t_sk = target_skills_map.get(p["project_id"], e_skills[a_idx])
            scored = []
            for uid, c_idx in uid_to_idx.items():
                if uid == anchor_id:
                    continue
                w = score_candidate(
                    alpha_e_dom=e_domains[a_idx],
                    alpha_e_sk=e_skills[a_idx],
                    target_e_sk=t_sk,
                    cand_e_dom=e_domains[c_idx],
                    cand_e_sk=e_skills[c_idx],
                    mu_s=mu_s,
                    sigma_s=sigma_s,
                    gamma=gamma,
                )
                scored.append((uid, w))
                all_scores.append(w)

            scored.sort(key=lambda x: x[1], reverse=True)
            ndcgs.append(ndcg_at_k([u for u, _ in scored], relevant, k=10))

        mean_ndcg = float(np.mean(ndcgs)) if ndcgs else 0.0
        if mean_ndcg > best_score and all_scores:
            scores_arr = np.asarray(all_scores, dtype=np.float32)
            chosen_tau = tau_grid[-1]
            for tau in tau_grid:
                pass_rate = float(np.mean(scores_arr >= tau))
                if pass_rate <= max_passthrough_rate:
                    chosen_tau = tau
                    break

            best_score = mean_ndcg
            best_params = {
                "mu_s": mu_s,
                "sigma_s": sigma_s,
                "gamma_target_fit_weight": gamma,
                "tau_star": chosen_tau,
                "train_ndcg_at_10": round(mean_ndcg, 4),
                "tier3_passthrough_rate": round(float(np.mean(scores_arr >= chosen_tau)), 4),
            }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=2)

    print(f"Fitted sweet-spot parameters saved to {output_path}:")
    print(json.dumps(best_params, indent=2))
    return best_params


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fit sweet-spot parameters on train split")
    parser.add_argument("--data-dir", type=Path, default=Path("bench/data"))
    parser.add_argument("--embeddings", type=Path, default=Path("bench/data/embeddings.npz"))
    parser.add_argument("--output", type=Path, default=Path("bench/data/fitted_params.json"))
    parser.add_argument("--max-passthrough", type=float, default=0.15)
    args = parser.parse_args()
    fit_sweet_spot_params(args.data_dir, args.embeddings, args.output, args.max_passthrough)