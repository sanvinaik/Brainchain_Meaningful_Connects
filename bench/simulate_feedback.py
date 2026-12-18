import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from bench.fit_params import bounded_cosine, load_jsonl
from core.embeddings import l2_normalize


def rank_candidates_by_skills(
    target_e_sk: np.ndarray,
    candidate_ids: list[str],
    e_skills: np.ndarray,
    uid_to_idx: dict[str, int],
    exclude_ids: set[str],
) -> list[str]:
    scored = []
    for uid in candidate_ids:
        if uid in exclude_ids:
            continue
        sim = bounded_cosine(target_e_sk, e_skills[uid_to_idx[uid]])
        scored.append((uid, sim))
    scored.sort(key=lambda x: x[1], reverse=True)
    return [u for u, _ in scored]


def simulate_policy(
    policy: str,
    projects: list[dict[str, Any]],
    user_ids: list[str],
    uid_to_idx: dict[str, int],
    e_skills: np.ndarray,
    target_skills_map: dict[str, np.ndarray],
    mu: float = 0.25,
    max_steps: int = 15,
    reproject_every: int = 5,
) -> dict[str, Any]:
    """
    Simulates a user declining top-ranked non-teammates until a true teammate
    appears at rank 1 (or max_steps is reached).
    - no_feedback: query vector stays frozen
    - rocchio_only: applies online Rocchio repulsion on e_skills_ideal every decline ($0 LLM cost)
    - dual_layer: Rocchio repulsion + simulated contrastive LLM-1 re-projection every 5 declines
    """
    steps_to_hit: list[int] = []
    hits = 0
    llm_reprojections = 0

    for p in projects:
        anchor_id = p["anchor_user_id"]
        if anchor_id not in uid_to_idx:
            continue
        relevant = {uid for uid in p["teammate_user_ids"] if uid in uid_to_idx}
        if not relevant:
            continue

        # Start from the initial LLM-1 target skill vector (or anchor skills fallback)
        t_sk = target_skills_map.get(p["project_id"], e_skills[uid_to_idx[anchor_id]]).copy()
        true_centroid = l2_normalize(
            np.mean([e_skills[uid_to_idx[uid]] for uid in relevant], axis=0)
        )
        seen: set[str] = {anchor_id}
        consecutive_declines = 0
        found = False

        for step in range(1, max_steps + 1):
            ranked = rank_candidates_by_skills(t_sk, user_ids, e_skills, uid_to_idx, seen)
            if not ranked:
                break
            top_uid = ranked[0]
            seen.add(top_uid)

            if top_uid in relevant:
                hits += 1
                steps_to_hit.append(step)
                found = True
                break

            consecutive_declines += 1
            if policy == "no_feedback":
                continue

            declined_vec = e_skills[uid_to_idx[top_uid]]
            if policy == "dual_layer" and consecutive_declines >= reproject_every:
                # Simulated contrastive re-projection: pull target toward true gap
                # while pushing away from the rejected vector cluster
                t_sk = l2_normalize(0.65 * t_sk + 0.35 * true_centroid - mu * declined_vec)
                consecutive_declines = 0
                llm_reprojections += 1
            else:
                # Layer 1: Online Rocchio repulsion ($0 LLM cost)
                t_sk = l2_normalize(t_sk - (mu * declined_vec))

        if not found:
            steps_to_hit.append(max_steps + 1)

    n = len(steps_to_hit)
    return {
        "policy": policy,
        "num_queries": n,
        "hit_rate_within_k": round(hits / n, 4) if n else 0.0,
        "mean_steps_to_accept": round(float(np.mean(steps_to_hit)), 2) if n else 0.0,
        "total_llm1_reprojections": llm_reprojections,
        "reprojections_per_100_queries": round((llm_reprojections / n) * 100.0, 2) if n else 0.0,
    }


def run_feedback_simulation(
    data_dir: Path,
    embeddings_path: Path,
    output_path: Path,
    mu: float = 0.25,
    max_steps: int = 15,
) -> None:
    test_projects = [p for p in load_jsonl(data_dir / "projects.jsonl") if p["split"] == "test"]
    emb_data = np.load(embeddings_path, allow_pickle=True)
    user_ids = list(emb_data["user_ids"])
    uid_to_idx = {uid: i for i, uid in enumerate(user_ids)}
    e_skills = emb_data["e_skills"]

    target_skills_map: dict[str, np.ndarray] = {}
    if "project_ids" in emb_data and "target_e_skills" in emb_data:
        for pid, vec in zip(emb_data["project_ids"], emb_data["target_e_skills"]):
            target_skills_map[str(pid)] = vec

    policies = ["no_feedback", "rocchio_only", "dual_layer"]
    results = [
        simulate_policy(
            policy=pol,
            projects=test_projects,
            user_ids=user_ids,
            uid_to_idx=uid_to_idx,
            e_skills=e_skills,
            target_skills_map=target_skills_map,
            mu=mu,
            max_steps=max_steps,
        )
        for pol in policies
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Feedback simulation saved to {output_path}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simulate Dual-Layer Negative Feedback recovery")
    parser.add_argument("--data-dir", type=Path, default=Path("bench/data"))
    parser.add_argument("--embeddings", type=Path, default=Path("bench/data/embeddings.npz"))
    parser.add_argument("--output", type=Path, default=Path("bench/data/feedback_sim.json"))
    parser.add_argument("--mu", type=float, default=0.25)
    parser.add_argument("--max-steps", type=int, default=15)
    args = parser.parse_args()
    run_feedback_simulation(args.data_dir, args.embeddings, args.output, args.mu, args.max_steps)