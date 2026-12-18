import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from bench.fit_params import (
    bounded_cosine,
    gaussian_sweet_spot,
    load_jsonl,
    ndcg_at_k,
)


def recall_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    hits = len(set(ranked_ids[:k]) & relevant_ids)
    return hits / len(relevant_ids)


def mrr_score(ranked_ids: list[str], relevant_ids: set[str]) -> float:
    for idx, uid in enumerate(ranked_ids, start=1):
        if uid in relevant_ids:
            return 1.0 / idx
    return 0.0


def evaluate_method(
    name: str,
    projects: list[dict[str, Any]],
    uid_to_idx: dict[str, int],
    e_domains: np.ndarray,
    e_skills: np.ndarray,
    target_skills_map: dict[str, np.ndarray],
    params: dict[str, Any],
) -> dict[str, Any]:
    mu_s = float(params.get("mu_s", 0.30))
    sigma_s = float(params.get("sigma_s", 0.25))
    gamma = float(params.get("gamma_target_fit_weight", 0.65))
    tau = float(params.get("tau_star", 0.72))

    r5, r10, mrrs, ndcg10, latencies_ms = [], [], [], [], []
    tier3_passed = 0
    total_pairs = 0

    for p in projects:
        anchor_id = p["anchor_user_id"]
        if anchor_id not in uid_to_idx:
            continue
        a_idx = uid_to_idx[anchor_id]
        relevant = {uid for uid in p["teammate_user_ids"] if uid in uid_to_idx}
        if not relevant:
            continue

        a_dom, a_sk = e_domains[a_idx], e_skills[a_idx]
        a_full = np.concatenate([a_dom, a_sk])
        t_sk = target_skills_map.get(p["project_id"], a_sk)
        t_full = np.concatenate([a_dom, t_sk])

        t0 = time.perf_counter()
        scored: list[tuple[str, float]] = []

        for uid, c_idx in uid_to_idx.items():
            if uid == anchor_id:
                continue
            c_dom, c_sk = e_domains[c_idx], e_skills[c_idx]
            c_full = np.concatenate([c_dom, c_sk])

            if name == "dense_cosine":
                s = bounded_cosine(a_full, c_full)
            elif name == "teamup_diversity":
                sim_full = bounded_cosine(a_full, c_full)
                sim_sk = bounded_cosine(a_sk, c_sk)
                s = max(0.0, sim_full - 0.35 * sim_sk)
            elif name == "confit_unfactored":
                s = bounded_cosine(t_full, c_full)
            elif name == "brainchain_linear":
                dom_align = bounded_cosine(a_dom, c_dom)
                m_target = bounded_cosine(t_sk, c_sk)
                v_lin = 1.0 - bounded_cosine(a_sk, c_sk)
                skill_term = (gamma * m_target) + ((1.0 - gamma) * v_lin)
                s = math.sqrt(max(0.0, dom_align * skill_term))
            elif name == "brainchain_sweet_spot":
                dom_align = bounded_cosine(a_dom, c_dom)
                m_target = bounded_cosine(t_sk, c_sk)
                v_sweet = gaussian_sweet_spot(
                    bounded_cosine(a_sk, c_sk),
                    mu_s=mu_s,
                    sigma_s=sigma_s,
                )
                skill_term = (gamma * m_target) + ((1.0 - gamma) * v_sweet)
                s = math.sqrt(max(0.0, dom_align * skill_term))
            else:
                raise ValueError(f"Unknown method: {name}")

            scored.append((uid, s))
            total_pairs += 1
            if name.startswith("brainchain") and s >= tau:
                tier3_passed += 1

        scored.sort(key=lambda x: x[1], reverse=True)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        ranked = [u for u, _ in scored]

        r5.append(recall_at_k(ranked, relevant, 5))
        r10.append(recall_at_k(ranked, relevant, 10))
        mrrs.append(mrr_score(ranked, relevant))
        ndcg10.append(ndcg_at_k(ranked, relevant, 10))

    lat_arr = np.asarray(latencies_ms, dtype=np.float32) if latencies_ms else np.array([0.0])
    return {
        "method": name,
        "num_queries": len(r5),
        "recall@5": round(float(np.mean(r5)) if r5 else 0.0, 4),
        "recall@10": round(float(np.mean(r10)) if r10 else 0.0, 4),
        "mrr": round(float(np.mean(mrrs)) if mrrs else 0.0, 4),
        "ndcg@10": round(float(np.mean(ndcg10)) if ndcg10 else 0.0, 4),
        "p50_ms": round(float(np.percentile(lat_arr, 50)), 2),
        "p95_ms": round(float(np.percentile(lat_arr, 95)), 2),
        "tier3_pass_rate": round(tier3_passed / total_pairs, 4) if total_pairs and name.startswith("brainchain") else None,
    }


def run_benchmark(
    data_dir: Path,
    embeddings_path: Path,
    params_path: Path,
    output_path: Path,
) -> None:
    test_projects = [p for p in load_jsonl(data_dir / "projects.jsonl") if p["split"] == "test"]
    comp_projects = [p for p in test_projects if p.get("is_complementary")]

    params = json.loads(params_path.read_text(encoding="utf-8")) if params_path.exists() else {}
    emb_data = np.load(embeddings_path, allow_pickle=True)
    user_ids = list(emb_data["user_ids"])
    uid_to_idx = {uid: i for i, uid in enumerate(user_ids)}
    e_domains = emb_data["e_domains"]
    e_skills = emb_data["e_skills"]

    target_skills_map: dict[str, np.ndarray] = {}
    if "project_ids" in emb_data and "target_e_skills" in emb_data:
        for pid, vec in zip(emb_data["project_ids"], emb_data["target_e_skills"]):
            target_skills_map[str(pid)] = vec

    methods = [
        "dense_cosine",
        "teamup_diversity",
        "confit_unfactored",
        "brainchain_linear",
        "brainchain_sweet_spot",
    ]

    results = {
        "full_test_set": [
            evaluate_method(m, test_projects, uid_to_idx, e_domains, e_skills, target_skills_map, params)
            for m in methods
        ],
        "complementary_subset": [
            evaluate_method(m, comp_projects, uid_to_idx, e_domains, e_skills, target_skills_map, params)
            for m in methods
        ],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Benchmark results saved to {output_path}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate BrainChain-Bench baselines and ablations")
    parser.add_argument("--data-dir", type=Path, default=Path("bench/data"))
    parser.add_argument("--embeddings", type=Path, default=Path("bench/data/embeddings.npz"))
    parser.add_argument("--params", type=Path, default=Path("bench/data/fitted_params.json"))
    parser.add_argument("--output", type=Path, default=Path("bench/data/eval_results.json"))
    args = parser.parse_args()
    run_benchmark(args.data_dir, args.embeddings, args.params, args.output)