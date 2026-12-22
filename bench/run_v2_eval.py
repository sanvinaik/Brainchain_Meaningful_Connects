import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

DATA = Path("bench/data")
STOP = {
    "the", "and", "for", "with", "from", "that", "this", "are", "was", "were",
    "into", "over", "under", "using", "based", "study", "project", "summary",
    "grant", "nih", "research", "aim", "aims", "specific", "data", "analysis",
    "of", "in", "to", "a", "an", "on", "by", "as", "at", "is", "be", "or",
}


def tok(s: str) -> list[str]:
    return [
        w for w in re.findall(r"[a-z0-9]+", (s or "").lower())
        if len(w) > 2 and w not in STOP
    ]


def bcos(mat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    return np.clip((1.0 + (mat @ vec)) * 0.5, 0.0, 1.0)


def per_query_mrr(score_list, projects, u_idx) -> np.ndarray:
    mrrs = []
    for p, sc in zip(projects, score_list):
        ai = u_idx[p["anchor_user_id"]]
        targets = {
            u_idx[c] for c in p["collaborator_user_ids"]
            if c in u_idx and c != p["anchor_user_id"]
        }
        order = [i for i in np.argsort(-sc) if i != ai]
        rank = next((r for r, idx in enumerate(order, 1) if idx in targets), None)
        mrrs.append(1.0 / rank if rank else 0.0)
    return np.array(mrrs, dtype=np.float64)


def cluster_stratum_diff_bootstrap(
    diff_vec: np.ndarray,
    high_mask: np.ndarray,
    anchor_ids: list[str],
    n_boot: int = 10_000,
    seed: int = 42,
) -> tuple[float, float, float, float]:
    rng = np.random.default_rng(seed)
    clusters = defaultdict(list)
    for i, a in enumerate(anchor_ids):
        clusters[a].append(i)
    cluster_keys = list(clusters.keys())
    n_c = len(cluster_keys)

    obs = float(np.mean(diff_vec[high_mask]) - np.mean(diff_vec[~high_mask]))
    boots = []
    for _ in range(n_boot):
        sampled = rng.integers(0, n_c, size=n_c)
        idx = []
        for s in sampled:
            idx.extend(clusters[cluster_keys[s]])
        idx = np.array(idx, dtype=np.int64)
        hm = high_mask[idx]
        if hm.sum() == 0 or (~hm).sum() == 0:
            continue
        boots.append(float(np.mean(diff_vec[idx][hm]) - np.mean(diff_vec[idx][~hm])))

    boots = np.array(boots, dtype=np.float64)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p_val = 2.0 * min(float(np.mean(boots <= 0)), float(np.mean(boots >= 0)))
    return obs, float(lo), float(hi), min(1.0, p_val)


def main() -> None:
    users = [json.loads(l) for l in (DATA / "nih_v2_users.jsonl").open(encoding="utf-8") if l.strip()]
    projects = [json.loads(l) for l in (DATA / "nih_v2_projects.jsonl").open(encoding="utf-8") if l.strip()]
    user_ids = [u["user_id"] for u in users]
    u_idx = {uid: i for i, uid in enumerate(user_ids)}
    anchor_ids = [p["anchor_user_id"] for p in projects]

    # 1. ID-level prior-co-PI lineage flag
    prior_copi_flag = np.zeros(len(projects), dtype=bool)
    for i, p in enumerate(projects):
        a_user = users[u_idx[p["anchor_user_id"]]]
        a_prior = set(a_user.get("prior_co_pi_ids", []))
        if any(c in a_prior for c in p["collaborator_user_ids"]):
            prior_copi_flag[i] = True

    # 2. Title-token overlap
    ov_vals = []
    for p in projects:
        qt = set(tok(p.get("title", "")))
        targets = [c for c in p["collaborator_user_ids"] if c in u_idx and c != p["anchor_user_id"]]
        if not qt:
            ov = 0.0
        else:
            ov = max(len(qt & set(tok(users[u_idx[c]].get("domain_text", "")))) / len(qt) for c in targets)
        ov_vals.append(ov)
    ov_vals = np.array(ov_vals, dtype=np.float64)

    print(f"[v2] n={len(projects)} unique core projects | {len(users)} investigators")
    print(f"[v2] ID-level prior co-PIs: {int(prior_copi_flag.sum())} | First-time collabs: {int((~prior_copi_flag).sum())}")

    # Score BM25
    corpus = [tok((u.get("domain_text", "") + " " + u.get("skills_text", ""))) for u in users]
    bm25 = BM25Okapi(corpus)
    s_bm25 = [bm25.get_scores(tok(p.get("title", "") + " " + p.get("sanitized_desc", ""))) for p in projects]
    mrr_bm25 = per_query_mrr(s_bm25, projects, u_idx)

    # Score BGE-small & MiniLM constant_gate
    results_const = {}
    for label, model_name in [("BGE-small", "BAAI/bge-small-en-v1.5"), ("MiniLM-L6", "all-MiniLM-L6-v2")]:
        enc = SentenceTransformer(model_name)
        ed = enc.encode([u.get("domain_text", "") for u in users], normalize_embeddings=True)
        es = enc.encode([u.get("skills_text", "") for u in users], normalize_embeddings=True)
        ep = enc.encode([p.get("title", "") + " " + p.get("sanitized_desc", "") for p in projects], normalize_embeddings=True)
        s_dom = [bcos(ed, ed[u_idx[p["anchor_user_id"]]]) for p in projects]
        s_qd = [bcos(es, ep[pi]) for pi in range(len(projects))]
        s_const = [0.80 * np.sqrt(s_dom[pi]) + 0.20 * s_qd[pi] for pi in range(len(projects))]
        results_const[label] = per_query_mrr(s_const, projects, u_idx)

    # Table A: ID-level prior-co-PI vs first-time
    print("\n=== TABLE A: ID-LEVEL LINEAGE (PRIOR CO-PI vs FIRST-TIME) ===")
    for name, mask in [("Prior Co-PI (ID match)", prior_copi_flag), ("First-Time Collab", ~prior_copi_flag)]:
        print(f"  {name:24s} (n={int(mask.sum()):3d}): BM25={np.mean(mrr_bm25[mask]):.4f} | const_BGE={np.mean(results_const['BGE-small'][mask]):.4f} | const_MiniLM={np.mean(results_const['MiniLM-L6'][mask]):.4f}")
    for label, mrr_c in results_const.items():
        diff_vec = mrr_bm25 - mrr_c
        obs, lo, hi, p_val = cluster_stratum_diff_bootstrap(diff_vec, prior_copi_flag, anchor_ids)
        print(f"  Stratum diff (Prior - First, {label}): {obs:+.4f} | 95% CI [{lo:+.4f}, {hi:+.4f}] | p = {p_val:.4f}")

    # Table B: Overlap-bin table
    print("\n=== TABLE B: OVERLAP-BIN TABLE (v2, THRESHOLD-FREE) ===")
    bins = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)]
    print(f"  {'Overlap Bin':14s} {'n':>4s} {'BM25 MRR':>10s} {'const_BGE':>10s} {'const_MiniLM':>13s} {'BM25-BGE':>10s}")
    for lo, hi in bins:
        mask = (ov_vals >= lo) & (ov_vals < hi)
        if mask.sum() == 0:
            continue
        b_m = float(np.mean(mrr_bm25[mask]))
        cg_b = float(np.mean(results_const["BGE-small"][mask]))
        cg_m = float(np.mean(results_const["MiniLM-L6"][mask]))
        label_bin = f"[{lo:.1f}, {min(hi, 1.0):.1f}{']' if hi > 1 else ')'}"
        print(f"  {label_bin:14s} {int(mask.sum()):4d} {b_m:10.4f} {cg_b:10.4f} {cg_m:13.4f} {b_m - cg_b:+10.4f}")

    # Table C: Stratum-difference on title overlap >= 0.50
    print("\n=== TABLE C: STRATUM-DIFFERENCE (HIGH >= 0.50 MINUS LOW < 0.50, ANCHOR-CLUSTERED) ===")
    high_mask = ov_vals >= 0.50
    for label, mrr_c in results_const.items():
        diff_vec = mrr_bm25 - mrr_c
        obs, lo, hi, p_val = cluster_stratum_diff_bootstrap(diff_vec, high_mask, anchor_ids)
        print(f"  BM25 - const_gate ({label:9s}):")
        print(f"    High (n={int(high_mask.sum())}): {np.mean(diff_vec[high_mask]):+.4f} | Low (n={int((~high_mask).sum())}): {np.mean(diff_vec[~high_mask]):+.4f}")
        print(f"    Stratum diff (High - Low) = {obs:+.4f} | 95% CI [{lo:+.4f}, {hi:+.4f}] | p = {p_val:.4f}")

    # Table D: Exploratory threshold sweep
    print("\n=== TABLE D: EXPLORATORY THRESHOLD SWEEP (BM25 vs const_gate_BGE) ===")
    for thr in (0.30, 0.50, 0.70, 1.01):
        mask = ov_vals < thr
        b_m = float(np.mean(mrr_bm25[mask]))
        cg_b = float(np.mean(results_const["BGE-small"][mask]))
        name = "ALL (no filter)" if thr > 1 else f"overlap < {thr:.2f}"
        print(f"  {name:16s} (n={int(mask.sum()):3d}): BM25={b_m:.4f} | const_BGE={cg_b:.4f} | diff={b_m - cg_b:+.4f}")


if __name__ == "__main__":
    main()
