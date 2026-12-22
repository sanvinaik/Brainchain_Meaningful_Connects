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


def core_num(pid: str) -> str:
    s = pid.replace("nih_", "").strip()
    s = re.sub(r"^[0-9]", "", s)
    s = re.sub(r"-\d{2}[A-Z0-9]*$", "", s)
    return s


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
    """Bootstrap (mean(diff | high) - mean(diff | low)) clustered by anchor PI."""
    rng = np.random.default_rng(seed)
    clusters = defaultdict(list)
    for i, a in enumerate(anchor_ids):
        clusters[a].append(i)
    cluster_keys = list(clusters.keys())
    n_c = len(cluster_keys)

    obs_high = float(np.mean(diff_vec[high_mask]))
    obs_low = float(np.mean(diff_vec[~high_mask]))
    obs = obs_high - obs_low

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
    # Two-sided bootstrap p-value around 0
    p_val = 2.0 * min(float(np.mean(boots <= 0)), float(np.mean(boots >= 0)))
    return obs, float(lo), float(hi), min(1.0, p_val)


def main() -> None:
    users = [json.loads(l) for l in (DATA / "nih_users.jsonl").open(encoding="utf-8") if l.strip()]
    projects_all = [json.loads(l) for l in (DATA / "nih_projects.jsonl").open(encoding="utf-8") if l.strip()]
    user_ids = [u["user_id"] for u in users]
    u_idx = {uid: i for i, uid in enumerate(user_ids)}

    # Group by core project number
    by_core = defaultdict(list)
    for p in projects_all:
        a = p["anchor_user_id"]
        t = [c for c in p["collaborator_user_ids"] if c in u_idx and c != a]
        if a in u_idx and t:
            by_core[core_num(p["project_id"])].append(p)

    # Fix #4: Spot-check multi-year renewal extraction
    multi = sorted([(k, v) for k, v in by_core.items() if len(v) > 1], key=lambda x: -len(x[1]))
    print(f"=== FIX #4: CORE-PROJECT SPOT-CHECK ({len(multi)} multi-year groups) ===")
    for k, grp in multi[:10]:
        pids = sorted(p["project_id"].replace("nih_", "") for p in grp)
        titles = {p.get("title", "").strip()[:75] for p in grp}
        print(f"  {k} (n={len(grp)}): {pids}")
        for t in list(titles)[:2]:
            print(f"      title: {t}")

    # Deduplicate to 1 record per core project (n=79)
    dedup = [sorted(v, key=lambda x: x["project_id"])[0] for v in by_core.values()]
    anchor_ids = [p["anchor_user_id"] for p in dedup]

    # Compute title-token overlap per unique project
    ov_vals = []
    for p in dedup:
        qt = set(tok(p.get("title", "")))
        targets = [c for c in p["collaborator_user_ids"] if c in u_idx and c != p["anchor_user_id"]]
        if not qt:
            ov = 0.0
        else:
            ov = max(len(qt & set(tok(users[u_idx[c]].get("domain_text", "")))) / len(qt) for c in targets)
        ov_vals.append(ov)
    ov_vals = np.array(ov_vals, dtype=np.float64)

    # Score BM25
    corpus = [tok((u.get("domain_text", "") + " " + u.get("skills_text", ""))) for u in users]
    bm25 = BM25Okapi(corpus)
    s_bm25 = [bm25.get_scores(tok(p.get("title", "") + " " + p.get("sanitized_desc", ""))) for p in dedup]
    mrr_bm25 = per_query_mrr(s_bm25, dedup, u_idx)

    # Score BGE-small & MiniLM constant_gate (0.80 * sqrt(dom) + 0.20 * task_fit)
    results_by_enc = {}
    for label, model_name in [("BGE-small", "BAAI/bge-small-en-v1.5"), ("MiniLM-L6", "all-MiniLM-L6-v2")]:
        enc = SentenceTransformer(model_name)
        ed = enc.encode([u.get("domain_text", "") for u in users], normalize_embeddings=True)
        es = enc.encode([u.get("skills_text", "") for u in users], normalize_embeddings=True)
        ep = enc.encode([p.get("title", "") + " " + p.get("sanitized_desc", "") for p in dedup], normalize_embeddings=True)
        s_dom = [bcos(ed, ed[u_idx[p["anchor_user_id"]]]) for p in dedup]
        s_qd = [bcos(es, ep[pi]) for pi in range(len(dedup))]
        s_const = [0.80 * np.sqrt(s_dom[pi]) + 0.20 * s_qd[pi] for pi in range(len(dedup))]
        results_by_enc[label] = per_query_mrr(s_const, dedup, u_idx)

    # Fix #1: Overlap-bin table
    print("\n=== FIX #1: OVERLAP-BIN TABLE (n=79, THRESHOLD-FREE) ===")
    bins = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)]
    print(f"  {'Overlap Bin':14s} {'n':>4s} {'BM25 MRR':>10s} {'const_BGE':>10s} {'const_MiniLM':>13s} {'BM25-BGE':>10s}")
    for lo, hi in bins:
        mask = (ov_vals >= lo) & (ov_vals < hi)
        if mask.sum() == 0:
            continue
        b_m = float(np.mean(mrr_bm25[mask]))
        cg_b = float(np.mean(results_by_enc["BGE-small"][mask]))
        cg_m = float(np.mean(results_by_enc["MiniLM-L6"][mask]))
        label_bin = f"[{lo:.1f}, {min(hi, 1.0):.1f}{']' if hi > 1 else ')'}"
        print(f"  {label_bin:14s} {int(mask.sum()):4d} {b_m:10.4f} {cg_b:10.4f} {cg_m:13.4f} {b_m - cg_b:+10.4f}")

    # Fix #2: Stratum-difference bootstrap (clustered by anchor PI)
    print("\n=== FIX #2: STRATUM-DIFFERENCE TEST (HIGH >= 0.50 MINUS LOW < 0.50, ANCHOR-CLUSTERED) ===")
    high_mask = ov_vals >= 0.50
    for label, mrr_const in results_by_enc.items():
        diff_vec = mrr_bm25 - mrr_const
        obs, lo, hi, p_val = cluster_stratum_diff_bootstrap(diff_vec, high_mask, anchor_ids)
        print(f"  BM25 - const_gate ({label:9s}):")
        print(f"    High-overlap (n={int(high_mask.sum())}): {np.mean(diff_vec[high_mask]):+.4f} | Low-overlap (n={int((~high_mask).sum())}): {np.mean(diff_vec[~high_mask]):+.4f}")
        print(f"    Stratum diff (High - Low) = {obs:+.4f} | 95% CI [{lo:+.4f}, {hi:+.4f}] | p = {p_val:.4f}")

    # Fix #3: Exploratory threshold sweep
    print("\n=== FIX #3: EXPLORATORY THRESHOLD SWEEP (BM25 vs const_gate_BGE) ===")
    for thr in (0.30, 0.50, 0.70, 1.01):
        mask = ov_vals < thr
        b_m = float(np.mean(mrr_bm25[mask]))
        cg_b = float(np.mean(results_by_enc["BGE-small"][mask]))
        name = "ALL (no filter)" if thr > 1 else f"overlap < {thr:.2f}"
        print(f"  {name:16s} (n={int(mask.sum()):2d}): BM25={b_m:.4f} | const_BGE={cg_b:.4f} | diff={b_m - cg_b:+.4f}")


if __name__ == "__main__":
    main()
