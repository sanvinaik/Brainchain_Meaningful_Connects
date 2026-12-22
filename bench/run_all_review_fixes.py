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


def cluster_boot_diff(vec: np.ndarray, mask: np.ndarray, anchor_ids: list[str], n_boot: int = 10_000, seed: int = 42):
    """Anchor-PI-clustered bootstrap for mean(vec[mask]) - mean(vec[~mask])."""
    rng = np.random.default_rng(seed)
    clusters = defaultdict(list)
    for i, a in enumerate(anchor_ids):
        clusters[a].append(i)
    keys = list(clusters.keys())
    n_c = len(keys)
    obs = float(np.mean(vec[mask]) - np.mean(vec[~mask]))
    boots = []
    for _ in range(n_boot):
        idx = []
        for s in rng.integers(0, n_c, size=n_c):
            idx.extend(clusters[keys[s]])
        idx = np.array(idx, dtype=np.int64)
        hm = mask[idx]
        if hm.sum() == 0 or (~hm).sum() == 0:
            continue
        boots.append(float(np.mean(vec[idx][hm]) - np.mean(vec[idx][~hm])))
    boots = np.array(boots)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = 2.0 * min(float(np.mean(boots <= 0)), float(np.mean(boots >= 0)))
    return obs, float(lo), float(hi), min(1.0, p)


def cluster_boot_mean(vec: np.ndarray, anchor_ids: list[str], n_boot: int = 10_000, seed: int = 42):
    """Anchor-PI-clustered bootstrap for mean(vec) within a single stratum."""
    rng = np.random.default_rng(seed)
    clusters = defaultdict(list)
    for i, a in enumerate(anchor_ids):
        clusters[a].append(i)
    keys = list(clusters.keys())
    n_c = len(keys)
    obs = float(np.mean(vec))
    boots = []
    for _ in range(n_boot):
        idx = []
        for s in rng.integers(0, n_c, size=n_c):
            idx.extend(clusters[keys[s]])
        boots.append(float(np.mean(vec[np.array(idx, dtype=np.int64)])))
    boots = np.array(boots)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = 2.0 * min(float(np.mean(boots <= 0)), float(np.mean(boots >= 0)))
    return obs, float(lo), float(hi), min(1.0, p)


def holm_bonferroni(p_dict: dict[str, float]) -> dict[str, float]:
    items = sorted(p_dict.items(), key=lambda x: x[1])
    m = len(items)
    adj = {}
    prev = 0.0
    for i, (k, p) in enumerate(items):
        val = min(1.0, max(prev, (m - i) * p))
        adj[k] = val
        prev = val
    return adj


def score_dataset(users, projects, enc_bge, enc_mini):
    user_ids = [u["user_id"] for u in users]
    u_idx = {uid: i for i, uid in enumerate(user_ids)}
    corpus = [tok((u.get("domain_text", "") + " " + u.get("skills_text", ""))) for u in users]
    bm25 = BM25Okapi(corpus)
    mrr_bm25 = per_query_mrr([bm25.get_scores(tok(p.get("title", "") + " " + p.get("sanitized_desc", ""))) for p in projects], projects, u_idx)

    out = {"BM25": mrr_bm25}
    for label, enc in [("const_BGE", enc_bge), ("const_MiniLM", enc_mini)]:
        ed = enc.encode([u.get("domain_text", "") for u in users], normalize_embeddings=True)
        es = enc.encode([u.get("skills_text", "") for u in users], normalize_embeddings=True)
        ep = enc.encode([p.get("title", "") + " " + p.get("sanitized_desc", "") for p in projects], normalize_embeddings=True)
        s_dom = [bcos(ed, ed[u_idx[p["anchor_user_id"]]]) for p in projects]
        s_qd = [bcos(es, ep[pi]) for pi in range(len(projects))]
        out[label] = per_query_mrr([0.80 * np.sqrt(s_dom[pi]) + 0.20 * s_qd[pi] for pi in range(len(projects))], projects, u_idx)
    return out, u_idx


def main():
    enc_bge = SentenceTransformer("BAAI/bge-small-en-v1.5")
    enc_mini = SentenceTransformer("all-MiniLM-L6-v2")

    # === REVIEW #1 FIX: v1 RAW (n=174) vs DEDUP (n=79) MRR IMPACT ===
    v1_users = [json.loads(l) for l in (DATA / "nih_users.jsonl").open(encoding="utf-8") if l.strip()]
    v1_raw_all = [json.loads(l) for l in (DATA / "nih_projects.jsonl").open(encoding="utf-8") if l.strip()]
    v1_u_idx = {u["user_id"]: i for i, u in enumerate(v1_users)}
    v1_raw = [p for p in v1_raw_all if p["anchor_user_id"] in v1_u_idx and any(c in v1_u_idx and c != p["anchor_user_id"] for c in p["collaborator_user_ids"])]
    by_core = defaultdict(list)
    for p in v1_raw:
        by_core[core_num(p["project_id"])].append(p)
    v1_dedup = [sorted(v, key=lambda x: x["project_id"])[0] for v in by_core.values()]

    m_raw, _ = score_dataset(v1_users, v1_raw, enc_bge, enc_mini)
    m_ded, _ = score_dataset(v1_users, v1_dedup, enc_bge, enc_mini)
    print(f"=== 1. v1 DEDUPLICATION IMPACT (RAW n={len(v1_raw)} vs DEDUP n={len(v1_dedup)}) ===")
    for k in ["BM25", "const_BGE", "const_MiniLM"]:
        r_m, d_m = float(np.mean(m_raw[k])), float(np.mean(m_ded[k]))
        print(f"  {k:13s}: raw={r_m:.4f} | dedup={d_m:.4f} | diff(raw-dedup)={r_m-d_m:+.4f}")

    # === LOAD v2 (n=111) ===
    v2_users = [json.loads(l) for l in (DATA / "nih_v2_users.jsonl").open(encoding="utf-8") if l.strip()]
    v2_proj = [json.loads(l) for l in (DATA / "nih_v2_projects.jsonl").open(encoding="utf-8") if l.strip()]
    m_v2, u_idx = score_dataset(v2_users, v2_proj, enc_bge, enc_mini)
    anchors = [p["anchor_user_id"] for p in v2_proj]

    prior_flag = np.array([
        any(c in set(v2_users[u_idx[p["anchor_user_id"]]].get("prior_co_pi_ids", [])) for c in p["collaborator_user_ids"])
        for p in v2_proj
    ], dtype=bool)
    ov_vals = np.array([
        (max(len(set(tok(p.get("title", ""))) & set(tok(v2_users[u_idx[c]].get("domain_text", "")))) / len(set(tok(p.get("title", ""))))
             for c in [c for c in p["collaborator_user_ids"] if c in u_idx and c != p["anchor_user_id"]])
         if tok(p.get("title", "")) else 0.0)
        for p in v2_proj
    ], dtype=np.float64)
    ov_high = ov_vals >= 0.50

    # === REVIEW #1 FIX: PER-METHOD CIs (PRIOR vs NO PRIOR) ===
    print("\n=== 2. v2 PER-METHOD GAP (PRIOR NIH CO-PI minus NO PRIOR NIH GRANT, ANCHOR-CLUSTERED) ===")
    for k in ["BM25", "const_BGE", "const_MiniLM"]:
        obs, lo, hi, p = cluster_boot_diff(m_v2[k], prior_flag, anchors)
        print(f"  {k:13s}: Prior={np.mean(m_v2[k][prior_flag]):.4f} | NoPrior={np.mean(m_v2[k][~prior_flag]):.4f} | diff={obs:+.4f} [{lo:+.4f}, {hi:+.4f}] | p={p:.4f}")

    # === REVIEW #5 FIX: WITHIN-STRATUM CONTRAST (NO PRIOR NIH GRANT, n=69) ===
    print("\n=== 3. v2 WITHIN-STRATUM CONTRAST (NO PRIOR NIH GRANT, n=69) ===")
    np_idx = np.where(~prior_flag)[0]
    np_anchors = [anchors[i] for i in np_idx]
    for k in ["const_BGE", "const_MiniLM"]:
        diff_np = (m_v2["BM25"] - m_v2[k])[np_idx]
        obs, lo, hi, p = cluster_boot_mean(diff_np, np_anchors)
        print(f"  BM25 - {k:12s} (n={len(np_idx)}): {obs:+.4f} [{lo:+.4f}, {hi:+.4f}] | p={p:.4f}")

    # === REVIEW #5 FIX: HOLM-BONFERRONI ON INTERACTION TESTS ===
    print("\n=== 4. v2 INTERACTION TESTS (PRIOR - NO PRIOR ON BM25 - DENSE, HOLM-CORRECTED) ===")
    raw_p = {}
    stats = {}
    for k in ["const_BGE", "const_MiniLM"]:
        obs, lo, hi, p = cluster_boot_diff(m_v2["BM25"] - m_v2[k], prior_flag, anchors)
        raw_p[k] = p
        stats[k] = (obs, lo, hi, p)
    adj_p = holm_bonferroni(raw_p)
    for k in ["const_BGE", "const_MiniLM"]:
        obs, lo, hi, p = stats[k]
        print(f"  BM25 - {k:12s}: interaction={obs:+.4f} [{lo:+.4f}, {hi:+.4f}] | p={p:.4f} | Holm p={adj_p[k]:.4f}")

    # === REVIEW #5 FIX: 2x2 TABLE (PRIOR TIE x TITLE OVERLAP >= 0.50) ===
    print("\n=== 5. v2 2x2 TABLE: PRIOR NIH TIE x TITLE OVERLAP >= 0.50 ===")
    for p_label, pm in [("No Prior NIH Grant", ~prior_flag), ("Prior NIH Co-PI   ", prior_flag)]:
        for o_label, om in [("ov < 0.50 ", ~ov_high), ("ov >= 0.50", ov_high)]:
            cell = pm & om
            if cell.sum() == 0:
                continue
            print(f"  {p_label} | {o_label} (n={int(cell.sum()):2d}): BM25={np.mean(m_v2['BM25'][cell]):.4f} | BGE={np.mean(m_v2['const_BGE'][cell]):.4f} | MiniLM={np.mean(m_v2['const_MiniLM'][cell]):.4f}")


if __name__ == "__main__":
    main()
