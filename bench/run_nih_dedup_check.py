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


def eval_scores(score_list, projects, user_ids, u_idx):
    mrrs, r5s = [], []
    for p, sc in zip(projects, score_list):
        ai = u_idx[p["anchor_user_id"]]
        targets = {u_idx[c] for c in p["collaborator_user_ids"] if c in u_idx and c != p["anchor_user_id"]}
        order = [i for i in np.argsort(-sc) if i != ai]
        rank = next((r for r, idx in enumerate(order, 1) if idx in targets), None)
        mrrs.append(1.0 / rank if rank else 0.0)
        r5s.append(1.0 if (rank and rank <= 5) else 0.0)
    return float(np.mean(mrrs)), float(np.mean(r5s))


def rrf_fuse(s1: np.ndarray, s2: np.ndarray, ai: int, k: int = 60) -> np.ndarray:
    out = np.zeros_like(s1, dtype=np.float64)
    for sc in (s1, s2):
        order = [i for i in np.argsort(-sc) if i != ai]
        for r, idx in enumerate(order, 1):
            out[idx] += 1.0 / (k + r)
    out[ai] = -1.0
    return out


def main() -> None:
    users = [json.loads(l) for l in (DATA / "nih_users.jsonl").open(encoding="utf-8") if l.strip()]
    projects_all = [json.loads(l) for l in (DATA / "nih_projects.jsonl").open(encoding="utf-8") if l.strip()]
    user_ids = [u["user_id"] for u in users]
    u_idx = {uid: i for i, uid in enumerate(user_ids)}

    # Keep only 1 record per unique core project (the earliest/lowest suffix year)
    by_core = defaultdict(list)
    for p in projects_all:
        a = p["anchor_user_id"]
        t = [c for c in p["collaborator_user_ids"] if c in u_idx and c != a]
        if a in u_idx and t:
            by_core[core_num(p["project_id"])].append(p)
    dedup = [sorted(v, key=lambda x: x["project_id"])[0] for v in by_core.values()]

    # Title-token overlap flag inside the deduplicated n=79 set
    ov_vals = []
    for p in dedup:
        qt = set(tok(p.get("title", "")))
        targets = [c for c in p["collaborator_user_ids"] if c in u_idx and c != p["anchor_user_id"]]
        if not qt:
            ov = 0.0
        else:
            ov = max(len(qt & set(tok(users[u_idx[c]].get("domain_text", "")))) / len(qt) for c in targets)
        ov_vals.append(ov)
    ov_vals = np.array(ov_vals)
    low_idx = [i for i, v in enumerate(ov_vals) if v < 0.50]

    print(f"Deduplicated core projects: n={len(dedup)} | Low-overlap (<0.50): n={len(low_idx)} | Flagged (>=0.50): {len(dedup)-len(low_idx)}")

    # BM25 over user domain + skills text
    corpus = [tok((u.get("domain_text", "") + " " + u.get("skills_text", ""))) for u in users]
    bm25 = BM25Okapi(corpus)
    s_bm25 = [bm25.get_scores(tok(p.get("title", "") + " " + p.get("sanitized_desc", ""))) for p in dedup]

    # Dense check with all-MiniLM-L6-v2
    enc = SentenceTransformer("all-MiniLM-L6-v2")
    ed = enc.encode([u.get("domain_text", "") for u in users], normalize_embeddings=True)
    es = enc.encode([u.get("skills_text", "") for u in users], normalize_embeddings=True)
    ep = enc.encode([p.get("title", "") + " " + p.get("sanitized_desc", "") for p in dedup], normalize_embeddings=True)

    s_dom = [bcos(ed, ed[u_idx[p["anchor_user_id"]]]) for p in dedup]
    s_qd = [bcos(es, ep[pi]) for pi in range(len(dedup))]
    s_const = [0.80 * np.sqrt(s_dom[pi]) + 0.20 * s_qd[pi] for pi in range(len(dedup))]
    s_rrf = [rrf_fuse(s_bm25[pi], s_qd[pi], u_idx[dedup[pi]["anchor_user_id"]]) for pi in range(len(dedup))]

    print("\n=== DEDUPLICATED CORE PROJECTS (n=79, MiniLM) ===")
    for name, sl in [("bm25_full", s_bm25), ("rrf_bm25_qd", s_rrf), ("constant_gate", s_const), ("query_dense", s_qd), ("domain_only", s_dom)]:
        m, r5 = eval_scores(sl, dedup, user_ids, u_idx)
        print(f"  {name:14s}: MRR={m:.4f} | R@5={r5*100:.2f}%")

    dedup_low = [dedup[i] for i in low_idx]
    print(f"\n=== DEDUPLICATED + LOW OVERLAP <0.50 (n={len(dedup_low)}, MiniLM) ===")
    for name, sl in [("bm25_full", s_bm25), ("rrf_bm25_qd", s_rrf), ("constant_gate", s_const), ("query_dense", s_qd), ("domain_only", s_dom)]:
        m, r5 = eval_scores([sl[i] for i in low_idx], dedup_low, user_ids, u_idx)
        print(f"  {name:14s}: MRR={m:.4f} | R@5={r5*100:.2f}%")


if __name__ == "__main__":
    main()
