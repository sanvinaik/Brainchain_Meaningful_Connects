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


def per_query_metrics(score_list, projects, u_idx):
    mrrs, r5s = [], []
    for p, sc in zip(projects, score_list):
        ai = u_idx[p["anchor_user_id"]]
        targets = {u_idx[c] for c in p["collaborator_user_ids"] if c in u_idx and c != p["anchor_user_id"]}
        order = [i for i in np.argsort(-sc) if i != ai]
        rank = next((r for r, idx in enumerate(order, 1) if idx in targets), None)
        mrrs.append(1.0 / rank if rank else 0.0)
        r5s.append(1.0 if (rank and rank <= 5) else 0.0)
    return np.array(mrrs, dtype=np.float64), np.array(r5s, dtype=np.float64)


def rrf_fuse(s1: np.ndarray, s2: np.ndarray, ai: int, k: int = 60) -> np.ndarray:
    out = np.zeros_like(s1, dtype=np.float64)
    for sc in (s1, s2):
        order = [i for i in np.argsort(-sc) if i != ai]
        for r, idx in enumerate(order, 1):
            out[idx] += 1.0 / (k + r)
    out[ai] = -1.0
    return out


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42):
    rng = np.random.default_rng(seed)
    diff = a - b
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    obs = float(diff.mean())
    lo, hi = np.percentile(means, [2.5, 97.5])
    p = float(2.0 * min((means <= 0).mean(), (means >= 0).mean()))
    return obs, float(lo), float(hi), min(p, 1.0)


def main() -> None:
    users = [json.loads(l) for l in (DATA / "nih_users.jsonl").open(encoding="utf-8") if l.strip()]
    projects_all = [json.loads(l) for l in (DATA / "nih_projects.jsonl").open(encoding="utf-8") if l.strip()]
    user_ids = [u["user_id"] for u in users]
    u_idx = {uid: i for i, uid in enumerate(user_ids)}

    by_core = defaultdict(list)
    for p in projects_all:
        a = p["anchor_user_id"]
        t = [c for c in p["collaborator_user_ids"] if c in u_idx and c != a]
        if a in u_idx and t:
            by_core[core_num(p["project_id"])].append(p)
    dedup = [sorted(v, key=lambda x: x["project_id"])[0] for v in by_core.values()]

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

    full_user_texts = [(u.get("domain_text", "") + " " + u.get("skills_text", "")).strip() for u in users]
    proj_texts = [(p.get("title", "") + " " + p.get("sanitized_desc", "")).strip() for p in dedup]

    bm25 = BM25Okapi([tok(t) for t in full_user_texts])
    s_bm25 = [bm25.get_scores(tok(t)) for t in proj_texts]

    for enc_name in ["sentence-transformers/all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5"]:
        print(f"\n==================================================================")
        print(f"ENCODER: {enc_name}")
        print(f"==================================================================")
        enc = SentenceTransformer(enc_name)
        ed = enc.encode([u.get("domain_text", "") for u in users], normalize_embeddings=True, show_progress_bar=False)
        es = enc.encode([u.get("skills_text", "") for u in users], normalize_embeddings=True, show_progress_bar=False)
        ef = enc.encode(full_user_texts, normalize_embeddings=True, show_progress_bar=False)
        ep = enc.encode(proj_texts, normalize_embeddings=True, show_progress_bar=False)

        s_dom = [bcos(ed, ed[u_idx[p["anchor_user_id"]]]) for p in dedup]
        s_qd_full = [bcos(ef, ep[pi]) for pi in range(len(dedup))]
        s_const = [0.80 * np.sqrt(s_dom[pi]) + 0.20 * bcos(es, ep[pi]) for pi in range(len(dedup))]
        s_rrf = [rrf_fuse(s_bm25[pi], s_qd_full[pi], u_idx[dedup[pi]["anchor_user_id"]]) for pi in range(len(dedup))]

        methods = [
            ("bm25_full", s_bm25),
            ("rrf_bm25_qd", s_rrf),
            ("constant_gate", s_const),
            ("query_dense", s_qd_full),
            ("domain_only", s_dom),
        ]

        for label, idxs in [("DEDUP ALL (n=79)", list(range(len(dedup)))), (f"DEDUP LOW-OVERLAP <0.50 (n={len(low_idx)})", low_idx)]:
            sub_p = [dedup[i] for i in idxs]
            print(f"\n--- {label} ---")
            mrr_map = {}
            for name, sl in methods:
                mrrs, r5s = per_query_metrics([sl[i] for i in idxs], sub_p, u_idx)
                mrr_map[name] = mrrs
                print(f"  {name:14s}: MRR={mrrs.mean():.4f} | R@5={r5s.mean()*100:5.2f}%")

            print("  Paired Bootstrap (10k, MRR):")
            for a, b in [("bm25_full", "constant_gate"), ("bm25_full", "query_dense"), ("rrf_bm25_qd", "bm25_full"), ("rrf_bm25_qd", "constant_gate")]:
                obs, lo, hi, p = paired_bootstrap(mrr_map[a], mrr_map[b])
                print(f"    {a} - {b}: dMRR={obs:+.4f} [{lo:+.4f}, {hi:+.4f}] p={p:.4f}")


if __name__ == "__main__":
    main()
