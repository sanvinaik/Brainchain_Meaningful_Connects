import json
import math
import re
from collections import Counter
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer

DATA = Path("bench/data")
USERS_PATH = DATA / "nih_users.jsonl"
PROJECTS_PATH = DATA / "nih_projects.jsonl"
STOP = {
    "the", "and", "for", "with", "from", "that", "this", "are", "was", "were",
    "into", "over", "under", "using", "based", "study", "project", "summary",
    "grant", "nih", "research", "aim", "aims", "specific", "data", "analysis",
    "of", "in", "to", "a", "an", "on", "by", "as", "at", "is", "be", "or",
}


def tok(s: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", (s or "").lower()) if len(w) > 2 and w not in STOP]


def bcos(mat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    return np.clip((1.0 + (mat @ vec)) * 0.5, 0.0, 1.0)


def gaussian(s_sim: np.ndarray, mu_s: float, sigma_s: float = 0.20) -> np.ndarray:
    return np.exp(-((s_sim - mu_s) ** 2) / (2.0 * (sigma_s ** 2)))


def rrf_score(s1: np.ndarray, s2: np.ndarray, ai: int, k: int = 60) -> np.ndarray:
    a1, a2 = s1.copy(), s2.copy()
    a1[ai] = -1e9
    a2[ai] = -1e9
    r1 = np.empty(len(s1), dtype=np.float64)
    r2 = np.empty(len(s2), dtype=np.float64)
    r1[np.argsort(-a1)] = np.arange(1, len(s1) + 1)
    r2[np.argsort(-a2)] = np.arange(1, len(s2) + 1)
    out = 1.0 / (k + r1) + 1.0 / (k + r2)
    out[ai] = -1e9
    return out


def paired_bootstrap_ci(diff: np.ndarray, n_boot: int = 10000, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = len(diff)
    means = np.array([diff[rng.integers(0, n, size=n)].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    p_val = min(float(2.0 * min((means <= 0).mean(), (means >= 0).mean())), 1.0)
    return float(diff.mean()), float(lo), float(hi), p_val


def eval_per_grant(indices, projects, u2i, score_fn):
    h5, rrs = [], []
    for pi in indices:
        p = projects[pi]
        a = p["anchor_user_id"]
        targets = {u2i[c] for c in p["collaborator_user_ids"] if c in u2i and c != a}
        if a not in u2i or not targets:
            continue
        ai = u2i[a]
        sc = score_fn(pi, ai).copy()
        sc[ai] = -1e9
        ranked = np.argsort(-sc)
        h5.append(1.0 if (targets & set(ranked[:5].tolist())) else 0.0)
        rr = 0.0
        for rnk, idx in enumerate(ranked, start=1):
            if idx in targets:
                rr = 1.0 / rnk
                break
        rrs.append(rr)
    return np.array(h5), np.array(rrs)


def main() -> None:
    users = [json.loads(l) for l in USERS_PATH.open(encoding="utf-8") if l.strip()]
    projects = [json.loads(l) for l in PROJECTS_PATH.open(encoding="utf-8") if l.strip()]
    u2i = {u["user_id"]: i for i, u in enumerate(users)}
    N = len(users)

    domain_texts = [u.get("domain_text") or u.get("primary_field") or "" for u in users]
    skill_texts = [u.get("skills_text") or "" for u in users]
    full_texts = [f"{d} | {s}" for d, s in zip(domain_texts, skill_texts)]
    proj_titles = [p.get("title") or "" for p in projects]
    proj_descs = [p.get("sanitized_desc") or "" for p in projects]

    user_dom_sets = [set(tok(d)) for d in domain_texts]
    valid_all = []
    ov_map = {}
    for pi, p in enumerate(projects):
        a = p["anchor_user_id"]
        targets = [u2i[c] for c in p["collaborator_user_ids"] if c in u2i and c != a]
        if a not in u2i or not targets:
            continue
        valid_all.append(pi)
        qt = set(tok(proj_titles[pi]))
        ov_map[pi] = 0.0 if not qt else max(len(qt & user_dom_sets[ti]) / len(qt) for ti in targets)

    # BM25 index
    docs = [tok(t) for t in full_texts]
    avgdl = float(np.mean([len(d) for d in docs]))
    df = Counter()
    tfs = [Counter(d) for d in docs]
    for tf in tfs:
        for w in tf:
            df[w] += 1

    def bm25(query_text: str, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        q = tok(query_text)
        scores = np.zeros(N, dtype=np.float64)
        for i, tf in enumerate(tfs):
            dl = len(docs[i])
            s = 0.0
            for w in q:
                if w not in tf:
                    continue
                idf = math.log(1.0 + (N - df[w] + 0.5) / (df[w] + 0.5))
                s += idf * (tf[w] * (k1 + 1.0)) / (tf[w] + k1 * (1.0 - b + b * dl / avgdl))
            scores[i] = s
        return scores

    bm25_full_mat = np.array([bm25(f"{t} {d}") for t, d in zip(proj_titles, proj_descs)])

    thresholds = [0.30, 0.50, 0.70, 1.01]
    low_ov_50 = [pi for pi in valid_all if ov_map[pi] < 0.50]

    for enc in ["sentence-transformers/all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5"]:
        print(f"\n{'='*76}\nENCODER: {enc}\n{'='*76}")
        m = SentenceTransformer(enc)
        ed = m.encode(domain_texts, normalize_embeddings=True, show_progress_bar=False)
        es = m.encode(skill_texts, normalize_embeddings=True, show_progress_bar=False)
        vf = m.encode(full_texts, normalize_embeddings=True, show_progress_bar=False)
        ep = m.encode(proj_descs, normalize_embeddings=True, show_progress_bar=False)
        full_s = np.clip((1.0 + (es @ es.T)) * 0.5, 0.0, 1.0)
        rand_s = full_s[np.triu_indices(N, k=1)]

        def fn_bm25(pi, ai): return bm25_full_mat[pi]
        def fn_rrf(pi, ai): return rrf_score(bm25_full_mat[pi], vf @ ep[pi], ai)
        def fn_const(pi, ai): return 0.80 * np.sqrt(bcos(ed, ed[ai])) + 0.20 * bcos(es, ep[pi])
        def fn_qdense(pi, ai): return vf @ ep[pi]
        def fn_dom(pi, ai): return bcos(ed, ed[ai])

        # 1. Threshold sensitivity table
        print("\n--- Overlap-Threshold Sensitivity (same subset for every method) ---")
        for thr in thresholds:
            idxs = [pi for pi in valid_all if ov_map[pi] < thr]
            lbl = "ALL" if thr > 1.0 else f"<{thr:.1f}"
            bh5, bmrr = eval_per_grant(idxs, projects, u2i, fn_bm25)
            rh5, rmrr = eval_per_grant(idxs, projects, u2i, fn_rrf)
            ch5, cmrr = eval_per_grant(idxs, projects, u2i, fn_const)
            qh5, qmrr = eval_per_grant(idxs, projects, u2i, fn_qdense)
            dh5, dmrr = eval_per_grant(idxs, projects, u2i, fn_dom)
            print(f"  ov {lbl:4s} (n={len(idxs):3d}) | "
                  f"BM25={bmrr.mean():.3f} ({bh5.mean()*100:4.1f}%) | "
                  f"RRF={rmrr.mean():.3f} ({rh5.mean()*100:4.1f}%) | "
                  f"const={cmrr.mean():.3f} ({ch5.mean()*100:4.1f}%) | "
                  f"qdense={qmrr.mean():.3f} ({qh5.mean()*100:4.1f}%) | "
                  f"dom={dmrr.mean():.3f}")

        # 2. Paired bootstrap CIs on low-overlap (<0.50) subset
        print(f"\n--- Paired Bootstraps on LOW-OVERLAP (<0.50, n={len(low_ov_50)}) ---")
        bh5, bmrr = eval_per_grant(low_ov_50, projects, u2i, fn_bm25)
        rh5, rmrr = eval_per_grant(low_ov_50, projects, u2i, fn_rrf)
        ch5, cmrr = eval_per_grant(low_ov_50, projects, u2i, fn_const)
        for label, d_mrr, d_r5 in [
            ("bm25 - constant_gate", bmrr - cmrr, (bh5 - ch5) * 100),
            ("rrf  - bm25", rmrr - bmrr, (rh5 - bh5) * 100),
            ("rrf  - constant_gate", rmrr - cmrr, (rh5 - ch5) * 100),
        ]:
            mm, mlo, mhi, mp = paired_bootstrap_ci(d_mrr)
            rm, rlo, rhi, rp = paired_bootstrap_ci(d_r5)
            print(f"  {label:20s} | dMRR={mm:+.4f} [{mlo:+.4f},{mhi:+.4f}] p={mp:.4f} | "
                  f"dR@5={rm:+.2f} pp [{rlo:+.2f},{rhi:+.2f}] p={rp:.4f}")

        # 3. Gaussian curve on LOW-OVERLAP (<0.50) subset
        print(f"\n--- Gaussian Curve on LOW-OVERLAP (<0.50, n={len(low_ov_50)}) ---")
        for q in [80, 90, 95, 98, 99, 99.5, 99.9, 100]:
            mu = float(np.percentile(rand_s, q))
            h5, rrs = eval_per_grant(
                low_ov_50, projects, u2i,
                lambda pi, ai, mu=mu: 0.80 * np.sqrt(np.clip(bcos(ed, ed[ai]) * gaussian(bcos(es, es[ai]), mu), 0.0, 1.0)) + 0.20 * bcos(es, ep[pi]),
            )
            rng = np.random.default_rng(42)
            boots = np.array([rrs[rng.integers(0, len(rrs), len(rrs))].mean() for _ in range(2000)])
            lo, hi = np.percentile(boots, [2.5, 97.5])
            print(f"  q={q:5.1f}% (mu={mu:.4f}) | R@5={h5.mean()*100:5.2f}% | MRR={rrs.mean():.4f} [{lo:.4f}, {hi:.4f}]")


if __name__ == "__main__":
    main()