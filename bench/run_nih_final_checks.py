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


def mmr_rank(rel: np.ndarray, sim_mat: np.ndarray, k: int = 5, lam: float = 0.7) -> list[int]:
    selected = []
    candidates = set(np.where(rel > -1e8)[0].tolist())
    while len(selected) < k and candidates:
        best_idx, best_val = None, -1e9
        for c in candidates:
            div_pen = max(sim_mat[c, s] for s in selected) if selected else 0.0
            val = lam * rel[c] - (1.0 - lam) * div_pen
            if val > best_val:
                best_val = val
                best_idx = c
        selected.append(best_idx)
        candidates.remove(best_idx)
    return selected


def paired_bootstrap_ci(diff: np.ndarray, n_boot: int = 10000, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = len(diff)
    means = np.array([diff[rng.integers(0, n, size=n)].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    p_val = min(float(2.0 * min((means <= 0).mean(), (means >= 0).mean())), 1.0)
    return float(diff.mean()), float(lo), float(hi), p_val


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running_max = max(running_max, val)
        adj[idx] = min(running_max, 1.0)
    return adj.tolist()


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

    # Lineage proxy: fraction of test grant title tokens appearing in co-PI's prior domain_text
    # (which concatenates prior grant titles).
    user_dom_sets = [set(tok(d)) for d in domain_texts]
    valid_all, valid_clean = [], []
    overlaps = []
    for pi, p in enumerate(projects):
        a = p["anchor_user_id"]
        targets = [u2i[c] for c in p["collaborator_user_ids"] if c in u2i and c != a]
        if a not in u2i or not targets:
            continue
        valid_all.append(pi)
        qt = set(tok(proj_titles[pi]))
        if not qt:
            max_ov = 0.0
        else:
            max_ov = max(len(qt & user_dom_sets[ti]) / len(qt) for ti in targets)
        overlaps.append(max_ov)
        if max_ov < 0.50:
            valid_clean.append(pi)

    print(f"[load] {N} investigators, {len(valid_all)} valid grants")
    print(f"[lineage proxy] Test-title token overlap with co-PI domain_text: "
          f"mean={np.mean(overlaps):.3f}, >=0.50 flagged={len(valid_all)-len(valid_clean)} grants, "
          f"clean subset={len(valid_clean)} grants")

    # BM25 index over full_texts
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

    bm25_title_mat = np.array([bm25(t) for t in proj_titles])
    bm25_desc_mat = np.array([bm25(d) for d in proj_descs])
    bm25_full_mat = np.array([bm25(f"{t} {d}") for t, d in zip(proj_titles, proj_descs)])

    for subset_name, idxs in [("ALL GRANTS", valid_all), ("CLEAN (title overlap < 0.50)", valid_clean)]:
        print(f"\n{'='*74}")
        print(f"SUBSET: {subset_name} (n={len(idxs)})")
        print(f"{'='*74}")
        for name, mat in [
            ("bm25_title", bm25_title_mat),
            ("bm25_desc", bm25_desc_mat),
            ("bm25_full", bm25_full_mat),
        ]:
            h5, rrs = eval_per_grant(idxs, projects, u2i, lambda pi, ai, m=mat: m[pi])
            print(f"  {name:20s} | Recall@5={h5.mean()*100:5.2f}% | MRR={rrs.mean():.4f}")

    # Encoder runs on ALL and CLEAN subsets
    for enc in ["sentence-transformers/all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5"]:
        print(f"\n{'='*74}")
        print(f"ENCODER: {enc}")
        print(f"{'='*74}")
        m = SentenceTransformer(enc)
        ed = m.encode(domain_texts, normalize_embeddings=True, show_progress_bar=False)
        es = m.encode(skill_texts, normalize_embeddings=True, show_progress_bar=False)
        vf = m.encode(full_texts, normalize_embeddings=True, show_progress_bar=False)
        ep = m.encode(proj_descs, normalize_embeddings=True, show_progress_bar=False)
        vsim_mat = np.clip((1.0 + (vf @ vf.T)) * 0.5, 0.0, 1.0)
        full_s = np.clip((1.0 + (es @ es.T)) * 0.5, 0.0, 1.0)
        rand_s = full_s[np.triu_indices(N, k=1)]

        # Extended q curve with 95% bootstrap bands on ALL grants
        print("\n--- Gaussian Curve with 95% Bootstrap Bands (ALL grants) ---")
        for q in [80, 90, 95, 98, 99, 99.5, 99.9, 100]:
            mu = float(np.percentile(rand_s, q))
            h5, rrs = eval_per_grant(
                valid_all, projects, u2i,
                lambda pi, ai, mu=mu: 0.80 * np.sqrt(np.clip(bcos(ed, ed[ai]) * gaussian(bcos(es, es[ai]), mu), 0.0, 1.0)) + 0.20 * bcos(es, ep[pi]),
            )
            rng = np.random.default_rng(42)
            boots = np.array([rrs[rng.integers(0, len(rrs), len(rrs))].mean() for _ in range(2000)])
            lo, hi = np.percentile(boots, [2.5, 97.5])
            z = (mu - rand_s.mean()) / rand_s.std()
            print(f"  q={q:5.1f}% (mu={mu:.4f}, z={z:+.2f}) | R@5={h5.mean()*100:5.2f}% | MRR={rrs.mean():.4f} [{lo:.4f}, {hi:.4f}]")

        # Head-to-head + paired bootstraps + Holm correction vs bm25_full on ALL grants
        def fn_dense(pi, ai): return vf @ vf[ai]
        def fn_qdense(pi, ai): return vf @ ep[pi]
        def fn_dom(pi, ai): return bcos(ed, ed[ai])
        def fn_const(pi, ai): return 0.80 * np.sqrt(bcos(ed, ed[ai])) + 0.20 * bcos(es, ep[pi])
        def fn_rrf(pi, ai): return rrf_score(bm25_full_mat[pi], vf @ ep[pi], ai)
        def fn_mmr(pi, ai):
            rel = (vf @ vf[ai]).copy(); rel[ai] = -1e9
            top5 = mmr_rank(rel, vsim_mat, k=5, lam=0.7)
            sc = np.full(N, -1e9)
            for r, idx in enumerate(top5):
                sc[idx] = 100.0 - r
            rest = [i for i in np.argsort(-rel) if i != ai and i not in top5]
            for r, idx in enumerate(rest):
                sc[idx] = 50.0 - r * 1e-3
            return sc

        b_h5, b_mrr = eval_per_grant(valid_all, projects, u2i, lambda pi, ai: bm25_full_mat[pi])
        methods = [
            ("rrf_bm25_dense", fn_rrf),
            ("constant_gate", fn_const),
            ("query_dense", fn_qdense),
            ("domain_only", fn_dom),
            ("dense_cosine", fn_dense),
            ("mmr", fn_mmr),
        ]
        raw_ps, rows = [], []
        print(f"\n--- Paired Bootstrap vs bm25_full (MRR={b_mrr.mean():.4f}, R@5={b_h5.mean()*100:5.2f}%, ALL grants) ---")
        for name, fn in methods:
            h5, mrr = eval_per_grant(valid_all, projects, u2i, fn)
            dm, lo, hi, pm = paired_bootstrap_ci(b_mrr - mrr)
            raw_ps.append(pm)
            rows.append((name, h5.mean() * 100, mrr.mean(), dm, lo, hi, pm))
        adj_ps = holm_bonferroni(raw_ps)
        for (name, r5, mrr, dm, lo, hi, pm), padj in zip(rows, adj_ps):
            print(f"  {name:16s} | R@5={r5:5.2f}% | MRR={mrr:.4f} | bm25-m dMRR={dm:+.4f} [{lo:+.4f},{hi:+.4f}] (p={pm:.4f}, Holm={padj:.4f})")

        # Quick check on CLEAN subset (title overlap < 0.50)
        cb_h5, cb_mrr = eval_per_grant(valid_clean, projects, u2i, lambda pi, ai: bm25_full_mat[pi])
        cc_h5, cc_mrr = eval_per_grant(valid_clean, projects, u2i, fn_const)
        cq_h5, cq_mrr = eval_per_grant(valid_clean, projects, u2i, fn_qdense)
        cr_h5, cr_mrr = eval_per_grant(valid_clean, projects, u2i, fn_rrf)
        print(f"\n--- CLEAN Subset (n={len(valid_clean)}, title overlap < 0.50) ---")
        print(f"  bm25_full        | R@5={cb_h5.mean()*100:5.2f}% | MRR={cb_mrr.mean():.4f}")
        print(f"  rrf_bm25_dense   | R@5={cr_h5.mean()*100:5.2f}% | MRR={cr_mrr.mean():.4f}")
        print(f"  constant_gate    | R@5={cc_h5.mean()*100:5.2f}% | MRR={cc_mrr.mean():.4f}")
        print(f"  query_dense      | R@5={cq_h5.mean()*100:5.2f}% | MRR={cq_mrr.mean():.4f}")


if __name__ == "__main__":
    main()