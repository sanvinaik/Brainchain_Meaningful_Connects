import json
import math
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer

DATA = Path("bench/data")
USERS_PATH = DATA / "nih_users.jsonl"
PROJECTS_PATH = DATA / "nih_projects.jsonl"
ENCODERS = [
    "sentence-transformers/all-MiniLM-L6-v2",
    "BAAI/bge-small-en-v1.5",
]


def bcos(mat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    return np.clip((1.0 + (mat @ vec)) * 0.5, 0.0, 1.0)


def gaussian(s_sim: np.ndarray, mu_s: float, sigma_s: float) -> np.ndarray:
    return np.exp(-((s_sim - mu_s) ** 2) / (2.0 * (sigma_s ** 2)))


def mmr_rank(rel: np.ndarray, sim_mat: np.ndarray, k: int = 5, lam: float = 0.7) -> list[int]:
    """Greedy Maximal Marginal Relevance top-k selection."""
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


def score_projects(
    indices,
    projects,
    u2i,
    ed,
    es,
    vs,
    ep,
    mode: str,
    mu_s: float = 0.88,
    sigma_s: float = 0.20,
    gamma: float = 0.20,
    rng=None,
    vsim_mat=None,
):
    hits5, rrs = [], []
    for pi in indices:
        p = projects[pi]
        a = p["anchor_user_id"]
        targets = {u2i[c] for c in p["collaborator_user_ids"] if c in u2i and c != a}
        if a not in u2i or not targets:
            continue
        ai = u2i[a]
        d_sim = bcos(ed, ed[ai])
        s_sim = bcos(es, es[ai])
        t_fit = bcos(es, ep[pi])

        if mode == "dense_cosine":
            scores = vs @ vs[ai]
        elif mode == "domain_only":
            scores = d_sim.copy()
        elif mode == "constant_gate":
            # Same factored formula as BrainChain, but skill gate is flat (= 1.0)
            scores = (1.0 - gamma) * np.sqrt(np.clip(d_sim * 1.0, 0.0, 1.0)) + gamma * t_fit
        elif mode == "random_filtered_dom":
            # Take top 25% by domain similarity, then rank randomly
            scores = np.full(len(ed), -1e9)
            cand = np.argsort(-d_sim)
            cand = [c for c in cand if c != ai][: max(10, len(ed) // 4)]
            perm = rng.permutation(len(cand))
            for r, c in enumerate(cand):
                scores[c] = float(perm[r])
        elif mode == "mmr":
            rel = (vs @ vs[ai]).copy()
            rel[ai] = -1e9
            top5 = mmr_rank(rel, vsim_mat, k=5, lam=0.7)
            rest = [i for i in np.argsort(-rel) if i != ai and i not in top5]
            ranked = np.array(top5 + rest)
            hits5.append(1.0 if (targets & set(top5)) else 0.0)
            rr = 0.0
            for rank, idx in enumerate(ranked, start=1):
                if idx in targets:
                    rr = 1.0 / rank
                    break
            rrs.append(rr)
            continue
        else:
            scores = (1.0 - gamma) * np.sqrt(np.clip(d_sim * gaussian(s_sim, mu_s, sigma_s), 0.0, 1.0)) + gamma * t_fit

        scores[ai] = -1e9
        ranked = np.argsort(-scores)
        top5 = set(ranked[:5].tolist())
        hits5.append(1.0 if (targets & top5) else 0.0)
        rr = 0.0
        for rank, idx in enumerate(ranked, start=1):
            if idx in targets:
                rr = 1.0 / rank
                break
        rrs.append(rr)
    return np.array(hits5), np.array(rrs)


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


def run_for_encoder(model_name: str, users: list[dict], projects: list[dict], u2i: dict):
    print(f"\n{'='*72}")
    print(f"ENCODER: {model_name}")
    print(f"{'='*72}")
    model = SentenceTransformer(model_name)

    domain_texts = [u.get("domain_text") or u.get("primary_field") or "" for u in users]
    skill_texts = [u.get("skills_text") or "" for u in users]
    self_texts = [f"{d} | {s}" for d, s in zip(domain_texts, skill_texts)]
    proj_texts = [p.get("sanitized_desc") or p.get("title") or "" for p in projects]

    ed = model.encode(domain_texts, normalize_embeddings=True, show_progress_bar=False)
    es = model.encode(skill_texts, normalize_embeddings=True, show_progress_bar=False)
    vs = model.encode(self_texts, normalize_embeddings=True, show_progress_bar=False)
    ep = model.encode(proj_texts, normalize_embeddings=True, show_progress_bar=False)
    vsim_mat = np.clip((1.0 + (vs @ vs.T)) * 0.5, 0.0, 1.0)

    # Full pairwise random vs true s_sim distributions
    n = len(users)
    full_s = np.clip((1.0 + (es @ es.T)) * 0.5, 0.0, 1.0)
    rand_s = full_s[np.triu_indices(n, k=1)]
    true_s = []
    for p in projects:
        a = p["anchor_user_id"]
        if a not in u2i:
            continue
        ai = u2i[a]
        for c in p["collaborator_user_ids"]:
            if c in u2i and c != a:
                true_s.append(float(full_s[ai, u2i[c]]))
    true_s = np.array(true_s)

    print(f"Random s_sim: mean={rand_s.mean():.3f}, sd={rand_s.std():.3f}, "
          f"p50={np.percentile(rand_s, 50):.3f}, p90={np.percentile(rand_s, 90):.3f}, p95={np.percentile(rand_s, 95):.3f}")
    print(f"True   s_sim: mean={true_s.mean():.3f}, sd={true_s.std():.3f}, "
          f"p50={np.percentile(true_s, 50):.3f}, p90={np.percentile(true_s, 90):.3f}, p95={np.percentile(true_s, 95):.3f}")

    # 5-fold CV
    valid_idx = [
        pi for pi, p in enumerate(projects)
        if p["anchor_user_id"] in u2i and any(c in u2i and c != p["anchor_user_id"] for c in p["collaborator_user_ids"])
    ]
    rng = np.random.default_rng(42)
    perm = np.array(valid_idx)
    rng.shuffle(perm)
    folds = np.array_split(perm, 5)

    # Express mu_s as random-pair percentiles so it transfers across encoders!
    q_grid = [50, 60, 70, 75, 80, 85, 90, 95, 98]
    mu_grid = [float(np.percentile(rand_s, q)) for q in q_grid]

    print("\n--- Sensitivity Sweep (by random-pair percentile q -> raw mu_s) ---")
    for q, mu in zip(q_grid, mu_grid):
        r5, mrr = score_projects(valid_idx, projects, u2i, ed, es, vs, ep, "bc", mu_s=mu)
        z = (mu - rand_s.mean()) / rand_s.std()
        t_pct = float((true_s <= mu).mean() * 100)
        print(f"  q={q:2d}% (mu={mu:.3f}, z={z:+.2f}, true_pct={t_pct:4.1f}%) | Recall@5={r5.mean()*100:5.2f}% | MRR={mrr.mean():.4f}")

    # Out-of-sample 5-fold CV for BrainChain vs all baselines
    baselines = ["dense_cosine", "domain_only", "constant_gate", "random_filtered_dom", "mmr"]
    oof_r5 = {b: [] for b in baselines + ["brainchain_cv"]}
    oof_mrr = {b: [] for b in baselines + ["brainchain_cv"]}
    chosen_qs, chosen_mus = [], []

    for k in range(5):
        val_idx = folds[k]
        tr_idx = np.concatenate([folds[j] for j in range(5) if j != k])
        best_q, best_mu, best_mrr = 90, mu_grid[0], -1.0
        for q, mu in zip(q_grid, mu_grid):
            _, tr_mrr = score_projects(tr_idx, projects, u2i, ed, es, vs, ep, "bc", mu_s=mu)
            if tr_mrr.mean() > best_mrr:
                best_mrr = tr_mrr.mean()
                best_q, best_mu = q, mu
        chosen_qs.append(best_q)
        chosen_mus.append(round(best_mu, 3))

        for b in baselines:
            r5, mrr = score_projects(val_idx, projects, u2i, ed, es, vs, ep, b, rng=rng, vsim_mat=vsim_mat)
            oof_r5[b].append(r5)
            oof_mrr[b].append(mrr)
        r5, mrr = score_projects(val_idx, projects, u2i, ed, es, vs, ep, "bc", mu_s=best_mu)
        oof_r5["brainchain_cv"].append(r5)
        oof_mrr["brainchain_cv"].append(mrr)

    print(f"\n--- 5-Fold CV Results (chosen q%: {chosen_qs}, raw mu_s: {chosen_mus}) ---")
    for name in baselines + ["brainchain_cv"]:
        r5 = np.concatenate(oof_r5[name])
        mrr = np.concatenate(oof_mrr[name])
        print(f"  {name:20s} | Recall@5={r5.mean()*100:5.2f}% | MRR={mrr.mean():.4f}")

    # Paired bootstrap + Holm correction vs every baseline
    bc_r5 = np.concatenate(oof_r5["brainchain_cv"])
    bc_mrr = np.concatenate(oof_mrr["brainchain_cv"])
    raw_ps, rows = [], []
    for b in baselines:
        dr5, lo5, hi5, p5 = paired_bootstrap_ci(bc_r5 - np.concatenate(oof_r5[b]))
        dm, lom, him, pm = paired_bootstrap_ci(bc_mrr - np.concatenate(oof_mrr[b]))
        raw_ps.append(pm)
        rows.append((b, dr5, lo5, hi5, p5, dm, lom, him, pm))
    adj_ps = holm_bonferroni(raw_ps)

    print("\n--- BrainChain (CV) vs Baselines (Paired Bootstrap 10,000 + Holm-adjusted MRR p) ---")
    for (b, dr5, lo5, hi5, p5, dm, lom, him, pm), padj in zip(rows, adj_ps):
        print(
            f"  vs {b:19s} | dR@5={dr5*100:+5.2f} pp [{lo5*100:+5.2f},{hi5*100:+5.2f}] (p={p5:.4f}) "
            f"| dMRR={dm:+.4f} [{lom:+.4f},{him:+.4f}] (p={pm:.4f}, Holm={padj:.4f})"
        )


def main() -> None:
    users = [json.loads(l) for l in USERS_PATH.open(encoding="utf-8") if l.strip()]
    projects = [json.loads(l) for l in PROJECTS_PATH.open(encoding="utf-8") if l.strip()]
    u2i = {u["user_id"]: i for i, u in enumerate(users)}
    print(f"[load] {len(users)} investigators, {len(projects)} leak-free multi-PI grants")
    for enc in ENCODERS:
        run_for_encoder(enc, users, projects, u2i)


if __name__ == "__main__":
    main()