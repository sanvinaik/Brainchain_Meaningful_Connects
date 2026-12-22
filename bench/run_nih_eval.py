import json
import math
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer

DATA = Path("bench/data")
USERS_PATH = DATA / "nih_users.jsonl"
PROJECTS_PATH = DATA / "nih_projects.jsonl"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def bcos(mat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    return np.clip((1.0 + (mat @ vec)) * 0.5, 0.0, 1.0)


def gaussian(s_sim: np.ndarray, mu_s: float, sigma_s: float) -> np.ndarray:
    return np.exp(-((s_sim - mu_s) ** 2) / (2.0 * (sigma_s ** 2)))


def score_projects(indices, projects, u2i, ed, es, vs, ep, mode: str, mu_s: float = 0.85, sigma_s: float = 0.20, gamma: float = 0.20):
    hits5, rrs = [], []
    for pi in indices:
        p = projects[pi]
        a = p["anchor_user_id"]
        targets = {u2i[c] for c in p["collaborator_user_ids"] if c in u2i and c != a}
        if a not in u2i or not targets:
            continue
        ai = u2i[a]
        if mode == "dense":
            scores = vs @ vs[ai]
        else:
            d_sim = bcos(ed, ed[ai])
            s_sim = bcos(es, es[ai])
            t_fit = bcos(es, ep[pi])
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
    means = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[b] = diff[idx].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    # Two-sided bootstrap p-value under null centered at 0
    p_val = float(2.0 * min((means <= 0).mean(), (means >= 0).mean()))
    p_val = min(p_val, 1.0)
    return float(diff.mean()), float(lo), float(hi), p_val


def sign_test_two_sided(diff: np.ndarray):
    pos = int((diff > 0).sum())
    neg = int((diff < 0).sum())
    n = pos + neg
    if n == 0:
        return pos, neg, 1.0
    k = min(pos, neg)
    p = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n) * 2.0
    return pos, neg, min(float(p), 1.0)


def main() -> None:
    users = [json.loads(l) for l in USERS_PATH.open(encoding="utf-8") if l.strip()]
    projects = [json.loads(l) for l in PROJECTS_PATH.open(encoding="utf-8") if l.strip()]
    user_ids = [u["user_id"] for u in users]
    u2i = {uid: i for i, uid in enumerate(user_ids)}

    print(f"[load] {len(users)} investigators, {len(projects)} multi-PI grants")
    model = SentenceTransformer(MODEL_NAME)

    domain_texts = [u.get("domain_text") or u.get("primary_field") or "" for u in users]
    skill_texts = [u.get("skills_text") or "" for u in users]
    self_texts = [f"{d} | {s}" for d, s in zip(domain_texts, skill_texts)]
    proj_texts = [p.get("sanitized_desc") or p.get("title") or "" for p in projects]

    ed = model.encode(domain_texts, normalize_embeddings=True, show_progress_bar=False)
    es = model.encode(skill_texts, normalize_embeddings=True, show_progress_bar=False)
    vs = model.encode(self_texts, normalize_embeddings=True, show_progress_bar=False)
    ep = model.encode(proj_texts, normalize_embeddings=True, show_progress_bar=False)

    # Diagnostic
    true_d, true_s, rand_d, rand_s = [], [], [], []
    rng = np.random.default_rng(42)
    for p in projects:
        a = p["anchor_user_id"]
        if a not in u2i:
            continue
        ai = u2i[a]
        for c in p["collaborator_user_ids"]:
            if c not in u2i or c == a:
                continue
            ci = u2i[c]
            true_d.append(float(bcos(ed[ci:ci+1], ed[ai])[0]))
            true_s.append(float(bcos(es[ci:ci+1], es[ai])[0]))
            ri = int(rng.integers(0, len(users)))
            while ri == ai:
                ri = int(rng.integers(0, len(users)))
            rand_d.append(float(bcos(ed[ri:ri+1], ed[ai])[0]))
            rand_s.append(float(bcos(es[ri:ri+1], es[ai])[0]))

    print("\n--- Similarity Diagnostic (Funded Multi-PI vs Random) ---")
    print(f"True co-PIs: d_sim = {np.mean(true_d):.3f} | s_sim = {np.mean(true_s):.3f} (n={len(true_s)} pairs)")
    print(f"Random:      d_sim = {np.mean(rand_d):.3f} | s_sim = {np.mean(rand_s):.3f}")

    # 5-fold CV so mu_s is strictly fit on train folds only
    valid_idx = [
        pi for pi, p in enumerate(projects)
        if p["anchor_user_id"] in u2i and any(c in u2i and c != p["anchor_user_id"] for c in p["collaborator_user_ids"])
    ]
    perm = np.array(valid_idx)
    rng.shuffle(perm)
    folds = np.array_split(perm, 5)

    mu_grid = [0.70, 0.75, 0.80, 0.82, 0.85, 0.88, 0.90]
    oof_d_r5, oof_d_mrr, oof_b_r5, oof_b_mrr = [], [], [], []
    chosen_mus = []

    for k in range(5):
        val_idx = folds[k]
        tr_idx = np.concatenate([folds[j] for j in range(5) if j != k])

        # Select mu_s on train folds by MRR
        best_mu, best_mrr = 0.85, -1.0
        for mu in mu_grid:
            _, tr_mrr = score_projects(tr_idx, projects, u2i, ed, es, vs, ep, "bc", mu_s=mu)
            if tr_mrr.mean() > best_mrr:
                best_mrr = tr_mrr.mean()
                best_mu = mu
        chosen_mus.append(best_mu)

        d_r5, d_mrr = score_projects(val_idx, projects, u2i, ed, es, vs, ep, "dense")
        b_r5, b_mrr = score_projects(val_idx, projects, u2i, ed, es, vs, ep, "bc", mu_s=best_mu)
        oof_d_r5.append(d_r5)
        oof_d_mrr.append(d_mrr)
        oof_b_r5.append(b_r5)
        oof_b_mrr.append(b_mrr)

    d_r5 = np.concatenate(oof_d_r5)
    d_mrr = np.concatenate(oof_d_mrr)
    b_r5 = np.concatenate(oof_b_r5)
    b_mrr = np.concatenate(oof_b_mrr)

    diff_r5 = b_r5 - d_r5
    diff_mrr = b_mrr - d_mrr
    m_r5, lo_r5, hi_r5, p_r5 = paired_bootstrap_ci(diff_r5)
    m_mrr, lo_mrr, hi_mrr, p_mrr = paired_bootstrap_ci(diff_mrr)
    pos_m, neg_m, sp_m = sign_test_two_sided(diff_mrr)

    print(f"\n--- 5-Fold Out-of-Sample Results (n={len(d_r5)} grants, chosen mu_s per fold: {chosen_mus}) ---")
    print(f"dense_cosine      | Recall@5 = {d_r5.mean()*100:5.2f}% | MRR = {d_mrr.mean():.4f}")
    print(f"brainchain (CV)   | Recall@5 = {b_r5.mean()*100:5.2f}% | MRR = {b_mrr.mean():.4f}")
    print(f"\nDelta Recall@5: {m_r5*100:+.2f} pp  (95% CI: [{lo_r5*100:+.2f}, {hi_r5*100:+.2f}] pp, boot p={p_r5:.4f})")
    print(f"Delta MRR:      {m_mrr:+.4f}     (95% CI: [{lo_mrr:+.4f}, {hi_mrr:+.4f}], boot p={p_mrr:.4f})")
    print(f"MRR Sign Test:  {pos_m} wins / {neg_m} losses (two-sided p={sp_m:.4f})")


if __name__ == "__main__":
    main()