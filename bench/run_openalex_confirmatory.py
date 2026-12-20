import json
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer

DATA = Path("bench/data")
USERS_PATH = DATA / "openalex_users.jsonl"
PROJECTS_PATH = DATA / "openalex_projects.jsonl"
EMB_PATH = DATA / "openalex_embeddings_local.npz"


def norm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(n == 0, 1.0, n)


def bcos(mat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    return np.clip((1.0 + (mat @ vec)) * 0.5, 0.0, 1.0)


def gaussian(s_sim: np.ndarray, mu_s: float, sigma_s: float) -> np.ndarray:
    return np.exp(-((s_sim - mu_s) ** 2) / (2.0 * (sigma_s ** 2)))


def ndcg10_r10(ranked: list[str], true_ids: set[str]) -> tuple[float, float]:
    r10 = len(set(ranked[:10]) & true_ids) / len(true_ids)
    dcg = sum(1.0 / np.log2(r + 1) for r, u in enumerate(ranked[:10], 1) if u in true_ids)
    idcg = sum(1.0 / np.log2(r + 1) for r in range(1, min(len(true_ids), 10) + 1))
    return r10, (dcg / idcg if idcg > 0 else 0.0)


def paired_boot(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float, float]:
    diff = a - b
    obs = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    bm = np.mean(diff[idx], axis=1)
    p = float(2.0 * min(np.mean(bm >= 0), np.mean(bm <= 0)))
    return obs, float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5)), min(p, 1.0)


def main() -> None:
    users = [json.loads(l) for l in USERS_PATH.open(encoding="utf-8") if l.strip()]
    projects = [json.loads(l) for l in PROJECTS_PATH.open(encoding="utf-8") if l.strip()]

    user_ids = [u["user_id"] for u in users]
    proj_ids = [p["project_id"] for p in projects]
    u_field = {u["user_id"]: u["primary_field"] for u in users}
    u2i = {u: i for i, u in enumerate(user_ids)}
    p2i = {p: i for i, p in enumerate(proj_ids)}

    if EMB_PATH.exists():
        print(f"[cache] Loading {EMB_PATH}")
        emb = np.load(EMB_PATH, allow_pickle=True)
        ed, es, vs, ep = emb["e_domains"], emb["e_skills"], emb["v_self"], emb["e_proj"]
    else:
        print("[embed] Encoding OpenAlex prior profiles with local MiniLM-L6-v2...")
        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        ed = norm(model.encode([u["domain_text"] for u in users], normalize_embeddings=True).astype(np.float32))
        es = norm(model.encode([u["skills_text"] for u in users], normalize_embeddings=True).astype(np.float32))
        vs = norm(np.concatenate([ed, es], axis=1))
        ep = norm(model.encode([p["sanitized_desc"] for p in projects], normalize_embeddings=True).astype(np.float32))
        np.savez_compressed(EMB_PATH, user_ids=np.array(user_ids), project_ids=np.array(proj_ids),
                            e_domains=ed, e_skills=es, v_self=vs, e_proj=ep)

    train_projs = [p for p in projects if p.get("split") == "train" and p["anchor_user_id"] in u2i]
    test_projs = [p for p in projects if p.get("split") == "test" and p["anchor_user_id"] in u2i]

    t_d, t_s, r_d, r_s = [], [], [], []
    rng = np.random.default_rng(42)
    for p in train_projs:
        ai = u2i[p["anchor_user_id"]]
        ds, ss = bcos(ed, ed[ai]), bcos(es, es[ai])
        for tid in p["teammate_user_ids"]:
            if tid in u2i:
                bi = u2i[tid]
                t_d.append(float(ds[bi]))
                t_s.append(float(ss[bi]))
        for _ in range(5):
            ri = int(rng.integers(0, len(user_ids)))
            if ri != ai:
                r_d.append(float(ds[ri]))
                r_s.append(float(ss[ri]))

    dom_thresh = float(np.mean(r_d))
    print(f"\n[split] train={len(train_projs)} | test={len(test_projs)} | authors={len(users)}")
    print(f"[diag] True cross-field pairs: d_sim={np.mean(t_d):.3f}±{np.std(t_d):.3f} | s_sim={np.mean(t_s):.3f}±{np.std(t_s):.3f}")
    print(f"[diag] Random author pairs:    d_sim={np.mean(r_d):.3f}±{np.std(r_d):.3f} | s_sim={np.mean(r_s):.3f}±{np.std(r_s):.3f}")

    mu_s, sig_s, gamma = 0.70, 0.40, 0.20

    methods = ["random", "random_filtered_dom", "dense_cosine", "domain_only", "brainchain_linear", "brainchain_sweet_spot"]
    res_ndcg: dict[str, list[float]] = {m: [] for m in methods}
    res_r10: dict[str, list[float]] = {m: [] for m in methods}
    res_cf5: dict[str, list[float]] = {m: [] for m in methods}
    res_jcf5: dict[str, list[float]] = {m: [] for m in methods}

    for p in test_projs:
        a = p["anchor_user_id"]
        ai, pi = u2i[a], p2i[p["project_id"]]
        true_ids = {t for t in p["teammate_user_ids"] if t in u2i and t != a}
        if not true_ids:
            continue
        ds, ss, tf = bcos(ed, ed[ai]), bcos(es, es[ai]), bcos(es, ep[pi])
        a_field = u_field[a]
        dom_pool = [i for i in range(len(user_ids)) if i != ai and float(ds[i]) >= dom_thresh]

        for m in methods:
            if m == "random":
                ranked = [user_ids[i] for i in rng.permutation(len(user_ids)) if user_ids[i] != a]
            elif m == "random_filtered_dom":
                picks = rng.choice(dom_pool, size=min(10, len(dom_pool)), replace=False) if dom_pool else []
                ranked = [user_ids[i] for i in picks]
            else:
                if m == "dense_cosine":
                    sc = vs @ vs[ai]
                elif m == "domain_only":
                    sc = ds
                elif m == "brainchain_linear":
                    sc = (1.0 - gamma) * np.sqrt(np.clip(ds * (1.0 - ss), 0.0, 1.0)) + gamma * tf
                elif m == "brainchain_sweet_spot":
                    sc = (1.0 - gamma) * np.sqrt(np.clip(ds * gaussian(ss, mu_s, sig_s), 0.0, 1.0)) + gamma * tf
                ranked = [user_ids[i] for i in np.argsort(-sc) if user_ids[i] != a]

            r10, ndcg = ndcg10_r10(ranked, true_ids)
            res_r10[m].append(r10)
            res_ndcg[m].append(ndcg)
            top5 = ranked[:5]
            res_cf5[m].append(float(np.mean([1.0 if u_field[u] != a_field else 0.0 for u in top5])) if top5 else 0.0)
            res_jcf5[m].append(float(np.mean([1.0 if (u_field[u] != a_field and ds[u2i[u]] >= dom_thresh) else 0.0 for u in top5])) if top5 else 0.0)

    print(f"\n=== OPENALEX CONFIRMATORY BENCHMARK ({len(test_projs)} HELD-OUT PAIRS, {len(users)} AUTHORS) ===")
    print(f"{'Method':23s} {'R@10%':>7s} {'nDCG@10':>8s} {'CrossField@5':>13s} {'JointCF+Dom@5':>14s}")
    for m in methods:
        print(f"{m:23s} {np.mean(res_r10[m])*100:6.2f}% {np.mean(res_ndcg[m]):8.4f} {np.mean(res_cf5[m])*100:12.2f}% {np.mean(res_jcf5[m])*100:13.2f}%")

    print("\n=== PAIRED BOOTSTRAP: brainchain_sweet_spot vs BASELINES (nDCG@10 & JointCF+Dom@5) ===")
    for base in ("dense_cosine", "random_filtered_dom"):
        o1, l1, h1, p1 = paired_boot(np.array(res_ndcg["brainchain_sweet_spot"]), np.array(res_ndcg[base]))
        o2, l2, h2, p2 = paired_boot(np.array(res_jcf5["brainchain_sweet_spot"]), np.array(res_jcf5[base]))
        print(f"  nDCG@10       vs {base:20s}: delta={o1:+.4f} [{l1:+.4f}, {h1:+.4f}] p={p1:.4f}")
        print(f"  JointCF+Dom@5 vs {base:20s}: delta={o2*100:+6.2f} pp [{l2*100:+6.2f}, {h2*100:+6.2f}] p={p2:.4f}")


if __name__ == "__main__":
    main()