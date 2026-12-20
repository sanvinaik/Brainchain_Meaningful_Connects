import json
import numpy as np
from pathlib import Path

DATA = Path("bench/data")
emb = np.load(DATA / "clean_150_embeddings_local.npz", allow_pickle=True)
user_ids = list(emb["user_ids"])
e_domains, e_skills = emb["e_domains"], emb["e_skills"]
uid_to_idx = {u: i for i, u in enumerate(user_ids)}

projects = [json.loads(l) for l in (DATA / "clean_150_projects.jsonl").open(encoding="utf-8") if l.strip()]
train_projs = [p for p in projects if p.get("split") == "train"]

def bcos(mat, vec):
    return np.clip((1.0 + (mat @ vec)) * 0.5, 0.0, 1.0)

true_d, true_s, rand_d, rand_s = [], [], [], []
rng = np.random.default_rng(42)

for p in train_projs:
    anchor = p["anchor_user_id"]
    if anchor not in uid_to_idx:
        continue
    ai = uid_to_idx[anchor]
    true_set = {t for t in p["teammate_user_ids"] if t in uid_to_idx and t != anchor}
    if not true_set:
        continue
    d_all, s_all = bcos(e_domains, e_domains[ai]), bcos(e_skills, e_skills[ai])
    for t in true_set:
        ti = uid_to_idx[t]
        true_d.append(float(d_all[ti]))
        true_s.append(float(s_all[ti]))
    neg_pool = [i for i, u in enumerate(user_ids) if u != anchor and u not in true_set]
    for ni in rng.choice(neg_pool, size=min(len(true_set) * 5, len(neg_pool)), replace=False):
        rand_d.append(float(d_all[ni]))
        rand_s.append(float(s_all[ni]))

print(f"True teammates (n={len(true_d)}):  d_sim = {np.mean(true_d):.3f} ± {np.std(true_d):.3f} | s_sim = {np.mean(true_s):.3f} ± {np.std(true_s):.3f}")
print(f"Random pairs   (n={len(rand_d)}):  d_sim = {np.mean(rand_d):.3f} ± {np.std(rand_d):.3f} | s_sim = {np.mean(rand_s):.3f} ± {np.std(rand_s):.3f}")
