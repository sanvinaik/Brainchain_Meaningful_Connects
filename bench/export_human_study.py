import csv
import json
from pathlib import Path
import numpy as np

DATA = Path("bench/data")
OUT_DIR = DATA / "human_study"
OUT_DIR.mkdir(parents=True, exist_ok=True)

USERS_PATH = DATA / "clean_150_users.jsonl"
PROJECTS_PATH = DATA / "clean_150_projects.jsonl"
EMB_PATH = DATA / "clean_150_embeddings_local.npz"
PARAMS_PATH = DATA / "clean_150_local_params.json"


def bcos(mat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    return np.clip((1.0 + (mat @ vec)) * 0.5, 0.0, 1.0)


def gaussian(s_sim: np.ndarray, mu_s: float, sigma_s: float) -> np.ndarray:
    return np.exp(-((s_sim - mu_s) ** 2) / (2.0 * (sigma_s ** 2)))


def format_card(user: dict) -> str:
    """Length-matched, neutral profile card used identically for both methods."""
    domain = (user.get("domain_text") or user.get("primary_domain") or "General software").strip()[:120]
    tags = user.get("raw_skill_tags") or []
    skills = ", ".join(tags[:8]) if tags else (user.get("skills_text") or "N/A")[:120]
    return f"Domain: {domain} | Skills: {skills}"


def main(n_anchors: int = 35, max_jaccard: float = 0.5, seed: int = 42) -> None:
    users = [json.loads(l) for l in USERS_PATH.open(encoding="utf-8") if l.strip()]
    projects = [json.loads(l) for l in PROJECTS_PATH.open(encoding="utf-8") if l.strip()]
    params = json.loads(PARAMS_PATH.read_text(encoding="utf-8"))
    emb = np.load(EMB_PATH, allow_pickle=True)

    user_ids = list(emb["user_ids"])
    u_map = {u["user_id"]: u for u in users}
    ed, es, vs, ep = emb["e_domains"], emb["e_skills"], emb["v_self"], emb["e_proj"]
    u2i = {u: i for i, u in enumerate(user_ids)}
    p2i = {p: i for i, p in enumerate(emb["project_ids"])}

    mu_s, sig_s, gamma = params["mu_s"], params["sigma_s"], params["gamma_target_fit_weight"]
    test_projs = [p for p in projects if p.get("split") == "test" and p["anchor_user_id"] in u2i]

    rng = np.random.default_rng(seed)
    pairs = []
    answer_key = []

    for p in test_projs:
        if len(pairs) >= n_anchors:
            break
        a = p["anchor_user_id"]
        ai, pi = u2i[a], p2i[p["project_id"]]
        d_sim = bcos(ed, ed[ai])
        s_sim = bcos(es, es[ai])
        t_fit = bcos(es, ep[pi])

        sc_dense = vs @ vs[ai]
        sc_bc = (1.0 - gamma) * np.sqrt(np.clip(d_sim * gaussian(s_sim, mu_s, sig_s), 0.0, 1.0)) + gamma * t_fit

        # Pick top-1 for dense_cosine
        top_dense = next(user_ids[i] for i in np.argsort(-sc_dense) if user_ids[i] != a)

        # Pick top-1 for BrainChain among candidates that are meaningfully distinct
        # from dense_cosine's pick (Jaccard skill-tag overlap < max_jaccard)
        dense_tags = set(t.lower().strip() for t in (u_map[top_dense].get("raw_skill_tags") or []))
        top_bc = None
        for i in np.argsort(-sc_bc):
            uid = user_ids[i]
            if uid == a or uid == top_dense:
                continue
            bc_tags = set(t.lower().strip() for t in (u_map[uid].get("raw_skill_tags") or []))
            union = dense_tags | bc_tags
            jaccard = (len(dense_tags & bc_tags) / len(union)) if union else 0.0
            if jaccard < max_jaccard:
                top_bc = uid
                break

        if top_bc is None:
            continue

        # Randomize left (Candidate A) vs right (Candidate B)
        if rng.random() < 0.5:
            cand_a, cand_b = top_bc, top_dense
            label_a, label_b = "brainchain", "dense_cosine"
        else:
            cand_a, cand_b = top_dense, top_bc
            label_a, label_b = "dense_cosine", "brainchain"

        item_id = f"ITEM_{len(pairs) + 1:02d}"
        proj_desc = (p.get("sanitized_desc") or p.get("description") or "").replace("\n", " ").strip()[:320]
        anchor_card = format_card(u_map[a])

        pairs.append({
            "item_id": item_id,
            "project_summary": proj_desc,
            "anchor_profile": anchor_card,
            "candidate_A": format_card(u_map[cand_a]),
            "candidate_B": format_card(u_map[cand_b]),
            "complementarity_A_1to5": "",
            "complementarity_B_1to5": "",
            "domain_fit_A_1to5": "",
            "domain_fit_B_1to5": "",
            "overall_pick_A_B_or_TIE": "",
        })
        answer_key.append({
            "item_id": item_id,
            "project_id": p["project_id"],
            "anchor_user_id": a,
            "candidate_A_method": label_a,
            "candidate_B_method": label_b,
            "candidate_A_id": cand_a,
            "candidate_B_id": cand_b,
        })

    if not pairs:
        print("[warn] No distinct disagreement pairs found. Try raising max_jaccard (e.g., 0.65).")
        return

    fieldnames = list(pairs[0].keys())
    for r in (1, 2, 3):
        out_csv = OUT_DIR / f"rater_{r}_blinded_sheet.csv"
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(pairs)

    key_csv = OUT_DIR / "human_study_answer_key.csv"
    with key_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(answer_key[0].keys()))
        writer.writeheader()
        writer.writerows(answer_key)

    print(f"[done] Exported {len(pairs)} distinct blinded pairs (Jaccard < {max_jaccard}) to {OUT_DIR}")
    print("  - rater_1_blinded_sheet.csv / rater_2_blinded_sheet.csv / rater_3_blinded_sheet.csv")
    print("  - human_study_answer_key.csv (DO NOT SHARE WITH RATERS)")


if __name__ == "__main__":
    main()
