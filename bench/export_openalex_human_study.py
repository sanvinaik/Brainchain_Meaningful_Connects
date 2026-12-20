import csv
import json
from pathlib import Path
import numpy as np

DATA = Path("bench/data")
OUT_DIR = DATA / "human_study_openalex"
OUT_DIR.mkdir(parents=True, exist_ok=True)

USERS_PATH = DATA / "openalex_users.jsonl"
PROJECTS_PATH = DATA / "openalex_projects.jsonl"
EMB_PATH = DATA / "openalex_embeddings_local.npz"


def bcos(mat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    return np.clip((1.0 + (mat @ vec)) * 0.5, 0.0, 1.0)


def gaussian(s_sim: np.ndarray, mu_s: float, sigma_s: float) -> np.ndarray:
    return np.exp(-((s_sim - mu_s) ** 2) / (2.0 * (sigma_s ** 2)))


def format_card(user: dict) -> str:
    """Length-matched, neutral profile card used identically for both methods."""
    field = (user.get("primary_field") or "Unknown").strip()
    tags = user.get("raw_skill_tags") or []
    skills = ", ".join(tags[:6]) if tags else (user.get("skills_text") or "N/A")[:140]
    return f"Primary Field: {field} | Subfields: {skills}"


def main(n_anchors: int = 24, mu_s: float = 0.80, sigma_s: float = 0.20, gamma: float = 0.20, seed: int = 42) -> None:
    users = [json.loads(l) for l in USERS_PATH.open(encoding="utf-8") if l.strip()]
    projects = [json.loads(l) for l in PROJECTS_PATH.open(encoding="utf-8") if l.strip()]
    emb = np.load(EMB_PATH, allow_pickle=True)

    user_ids = list(emb["user_ids"])
    u_map = {u["user_id"]: u for u in users}
    ed, es, vs, ep = emb["e_domains"], emb["e_skills"], emb["v_self"], emb["e_proj"]
    u2i = {u: i for i, u in enumerate(user_ids)}
    p2i = {p: i for i, p in enumerate(emb["project_ids"])}

    # Prefer held-out test split; fall back to full set if you want up to 35 items
    test_projs = [p for p in projects if p.get("split") == "test" and p["anchor_user_id"] in u2i]
    pool = test_projs if len(test_projs) >= n_anchors else [p for p in projects if p["anchor_user_id"] in u2i]

    rng = np.random.default_rng(seed)
    pairs = []
    answer_key = []

    for p in pool:
        if len(pairs) >= n_anchors:
            break
        a = p["anchor_user_id"]
        ai, pi = u2i[a], p2i[p["project_id"]]
        a_field = u_map[a]["primary_field"]

        d_sim = bcos(ed, ed[ai])
        s_sim = bcos(es, es[ai])
        t_fit = bcos(es, ep[pi])

        sc_dense = vs @ vs[ai]
        sc_bc = (1.0 - gamma) * np.sqrt(np.clip(d_sim * gaussian(s_sim, mu_s, sigma_s), 0.0, 1.0)) + gamma * t_fit

        # dense_cosine: top-1 same-field peer (if available), else top-1 distinct
        top_dense = next(
            (user_ids[i] for i in np.argsort(-sc_dense) if user_ids[i] != a and u_map[user_ids[i]]["primary_field"] == a_field),
            None,
        )
        if top_dense is None:
            top_dense = next(user_ids[i] for i in np.argsort(-sc_dense) if user_ids[i] != a)

        # brainchain: top-1 cross-field collaborator (different primary_field than anchor)
        top_bc = next(
            (user_ids[i] for i in np.argsort(-sc_bc) if user_ids[i] != a and user_ids[i] != top_dense and u_map[user_ids[i]]["primary_field"] != a_field),
            None,
        )
        if top_bc is None:
            continue

        # Randomize left (Candidate A) vs right (Candidate B)
        if rng.random() < 0.5:
            cand_a, cand_b = top_bc, top_dense
            label_a, label_b = "brainchain_cross_field", "dense_cosine_same_field"
        else:
            cand_a, cand_b = top_dense, top_bc
            label_a, label_b = "dense_cosine_same_field", "brainchain_cross_field"

        item_id = f"OA_{len(pairs) + 1:02d}"
        proj_desc = (p.get("sanitized_desc") or "").replace("\n", " ").strip()[:320]

        pairs.append({
            "item_id": item_id,
            "project_summary": proj_desc,
            "anchor_profile": format_card(u_map[a]),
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
            "anchor_field": a_field,
            "candidate_A_method": label_a,
            "candidate_B_method": label_b,
            "candidate_A_id": cand_a,
            "candidate_B_id": cand_b,
            "candidate_A_field": u_map[cand_a]["primary_field"],
            "candidate_B_field": u_map[cand_b]["primary_field"],
        })

    if not pairs:
        print("[warn] No cross-field pairs generated.")
        return

    fieldnames = list(pairs[0].keys())
    for r in (1, 2, 3):
        out_csv = OUT_DIR / f"openalex_rater_{r}_blinded_sheet.csv"
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(pairs)

    key_csv = OUT_DIR / "openalex_human_study_answer_key.csv"
    with key_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(answer_key[0].keys()))
        writer.writeheader()
        writer.writerows(answer_key)

    print(f"[done] Exported {len(pairs)} cross-field blinded pairs to {OUT_DIR}")
    print("  - openalex_rater_1_blinded_sheet.csv / rater_2 / rater_3")
    print("  - openalex_human_study_answer_key.csv (DO NOT SHARE WITH RATERS)")


if __name__ == "__main__":
    main()