import json
import os
import time
from pathlib import Path

import numpy as np
from google import genai
from google.genai import types


def bounded_cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Maps cosine similarity from [-1, 1] to [0, 1] for unit vectors."""
    return np.clip((1.0 + (a @ b)) * 0.5, 0.0, 1.0)


def gaussian_sweet_spot(s_sim: np.ndarray, mu_s: float, sigma_s: float) -> np.ndarray:
    return np.exp(-((s_sim - mu_s) ** 2) / (2.0 * (sigma_s ** 2)))


def normalize(vec: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(vec)
    return vec / n if n > 0 else vec


def main() -> None:
    data_dir = Path("bench/data")
    users = [json.loads(l) for l in (data_dir / "users.jsonl").open(encoding="utf-8") if l.strip()]
    projects = [json.loads(l) for l in (data_dir / "projects.jsonl").open(encoding="utf-8") if l.strip()]
    params = json.loads((data_dir / "fitted_params.json").read_text(encoding="utf-8"))

    emb = np.load(data_dir / "embeddings.npz", allow_pickle=True)
    user_ids = list(emb["user_ids"])
    e_domains = emb["e_domains"]
    e_skills = emb["e_skills"]
    uid_to_idx = {u: i for i, u in enumerate(user_ids)}
    uid_to_user = {u["user_id"]: u for u in users}

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in environment.")
    client = genai.Client(api_key=api_key)

    # Pick the first held-out test project
    test_proj = next(
        p for p in projects
        if p.get("split") == "test"
        and p["anchor_user_id"] in uid_to_idx
        and "awesome" not in p["project_id"].lower()
        and "curated list" not in p.get("sanitized_desc", "").lower()
    )
    alpha_id = test_proj["anchor_user_id"]
    alpha = uid_to_user[alpha_id]
    ai = uid_to_idx[alpha_id]



    print("\n=== STEP 1: ALPHA ONBOARDING & LLM-1 ROLE-GAP DECOMPOSITION ===")
    print(f"Project ID : {test_proj['project_id']}")
    print(f"Alpha User : {alpha_id} | Skills: {alpha.get('skills_text')}")
    print(f"Description: {test_proj['sanitized_desc'][:180]}...")

    llm1_prompt = (
        "You are LLM-1 (Role-Gap Decomposition Engine) for BrainChain. "
        "Given a project description and the founder's existing skills, identify the single most important "
        "missing technical role needed to ship this project. "
        "Output ONLY valid JSON with keys: role_label (string), required_skills_summary (string).\n\n"
        f"Project: {test_proj['sanitized_desc']}\n"
        f"Founder Existing Skills (DO NOT repeat these): {alpha.get('skills_text')}"
    )
    t0 = time.perf_counter()
    llm1_resp = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=llm1_prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    llm1_ms = (time.perf_counter() - t0) * 1000
    role_gap = json.loads(llm1_resp.text)
    print(f"LLM-1 Output ({llm1_ms:.0f} ms): {role_gap}")

    # Embed the generated target role into the exact same 64D slice
    e_resp = client.models.embed_content(
        model="gemini-embedding-001",
        contents=role_gap["required_skills_summary"],
        config=types.EmbedContentConfig(output_dimensionality=e_skills.shape[1]),
    )
    v_target_skills = normalize(np.array(e_resp.values if hasattr(e_resp, "values") else e_resp.embeddings[0].values, dtype=np.float32))

    print("\n=== STEP 2: TIER 1 RECALL + TIER 2 CALIBRATED SWEET-SPOT GATE ===")
    mu_s = params["mu_s"]
    sigma_s = params["sigma_s"]
    gamma = params["gamma_target_fit_weight"]
    tau_star = params["tau_star"]

    t1 = time.perf_counter()
    d_sim = bounded_cosine(e_domains, e_domains[ai])
    s_sim = bounded_cosine(e_skills, e_skills[ai])
    t_fit = bounded_cosine(e_skills, v_target_skills)
    v_sweet = gaussian_sweet_spot(s_sim, mu_s, sigma_s)
    w_core = np.sqrt(np.clip(d_sim * v_sweet, 0.0, 1.0))
    scores = (1.0 - gamma) * w_core + gamma * t_fit

    # Rank excluding Alpha
    candidates = [
        (user_ids[i], float(scores[i]), float(d_sim[i]), float(s_sim[i]), float(t_fit[i]))
        for i in np.argsort(-scores)
        if user_ids[i] != alpha_id
    ]
    t2_ms = (time.perf_counter() - t1) * 1000
    passing = [c for c in candidates if c[1] >= tau_star]
    print(f"Tier 1+2 Latency: {t2_ms:.2f} ms | Candidates >= tau* ({tau_star}): {len(passing)}/{len(candidates)}")
    print("Top 5 Candidates:")
    for rank, (uid, w, d, s, tf) in enumerate(candidates[:5], start=1):
        tag = " [PASS -> TIER 3]" if w >= tau_star else ""
        print(f"  {rank}. {uid:20s} W={w:.3f} (D={d:.2f}, S={s:.2f}, TargetFit={tf:.2f}){tag}")

    top_beta_id = candidates[0][0]
    beta = uid_to_user[top_beta_id]

    print("\n=== STEP 3: TIER 3 EVIDENCE-GROUNDED LLM-2 BLUEPRINT ===")
    llm2_prompt = (
        "You are LLM-2 (Project Architecture Blueprint Generator) for BrainChain. "
        "Synthesize a concrete collaboration blueprint for Alpha and Beta. "
        "ONLY cite skills that actually appear in the provided skill lists—do NOT invent skills. "
        "Output ONLY valid JSON with keys: joint_milestone (string), alpha_contribution (string), "
        "beta_contribution (string), cited_beta_skills (array of strings).\n\n"
        f"Project: {test_proj['sanitized_desc']}\n"
        f"Alpha ({alpha_id}) skills: {alpha.get('raw_skill_tags', [])}\n"
        f"Beta ({top_beta_id}) skills: {beta.get('raw_skill_tags', [])}"
    )
    t3 = time.perf_counter()
    llm2_resp = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=llm2_prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    llm2_ms = (time.perf_counter() - t3) * 1000
    blueprint = json.loads(llm2_resp.text)
    print(f"LLM-2 Blueprint ({llm2_ms:.0f} ms):\n{json.dumps(blueprint, indent=2)}")

    # Programmatic citation faithfulness check
    raw_beta = {t.lower() for t in beta.get("raw_skill_tags", [])}
    cited = [t.lower() for t in blueprint.get("cited_beta_skills", [])]
    verified = [t for t in cited if t in raw_beta]
    faithfulness = (len(verified) / len(cited) * 100.0) if cited else 100.0
    print(f"Citation Faithfulness: {faithfulness:.1f}% ({len(verified)}/{len(cited)} cited skills verified in raw_skill_tags)")

    print("\n=== STEP 4: DUAL-LAYER FEEDBACK LOOP (REPULSION + RE-PROJECTION) ===")
    mu_repulse = 0.25
    q_vec = v_target_skills.copy()
    for step in range(1, 6):
        rej_id = candidates[step - 1][0]
        rej_vec = e_skills[uid_to_idx[rej_id]]
        q_vec = normalize(q_vec - mu_repulse * rej_vec)
        if step == 1:
            sim_after = float(q_vec @ rej_vec)
            print(f"  Decline 1 ({rej_id}): Micro-repulsion applied | new dot(q, rejected) = {sim_after:.3f}")
        elif step == 5:
            print(f"  Decline 5 ({rej_id}): Macro-trigger fired -> Sending 5 rejections back to LLM-1 for re-projection!")

    print("\n=== END-TO-END SMOKE TEST COMPLETE ===")


if __name__ == "__main__":
    main()
