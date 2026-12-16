import math
from typing import Any
import numpy as np

from core.config import get_settings
from core.schemas import GatedCandidate, SynergyBreakdown, TeamAssemblyResult
from db.database import fetch_alpha_profile, fetch_tier1_hnsw_candidates


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute bounded cosine similarity in [-1.0, 1.0] for two 1D vectors."""
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-12:
        return 0.0
    sim = float(np.dot(a, b) / denom)
    return max(-1.0, min(1.0, sim))


def compute_synergy_breakdown(
    alpha_e_domain: np.ndarray,
    alpha_e_skills: np.ndarray,
    target_e_skills_ideal: np.ndarray,
    beta_e_domain: np.ndarray,
    beta_e_skills: np.ndarray,
    target_fit_weight: float | None = None,
) -> SynergyBreakdown:
    """
    Tier 2 CPU Synergy Gate Math (Aligned with Tier 1 Role-Target Retrieval):
    1. Bounded Domain Alignment D(A, B) in [0, 1]
    2. Target Skill Match M_target(B) = (1 + cos(E_skills_ideal, E_skills_B)) / 2 in [0, 1]
    3. Alpha-Beta Skill Complementarity V(A, B) in [0, 1] (linear divergence or Gaussian sweet-spot)
    4. Effective Skill Score E_skill = gamma * M_target + (1 - gamma) * V
    5. Composite Synergy Score W(A, B) = sqrt(D * E_skill) in [0, 1]
    """
    settings = get_settings()
    gamma = settings.target_fit_weight if target_fit_weight is None else target_fit_weight
    gamma = max(0.0, min(1.0, gamma))

    s_domain = cosine_similarity(alpha_e_domain, beta_e_domain)
    s_skills = cosine_similarity(alpha_e_skills, beta_e_skills)
    s_target_skills = cosine_similarity(target_e_skills_ideal, beta_e_skills)

    domain_alignment = (1.0 + s_domain) / 2.0
    target_skill_match = (1.0 + s_target_skills) / 2.0

    if settings.use_calibrated_sweet_spot:
        diff = s_skills - settings.sweet_spot_mu
        denom = 2.0 * (settings.sweet_spot_sigma ** 2)
        skill_comp = math.exp(-(diff * diff) / denom)
    else:
        skill_comp = 1.0 - ((1.0 + s_skills) / 2.0)

    domain_alignment = max(0.0, min(1.0, domain_alignment))
    target_skill_match = max(0.0, min(1.0, target_skill_match))
    skill_comp = max(0.0, min(1.0, skill_comp))

    effective_skill = (gamma * target_skill_match) + ((1.0 - gamma) * skill_comp)
    effective_skill = max(0.0, min(1.0, effective_skill))

    w_score = math.sqrt(domain_alignment * effective_skill)

    return SynergyBreakdown(
        domain_cosine=round(s_domain, 6),
        skills_cosine=round(s_skills, 6),
        target_skills_cosine=round(s_target_skills, 6),
        domain_alignment=round(domain_alignment, 6),
        target_skill_match=round(target_skill_match, 6),
        skill_complementarity=round(skill_comp, 6),
        effective_skill_score=round(effective_skill, 6),
        w_score=round(w_score, 6),
    )


def filter_role_candidates(
    alpha_e_domain: np.ndarray,
    alpha_e_skills: np.ndarray,
    target: dict[str, Any],
    tier1_rows: list[dict[str, Any]],
    tau: float | None = None,
    target_fit_weight: float | None = None,
) -> list[GatedCandidate]:
    """
    Evaluate Tier 1 HNSW candidates on CPU and drop any pair below threshold tau.
    Returns passing candidates sorted by descending composite synergy W(A, B).
    """
    settings = get_settings()
    threshold = settings.synergy_tau if tau is None else tau
    target_e_skills_ideal = np.asarray(target["e_skills_ideal"], dtype=np.float32)
    passed: list[GatedCandidate] = []

    for row in tier1_rows:
        scores = compute_synergy_breakdown(
            alpha_e_domain=alpha_e_domain,
            alpha_e_skills=alpha_e_skills,
            target_e_skills_ideal=target_e_skills_ideal,
            beta_e_domain=row["e_domain"],
            beta_e_skills=row["e_skills"],
            target_fit_weight=target_fit_weight,
        )
        if scores.w_score >= threshold:
            passed.append(
                GatedCandidate(
                    beta_user_id=row["user_id"],
                    target_id=target["target_id"],
                    role_index=target["role_index"],
                    role_label=target["role_label"],
                    domain_text=row["domain_text"],
                    skills_text=row["skills_text"],
                    raw_skill_tags=list(row["raw_skill_tags"]),
                    l2_distance=float(row["l2_distance"]),
                    scores=scores,
                )
            )

    passed.sort(key=lambda c: c.scores.w_score, reverse=True)
    return passed


def run_tier1_tier2_pipeline(
    alpha_user_id: str,
    tau: float | None = None,
    top_k_per_role: int | None = None,
    target_fit_weight: float | None = None,
) -> TeamAssemblyResult:
    """
    Execute Tier 1 (pgvector HNSW recall) -> Tier 2 (CPU synergy gating +
    greedy set-cover squad assembly across Alpha's k missing role targets).
    """
    settings = get_settings()
    alpha = fetch_alpha_profile(alpha_user_id)
    if alpha is None:
        raise ValueError(f"Person Alpha '{alpha_user_id}' not found")

    role_targets = alpha.get("role_targets", [])
    if not role_targets:
        raise ValueError(f"Person Alpha '{alpha_user_id}' has no LLM-1 role targets")

    alpha_e_domain = np.asarray(alpha["e_domain"], dtype=np.float32)
    alpha_e_skills = np.asarray(alpha["e_skills"], dtype=np.float32)

    selected_members: list[GatedCandidate] = []
    selected_ids: set[str] = set()
    selected_skill_vecs: list[np.ndarray] = []
    unfilled_roles: list[int] = []

    total_tier1 = 0
    total_tier2_passed = 0

    for target in role_targets:
        tier1_rows = fetch_tier1_hnsw_candidates(
            alpha_user_id=alpha_user_id,
            v_ideal=np.asarray(target["v_ideal"], dtype=np.float32),
            geo_region=alpha["geo_region"],
            top_k=top_k_per_role,
        )
        total_tier1 += len(tier1_rows)

        row_skill_lookup = {
            row["user_id"]: np.asarray(row["e_skills"], dtype=np.float32)
            for row in tier1_rows
        }

        passing = filter_role_candidates(
            alpha_e_domain=alpha_e_domain,
            alpha_e_skills=alpha_e_skills,
            target=target,
            tier1_rows=tier1_rows,
            tau=tau,
            target_fit_weight=target_fit_weight,
        )
        total_tier2_passed += len(passing)

        picked_for_role: GatedCandidate | None = None
        for cand in passing:
            if cand.beta_user_id in selected_ids:
                continue

            cand_skill_vec = row_skill_lookup[cand.beta_user_id]
            is_redundant = any(
                cosine_similarity(cand_skill_vec, existing_vec)
                >= settings.team_redundancy_ceiling
                for existing_vec in selected_skill_vecs
            )
            if is_redundant:
                continue

            picked_for_role = cand
            selected_ids.add(cand.beta_user_id)
            selected_skill_vecs.append(cand_skill_vec)
            break

        if picked_for_role is not None:
            selected_members.append(picked_for_role)
        else:
            unfilled_roles.append(int(target["role_index"]))

    return TeamAssemblyResult(
        alpha_user_id=alpha_user_id,
        selected_members=selected_members,
        unfilled_role_indices=unfilled_roles,
        total_tier1_evaluated=total_tier1,
        total_tier2_passed=total_tier2_passed,
    )