from typing import Any

from core.config import get_settings
from core.embeddings import (
    build_ideal_target_vectors,
    build_self_vectors,
    get_openai_client,
)
from core.schemas import (
    MissingRoleSpec,
    OnboardAlphaRequest,
    OnboardBetaRequest,
    RoleDecompositionResponse,
)
from db.database import replace_role_targets, upsert_user_and_vector


LLM1_SYSTEM_PROMPT = """You are BrainChain's Asymmetric Role-Gap Decomposition Engine (LLM-1).
Given Person Alpha's project vision/domain and their existing technical skills, identify 1 to 3
critical MISSING functional roles needed to execute the project.

STRICT RULES:
1. Anti-Clone Rule: NEVER recommend roles or skills that duplicate Person Alpha's existing skills.
2. Focus strictly on missing execution roles (e.g., if Alpha has domain expertise in clinical oncology
   and basic Python, identify missing roles like 'Medical Computer Vision Engineer' or 'Embedded Edge
   Systems Engineer').
3. Order roles by role_index starting at 1 (most critical missing role first, up to 3 max).
4. Provide 2 to 8 concrete, normalized technical skill keywords per role."""


def decompose_missing_roles(
    domain_text: str,
    skills_text: str,
    existing_skill_tags: list[str],
) -> list[MissingRoleSpec]:
    """
    Invoke LLM-1 using OpenAI Structured Outputs to infer 1..3 missing roles
    for Person Alpha while excluding Alpha's existing skill stack.
    """
    settings = get_settings()
    client = get_openai_client()

    existing_str = ", ".join(existing_skill_tags) if existing_skill_tags else "None listed"
    user_prompt = (
        f"Project Vision & Problem Domain:\n{domain_text.strip()}\n\n"
        f"Person Alpha's Existing Skills Summary:\n{skills_text.strip()}\n\n"
        f"Existing Skill Tags to EXCLUDE (do not duplicate):\n{existing_str}"
    )

    completion = client.beta.chat.completions.parse(
        model=settings.llm_model,
        temperature=0.2,
        messages=[
            {"role": "system", "content": LLM1_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        response_format=RoleDecompositionResponse,
    )

    parsed = completion.choices[0].message.parsed
    if parsed is None or not parsed.roles:
        raise RuntimeError("LLM-1 failed to produce a valid RoleDecompositionResponse")

    # Normalize sequential role_index values (1..k) deterministically
    normalized_roles: list[MissingRoleSpec] = []
    for idx, role in enumerate(parsed.roles[:3], start=1):
        normalized_roles.append(
            MissingRoleSpec(
                role_index=idx,
                role_label=role.role_label.strip(),
                required_skills=role.required_skills,
            )
        )
    return normalized_roles


def onboard_beta(req: OnboardBetaRequest) -> dict[str, Any]:
    """
    Onboard Person Beta (skilled builder without an active project).
    Bypasses LLM-1 completely ($0 LLM cost) and stores factored self-vectors.
    """
    e_domain, e_skills, v_self = build_self_vectors(
        domain_text=req.domain_text,
        skills_text=req.skills_text,
    )

    upsert_user_and_vector(
        user_id=req.user_id,
        persona_type="BETA",
        domain_text=req.domain_text,
        skills_text=req.skills_text,
        raw_skill_tags=req.raw_skill_tags,
        geo_region=req.geo_region,
        e_domain=e_domain,
        e_skills=e_skills,
        v_self=v_self,
    )

    return {
        "user_id": req.user_id,
        "persona_type": "BETA",
        "llm1_invoked": False,
        "vector_dim": int(v_self.shape[0]),
    }


def onboard_alpha(req: OnboardAlphaRequest) -> dict[str, Any]:
    """
    Onboard Person Alpha (project/idea owner):
    1. Embeds Alpha's factored baseline self-vector (v_self).
    2. Invokes LLM-1 once to decompose the project into 1..3 missing roles.
    3. Builds Domain-Anchor Locked v_ideal targets and persists them to pgvector.
    """
    e_domain, e_skills, v_self = build_self_vectors(
        domain_text=req.domain_text,
        skills_text=req.skills_text,
    )

    upsert_user_and_vector(
        user_id=req.user_id,
        persona_type="ALPHA",
        domain_text=req.domain_text,
        skills_text=req.skills_text,
        raw_skill_tags=req.raw_skill_tags,
        geo_region=req.geo_region,
        e_domain=e_domain,
        e_skills=e_skills,
        v_self=v_self,
    )

    missing_roles = decompose_missing_roles(
        domain_text=req.domain_text,
        skills_text=req.skills_text,
        existing_skill_tags=req.raw_skill_tags,
    )

    target_records: list[dict[str, Any]] = []
    for role in missing_roles:
        e_domain_ideal, e_skills_ideal, v_ideal = build_ideal_target_vectors(
            alpha_e_domain=e_domain,
            role_label=role.role_label,
            required_skills=role.required_skills,
        )
        target_records.append(
            {
                "target_id": f"{req.user_id}::role_{role.role_index}",
                "role_index": role.role_index,
                "role_label": role.role_label,
                "required_skills": role.required_skills,
                "e_domain_ideal": e_domain_ideal,
                "e_skills_ideal": e_skills_ideal,
                "v_ideal": v_ideal,
            }
        )

    replace_role_targets(alpha_user_id=req.user_id, targets=target_records)

    return {
        "user_id": req.user_id,
        "persona_type": "ALPHA",
        "llm1_invoked": True,
        "role_targets": [
            {
                "target_id": t["target_id"],
                "role_index": t["role_index"],
                "role_label": t["role_label"],
                "required_skills": t["required_skills"],
            }
            for t in target_records
        ],
    }