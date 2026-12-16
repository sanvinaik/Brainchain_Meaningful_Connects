from typing import Any

from core.config import get_settings
from core.embeddings import get_openai_client
from core.schemas import GatedCandidate, ProjectBlueprint


LLM2_SYSTEM_PROMPT = """You are BrainChain's Tier 3 Project Blueprint Synthesizer (LLM-2).
You are ONLY invoked after a candidate pair has passed the mathematical synergy gate (W >= tau).
Synthesize an actionable, evidence-grounded collaboration blueprint uniting Person Alpha's
domain problem with Person Beta's complementary execution toolkit.

STRICT GROUNDING RULES:
1. Do NOT invent or hallucinate skills that neither person possesses.
2. In every milestone's `cited_skills` list, cite ONLY lowercase skill tags explicitly present
   in Person Alpha's or Person Beta's verified skill lists.
3. Clearly divide responsibilities between `alpha_action` (domain framing, data/validation,
   product requirements) and `beta_action` (technical implementation, architecture, deployment).
4. Produce 2 to 4 concrete, sequential execution milestones."""


def verify_blueprint_citations(
    blueprint: ProjectBlueprint,
    alpha_skill_tags: list[str],
    beta_skill_tags: list[str],
    alpha_skills_text: str = "",
    beta_skills_text: str = "",
) -> dict[str, Any]:
    """
    Deterministically audit LLM-2's cited_skills against verified profile tokens
    to measure Citation Faithfulness and flag any hallucinated skill claims.
    """
    verified_tags = {t.strip().lower() for t in (alpha_skill_tags + beta_skill_tags) if t.strip()}
    combined_raw_text = f"{alpha_skills_text} {beta_skills_text}".lower()

    total_cited = 0
    grounded_count = 0
    ungrounded_skills: list[str] = []

    for milestone in blueprint.milestones:
        for skill in milestone.cited_skills:
            norm_skill = skill.strip().lower()
            if not norm_skill:
                continue
            total_cited += 1
            if norm_skill in verified_tags or norm_skill in combined_raw_text:
                grounded_count += 1
            else:
                ungrounded_skills.append(norm_skill)

    faithfulness = (grounded_count / total_cited) if total_cited > 0 else 1.0
    return {
        "total_cited": total_cited,
        "grounded_count": grounded_count,
        "ungrounded_skills": sorted(set(ungrounded_skills)),
        "citation_faithfulness": round(faithfulness, 4),
    }


def generate_project_blueprint(
    alpha_profile: dict[str, Any],
    candidate: GatedCandidate,
) -> dict[str, Any]:
    """
    Tier 3 Synthesis: Generate a structured ProjectBlueprint for a verified
    high-synergy (Alpha, Beta) pair and attach a deterministic citation audit.
    """
    settings = get_settings()
    client = get_openai_client()

    alpha_tags = [t.lower() for t in alpha_profile.get("raw_skill_tags", [])]
    beta_tags = [t.lower() for t in candidate.raw_skill_tags]

    user_prompt = (
        f"=== PERSON ALPHA (Project Owner) ===\n"
        f"Domain & Problem Vision: {alpha_profile['domain_text']}\n"
        f"Skills Summary: {alpha_profile['skills_text']}\n"
        f"Verified Alpha Skill Tags: {', '.join(alpha_tags) if alpha_tags else 'None'}\n\n"
        f"=== PERSON BETA (Matched Builder for Role #{candidate.role_index}: {candidate.role_label}) ===\n"
        f"Domain Background: {candidate.domain_text}\n"
        f"Skills Summary: {candidate.skills_text}\n"
        f"Verified Beta Skill Tags: {', '.join(beta_tags) if beta_tags else 'None'}\n\n"
        f"=== TIER 2 SYNERGY METRICS ===\n"
        f"Domain Alignment (D): {candidate.scores.domain_alignment:.3f}\n"
        f"Skill Complementarity (V): {candidate.scores.skill_complementarity:.3f}\n"
        f"Composite Synergy Score (W): {candidate.scores.w_score:.3f}"
    )

    completion = client.beta.chat.completions.parse(
        model=settings.llm_model,
        temperature=0.3,
        messages=[
            {"role": "system", "content": LLM2_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        response_format=ProjectBlueprint,
    )

    blueprint = completion.choices[0].message.parsed
    if blueprint is None:
        raise RuntimeError("LLM-2 failed to produce a valid ProjectBlueprint")

    citation_audit = verify_blueprint_citations(
        blueprint=blueprint,
        alpha_skill_tags=alpha_tags,
        beta_skill_tags=beta_tags,
        alpha_skills_text=alpha_profile.get("skills_text", ""),
        beta_skills_text=candidate.skills_text,
    )

    return {
        "alpha_user_id": alpha_profile["user_id"],
        "beta_user_id": candidate.beta_user_id,
        "role_index": candidate.role_index,
        "role_label": candidate.role_label,
        "w_score": candidate.scores.w_score,
        "blueprint": blueprint.model_dump(),
        "citation_audit": citation_audit,
    }