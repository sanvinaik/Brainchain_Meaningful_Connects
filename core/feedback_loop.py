from typing import Any
import numpy as np

from core.config import get_settings
from core.embeddings import (
    build_ideal_target_vectors,
    get_openai_client,
    l2_normalize,
)
from core.schemas import MissingRoleSpec
from db.database import get_pool, log_match_feedback


REPROJECTION_SYSTEM_PROMPT = """You are BrainChain's Macro-Scale Target Re-Projection Engine (LLM-1).
Person Alpha has rejected 5 consecutive recommended builders for one of their missing project roles.
Diagnose what was misaligned in the previous role specification and output an UPDATED, sharper
MissingRoleSpec that avoids the rejected profiles' overlapping/irrelevant skill patterns.

RULES:
1. Keep the same `role_index`.
2. Preserve Person Alpha's core project domain—do NOT drift into a different industry.
3. Explicitly steer `required_skills` away from the skills seen in the rejected candidates.
4. Return 2 to 8 concrete, normalized technical skill keywords."""


def _fetch_target_and_candidate_vectors(
    target_id: str,
    beta_user_id: str,
) -> tuple[dict[str, Any] | None, np.ndarray | None]:
    """Fetch the active role_target row and the declined Beta's v_self vector."""
    with get_pool().connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT target_id, alpha_user_id, role_index, role_label,
                       required_skills, e_domain_ideal, e_skills_ideal,
                       v_ideal, rejection_count
                FROM role_targets
                WHERE target_id = %s
                """,
                (target_id,),
            )
            target_row = cur.fetchone()

            cur.execute(
                "SELECT v_self FROM user_vectors WHERE user_id = %s",
                (beta_user_id,),
            )
            beta_row = cur.fetchone()

    if target_row is None:
        return None, None

    target = {
        "target_id": target_row[0],
        "alpha_user_id": target_row[1],
        "role_index": target_row[2],
        "role_label": target_row[3],
        "required_skills": list(target_row[4] or []),
        "e_domain_ideal": np.asarray(target_row[5], dtype=np.float32),
        "e_skills_ideal": np.asarray(target_row[6], dtype=np.float32),
        "v_ideal": np.asarray(target_row[7], dtype=np.float32),
        "rejection_count": int(target_row[8] or 0),
    }
    beta_v_self = (
        np.asarray(beta_row[0], dtype=np.float32) if beta_row is not None else None
    )
    return target, beta_v_self


def _fetch_recent_declined_profiles(
    alpha_id: str,
    target_id: str,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Fetch the last `limit` declined candidate profiles for contrastive re-projection."""
    with get_pool().connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT u.user_id, u.domain_text, u.skills_text, u.raw_skill_tags
                FROM interaction_logs l
                JOIN users u ON u.user_id = l.beta_id
                WHERE l.alpha_id = %s
                  AND l.target_id = %s
                  AND l.action = 'DECLINE'
                ORDER BY l.created_at DESC
                LIMIT %s
                """,
                (alpha_id, target_id, limit),
            )
            rows = cur.fetchall()

    return [
        {
            "user_id": r[0],
            "domain_text": r[1],
            "skills_text": r[2],
            "raw_skill_tags": list(r[3] or []),
        }
        for r in rows
    ]


def _fetch_alpha_core(alpha_id: str) -> dict[str, Any] | None:
    """Fetch Alpha's domain/skills text, tags, and e_domain vector."""
    with get_pool().connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT u.domain_text, u.skills_text, u.raw_skill_tags, v.e_domain
                FROM users u
                JOIN user_vectors v ON v.user_id = u.user_id
                WHERE u.user_id = %s
                """,
                (alpha_id,),
            )
            row = cur.fetchone()
    if row is None:
        return None
    return {
        "domain_text": row[0],
        "skills_text": row[1],
        "raw_skill_tags": list(row[2] or []),
        "e_domain": np.asarray(row[3], dtype=np.float32),
    }


def apply_rocchio_repulsion(
    v_ideal: np.ndarray,
    v_declined: np.ndarray,
    subvector_dim: int,
    mu: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Layer 1 (Micro-Scale): Online Rocchio vector repulsion on the skills slice
    while keeping Alpha's domain slice anchored (Domain-Anchor Locking).
    """
    e_domain_ideal = l2_normalize(v_ideal[:subvector_dim])
    e_skills_ideal = v_ideal[subvector_dim:]
    e_skills_declined = v_declined[subvector_dim:]

    # Nudge the skills target away from the declined builder's skills
    e_skills_repulsed = l2_normalize(e_skills_ideal - (mu * e_skills_declined))
    v_ideal_new = np.concatenate([e_domain_ideal, e_skills_repulsed], axis=0).astype(
        np.float32
    )
    return e_domain_ideal, e_skills_repulsed, v_ideal_new


def _reproject_target_with_llm1(
    alpha_core: dict[str, Any],
    target: dict[str, Any],
    declined_profiles: list[dict[str, Any]],
) -> tuple[MissingRoleSpec, np.ndarray, np.ndarray, np.ndarray]:
    """
    Layer 2 (Macro-Scale): Contrastive LLM-1 re-projection after 5 consecutive declines.
    """
    settings = get_settings()
    client = get_openai_client()

    rejected_summary = "\n".join(
        f"- Candidate {idx}: Skills=[{', '.join(p['raw_skill_tags'])}] | "
        f"Summary: {p['skills_text']}"
        for idx, p in enumerate(declined_profiles, start=1)
    )

    user_prompt = (
        f"=== PERSON ALPHA ===\n"
        f"Project Vision & Domain: {alpha_core['domain_text']}\n"
        f"Alpha Existing Skills: {', '.join(alpha_core['raw_skill_tags'])}\n\n"
        f"=== PREVIOUS ROLE TARGET (REJECTED 5x) ===\n"
        f"Role Index: {target['role_index']}\n"
        f"Role Label: {target['role_label']}\n"
        f"Previous Required Skills: {', '.join(target['required_skills'])}\n\n"
        f"=== 5 CONSECUTIVE DECLINED CANDIDATES ===\n"
        f"{rejected_summary}\n\n"
        f"Produce a corrected MissingRoleSpec that better captures what Alpha is actually missing."
    )

    completion = client.beta.chat.completions.parse(
        model=settings.llm_model,
        temperature=0.25,
        messages=[
            {"role": "system", "content": REPROJECTION_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        response_format=MissingRoleSpec,
    )
    new_role = completion.choices[0].message.parsed
    if new_role is None:
        raise RuntimeError("LLM-1 failed to re-project a valid MissingRoleSpec")

    new_role = MissingRoleSpec(
        role_index=target["role_index"],
        role_label=new_role.role_label.strip(),
        required_skills=new_role.required_skills,
    )
    e_domain_ideal, e_skills_ideal, v_ideal_new = build_ideal_target_vectors(
        alpha_e_domain=alpha_core["e_domain"],
        role_label=new_role.role_label,
        required_skills=new_role.required_skills,
    )
    return new_role, e_domain_ideal, e_skills_ideal, v_ideal_new


def process_feedback_event(
    alpha_id: str,
    beta_id: str,
    target_id: str | None,
    w_score: float,
    action: str,
    mu: float = 0.25,
    max_consecutive_declines: int = 5,
) -> dict[str, Any]:
    """
    Log feedback to PostgreSQL and execute the Dual-Layer Negative Feedback Loop
    when action == 'DECLINE' and target_id is provided:
      - Layer 1 (Every decline): Rocchio mu-repulsion on e_skills_ideal ($0 LLM cost)
      - Layer 2 (Every 5th consecutive decline): Contrastive LLM-1 re-projection
    """
    log_match_feedback(
        alpha_id=alpha_id,
        beta_id=beta_id,
        target_id=target_id,
        w_score=w_score,
        action=action,
    )

    if action == "ACCEPT" and target_id:
        with get_pool().connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE role_targets SET rejection_count = 0 WHERE target_id = %s",
                    (target_id,),
                )
            conn.commit()
        return {"status": "logged", "feedback_layer": "RESET_REJECTION_COUNT"}

    if action != "DECLINE" or not target_id:
        return {"status": "logged", "feedback_layer": "LOG_ONLY"}

    target, beta_v_self = _fetch_target_and_candidate_vectors(target_id, beta_id)
    if target is None or beta_v_self is None:
        return {"status": "logged", "feedback_layer": "LOG_ONLY_MISSING_VECTOR"}

    new_rejection_count = target["rejection_count"] + 1
    settings = get_settings()

    # Layer 2: Macro-Scale LLM-1 Re-Projection on 5th consecutive decline
    if new_rejection_count >= max_consecutive_declines:
        alpha_core = _fetch_alpha_core(alpha_id)
        declined_profiles = _fetch_recent_declined_profiles(
            alpha_id=alpha_id,
            target_id=target_id,
            limit=max_consecutive_declines,
        )
        if alpha_core is not None and declined_profiles:
            new_role, e_dom, e_sk, v_ideal_new = _reproject_target_with_llm1(
                alpha_core=alpha_core,
                target=target,
                declined_profiles=declined_profiles,
            )
            with get_pool().connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        UPDATE role_targets
                        SET role_label = %s,
                            required_skills = %s,
                            e_domain_ideal = %s,
                            e_skills_ideal = %s,
                            v_ideal = %s,
                            rejection_count = 0
                        WHERE target_id = %s
                        """,
                        (
                            new_role.role_label,
                            new_role.required_skills,
                            e_dom.tolist(),
                            e_sk.tolist(),
                            v_ideal_new.tolist(),
                            target_id,
                        ),
                    )
                conn.commit()
            return {
                "status": "logged",
                "feedback_layer": "LAYER_2_LLM1_REPROJECTION",
                "rejection_count_reset": True,
                "updated_role": new_role.model_dump(),
            }

    # Layer 1: Micro-Scale Rocchio Vector Repulsion ($0 LLM cost)
    e_dom, e_sk, v_ideal_new = apply_rocchio_repulsion(
        v_ideal=target["v_ideal"],
        v_declined=beta_v_self,
        subvector_dim=settings.subvector_dim,
        mu=mu,
    )
    with get_pool().connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE role_targets
                SET e_domain_ideal = %s,
                    e_skills_ideal = %s,
                    v_ideal = %s,
                    rejection_count = %s
                WHERE target_id = %s
                """,
                (
                    e_dom.tolist(),
                    e_sk.tolist(),
                    v_ideal_new.tolist(),
                    new_rejection_count,
                    target_id,
                ),
            )
        conn.commit()

    return {
        "status": "logged",
        "feedback_layer": "LAYER_1_ROCCHIO_REPULSION",
        "rejection_count": new_rejection_count,
        "mu": mu,
    }