from typing import Any
import numpy as np
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from core.config import get_settings

_pool: ConnectionPool | None = None


def _configure_connection(conn) -> None:
    """Register pgvector type adapter on every pooled connection."""
    register_vector(conn)


def get_pool() -> ConnectionPool:
    """Return the singleton PostgreSQL connection pool, creating it if needed."""
    global _pool
    if _pool is None:
        settings = get_settings()
        _pool = ConnectionPool(
            conninfo=settings.database_url,
            min_size=settings.db_pool_min_size,
            max_size=settings.db_pool_max_size,
            configure=_configure_connection,
            open=True,
        )
    return _pool


def close_pool() -> None:
    """Close the singleton PostgreSQL connection pool cleanly on shutdown."""
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None


def upsert_user_and_vector(
    user_id: str,
    persona_type: str,
    domain_text: str,
    skills_text: str,
    raw_skill_tags: list[str],
    geo_region: str,
    e_domain: np.ndarray,
    e_skills: np.ndarray,
    v_self: np.ndarray,
) -> None:
    """Insert or update a user profile and its factored embedding vectors."""
    with get_pool().connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO users (
                    user_id, persona_type, domain_text, skills_text,
                    raw_skill_tags, geo_region
                )
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (user_id) DO UPDATE SET
                    persona_type   = EXCLUDED.persona_type,
                    domain_text    = EXCLUDED.domain_text,
                    skills_text    = EXCLUDED.skills_text,
                    raw_skill_tags = EXCLUDED.raw_skill_tags,
                    geo_region     = EXCLUDED.geo_region,
                    updated_at     = NOW()
                """,
                (user_id, persona_type, domain_text, skills_text, raw_skill_tags, geo_region),
            )
            cur.execute(
                """
                INSERT INTO user_vectors (user_id, e_domain, e_skills, v_self)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (user_id) DO UPDATE SET
                    e_domain   = EXCLUDED.e_domain,
                    e_skills   = EXCLUDED.e_skills,
                    v_self     = EXCLUDED.v_self,
                    updated_at = NOW()
                """,
                (user_id, e_domain.tolist(), e_skills.tolist(), v_self.tolist()),
            )
        conn.commit()


def replace_role_targets(
    alpha_user_id: str,
    targets: list[dict[str, Any]],
) -> None:
    """Replace all LLM-1 role targets for Person Alpha."""
    with get_pool().connection() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM role_targets WHERE alpha_user_id = %s", (alpha_user_id,))
            for t in targets:
                cur.execute(
                    """
                    INSERT INTO role_targets (
                        target_id, alpha_user_id, role_index, role_label,
                        required_skills, e_domain_ideal, e_skills_ideal, v_ideal
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        t["target_id"],
                        alpha_user_id,
                        t["role_index"],
                        t["role_label"],
                        t["required_skills"],
                        t["e_domain_ideal"].tolist(),
                        t["e_skills_ideal"].tolist(),
                        t["v_ideal"].tolist(),
                    ),
                )
        conn.commit()


def fetch_alpha_profile(alpha_user_id: str) -> dict[str, Any] | None:
    """Fetch Person Alpha's profile, vectors, and all active role_targets."""
    with get_pool().connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT u.user_id, u.domain_text, u.skills_text, u.raw_skill_tags,
                       u.geo_region, v.e_domain, v.e_skills, v.v_self
                FROM users u
                JOIN user_vectors v ON v.user_id = u.user_id
                WHERE u.user_id = %s
                """,
                (alpha_user_id,),
            )
            user_row = cur.fetchone()
            if user_row is None:
                return None

            cur.execute(
                """
                SELECT target_id, role_index, role_label, required_skills,
                       e_domain_ideal, e_skills_ideal, v_ideal, rejection_count
                FROM role_targets
                WHERE alpha_user_id = %s
                ORDER BY role_index ASC
                """,
                (alpha_user_id,),
            )
            target_rows = cur.fetchall()

    role_targets = [
        {
            "target_id": r[0],
            "role_index": r[1],
            "role_label": r[2],
            "required_skills": list(r[3] or []),
            "e_domain_ideal": np.asarray(r[4], dtype=np.float32),
            "e_skills_ideal": np.asarray(r[5], dtype=np.float32),
            "v_ideal": np.asarray(r[6], dtype=np.float32),
            "rejection_count": int(r[7] or 0),
        }
        for r in target_rows
    ]

    return {
        "user_id": user_row[0],
        "domain_text": user_row[1],
        "skills_text": user_row[2],
        "raw_skill_tags": list(user_row[3] or []),
        "geo_region": user_row[4],
        "e_domain": np.asarray(user_row[5], dtype=np.float32),
        "e_skills": np.asarray(user_row[6], dtype=np.float32),
        "v_self": np.asarray(user_row[7], dtype=np.float32),
        "role_targets": role_targets,
    }


def fetch_tier1_hnsw_candidates(
    alpha_user_id: str,
    v_ideal: np.ndarray,
    geo_region: str,
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    """
    Tier 1 HNSW spatial recall using L2 distance over v_self,
    excluding Alpha itself and filtering by geo_region unless GLOBAL.
    """
    settings = get_settings()
    limit = settings.tier1_top_k if top_k is None else top_k
    v_list = v_ideal.tolist()

    with get_pool().connection() as conn:
        with conn.cursor() as cur:
            if geo_region.upper() == "GLOBAL":
                cur.execute(
                    """
                    SELECT u.user_id, u.domain_text, u.skills_text, u.raw_skill_tags,
                           v.e_domain, v.e_skills,
                           (v.v_self <-> %s::vector) AS l2_distance
                    FROM user_vectors v
                    JOIN users u ON u.user_id = v.user_id
                    WHERE u.user_id <> %s
                    ORDER BY v.v_self <-> %s::vector
                    LIMIT %s
                    """,
                    (v_list, alpha_user_id, v_list, limit),
                )
            else:
                cur.execute(
                    """
                    SELECT u.user_id, u.domain_text, u.skills_text, u.raw_skill_tags,
                           v.e_domain, v.e_skills,
                           (v.v_self <-> %s::vector) AS l2_distance
                    FROM user_vectors v
                    JOIN users u ON u.user_id = v.user_id
                    WHERE u.user_id <> %s
                      AND (u.geo_region = %s OR u.geo_region = 'GLOBAL')
                    ORDER BY v.v_self <-> %s::vector
                    LIMIT %s
                    """,
                    (v_list, alpha_user_id, geo_region, v_list, limit),
                )
            rows = cur.fetchall()

    return [
        {
            "user_id": r[0],
            "domain_text": r[1],
            "skills_text": r[2],
            "raw_skill_tags": list(r[3] or []),
            "e_domain": np.asarray(r[4], dtype=np.float32),
            "e_skills": np.asarray(r[5], dtype=np.float32),
            "l2_distance": float(r[6]),
        }
        for r in rows
    ]


def log_match_feedback(
    alpha_id: str,
    beta_id: str,
    target_id: str | None,
    w_score: float,
    action: str,
) -> None:
    """Append an IMPRESSION, ACCEPT, or DECLINE interaction log."""
    with get_pool().connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO interaction_logs (alpha_id, beta_id, target_id, w_score, action)
                VALUES (%s, %s, %s, %s, %s)
                """,
                (alpha_id, beta_id, target_id, w_score, action),
            )
        conn.commit()