from contextlib import contextmanager
from typing import Any, Generator
import numpy as np
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from core.config import get_settings

_pool: ConnectionPool | None = None


def _configure_connection(conn: Any) -> None:
    """Register pgvector binary/text adapters on every pooled connection."""
    register_vector(conn)


def init_db_pool() -> ConnectionPool:
    """Initialize the global PostgreSQL connection pool once at startup."""
    global _pool
    if _pool is None:
        settings = get_settings()
        _pool = ConnectionPool(
            conninfo=settings.database_url,
            min_size=settings.db_pool_min_size,
            max_size=settings.db_pool_max_size,
            configure=_configure_connection,
            kwargs={"row_factory": dict_row},
        )
    return _pool


def close_db_pool() -> None:
    """Gracefully close all pooled connections on app shutdown."""
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None


@contextmanager
def get_db_conn() -> Generator[Any, None, None]:
    """Yield a pooled connection with automatic commit/rollback handling."""
    pool = init_db_pool()
    with pool.connection() as conn:
        yield conn


def upsert_user_and_vector(
    user_id: str,
    persona_type: str,
    domain_text: str,
    skills_text: str,
    raw_skill_tags: list[str],
    e_domain: np.ndarray,
    e_skills: np.ndarray,
    v_self: np.ndarray,
    geo_region: str = "GLOBAL",
    is_active: bool = True,
) -> None:
    """Atomically insert or update a user's profile metadata and baseline vectors."""
    with get_db_conn() as conn:
        with conn.transaction():
            conn.execute(
                """
                INSERT INTO users (
                    user_id, persona_type, domain_text, skills_text,
                    raw_skill_tags, geo_region, is_active, updated_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, NOW())
                ON CONFLICT (user_id) DO UPDATE SET
                    persona_type   = EXCLUDED.persona_type,
                    domain_text    = EXCLUDED.domain_text,
                    skills_text    = EXCLUDED.skills_text,
                    raw_skill_tags = EXCLUDED.raw_skill_tags,
                    geo_region     = EXCLUDED.geo_region,
                    is_active      = EXCLUDED.is_active,
                    updated_at     = NOW();
                """,
                (
                    user_id,
                    persona_type,
                    domain_text,
                    skills_text,
                    raw_skill_tags,
                    geo_region,
                    is_active,
                ),
            )
            conn.execute(
                """
                INSERT INTO user_vectors (user_id, e_domain, e_skills, v_self, updated_at)
                VALUES (%s, %s, %s, %s, NOW())
                ON CONFLICT (user_id) DO UPDATE SET
                    e_domain   = EXCLUDED.e_domain,
                    e_skills   = EXCLUDED.e_skills,
                    v_self     = EXCLUDED.v_self,
                    updated_at = NOW();
                """,
                (user_id, e_domain, e_skills, v_self),
            )


def replace_role_targets(alpha_user_id: str, targets: list[dict[str, Any]]) -> None:
    """Replace all LLM-1 missing role targets for a given Person Alpha atomically."""
    with get_db_conn() as conn:
        with conn.transaction():
            conn.execute(
                "DELETE FROM role_targets WHERE alpha_user_id = %s;",
                (alpha_user_id,),
            )
            for target in targets:
                conn.execute(
                    """
                    INSERT INTO role_targets (
                        target_id, alpha_user_id, role_index, role_label,
                        required_skills, e_domain_ideal, e_skills_ideal, v_ideal
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s);
                    """,
                    (
                        target["target_id"],
                        alpha_user_id,
                        target["role_index"],
                        target["role_label"],
                        target["required_skills"],
                        target["e_domain_ideal"],
                        target["e_skills_ideal"],
                        target["v_ideal"],
                    ),
                )


def fetch_alpha_profile(alpha_user_id: str) -> dict[str, Any] | None:
    """Fetch Person Alpha's profile metadata, self sub-vectors, and role targets."""
    with get_db_conn() as conn:
        alpha_row = conn.execute(
            """
            SELECT u.user_id, u.domain_text, u.skills_text, u.raw_skill_tags,
                   u.geo_region, v.e_domain, v.e_skills, v.v_self
            FROM users u
            JOIN user_vectors v ON u.user_id = v.user_id
            WHERE u.user_id = %s AND u.persona_type = 'ALPHA';
            """,
            (alpha_user_id,),
        ).fetchone()

        if alpha_row is None:
            return None

        target_rows = conn.execute(
            """
            SELECT target_id, role_index, role_label, required_skills,
                   e_domain_ideal, e_skills_ideal, v_ideal, rejection_count
            FROM role_targets
            WHERE alpha_user_id = %s
            ORDER BY role_index ASC;
            """,
            (alpha_user_id,),
        ).fetchall()

        alpha_row["role_targets"] = target_rows
        return alpha_row


def fetch_tier1_hnsw_candidates(
    alpha_user_id: str,
    v_ideal: np.ndarray,
    geo_region: str = "GLOBAL",
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    """
    Tier 1 Spatial Recall:
    Query pgvector HNSW index for the top K nearest active BETA builders,
    excluding Alpha and any builders already logged in interaction_logs.
    """
    settings = get_settings()
    k = top_k or settings.tier1_top_k

    with get_db_conn() as conn:
        conn.execute(f"SET LOCAL hnsw.ef_search = {int(settings.hnsw_ef_search)};")

        if geo_region == "GLOBAL":
            rows = conn.execute(
                """
                SELECT u.user_id, u.domain_text, u.skills_text, u.raw_skill_tags,
                       u.geo_region, u.exposure_count,
                       v.e_domain, v.e_skills, v.v_self,
                       (v.v_self <-> %s) AS l2_distance
                FROM user_vectors v
                JOIN users u ON u.user_id = v.user_id
                WHERE u.persona_type = 'BETA'
                  AND u.is_active = TRUE
                  AND u.user_id != %s
                  AND u.user_id NOT IN (
                      SELECT beta_id FROM interaction_logs WHERE alpha_id = %s
                  )
                ORDER BY v.v_self <-> %s
                LIMIT %s;
                """,
                (v_ideal, alpha_user_id, alpha_user_id, v_ideal, k),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT u.user_id, u.domain_text, u.skills_text, u.raw_skill_tags,
                       u.geo_region, u.exposure_count,
                       v.e_domain, v.e_skills, v.v_self,
                       (v.v_self <-> %s) AS l2_distance
                FROM user_vectors v
                JOIN users u ON u.user_id = v.user_id
                WHERE u.persona_type = 'BETA'
                  AND u.is_active = TRUE
                  AND u.geo_region = %s
                  AND u.user_id != %s
                  AND u.user_id NOT IN (
                      SELECT beta_id FROM interaction_logs WHERE alpha_id = %s
                  )
                ORDER BY v.v_self <-> %s
                LIMIT %s;
                """,
                (v_ideal, geo_region, alpha_user_id, alpha_user_id, v_ideal, k),
            ).fetchall()

    return rows


def log_interaction(
    alpha_id: str,
    beta_id: str,
    target_id: str | None,
    w_score: float,
    action: str,
) -> None:
    """Record an IMPRESSION, ACCEPT, or DECLINE event and update counters."""
    with get_db_conn() as conn:
        with conn.transaction():
            conn.execute(
                """
                INSERT INTO interaction_logs (alpha_id, beta_id, target_id, w_score, action)
                VALUES (%s, %s, %s, %s, %s);
                """,
                (alpha_id, beta_id, target_id, w_score, action),
            )
            if action == "IMPRESSION":
                conn.execute(
                    "UPDATE users SET exposure_count = exposure_count + 1 WHERE user_id = %s;",
                    (beta_id,),
                )
            elif action == "DECLINE" and target_id is not None:
                conn.execute(
                    "UPDATE role_targets SET rejection_count = rejection_count + 1 WHERE target_id = %s;",
                    (target_id,),
                )