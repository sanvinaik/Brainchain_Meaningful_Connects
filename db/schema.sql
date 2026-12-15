CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS users (
    user_id          TEXT PRIMARY KEY,
    persona_type     TEXT NOT NULL CHECK (persona_type IN ('ALPHA', 'BETA')),
    domain_text      TEXT NOT NULL,
    skills_text      TEXT NOT NULL,
    raw_skill_tags   TEXT[] NOT NULL DEFAULT '{}',
    geo_region       TEXT NOT NULL DEFAULT 'GLOBAL',
    is_active        BOOLEAN NOT NULL DEFAULT TRUE,
    exposure_count   INTEGER NOT NULL DEFAULT 0,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS user_vectors (
    user_id          TEXT PRIMARY KEY REFERENCES users(user_id) ON DELETE CASCADE,
    e_domain         vector(64) NOT NULL,
    e_skills         vector(64) NOT NULL,
    v_self           vector(128) NOT NULL,
    updated_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS role_targets (
    target_id        TEXT PRIMARY KEY,
    alpha_user_id    TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    role_index       INTEGER NOT NULL CHECK (role_index BETWEEN 1 AND 3),
    role_label       TEXT NOT NULL,
    required_skills  TEXT[] NOT NULL DEFAULT '{}',
    e_domain_ideal   vector(64) NOT NULL,
    e_skills_ideal   vector(64) NOT NULL,
    v_ideal          vector(128) NOT NULL,
    rejection_count  INTEGER NOT NULL DEFAULT 0,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (alpha_user_id, role_index)
);

CREATE TABLE IF NOT EXISTS interaction_logs (
    interaction_id   BIGSERIAL PRIMARY KEY,
    alpha_id         TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    beta_id          TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    target_id        TEXT REFERENCES role_targets(target_id) ON DELETE SET NULL,
    w_score          DOUBLE PRECISION NOT NULL,
    action           TEXT NOT NULL CHECK (action IN ('IMPRESSION', 'ACCEPT', 'DECLINE')),
    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_users_active_persona
    ON users (persona_type, is_active, geo_region);

CREATE INDEX IF NOT EXISTS idx_interaction_alpha_beta
    ON interaction_logs (alpha_id, beta_id);

CREATE INDEX IF NOT EXISTS idx_user_vectors_v_self_hnsw
    ON user_vectors USING hnsw (v_self vector_l2_ops)
    WITH (m = 16, ef_construction = 64);