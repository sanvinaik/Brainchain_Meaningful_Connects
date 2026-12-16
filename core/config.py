from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # PostgreSQL / pgvector
    database_url: str = Field(
        default="postgresql://brainchain:brainchain_dev@localhost:5432/brainchain",
        alias="DATABASE_URL",
    )
    db_pool_min_size: int = Field(default=2, alias="DB_POOL_MIN_SIZE")
    db_pool_max_size: int = Field(default=10, alias="DB_POOL_MAX_SIZE")

    # OpenAI Models & Embeddings
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    embedding_model: str = Field(default="text-embedding-3-small", alias="EMBEDDING_MODEL")
    llm_model: str = Field(default="gpt-5.4-nano", alias="LLM_MODEL")
    subvector_dim: int = Field(default=64, alias="SUBVECTOR_DIM")

    # Retrieval & Synergy Gating
    tier1_top_k: int = Field(default=100, alias="TIER1_TOP_K")
    synergy_tau: float = Field(default=0.72, alias="SYNERGY_TAU")
    team_redundancy_ceiling: float = Field(default=0.70, alias="TEAM_REDUNDANCY_CEILING")

    # Tier 2 Objective Alignment & Sweet-Spot Parameters
    target_fit_weight: float = Field(default=0.65, alias="TARGET_FIT_WEIGHT")
    use_calibrated_sweet_spot: bool = Field(default=False, alias="USE_CALIBRATED_SWEET_SPOT")
    sweet_spot_mu: float = Field(default=0.25, alias="SWEET_SPOT_MU")
    sweet_spot_sigma: float = Field(default=0.20, alias="SWEET_SPOT_SIGMA")

    @property
    def total_vector_dim(self) -> int:
        return self.subvector_dim * 2


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()