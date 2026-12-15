from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # PostgreSQL + pgvector connection
    database_url: str = Field(
        default="postgresql://brainchain:brainchain_dev@localhost:5432/brainchain_db"
    )
    db_pool_min_size: int = Field(default=2, ge=1)
    db_pool_max_size: int = Field(default=10, ge=2)

    # LLM & Embedding provider config
    openai_api_key: str = Field(default="")
    embedding_model: str = Field(default="text-embedding-3-small")
    llm_model: str = Field(default="gpt-4o-mini")

    # Factored vector dimensions (64D Domain + 64D Skills = 128D Total)
    subvector_dim: int = Field(default=64, gt=0)

    # Tier 1 HNSW spatial recall parameters
    tier1_top_k: int = Field(default=100, ge=10)
    hnsw_ef_search: int = Field(default=100, ge=10)

    # Tier 2 synergy gate parameters
    use_calibrated_sweet_spot: bool = Field(default=False)
    synergy_tau: float = Field(default=0.72, ge=0.0, le=1.0)
    sweet_spot_mu: float = Field(default=0.25, ge=-1.0, le=1.0)
    sweet_spot_sigma: float = Field(default=0.30, gt=0.0)
    team_redundancy_ceiling: float = Field(default=0.70, ge=0.0, le=1.0)

    @property
    def total_vector_dim(self) -> int:
        return self.subvector_dim * 2


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()