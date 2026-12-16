from functools import lru_cache
import numpy as np
from openai import OpenAI

from core.config import get_settings


@lru_cache(maxsize=1)
def get_openai_client() -> OpenAI:
    settings = get_settings()
    return OpenAI(api_key=settings.openai_api_key)


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Normalize a 1D float32 array to unit L2 norm (1.0)."""
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-12:
        raise ValueError("Cannot L2-normalize a zero-norm embedding vector")
    return arr / norm


def embed_slice(text: str, dim: int | None = None) -> np.ndarray:
    """
    Generate a single L2-normalized sub-vector slice using Matryoshka dimensions.
    """
    settings = get_settings()
    target_dim = dim or settings.subvector_dim
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Cannot embed empty text")

    client = get_openai_client()
    response = client.embeddings.create(
        model=settings.embedding_model,
        input=cleaned,
        dimensions=target_dim,
    )
    raw = np.array(response.data[0].embedding, dtype=np.float32)
    return l2_normalize(raw)


def build_self_vectors(
    domain_text: str,
    skills_text: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build independently normalized 64D domain and skill slices, then concatenate
    them into the 128D v_self vector: [Norm(E_domain) || Norm(E_skills)].
    """
    settings = get_settings()
    dim = settings.subvector_dim

    e_domain = embed_slice(domain_text, dim=dim)
    e_skills = embed_slice(skills_text, dim=dim)
    v_self = np.concatenate([e_domain, e_skills], axis=0).astype(np.float32)
    return e_domain, e_skills, v_self


def build_ideal_target_vectors(
    alpha_e_domain: np.ndarray,
    role_label: str,
    required_skills: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Domain-Anchor Locked target construction:
    Copies Alpha's exact normalized e_domain into the first 64 dims and embeds
    the LLM-1 missing role + skills into the last 64 dims.
    """
    settings = get_settings()
    dim = settings.subvector_dim

    e_domain_ideal = l2_normalize(np.asarray(alpha_e_domain, dtype=np.float32))
    skill_query = f"Role: {role_label}. Required technical skills: {', '.join(required_skills)}"
    e_skills_ideal = embed_slice(skill_query, dim=dim)
    v_ideal = np.concatenate([e_domain_ideal, e_skills_ideal], axis=0).astype(np.float32)
    return e_domain_ideal, e_skills_ideal, v_ideal