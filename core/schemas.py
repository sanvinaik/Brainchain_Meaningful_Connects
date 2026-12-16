from typing import Literal
from pydantic import BaseModel, Field, field_validator


class OnboardAlphaRequest(BaseModel):
    user_id: str = Field(..., min_length=1, max_length=128)
    domain_text: str = Field(..., min_length=10)
    skills_text: str = Field(..., min_length=3)
    raw_skill_tags: list[str] = Field(default_factory=list)
    geo_region: str = Field(default="GLOBAL", min_length=2, max_length=64)

    @field_validator("raw_skill_tags")
    @classmethod
    def normalize_tags(cls, tags: list[str]) -> list[str]:
        return sorted({t.strip().lower() for t in tags if t and t.strip()})


class OnboardBetaRequest(BaseModel):
    user_id: str = Field(..., min_length=1, max_length=128)
    domain_text: str = Field(..., min_length=5)
    skills_text: str = Field(..., min_length=3)
    raw_skill_tags: list[str] = Field(default_factory=list)
    geo_region: str = Field(default="GLOBAL", min_length=2, max_length=64)

    @field_validator("raw_skill_tags")
    @classmethod
    def normalize_tags(cls, tags: list[str]) -> list[str]:
        return sorted({t.strip().lower() for t in tags if t and t.strip()})


class MissingRoleSpec(BaseModel):
    role_index: int = Field(..., ge=1, le=3)
    role_label: str = Field(..., min_length=2, max_length=120)
    required_skills: list[str] = Field(..., min_length=1, max_length=12)

    @field_validator("required_skills")
    @classmethod
    def normalize_required_skills(cls, skills: list[str]) -> list[str]:
        cleaned = [s.strip().lower() for s in skills if s and s.strip()]
        if not cleaned:
            raise ValueError("required_skills must contain at least one non-empty skill")
        return list(dict.fromkeys(cleaned))


class RoleDecompositionResponse(BaseModel):
    roles: list[MissingRoleSpec] = Field(..., min_length=1, max_length=3)


class SynergyBreakdown(BaseModel):
    domain_cosine: float
    skills_cosine: float
    target_skills_cosine: float
    domain_alignment: float = Field(..., ge=0.0, le=1.0)
    target_skill_match: float = Field(..., ge=0.0, le=1.0)
    skill_complementarity: float = Field(..., ge=0.0, le=1.0)
    effective_skill_score: float = Field(..., ge=0.0, le=1.0)
    w_score: float = Field(..., ge=0.0, le=1.0)


class GatedCandidate(BaseModel):
    beta_user_id: str
    target_id: str
    role_index: int
    role_label: str
    domain_text: str
    skills_text: str
    raw_skill_tags: list[str]
    l2_distance: float
    scores: SynergyBreakdown


class TeamAssemblyResult(BaseModel):
    alpha_user_id: str
    selected_members: list[GatedCandidate]
    unfilled_role_indices: list[int] = Field(default_factory=list)
    total_tier1_evaluated: int
    total_tier2_passed: int


class MilestoneTask(BaseModel):
    phase: str = Field(..., min_length=2)
    alpha_action: str = Field(..., min_length=5)
    beta_action: str = Field(..., min_length=5)
    deliverable: str = Field(..., min_length=5)
    cited_skills: list[str] = Field(default_factory=list)


class ProjectBlueprint(BaseModel):
    project_title: str = Field(..., min_length=3)
    problem_statement: str = Field(..., min_length=10)
    synergy_rationale: str = Field(..., min_length=10)
    milestones: list[MilestoneTask] = Field(..., min_length=2, max_length=4)


class FeedbackRequest(BaseModel):
    alpha_id: str
    beta_id: str
    target_id: str | None = None
    w_score: float = Field(..., ge=0.0, le=1.0)
    action: Literal["IMPRESSION", "ACCEPT", "DECLINE"]