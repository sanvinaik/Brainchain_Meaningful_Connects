from contextlib import asynccontextmanager
import time
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from core.config import get_settings
from core.feedback_loop import process_feedback_event
from core.llm1_onboarding import onboard_alpha, onboard_beta
from core.llm2_blueprint import generate_project_blueprint
from core.retrieval_gate import run_tier1_tier2_pipeline
from core.schemas import (
    FeedbackRequest,
    OnboardAlphaRequest,
    OnboardBetaRequest,
)
from db.database import (
    close_pool,
    fetch_alpha_profile,
    get_pool,
)


class MatchRequest(BaseModel):
    alpha_user_id: str = Field(..., min_length=1, max_length=128)
    tau: float | None = Field(default=None, ge=0.0, le=1.0)
    top_k_per_role: int | None = Field(default=None, ge=1, le=500)
    target_fit_weight: float | None = Field(default=None, ge=0.0, le=1.0)
    generate_blueprints: bool = Field(default=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize psycopg connection pool once on startup and close cleanly on shutdown
    get_pool()
    yield
    close_pool()


app = FastAPI(
    title="BrainChain V1 Vertical Slice API",
    description="Asymmetric Role-Gap Retrieval, Factored Synergy Gating, Dual-Layer Feedback, and Grounded Blueprint Synthesis",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health_check() -> dict[str, Any]:
    settings = get_settings()
    return {
        "status": "ok",
        "vector_dim": settings.total_vector_dim,
        "subvector_dim": settings.subvector_dim,
        "synergy_tau": settings.synergy_tau,
        "target_fit_weight": settings.target_fit_weight,
        "calibrated_sweet_spot": settings.use_calibrated_sweet_spot,
    }


@app.post("/onboard/alpha")
def api_onboard_alpha(req: OnboardAlphaRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        result = onboard_alpha(req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Alpha onboarding failed: {exc}") from exc

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {**result, "latency_ms": latency_ms}


@app.post("/onboard/beta")
def api_onboard_beta(req: OnboardBetaRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        result = onboard_beta(req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Beta onboarding failed: {exc}") from exc

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {**result, "latency_ms": latency_ms}


@app.post("/match")
def api_match_collaborators(req: MatchRequest) -> dict[str, Any]:
    t_total_start = time.perf_counter()

    try:
        t_retrieval_start = time.perf_counter()
        assembly = run_tier1_tier2_pipeline(
            alpha_user_id=req.alpha_user_id,
            tau=req.tau,
            top_k_per_role=req.top_k_per_role,
            target_fit_weight=req.target_fit_weight,
        )
        tier1_tier2_ms = round((time.perf_counter() - t_retrieval_start) * 1000.0, 2)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Tier 1/2 retrieval failed: {exc}") from exc

    blueprints: list[dict[str, Any]] = []
    tier3_ms = 0.0

    if req.generate_blueprints and assembly.selected_members:
        alpha_profile = fetch_alpha_profile(req.alpha_user_id)
        if alpha_profile is None:
            raise HTTPException(status_code=404, detail=f"Person Alpha '{req.alpha_user_id}' not found")

        t_tier3_start = time.perf_counter()
        for member in assembly.selected_members:
            bp_result = generate_project_blueprint(
                alpha_profile=alpha_profile,
                candidate=member,
            )
            blueprints.append(bp_result)
        tier3_ms = round((time.perf_counter() - t_tier3_start) * 1000.0, 2)

    total_ms = round((time.perf_counter() - t_total_start) * 1000.0, 2)

    return {
        "alpha_user_id": assembly.alpha_user_id,
        "funnel_stats": {
            "total_tier1_evaluated": assembly.total_tier1_evaluated,
            "total_tier2_passed": assembly.total_tier2_passed,
            "selected_team_size": len(assembly.selected_members),
            "unfilled_role_indices": assembly.unfilled_role_indices,
        },
        "latency_ms": {
            "tier1_tier2_retrieval": tier1_tier2_ms,
            "tier3_llm2_synthesis": tier3_ms,
            "total": total_ms,
        },
        "selected_members": [m.model_dump() for m in assembly.selected_members],
        "project_blueprints": blueprints,
    }


@app.post("/feedback")
def api_log_feedback(req: FeedbackRequest) -> dict[str, Any]:
    try:
        result = process_feedback_event(
            alpha_id=req.alpha_id,
            beta_id=req.beta_id,
            target_id=req.target_id,
            w_score=req.w_score,
            action=req.action,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to process feedback: {exc}") from exc

    return {
        **result,
        "alpha_id": req.alpha_id,
        "beta_id": req.beta_id,
        "action": req.action,
    }