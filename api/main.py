"""
api/main.py — FastAPI service for the Conversation Evaluation System.

Endpoints
---------
GET  /health          → liveness + readiness check
POST /evaluate        → evaluate a single conversation
POST /batch-evaluate  → evaluate multiple conversations

Run:
    uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
"""

import logging
import sys
import time
import uuid
from pathlib import Path
from typing import Optional

# Allow imports from project root
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, validator

from config import API_TITLE, API_VERSION, LOG_FORMAT, LOG_LEVEL

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=getattr(logging, LOG_LEVEL, logging.INFO), format=LOG_FORMAT)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------
app = FastAPI(
    title=API_TITLE,
    version=API_VERSION,
    description=(
        "Production-grade REST API for evaluating conversations against "
        "399+ psychological and behavioural facets using FAISS + Qwen2-7B."
    ),
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Global pipeline (lazy-loaded on first request)
# ---------------------------------------------------------------------------
_pipeline = None
_pipeline_ready = False
_pipeline_error: Optional[str] = None


def _get_pipeline():
    """Return the singleton EvaluationPipeline, initialising it if needed."""
    global _pipeline, _pipeline_ready, _pipeline_error
    if _pipeline is not None:
        return _pipeline
    try:
        from src.inference import EvaluationPipeline
        _pipeline = EvaluationPipeline()
        # Pre-warm embeddings + FAISS (not LLM — that's lazy)
        _pipeline._ensure_embed_model()
        _pipeline._ensure_index()
        _pipeline_ready = True
        logger.info("Pipeline initialised successfully.")
    except Exception as exc:
        _pipeline_error = str(exc)
        logger.error("Failed to initialise pipeline: %s", exc)
        raise RuntimeError(f"Pipeline init failed: {exc}") from exc
    return _pipeline


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class EvaluateRequest(BaseModel):
    conversation: str = Field(
        ...,
        min_length=10,
        example=(
            "User: I want to start a startup but I'm scared of failing.\n"
            "Assistant: Start small, validate your idea, and talk to users."
        ),
        description="Full conversation text (user + assistant turns).",
    )
    conversation_id: Optional[str] = Field(
        None,
        example="conv_001",
        description="Optional client-supplied ID; auto-generated if omitted.",
    )
    top_k: int = Field(15, ge=1, le=50, description="Number of facets to retrieve.")
    save_output: bool = Field(False, description="Persist result to outputs/ directory.")

    @validator("conversation")
    def no_empty_lines_only(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("conversation must not be blank.")
        return v


class BatchEvaluateRequest(BaseModel):
    conversations: list[EvaluateRequest] = Field(
        ..., min_items=1, max_items=50,
        description="List of conversations to evaluate (max 50 per batch).",
    )


class FacetScoreOut(BaseModel):
    facet: str
    score: int
    confidence: float
    reason: str
    category: Optional[str] = None
    subcategory: Optional[str] = None


class CategoryScoreOut(BaseModel):
    category: str
    avg_score: float
    avg_confidence: float
    facet_count: int
    top_facet: str


class EvaluateResponse(BaseModel):
    conversation_id: str
    num_facets_evaluated: int
    elapsed_seconds: float
    facet_scores: list[FacetScoreOut]
    category_scores: list[CategoryScoreOut]
    summary: dict


class HealthResponse(BaseModel):
    status: str
    version: str
    pipeline_ready: bool
    pipeline_error: Optional[str]
    uptime_seconds: float


# ---------------------------------------------------------------------------
# Startup time
# ---------------------------------------------------------------------------
_start_time = time.time()


# ---------------------------------------------------------------------------
# Middleware: request logging
# ---------------------------------------------------------------------------

@app.middleware("http")
async def log_requests(request: Request, call_next):
    t0 = time.time()
    response = await call_next(request)
    elapsed = round(time.time() - t0, 3)
    logger.info(
        "%s %s -> %d (%.3fs)",
        request.method,
        request.url.path,
        response.status_code,
        elapsed,
    )
    return response


# ---------------------------------------------------------------------------
# Exception handlers
# ---------------------------------------------------------------------------

@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    logger.error("Unhandled error on %s: %s", request.url.path, exc, exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"error": "Internal server error", "detail": str(exc)},
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    tags=["Operations"],
)
async def health():
    """Return API liveness and pipeline readiness status."""
    return HealthResponse(
        status="ok",
        version=API_VERSION,
        pipeline_ready=_pipeline_ready,
        pipeline_error=_pipeline_error,
        uptime_seconds=round(time.time() - _start_time, 1),
    )


@app.post(
    "/evaluate",
    response_model=EvaluateResponse,
    summary="Evaluate a single conversation",
    tags=["Evaluation"],
    status_code=status.HTTP_200_OK,
)
async def evaluate(req: EvaluateRequest):
    """
    Evaluate a conversation against the facet taxonomy.

    Returns per-facet scores (1–5), combined confidence, and
    category-level aggregates.
    """
    try:
        pipeline = _get_pipeline()
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        )

    try:
        result = pipeline.evaluate(
            conversation=req.conversation,
            conversation_id=req.conversation_id or f"conv_{uuid.uuid4().hex[:8]}",
            save_output=req.save_output,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))
    except Exception as exc:
        logger.error("Evaluation error: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Evaluation failed: {exc}",
        )

    # Build raw results with category metadata
    raw = getattr(result, "_raw_results", None)
    if raw is None:
        raw = [r.model_dump() for r in result.results]

    facet_out = [
        FacetScoreOut(
            facet=d.get("facet", ""),
            score=d.get("score", 0),
            confidence=d.get("confidence", 0.0),
            reason=d.get("reason", ""),
            category=d.get("category"),
            subcategory=d.get("subcategory"),
        )
        for d in raw
    ]

    cat_out = [
        CategoryScoreOut(
            category=cat,
            avg_score=data["avg_score"],
            avg_confidence=data["avg_confidence"],
            facet_count=data["facet_count"],
            top_facet=data["top_facet"],
        )
        for cat, data in result.category_scores.items()
    ]

    return EvaluateResponse(
        conversation_id=result.conversation_id,
        num_facets_evaluated=result.num_facets_evaluated,
        elapsed_seconds=result.elapsed_seconds,
        facet_scores=facet_out,
        category_scores=cat_out,
        summary=result.summary,
    )


@app.post(
    "/batch-evaluate",
    response_model=list[EvaluateResponse],
    summary="Evaluate multiple conversations",
    tags=["Evaluation"],
    status_code=status.HTTP_200_OK,
)
async def batch_evaluate(req: BatchEvaluateRequest):
    """
    Evaluate up to 50 conversations in a single request.
    Results are returned in the same order as the input.
    """
    try:
        pipeline = _get_pipeline()
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))

    responses: list[EvaluateResponse] = []
    errors: list[dict] = []

    for i, item in enumerate(req.conversations):
        try:
            result = pipeline.evaluate(
                conversation=item.conversation,
                conversation_id=item.conversation_id or f"conv_batch_{i}_{uuid.uuid4().hex[:6]}",
                save_output=item.save_output,
            )
            raw = getattr(result, "_raw_results", [r.model_dump() for r in result.results])

            facet_out = [
                FacetScoreOut(
                    facet=d.get("facet", ""),
                    score=d.get("score", 0),
                    confidence=d.get("confidence", 0.0),
                    reason=d.get("reason", ""),
                    category=d.get("category"),
                    subcategory=d.get("subcategory"),
                )
                for d in raw
            ]
            cat_out = [
                CategoryScoreOut(
                    category=cat,
                    avg_score=data["avg_score"],
                    avg_confidence=data["avg_confidence"],
                    facet_count=data["facet_count"],
                    top_facet=data["top_facet"],
                )
                for cat, data in result.category_scores.items()
            ]
            responses.append(
                EvaluateResponse(
                    conversation_id=result.conversation_id,
                    num_facets_evaluated=result.num_facets_evaluated,
                    elapsed_seconds=result.elapsed_seconds,
                    facet_scores=facet_out,
                    category_scores=cat_out,
                    summary=result.summary,
                )
            )
        except Exception as exc:
            logger.error("Batch item %d failed: %s", i, exc)
            errors.append({"index": i, "error": str(exc)})

    if errors:
        logger.warning("%d / %d batch items failed.", len(errors), len(req.conversations))

    return responses


# ---------------------------------------------------------------------------
# Startup event: pre-warm pipeline
# ---------------------------------------------------------------------------

@app.on_event("startup")
async def startup_event():
    """Pre-warm embedding model and FAISS index on server start."""
    logger.info("API starting up — pre-warming pipeline ...")
    try:
        _get_pipeline()
        logger.info("Pipeline pre-warmed successfully.")
    except Exception as exc:
        logger.warning("Pipeline pre-warm failed (will retry on first request): %s", exc)
