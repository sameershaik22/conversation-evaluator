"""
End-to-end inference pipeline for the Conversation Evaluation System.

Pipeline:
  Conversation text
    → Embedding (all-MiniLM-L6-v2)
    → FAISS retrieval (top-k relevant facets)
    → Qwen2-7B-Instruct scoring
    → Structured JSON output
"""

import json
import logging
import time
import uuid
from pathlib import Path
from typing import Optional

import numpy as np
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

from src.embeddings import embed_text, generate_embeddings, load_embeddings, load_model
from src.retrieval import build_index, load_index, retrieve_top_facets
from src.scorer import FacetScore, get_pipeline, score_facets
from src.analytics import (
    compute_category_scores,
    compute_combined_confidence,
    overall_summary,
)
from config import (
    DEFAULT_TOP_K,
    DEFAULT_SCORE_THRESHOLD,
    MAX_FACETS_PER_LLM_CALL,
    EMBEDDING_MODEL,
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = BASE_DIR / "outputs"


# ---------------------------------------------------------------------------
# Output schema
# ---------------------------------------------------------------------------

class EvaluationResult(BaseModel):
    """Full evaluation result for one conversation."""

    conversation_id: str = Field(default_factory=lambda: f"conv_{uuid.uuid4().hex[:8]}")
    conversation: str
    top_k: int
    num_facets_evaluated: int
    elapsed_seconds: float
    results: list[FacetScore]
    category_scores: dict = Field(default_factory=dict)
    summary: dict = Field(default_factory=dict)

    def to_dict(self) -> dict:
        data = self.model_dump()
        data["results"] = [r.model_dump() for r in self.results]
        return data

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def save(self, output_dir: Path = OUTPUTS_DIR) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / f"{self.conversation_id}.json"
        out_path.write_text(self.to_json(), encoding="utf-8")
        logger.info("Saved evaluation to %s", out_path)
        return out_path


# ---------------------------------------------------------------------------
# Pipeline class (lazy singleton components)
# ---------------------------------------------------------------------------

class EvaluationPipeline:
    """
    Lazy-loading evaluation pipeline.  Components are loaded on first call.
    After initialisation the same instance should be reused for all requests.
    """

    def __init__(
        self,
        top_k: int = DEFAULT_TOP_K,
        score_threshold: float = DEFAULT_SCORE_THRESHOLD,
        max_facets_per_llm_call: int = MAX_FACETS_PER_LLM_CALL,
        embedding_model_name: str = EMBEDDING_MODEL,
        llm_model_name: Optional[str] = None,
    ) -> None:
        self.top_k = top_k
        self.score_threshold = score_threshold
        self.max_facets_per_llm_call = max_facets_per_llm_call
        self.embedding_model_name = embedding_model_name
        self.llm_model_name = llm_model_name

        # Lazy-loaded components
        self._embed_model: Optional[SentenceTransformer] = None
        self._faiss_index = None
        self._faiss_meta: Optional[dict] = None
        self._llm_pipe = None

    # ------------------------------------------------------------------ #
    #  Private initialisation helpers                                      #
    # ------------------------------------------------------------------ #

    def _ensure_embed_model(self) -> SentenceTransformer:
        if self._embed_model is None:
            logger.info("Initialising embedding model …")
            self._embed_model = load_model(self.embedding_model_name)
        return self._embed_model

    def _ensure_index(self):
        if self._faiss_index is None or self._faiss_meta is None:
            logger.info("Initialising FAISS index …")
            try:
                self._faiss_index, self._faiss_meta = load_index()
            except FileNotFoundError:
                logger.warning(
                    "FAISS index not found — building from embeddings …"
                )
                try:
                    embeddings, df = load_embeddings()
                except FileNotFoundError:
                    logger.warning("Embeddings not found — running full setup …")
                    embeddings, df = generate_embeddings(
                        model=self._ensure_embed_model()
                    )
                self._faiss_index = build_index(embeddings, df, force_rebuild=True)
                self._faiss_index, self._faiss_meta = load_index()
        return self._faiss_index, self._faiss_meta

    def _ensure_llm(self):
        if self._llm_pipe is None:
            logger.info("Initialising LLM pipeline …")
            self._llm_pipe = get_pipeline(model_name=self.llm_model_name)
        return self._llm_pipe

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def initialise(self) -> None:
        """Pre-load all components (useful at server start-up)."""
        self._ensure_embed_model()
        self._ensure_index()
        self._ensure_llm()
        logger.info("Pipeline fully initialised.")

    def evaluate(
        self,
        conversation: str,
        conversation_id: Optional[str] = None,
        save_output: bool = False,
    ) -> EvaluationResult:
        """
        Run the full evaluation pipeline on a conversation string.

        Parameters
        ----------
        conversation    : The conversation text (user + assistant turns).
        conversation_id : Optional identifier; auto-generated if not given.
        save_output     : Whether to persist the result JSON to outputs/.

        Returns
        -------
        EvaluationResult pydantic model.
        """
        if not conversation.strip():
            raise ValueError("Conversation text must not be empty.")

        t_start = time.time()
        conv_id = conversation_id or f"conv_{uuid.uuid4().hex[:8]}"

        logger.info("[%s] Embedding conversation …", conv_id)
        embed_model = self._ensure_embed_model()
        q_vec: np.ndarray = embed_text(conversation, model=embed_model)

        logger.info("[%s] Retrieving top-%d facets …", conv_id, self.top_k)
        faiss_idx, faiss_meta = self._ensure_index()
        retrieved: list[dict] = retrieve_top_facets(
            q_vec,
            index=faiss_idx,
            meta=faiss_meta,
            top_k=self.top_k,
            score_threshold=self.score_threshold,
        )

        if not retrieved:
            logger.warning("[%s] No facets retrieved above threshold — lowering threshold.", conv_id)
            retrieved = retrieve_top_facets(
                q_vec,
                index=faiss_idx,
                meta=faiss_meta,
                top_k=self.top_k,
                score_threshold=0.0,
            )

        logger.info("[%s] Scoring %d retrieved facets ...", conv_id, len(retrieved))
        llm_pipe = self._ensure_llm()
        scores: list[FacetScore] = score_facets(
            conversation=conversation,
            facets=retrieved,
            pipe=llm_pipe,
            max_facets_per_call=self.max_facets_per_llm_call,
        )

        # Build a retrieval_score lookup for combined confidence
        retrieval_map: dict[str, float] = {
            r["facet_name"]: r.get("retrieval_score", 0.0) for r in retrieved
        }

        # Apply combined confidence (Task 8) and attach category metadata
        results_dicts: list[dict] = []
        for fs in scores:
            ret_score = retrieval_map.get(fs.facet, 0.0)
            combined_conf = compute_combined_confidence(fs.confidence, ret_score)
            # Find matching retrieved facet for category/subcategory
            matched = next(
                (r for r in retrieved if r.get("facet_name") == fs.facet), {}
            )
            results_dicts.append(
                {
                    "facet": fs.facet,
                    "score": fs.score,
                    "confidence": combined_conf,
                    "facet_confidence": combined_conf,
                    "llm_confidence": fs.confidence,
                    "retrieval_score": round(ret_score, 4),
                    "reason": fs.reason,
                    "category": matched.get("category", "Unknown"),
                    "subcategory": matched.get("subcategory", "General"),
                }
            )

        # Compute category analytics (Task 2)
        cat_scores = compute_category_scores(results_dicts)
        eval_summary = overall_summary(results_dicts, cat_scores, round(time.time() - t_start, 2))

        elapsed = round(time.time() - t_start, 2)
        logger.info(
            "[%s] Pipeline complete in %.1fs — %d facets, %d categories.",
            conv_id, elapsed, len(scores), len(cat_scores),
        )

        # Rebuild FacetScore list with updated confidence values
        final_scores = [
            FacetScore(
                facet=d["facet"],
                score=d["score"],
                confidence=d["confidence"],
                facet_confidence=d["facet_confidence"],
                reason=d["reason"],
            )
            for d in results_dicts
        ]

        result = EvaluationResult(
            conversation_id=conv_id,
            conversation=conversation,
            top_k=self.top_k,
            num_facets_evaluated=len(final_scores),
            elapsed_seconds=elapsed,
            results=final_scores,
            category_scores=cat_scores,
            summary=eval_summary,
        )

        # Attach raw result dicts (with category metadata) for downstream use
        result.__dict__["_raw_results"] = results_dicts

        if save_output:
            result.save()

        return result


# ---------------------------------------------------------------------------
# Convenience function (for quick scripting / testing)
# ---------------------------------------------------------------------------

_default_pipeline: Optional[EvaluationPipeline] = None


def get_default_pipeline(**kwargs) -> EvaluationPipeline:
    global _default_pipeline
    if _default_pipeline is None:
        _default_pipeline = EvaluationPipeline(**kwargs)
    return _default_pipeline


def evaluate_conversation(
    conversation: str,
    top_k: int = 15,
    save_output: bool = False,
    conversation_id: Optional[str] = None,
) -> EvaluationResult:
    """
    One-shot convenience wrapper around EvaluationPipeline.
    Re-uses a module-level pipeline instance for efficiency.
    """
    pipeline = get_default_pipeline(top_k=top_k)
    return pipeline.evaluate(conversation, conversation_id=conversation_id, save_output=save_output)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    sample = (
        "User: I have been trying to grow my team, but no one listens to me. "
        "How do I become a better leader?\n"
        "Assistant: Great leaders first listen. Try holding regular one-on-ones, "
        "empowering your team to own decisions, and being transparent about goals."
    )
    result = evaluate_conversation(sample, save_output=True)
    print(result.to_json())
