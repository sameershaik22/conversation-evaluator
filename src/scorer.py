"""
Scoring module for the Conversation Evaluation System.
Loads Qwen2-7B-Instruct (or a smaller fallback) and evaluates
retrieved facets against a conversation using a structured prompt.
Returns a score (1-5), confidence (0-1), and a natural-language reason.
"""

import json
import logging
import re
import time
from pathlib import Path
from typing import Optional

import torch
from pydantic import BaseModel, Field, validator
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    pipeline,
)

# bitsandbytes is optional (GPU-only)
try:
    from transformers import BitsAndBytesConfig
    _BNB_AVAILABLE = True
except ImportError:
    _BNB_AVAILABLE = False

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model config
# ---------------------------------------------------------------------------
PRIMARY_MODEL = "Qwen/Qwen2-7B-Instruct"
FALLBACK_MODEL = "Qwen/Qwen2-1.5B-Instruct"

MAX_NEW_TOKENS = 512
TEMPERATURE = 0.1          # Low temperature → deterministic scoring
DO_SAMPLE = False


# ---------------------------------------------------------------------------
# Pydantic output schema
# ---------------------------------------------------------------------------

class FacetScore(BaseModel):
    """Validated output for a single facet evaluation."""

    facet: str = Field(..., description="Name of the evaluated facet")
    score: int = Field(..., ge=1, le=5, description="Score from 1 (very low) to 5 (very high)")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence in the score, 0.0–1.0")
    reason: str = Field(..., min_length=5, description="Brief natural-language justification")
    facet_confidence: Optional[float] = Field(None, ge=0.0, le=1.0, description="Blended combined confidence score, 0.0–1.0")

    @validator("score")
    @classmethod
    def clamp_score(cls, v: int) -> int:
        return max(1, min(5, v))

    @validator("confidence")
    @classmethod
    def clamp_confidence(cls, v: float) -> float:
        return round(max(0.0, min(1.0, v)), 4)

    @validator("facet_confidence")
    @classmethod
    def clamp_facet_confidence(cls, v: Optional[float]) -> Optional[float]:
        if v is None:
            return None
        return round(max(0.0, min(1.0, v)), 4)


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are an expert conversational psychologist and behaviour analyst.
Your task is to evaluate a conversation snippet against multiple psychological and behavioural facets.

For EACH facet provided, return a JSON object with:
  - "facet": exact facet name (string)
  - "score": integer 1-5 (1=Very Low, 2=Low, 3=Moderate, 4=High, 5=Very High)
  - "confidence": float 0.0-1.0 (how certain you are of the score)
  - "reason": 1-2 sentence justification referencing the conversation

Return ONLY a valid JSON array of objects. No markdown, no extra text."""


def _build_user_prompt(conversation: str, facets: list[dict]) -> str:
    """Format the user turn of the prompt."""
    facet_list = "\n".join(
        f"  {i+1}. {f['facet_name']} — {f.get('description', '')}"
        for i, f in enumerate(facets)
    )
    return (
        f"CONVERSATION:\n{conversation}\n\n"
        f"FACETS TO EVALUATE:\n{facet_list}\n\n"
        "Return a JSON array evaluating every facet listed above."
    )


# ---------------------------------------------------------------------------
# LLM loader (singleton pattern)
# ---------------------------------------------------------------------------

_model_pipeline = None  # module-level cache


def _detect_device() -> str:
    if torch.cuda.is_available():
        logger.info("CUDA detected — using GPU.")
        return "cuda"
    logger.info("No CUDA detected — using CPU (inference will be slow).")
    return "cpu"


def _load_quantised_pipeline(model_name: str, device: str):
    """Load model with 4-bit quantisation if on GPU, else fp32 on CPU."""
    logger.info("Loading model: %s …", model_name)

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
    )
    tokenizer.pad_token = tokenizer.eos_token

    if device == "cuda" and _BNB_AVAILABLE:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
    elif device == "cuda":
        # CUDA available but bitsandbytes not installed — use float16
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float32,
            device_map={"": "cpu"},
            trust_remote_code=True,
        )

    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=TEMPERATURE,
        do_sample=DO_SAMPLE,
        return_full_text=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    logger.info("Model pipeline ready.")
    return pipe


def get_pipeline(
    model_name: Optional[str] = None,
    device: Optional[str] = None,
):
    """Return the cached pipeline, loading it on first call."""
    global _model_pipeline
    if _model_pipeline is not None:
        return _model_pipeline

    if model_name is None:
        model_name = PRIMARY_MODEL
    if device is None:
        device = _detect_device()

    try:
        _model_pipeline = _load_quantised_pipeline(model_name, device)
    except Exception as exc:
        logger.warning("Failed to load %s (%s) — falling back to %s.", model_name, exc, FALLBACK_MODEL)
        _model_pipeline = _load_quantised_pipeline(FALLBACK_MODEL, device)

    return _model_pipeline


# ---------------------------------------------------------------------------
# JSON parsing helpers
# ---------------------------------------------------------------------------

def _extract_json_array(text: str) -> list[dict]:
    """Robustly extract a JSON array from potentially noisy LLM output."""
    # Try direct parse first
    text = text.strip()
    try:
        data = json.loads(text)
        if isinstance(data, list):
            return data
    except json.JSONDecodeError:
        pass

    # Find first "[" and last "]"
    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end != -1 and end > start:
        try:
            data = json.loads(text[start : end + 1])
            if isinstance(data, list):
                return data
        except json.JSONDecodeError:
            pass

    # Last resort: find individual JSON objects
    objects = re.findall(r"\{[^{}]+\}", text, re.DOTALL)
    parsed = []
    for obj in objects:
        try:
            parsed.append(json.loads(obj))
        except json.JSONDecodeError:
            continue
    return parsed


def _validate_scores(raw_list: list[dict], facets: list[dict]) -> list[FacetScore]:
    """Validate and coerce raw LLM output into FacetScore objects."""
    facet_name_map = {f["facet_name"].lower(): f["facet_name"] for f in facets}
    validated: list[FacetScore] = []

    for item in raw_list:
        try:
            # Normalise facet name
            raw_facet = str(item.get("facet", "Unknown"))
            canonical = facet_name_map.get(raw_facet.lower(), raw_facet)
            item["facet"] = canonical

            # Coerce types
            item["score"] = int(float(str(item.get("score", 3)).split(".")[0]))
            item["confidence"] = float(item.get("confidence", 0.5))
            item["reason"] = str(item.get("reason", "No reason provided."))

            validated.append(FacetScore(**item))
        except Exception as exc:
            logger.debug("Skipping malformed score item %s: %s", item, exc)
            continue

    return validated


# ---------------------------------------------------------------------------
# Core scoring function
# ---------------------------------------------------------------------------

def score_facets(
    conversation: str,
    facets: list[dict],
    pipe=None,
    max_facets_per_call: int = 20,
) -> list[FacetScore]:
    """
    Score a list of retrieved facets against the given conversation.

    Batches large facet lists into chunks to avoid exceeding context limits.

    Parameters
    ----------
    conversation : The conversation text to evaluate.
    facets       : List of facet dicts (each must have 'facet_name' key).
    pipe         : Pre-loaded pipeline (loaded lazily if None).
    max_facets_per_call : Max facets to send in a single LLM call.

    Returns
    -------
    List of validated FacetScore objects.
    """
    if not facets:
        return []

    if pipe is None:
        pipe = get_pipeline()

    all_scores: list[FacetScore] = []

    # Process in batches
    for batch_start in range(0, len(facets), max_facets_per_call):
        batch = facets[batch_start : batch_start + max_facets_per_call]
        logger.info(
            "Scoring batch %d–%d of %d facets …",
            batch_start + 1,
            batch_start + len(batch),
            len(facets),
        )

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _build_user_prompt(conversation, batch)},
        ]

        try:
            t0 = time.time()
            outputs = pipe(messages)
            elapsed = time.time() - t0
            raw_text = outputs[0]["generated_text"]
            logger.debug("LLM response (%.1fs):\n%s", elapsed, raw_text[:500])

            raw_list = _extract_json_array(raw_text)
            batch_scores = _validate_scores(raw_list, batch)

        except Exception as exc:
            logger.error("LLM call failed: %s — using fallback scores.", exc)
            batch_scores = _fallback_scores(batch)

        all_scores.extend(batch_scores)

    # Ensure every facet has a score (fill missing with fallback)
    scored_names = {s.facet.lower() for s in all_scores}
    for f in facets:
        if f["facet_name"].lower() not in scored_names:
            all_scores.append(_single_fallback(f["facet_name"]))

    return all_scores


def _single_fallback(facet_name: str) -> FacetScore:
    return FacetScore(
        facet=facet_name,
        score=3,
        confidence=0.30,
        reason="Score could not be determined from the conversation; defaulting to moderate.",
    )


def _fallback_scores(facets: list[dict]) -> list[FacetScore]:
    return [_single_fallback(f["facet_name"]) for f in facets]


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    test_conversation = (
        "User: I want to start a startup but I am scared of failing.\n"
        "Assistant: Start small, validate your idea, and talk to users. "
        "Fear of failure is normal but shouldn't stop you."
    )
    test_facets = [
        {"facet_name": "Risktaking", "description": "Willingness to take uncertain actions."},
        {"facet_name": "Leadership", "description": "Ability to guide and inspire others."},
        {"facet_name": "Hesitation", "description": "Tendency to delay action due to uncertainty."},
    ]

    results = score_facets(test_conversation, test_facets)
    for r in results:
        print(r.model_dump_json(indent=2))
