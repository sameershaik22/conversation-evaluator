"""
src/analytics.py — Category-level scoring analytics.

Computes category averages, combined confidence scores, and
builds summary structures for the UI and API.
"""

import logging
from collections import defaultdict
from typing import Optional

from config import LLM_CONFIDENCE_WEIGHT, RETRIEVAL_CONFIDENCE_WEIGHT

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Combined confidence (Task 8)
# ---------------------------------------------------------------------------

def compute_combined_confidence(
    llm_confidence: float,
    retrieval_score: float,
    llm_weight: float = LLM_CONFIDENCE_WEIGHT,
    retrieval_weight: float = RETRIEVAL_CONFIDENCE_WEIGHT,
) -> float:
    """
    Compute blended confidence from LLM confidence and FAISS retrieval score.

    Formula:
        combined = llm_weight * llm_confidence + retrieval_weight * retrieval_score

    Both inputs should be in [0, 1]. Retrieval score (inner product / cosine
    similarity) is already in [0, 1] for L2-normalised vectors.

    Returns
    -------
    float in [0.0, 1.0]
    """
    combined = llm_weight * llm_confidence + retrieval_weight * float(retrieval_score)
    return round(min(1.0, max(0.0, combined)), 4)


# ---------------------------------------------------------------------------
# Category score aggregation (Task 2)
# ---------------------------------------------------------------------------

def compute_category_scores(
    facet_results: list[dict],
) -> dict[str, dict]:
    """
    Aggregate facet-level scores into category-level summaries.

    Parameters
    ----------
    facet_results : list of dicts, each with keys:
        - facet          (str)
        - score          (int, 1–5)
        - confidence     (float)
        - retrieval_score (float, optional)
        - category       (str, optional)
        - subcategory    (str, optional)

    Returns
    -------
    dict mapping category_name → {
        "avg_score":      float,
        "avg_confidence": float,
        "facet_count":    int,
        "top_facet":      str,
        "top_score":      int,
        "facets":         list[dict],
    }
    """
    buckets: dict[str, list[dict]] = defaultdict(list)

    for item in facet_results:
        cat = item.get("category") or "Uncategorized"
        buckets[cat].append(item)

    category_scores: dict[str, dict] = {}

    for cat, items in buckets.items():
        scores = [i["score"] for i in items]
        confidences = [i.get("confidence", 0.5) for i in items]

        avg_score = round(sum(scores) / len(scores), 2)
        avg_conf = round(sum(confidences) / len(confidences), 4)

        top_item = max(items, key=lambda x: x["score"])

        category_scores[cat] = {
            "avg_score": avg_score,
            "avg_confidence": avg_conf,
            "category_confidence": avg_conf,
            "facet_count": len(items),
            "top_facet": top_item["facet"],
            "top_score": top_item["score"],
            "facets": items,
        }

    # Sort by average score descending
    category_scores = dict(
        sorted(category_scores.items(), key=lambda x: x[1]["avg_score"], reverse=True)
    )
    return category_scores


def compute_subcategory_scores(
    facet_results: list[dict],
) -> dict[str, dict]:
    """Same as compute_category_scores but grouped by subcategory."""
    buckets: dict[str, list[dict]] = defaultdict(list)

    for item in facet_results:
        sub = item.get("subcategory") or "General"
        buckets[sub].append(item)

    subcategory_scores: dict[str, dict] = {}
    for sub, items in buckets.items():
        scores = [i["score"] for i in items]
        confidences = [i.get("confidence", 0.5) for i in items]
        subcategory_scores[sub] = {
            "avg_score": round(sum(scores) / len(scores), 2),
            "avg_confidence": round(sum(confidences) / len(confidences), 4),
            "facet_count": len(items),
        }

    return dict(
        sorted(subcategory_scores.items(), key=lambda x: x[1]["avg_score"], reverse=True)
    )


def top_categories(
    category_scores: dict[str, dict],
    n: int = 5,
) -> list[dict]:
    """Return the top-n categories by average score as a flat list."""
    result = []
    for cat, data in list(category_scores.items())[:n]:
        result.append(
            {
                "category": cat,
                "avg_score": data["avg_score"],
                "avg_confidence": data["avg_confidence"],
                "facet_count": data["facet_count"],
                "top_facet": data["top_facet"],
            }
        )
    return result


def overall_summary(
    facet_results: list[dict],
    category_scores: dict[str, dict],
    elapsed_seconds: float = 0.0,
) -> dict:
    """Build a flat overall summary dict for the API / UI."""
    if not facet_results:
        return {}

    all_scores = [r["score"] for r in facet_results]
    all_confs = [r.get("confidence", 0.5) for r in facet_results]

    top_facet_item = max(facet_results, key=lambda x: x["score"])
    top_cat_name = next(iter(category_scores), "N/A")
    top_cat_data = category_scores.get(top_cat_name, {})

    return {
        "total_facets_evaluated": len(facet_results),
        "avg_score": round(sum(all_scores) / len(all_scores), 2),
        "avg_confidence": round(sum(all_confs) / len(all_confs), 4),
        "top_facet": top_facet_item["facet"],
        "top_facet_score": top_facet_item["score"],
        "top_category": top_cat_name,
        "top_category_avg_score": top_cat_data.get("avg_score", 0.0),
        "categories_found": len(category_scores),
        "elapsed_seconds": elapsed_seconds,
    }
