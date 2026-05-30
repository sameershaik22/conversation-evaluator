"""
generate_sample_scores.py
=========================
Generates evaluation scores for all 50 sample conversations and saves
the results to outputs/sample_scores.json.

Run AFTER setup_pipeline.py:
    python generate_sample_scores.py
"""

import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("generate_scores")

SAMPLES_FILE = ROOT / "conversations" / "sample_50_conversations.json"
OUTPUT_FILE = ROOT / "outputs" / "sample_scores.json"


def main() -> None:
    if not SAMPLES_FILE.exists():
        logger.error("Sample conversations not found at %s", SAMPLES_FILE)
        sys.exit(1)

    with open(SAMPLES_FILE, encoding="utf-8") as fh:
        samples = json.load(fh)

    logger.info("Loaded %d sample conversations.", len(samples))

    from src.inference import EvaluationPipeline  # noqa: PLC0415

    pipe = EvaluationPipeline(top_k=10, score_threshold=0.10)
    pipe.initialise()

    all_results = []
    for i, sample in enumerate(samples, 1):
        conv_id = sample.get("conversation_id", f"conv_{i:03d}")
        logger.info("[%d/%d] Evaluating %s …", i, len(samples), conv_id)
        try:
            result = pipe.evaluate(
                conversation=sample["conversation"],
                conversation_id=conv_id,
                save_output=False,
            )
            all_results.append(result.to_dict())
        except Exception as exc:
            logger.error("Failed on %s: %s", conv_id, exc)
            all_results.append({"conversation_id": conv_id, "error": str(exc)})

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as fh:
        json.dump(all_results, fh, indent=2, ensure_ascii=False)

    logger.info("Saved scores for %d conversations to %s", len(all_results), OUTPUT_FILE)


if __name__ == "__main__":
    main()
