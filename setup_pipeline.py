"""
setup_pipeline.py — One-shot setup script.
Run this ONCE before starting the Streamlit UI or calling inference.py:

    python setup_pipeline.py

It will:
  1. Preprocess the raw CSV → data/enriched_facets.csv
  2. Generate embeddings → embeddings/facet_embeddings.npy
  3. Build the FAISS index → indexes/faiss_facets.index
  4. Print a summary

After this script completes, you can run the UI:
    streamlit run ui/streamlit_app.py
"""

import logging
import sys
from pathlib import Path

# Ensure src is importable
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("setup")


def main() -> None:
    logger.info("=" * 60)
    logger.info("CONVERSATION EVALUATOR — Pipeline Setup")
    logger.info("=" * 60)

    # ── Step 1: Preprocess ───────────────────────────────────────────── #
    logger.info("\n[STEP 1/3] Preprocessing facets CSV …")
    from src.preprocess import run_pipeline as preprocess  # noqa: PLC0415

    df = preprocess()
    logger.info("✅ Enriched facets: %d rows", len(df))

    # ── Step 2: Generate embeddings ──────────────────────────────────── #
    logger.info("\n[STEP 2/3] Generating facet embeddings …")
    from src.embeddings import generate_embeddings  # noqa: PLC0415

    embeddings, df_emb = generate_embeddings(df=df, force_recompute=True)
    logger.info("✅ Embedding matrix: %s", embeddings.shape)

    # ── Step 3: Build FAISS index ────────────────────────────────────── #
    logger.info("\n[STEP 3/3] Building FAISS index …")
    from src.retrieval import build_index  # noqa: PLC0415

    idx = build_index(embeddings, df_emb, force_rebuild=True)
    logger.info("✅ FAISS index: %d vectors", idx.ntotal)

    # ── Summary ──────────────────────────────────────────────────────── #
    logger.info("\n" + "=" * 60)
    logger.info("Setup complete! You can now run:")
    logger.info("  streamlit run ui/streamlit_app.py")
    logger.info("  python src/inference.py")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
