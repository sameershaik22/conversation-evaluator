"""
Embeddings module for the Conversation Evaluation System.
Generates sentence embeddings for all enriched facets using
sentence-transformers/all-MiniLM-L6-v2 and persists them to disk.
"""

import logging
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
ENRICHED_CSV = BASE_DIR / "data" / "enriched_facets.csv"
EMBEDDINGS_DIR = BASE_DIR / "embeddings"
EMBEDDINGS_FILE = EMBEDDINGS_DIR / "facet_embeddings.npy"
METADATA_FILE = EMBEDDINGS_DIR / "facet_metadata.pkl"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 64


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_model(model_name: str = EMBEDDING_MODEL_NAME) -> SentenceTransformer:
    """Load (or download) the sentence-transformer model."""
    logger.info("Loading embedding model: %s", model_name)
    model = SentenceTransformer(model_name)
    logger.info("Model loaded — embedding dimension: %d", model.get_sentence_embedding_dimension())
    return model


def generate_embeddings(
    df: Optional[pd.DataFrame] = None,
    model: Optional[SentenceTransformer] = None,
    text_column: str = "embedding_text",
    batch_size: int = BATCH_SIZE,
    force_recompute: bool = False,
) -> tuple[np.ndarray, pd.DataFrame]:
    """
    Generate L2-normalised embeddings for every facet.

    Parameters
    ----------
    df : Optional DataFrame of enriched facets. Loaded from disk if None.
    model : Optional pre-loaded SentenceTransformer. Loaded if None.
    text_column : Column in df containing the text to embed.
    batch_size : Batch size for encoding.
    force_recompute : If True, recompute even if cached files exist.

    Returns
    -------
    embeddings : np.ndarray of shape (n_facets, embedding_dim)
    df         : The facets DataFrame (unchanged)
    """
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)

    # Return cached embeddings if available and not forced
    if not force_recompute and EMBEDDINGS_FILE.exists() and METADATA_FILE.exists():
        logger.info("Found cached embeddings at %s — loading.", EMBEDDINGS_FILE)
        embeddings = np.load(str(EMBEDDINGS_FILE))
        with open(METADATA_FILE, "rb") as fh:
            df = pickle.load(fh)
        logger.info("Loaded %d embeddings of dim %d from cache.", embeddings.shape[0], embeddings.shape[1])
        return embeddings, df

    # Load enriched facets if not provided
    if df is None:
        if not ENRICHED_CSV.exists():
            raise FileNotFoundError(
                f"Enriched CSV not found at {ENRICHED_CSV}. "
                "Please run src/preprocess.py first."
            )
        logger.info("Loading enriched facets from %s", ENRICHED_CSV)
        df = pd.read_csv(ENRICHED_CSV)

    if text_column not in df.columns:
        raise ValueError(f"Column '{text_column}' not found in DataFrame. Available: {df.columns.tolist()}")

    texts: list[str] = df[text_column].fillna("").tolist()
    logger.info("Encoding %d facets in batches of %d …", len(texts), batch_size)

    if model is None:
        model = load_model()

    embeddings: np.ndarray = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,  # L2 normalised → cosine sim = dot product
        convert_to_numpy=True,
    )

    logger.info("Generated embeddings of shape %s", embeddings.shape)

    # Persist to disk
    np.save(str(EMBEDDINGS_FILE), embeddings)
    with open(METADATA_FILE, "wb") as fh:
        pickle.dump(df, fh, protocol=pickle.HIGHEST_PROTOCOL)

    logger.info("Saved embeddings to %s", EMBEDDINGS_FILE)
    logger.info("Saved metadata to %s", METADATA_FILE)

    return embeddings, df


def embed_text(
    text: str,
    model: Optional[SentenceTransformer] = None,
) -> np.ndarray:
    """
    Embed a single piece of text (e.g. a conversation snippet).

    Returns
    -------
    np.ndarray of shape (embedding_dim,)
    """
    if model is None:
        model = load_model()
    vec: np.ndarray = model.encode(
        [text],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )[0]
    return vec


def load_embeddings() -> tuple[np.ndarray, pd.DataFrame]:
    """
    Load pre-computed embeddings and metadata from disk.

    Raises FileNotFoundError if embeddings have not been generated yet.
    """
    if not EMBEDDINGS_FILE.exists() or not METADATA_FILE.exists():
        raise FileNotFoundError(
            "Embeddings not found. Run src/embeddings.py (or the pipeline) first."
        )
    embeddings = np.load(str(EMBEDDINGS_FILE))
    with open(METADATA_FILE, "rb") as fh:
        df = pickle.load(fh)
    logger.info("Loaded embeddings %s from %s", embeddings.shape, EMBEDDINGS_FILE)
    return embeddings, df


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    embeddings, df = generate_embeddings(force_recompute=True)
    print(f"Embedding matrix shape: {embeddings.shape}")
    print(df[["facet_id", "facet_name", "category"]].head(10).to_string())
