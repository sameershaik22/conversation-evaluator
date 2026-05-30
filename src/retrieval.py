"""
FAISS retrieval module for the Conversation Evaluation System.
Builds, persists, loads, and queries a FAISS flat L2 index over
facet embeddings so that the most relevant facets can be retrieved
for any conversation in O(log n) time — supporting 5000+ facets.
"""

import logging
import pickle
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
import pandas as pd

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
INDEXES_DIR = BASE_DIR / "indexes"
INDEX_FILE = INDEXES_DIR / "faiss_facets.index"
INDEX_META_FILE = INDEXES_DIR / "faiss_facets_meta.pkl"


# ---------------------------------------------------------------------------
# Index construction
# ---------------------------------------------------------------------------

def build_index(
    embeddings: np.ndarray,
    df: pd.DataFrame,
    force_rebuild: bool = False,
) -> faiss.Index:
    """
    Build a FAISS IndexFlatIP (inner-product = cosine for L2-normalised vecs)
    from the provided embedding matrix and persist it.

    Parameters
    ----------
    embeddings : np.ndarray, shape (n, d) — L2-normalised facet embeddings.
    df         : Facets DataFrame — stored as metadata alongside the index.
    force_rebuild : Rebuild even if a cached index already exists on disk.

    Returns
    -------
    faiss.Index
    """
    INDEXES_DIR.mkdir(parents=True, exist_ok=True)

    if not force_rebuild and INDEX_FILE.exists() and INDEX_META_FILE.exists():
        logger.info("FAISS index already exists at %s — skipping rebuild.", INDEX_FILE)
        return load_index()[0]

    n, d = embeddings.shape
    logger.info("Building FAISS IndexFlatIP with %d vectors of dim %d …", n, d)

    # Inner product index (equivalent to cosine similarity for L2-normalised vecs)
    index = faiss.IndexFlatIP(d)

    # Wrap in an IDMap so we can retrieve by facet_id later
    index_with_ids = faiss.IndexIDMap(index)

    # facet_ids as int64 array
    ids = df["facet_id"].values.astype(np.int64)

    # FAISS expects float32
    vecs = embeddings.astype(np.float32)

    index_with_ids.add_with_ids(vecs, ids)

    logger.info("FAISS index built — total vectors: %d", index_with_ids.ntotal)

    # Persist index
    faiss.write_index(index_with_ids, str(INDEX_FILE))
    logger.info("Saved FAISS index to %s", INDEX_FILE)

    # Persist metadata (id → row mapping)
    meta = df.set_index("facet_id").to_dict(orient="index")
    with open(INDEX_META_FILE, "wb") as fh:
        pickle.dump(meta, fh, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info("Saved FAISS metadata to %s", INDEX_META_FILE)

    return index_with_ids


def load_index() -> tuple[faiss.Index, dict]:
    """
    Load a previously built FAISS index and its facet metadata from disk.

    Returns
    -------
    (index, meta_dict)  where meta_dict maps facet_id → row dict
    """
    if not INDEX_FILE.exists():
        raise FileNotFoundError(
            f"FAISS index not found at {INDEX_FILE}. "
            "Run build_index() or the full pipeline first."
        )
    logger.info("Loading FAISS index from %s …", INDEX_FILE)
    index = faiss.read_index(str(INDEX_FILE))
    logger.info("FAISS index loaded — %d vectors.", index.ntotal)

    with open(INDEX_META_FILE, "rb") as fh:
        meta: dict = pickle.load(fh)

    return index, meta


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

def retrieve_top_facets(
    query_embedding: np.ndarray,
    index: Optional[faiss.Index] = None,
    meta: Optional[dict] = None,
    top_k: int = 15,
    score_threshold: float = 0.20,
) -> list[dict]:
    """
    Retrieve the top-k most relevant facets for a given conversation embedding.

    Parameters
    ----------
    query_embedding : np.ndarray, shape (d,) — L2-normalised query vector.
    index           : Pre-loaded FAISS index. Loaded from disk if None.
    meta            : Pre-loaded metadata dict. Loaded from disk if None.
    top_k           : Maximum number of facets to retrieve.
    score_threshold : Minimum cosine similarity to include a facet.

    Returns
    -------
    List of dicts, each containing facet metadata plus a 'retrieval_score' key.
    Results are sorted by descending relevance.
    """
    if index is None or meta is None:
        index, meta = load_index()

    # FAISS requires float32 row vector (1, d)
    q = query_embedding.astype(np.float32).reshape(1, -1)

    # Inner-product search (cosine similarity for normalised vecs)
    scores, ids = index.search(q, top_k)

    results: list[dict] = []
    for score, fid in zip(scores[0], ids[0]):
        if fid == -1:  # FAISS padding sentinel
            continue
        if score < score_threshold:
            continue
        row = meta.get(int(fid), {})
        entry = {**row, "facet_id": int(fid), "retrieval_score": float(score)}
        results.append(entry)

    # Already sorted by FAISS, but re-sort for safety
    results.sort(key=lambda x: x["retrieval_score"], reverse=True)
    logger.debug("Retrieved %d facets (top_k=%d, threshold=%.2f)", len(results), top_k, score_threshold)
    return results


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from src.embeddings import generate_embeddings, embed_text  # noqa: E402

    embeddings, df = generate_embeddings()
    idx = build_index(embeddings, df, force_rebuild=True)

    query = "I want to start a startup but I am scared of failing."
    q_emb = embed_text(query)
    facets = retrieve_top_facets(q_emb, index=idx, top_k=10)

    print(f"\nTop facets for: '{query}'\n")
    for r in facets:
        print(f"  [{r['retrieval_score']:.3f}] {r.get('facet_name', '?')} ({r.get('category', '?')})")
