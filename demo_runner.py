# -*- coding: utf-8 -*-
"""
demo_runner.py - Quick demo without GPU or large models.
Runs the preprocessing + embedding + FAISS retrieval pipeline
and shows synthetic scores for a test conversation.

Run:  python -X utf8 demo_runner.py
  or: set PYTHONUTF8=1 && python demo_runner.py
"""

import hashlib
import json
import os
import random
import sys
from pathlib import Path

# Force UTF-8 output on Windows so print() does not crash on non-ASCII chars
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

SEP = "-" * 60


def main() -> None:
    print()
    print("=" * 60)
    print("CONVERSATION EVALUATOR - Demo Runner (no GPU needed)")
    print("=" * 60)

    # ------------------------------------------------------------------ #
    # Step 1: Preprocess                                                   #
    # ------------------------------------------------------------------ #
    print("\n[1/3] Preprocessing CSV ...")
    from src.preprocess import run_pipeline

    df = run_pipeline()
    print(f"    [OK] {len(df)} facets enriched")

    # ------------------------------------------------------------------ #
    # Step 2: Generate embeddings                                          #
    # ------------------------------------------------------------------ #
    print("\n[2/3] Generating embeddings (all-MiniLM-L6-v2) ...")
    from src.embeddings import embed_text, generate_embeddings, load_model

    embeddings, df_emb = generate_embeddings(df=df, force_recompute=False)
    print(f"    [OK] Embedding matrix: {embeddings.shape}")

    # ------------------------------------------------------------------ #
    # Step 3: Build FAISS index                                            #
    # ------------------------------------------------------------------ #
    print("\n[3/3] Building FAISS index ...")
    from src.retrieval import build_index, load_index, retrieve_top_facets

    idx = build_index(embeddings, df_emb, force_rebuild=False)
    _, meta = load_index()
    print(f"    [OK] FAISS index: {idx.ntotal} vectors")

    # Pre-load the embedding model once (reused for all queries)
    embed_model = load_model()

    # ------------------------------------------------------------------ #
    # Retrieval demo                                                        #
    # ------------------------------------------------------------------ #
    test_conversations = [
        (
            "User: I want to start a startup but I am scared of failing.\n"
            "Assistant: Start small, validate your idea."
        ),
        (
            "User: My team won't listen to me. How do I lead better?\n"
            "Assistant: Leadership starts with listening and empowering others."
        ),
        (
            "User: I feel so sad and unmotivated lately.\n"
            "Assistant: It's important to acknowledge those feelings. "
            "Have you considered speaking to someone?"
        ),
    ]

    print()
    print(SEP)
    print("RETRIEVAL DEMO (no LLM - showing top-5 facets per conversation)")
    print(SEP)

    for conv in test_conversations:
        preview = conv.replace("\n", " ")[:72] + "..."
        print(f"\n>> {preview}")
        q_vec = embed_text(conv, model=embed_model)
        facets = retrieve_top_facets(q_vec, index=idx, meta=meta, top_k=5, score_threshold=0.0)
        for f in facets:
            sim = f["retrieval_score"]
            cat = f.get("category", "?")
            name = f["facet_name"]
            print(f"   [sim={sim:.3f}] {name} ({cat})")

    # ------------------------------------------------------------------ #
    # Synthetic score demo                                                  #
    # ------------------------------------------------------------------ #
    print()
    print(SEP)
    print("SYNTHETIC SCORE DEMO (simulates LLM output)")
    print(SEP)

    conv = test_conversations[0]
    q_vec = embed_text(conv)
    facets = retrieve_top_facets(q_vec, top_k=10, score_threshold=0.0)

    seed = int(hashlib.md5(conv.encode()).hexdigest(), 16) % (2**31)
    random.seed(seed)

    results = []
    for f in facets:
        score = random.randint(1, 5)
        conf = round(random.uniform(0.55, 0.97), 2)
        desc = f.get("description", "")[:80]
        results.append(
            {
                "facet": f["facet_name"],
                "score": score,
                "confidence": conf,
                "reason": f"Synthetic demo: {desc}",
            }
        )

    output = {
        "conversation_id": "demo_001",
        "conversation": conv,
        "num_facets_evaluated": len(results),
        "results": results,
    }

    print(json.dumps(output, indent=2, ensure_ascii=False))
    print()
    print("[DONE] Pipeline validated successfully.")
    print("  Next step: streamlit run ui/streamlit_app.py")
    print()


if __name__ == "__main__":
    main()
