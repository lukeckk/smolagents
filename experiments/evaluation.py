# This script tests RAG retrieval (more evals will be added later).

import time

from rag_setup import TTL_SECONDS, reset_collection, save_to_rag, search_rag

EVAL_COLLECTION = "eval_rag_retrieval"


def run_rag_retrieval_eval() -> None:
    reset_collection(EVAL_COLLECTION)

    try:
        # 1. Save one fresh chunk and one expired chunk (>24h old)
        fresh_text = "NVIDIA is #1 by market cap ($3.39T), followed by Broadcom ($1.87T) and TSMC ($1.84T)."
        stale_text = "Old 2024 data: Intel is the largest semiconductor company."

        save_to_rag("https://example.com/fresh", fresh_text, collection_name=EVAL_COLLECTION)
        save_to_rag(
            "https://example.com/stale",
            stale_text,
            collection_name=EVAL_COLLECTION,
            saved_at=time.time() - TTL_SECONDS - 60,
        )

        # 2. Test fresh retrieval
        hits = search_rag("largest semiconductor companies by market cap", collection_name=EVAL_COLLECTION)
        assert len(hits) == 1, f"Expected 1 fresh hit, got {len(hits)}"
        assert "Broadcom" in hits[0]["text"], "Did not retrieve the expected fresh chunk"
        print(f"PASS - fresh retrieval (score={hits[0]['score']:.2f})")

        # 3. Test that unrelated query returns no match
        unrelated_hits = search_rag("how to bake chocolate chip cookies", collection_name=EVAL_COLLECTION)
        assert len(unrelated_hits) == 0, f"Expected 0 hits for unrelated query, got {len(unrelated_hits)}"
        print("PASS - unrelated query returned 0 hits")

        print("\nAll RAG retrieval evals passed!")
    finally:
        reset_collection(EVAL_COLLECTION)


if __name__ == "__main__":
    run_rag_retrieval_eval()
