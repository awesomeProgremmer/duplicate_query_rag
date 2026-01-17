from duplicate_detector import build_vector_store, is_duplicate_query

def main():
    store, embeddings_cache = build_vector_store()

    user_query = "What is Retrieval Augmented Generation?"

    duplicate, matched, score = is_duplicate_query(
        user_query, store, embeddings_cache
    )

    if duplicate:
        print("⚠ Duplicate Query Detected")
        print("Matched Query:", matched)
        print("Similarity Score:", round(score, 2))
    else:
        print("✅ New Query – Send to RAG pipeline")

if __name__ == "__main__":
    main()
