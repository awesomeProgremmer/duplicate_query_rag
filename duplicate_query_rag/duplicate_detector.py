import numpy as np
from embeddings import get_embedding
from vector_store import VectorStore
from sample_quries import past_queries

SIMILARITY_THRESHOLD = 0.8

def cosine_similarity(vec1, vec2):
    return np.dot(vec1, vec2) / (
        np.linalg.norm(vec1) * np.linalg.norm(vec2)
    )

def build_vector_store():
    dimension = 384
    store = VectorStore(dimension)
    embeddings_cache = {}

    for query in past_queries:
        emb = get_embedding(query)
        store.add(emb, query)
        embeddings_cache[query] = emb

    return store, embeddings_cache

def is_duplicate_query(user_query, store, embeddings_cache):
    user_embedding = get_embedding(user_query)

    _, matched_query = store.search(user_embedding)
    similarity = cosine_similarity(
        user_embedding, embeddings_cache[matched_query]
    )

    is_duplicate = similarity >= SIMILARITY_THRESHOLD
    return is_duplicate, matched_query, similarity
