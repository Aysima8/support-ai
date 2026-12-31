from pathlib import Path
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import load_npz
from sentence_transformers import SentenceTransformer


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_ROOT / "models"

RAG_MODEL_DIR = MODEL_DIR / "rag"

EMBEDDING_MODEL_DIR = MODEL_DIR / "sentence_embedding_model"


# Retrieval configuration
RELEVANCE_THRESHOLD = 0.45
TOP_K = 3
CANDIDATE_K = 10
RRF_K = 60

PRODUCT_SOURCES = [
    "amazon_meta-00000-of-00001.parquet",
    "asos_ecom_dataset-00000-of-00001.parquet"
]

@lru_cache(maxsize=1)
def load_retrieval_components():

    # Load local sentence embedding model
    encoder = SentenceTransformer(
        str(EMBEDDING_MODEL_DIR),
        local_files_only=True
    )

    # Load document chunks
    chunks = pd.read_csv(
        RAG_MODEL_DIR / "chunks.csv"
    )

    # Load document embeddings
    document_embeddings = np.load(
        RAG_MODEL_DIR / "document_embeddings.npy",
        allow_pickle=False
    )

    # Load TF-IDF vectorizer
    tfidf_vectorizer = joblib.load(
        RAG_MODEL_DIR / "tfidf_vectorizer.joblib"
    )

    # Load TF-IDF matrix
    tfidf_matrix = load_npz(
        RAG_MODEL_DIR / "tfidf_matrix.npz"
    )

    # Validate component shapes
    if not (
        len(chunks)
        == document_embeddings.shape[0]
        == tfidf_matrix.shape[0]
    ):
        raise ValueError(
            "Retrieval component row counts do not match."
        )

    if (
        document_embeddings.shape[1]
        != encoder.get_embedding_dimension()
    ):
        raise ValueError(
            "Embedding dimensions do not match."
        )

    if tfidf_matrix.shape[1] != len(tfidf_vectorizer.vocabulary_):
        raise ValueError(
            "TF-IDF dimensions do not match."
        )

    return {
        "encoder": encoder,
        "chunks": chunks,
        "document_embeddings": document_embeddings,
        "tfidf_vectorizer": tfidf_vectorizer,
        "tfidf_matrix": tfidf_matrix
    }
    

# Metadata Filtering
def get_candidate_indices(knowledge_type=None):

    components = load_retrieval_components()

    chunks = components["chunks"]

    if knowledge_type is None:
        return np.arange(len(chunks))

    # Knowledge type filtering
    mask = chunks["knowledge_type"].eq(knowledge_type)

    # Additional source filtering for products
    if knowledge_type == "product_knowledge":

        mask = mask & chunks["source"].isin(
            PRODUCT_SOURCES
        )

    return np.flatnonzero(mask.to_numpy())

# Semantic Search
def semantic_search(
    query,
    top_k=TOP_K,
    knowledge_type=None
):

    components = load_retrieval_components()

    encoder = components["encoder"]
    chunks = components["chunks"]
    document_embeddings = components["document_embeddings"]

    # Metadata filtering
    candidates = get_candidate_indices(knowledge_type)

    # Query embedding
    query_embedding = encoder.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # Cosine similarity
    scores = (
        document_embeddings[candidates] @ query_embedding
    )

    # Rank results
    top_positions = np.argsort(scores)[::-1][:top_k]

    top_indices = candidates[top_positions]

    results = chunks.iloc[top_indices].copy()

    results["semantic_score"] = scores[top_positions]

    return results.reset_index(drop=True)


# Keyword Search
def keyword_search(
    query,
    top_k=TOP_K,
    knowledge_type=None
):

    components = load_retrieval_components()

    chunks = components["chunks"]
    tfidf_vectorizer = components["tfidf_vectorizer"]
    tfidf_matrix = components["tfidf_matrix"]

    # Metadata filtering
    candidates = get_candidate_indices(knowledge_type)

    # Query vectorization
    query_vector = tfidf_vectorizer.transform([query])

    # Calculate similarity scores
    scores = (
        tfidf_matrix[candidates] @ query_vector.T
    ).toarray().ravel()

    # Remove zero-score results
    valid_positions = np.flatnonzero(scores > 0)

    # Rank results
    top_positions = valid_positions[
        np.argsort(scores[valid_positions])[::-1][:top_k]
    ]

    top_indices = candidates[top_positions]

    results = chunks.iloc[top_indices].copy()

    results["keyword_score"] = scores[top_positions]

    return results.reset_index(drop=True)


# Hybrid Search - Reciprocal Rank Fusion
def hybrid_search(
    query,
    top_k=TOP_K,
    candidate_k=CANDIDATE_K,
    knowledge_type=None,
    rrf_k=RRF_K,
    semantic_results=None
):

    # Semantic search
    if semantic_results is None:

        semantic_results = semantic_search(
            query,
            top_k=candidate_k,
            knowledge_type=knowledge_type
        )

    # Keyword search
    keyword_results = keyword_search(
        query,
        top_k=candidate_k,
        knowledge_type=knowledge_type
    )

    # Semantic ranking
    semantic_ranks = semantic_results[
        ["chunk_id", "semantic_score"]
    ].copy()

    semantic_ranks["semantic_rank"] = np.arange(
        1, len(semantic_ranks) + 1
    )

    # Keyword ranking
    keyword_ranks = keyword_results[
        ["chunk_id", "keyword_score"]
    ].copy()

    keyword_ranks["keyword_rank"] = np.arange(
        1, len(keyword_ranks) + 1
    )

    # Combine rankings
    rankings = semantic_ranks.merge(
        keyword_ranks,
        on="chunk_id",
        how="outer"
    )

    # Calculate RRF scores
    rankings["rrf_score"] = (
        (1 / (rrf_k + rankings["semantic_rank"])).fillna(0)
        +
        (1 / (rrf_k + rankings["keyword_rank"])).fillna(0)
    )

    # Get chunk metadata
    components = load_retrieval_components()

    chunks = components["chunks"]

    results = rankings.merge(
        chunks,
        on="chunk_id",
        how="left"
    )

    # Final ranking
    results = results.sort_values(
        by=["rrf_score", "semantic_score"],
        ascending=False
    ).head(top_k)

    return results.reset_index(drop=True)



# Final Support Retrieval
def retrieve_support(
    query,
    threshold=RELEVANCE_THRESHOLD,
    top_k=TOP_K
):

    # Query validation
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")

    query = query.strip()

    # Semantic search
    semantic_results = semantic_search(
        query,
        top_k=CANDIDATE_K,
        knowledge_type="support_knowledge"
    )

    # Empty results
    if semantic_results.empty:

        return {
            "status": "fallback",
            "semantic_score": None,
            "documents": []
        }

    # Maximum semantic similarity
    max_score = float(
        semantic_results.iloc[0]["semantic_score"]
    )

    # Relevance threshold
    if max_score < threshold:

        return {
            "status": "fallback",
            "semantic_score": max_score,
            "documents": []
        }

    # Hybrid retrieval
    results = hybrid_search(
        query=query,
        top_k=top_k,
        candidate_k=CANDIDATE_K,
        knowledge_type="support_knowledge",
        rrf_k=RRF_K,
        semantic_results=semantic_results
    )

    # Final output
    return {
        "status": "success",
        "semantic_score": max_score,
        "documents": results.to_dict(orient="records")
    }
    


# Final Retrieval Terminal Test
if __name__ == "__main__":

    test_queries = [

        "How can I get a copy of my invoice?",

        "How can I learn to play the guitar?",

        "I forgot my password. How can I reset it?",

        "How can I cancel my order?",

        "What is the capital of Japan?"
    ]

    for query in test_queries:

        print("\n" + "=" * 70)

        print("Query:", query)

        result = retrieve_support(query)

        print("Status:", result["status"])

        print("Semantic Score:", result["semantic_score"])

        if result["documents"]:

            documents = pd.DataFrame(
                result["documents"]
            )

            print(
                documents[
                    [
                        "chunk_id",
                        "intent",
                        "rrf_score"
                    ]
                ].to_string(index=False)
            )

        else:

            print("Documents: []")