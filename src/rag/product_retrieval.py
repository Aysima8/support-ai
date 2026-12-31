import re

from src.rag.retrieve import (
    hybrid_search,
    load_retrieval_components
)


# 1. Product Candidate Retrieval

def find_product_candidates(query: str, top_k=3):

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")

    rows = hybrid_search(
        query.strip(),
        knowledge_type="product_knowledge",
        candidate_k=15,
        top_k=30
    )

    return (
        rows
        .drop_duplicates("document_id")
        .head(top_k)
        .copy()
    )


# 2. Text Normalization

def normalize_text(text):

    return " ".join(
        re.findall(r"\w+", str(text).casefold())
    )


# 3. Product Identity Validation

def validate_product_identity(query, candidates):

    components = load_retrieval_components()

    chunks = components["chunks"]

    normalized_query = normalize_text(query)

    matched_documents = []

    for row in candidates.itertuples():

        first_chunk = chunks[
            (chunks["document_id"] == row.document_id)
            &
            (chunks["chunk_index"] == 0)
        ]

        if first_chunk.empty:
            continue

        product_text = first_chunk.iloc[0]["chunk_text"]

        product_tokens = normalize_text(
            product_text
        ).split()

        if len(product_tokens) < 8:
            continue

        product_prefix = " ".join(
            product_tokens[:8]
        )

        if f" {product_prefix} " in f" {normalized_query} ":

            matched_documents.append(row.document_id)

    if len(matched_documents) == 1:

        return matched_documents[0]

    return None


# 4. Final Product Retrieval

def retrieve_product(query: str, top_k=3):

    candidates = find_product_candidates(
        query,
        top_k=top_k
    )

    document_id = validate_product_identity(
        query,
        candidates
    )

    if document_id is None:

        return {
            "status": "fallback",
            "reason": "product_not_verified",
            "documents": candidates.iloc[0:0].copy()
        }

    verified_documents = candidates[
        candidates["document_id"] == document_id
    ].copy()

    return {
        "status": "success",
        "reason": None,
        "documents": verified_documents
    }


# 5. Terminal Tests

if __name__ == "__main__":

    test_queries = [

        "How many magnets come with the ECR4Kids 18in x 36in Magnetic Dry-Erase Glass Board?",

        "Can you tell me more about this product?",

        "What is the capital of Japan?"
    ]

    for query in test_queries:

        result = retrieve_product(query)

        print("\n" + "=" * 70)

        print("Query:", query)
        print("Status:", result["status"])
        print("Reason:", result["reason"])

        if result["status"] == "success":

            print(
                result["documents"][
                    [
                        "document_id",
                        "chunk_id",
                        "semantic_score"
                    ]
                ]
            )