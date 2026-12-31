from src.rag.retrieve import retrieve_support
from src.rag.generate import generate_answer
from src.rag.product_retrieval import retrieve_product


# Config
FALLBACK_MESSAGE = (
    "I'm sorry, I don't have enough verified information "
    "to answer your question. Please contact customer "
    "support for further assistance."
)

# Retrieval selection
def retrieve_by_knowledge_type(query, knowledge_type):

    if knowledge_type == "support_knowledge":
        return retrieve_support(query)

    if knowledge_type == "product_knowledge":
        product_result = retrieve_product(query)
        documents = product_result["documents"]
        scores = documents["semantic_score"].dropna()

        return {
            "status": product_result["status"],
            "semantic_score": float(scores.max()) if not scores.empty else None,
            "documents": documents.to_dict(orient="records"),
            "reason": product_result["reason"]
        }

    raise ValueError(f"Invalid knowledge type: {knowledge_type}")


# RAG Pipeline
def run_rag_pipeline(query, knowledge_type="support_knowledge"):

    # 1. Input validation
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")

    query = query.strip()
    
    # 2. Document retrieval
    retrieval_result = retrieve_by_knowledge_type(
        query,
        knowledge_type
    )

    # 3. Default output
    result = {
        "query": query,
        "knowledge_type": knowledge_type,
        "status": "fallback",
        "answer": FALLBACK_MESSAGE,
        "semantic_score": retrieval_result["semantic_score"],
        "retrieved_document_count": len(
            retrieval_result["documents"]
        ),
        "sources": [],
        "invalid_sources": [],
        "model": None,
        "token_usage": None,
        "fallback_reason": None
    }

    # 4. Retrieval fallback
    if (
        retrieval_result["status"] != "success"
        or not retrieval_result["documents"]
    ):

        result["fallback_reason"] = (
            retrieval_result.get("reason")
            or "insufficient_retrieval"
        )

        if result["fallback_reason"] == "product_not_verified":

            result["answer"] = (
                "I couldn't find enough verified information "
                "to answer your question. I can assist with "
                "e-commerce support and product information. "
                "If you're asking about a product, please provide "
                "its full name."
            )

        return result

    # 5. Answer generation
    generation_result = generate_answer(
        query=query,
        documents=retrieval_result["documents"]
    )

    # 6. Generation metadata
    result["model"] = generation_result["model"]
    result["token_usage"] = generation_result["token_usage"]
    result["invalid_sources"] = generation_result["invalid_sources"]

    # 7. Generation fallback
    if generation_result["status"] != "success":

        result["fallback_reason"] = "generation_fallback"

        return result

    # 8. Invalid source control
    if generation_result["invalid_sources"]:

        result["fallback_reason"] = "invalid_sources"

        return result

    # 9. Missing source control
    if not generation_result["sources"]:

        result["fallback_reason"] = "missing_sources"

        return result

    # 10. Successful output
    result["status"] = "success"
    result["answer"] = generation_result["answer"]
    result["sources"] = generation_result["sources"]

    return result


# RAG Pipeline Terminal Tests
if __name__ == "__main__":

    test_cases = [

        (
            "How can I get a copy of my invoice?",
            "support_knowledge"
        ),

        (
            "How many magnets come with the ECR4Kids 18in x 36in Magnetic Dry-Erase Glass Board?",
            "product_knowledge"
        ),

        (
            "Can you tell me more about this product?",
            "product_knowledge"
        ),

        (
            "What is the capital of Japan?",
            "product_knowledge"
        )
    ]

    for query, knowledge_type in test_cases:

        result = run_rag_pipeline(
            query=query,
            knowledge_type=knowledge_type
        )

        print("\n" + "=" * 75)

        print("Query:", query)
        print("Knowledge Type:", knowledge_type)
        print("Status:", result["status"])
        print("Semantic Score:", result["semantic_score"])
        print("Fallback Reason:", result["fallback_reason"])

        print("\nANSWER:")
        print(result["answer"])

        print("\nSOURCES:")
        print(result["sources"])

        print("\nInvalid Sources:")
        print(result["invalid_sources"])

        print("Model:", result["model"])
        print("Token Usage:", result["token_usage"])