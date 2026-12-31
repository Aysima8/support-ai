from src.ml.predict import predict_intent
from src.intent_router import route_intent
from src.rag.rag_pipeline import run_rag_pipeline


# 1. Configuration

FALLBACK_MESSAGE = (
    "I'm sorry, I don't have enough verified information "
    "to answer your question. Please contact customer "
    "support for further assistance."
)

LIMITATION_MESSAGE = (
    "Please note that I can provide general guidance, "
    "but I cannot access your personal account, order, "
    "payment or delivery information, or perform "
    "transactions on your behalf."
)


# 2. Machine Learning + Intent Router Integration

def classify_and_route(query: str) -> dict:

    # Input validation
    if not isinstance(query, str):
        raise TypeError("Query must be a string.")

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    query = query.strip()

    # ML Intent Classification
    predicted_intent = predict_intent(query)

    # Intent Routing
    routing_result = route_intent(predicted_intent)

    return {
        "query": query,
        **routing_result
    }


# 3. End-to-End Pipeline

def run_pipeline(query: str) -> dict:

    # Step 1: Intent Classification + Routing
    routing_result = classify_and_route(query)

    # Step 2: Default Output
    result = {
        **routing_result,
        "status": "fallback",
        "answer": FALLBACK_MESSAGE,
        "semantic_score": None,
        "retrieved_document_count": 0,
        "sources": [],
        "invalid_sources": [],
        "model": None,
        "token_usage": None,
        "limitation_applied": False
    }

    # Step 3: Intent-Based Fallback
    if not routing_result["use_rag"]:

        result["fallback_reason"] = (
            routing_result.get("fallback_reason")
            or "unsupported_intent"
        )

        return result

    # Step 4: RAG + LLM Pipeline
    rag_result = run_rag_pipeline(
        query=routing_result["query"],
        knowledge_type=routing_result["knowledge_type"]
    )

    # Step 5: Merge Results
    result.update(rag_result)

    # Step 6: Retrieval or Generation Fallback
    if result["status"] != "success":

        return result

    # Step 7: Limitation Control
    if routing_result["requires_limitation"]:

        result["answer"] += (
            "\n\n" + LIMITATION_MESSAGE
        )

        result["limitation_applied"] = True

    # Step 8: Final Output
    return result


# 4. End-to-End Terminal Tests

if __name__ == "__main__":

    test_queries = [

        "What is your return policy?",

        "How can I get a copy of my invoice?",

        "Where is my package?",

        "How many magnets come with the ECR4Kids 18in x 36in Magnetic Dry-Erase Glass Board?",

        "Can you tell me more about this product?",

        "How can I create a new account?",

        "What is the capital of Japan?"
    ]

    for i, query in enumerate(test_queries, start=1):

        result = run_pipeline(query)

        print("\n" + "=" * 75)
        print(f"TEST {i}")
        print("=" * 75)

        print("Query:", result["query"])
        print("Intent:", result["intent"])
        print("Category:", result["category"])
        print("Routing:", result["routing"])
        print("Knowledge Type:", result["knowledge_type"])
        print("Status:", result["status"])

        print(
            "Requires Limitation:",
            result["requires_limitation"]
        )

        print(
            "Limitation Applied:",
            result["limitation_applied"]
        )

        print(
            "Semantic Score:",
            result["semantic_score"]
        )

        print(
            "Retrieved Documents:",
            result["retrieved_document_count"]
        )

        print(
            "Fallback Reason:",
            result["fallback_reason"]
        )

        print("\nANSWER:")
        print(result["answer"])

        print("\nSOURCES:")
        print(result["sources"])

        print("\nInvalid Sources:")
        print(result["invalid_sources"])

        print("Model:", result["model"])
        print("Token Usage:", result["token_usage"])