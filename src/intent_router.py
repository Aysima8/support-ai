import ast

from pathlib import Path
from functools import lru_cache

import pandas as pd


# Configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]

INTENT_MAPPING_PATH = (
    PROJECT_ROOT / "data" / "processed" / "intent_mapping.csv"
)


# Load Intent Mapping
@lru_cache(maxsize=1)
def load_intent_mapping():

    if not INTENT_MAPPING_PATH.is_file():
        raise FileNotFoundError(
            f"Intent mapping file not found: {INTENT_MAPPING_PATH}"
        )

    mapping = pd.read_csv(INTENT_MAPPING_PATH)

    # Required column validation
    required_columns = {"intent", "routing"}

    if not required_columns.issubset(mapping.columns):
        raise ValueError(
            "Required intent mapping columns are missing."
        )

    # Missing value validation
    if mapping[["intent", "routing"]].isna().any().any():
        raise ValueError(
            "Intent mapping contains missing values."
        )

    # Duplicate intent validation
    if mapping["intent"].duplicated().any():
        raise ValueError(
            "Duplicate intents found in intent mapping."
        )

    # Routing validation
    valid_routes = {
        "RAG",
        "RAG + Limitation",
        "Fallback"
    }

    if not mapping["routing"].isin(valid_routes).all():
        raise ValueError(
            "Invalid routing value detected."
        )

    return mapping.set_index("intent").to_dict(orient="index")


# Convert CSV list strings into Python lists
def parse_list(value):

    if isinstance(value, list):
        return value

    if pd.isna(value):
        return []

    parsed_value = ast.literal_eval(value)

    if not isinstance(parsed_value, list):
        raise ValueError("Expected a list in intent mapping.")

    return parsed_value

# Intent Routing Decision
def route_intent(predicted_intent):

    mapping = load_intent_mapping()

    intent = predicted_intent.strip().lower()

    # Unknown intent protection
    if intent not in mapping:

        return {
            "intent": intent,
            "category": None,
            "routing": "Fallback",
            "knowledge_type": None,
            "use_rag": False,
            "use_llm": False,
            "requires_limitation": False,
            "amazon_document_ids": [],
            "ecom_intents": [],
            "match_type": None,
            "fallback_reason": "unknown_intent"
        }

    # Get intent information
    intent_info = mapping[intent]

    routing = intent_info["routing"]

    amazon_document_ids = parse_list(
        intent_info["amazon_document_ids"]
    )

    ecom_intents = parse_list(
        intent_info["ecom_intents"]
    )

    # Default configuration
    knowledge_type = None
    fallback_reason = None

    # Knowledge source selection
    if routing == "Fallback":

        fallback_reason = "unsupported_intent"

    elif amazon_document_ids and ecom_intents:

        routing = "Fallback"
        fallback_reason = "ambiguous_knowledge_source"

    elif amazon_document_ids:

        knowledge_type = "support_knowledge"

    elif ecom_intents:

        knowledge_type = "product_knowledge"

    else:

        routing = "Fallback"
        fallback_reason = "no_knowledge_source"

    # Routing configuration
    use_rag = routing in ("RAG", "RAG + Limitation")

    use_llm = use_rag

    requires_limitation = routing == "RAG + Limitation"

    # Final routing output
    return {
        "intent": intent,
        "category": intent_info["category"],
        "routing": routing,
        "knowledge_type": knowledge_type,
        "use_rag": use_rag,
        "use_llm": use_llm,
        "requires_limitation": requires_limitation,
        "amazon_document_ids": amazon_document_ids,
        "ecom_intents": ecom_intents,
        "match_type": intent_info["match_type"],
        "fallback_reason": fallback_reason
    }


# Intent Router Terminal Test
if __name__ == "__main__":

    from pprint import pprint

    test_intents = [
        "return_policy",
        "request_invoice",
        "track_delivery",
        "product_information",
        "open_account",
        "unknown_test_intent"
    ]

    for intent in test_intents:

        print("\n" + "=" * 70)
        print("Predicted Intent:", intent)
        print("=" * 70)

        result = route_intent(intent)

        pprint(result, sort_dicts=False)

    # Validate all intent routing decisions
    mapping = load_intent_mapping()

    routing_results = [
        route_intent(intent)
        for intent in mapping
    ]

    routing_df = pd.DataFrame(routing_results)

    print("\n" + "=" * 70)
    print("ALL INTENTS ROUTING SUMMARY")
    print("=" * 70)

    print("\nRouting Distribution:")

    print(routing_df["routing"].value_counts())

    print("\nKnowledge Type Distribution:")

    print(
        routing_df["knowledge_type"].value_counts(
            dropna=False
        )
    )

    print("\nFallback Reasons:")

    print(
        routing_df["fallback_reason"].value_counts(
            dropna=False
        )
    )

    # Check unexpected routing changes
    changed_routes = [
        result["intent"]
        for result in routing_results
        if result["routing"]
        != mapping[result["intent"]]["routing"]
    ]

    print("\nUnexpected Routing Changes:")
    print(changed_routes)