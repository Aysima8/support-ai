from pathlib import Path
from functools import lru_cache

import joblib
from sentence_transformers import SentenceTransformer


ROOT_DIR = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT_DIR / "models"


@lru_cache(maxsize=1)
def load_models():

    classifier = joblib.load(
        MODELS_DIR / "intent_classifier.joblib"
    )

    encoder = SentenceTransformer(
        str(MODELS_DIR / "sentence_embedding_model")
    )

    return classifier, encoder


def predict_intent(text: str) -> str:

    if not text.strip():
        raise ValueError("Input text cannot be empty.")

    classifier, encoder = load_models()

    embedding = encoder.encode(
        [text],
        normalize_embeddings=True
    )

    prediction = classifier.predict(embedding)

    return str(prediction[0])