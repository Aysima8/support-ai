from sklearn.metrics import accuracy_score, f1_score

from src.ml.train import split_bitext
from src.ml.predict import load_models


def evaluate_model():

    _, X_test, _, y_test = split_bitext()

    classifier, encoder = load_models()

    embeddings = encoder.encode(
        X_test.tolist(),
        normalize_embeddings=True,
        show_progress_bar=True
    )

    y_pred = classifier.predict(embeddings)

    print("Accuracy:", accuracy_score(y_test, y_pred))

    print(
        "Macro F1:",
        f1_score(y_test, y_pred, average="macro")
    )


if __name__ == "__main__":
    evaluate_model()