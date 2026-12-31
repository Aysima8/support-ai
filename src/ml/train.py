import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC


ROOT_DIR = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT_DIR / "models"
DATA_DIR = ROOT_DIR / "data"


def split_bitext():

    df = pd.read_csv(
        DATA_DIR / "processed/bitext_processed.csv"
    )

    df = df.drop_duplicates(
        subset="normalized_instruction"
    ).reset_index(drop=True)

    return train_test_split(
        df["instruction"],
        df["intent"],
        test_size=0.20,
        random_state=42,
        stratify=df["intent"]
    )


def train_model():

    X_train, _, y_train, _ = split_bitext()

    df_examples = pd.read_csv(
        DATA_DIR / "raw/intent_augmentation_examples.csv"
    )

    df_aug = df_examples[
        df_examples["split"] == "augmentation"
    ]

    df_targeted = pd.read_csv(
        DATA_DIR / "raw/intent_targeted_augmentation.csv"
    )

    df_targeted = df_targeted[
        df_targeted["split"] == "augmentation"
    ]

    encoder = SentenceTransformer(
        str(MODELS_DIR / "sentence_embedding_model")
    )

    X = pd.concat([
        X_train,
        df_aug["instruction"],
        df_targeted["instruction"]
    ], ignore_index=True)

    y = pd.concat([
        y_train,
        df_aug["intent"],
        df_targeted["intent"]
    ], ignore_index=True)

    embeddings = encoder.encode(
        X.tolist(),
        normalize_embeddings=True,
        batch_size=64,
        show_progress_bar=True
    )

    weights = np.concatenate([
        np.ones(len(X_train)),
        np.full(len(df_aug), 10.0),
        np.full(len(df_targeted), 10.0)
    ])

    model = LinearSVC(random_state=42)

    model.fit(
        embeddings,
        y,
        sample_weight=weights
    )

    joblib.dump(
        model,
        MODELS_DIR / "intent_classifier.joblib"
    )

    print("Model training completed.")


if __name__ == "__main__":
    train_model()