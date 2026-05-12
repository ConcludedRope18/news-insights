from pathlib import Path
import joblib

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

from data_preprocessing import (
    load_huffpost_dataset,
    prepare_huffpost_dataset,
    split_dataset
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "News_Category_Dataset_v3.json"
MODEL_DIR = PROJECT_ROOT / "models" / "topic_classifier"
MODEL_PATH = MODEL_DIR / "huffpost_tfidf_logreg.joblib"


def train_model():
    print("Loading dataset...")
    df = load_huffpost_dataset(DATA_PATH)

    print("Preparing dataset...")
    df_model = prepare_huffpost_dataset(df)

    print("Dataset size:", df_model.shape)
    print("Number of categories:", df_model["label"].nunique())

    print("Splitting dataset...")
    X_train, X_test, y_train, y_test = split_dataset(df_model)

    print("Training model...")

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=50000,
            stop_words="english",
            ngram_range=(1, 2)
        )),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ))
    ])

    model.fit(X_train, y_train)

    print("Evaluating model...")
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    print("Accuracy:", accuracy)

    print("\nClassification report:")
    print(classification_report(y_test, y_pred))

    print("Saving model...")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    print(f"Model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    train_model()