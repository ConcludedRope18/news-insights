from pathlib import Path

import joblib
import numpy as np
import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "sentiment_classifier" / "sentiment_model.keras"
LABEL_ENCODER_PATH = PROJECT_ROOT / "models" / "sentiment_classifier" / "label_encoder.joblib"


_sentiment_model = None
_label_encoder = None


def load_sentiment_classifier():
    global _sentiment_model, _label_encoder

    if _sentiment_model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Sentiment model not found at {MODEL_PATH}. "
                "Run src/train_sentiment_classifier.py first."
            )

        _sentiment_model = tf.keras.models.load_model(MODEL_PATH)

    if _label_encoder is None:
        if not LABEL_ENCODER_PATH.exists():
            raise FileNotFoundError(
                f"Sentiment label encoder not found at {LABEL_ENCODER_PATH}. "
                "Run src/train_sentiment_classifier.py first."
            )

        _label_encoder = joblib.load(LABEL_ENCODER_PATH)

    return _sentiment_model, _label_encoder


def build_sentiment_text(video: dict, max_chars: int = 3000) -> str:
    title = video.get("title", "") or ""
    description = video.get("description", "") or ""
    transcript = video.get("transcript", "") or ""

    text = f"{title} {description} {transcript}".strip()

    return text[:max_chars]


def predict_video_sentiment(video: dict) -> dict:
    model, label_encoder = load_sentiment_classifier()

    text = build_sentiment_text(video)

    video_copy = video.copy()

    if not text:
        video_copy["sentiment_label"] = "UNKNOWN"
        video_copy["sentiment_score"] = 0.0
        video_copy["sentiment_model_type"] = "Trained financial-news sentiment model"
        return video_copy

    input_text = tf.convert_to_tensor([text], dtype=tf.string)

    probabilities = model.predict(input_text, verbose=0)[0]

    predicted_index = int(np.argmax(probabilities))
    confidence = float(np.max(probabilities))

    predicted_label = label_encoder.inverse_transform([predicted_index])[0]

    video_copy["sentiment_label"] = predicted_label.upper()
    video_copy["sentiment_score"] = confidence
    video_copy["sentiment_model_type"] = "Trained financial-news sentiment model"

    return video_copy


def predict_video_sentiments(videos: list[dict]) -> list[dict]:
    return [predict_video_sentiment(video) for video in videos]