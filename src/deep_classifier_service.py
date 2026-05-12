from pathlib import Path

import joblib
import numpy as np
import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "deep_topic_classifier" / "bilstm_topic_model.keras"
LABEL_ENCODER_PATH = PROJECT_ROOT / "models" / "deep_topic_classifier" / "label_encoder.joblib"


_deep_model = None
_label_encoder = None


def load_deep_topic_classifier():
    global _deep_model, _label_encoder

    if _deep_model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Deep topic model not found at {MODEL_PATH}. "
                "Run src/train_deep_topic_classifier.py first."
            )

        _deep_model = tf.keras.models.load_model(MODEL_PATH)

    if _label_encoder is None:
        if not LABEL_ENCODER_PATH.exists():
            raise FileNotFoundError(
                f"Label encoder not found at {LABEL_ENCODER_PATH}. "
                "Run src/train_deep_topic_classifier.py first."
            )

        _label_encoder = joblib.load(LABEL_ENCODER_PATH)

    return _deep_model, _label_encoder


def build_analysis_text(video: dict, max_chars: int = 5000) -> str:
    title = video.get("title", "") or ""
    description = video.get("description", "") or ""
    transcript = video.get("transcript", "") or ""

    text = f"{title} {description} {transcript}".strip()

    return text[:max_chars]


def predict_video_category_deep(model, label_encoder, video: dict) -> dict:
    analysis_text = build_analysis_text(video)

    # The model expects a batch of strings.
    input_text = tf.convert_to_tensor([analysis_text], dtype=tf.string)

    probabilities = model.predict(input_text, verbose=0)[0]

    predicted_index = int(np.argmax(probabilities))
    confidence = float(np.max(probabilities))

    predicted_label = label_encoder.inverse_transform([predicted_index])[0]

    video_copy = video.copy()
    video_copy["analysis_text"] = analysis_text
    video_copy["predicted_category"] = predicted_label
    video_copy["category_confidence"] = confidence
    video_copy["topic_model_type"] = "BiLSTM deep learning"

    return video_copy


def predict_video_categories_deep(videos: list[dict]) -> list[dict]:
    model, label_encoder = load_deep_topic_classifier()

    classified_videos = []

    for video in videos:
        classified_video = predict_video_category_deep(
            model=model,
            label_encoder=label_encoder,
            video=video
        )
        classified_videos.append(classified_video)

    return classified_videos


def predict_texts_deep(texts: list[str]) -> list[dict]:
    model, label_encoder = load_deep_topic_classifier()

    input_texts = tf.convert_to_tensor(texts, dtype=tf.string)

    probabilities = model.predict(input_texts, verbose=0)
    predicted_indices = np.argmax(probabilities, axis=1)
    confidences = np.max(probabilities, axis=1)

    predicted_labels = label_encoder.inverse_transform(predicted_indices)

    results = []

    for text, label, confidence in zip(texts, predicted_labels, confidences):
        results.append({
            "text": text,
            "predicted_category": label,
            "confidence": float(confidence)
        })

    return results