from pathlib import Path
import joblib
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "topic_classifier" / "huffpost_tfidf_logreg.joblib"


def load_topic_classifier():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. "
            "Run src/train_topic_classifier.py first."
        )

    return joblib.load(MODEL_PATH)


def build_analysis_text(video: dict, max_chars: int = 5000) -> str:
    title = video.get("title", "") or ""
    description = video.get("description", "") or ""
    transcript = video.get("transcript", "") or ""

    text = f"{title} {description} {transcript}".strip()

    return text[:max_chars]


def predict_video_category(model, video: dict) -> dict:
    analysis_text = build_analysis_text(video)

    prediction = model.predict([analysis_text])[0]

    # LogisticRegression supports predict_proba,
    # so we can get a confidence score.
    probabilities = model.predict_proba([analysis_text])[0]
    confidence = float(np.max(probabilities))

    video_copy = video.copy()
    video_copy["analysis_text"] = analysis_text
    video_copy["predicted_category"] = prediction
    video_copy["category_confidence"] = confidence

    return video_copy


def predict_video_categories(videos: list[dict]) -> list[dict]:
    model = load_topic_classifier()

    classified_videos = []

    for video in videos:
        classified_video = predict_video_category(model, video)
        classified_videos.append(classified_video)

    return classified_videos