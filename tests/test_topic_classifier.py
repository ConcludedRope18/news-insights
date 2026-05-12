from pathlib import Path
import joblib
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "topic_classifier" / "huffpost_tfidf_logreg.joblib"


def main():
    model = joblib.load(MODEL_PATH)

    examples = [
        "The president announced a new government reform after parliament debate.",
        "Stock markets rose today after new inflation data was released.",
        "Scientists discovered a new method for improving battery technology.",
        "The football team won the championship after a dramatic final match.",
        "Doctors warn about a new health risk linked to poor sleep.",
        "A new movie broke box office records during its opening weekend.",
        "Police arrested three suspects after a robbery investigation.",
    ]

    predictions = model.predict(examples)
    probabilities = model.predict_proba(examples)
    class_names = model.classes_

    for text, prediction, probs in zip(examples, predictions, probabilities):
        top_indices = np.argsort(probs)[::-1][:3]

        print("=" * 80)
        print("Text:", text)
        print("Predicted category:", prediction)
        print("Top 3 probabilities:")

        for index in top_indices:
            category = class_names[index]
            probability = probs[index]
            print(f"  {category}: {probability:.3f}")


if __name__ == "__main__":
    main()