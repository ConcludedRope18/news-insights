import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score

import tensorflow as tf
from keras import layers, models, callbacks


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "financial_news_sentiment.csv"

MODEL_DIR = PROJECT_ROOT / "models" / "sentiment_classifier"
MODEL_PATH = MODEL_DIR / "sentiment_model.keras"
LABEL_ENCODER_PATH = MODEL_DIR / "label_encoder.joblib"
HISTORY_PATH = MODEL_DIR / "training_history.csv"
REPORT_PATH = MODEL_DIR / "classification_report.txt"


MAX_TOKENS = 12000
SEQUENCE_LENGTH = 80
EMBEDDING_DIM = 128
BATCH_SIZE = 32
EPOCHS = 12
RANDOM_STATE = 42


def load_sentiment_dataset() -> pd.DataFrame:
    df = pd.read_csv(
        DATA_PATH,
        encoding="latin1",
        header=None,
        names=["sentiment", "text"]
    )

    df["sentiment"] = df["sentiment"].astype(str).str.lower().str.strip()
    df["text"] = df["text"].astype(str).str.strip()

    df = df[df["text"] != ""]
    df = df[df["sentiment"].isin(["negative", "neutral", "positive"])]

    return df


def build_model(num_classes: int):
    text_input = layers.Input(shape=(), dtype=tf.string, name="text")

    vectorizer = layers.TextVectorization(
        max_tokens=MAX_TOKENS,
        output_mode="int",
        output_sequence_length=SEQUENCE_LENGTH,
        name="text_vectorization"
    )

    x = vectorizer(text_input)

    x = layers.Embedding(
        input_dim=MAX_TOKENS,
        output_dim=EMBEDDING_DIM,
        mask_zero=True,
        name="embedding"
    )(x)

    x = layers.GlobalAveragePooling1D(
        name="global_average_pooling"
    )(x)

    x = layers.Dropout(
        0.3,
        name="dropout"
    )(x)

    x = layers.Dense(
        64,
        activation="relu",
        name="dense"
    )(x)

    x = layers.Dropout(
        0.3,
        name="dropout_2"
    )(x)

    output = layers.Dense(
        num_classes,
        activation="softmax",
        name="sentiment_output"
    )(x)

    model = models.Model(inputs=text_input, outputs=output)

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def main():
    print("Loading sentiment dataset...")
    df = load_sentiment_dataset()

    print("Dataset shape:", df.shape)
    print("\nSentiment distribution:")
    print(df["sentiment"].value_counts())

    X = np.array(df["text"].astype(str).tolist(), dtype=object)
    y_labels = np.array(df["sentiment"].astype(str).tolist(), dtype=object)

    print("\nEncoding labels...")
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_labels)

    num_classes = len(label_encoder.classes_)

    print("Classes:")
    for index, label in enumerate(label_encoder.classes_):
        print(index, "->", label)

    print("\nSplitting into train, validation, and test sets...")

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.15,
        random_state=RANDOM_STATE,
        stratify=y_train_full
    )

    print("Training size:", len(X_train))
    print("Validation size:", len(X_val))
    print("Test size:", len(X_test))

    print("\nConverting data to TensorFlow tensors...")
    X_train_tf = tf.convert_to_tensor(X_train, dtype=tf.string)
    X_val_tf = tf.convert_to_tensor(X_val, dtype=tf.string)
    X_test_tf = tf.convert_to_tensor(X_test, dtype=tf.string)

    y_train_tf = tf.convert_to_tensor(y_train, dtype=tf.int32)
    y_val_tf = tf.convert_to_tensor(y_val, dtype=tf.int32)

    print("\nBuilding model...")
    model = build_model(num_classes)

    vectorizer = model.get_layer("text_vectorization")

    print("Adapting TextVectorization layer...")
    vectorizer.adapt(X_train_tf)

    model.summary()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    training_callbacks = [
        callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True
        ),
        callbacks.ModelCheckpoint(
            filepath=MODEL_PATH,
            monitor="val_loss",
            save_best_only=True
        )
    ]

    print("\nTraining sentiment model...")
    history = model.fit(
        X_train_tf,
        y_train_tf,
        validation_data=(X_val_tf, y_val_tf),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=training_callbacks
    )

    print("\nSaving final model...")
    model.save(MODEL_PATH)

    print("Saving label encoder...")
    joblib.dump(label_encoder, LABEL_ENCODER_PATH)

    print("Saving training history...")
    history_df = pd.DataFrame(history.history)
    history_df.to_csv(HISTORY_PATH, index=False)

    print("\nEvaluating on test set...")
    y_pred_probs = model.predict(X_test_tf, batch_size=BATCH_SIZE)
    y_pred = np.argmax(y_pred_probs, axis=1)

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(
        y_test,
        y_pred,
        target_names=label_encoder.classes_
    )

    print("Test accuracy:", accuracy)
    print(report)

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        file.write(f"Test accuracy: {accuracy}\n\n")
        file.write(report)

    print(f"\nModel saved to: {MODEL_PATH}")
    print(f"Label encoder saved to: {LABEL_ENCODER_PATH}")
    print(f"Training history saved to: {HISTORY_PATH}")
    print(f"Report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()