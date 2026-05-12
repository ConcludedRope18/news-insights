import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from keras import layers, models, callbacks

from data_preprocessing import (
    load_huffpost_dataset,
    prepare_huffpost_dataset,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "News_Category_Dataset_v3.json"

MODEL_DIR = PROJECT_ROOT / "models" / "deep_topic_classifier"
MODEL_PATH = MODEL_DIR / "bilstm_topic_model.keras"
LABEL_ENCODER_PATH = MODEL_DIR / "label_encoder.joblib"
HISTORY_PATH = MODEL_DIR / "training_history.csv"
REPORT_PATH = MODEL_DIR / "classification_report.txt"


MAX_TOKENS = 30000
SEQUENCE_LENGTH = 120
EMBEDDING_DIM = 128
LSTM_UNITS = 64
BATCH_SIZE = 64
EPOCHS = 8
RANDOM_STATE = 42


def build_model(num_classes: int):

    # Each input example is one raw text string.
    text_input = layers.Input(shape=(), dtype=tf.string, name="text")

    # Converts raw text into integer token IDs.
    vectorizer = layers.TextVectorization(
        max_tokens=MAX_TOKENS,
        output_mode="int",
        output_sequence_length=SEQUENCE_LENGTH,
        name="text_vectorization"
    )

    x = vectorizer(text_input)

    # Learns dense vector representations for words/tokens.
    x = layers.Embedding(
        input_dim=MAX_TOKENS,
        output_dim=EMBEDDING_DIM,
        mask_zero=True,
        name="embedding"
    )(x)

    # Reads the token sequence in both directions and learns contextual patterns.
    x = layers.Bidirectional(
        layers.LSTM(LSTM_UNITS),
        name="bidirectional_lstm"
    )(x)

    # Helps reduce overfitting.
    x = layers.Dropout(0.4, name="dropout")(x)

    # Learns higher-level non-linear combinations of the LSTM features.
    x = layers.Dense(
        64,
        activation="relu",
        name="dense"
    )(x)

    x = layers.Dropout(0.3, name="dropout_2")(x)

    # One probability per news category.
    output = layers.Dense(
        num_classes,
        activation="softmax",
        name="topic_output"
    )(x)

    model = models.Model(inputs=text_input, outputs=output)

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def main():
    print("Loading HuffPost dataset...")
    df = load_huffpost_dataset(DATA_PATH)

    print("Preparing dataset...")
    df_model = prepare_huffpost_dataset(df)

    print("Dataset size:", df_model.shape)
    print("Number of labels:", df_model["label"].nunique())

    # Use dtype=object to avoid NumPy creating fixed-length string arrays like <U47584,
    # which can cause Keras dtype errors when fitting raw string models.
    X = np.array(df_model["text"].astype(str).tolist(), dtype=object)
    y_labels = np.array(df_model["label"].astype(str).tolist(), dtype=object)

    print("Encoding labels...")
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_labels)

    num_classes = len(label_encoder.classes_)

    print("Classes:")
    for index, label in enumerate(label_encoder.classes_):
        print(index, "->", label)

    print("Splitting into train, validation, and test sets...")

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
        test_size=0.1,
        random_state=RANDOM_STATE,
        stratify=y_train_full
    )

    print("Training size:", len(X_train))
    print("Validation size:", len(X_val))
    print("Test size:", len(X_test))

    print("Converting data to TensorFlow tensors...")
    X_train_tf = tf.convert_to_tensor(X_train, dtype=tf.string)
    X_val_tf = tf.convert_to_tensor(X_val, dtype=tf.string)
    X_test_tf = tf.convert_to_tensor(X_test, dtype=tf.string)

    y_train_tf = tf.convert_to_tensor(y_train, dtype=tf.int32)
    y_val_tf = tf.convert_to_tensor(y_val, dtype=tf.int32)
    y_test_tf = tf.convert_to_tensor(y_test, dtype=tf.int32)

    print("Building model...")
    model = build_model(num_classes)

    vectorizer = model.get_layer("text_vectorization")

    print("Adapting TextVectorization layer...")
    vectorizer.adapt(X_train_tf)

    model.summary()

    # print("Computing class weights...")
    # class_weights_array = compute_class_weight(
    #     class_weight="balanced",
    #     classes=np.unique(y_train),
    #     y=y_train
    # )

    # class_weights = {
    #     class_index: weight
    #     for class_index, weight in enumerate(class_weights_array)
    # }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    training_callbacks = [
        callbacks.EarlyStopping(
            monitor="val_loss",
            patience=2,
            restore_best_weights=True
        ),
        callbacks.ModelCheckpoint(
            filepath=MODEL_PATH,
            monitor="val_loss",
            save_best_only=True
        )
    ]

    print("Training deep learning model...")
    history = model.fit(
        X_train_tf,
        y_train_tf,
        validation_data=(X_val_tf, y_val_tf),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        #class_weight=class_weights,
        callbacks=training_callbacks
    )

    print("Saving final model...")
    model.save(MODEL_PATH)

    print("Saving label encoder...")
    joblib.dump(label_encoder, LABEL_ENCODER_PATH)

    print("Saving training history...")
    history_df = pd.DataFrame(history.history)
    history_df.to_csv(HISTORY_PATH, index=False)

    print("Evaluating on test set...")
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

    print(f"Model saved to: {MODEL_PATH}")
    print(f"Label encoder saved to: {LABEL_ENCODER_PATH}")
    print(f"Training history saved to: {HISTORY_PATH}")
    print(f"Report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()