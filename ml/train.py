"""
Training script for the Pawsight cat/dog CNN.
Tracks every run with MLflow and registers the best model.

Usage:
    python -m ml.train
    python -m ml.train --epochs 50 --batch-size 64
"""
import argparse
import os

import mlflow
import mlflow.keras
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

EXPERIMENT_NAME = "pawsight-cat-dog"
DATA_DIR = os.getenv("DATA_DIR", "dataset")
IMG_SIZE = (64, 64)


def build_cnn() -> tf.keras.Model:
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(64, 64, 3)),
        tf.keras.layers.Conv2D(32, kernel_size=3, activation="relu"),
        tf.keras.layers.MaxPool2D(pool_size=2, strides=2),
        tf.keras.layers.Conv2D(64, kernel_size=3, activation="relu"),
        tf.keras.layers.MaxPool2D(pool_size=2, strides=2),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])


def run(epochs: int = 25, batch_size: int = 32):
    mlflow.set_experiment(EXPERIMENT_NAME)

    train_gen = ImageDataGenerator(
        rescale=1.0 / 255,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
    )
    val_gen = ImageDataGenerator(rescale=1.0 / 255)

    # IMPORTANT: class_mode must match the number of classes in your folders.
    # If you have exactly 2 folders (cats/ and dogs/) use 'binary'.
    # If your dataset has subfolders that aren't the target classes, remove them.
    training_set = train_gen.flow_from_directory(
        f"{DATA_DIR}/training_set",
        target_size=IMG_SIZE,
        batch_size=batch_size,
        class_mode="binary",
    )
    test_set = val_gen.flow_from_directory(
        f"{DATA_DIR}/test_set",
        target_size=IMG_SIZE,
        batch_size=batch_size,
        class_mode="binary",
    )

    print(f"Classes found: {training_set.class_indices}")
    if len(training_set.class_indices) != 2:
        raise ValueError(
            f"Expected exactly 2 classes (cats, dogs) but found "
            f"{training_set.class_indices}. "
            "Remove any extra subfolders from training_set/ and test_set/."
        )

    with mlflow.start_run():
        mlflow.log_params({
            "epochs": epochs,
            "batch_size": batch_size,
            "img_size": IMG_SIZE,
            "optimizer": "adam",
            "loss": "binary_crossentropy",
            "classes": list(training_set.class_indices.keys()),
        })

        model = build_cnn()
        model.compile(
            optimizer="adam",
            loss="binary_crossentropy",
            metrics=["accuracy"],
        )

        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_accuracy", patience=5, restore_best_weights=True
            ),
        ]

        history = model.fit(
            training_set,
            validation_data=test_set,
            epochs=epochs,
            callbacks=callbacks,
        )

        best_val_acc = max(history.history["val_accuracy"])
        mlflow.log_metrics({
            "best_val_accuracy": best_val_acc,
            "final_train_accuracy": history.history["accuracy"][-1],
        })

        mlflow.keras.log_model(
            model,
            artifact_path="model",
            registered_model_name="pawsight-cnn",
        )

        # Also save locally for fast local loading
        model.save("models/pawsight_cnn.keras")
        print(f"\nDone. Best val accuracy: {best_val_acc:.4f}")
        print("Model saved to models/pawsight_cnn.keras and registered in MLflow.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    run(epochs=args.epochs, batch_size=args.batch_size)
