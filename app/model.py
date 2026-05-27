import os
import io
import numpy as np
from PIL import Image

_model = None

CLASS_NAMES = {0: "cat", 1: "dog"}
IMG_SIZE = (64, 64)

MLFLOW_MODEL_URI = os.getenv("MODEL_URI", "models:/pawsight-cnn/latest")
LOCAL_MODEL_PATH = os.getenv("LOCAL_MODEL_PATH", "models/pawsight_cnn.keras")


def load_model():
    global _model
    if _model is not None:
        return _model

    if os.path.exists(LOCAL_MODEL_PATH):
        import tensorflow as tf
        _model = tf.keras.models.load_model(LOCAL_MODEL_PATH)
    else:
        import mlflow.keras
        _model = mlflow.keras.load_model(MLFLOW_MODEL_URI)

    return _model


def is_loaded() -> bool:
    return _model is not None


def preprocess(image_bytes: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def predict(image_bytes: bytes) -> dict:
    model = load_model()
    arr = preprocess(image_bytes)
    prob = float(model.predict(arr, verbose=0)[0][0])
    label = CLASS_NAMES[1 if prob >= 0.5 else 0]
    confidence = prob if prob >= 0.5 else 1.0 - prob
    return {"label": label, "confidence": round(confidence, 4)}
