"""
Quick CLI prediction for a single image.

Usage:
    python -m ml.predict path/to/image.jpg
"""
import sys

import numpy as np
import tensorflow as tf
from PIL import Image

MODEL_PATH = "models/pawsight_cnn.keras"
CLASS_NAMES = {0: "cat", 1: "dog"}


def predict_file(image_path: str) -> dict:
    model = tf.keras.models.load_model(MODEL_PATH)
    img = Image.open(image_path).convert("RGB").resize((64, 64))
    arr = np.expand_dims(np.array(img, dtype=np.float32) / 255.0, axis=0)
    prob = float(model.predict(arr, verbose=0)[0][0])
    label = CLASS_NAMES[1 if prob >= 0.5 else 0]
    confidence = prob if prob >= 0.5 else 1.0 - prob
    return {"label": label, "confidence": round(confidence, 4), "raw_prob": round(prob, 4)}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m ml.predict <image_path>")
        sys.exit(1)
    result = predict_file(sys.argv[1])
    print(f"Prediction : {result['label']}")
    print(f"Confidence : {result['confidence']:.2%}")
    print(f"Raw sigmoid: {result['raw_prob']}")
