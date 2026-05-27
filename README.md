# 🐾 Pawsight — Cat vs Dog Classifier

A end-to-end deep learning project that trains a **Convolutional Neural Network** to classify images of cats and dogs, tracks experiments with **MLflow**, serves predictions through a **FastAPI** REST API, and provides a polished **Streamlit** web UI.

---

## Table of Contents

1. [Project Structure](#1-project-structure)
2. [Prerequisites](#2-prerequisites)
3. [Installation](#3-installation)
4. [Dataset Setup](#4-dataset-setup)
5. [Train the Model](#5-train-the-model)
6. [View Experiments in MLflow](#6-view-experiments-in-mlflow)
7. [Run the API](#7-run-the-api)
8. [Run the Streamlit UI](#8-run-the-streamlit-ui)
9. [CLI Prediction](#9-cli-prediction)
10. [Run Tests](#10-run-tests)
11. [Docker Deployment](#11-docker-deployment)
12. [Troubleshooting](#12-troubleshooting)

---

## 1. Project Structure

```
cat_dog_cnn/
│
├── app/                        # FastAPI application
│   ├── __init__.py
│   ├── main.py                 # API routes (/health, /predict)
│   ├── model.py                # Model loading & inference logic
│   └── schemas.py              # Pydantic request/response models
│
├── ml/                         # Machine learning scripts
│   ├── __init__.py
│   ├── train.py                # Training script with MLflow tracking
│   └── predict.py              # CLI tool for single-image prediction
│
├── ui/
│   └── streamlit_app.py        # Streamlit web interface
│
├── tests/
│   └── test_api.py             # FastAPI integration tests
│
├── dataset/                    # Image data (not committed to git)
│   ├── training_set/
│   │   ├── cats/               # ~4 000 cat images
│   │   └── dogs/               # ~4 000 dog images
│   ├── test_set/
│   │   ├── cats/               # ~1 000 cat images
│   │   └── dogs/               # ~1 000 dog images
│   └── single_prediction/      # Ad-hoc images for quick testing
│
├── models/                     # Saved Keras model (not committed to git)
│   └── pawsight_cnn.keras
│
├── mlruns/                     # MLflow experiment data (auto-generated)
├── .env.example                # Environment variable template
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

---

## 2. Prerequisites

| Tool | Minimum version | Download |
|------|----------------|---------|
| Python | 3.10 | https://www.python.org/downloads/ |
| pip | 21+ | bundled with Python |
| Docker *(optional)* | 24+ | https://www.docker.com/products/docker-desktop |

> **GPU note:** TensorFlow ≥ 2.11 does **not** support GPU on native Windows.  
> Use WSL2 or the `tensorflow-directml` plugin if you need GPU acceleration.  
> CPU training on this dataset (~8 000 images) takes roughly 15–30 min.

---

## 3. Installation

### Step 1 — Clone / open the project

```powershell
cd C:\Projects\machineLearning\cat_dog_cnn
```

### Step 2 — Create a virtual environment

```powershell
python -m venv .venv
```

### Step 3 — Activate the virtual environment

```powershell
# Windows PowerShell
.venv\Scripts\activate

# Windows CMD
.venv\Scripts\activate.bat

# macOS / Linux
source .venv/bin/activate
```

You should see `(.venv)` at the start of your prompt.

### Step 4 — Install dependencies

```powershell
pip install -r requirements.txt
```

### Step 5 — Copy the environment file

```powershell
copy .env.example .env
```

The defaults in `.env` work for local development without any changes.

---

## 4. Dataset Setup

Your dataset folder must have **exactly this structure** (two subfolders, one per class):

```
dataset/
├── training_set/
│   ├── cats/     ← JPEG images of cats
│   └── dogs/     ← JPEG images of dogs
└── test_set/
    ├── cats/
    └── dogs/
```

> ⚠️ **Common mistake:** if you copy the dataset and end up with  
> `dataset/dataset/training_set/` (double-nested), the training script will  
> fail with `FileNotFoundError`. Move `training_set/` and `test_set/` up  
> one level so they sit directly inside `dataset/`.

> ⚠️ **Second common mistake:** having a third subfolder (e.g. `.DS_Store`  
> as a folder, or an extra class folder) will confuse the binary classifier  
> and produce **negative loss values**. Keep exactly `cats/` and `dogs/`.

---

## 5. Train the Model

Make sure your virtual environment is active, then run:

```powershell
python -m ml.train
```

Optional arguments:

```powershell
python -m ml.train --epochs 50 --batch-size 64
```

What happens during training:

1. Images are loaded from `dataset/training_set/` with augmentation (shear, zoom, horizontal flip).
2. Each epoch is evaluated on `dataset/test_set/`.
3. **Early stopping** restores the best weights automatically (patience = 5 epochs).
4. All parameters and metrics are logged to **MLflow**.
5. The model is registered in the MLflow Model Registry as `pawsight-cnn`.
6. The model is also saved locally to `models/pawsight_cnn.keras`.

Expected results after 25 epochs:

| Metric | Typical value |
|--------|--------------|
| Training accuracy | ~89 % |
| Validation accuracy | ~80–82 % |

---

## 6. View Experiments in MLflow

Start the MLflow tracking UI in a **separate terminal**:

```powershell
.venv\Scripts\activate
mlflow ui --port 5000
```

Then open **http://localhost:5000** in your browser.

You will see:
- Every training run with its parameters (epochs, batch size, etc.)
- Accuracy and loss curves per epoch
- The registered model under **Models → pawsight-cnn**

---

## 7. Run the API

```powershell
uvicorn app.main:app --reload
```

The API starts on **http://localhost:8000**.

### Available endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Returns `{ "status": "ok", "model_loaded": true }` |
| `POST` | `/predict` | Accepts a JPEG/PNG image, returns label + confidence |
| `GET` | `/docs` | Interactive Swagger UI |
| `GET` | `/redoc` | ReDoc documentation |

### Example request with curl

```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@dataset/single_prediction/cat_or_dog_1.jpg"
```

### Example response

```json
{
  "label": "dog",
  "confidence": 0.9312
}
```

### How the model is loaded

The API tries two sources in order:

1. **Local file** — `models/pawsight_cnn.keras` (fast, no network needed)
2. **MLflow registry** — `models:/pawsight-cnn/latest` (used if local file is missing)

To export the model from MLflow to the local file manually:

```powershell
python -c "import mlflow.keras; m = mlflow.keras.load_model('models:/pawsight-cnn/latest'); m.save('models/pawsight_cnn.keras'); print('Saved!')"
```

---

## 8. Run the Streamlit UI

Make sure the **API is already running** (Step 7), then open a second terminal:

```powershell
.venv\Scripts\activate
streamlit run ui\streamlit_app.py
```

The UI opens automatically at **http://localhost:8501**.

### Features

- 🟢 **Live API badge** — shows green `● API live` or red `● API down`
- 🖼️ **Image preview** — displays the uploaded photo
- 🐶🐱 **Animated result card** — orange for dog, purple for cat, with a confidence bar
- 📋 **Prediction history** — keeps the last 10 results for the session
- 🗑️ **Clear history** button

---

## 9. CLI Prediction

Predict a single image directly from the terminal (no API needed):

```powershell
python -m ml.predict dataset\single_prediction\cat_or_dog_1.jpg
```

Output:

```
Prediction : dog
Confidence : 93.12%
Raw sigmoid: 0.9312
```

---

## 10. Run Tests

```powershell
pip install pytest
pytest tests/ -v
```

The tests mock the model so no GPU or trained weights are required.

---

## 11. Docker Deployment

Build and start both the **MLflow server** and the **FastAPI** service together:

```powershell
docker-compose up --build
```

| Service | URL |
|---------|-----|
| FastAPI API | http://localhost:8000 |
| MLflow UI | http://localhost:5000 |

To run only the API (if you already have a trained model in `models/`):

```powershell
docker build -t pawsight-api .
docker run -p 8000:8000 -v ${PWD}/models:/app/models pawsight-api
```

---

## 12. Troubleshooting

### `FileNotFoundError: dataset/training_set`

Your dataset is in the wrong place. Check that `dataset/training_set/cats/` and `dataset/training_set/dogs/` exist directly inside the project root. See [Dataset Setup](#4-dataset-setup).

---

### Loss is negative / accuracy stuck at 50 %

Your `training_set/` folder contains more than two subfolders. `class_mode='binary'` requires **exactly** two class folders (`cats/` and `dogs/`). Delete or move any extra subfolders (e.g. `.DS_Store` directories on macOS).

---

### `ValueError: Invalid filepath extension for saving`

Older code used `model.save("models/pawsight_cnn")` without an extension.  
Keras 3 requires either `.keras` (recommended) or `.h5`.  
Fix: use `model.save("models/pawsight_cnn.keras")`.

---

### `● API down` badge in the UI

The Streamlit app calls `http://localhost:8000/health`. Make sure `uvicorn` is running in another terminal before you open the UI.

---

### TensorFlow GPU not available on Windows

This is expected for TensorFlow ≥ 2.11 on native Windows. Options:
- Use **WSL2** (Windows Subsystem for Linux) with CUDA
- Install the **tensorflow-directml** plugin
- Train on CPU (slower but works fine for this dataset)

---

### MLflow model not found

If you see `MlflowException: RESOURCE_DOES_NOT_EXIST`, the model hasn't been  
registered yet. Run `python -m ml.train` at least once, or place a trained  
`.keras` file at `models/pawsight_cnn.keras` so the API uses the local fallback.
