from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile

from app import model as model_module
from app.schemas import HealthResponse, PredictionResponse

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_module.load_model()
    yield


app = FastAPI(
    title="Pawsight API",
    description="Cat vs Dog image classifier powered by a CNN trained with TensorFlow.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse, tags=["ops"])
def health():
    return HealthResponse(status="ok", model_loaded=model_module.is_loaded())


@app.post("/predict", response_model=PredictionResponse, tags=["inference"])
async def predict(file: UploadFile = File(..., description="JPEG/PNG image of a cat or dog")):
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported media type '{file.content_type}'. Use JPEG or PNG.",
        )

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Empty file.")

    result = model_module.predict(image_bytes)
    return PredictionResponse(**result)
