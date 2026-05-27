from pydantic import BaseModel, Field


class PredictionResponse(BaseModel):
    label: str = Field(examples=["cat", "dog"])
    confidence: float = Field(ge=0.0, le=1.0, examples=[0.92])


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
