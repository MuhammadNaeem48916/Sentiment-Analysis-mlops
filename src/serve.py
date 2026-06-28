# src/serve.py
"""
FastAPI serving API for Sentiment Analysis model.
Accepts raw review text, returns sentiment prediction.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import mlflow.sklearn
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Sentiment Analysis API",
    description="Classifies product reviews as positive, negative, or neutral",
    version="1.0.0"
)

MODEL_NAME    = os.getenv("MODEL_NAME", "sentiment-logistic")
MODEL_VERSION = os.getenv("MODEL_VERSION", "1")
model = None

@app.on_event("startup")
def load_model():
    global model
    model_uri = f"models:/{MODEL_NAME}/{MODEL_VERSION}"
    logger.info(f"Loading model: {model_uri}")
    try:
        model = mlflow.sklearn.load_model(model_uri)
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise


# ── Schemas ───────────────────────────────────────────
class ReviewRequest(BaseModel):
    text: str

    class Config:
        json_schema_extra = {
            "example": {
                "text": "This product is absolutely amazing! Exceeded all expectations."
            }
        }

class SentimentResponse(BaseModel):
    text:           str
    sentiment:      str
    confidence:     float
    probabilities:  dict
    model:          str


# ── Endpoints ─────────────────────────────────────────
@app.get("/")
def root():
    return {
        "service": "Sentiment Analysis API",
        "status":  "running",
        "model":   f"{MODEL_NAME} v{MODEL_VERSION}",
        "docs":    "/docs"
    }

@app.get("/health")
def health():
    if model is None:
        raise HTTPException(503, "Model not loaded")
    return {"status": "healthy", "model_loaded": True}

@app.post("/predict", response_model=SentimentResponse)
def predict(review: ReviewRequest):
    if model is None:
        raise HTTPException(503, "Model not loaded")
    if not review.text.strip():
        raise HTTPException(400, "Review text cannot be empty")

    sentiment = model.predict([review.text])[0]

    # get probabilities if available
    # LinearSVC doesn't support predict_proba
    try:
        proba = model.predict_proba([review.text])[0]
        classes = model.classes_
        probabilities = {
            cls: round(float(p), 4)
            for cls, p in zip(classes, proba)
        }
        confidence = round(float(max(proba)), 4)
    except AttributeError:
        probabilities = {sentiment: 1.0}
        confidence = 1.0

    return SentimentResponse(
        text=review.text,
        sentiment=sentiment,
        confidence=confidence,
        probabilities=probabilities,
        model=f"{MODEL_NAME} v{MODEL_VERSION}"
    )

@app.post("/predict-batch")
def predict_batch(reviews: list[ReviewRequest]):
    """Predict sentiment for multiple reviews at once."""
    if model is None:
        raise HTTPException(503, "Model not loaded")

    texts = [r.text for r in reviews]
    sentiments = model.predict(texts)

    return [
        {"text": text, "sentiment": sent}
        for text, sent in zip(texts, sentiments)
    ]