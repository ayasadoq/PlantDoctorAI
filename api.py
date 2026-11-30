"""FastAPI inference service for the Plant Doctor demonstration models."""

from __future__ import annotations

import io
import json
import logging
import os
import time
from pathlib import Path
from threading import Lock

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps, UnidentifiedImageError


logger = logging.getLogger("plantdoctor.api")

BASE_DIR = Path(__file__).resolve().parent
LEGACY_MODEL_PATH = Path(os.environ.get("PLANT_DOCTOR_MODEL_PATH", BASE_DIR / "my_plant_modelv3.keras"))
CITRUS_ARTIFACT_DIR = BASE_DIR / "artifacts" / "morocco-citrus-visual-v1"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
CONFIDENCE_THRESHOLD = float(os.environ.get("PLANT_DOCTOR_CONFIDENCE_THRESHOLD", "0.80"))
PREDICT_REQUESTS_PER_MINUTE = int(os.environ.get("PLANT_DOCTOR_PREDICT_RATE_LIMIT", "30"))
ALLOWED_CORS_ORIGINS = [
    origin.strip()
    for origin in os.environ.get(
        "PLANT_DOCTOR_ALLOWED_ORIGINS",
        "http://127.0.0.1:8501,http://localhost:8501",
    ).split(",")
    if origin.strip()
]

LEGACY_MODEL_ID = "plant-doctor-bundled-23-class-v1"
CITRUS_MODEL_ID = "morocco-citrus-visual-v1"

# The notebook trained 23 sorted output classes. The output count is checked
# below; the original training folders are still needed to verify each exact
# class-name/index pairing before production use.
LEGACY_CLASS_NAMES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Pepper__bell___Bacterial_spot",
    "Pepper__bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite",
    "Tomato__Target_Spot",
    "Tomato__Tomato_YellowLeaf__Curl_Virus",
    "Tomato__Tomato_mosaic_virus",
    "Tomato_healthy",
]

app = FastAPI(
    title="Plant Doctor AI API",
    description="Experimental photo classifier. Outputs are visual matches, not confirmed diagnoses.",
    version="1.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_CORS_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

_RATE_BUCKETS: dict[str, list[float]] = {}
_RATE_LOCK = Lock()


def check_predict_rate_limit(client_ip: str) -> None:
    """Best-effort in-process abuse protection for a single API instance."""
    now = time.monotonic()
    cutoff = now - 60
    with _RATE_LOCK:
        bucket = [timestamp for timestamp in _RATE_BUCKETS.get(client_ip, []) if timestamp > cutoff]
        if len(bucket) >= PREDICT_REQUESTS_PER_MINUTE:
            raise HTTPException(
                status_code=429,
                detail="Too many prediction requests. Wait one minute before trying again.",
            )
        bucket.append(now)
        _RATE_BUCKETS[client_ip] = bucket


def is_uncertain_prediction(probabilities: np.ndarray, predicted_index: int) -> bool:
    if not 0 <= CONFIDENCE_THRESHOLD <= 1:
        raise RuntimeError("PLANT_DOCTOR_CONFIDENCE_THRESHOLD must be between 0 and 1.")
    if probabilities[predicted_index] < CONFIDENCE_THRESHOLD:
        return True
    ordered = np.sort(probabilities)
    margin = ordered[-1] - ordered[-2]
    return margin <= 0.100001


def load_model_entry(model_path: Path, class_names: list[str], model_id: str, scope: str):
    if not model_path.is_file():
        raise RuntimeError(f"Model file not found: {model_path}")
    loaded_model = tf.keras.models.load_model(model_path, compile=False)
    if len(loaded_model.input_shape) != 4 or loaded_model.input_shape[-1] != 3:
        raise RuntimeError(f"Expected a single RGB image input; got {loaded_model.input_shape}")
    if loaded_model.input_shape[1] != loaded_model.input_shape[2]:
        raise RuntimeError(f"Expected a square image input; got {loaded_model.input_shape}")
    if len(loaded_model.output_shape) != 2 or loaded_model.output_shape[-1] != len(class_names):
        raise RuntimeError(
            f"Model has {loaded_model.output_shape[-1]} outputs but {len(class_names)} class names are configured"
        )
    return {
        "model": loaded_model,
        "class_names": class_names,
        "model_id": model_id,
        "image_size": int(loaded_model.input_shape[1]),
        "scope": scope,
    }


MODELS = {
    LEGACY_MODEL_ID: load_model_entry(
        LEGACY_MODEL_PATH,
        LEGACY_CLASS_NAMES,
        LEGACY_MODEL_ID,
        "Experimental general classifier for apple, corn, pepper, potato, and tomato.",
    )
}

# The local citrus experiment is optional so a deployment without this ignored
# artifact can still serve the existing model. It is shown as a research preview.
citrus_model_path = CITRUS_ARTIFACT_DIR / "best.keras"
citrus_names_path = CITRUS_ARTIFACT_DIR / "class_names.json"
if citrus_model_path.is_file() and citrus_names_path.is_file():
    try:
        citrus_class_names = json.loads(citrus_names_path.read_text(encoding="utf-8"))
        MODELS[CITRUS_MODEL_ID] = load_model_entry(
            citrus_model_path,
            citrus_class_names,
            CITRUS_MODEL_ID,
            "Research preview for four citrus visual categories, trained on a small Fès-Meknès dataset. Not validated for farmer decisions.",
        )
    except Exception as exc:
        logger.exception("Citrus preview model unavailable")


@app.get("/")
def home():
    return {
        "message": "Plant Doctor AI API is running.",
        "models_available": list(MODELS),
        "status": "experimental; not a confirmed diagnosis service",
    }


@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": list(MODELS)}


@app.get("/readyz")
def readiness():
    """Report whether the required inference model loaded successfully."""
    if LEGACY_MODEL_ID not in MODELS:
        raise HTTPException(status_code=503, detail="The required prediction model is unavailable.")
    return {"status": "ready", "models_loaded": list(MODELS)}


@app.get("/models")
def list_models():
    return {
        "models": [
            {
                "model_id": entry["model_id"],
                "class_count": len(entry["class_names"]),
                "classes": entry["class_names"],
                "scope": entry["scope"],
            }
            for entry in MODELS.values()
        ]
    }


@app.post("/predict")
def predict(
    request: Request,
    file: UploadFile = File(...),
    model_id: str = Form(LEGACY_MODEL_ID),
):
    """Return a model's closest class for one bounded-size JPEG or PNG upload."""
    started_at = time.perf_counter()
    client_ip = request.client.host if request.client else "unknown"
    check_predict_rate_limit(client_ip)
    entry = MODELS.get(model_id)
    if entry is None:
        logger.warning("Prediction rejected: unavailable model_id=%s", model_id)
        raise HTTPException(status_code=404, detail="That model is not available on this installation.")

    try:
        image_bytes = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(image_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Image is too large. Maximum size is 10 MB.")
        if not image_bytes:
            raise HTTPException(status_code=400, detail="The uploaded file is empty.")

        try:
            with Image.open(io.BytesIO(image_bytes)) as opened:
                if opened.format not in {"JPEG", "PNG"}:
                    raise HTTPException(status_code=415, detail="Upload a JPEG or PNG image.")
                width, height = opened.size
                if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
                    raise HTTPException(status_code=413, detail="Image dimensions are too large.")
                opened.load()
                image = ImageOps.exif_transpose(opened).convert("RGB")
        except HTTPException:
            raise
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
            raise HTTPException(status_code=400, detail="This file is not a readable JPEG or PNG image.") from exc

        image = image.resize((entry["image_size"], entry["image_size"]), Image.Resampling.LANCZOS)
        image_batch = np.expand_dims(np.asarray(image, dtype=np.float32), axis=0)
        probabilities = np.asarray(entry["model"](image_batch, training=False))[0]
        class_names = entry["class_names"]
        if probabilities.shape != (len(class_names),) or not np.isfinite(probabilities).all():
            raise RuntimeError("The model returned an invalid prediction.")

        predicted_index = int(np.argmax(probabilities))
        uncertain = is_uncertain_prediction(probabilities, predicted_index)
        result = {
            "class": class_names[predicted_index],
            "confidence": float(probabilities[predicted_index]),
            "confidence_meaning": "Uncalibrated model score; not a reliability guarantee.",
            "uncertain": uncertain,
            "uncertainty_reason": (
                "The score is below the conservative pilot threshold or too close to the next class."
                if uncertain
                else "The score is above the provisional threshold and separated from the next class."
            ),
            "model_id": entry["model_id"],
            "scope": entry["scope"],
            "is_confirmed_diagnosis": False,
            "notice": (
                "This is a visual match, not a confirmed diagnosis. Do not spray or remove a plant "
                "based on this result alone; ask a qualified local agricultural adviser."
                + (
                    " The result is marked uncertain and should not guide an action."
                    if uncertain
                    else ""
                )
            ),
        }
        logger.info(
            "Prediction completed model_id=%s bytes=%d duration_ms=%.1f",
            model_id,
            len(image_bytes),
            (time.perf_counter() - started_at) * 1000,
        )
        return result
    except HTTPException as exc:
        logger.info("Prediction rejected model_id=%s status=%d", model_id, exc.status_code)
        raise
    except Exception:
        logger.exception(
            "Prediction failed model_id=%s duration_ms=%.1f",
            model_id,
            (time.perf_counter() - started_at) * 1000,
        )
        raise HTTPException(status_code=500, detail="The image could not be analyzed. Please try another photo.")
    finally:
        file.file.close()
