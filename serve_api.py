"""Serve local GPU inference for cat vs dog classification."""

from __future__ import annotations

import io
from pathlib import Path

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from models.cnn_model import CatDogCNN
from utils.dataset import build_transforms
from utils.train_utils import get_device


CHECKPOINT_PATH = Path("models/cat_dog_cnn_best.pth")
IMAGE_SIZE = 128
DOG_THRESHOLD = 0.5

app = FastAPI(title="CatDog Inference API", version="1.0.0")

device = None
model = None
eval_transform = None


def _prepare_image(image_bytes: bytes) -> torch.Tensor:
    """Decode and preprocess one uploaded image."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as image:
            image = image.convert("RGB")
    except UnidentifiedImageError as exc:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.") from exc

    tensor = eval_transform(image).unsqueeze(0).to(device, non_blocking=True)
    return tensor


@app.on_event("startup")
def load_model() -> None:
    """Load model once on startup and warm up CUDA kernels."""
    global device, model, eval_transform

    if not CHECKPOINT_PATH.exists():
        raise RuntimeError(
            f"Checkpoint not found at {CHECKPOINT_PATH}. Train the model first with train.py."
        )

    torch.backends.cudnn.benchmark = True
    device = get_device()
    _, eval_transform = build_transforms(image_size=IMAGE_SIZE)

    model = CatDogCNN(debug_shapes=False).to(device)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    model.eval()

    # Warmup lowers first-request latency for GPU execution.
    with torch.inference_mode():
        dummy = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
        _ = model(dummy)


@app.get("/health")
def health() -> dict[str, str]:
    """Simple readiness endpoint."""
    return {"status": "ok", "device": str(device)}


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict[str, float | str]:
    """Predict cat vs dog from an uploaded image file."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    image_tensor = _prepare_image(image_bytes)

    with torch.inference_mode():
        logits = model(image_tensor)
        dog_probability = torch.sigmoid(logits).item()

    predicted_label = "Dog" if dog_probability >= DOG_THRESHOLD else "Cat"
    cat_probability = 1.0 - dog_probability

    return {
        "predicted_label": predicted_label,
        "cat_probability": round(cat_probability, 6),
        "dog_probability": round(dog_probability, 6),
        "threshold": DOG_THRESHOLD,
    }
