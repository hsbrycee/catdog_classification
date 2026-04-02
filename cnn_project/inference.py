"""Run inference on a single image using the trained cat vs dog CNN."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image

from models.cnn_model import CatDogCNN
from utils.dataset import build_transforms
from utils.train_utils import get_device


def parse_args() -> argparse.Namespace:
    """Read command-line arguments for single-image inference."""
    parser = argparse.ArgumentParser(description="Predict whether one image is a cat or a dog.")
    parser.add_argument(
        "--image",
        required=True,
        help="Path to the image you want to classify.",
    )
    parser.add_argument(
        "--checkpoint",
        default="cnn_project/models/cat_dog_cnn_best.pth",
        help="Path to the trained model weights.",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=128,
        help="Image size used during training. Keep this consistent with train.py.",
    )
    return parser.parse_args()


def load_image(image_path: Path, image_size: int) -> torch.Tensor:
    """
    Load and preprocess one image.

    Why add an extra dimension with unsqueeze(0)?
    - The model expects a batch of images
    - One image must therefore become shape [1, 3, H, W]
    - The first dimension is the batch dimension
    """
    _, eval_transform = build_transforms(image_size=image_size)

    with Image.open(image_path) as image:
        image = image.convert("RGB")

    tensor = eval_transform(image)
    tensor = tensor.unsqueeze(0)
    return tensor


def main() -> None:
    args = parse_args()

    image_path = Path(args.image)
    checkpoint_path = Path(args.checkpoint)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}. Train the model first with train.py."
        )

    device = get_device()
    print(f"Running inference on device: {device}")

    # We disable shape printing here because inference should be clean and focused.
    model = CatDogCNN(debug_shapes=False).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    image_tensor = load_image(image_path=image_path, image_size=args.image_size).to(device)
    print(f"Input tensor shape for one image: {tuple(image_tensor.shape)}")

    with torch.no_grad():
        logits = model(image_tensor)

        # Sigmoid converts the raw logit into a probability between 0 and 1.
        # Here we interpret the output as the probability of the image being a dog.
        dog_probability = torch.sigmoid(logits).item()
        predicted_label = "Dog" if dog_probability >= 0.5 else "Cat"
        cat_probability = 1.0 - dog_probability

    print(f"Image: {image_path}")
    print(f"Predicted class: {predicted_label}")
    print(f"Cat probability: {cat_probability:.4f}")
    print(f"Dog probability: {dog_probability:.4f}")


if __name__ == "__main__":
    main()
