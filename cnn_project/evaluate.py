"""Load a trained CNN checkpoint and evaluate it on the test set."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from models.cnn_model import CatDogCNN
from utils.dataset import DATASET_ROOT, create_dataloaders
from utils.train_utils import evaluate_model, get_device, show_example_predictions


def main() -> None:
    print("Evaluating model with dataset from:")
    print(DATASET_ROOT)

    _, _, test_loader, info = create_dataloaders(batch_size=32, image_size=128)

    device = get_device()
    print(f"Evaluation device: {device}")

    model = CatDogCNN(debug_shapes=False).to(device)
    checkpoint_path = Path("cnn_project/models/cat_dog_cnn_best.pth")

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}. "
            "Run train.py first so there are trained weights to evaluate."
        )

    model.load_state_dict(torch.load(checkpoint_path, map_location=device))

    criterion = nn.BCEWithLogitsLoss()
    metrics = evaluate_model(model=model, dataloader=test_loader, criterion=criterion, device=device)

    print("\nTest set results")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"Confusion matrix: {metrics['confusion_matrix']}")

    print("\nExample predictions")
    show_example_predictions(
        model=model,
        dataloader=test_loader,
        class_names=info.classes,
        device=device,
        max_examples=5,
    )


if __name__ == "__main__":
    main()
