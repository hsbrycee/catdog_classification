"""Train a CNN from scratch for cat vs dog classification."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn, optim

from models.cnn_model import CatDogCNN
from utils.dataset import DATASET_ROOT, create_dataloaders
from utils.train_utils import evaluate_model, get_device, plot_history, run_training_epoch, save_model


def main() -> None:
    # Hyperparameters are settings chosen before training starts.
    # These are not learned by the model; we choose them based on experience and experiments.
    batch_size = 32
    learning_rate = 1e-3
    num_epochs = 5
    image_size = 128

    # Learning rate explanation:
    # - Too high: training may become unstable and overshoot good solutions
    # - Too low: training may be painfully slow
    # - 1e-3 is a standard Adam starting point for beginner CNN projects

    # Epoch explanation:
    # - One epoch = one full pass through the training dataset
    # - Multiple epochs let the model gradually improve
    # - We start with 5 epochs for a quick beginner-friendly run

    print("Using dataset from:")
    print(DATASET_ROOT)

    train_loader, val_loader, test_loader, info = create_dataloaders(
        batch_size=batch_size,
        image_size=image_size,
    )

    print("\nDataset summary")
    print(f"Classes: {info.classes}")
    print(f"Class mapping: {info.class_to_idx}")
    print(f"Total valid images: {info.total_images}")
    print(f"Train images: {info.train_size}")
    print(f"Validation images: {info.val_size}")
    print(f"Test images: {info.test_size}")

    device = get_device()
    print(f"\nTraining on device: {device}")

    model = CatDogCNN(debug_shapes=True).to(device)

    # BCEWithLogitsLoss is the correct choice here because:
    # - This is binary classification
    # - The model outputs one raw logit per image
    # - The loss applies Sigmoid internally in a numerically stable way
    criterion = nn.BCEWithLogitsLoss()

    # Adam optimizer explanation:
    # - Adam adapts learning rates for different parameters automatically
    # - It usually converges faster than plain SGD on beginner projects
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    history = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    best_model_path = Path("cnn_project/models/cat_dog_cnn_best.pth")

    for epoch in range(1, num_epochs + 1):
        print(f"\n{'=' * 60}")
        print(f"Starting epoch {epoch}/{num_epochs}")
        print(f"{'=' * 60}")

        train_loss = run_training_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch_index=epoch,
            total_epochs=num_epochs,
        )

        # Disable shape printing during validation so logs stay readable.
        model.debug_shapes = False
        val_metrics = evaluate_model(model=model, dataloader=val_loader, criterion=criterion, device=device)
        model.debug_shapes = True

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_metrics["loss"])

        print(f"Epoch {epoch} completed")
        print(f"Average train loss: {train_loss:.4f}")
        print(f"Validation loss: {val_metrics['loss']:.4f}")
        print(f"Validation accuracy: {val_metrics['accuracy']:.4f}")
        print(f"Validation precision: {val_metrics['precision']:.4f}")
        print(f"Validation recall: {val_metrics['recall']:.4f}")

        # Overfitting explanation:
        # - If training loss keeps going down but validation loss goes up,
        #   the model may be memorizing the training data instead of learning
        #   patterns that generalize to new images.
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            save_model(model, best_model_path)

    plot_history(history, output_path=Path("cnn_project/data/training_curve.png"))

    print("\nLoading best saved model before final test evaluation.")
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    model.debug_shapes = False
    test_metrics = evaluate_model(model=model, dataloader=test_loader, criterion=criterion, device=device)

    print("\nFinal test metrics")
    print(f"Test loss: {test_metrics['loss']:.4f}")
    print(f"Test accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Test precision: {test_metrics['precision']:.4f}")
    print(f"Test recall: {test_metrics['recall']:.4f}")
    print(f"Confusion matrix: {test_metrics['confusion_matrix']}")


if __name__ == "__main__":
    main()
