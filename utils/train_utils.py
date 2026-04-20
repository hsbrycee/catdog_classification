"""Training and evaluation helpers for the CNN project."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score


def get_device() -> torch.device:
    """
    Enforce CUDA-only execution for this project.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required on this machine, but no CUDA device is available.")
    return torch.device("cuda")


def logits_to_predictions(logits: torch.Tensor) -> torch.Tensor:
    """
    Convert logits into binary predictions.

    Why apply Sigmoid here?
    - During training, BCEWithLogitsLoss already handles the Sigmoid internally
    - During evaluation, we need probabilities in order to threshold them
    - A threshold of 0.5 is a standard starting point for binary classification
    """
    probabilities = torch.sigmoid(logits)
    return (probabilities >= 0.5).float()


def run_training_epoch(model, dataloader, criterion, optimizer, device, epoch_index: int, total_epochs: int) -> float:
    """
    Train for one full pass over the training set.

    Backpropagation summary:
    1. Forward pass computes predictions.
    2. Loss measures how wrong predictions are.
    3. backward() computes gradients for every learnable parameter.
    4. optimizer.step() updates weights to reduce future loss.
    5. optimizer.zero_grad() clears old gradients before the next step.
    """
    model.train()
    running_loss = 0.0

    for batch_index, (images, labels) in enumerate(dataloader, start=1):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        if batch_index % 50 == 0 or batch_index == len(dataloader):
            print(
                f"Epoch [{epoch_index}/{total_epochs}] "
                f"Batch [{batch_index}/{len(dataloader)}] "
                f"Training Loss: {loss.item():.4f}"
            )

    return running_loss / len(dataloader)


@torch.no_grad()
def evaluate_model(model, dataloader, criterion, device) -> dict[str, float | list[list[int]]]:
    """
    Evaluate the model without gradient tracking.

    Metrics explanation:
    - Accuracy: overall fraction of correct predictions
    - Precision: when the model predicts "dog", how often is it correct?
    - Recall: among all real dogs, how many did the model find?
    - Confusion matrix: detailed table of true vs predicted classes
    """
    model.eval()
    running_loss = 0.0
    all_targets: list[int] = []
    all_predictions: list[int] = []

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        loss = criterion(logits, labels)
        running_loss += loss.item()

        predictions = logits_to_predictions(logits)

        all_targets.extend(labels.cpu().numpy().astype(int).flatten().tolist())
        all_predictions.extend(predictions.cpu().numpy().astype(int).flatten().tolist())

    metrics = {
        "loss": running_loss / len(dataloader),
        "accuracy": accuracy_score(all_targets, all_predictions),
        "precision": precision_score(all_targets, all_predictions, zero_division=0),
        "recall": recall_score(all_targets, all_predictions, zero_division=0),
        "confusion_matrix": confusion_matrix(all_targets, all_predictions).tolist(),
    }
    return metrics


def save_model(model, output_path: Path) -> None:
    """Persist trained weights so evaluation can reuse them later."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_path)
    print(f"Saved model weights to: {output_path}")


def plot_history(history: dict[str, list[float]], output_path: Path | None = None) -> None:
    """Plot training and validation loss to visualize learning behavior."""
    plt.figure(figsize=(8, 5))
    plt.plot(history["train_loss"], label="Train Loss")
    plt.plot(history["val_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.tight_layout()

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path)
        print(f"Saved training curve to: {output_path}")

    plt.show()


@torch.no_grad()
def show_example_predictions(model, dataloader, class_names: list[str], device, max_examples: int = 5) -> None:
    """
    Print a few example predictions so learning is more concrete.

    This is useful because metrics alone can feel abstract when you are new.
    """
    model.eval()
    shown = 0

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        predictions = logits_to_predictions(logits)
        probabilities = torch.sigmoid(logits)

        for index in range(images.size(0)):
            true_label_index = int(labels[index].item())
            predicted_label_index = int(predictions[index].item())
            confidence = float(probabilities[index].item())

            print(
                f"Example {shown + 1}: "
                f"True={class_names[true_label_index]}, "
                f"Predicted={class_names[predicted_label_index]}, "
                f"Dog probability={confidence:.4f}"
            )

            shown += 1
            if shown >= max_examples:
                return
