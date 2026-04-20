"""Train a CNN from scratch for cat vs dog classification."""

from __future__ import annotations

import json
import os
from pathlib import Path

import mlflow
import torch
from dotenv import load_dotenv
from torch import nn, optim

from models.cnn_model import CatDogCNN
from utils.dataset import DATASET_ROOT, create_dataloaders
from utils.train_utils import evaluate_model, get_device, plot_history, run_training_epoch, save_model

load_dotenv()


def configure_mlflow() -> str | None:
    """Configure MLflow from environment variables."""
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
    experiment_name = os.environ.get("MLFLOW_EXPERIMENT_NAME", "cat_dog_cnn").strip()
    run_name = os.environ.get("MLFLOW_RUN_NAME", "").strip() or None

    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

    mlflow.set_experiment(experiment_name)
    return run_name


def main() -> None:
    # Hyperparameters are settings chosen before training starts.
    # These are not learned by the model; we choose them based on experience and experiments.
    batch_size = 32
    learning_rate = 1e-3
    num_epochs = 5
    image_size = 128
    train_ratio = 0.70
    val_ratio = 0.15
    test_ratio = 0.15
    num_workers = 0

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

    run_name = configure_mlflow()

    train_loader, val_loader, test_loader, info = create_dataloaders(
        batch_size=batch_size,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        image_size=image_size,
        num_workers=num_workers,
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
    best_model_path = Path("models/cat_dog_cnn_best.pth")
    training_curve_path = Path("data/training_curve.png")
    confusion_matrix_path = Path("data/test_confusion_matrix.json")

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(
            {
                "dataset_root": str(DATASET_ROOT),
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "num_epochs": num_epochs,
                "image_size": image_size,
                "train_ratio": train_ratio,
                "val_ratio": val_ratio,
                "test_ratio": test_ratio,
                "num_workers": num_workers,
                "device": str(device),
                "optimizer": "Adam",
                "loss_function": "BCEWithLogitsLoss",
            }
        )
        mlflow.log_params(
            {
                "class_names": ",".join(info.classes),
                "total_images": info.total_images,
                "train_images": info.train_size,
                "val_images": info.val_size,
                "test_images": info.test_size,
            }
        )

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

            mlflow.log_metric("train_loss", train_loss, step=epoch)
            mlflow.log_metric("val_loss", val_metrics["loss"], step=epoch)
            mlflow.log_metric("val_accuracy", val_metrics["accuracy"], step=epoch)
            mlflow.log_metric("val_precision", val_metrics["precision"], step=epoch)
            mlflow.log_metric("val_recall", val_metrics["recall"], step=epoch)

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
                mlflow.log_metric("best_val_loss", best_val_loss, step=epoch)

        plot_history(history, output_path=training_curve_path)

        print("\nLoading best saved model before final test evaluation.")
        model.load_state_dict(torch.load(best_model_path, map_location=device))
        model.debug_shapes = False
        test_metrics = evaluate_model(model=model, dataloader=test_loader, criterion=criterion, device=device)

        mlflow.log_metric("test_loss", test_metrics["loss"])
        mlflow.log_metric("test_accuracy", test_metrics["accuracy"])
        mlflow.log_metric("test_precision", test_metrics["precision"])
        mlflow.log_metric("test_recall", test_metrics["recall"])

        # Log a proper MLflow model so it can be registered from runs:/<run_id>/model.
        model.debug_shapes = False
        mlflow.pytorch.log_model(model, artifact_path="model")

        confusion_matrix_path.parent.mkdir(parents=True, exist_ok=True)
        confusion_matrix_path.write_text(
            json.dumps({"confusion_matrix": test_metrics["confusion_matrix"]}, indent=2),
            encoding="utf-8",
        )

        if best_model_path.exists():
            mlflow.log_artifact(str(best_model_path))
        if training_curve_path.exists():
            mlflow.log_artifact(str(training_curve_path))
        if confusion_matrix_path.exists():
            mlflow.log_artifact(str(confusion_matrix_path))

        print("\nFinal test metrics")
        print(f"Test loss: {test_metrics['loss']:.4f}")
        print(f"Test accuracy: {test_metrics['accuracy']:.4f}")
        print(f"Test precision: {test_metrics['precision']:.4f}")
        print(f"Test recall: {test_metrics['recall']:.4f}")
        print(f"Confusion matrix: {test_metrics['confusion_matrix']}")
        print(f"\nMLflow run id: {run.info.run_id}")


if __name__ == "__main__":
    main()
