"""Dataset and dataloader helpers for the CNN project."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Iterable

from PIL import Image, UnidentifiedImageError
import torch
from dotenv import load_dotenv
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms

load_dotenv()


def _env_flag(name: str, default: bool = False) -> bool:
    """Interpret common true/false environment variable values."""
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _has_expected_class_dirs(root_dir: Path) -> bool:
    """Check whether the dataset root already contains the Cat and Dog folders."""
    return (root_dir / "Cat").exists() and (root_dir / "Dog").exists()


def _download_dataset_from_gcs(dataset_root: Path) -> Path:
    """
    Download the dataset from Google Cloud Storage into the local dataset root.

    Expected bucket layout:
    - <GCS_DATASET_PREFIX>/Cat/...
    - <GCS_DATASET_PREFIX>/Dog/...
    """
    bucket_name = os.environ.get("GCS_BUCKET_NAME", "catdog_br9ce").strip()
    prefix = os.environ.get("GCS_DATASET_PREFIX", "").strip().strip("/")

    if not bucket_name:
        raise ValueError("GCS_BUCKET_NAME is required when USE_GCS_DATASET is enabled.")

    if _has_expected_class_dirs(dataset_root):
        print(f"Using existing local dataset at: {dataset_root}")
        return dataset_root

    from google.cloud import storage

    client = storage.Client()
    bucket = client.bucket(bucket_name)

    dataset_root.mkdir(parents=True, exist_ok=True)

    prefix_with_slash = f"{prefix}/" if prefix else ""
    downloaded_files = 0

    print(f"Storage client initialized with project: {client.project}")
    print(f"Downloading dataset from gs://{bucket_name}/{prefix_with_slash} to {dataset_root}")

    for blob in bucket.list_blobs(prefix=prefix_with_slash):
        if blob.name.endswith("/"):
            continue

        relative_blob_path = blob.name[len(prefix_with_slash) :] if prefix_with_slash else blob.name
        if not relative_blob_path:
            continue

        destination_path = dataset_root / relative_blob_path
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        blob.download_to_filename(destination_path)
        downloaded_files += 1

    if downloaded_files == 0:
        raise RuntimeError(
            f"No files were downloaded from gs://{bucket_name}/{prefix_with_slash}. "
            "Check GCS_BUCKET_NAME, GCS_DATASET_PREFIX, and your credentials."
        )

    if not _has_expected_class_dirs(dataset_root):
        raise RuntimeError(
            f"Downloaded files into {dataset_root}, but Cat/ and Dog/ folders were not found. "
            "Make sure GCS_DATASET_PREFIX points at the PetImages folder."
        )

    print(f"Downloaded {downloaded_files} dataset files from Google Cloud Storage.")
    return dataset_root


def resolve_dataset_root() -> Path:
    """
    Resolve the dataset location from environment variables.

    Priority:
    1. If USE_GCS_DATASET is true, sync from GCS into DATASET_ROOT.
    2. Otherwise, use DATASET_ROOT directly.
    """
    dataset_root = Path(os.environ.get("DATASET_ROOT", "data/PetImages")).expanduser()

    if _env_flag("USE_GCS_DATASET", default=False):
        return _download_dataset_from_gcs(dataset_root)

    return dataset_root


DATASET_ROOT = resolve_dataset_root()


@dataclass
class DatasetInfo:
    """Small container that explains the dataset split and class mapping."""

    classes: list[str]
    class_to_idx: dict[str, int]
    total_images: int
    train_size: int
    val_size: int
    test_size: int


class CatDogDataset(Dataset):
    """
    Custom dataset so the learning logic is visible.

    We do not rely on ImageFolder alone because this version makes the
    folder scanning explicit and also filters unreadable images, which is
    useful for the Cats vs Dogs dataset because it often contains a few
    corrupted files.
    """

    def __init__(self, root_dir: Path, transform: transforms.Compose | None = None) -> None:
        self.root_dir = Path(root_dir)
        self.transform = transform

        if not self.root_dir.exists():
            raise FileNotFoundError(f"Dataset path does not exist: {self.root_dir}")

        # We force the binary classes to be Cat -> 0 and Dog -> 1.
        # Keeping this mapping explicit helps avoid confusion later.
        self.classes = ["Cat", "Dog"]
        self.class_to_idx = {"Cat": 0, "Dog": 1}

        self.samples: list[tuple[Path, int]] = []
        self._build_index()

    def _is_valid_image(self, image_path: Path) -> bool:
        """
        Try opening the image to avoid training crashes from corrupted files.

        This dataset is known to contain a small number of broken images.
        Filtering them once up front makes training smoother.
        """
        try:
            with Image.open(image_path) as image:
                image.verify()
            return True
        except (UnidentifiedImageError, OSError, ValueError):
            return False

    def _iter_image_files(self, class_dir: Path) -> Iterable[Path]:
        """Yield only common image file types."""
        valid_suffixes = {".jpg", ".jpeg", ".png", ".bmp"}
        for file_path in class_dir.iterdir():
            if file_path.is_file() and file_path.suffix.lower() in valid_suffixes:
                yield file_path

    def _build_index(self) -> None:
        """Scan the Cat and Dog folders and store valid image paths."""
        for class_name in self.classes:
            class_dir = self.root_dir / class_name
            if not class_dir.exists():
                raise FileNotFoundError(f"Expected class folder was not found: {class_dir}")

            label = self.class_to_idx[class_name]

            for image_path in self._iter_image_files(class_dir):
                if self._is_valid_image(image_path):
                    self.samples.append((image_path, label))

        if not self.samples:
            raise RuntimeError(f"No valid images were found in {self.root_dir}")

    def __len__(self) -> int:
        """Return the number of valid images."""
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Return one image and one label.

        Label shape:
        We return a float tensor of shape [1] because BCEWithLogitsLoss expects
        floating targets for binary classification.
        """
        image_path, label = self.samples[index]

        with Image.open(image_path) as image:
            image = image.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        target = torch.tensor([float(label)], dtype=torch.float32)
        return image, target


def build_transforms(image_size: int = 128) -> tuple[transforms.Compose, transforms.Compose]:
    """
    Create transforms for training and evaluation.

    Why resize to 128x128?
    - Large enough to preserve useful visual information
    - Small enough to train quickly on a beginner project

    Why normalize?
    - Normalization helps optimization behave more consistently
    - It makes pixel values easier for the network to learn from
    """
    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            # Small augmentations improve generalization by showing the model
            # slightly different versions of the same class examples.
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(degrees=10),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )

    return train_transform, eval_transform


def create_dataloaders(
    batch_size: int = 32,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    image_size: int = 128,
    num_workers: int = 0,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, DataLoader, DatasetInfo]:
    """
    Build train, validation, and test dataloaders.

    Why batch size 32?
    - It is a common starting point
    - It is usually memory-friendly
    - It gives a reasonable tradeoff between speed and stability

    Why split into train/val/test?
    - Train: learn weights
    - Validation: monitor learning and detect overfitting during training
    - Test: final unbiased evaluation after training is complete
    """
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    train_transform, eval_transform = build_transforms(image_size=image_size)

    # We first index the dataset without transforms so we can split the sample list once.
    base_dataset = CatDogDataset(root_dir=DATASET_ROOT, transform=None)
    total_size = len(base_dataset)

    train_size = int(total_size * train_ratio)
    val_size = int(total_size * val_ratio)
    test_size = total_size - train_size - val_size

    generator = torch.Generator().manual_seed(seed)
    train_subset, val_subset, test_subset = random_split(
        base_dataset,
        lengths=[train_size, val_size, test_size],
        generator=generator,
    )

    # Each split needs its own dataset object so we can apply different transforms.
    train_dataset = CatDogDataset(root_dir=DATASET_ROOT, transform=train_transform)
    val_dataset = CatDogDataset(root_dir=DATASET_ROOT, transform=eval_transform)
    test_dataset = CatDogDataset(root_dir=DATASET_ROOT, transform=eval_transform)

    train_dataset.samples = [base_dataset.samples[index] for index in train_subset.indices]
    val_dataset.samples = [base_dataset.samples[index] for index in val_subset.indices]
    test_dataset.samples = [base_dataset.samples[index] for index in test_subset.indices]

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    info = DatasetInfo(
        classes=base_dataset.classes,
        class_to_idx=base_dataset.class_to_idx,
        total_images=total_size,
        train_size=train_size,
        val_size=val_size,
        test_size=test_size,
    )
    return train_loader, val_loader, test_loader, info
