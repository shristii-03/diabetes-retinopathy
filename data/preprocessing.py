# data/preprocessing.py
# ─────────────────────────────────────────────────────────────────────────────
# RetinaScan AI — Data Preprocessing & Augmentation Pipeline
# ─────────────────────────────────────────────────────────────────────────────

import os
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split
import torch

# Albumentations may not be available in some environments.
# Use torchvision.transforms fallback when missing.
try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    HAS_ALBUMENTATIONS = True
except ImportError:
    A = None
    ToTensorV2 = None
    HAS_ALBUMENTATIONS = False
    print("[WARNING] albumentations not found; using torchvision transforms fallback.")

# ── Constants ────────────────────────────────────────────────────────────────
IMAGE_SIZE   = 224
BATCH_SIZE   = 32
NUM_CLASSES  = 5          # DR severity grades 0-4
NUM_WORKERS  = 4

# DR grade labels for display
GRADE_LABELS = {
    0: "No DR",
    1: "Mild DR",
    2: "Moderate DR",
    3: "Severe DR",
    4: "Proliferative DR"
}

# ── Image Quality Filter ──────────────────────────────────────────────────────
def is_good_quality(image_path: str, blur_threshold: float = 100.0) -> bool:
    """
    Reject blurry or very dark retinal images before training.
    Uses Laplacian variance as a blur metric.
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return False
    # Blur check
    laplacian_var = cv2.Laplacian(img, cv2.CV_64F).var()
    # Brightness check
    mean_brightness = img.mean()
    return laplacian_var > blur_threshold and mean_brightness > 20


# ── Ben Graham Preprocessing ─────────────────────────────────────────────────
def ben_graham_preprocess(image: np.ndarray, sigmaX: int = 10) -> np.ndarray:
    """
    Ben Graham's famous retinal preprocessing:
    Removes large-scale illumination variation and sharpens features.
    Used by top Kaggle DR competition solutions.
    """
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.addWeighted(
        image, 4,
        cv2.GaussianBlur(image, (0, 0), sigmaX), -4,
        128
    )
    return image


# ── Augmentation Pipelines ─────────────────────────────────────────────────
def get_train_transforms():
    if HAS_ALBUMENTATIONS:
        return A.Compose([
            A.Resize(IMAGE_SIZE, IMAGE_SIZE),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1,
                               rotate_limit=30, p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.2,
                                       contrast_limit=0.2, p=0.5),
            A.HueSaturationValue(hue_shift_limit=10,
                                 sat_shift_limit=20,
                                 val_shift_limit=10, p=0.3),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.2),
            A.Normalize(mean=(0.485, 0.456, 0.406),
                        std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])

    return _wrap_torchvision_transform(transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(30),
        transforms.ColorJitter(brightness=0.2, contrast=0.2,
                               saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406),
                             std=(0.229, 0.224, 0.225)),
    ]))


def _wrap_torchvision_transform(transform):
    """Wrap torchvision transform to accept albumentations-style call signature."""
    def wrapped(image=None, **kwargs):
        if image is None:
            raise ValueError("Expected image parameter for transform")
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        out = transform(image)
        return {"image": out}
    return wrapped


def get_val_transforms():
    if HAS_ALBUMENTATIONS:
        return A.Compose([
            A.Resize(IMAGE_SIZE, IMAGE_SIZE),
            A.Normalize(mean=(0.485, 0.456, 0.406),
                        std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])

    return _wrap_torchvision_transform(transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406),
                             std=(0.229, 0.224, 0.225)),
    ]))


# ── Dataset Class ─────────────────────────────────────────────────────────────
class DRDataset(Dataset):
    """
    Diabetic Retinopathy Dataset.
    Expects a CSV with columns: [image_path, label]
    label: 0-4 (DR severity grade)
    """
    def __init__(self, df: pd.DataFrame, transform=None,
                 apply_ben_graham: bool = True):
        self.df             = df.reset_index(drop=True)
        self.transform      = transform
        self.apply_ben_graham = apply_ben_graham

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row        = self.df.iloc[idx]
        image_path = row["image_path"]
        label      = int(row["label"])

        # Load image
        image = cv2.imread(image_path)
        if image is None:
            # Return a blank image if file is missing (safety fallback)
            image = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
        else:
            if self.apply_ben_graham:
                image = ben_graham_preprocess(image)
            else:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.transform:
            augmented = self.transform(image=image)
            image     = augmented["image"]

        return image, label


# ── Class Weight Computation (handles imbalance) ──────────────────────────────
def compute_class_weights(df: pd.DataFrame) -> torch.Tensor:
    """
    Compute inverse-frequency class weights for weighted CrossEntropyLoss.
    EyePACS is heavily imbalanced — most samples are grade 0.
    """
    counts  = df["label"].value_counts().sort_index()
    total   = len(df)
    weights = total / (NUM_CLASSES * counts)
    return torch.tensor(weights.values, dtype=torch.float32)


# ── DataLoader Factory ────────────────────────────────────────────────────────
def get_dataloaders(data_dir: str, csv_path: str = None,
                    batch_size: int = BATCH_SIZE):
    """
    Build train / val / test DataLoaders.

    If csv_path is provided, reads image_path and label from CSV.
    Otherwise, expects ImageFolder structure:
        data_dir/
            train/0/ train/1/ ... train/4/
            val/0/   val/1/   ... val/4/
            test/0/  test/1/  ... test/4/
    """
    if csv_path:
        df = pd.read_csv(csv_path)
        # Filter low quality images
        df = df[df["image_path"].apply(is_good_quality)].reset_index(drop=True)

        train_df, temp_df = train_test_split(df, test_size=0.30,
                                             stratify=df["label"],
                                             random_state=42)
        val_df, test_df   = train_test_split(temp_df, test_size=0.50,
                                             stratify=temp_df["label"],
                                             random_state=42)
    else:
        # Build from folder structure
        def folder_to_df(split):
            records = []
            split_dir = os.path.join(data_dir, split)
            for grade in range(NUM_CLASSES):
                grade_dir = os.path.join(split_dir, str(grade))
                if not os.path.exists(grade_dir):
                    continue
                for fname in os.listdir(grade_dir):
                    if fname.lower().endswith((".png", ".jpg", ".jpeg")):
                        records.append({
                            "image_path": os.path.join(grade_dir, fname),
                            "label": grade
                        })
            return pd.DataFrame(records)

        train_df = folder_to_df("train")
        val_df   = folder_to_df("val")
        test_df  = folder_to_df("test")

    class_weights = compute_class_weights(train_df)

    train_ds = DRDataset(train_df, transform=get_train_transforms())
    val_ds   = DRDataset(val_df,   transform=get_val_transforms())
    test_ds  = DRDataset(test_df,  transform=get_val_transforms())

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True,  num_workers=NUM_WORKERS,
                              pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size,
                              shuffle=False, num_workers=NUM_WORKERS,
                              pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size,
                              shuffle=False, num_workers=NUM_WORKERS,
                              pin_memory=True)

    print(f"Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")
    print(f"Class weights: {class_weights}")

    return train_loader, val_loader, test_loader, class_weights


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Smoke test with dummy data
    dummy_df = pd.DataFrame({
        "image_path": ["dummy.jpg"] * 10,
        "label": [0, 1, 2, 3, 4, 0, 1, 2, 3, 4]
    })
    weights = compute_class_weights(dummy_df)
    print("Class weights computed:", weights)
    print("Transforms ready ✓")
