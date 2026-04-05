# models/unet.py
# ─────────────────────────────────────────────────────────────────────────────
# RetinaScan AI — U-Net for Retinal Lesion Segmentation
# Syllabus coverage: Encoder-Decoder models, Semantic Segmentation
# Dataset: IDRiD (Indian Diabetic Retinopathy Image Dataset) or DRIVE
# ─────────────────────────────────────────────────────────────────────────────

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import cv2
import os

try:
    from tqdm import tqdm
except ImportError:
    # tqdm is optional (progress bar only). fallback to no-op iterator.
    tqdm = lambda iterable, *args, **kwargs: iterable

import matplotlib.pyplot as plt


# ══════════════════════════════════════════════════════════════════════════════
# Building Blocks
# ══════════════════════════════════════════════════════════════════════════════
class DoubleConv(nn.Module):
    """Two consecutive Conv2d → BatchNorm → ReLU blocks."""
    def __init__(self, in_ch, out_ch, mid_ch=None):
        super().__init__()
        if mid_ch is None:
            mid_ch = out_ch
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Down(nn.Module):
    """MaxPool → DoubleConv (encoder step)."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.pool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_ch, out_ch)
        )

    def forward(self, x):
        return self.pool_conv(x)


class Up(nn.Module):
    """
    Upsample → concatenate skip connection → DoubleConv (decoder step).
    This skip connection is the key innovation of U-Net.
    """
    def __init__(self, in_ch, out_ch, bilinear=True):
        super().__init__()
        if bilinear:
            self.up   = nn.Upsample(scale_factor=2, mode="bilinear",
                                    align_corners=True)
            self.conv = DoubleConv(in_ch, out_ch, in_ch // 2)
        else:
            self.up   = nn.ConvTranspose2d(in_ch, in_ch // 2, 2, stride=2)
            self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # Handle size mismatch (padding)
        diffY = x2.size(2) - x1.size(2)
        diffX = x2.size(3) - x1.size(3)
        x1    = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                           diffY // 2, diffY - diffY // 2])
        x     = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, x):
        return self.conv(x)


# ══════════════════════════════════════════════════════════════════════════════
# U-Net
# ══════════════════════════════════════════════════════════════════════════════
class UNet(nn.Module):
    """
    U-Net: Convolutional Networks for Biomedical Image Segmentation
    Ronneberger et al., MICCAI 2015

    Architecture:
        Encoder (contracting path):  3→64→128→256→512→1024
        Bottleneck:                  1024
        Decoder (expanding path):   1024→512→256→128→64→num_classes

    The symmetric skip connections (encoder → decoder) allow precise
    localisation while retaining contextual information.

    Input:  (B, 3, H, W)  retinal fundus image
    Output: (B, num_classes, H, W)  per-pixel class probabilities
    """
    def __init__(self, in_channels: int = 3,
                 num_classes: int = 1,        # 1 for binary lesion mask
                 base_features: int = 64,
                 bilinear: bool = True):
        super().__init__()
        f = base_features   # shorthand

        # Encoder
        self.inc   = DoubleConv(in_channels, f)          # 3→64
        self.down1 = Down(f,      f * 2)                  # 64→128
        self.down2 = Down(f * 2,  f * 4)                  # 128→256
        self.down3 = Down(f * 4,  f * 8)                  # 256→512
        factor     = 2 if bilinear else 1
        self.down4 = Down(f * 8,  f * 16 // factor)       # 512→1024 (or 512)

        # Decoder (with skip connections)
        self.up1   = Up(f * 16, f * 8  // factor, bilinear)
        self.up2   = Up(f * 8,  f * 4  // factor, bilinear)
        self.up3   = Up(f * 4,  f * 2  // factor, bilinear)
        self.up4   = Up(f * 2,  f,                bilinear)

        # Output
        self.outc  = OutConv(f, num_classes)

    def forward(self, x):
        # Encoder — save skip connections
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # Decoder — use skip connections
        x  = self.up1(x5, x4)
        x  = self.up2(x,  x3)
        x  = self.up3(x,  x2)
        x  = self.up4(x,  x1)

        return self.outc(x)


# ══════════════════════════════════════════════════════════════════════════════
# Loss Functions for Segmentation
# ══════════════════════════════════════════════════════════════════════════════
class DiceLoss(nn.Module):
    """
    Dice Loss — better than BCE for imbalanced segmentation tasks.
    Retinal lesions occupy very small % of image area.
    """
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        pred   = torch.sigmoid(pred)
        pred   = pred.view(-1)
        target = target.view(-1)
        intersection = (pred * target).sum()
        dice = (2.0 * intersection + self.smooth) / \
               (pred.sum() + target.sum() + self.smooth)
        return 1 - dice


class CombinedLoss(nn.Module):
    """BCE + Dice loss combination (commonly used for medical segmentation)."""
    def __init__(self, bce_weight: float = 0.5):
        super().__init__()
        self.bce      = nn.BCEWithLogitsLoss()
        self.dice     = DiceLoss()
        self.bce_w    = bce_weight

    def forward(self, pred, target):
        return self.bce_w * self.bce(pred, target) + \
               (1 - self.bce_w) * self.dice(pred, target)


# ══════════════════════════════════════════════════════════════════════════════
# IoU Metric
# ══════════════════════════════════════════════════════════════════════════════
def compute_iou(pred: torch.Tensor, target: torch.Tensor,
                threshold: float = 0.5) -> float:
    """
    Intersection over Union (IoU) — primary metric for segmentation.
    Higher is better. Target: >0.75.
    """
    pred_bin = (torch.sigmoid(pred) > threshold).float()
    intersection = (pred_bin * target).sum().item()
    union        = (pred_bin + target).clamp(0, 1).sum().item()
    if union == 0:
        return 1.0
    return intersection / union


# ══════════════════════════════════════════════════════════════════════════════
# Segmentation Dataset
# ══════════════════════════════════════════════════════════════════════════════
class SegmentationDataset(Dataset):
    """
    Dataset for retinal lesion segmentation.
    Expects pairs: image → binary mask

    Folder structure:
        seg_data/
            images/  *.jpg
            masks/   *.png  (binary: 0=background, 255=lesion)
    """
    def __init__(self, image_dir: str, mask_dir: str,
                 image_size: int = 512, augment: bool = True):
        self.image_paths = sorted([
            os.path.join(image_dir, f)
            for f in os.listdir(image_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ])
        self.mask_dir   = mask_dir
        self.image_size = image_size
        self.augment    = augment

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path  = self.image_paths[idx]
        mask_name = os.path.splitext(os.path.basename(img_path))[0] + ".png"
        mask_path = os.path.join(self.mask_dir, mask_name)

        # Load
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask  = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        # Resize
        image = cv2.resize(image, (self.image_size, self.image_size))
        mask  = cv2.resize(mask,  (self.image_size, self.image_size),
                           interpolation=cv2.INTER_NEAREST)

        # Augment
        if self.augment:
            if np.random.rand() > 0.5:
                image = cv2.flip(image, 1)
                mask  = cv2.flip(mask, 1)
            if np.random.rand() > 0.5:
                image = cv2.flip(image, 0)
                mask  = cv2.flip(mask, 0)

        # Normalize image
        image = image.astype(np.float32) / 255.0
        image = torch.from_numpy(image).permute(2, 0, 1)

        # Binary mask
        mask  = (mask > 127).astype(np.float32)
        mask  = torch.from_numpy(mask).unsqueeze(0)

        return image, mask


# ══════════════════════════════════════════════════════════════════════════════
# Training Function
# ══════════════════════════════════════════════════════════════════════════════
def train_unet(model: UNet,
               train_loader: DataLoader,
               val_loader: DataLoader,
               epochs: int = 50,
               lr: float = 1e-4,
               device: str = "cuda",
               save_path: str = "checkpoints/unet.pth"):
    model     = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = CombinedLoss(bce_weight=0.5)

    train_losses, val_losses, val_ious = [], [], []
    best_iou = 0.0

    for epoch in range(1, epochs + 1):
        # Train
        model.train()
        running_loss = 0.0
        for images, masks in tqdm(train_loader,
                                   desc=f"Epoch {epoch}/{epochs} [Seg Train]"):
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            preds = model(images)
            loss  = criterion(preds, masks)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        train_loss = running_loss / len(train_loader)

        # Validate
        model.eval()
        val_loss = 0.0
        iou_sum  = 0.0
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(device), masks.to(device)
                preds = model(images)
                val_loss += criterion(preds, masks).item()
                iou_sum  += compute_iou(preds, masks)

        val_loss /= len(val_loader)
        val_iou   = iou_sum / len(val_loader)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_ious.append(val_iou)
        scheduler.step()

        print(f"Epoch {epoch:03d} | Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | IoU: {val_iou:.4f}")

        if val_iou > best_iou:
            best_iou = val_iou
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(model.state_dict(), save_path)
            print(f"  ✓ Best IoU: {best_iou:.4f}")

    return train_losses, val_losses, val_ious


# ══════════════════════════════════════════════════════════════════════════════
# Inference: Segment a single image
# ══════════════════════════════════════════════════════════════════════════════
def segment_image(model: UNet, image: np.ndarray,
                  device: str = "cuda",
                  threshold: float = 0.5) -> np.ndarray:
    """
    Run segmentation on a single retinal image.
    Returns binary mask (H, W) as numpy array.
    """
    model.eval()
    h, w  = image.shape[:2]
    img   = cv2.resize(image, (512, 512)).astype(np.float32) / 255.0
    img_t = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(device)

    with torch.no_grad():
        pred = model(img_t)
        mask = (torch.sigmoid(pred) > threshold).squeeze().cpu().numpy()

    return cv2.resize(mask.astype(np.uint8) * 255, (w, h))


# ══════════════════════════════════════════════════════════════════════════════
# Visualisation
# ══════════════════════════════════════════════════════════════════════════════
def visualize_segmentation(image: np.ndarray, pred_mask: np.ndarray,
                            true_mask: np.ndarray = None,
                            save_path: str = None):
    """Overlay predicted segmentation mask on original image."""
    cols = 3 if true_mask is not None else 2
    fig, axes = plt.subplots(1, cols, figsize=(5 * cols, 5))

    axes[0].imshow(image)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    # Overlay mask on image
    overlay = image.copy()
    overlay[pred_mask > 127] = [255, 0, 0]   # Red for lesions
    blended = cv2.addWeighted(image, 0.7, overlay, 0.3, 0)
    axes[1].imshow(blended)
    axes[1].set_title("Predicted Lesion Mask")
    axes[1].axis("off")

    if true_mask is not None:
        axes[2].imshow(true_mask, cmap="gray")
        axes[2].set_title("Ground Truth Mask")
        axes[2].axis("off")

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


# ── Quick sanity check ────────────────────────────────────────────────────────
if __name__ == "__main__":
    model  = UNet(in_channels=3, num_classes=1)
    dummy  = torch.randn(2, 3, 512, 512)
    output = model(dummy)
    params = sum(p.numel() for p in model.parameters())
    print(f"Input:  {dummy.shape}")
    print(f"Output: {output.shape}")
    print(f"Params: {params:,}")
    print("U-Net built ✓")
