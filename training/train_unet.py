import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from models.unet import UNet, SegmentationDataset, train_unet
from torch.utils.data import DataLoader
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

if __name__ == "__main__":
    print(f"Device: {DEVICE}")

    # Adjust these paths if needed
    train_img_dir = "data/idrid/images/train"
    train_mask_dir = "data/idrid/masks/train"
    val_img_dir = "data/idrid/images/val"
    val_mask_dir = "data/idrid/masks/val"

    train_ds = SegmentationDataset(train_img_dir, train_mask_dir, augment=True)
    val_ds   = SegmentationDataset(val_img_dir, val_mask_dir, augment=False)

    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=4, shuffle=False, num_workers=4, pin_memory=True)

    model = UNet(in_channels=3, num_classes=1)

    train_unet(model, train_loader, val_loader,
               epochs=50, lr=1e-4, device=DEVICE,
               save_path="checkpoints/unet.pth")

    print("✓ U-Net training complete!")
