# models/autoencoder.py
# ─────────────────────────────────────────────────────────────────────────────
# RetinaScan AI — Denoising Autoencoder
# Used as a preprocessing step to clean noisy/poor quality retinal images
# Syllabus coverage: Autoencoders, Encoder-Decoder concept
# ─────────────────────────────────────────────────────────────────────────────

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
import cv2
import os
from tqdm import tqdm
import matplotlib.pyplot as plt


# ── Encoder Block ─────────────────────────────────────────────────────────────
class EncoderBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)          # downsample ×2
        )

    def forward(self, x):
        return self.block(x)


# ── Decoder Block ─────────────────────────────────────────────────────────────
class DecoderBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2),  # upsample ×2
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


# ── Denoising Autoencoder ─────────────────────────────────────────────────────
class DenoisingAutoencoder(nn.Module):
    """
    Convolutional Denoising Autoencoder for retinal image preprocessing.

    Architecture:
        Encoder: 3 → 32 → 64 → 128  (with MaxPool, reducing 224→28)
        Bottleneck: 128 channels, 28×28
        Decoder: 128 → 64 → 32 → 3  (with ConvTranspose, restoring 28→224)

    Input:  (B, 3, 224, 224) noisy retinal image
    Output: (B, 3, 224, 224) clean retinal image
    """
    def __init__(self):
        super().__init__()

        # Encoder
        self.enc1 = EncoderBlock(3,   32)   # 224 → 112
        self.enc2 = EncoderBlock(32,  64)   # 112 → 56
        self.enc3 = EncoderBlock(64, 128)   # 56  → 28

        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )

        # Decoder
        self.dec3 = DecoderBlock(128, 64)   # 28  → 56
        self.dec2 = DecoderBlock(64,  32)   # 56  → 112
        self.dec1 = DecoderBlock(32,  16)   # 112 → 224

        # Output layer — sigmoid to keep pixel values in [0,1]
        self.output_conv = nn.Sequential(
            nn.Conv2d(16, 3, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # Encode
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)

        # Bottleneck
        b = self.bottleneck(e3)

        # Decode
        d3 = self.dec3(b)
        d2 = self.dec2(d3)
        d1 = self.dec1(d2)

        return self.output_conv(d1)

    def encode(self, x):
        """Return bottleneck representation (useful for feature extraction)."""
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        return self.bottleneck(e3)


# ── Noise Injection (for training) ───────────────────────────────────────────
def add_noise(images: torch.Tensor, noise_factor: float = 0.3) -> torch.Tensor:
    """
    Add Gaussian noise to a batch of images.
    Used during training: model learns to map noisy → clean.
    """
    noise  = torch.randn_like(images) * noise_factor
    noisy  = images + noise
    return torch.clamp(noisy, 0.0, 1.0)


# ── Training Function ─────────────────────────────────────────────────────────
def train_autoencoder(model: DenoisingAutoencoder,
                      train_loader: DataLoader,
                      val_loader: DataLoader,
                      epochs: int = 30,
                      lr: float = 1e-3,
                      device: str = "cuda",
                      save_path: str = "checkpoints/autoencoder.pth"):
    """
    Train the denoising autoencoder.
    Loss: MSE between reconstructed clean image and original clean image.
    """
    model     = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5,
                                                      factor=0.5, verbose=True)
    criterion = nn.MSELoss()

    train_losses, val_losses = [], []
    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        # ── Train ──
        model.train()
        running_loss = 0.0
        for images, _ in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [Train]"):
            images = images.to(device)
            noisy  = add_noise(images)

            optimizer.zero_grad()
            outputs = model(noisy)
            loss    = criterion(outputs, images)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)

        train_loss = running_loss / len(train_loader.dataset)

        # ── Validate ──
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, _ in val_loader:
                images = images.to(device)
                noisy  = add_noise(images)
                outputs = model(noisy)
                val_loss += criterion(outputs, images).item() * images.size(0)
        val_loss /= len(val_loader.dataset)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        scheduler.step(val_loss)

        print(f"Epoch {epoch:03d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(model.state_dict(), save_path)
            print(f"  ✓ Saved best model (val_loss={val_loss:.4f})")

    return train_losses, val_losses


# ── Inference: Denoise a single image ────────────────────────────────────────
def denoise_image(model: DenoisingAutoencoder,
                  image: np.ndarray,
                  device: str = "cuda") -> np.ndarray:
    """
    Denoise a single retinal image (numpy H×W×3, uint8).
    Returns denoised numpy image (H×W×3, uint8).
    """
    model.eval()
    h, w = image.shape[:2]

    # Preprocess
    img_resized = cv2.resize(image, (224, 224))
    img_tensor  = torch.from_numpy(img_resized).permute(2, 0, 1).float() / 255.0
    img_tensor  = img_tensor.unsqueeze(0).to(device)

    with torch.no_grad():
        denoised = model(img_tensor)

    # Convert back
    denoised_np = denoised.squeeze(0).permute(1, 2, 0).cpu().numpy()
    denoised_np = (denoised_np * 255).astype(np.uint8)
    return cv2.resize(denoised_np, (w, h))


# ── Plot Training Curves ──────────────────────────────────────────────────────
def plot_autoencoder_loss(train_losses, val_losses,
                          save_path="results/autoencoder_loss.png"):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label="Train Loss", color="royalblue")
    plt.plot(val_losses,   label="Val Loss",   color="tomato")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Denoising Autoencoder — Training Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Loss curve saved → {save_path}")


# ── Quick sanity check ────────────────────────────────────────────────────────
if __name__ == "__main__":
    model  = DenoisingAutoencoder()
    dummy  = torch.randn(2, 3, 224, 224)
    output = model(dummy)
    print(f"Input:  {dummy.shape}")
    print(f"Output: {output.shape}")

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    print("Autoencoder model built ✓")
