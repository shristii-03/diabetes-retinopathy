import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from models.autoencoder import DenoisingAutoencoder, train_autoencoder, plot_autoencoder_loss
from data.preprocessing import get_dataloaders

import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

if __name__ == "__main__":
    print(f"Device: {DEVICE}")

    # Update path to your dataset if needed
    data_dir = "data/eyepacs"
    train_loader, val_loader, _, _ = get_dataloaders(data_dir, batch_size=32)

    model = DenoisingAutoencoder()

    train_losses, val_losses = train_autoencoder(
        model,
        train_loader,
        val_loader,
        epochs=30,
        lr=1e-3,
        device=DEVICE,
        save_path="checkpoints/autoencoder.pth"
    )

    plot_autoencoder_loss(train_losses, val_losses,
                           save_path="results/autoencoder_loss.png")

    print("✓ Autoencoder training complete!")
