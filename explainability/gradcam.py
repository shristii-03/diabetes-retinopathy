# explainability/gradcam.py
# ─────────────────────────────────────────────────────────────────────────────
# RetinaScan AI — Grad-CAM Explainability
# Visualises which retinal regions the CNN focuses on for its prediction
# Syllabus coverage: CNN internals, Explainable AI
# ─────────────────────────────────────────────────────────────────────────────

import os
import sys
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from models.architectures import get_model, ResNetWithAttention, NUM_CLASSES
from data.preprocessing import get_val_transforms, GRADE_LABELS

DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
RESULT_DIR = "results/gradcam"
os.makedirs(RESULT_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# Grad-CAM Implementation (from scratch)
# ══════════════════════════════════════════════════════════════════════════════
class GradCAM:
    """
    Gradient-weighted Class Activation Mapping (Grad-CAM).
    Selvaraju et al., ICCV 2017

    How it works:
    1. Forward pass — compute class scores
    2. Backward pass — compute gradients of target class score
       w.r.t. feature maps of the target conv layer
    3. Global-average-pool the gradients → importance weights (α_k)
    4. Weighted sum of feature maps → heatmap
    5. ReLU + resize to input resolution

    Why it's useful for medical AI:
    • Verifies the model focuses on actual lesions (clinically relevant)
    • Builds trust with healthcare professionals
    • Detects model shortcuts / spurious correlations
    """
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model        = model
        self.target_layer = target_layer
        self.gradients    = None
        self.activations  = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(self, input_tensor: torch.Tensor,
                 target_class: int = None) -> np.ndarray:
        """
        Generate Grad-CAM heatmap for a single image.

        Args:
            input_tensor: (1, 3, H, W) normalised image tensor
            target_class: class index to explain (None = argmax)

        Returns:
            heatmap: (H, W) numpy array, values in [0, 1]
        """
        self.model.eval()
        input_tensor = input_tensor.to(DEVICE).requires_grad_(True)

        # Forward pass
        output = self.model(input_tensor)

        if target_class is None:
            target_class = output.argmax(dim=1).item()

        # Backward pass for target class
        self.model.zero_grad()
        score = output[0, target_class]
        score.backward()

        # Global average pooling of gradients
        weights = self.gradients.mean(dim=[2, 3], keepdim=True)  # (1, C, 1, 1)

        # Weighted combination of feature maps
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)                                          # ReLU

        # Normalise to [0, 1]
        cam = cam.squeeze().cpu().numpy()
        cam = cv2.resize(cam, (input_tensor.shape[3], input_tensor.shape[2]))
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()

        return cam, target_class

    def __del__(self):
        pass


# ══════════════════════════════════════════════════════════════════════════════
# Overlay Heatmap on Image
# ══════════════════════════════════════════════════════════════════════════════
def overlay_heatmap(image: np.ndarray, heatmap: np.ndarray,
                    alpha: float = 0.45,
                    colormap: int = cv2.COLORMAP_JET) -> np.ndarray:
    """
    Superimpose Grad-CAM heatmap on original retinal image.
    Red regions = high importance for prediction.
    """
    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, colormap)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    if image.max() <= 1.0:
        image = (image * 255).astype(np.uint8)

    overlay = cv2.addWeighted(image, 1 - alpha, heatmap_color, alpha, 0)
    return overlay


# ══════════════════════════════════════════════════════════════════════════════
# Visualise Single Prediction with Grad-CAM
# ══════════════════════════════════════════════════════════════════════════════
def visualize_gradcam(model, image_path: str, true_label: int = None,
                       save_name: str = "gradcam.png"):
    """
    Full Grad-CAM pipeline for a single retinal image:
    Original → Heatmap → Overlay + prediction label
    """
    # Load and preprocess
    raw_image = cv2.imread(image_path)
    raw_image = cv2.cvtColor(raw_image, cv2.COLOR_BGR2RGB)
    raw_resized = cv2.resize(raw_image, (224, 224))

    transform   = get_val_transforms()
    img_tensor  = transform(image=raw_resized)["image"].unsqueeze(0)

    # Get Grad-CAM target layer (layer4 of ResNet)
    if isinstance(model, ResNetWithAttention):
        target_layer = model.layer4[-1].conv3
    else:
        # For other models, use last conv layer
        conv_layers = [m for m in model.modules()
                       if isinstance(m, torch.nn.Conv2d)]
        target_layer = conv_layers[-1]

    gradcam = GradCAM(model, target_layer)
    heatmap, pred_class = gradcam.generate(img_tensor)
    overlay = overlay_heatmap(raw_resized, heatmap)

    # Confidence scores
    model.eval()
    with torch.no_grad():
        logits = model(img_tensor.to(DEVICE))
        probs  = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

    # Plot
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    axes[0].imshow(raw_resized)
    axes[0].set_title("Original Retinal Image", fontsize=11)
    axes[0].axis("off")

    axes[1].imshow(heatmap, cmap="jet")
    axes[1].set_title("Grad-CAM Heatmap", fontsize=11)
    axes[1].axis("off")

    axes[2].imshow(overlay)
    pred_label  = GRADE_LABELS[pred_class]
    true_str    = f"\nTrue: {GRADE_LABELS[true_label]}" if true_label is not None else ""
    axes[2].set_title(f"Overlay\nPred: {pred_label}{true_str}", fontsize=11)
    axes[2].axis("off")

    # Confidence bar chart
    colors = ["#4CAF50" if i == pred_class else "#90CAF9" for i in range(NUM_CLASSES)]
    axes[3].barh(list(GRADE_LABELS.values()), probs, color=colors, edgecolor="black")
    axes[3].set_xlim(0, 1)
    axes[3].set_title("Confidence Scores", fontsize=11)
    axes[3].set_xlabel("Probability")
    for i, (prob, label) in enumerate(zip(probs, GRADE_LABELS.values())):
        axes[3].text(prob + 0.01, i, f"{prob:.2%}", va="center", fontsize=9)

    plt.suptitle(f"RetinaScan AI — Explainable Prediction ({pred_label})",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()

    save_path = os.path.join(RESULT_DIR, save_name)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Grad-CAM saved → {save_path}")

    return pred_class, probs, heatmap, overlay


# ══════════════════════════════════════════════════════════════════════════════
# Batch Grad-CAM: one example per DR grade
# ══════════════════════════════════════════════════════════════════════════════
def visualize_gradcam_grid(model, image_paths_by_grade: dict,
                            save_path: str = "results/gradcam_grid.png"):
    """
    Create a grid showing Grad-CAM for one sample from each DR grade.
    image_paths_by_grade = {0: path, 1: path, ..., 4: path}
    """
    fig, axes = plt.subplots(5, 3, figsize=(12, 20))
    col_titles = ["Original", "Grad-CAM Heatmap", "Overlay"]

    if isinstance(model, ResNetWithAttention):
        target_layer = model.layer4[-1].conv3
    else:
        conv_layers  = [m for m in model.modules()
                        if isinstance(m, torch.nn.Conv2d)]
        target_layer = conv_layers[-1]
    gradcam = GradCAM(model, target_layer)
    transform = get_val_transforms()

    for grade, img_path in image_paths_by_grade.items():
        raw = cv2.imread(img_path)
        if raw is None:
            continue
        raw = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
        raw = cv2.resize(raw, (224, 224))

        img_t   = transform(image=raw)["image"].unsqueeze(0)
        heatmap, pred = gradcam.generate(img_t)
        overlay = overlay_heatmap(raw, heatmap)

        axes[grade, 0].imshow(raw)
        axes[grade, 0].set_ylabel(GRADE_LABELS[grade], fontsize=10,
                                   rotation=0, labelpad=80)
        axes[grade, 1].imshow(heatmap, cmap="jet")
        axes[grade, 2].imshow(overlay)

        for ax in axes[grade]:
            ax.axis("off")

    for ax, title in zip(axes[0], col_titles):
        ax.set_title(title, fontsize=12, fontweight="bold")

    plt.suptitle("Grad-CAM Across DR Severity Grades", fontsize=14,
                 fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Grad-CAM grid saved → {save_path}")


# ══════════════════════════════════════════════════════════════════════════════
# Fast single-image inference + Grad-CAM (used by Streamlit app)
# ══════════════════════════════════════════════════════════════════════════════
def predict_with_gradcam(model, image_array: np.ndarray):
    """
    Given a numpy image (H,W,3 uint8), returns:
      - pred_class (int)
      - probs (np.array of 5 probabilities)
      - overlay (np.array H×W×3 with heatmap superimposed)
    Used directly by the Streamlit web app.
    """
    raw = cv2.resize(image_array, (224, 224))

    transform  = get_val_transforms()
    img_tensor = transform(image=raw)["image"].unsqueeze(0)

    if isinstance(model, ResNetWithAttention):
        target_layer = model.layer4[-1].conv3
    else:
        conv_layers  = [m for m in model.modules()
                        if isinstance(m, torch.nn.Conv2d)]
        target_layer = conv_layers[-1]

    gradcam = GradCAM(model, target_layer)
    heatmap, pred_class = gradcam.generate(img_tensor)
    overlay = overlay_heatmap(raw, heatmap)

    model.eval()
    with torch.no_grad():
        logits = model(img_tensor.to(DEVICE))
        probs  = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

    return pred_class, probs, overlay, heatmap


# ── Quick sanity check ────────────────────────────────────────────────────────
if __name__ == "__main__":
    model = get_model("resnet_attention", pretrained=False).to(DEVICE)
    dummy = torch.randn(1, 3, 224, 224).to(DEVICE)

    if isinstance(model, ResNetWithAttention):
        target_layer = model.layer4[-1].conv3
    gradcam = GradCAM(model, target_layer)
    heatmap, cls = gradcam.generate(dummy.cpu())
    print(f"Heatmap shape: {heatmap.shape}")
    print(f"Predicted class: {cls}")
    print("Grad-CAM ready ✓")
