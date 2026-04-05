# training/train_classifier.py
# ─────────────────────────────────────────────────────────────────────────────
# RetinaScan AI — Main Classifier Training Script
# Syllabus coverage: Backpropagation, Adam/SGD/RMSprop, Dropout, BatchNorm
# ─────────────────────────────────────────────────────────────────────────────

import os
import sys
import json
import time
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_auc_score,
    classification_report
)
from torch.cuda.amp import GradScaler, autocast   # mixed precision

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from models.architectures import get_model, NUM_CLASSES
from data.preprocessing import get_dataloaders, GRADE_LABELS

# ── Config ────────────────────────────────────────────────────────────────────
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS     = 40
BATCH_SIZE = 32
LR         = 1e-4

CKPT_DIR   = "checkpoints"
RESULT_DIR = "results"
os.makedirs(CKPT_DIR,   exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

print(f"Device: {DEVICE}")


# ══════════════════════════════════════════════════════════════════════════════
# Training Loop (single epoch)
# ══════════════════════════════════════════════════════════════════════════════
def train_one_epoch(model, loader, optimizer, criterion, scaler, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for images, labels in tqdm(loader, desc="  Train", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast():                      # mixed-precision forward pass
            outputs = model(images)
            loss    = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * images.size(0)
        preds         = outputs.argmax(dim=1)
        correct      += (preds == labels).sum().item()
        total        += labels.size(0)

    return running_loss / total, correct / total


# ══════════════════════════════════════════════════════════════════════════════
# Validation Loop
# ══════════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels, all_probs = [], [], []

    for images, labels in tqdm(loader, desc="  Val  ", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with autocast():
            outputs = model(images)
            loss    = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        probs         = torch.softmax(outputs, dim=1)
        preds         = probs.argmax(dim=1)
        correct      += (preds == labels).sum().item()
        total        += labels.size(0)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    avg_loss = running_loss / total
    acc      = correct / total
    f1       = f1_score(all_labels, all_preds, average="macro", zero_division=0)

    return avg_loss, acc, f1, all_preds, all_labels, np.array(all_probs)


# ══════════════════════════════════════════════════════════════════════════════
# Full Training Pipeline
# ══════════════════════════════════════════════════════════════════════════════
def train_model(model_name: str,
                train_loader, val_loader,
                class_weights: torch.Tensor,
                epochs: int  = EPOCHS,
                lr: float    = LR,
                optimizer_name: str = "adam"):
    """
    Train a single model with given optimizer.
    Returns history dict with losses, accuracies, F1 scores.
    """
    print(f"\n{'='*60}")
    print(f"  Model: {model_name}  |  Optimizer: {optimizer_name}  |  LR: {lr}")
    print(f"{'='*60}")

    model     = get_model(model_name).to(DEVICE)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(DEVICE)    # handles class imbalance
    )
    scaler    = GradScaler()               # for mixed precision

    # ── Optimizer Selection (syllabus: Adam, SGD, RMSprop) ──
    opt_name = optimizer_name.lower()
    if opt_name == "adam":
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    elif opt_name == "sgd":
        optimizer = optim.SGD(model.parameters(), lr=lr,
                              momentum=0.9, weight_decay=1e-4, nesterov=True)
    elif opt_name == "rmsprop":
        optimizer = optim.RMSprop(model.parameters(), lr=lr,
                                  momentum=0.9, weight_decay=1e-4)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")

    # Cosine annealing LR scheduler (warm restarts)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2
    )

    # Early stopping
    patience       = 10
    no_improve     = 0
    best_val_f1    = 0.0
    save_path      = os.path.join(CKPT_DIR, f"{model_name}_{opt_name}.pth")

    history = {
        "train_loss": [], "val_loss": [],
        "train_acc":  [], "val_acc":  [],
        "val_f1":     [], "lr":       []
    }

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, scaler, DEVICE
        )
        val_loss, val_acc, val_f1, _, _, _ = validate(
            model, val_loader, criterion, DEVICE
        )
        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]

        # Log
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)
        history["lr"].append(current_lr)

        elapsed = time.time() - t0
        print(f"Epoch {epoch:03d}/{epochs} | "
              f"Loss {train_loss:.4f}/{val_loss:.4f} | "
              f"Acc {train_acc:.3f}/{val_acc:.3f} | "
              f"F1 {val_f1:.3f} | LR {current_lr:.2e} | {elapsed:.1f}s")

        # Early stopping + checkpoint
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            no_improve  = 0
            torch.save({
                "epoch":       epoch,
                "model_state": model.state_dict(),
                "optimizer":   optimizer.state_dict(),
                "val_f1":      best_val_f1,
            }, save_path)
            print(f"  ✓ Checkpoint saved (F1={best_val_f1:.4f})")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  Early stopping at epoch {epoch}")
                break

    print(f"\nBest Val F1: {best_val_f1:.4f}")
    return model, history, save_path


# ══════════════════════════════════════════════════════════════════════════════
# Final Evaluation on Test Set
# ══════════════════════════════════════════════════════════════════════════════
def evaluate_model(model, test_loader, class_weights,
                   model_name: str = "model"):
    """Full evaluation: accuracy, precision, recall, F1, AUC, confusion matrix."""
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(DEVICE))
    _, acc, f1, preds, labels, probs = validate(
        model, test_loader, criterion, DEVICE
    )

    precision = precision_score(labels, preds, average="macro", zero_division=0)
    recall    = recall_score(labels, preds, average="macro", zero_division=0)

    # One-vs-rest AUC
    try:
        auc = roc_auc_score(labels, probs, multi_class="ovr", average="macro")
    except Exception:
        auc = 0.0

    print(f"\n{'─'*50}")
    print(f" TEST RESULTS — {model_name}")
    print(f"{'─'*50}")
    print(f"  Accuracy : {acc:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall   : {recall:.4f}")
    print(f"  F1-Score : {f1:.4f}")
    print(f"  AUC-ROC  : {auc:.4f}")
    print(f"{'─'*50}")
    print(classification_report(labels, preds,
                                 target_names=list(GRADE_LABELS.values()),
                                 zero_division=0))

    metrics = {"accuracy": acc, "precision": precision,
               "recall": recall, "f1": f1, "auc": auc}
    return metrics, preds, labels, probs


# ══════════════════════════════════════════════════════════════════════════════
# Confusion Matrix Plot
# ══════════════════════════════════════════════════════════════════════════════
def plot_confusion_matrix(labels, preds, model_name: str = "model"):
    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(8, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=list(GRADE_LABELS.values()),
                yticklabels=list(GRADE_LABELS.values()))
    plt.title(f"Confusion Matrix — {model_name}")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    path = os.path.join(RESULT_DIR, f"confusion_matrix_{model_name}.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Confusion matrix saved → {path}")


# ══════════════════════════════════════════════════════════════════════════════
# Training Curve Plot
# ══════════════════════════════════════════════════════════════════════════════
def plot_training_curves(history: dict, model_name: str = "model"):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    axes[0].plot(history["train_loss"], label="Train", color="royalblue")
    axes[0].plot(history["val_loss"],   label="Val",   color="tomato")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(history["train_acc"], label="Train", color="royalblue")
    axes[1].plot(history["val_acc"],   label="Val",   color="tomato")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    axes[2].plot(history["val_f1"],  label="Val F1",  color="green")
    axes[2].plot(history["lr"],      label="LR",       color="purple",
                 linestyle="--")
    axes[2].set_title("F1 Score & Learning Rate")
    axes[2].set_xlabel("Epoch")
    axes[2].legend()

    plt.suptitle(f"Training Curves — {model_name}", fontsize=14)
    plt.tight_layout()
    path = os.path.join(RESULT_DIR, f"curves_{model_name}.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Training curves saved → {path}")


# ══════════════════════════════════════════════════════════════════════════════
# Architecture Comparison Plot
# ══════════════════════════════════════════════════════════════════════════════
def plot_architecture_comparison(results: dict):
    """
    Bar chart comparing LeNet vs AlexNet vs ResNet+Attention.
    results = {model_name: {accuracy, f1, auc, ...}}
    """
    models   = list(results.keys())
    metrics  = ["accuracy", "f1", "auc"]
    colors   = ["#4C72B0", "#55A868", "#C44E52"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, metric, color in zip(axes, metrics, colors):
        values = [results[m].get(metric, 0) for m in models]
        bars   = ax.bar(models, values, color=color, alpha=0.8, edgecolor="black")
        ax.set_ylim(0, 1.05)
        ax.set_title(metric.upper(), fontsize=13)
        ax.set_ylabel("Score")
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.01,
                    f"{val:.3f}", ha="center", fontsize=11)

    plt.suptitle("Architecture Comparison: LeNet vs AlexNet vs ResNet+Attention",
                 fontsize=14)
    plt.tight_layout()
    path = os.path.join(RESULT_DIR, "architecture_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Comparison chart saved → {path}")


# ══════════════════════════════════════════════════════════════════════════════
# Entry Point
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    # ── Step 1: Load data ──────────────────────────────────────────────────
    DATA_DIR = "data/eyepacs"    # change to your dataset path
    train_loader, val_loader, test_loader, class_weights = get_dataloaders(
        data_dir=DATA_DIR, batch_size=BATCH_SIZE
    )

    all_results = {}

    # ── Step 2: Train all architectures ───────────────────────────────────
    for arch in ["lenet", "alexnet", "resnet_attention"]:
        model, history, ckpt = train_model(
            model_name=arch,
            train_loader=train_loader,
            val_loader=val_loader,
            class_weights=class_weights,
            optimizer_name="adam"
        )

        # Load best checkpoint for evaluation
        ckpt_data = torch.load(ckpt, map_location=DEVICE)
        model.load_state_dict(ckpt_data["model_state"])

        # Evaluate
        metrics, preds, labels, probs = evaluate_model(
            model, test_loader, class_weights, model_name=arch
        )
        all_results[arch] = metrics

        # Plots
        plot_training_curves(history, model_name=arch)
        plot_confusion_matrix(labels, preds, model_name=arch)

    # ── Step 3: Architecture comparison chart ─────────────────────────────
    plot_architecture_comparison(all_results)

    # ── Step 4: Optimizer comparison (ResNet+Attention only) ──────────────
    optimizer_results = {}
    for opt in ["adam", "sgd", "rmsprop"]:
        model, history, _ = train_model(
            model_name="resnet_attention",
            train_loader=train_loader,
            val_loader=val_loader,
            class_weights=class_weights,
            optimizer_name=opt
        )
        optimizer_results[opt] = history

    # Save optimizer comparison
    with open(os.path.join(RESULT_DIR, "optimizer_comparison.json"), "w") as f:
        json.dump({k: {kk: vv for kk, vv in v.items()}
                   for k, v in optimizer_results.items()}, f, indent=2)

    print("\n✓ All training complete!")
    print(f"  Results saved to: {RESULT_DIR}/")
    print(f"  Checkpoints in:   {CKPT_DIR}/")
