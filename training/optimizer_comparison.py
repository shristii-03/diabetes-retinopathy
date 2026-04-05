# training/optimizer_comparison.py
# ─────────────────────────────────────────────────────────────────────────────
# RetinaScan AI — Optimizer Comparison: Adam vs SGD vs RMSprop
# Syllabus coverage: Optimization challenges, Gradient Descent variants
# ─────────────────────────────────────────────────────────────────────────────

import os
import sys
import json
import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from models.architectures import get_model
from data.preprocessing import get_dataloaders
from training.train_classifier import train_model, DEVICE, RESULT_DIR

RESULT_DIR = "results"
os.makedirs(RESULT_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# Run Optimizer Comparison
# ══════════════════════════════════════════════════════════════════════════════
def run_optimizer_comparison(train_loader, val_loader,
                              class_weights, epochs: int = 30):
    """
    Train ResNet+Attention with Adam, SGD, RMSprop.
    Compare convergence speed and final performance.
    """
    optimizers = {
        "Adam":    {"name": "adam",    "lr": 1e-4,  "color": "#4C72B0"},
        "SGD":     {"name": "sgd",     "lr": 1e-2,  "color": "#C44E52"},
        "RMSprop": {"name": "rmsprop", "lr": 1e-4,  "color": "#55A868"},
    }

    results = {}
    for display_name, cfg in optimizers.items():
        print(f"\n{'─'*50}")
        print(f" Running optimizer: {display_name}")
        print(f"{'─'*50}")
        _, history, _ = train_model(
            model_name     = "resnet_attention",
            train_loader   = train_loader,
            val_loader     = val_loader,
            class_weights  = class_weights,
            epochs         = epochs,
            lr             = cfg["lr"],
            optimizer_name = cfg["name"]
        )
        results[display_name] = {
            "history": history,
            "color":   cfg["color"],
            "lr":      cfg["lr"]
        }

    return results


# ══════════════════════════════════════════════════════════════════════════════
# Comprehensive Comparison Plot
# ══════════════════════════════════════════════════════════════════════════════
def plot_optimizer_comparison(results: dict,
                               save_path: str = "results/optimizer_comparison.png"):
    fig = plt.figure(figsize=(20, 12))
    gs  = gridspec.GridSpec(2, 3, hspace=0.4, wspace=0.35)

    panels = [
        ("train_loss", "Training Loss",    "Loss",     gs[0, 0]),
        ("val_loss",   "Validation Loss",  "Loss",     gs[0, 1]),
        ("train_acc",  "Training Accuracy","Accuracy", gs[0, 2]),
        ("val_acc",    "Validation Accuracy","Accuracy",gs[1, 0]),
        ("val_f1",     "Validation F1 Score","F1",     gs[1, 1]),
        ("lr",         "Learning Rate",    "LR",       gs[1, 2]),
    ]

    for metric, title, ylabel, gs_cell in panels:
        ax = fig.add_subplot(gs_cell)
        for opt_name, data in results.items():
            values = data["history"].get(metric, [])
            ax.plot(values, label=opt_name, color=data["color"],
                    linewidth=2, alpha=0.85)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

    plt.suptitle("Optimizer Comparison: Adam vs SGD vs RMSprop\n"
                 "(ResNet50 + CBAM Attention on DR Dataset)",
                 fontsize=14, fontweight="bold")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Optimizer comparison saved → {save_path}")


# ══════════════════════════════════════════════════════════════════════════════
# Summary Table
# ══════════════════════════════════════════════════════════════════════════════
def print_summary_table(results: dict):
    print("\n" + "═" * 65)
    print(f"{'Optimizer':<12} {'Best Val Loss':>14} {'Best Acc':>10} "
          f"{'Best F1':>10} {'Convergence':>12}")
    print("─" * 65)

    for opt_name, data in results.items():
        h          = data["history"]
        best_loss  = min(h["val_loss"]) if h["val_loss"] else 0
        best_acc   = max(h["val_acc"])  if h["val_acc"]  else 0
        best_f1    = max(h["val_f1"])   if h["val_f1"]   else 0
        # Convergence = epoch where val_loss first drops below 80th percentile
        threshold  = np.percentile(h["val_loss"], 20) if h["val_loss"] else 0
        conv_epoch = next((i+1 for i, v in enumerate(h["val_loss"])
                           if v <= threshold), len(h["val_loss"]))
        print(f"{opt_name:<12} {best_loss:>14.4f} {best_acc:>10.4f} "
              f"{best_f1:>10.4f} {conv_epoch:>10} ep")

    print("═" * 65)
    print("\nKey observations:")
    print("  • Adam:    Fastest convergence, best for sparse gradients")
    print("  • SGD:     Most stable, often better final generalization")
    print("  • RMSprop: Good for non-stationary objectives")


# ══════════════════════════════════════════════════════════════════════════════
# Entry Point
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    DATA_DIR = "data/eyepacs"
    train_loader, val_loader, test_loader, class_weights = get_dataloaders(
        data_dir=DATA_DIR, batch_size=32
    )

    results = run_optimizer_comparison(
        train_loader, val_loader, class_weights, epochs=30
    )
    plot_optimizer_comparison(results)
    print_summary_table(results)

    # Save raw histories
    save_data = {k: v["history"] for k, v in results.items()}
    with open(os.path.join(RESULT_DIR, "optimizer_histories.json"), "w") as f:
        json.dump(save_data, f, indent=2)

    print("\n✓ Optimizer comparison complete!")
