# ============================================================
#  evaluate.py  –  Metrics: accuracy, macro-recall,
#                  per-class precision/recall, confusion matrix
# ============================================================

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    recall_score,
    precision_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from config import BATCH_SIZE, LABEL_NAMES, RESULTS_DIR
from model import SentimentClassifier


# ------------------------------------------------------------------
# Collect all predictions on a split
# ------------------------------------------------------------------

@torch.no_grad()
def get_predictions(
    model:  torch.nn.Module,
    tensors: dict,
    device:  torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    ds     = TensorDataset(tensors["input_ids"], tensors["attention_mask"], tensors["labels"])
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)

    all_preds, all_labels = [], []
    for input_ids, attn_mask, labels in loader:
        logits = model(input_ids.to(device), attn_mask.to(device))
        preds  = logits.argmax(1).cpu().numpy()
        all_preds.append(preds)
        all_labels.append(labels.numpy())

    return np.concatenate(all_preds), np.concatenate(all_labels)


# ------------------------------------------------------------------
# Print a full report for one variant
# ------------------------------------------------------------------

def print_report(variant_name: str, preds: np.ndarray, labels: np.ndarray):
    names = [LABEL_NAMES[i] for i in range(len(LABEL_NAMES))]

    acc          = accuracy_score(labels, preds)
    macro_recall = recall_score(labels, preds, average="macro")

    print(f"\n{'─'*50}")
    print(f"  Results – {variant_name}")
    print(f"{'─'*50}")
    print(f"  Accuracy     : {acc:.4f}")
    print(f"  Macro-Recall : {macro_recall:.4f}")
    print()
    print(classification_report(labels, preds, target_names=names, digits=4))


# ------------------------------------------------------------------
# Save confusion matrix as an image
# ------------------------------------------------------------------

def save_confusion_matrix(
    variant_name: str,
    preds:  np.ndarray,
    labels: np.ndarray,
):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    names = [LABEL_NAMES[i] for i in range(len(LABEL_NAMES))]
    cm    = confusion_matrix(labels, preds)

    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(cm, display_labels=names)
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Confusion matrix – {variant_name}")
    plt.tight_layout()

    path = os.path.join(RESULTS_DIR, f"cm_{variant_name}.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved confusion matrix → {path}")


# ------------------------------------------------------------------
# Evaluate one variant end-to-end
# ------------------------------------------------------------------

def evaluate_variant(
    variant_name: str,
    num_layers:   int,
    encoded:      dict,
    device:       torch.device,
    split:        str = "test",
) -> dict:
    from config import MODEL_SAVE_DIR

    # load best checkpoint
    path  = os.path.join(MODEL_SAVE_DIR, f"{variant_name}_best.pt")
    model = SentimentClassifier(num_layers=num_layers).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    print(f"Loaded checkpoint: {path}")

    preds, labels = get_predictions(model, encoded[split], device)

    print_report(variant_name, preds, labels)
    save_confusion_matrix(variant_name, preds, labels)

    return {
        "variant":      variant_name,
        "accuracy":     float(accuracy_score(labels, preds)),
        "macro_recall": float(recall_score(labels, preds, average="macro")),
        "precision":    precision_score(labels, preds, average=None).tolist(),
        "recall":       recall_score(labels, preds, average=None).tolist(),
    }


# ------------------------------------------------------------------
# Compare all variants in one bar chart
# ------------------------------------------------------------------

def plot_comparison(results: list[dict]):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    names   = [r["variant"]      for r in results]
    accs    = [r["accuracy"]     for r in results]
    recalls = [r["macro_recall"] for r in results]

    x  = np.arange(len(names))
    w  = 0.35
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - w/2, accs,    w, label="Accuracy")
    ax.bar(x + w/2, recalls, w, label="Macro-Recall")

    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Comparison of 2L / 4L / 6L variants")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()

    path = os.path.join(RESULTS_DIR, "comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"\nSaved comparison chart → {path}")


# ------------------------------------------------------------------
# Quick test when run directly
# ------------------------------------------------------------------

if __name__ == "__main__":
    from preprocessing import get_encoded_data
    from config import LAYER_VARIANTS

    encoded = get_encoded_data()
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    all_results = []
    for name, layers in LAYER_VARIANTS.items():
        r = evaluate_variant(name, layers, encoded, device)
        all_results.append(r)

    plot_comparison(all_results)
