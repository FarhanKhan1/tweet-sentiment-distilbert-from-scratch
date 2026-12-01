# ============================================================
#  train.py  –  Training loop for one model variant
# ============================================================

import os
import time
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from config import BATCH_SIZE, EPOCHS, LR, WEIGHT_DECAY, MODEL_SAVE_DIR
from model import SentimentClassifier


# ------------------------------------------------------------------
# DataLoader helpers
# ------------------------------------------------------------------

def make_loader(tensors: dict, shuffle: bool) -> DataLoader:
    ds = TensorDataset(
        tensors["input_ids"],
        tensors["attention_mask"],
        tensors["labels"],
    )
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)


# ------------------------------------------------------------------
# One training epoch
# ------------------------------------------------------------------

def train_one_epoch(
    model:     nn.Module,
    loader:    DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device:    torch.device,
) -> tuple[float, float]:
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for input_ids, attn_mask, labels in loader:
        input_ids  = input_ids.to(device)
        attn_mask  = attn_mask.to(device)
        labels     = labels.to(device)

        optimizer.zero_grad()
        logits = model(input_ids, attn_mask)
        loss   = criterion(logits, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        correct    += (logits.argmax(1) == labels).sum().item()
        total      += labels.size(0)

    return total_loss / total, correct / total


# ------------------------------------------------------------------
# Validation pass
# ------------------------------------------------------------------

@torch.no_grad()
def evaluate_loss(
    model:     nn.Module,
    loader:    DataLoader,
    criterion: nn.Module,
    device:    torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    for input_ids, attn_mask, labels in loader:
        input_ids  = input_ids.to(device)
        attn_mask  = attn_mask.to(device)
        labels     = labels.to(device)

        logits     = model(input_ids, attn_mask)
        loss       = criterion(logits, labels)

        total_loss += loss.item() * labels.size(0)
        correct    += (logits.argmax(1) == labels).sum().item()
        total      += labels.size(0)

    return total_loss / total, correct / total


# ------------------------------------------------------------------
# Full training for one variant
# ------------------------------------------------------------------

def train_variant(
    variant_name: str,
    num_layers:   int,
    encoded:      dict,
    device:       torch.device,
) -> nn.Module:
    print(f"\n{'='*55}")
    print(f"  Training variant: {variant_name}  ({num_layers} layers)")
    print(f"{'='*55}")

    train_loader = make_loader(encoded["train"],      shuffle=True)
    val_loader   = make_loader(encoded["validation"], shuffle=False)

    model     = SentimentClassifier(num_layers=num_layers).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_val_acc = 0.0
    history = []

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss,   val_acc   = evaluate_loss(model, val_loader, criterion, device)
        scheduler.step()
        elapsed = time.time() - t0

        history.append({
            "epoch": epoch,
            "train_loss": train_loss, "train_acc": train_acc,
            "val_loss":   val_loss,   "val_acc":   val_acc,
        })

        print(f"  Epoch {epoch}/{EPOCHS} | "
              f"train loss {train_loss:.4f}  acc {train_acc:.4f} | "
              f"val loss {val_loss:.4f}  acc {val_acc:.4f} | "
              f"{elapsed:.1f}s")

        # save best checkpoint
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
            path = os.path.join(MODEL_SAVE_DIR, f"{variant_name}_best.pt")
            torch.save(model.state_dict(), path)

    print(f"  Best val accuracy: {best_val_acc:.4f}")
    return model, history


# ------------------------------------------------------------------
# Quick smoke-test when run directly
# ------------------------------------------------------------------

if __name__ == "__main__":
    from preprocessing import get_encoded_data
    encoded = get_encoded_data()
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    model, history = train_variant("2L", 2, encoded, device)
