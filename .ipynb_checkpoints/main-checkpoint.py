# ============================================================
#  main.py  –  Run the full pipeline:
#              preprocess → train all variants → evaluate → compare
# ============================================================

import torch
from config import LAYER_VARIANTS
from preprocessing import get_encoded_data
from train import train_variant
from evaluate import evaluate_variant, plot_comparison


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")

    # ── Step 1: Load / preprocess data ──────────────────────
    encoded = get_encoded_data()          # uses cache if encoded_data.pt exists

    # ── Step 2: Train all three variants ────────────────────
    trained = {}
    for name, num_layers in LAYER_VARIANTS.items():
        model, history = train_variant(name, num_layers, encoded, device)
        trained[name] = (model, history)

    # ── Step 3: Evaluate on test set ────────────────────────
    all_results = []
    for name, num_layers in LAYER_VARIANTS.items():
        result = evaluate_variant(name, num_layers, encoded, device, split="test")
        all_results.append(result)

    # ── Step 4: Side-by-side comparison chart ───────────────
    plot_comparison(all_results)

    # ── Step 5: Summary table ────────────────────────────────
    print("\n" + "="*55)
    print("  FINAL SUMMARY")
    print("="*55)
    print(f"{'Variant':<10}  {'Accuracy':>10}  {'Macro-Recall':>12}")
    print("-"*38)
    for r in all_results:
        print(f"{r['variant']:<10}  {r['accuracy']:>10.4f}  {r['macro_recall']:>12.4f}")
    print("="*55)


if __name__ == "__main__":
    main()
