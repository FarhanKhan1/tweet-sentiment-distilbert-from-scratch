# ============================================================
#  preprocessing.py  –  Load, clean and tokenise the dataset
# ============================================================

import re
import os
import torch
import numpy as np
import pandas as pd
from datasets import load_dataset
from transformers import AutoTokenizer

from config import (
    DATASET_NAME, DATASET_SUBSET, MAX_LEN,
    TOKENIZER_NAME, DATA_SAVE_PATH
)


# ------------------------------------------------------------------
# Step 1 – Text cleaning
# ------------------------------------------------------------------

def clean_tweet(text: str) -> str:
    """Remove escape sequences, stray quotes, and extra whitespace."""
    # decode \uXXXX sequences
    text = re.sub(r"\\u([0-9a-fA-F]{4})",
                  lambda m: chr(int(m.group(1), 16)), text)
    try:
        text = text.encode("utf-16", "surrogatepass").decode("utf-16")
    except UnicodeError:
        pass
    text = text.replace('\\"', '"').replace('""', '"')
    text = text.strip().strip('"')
    return re.sub(r"\s+", " ", text).strip()


# ------------------------------------------------------------------
# Step 2 – Load dataset and apply cleaning
# ------------------------------------------------------------------

def load_and_clean():
    """Return a dict of cleaned DataFrames for train/validation/test."""
    print("Loading dataset …")
    dataset = load_dataset(DATASET_NAME, DATASET_SUBSET)

    dfs = {}
    for split in ["train", "validation", "test"]:
        df = dataset[split].to_pandas()
        df["clean_text"] = df["text"].apply(clean_tweet)
        dfs[split] = df
        print(f"  {split}: {len(df)} rows | "
              f"empty after clean: {(df['clean_text'].str.len()==0).sum()}")
    return dfs


# ------------------------------------------------------------------
# Step 3 – Tokenise and encode to PyTorch tensors
# ------------------------------------------------------------------

def tokenise(dfs: dict) -> dict:
    """Tokenise every split and return a dict of tensor dicts."""
    print(f"\nTokenising with '{TOKENIZER_NAME}' (max_len={MAX_LEN}) …")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)

    encoded = {}
    for split, df in dfs.items():
        enc = tokenizer(
            df["clean_text"].tolist(),
            padding="max_length",
            truncation=True,
            max_length=MAX_LEN,
            return_tensors="pt",
        )
        encoded[split] = {
            "input_ids":      enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels":         torch.tensor(df["label"].values),
        }
        shapes = {k: tuple(v.shape) for k, v in encoded[split].items()}
        print(f"  {split}: {shapes}")
    return encoded


# ------------------------------------------------------------------
# Step 4 – Save / load pre-computed tensors  (skip re-tokenising)
# ------------------------------------------------------------------

def save_encoded(encoded: dict, path: str = DATA_SAVE_PATH):
    torch.save(encoded, path)
    size_mb = os.path.getsize(path) / 1e6
    print(f"\nSaved encoded data → {path}  ({size_mb:.1f} MB)")


def load_encoded(path: str = DATA_SAVE_PATH) -> dict:
    print(f"Loading pre-tokenised data from '{path}' …")
    return torch.load(path)


# ------------------------------------------------------------------
# Main helper: returns encoded data (from cache if possible)
# ------------------------------------------------------------------

def get_encoded_data(force_recompute: bool = False) -> dict:
    if not force_recompute and os.path.exists(DATA_SAVE_PATH):
        return load_encoded()
    dfs = load_and_clean()
    encoded = tokenise(dfs)
    save_encoded(encoded)
    return encoded


# ------------------------------------------------------------------
# Quick sanity check when run directly
# ------------------------------------------------------------------

if __name__ == "__main__":
    encoded = get_encoded_data()
    for split, tensors in encoded.items():
        print(split, {k: tuple(v.shape) for k, v in tensors.items()})
