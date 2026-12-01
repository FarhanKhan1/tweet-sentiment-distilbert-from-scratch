# ============================================================
#  config.py  –  All hyperparameters in one place
# ============================================================

# ---------- Dataset ----------
DATASET_NAME   = "cardiffnlp/tweet_eval"
DATASET_SUBSET = "sentiment"
MAX_LEN        = 64          # max token length (99th pct is 45)
NUM_CLASSES    = 3           # negative=0, neutral=1, positive=2
LABEL_NAMES    = {0: "negative", 1: "neutral", 2: "positive"}

# ---------- Tokenizer ----------
TOKENIZER_NAME = "distilbert-base-uncased"

# ---------- Model ----------
VOCAB_SIZE   = 30522         # distilbert-base-uncased vocab size
EMBED_DIM    = 128           # hidden size (smaller = faster training)
NUM_HEADS    = 4             # attention heads  (EMBED_DIM % NUM_HEADS == 0)
FF_DIM       = 256           # feed-forward inner dim
DROPOUT      = 0.1

# Three depth variants to compare
LAYER_VARIANTS = {
    "2L": 2,
    "4L": 4,
    "6L": 6,
}

# ---------- Training ----------
BATCH_SIZE   = 64
EPOCHS       = 5
LR           = 3e-4
WEIGHT_DECAY = 1e-2

# ---------- Paths ----------
DATA_SAVE_PATH  = "encoded_data.pt"   # pre-tokenised tensors
RESULTS_DIR     = "results"
MODEL_SAVE_DIR  = "checkpoints"
