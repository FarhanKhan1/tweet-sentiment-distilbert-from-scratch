# ============================================================
#  model.py  –  Transformer Encoder built from scratch
#               (DistilBERT-style, following "Attention is All You Need")
# ============================================================

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import VOCAB_SIZE, EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT, MAX_LEN, NUM_CLASSES


# ------------------------------------------------------------------
# 1. Positional Encoding
# ------------------------------------------------------------------

class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding (Vaswani et al. 2017, Section 3.5)."""

    def __init__(self, embed_dim: int, max_len: int, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, embed_dim)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, embed_dim, 2).float()
            * (-math.log(10000.0) / embed_dim)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        pe = pe.unsqueeze(0)                      # (1, max_len, embed_dim)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, embed_dim)
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


# ------------------------------------------------------------------
# 2. Multi-Head Self-Attention
# ------------------------------------------------------------------

class MultiHeadSelfAttention(nn.Module):
    """Scaled dot-product multi-head attention."""

    def __init__(self, embed_dim: int, num_heads: int, dropout: float):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim  = embed_dim // num_heads

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout  = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, D = x.shape
        H, Hd   = self.num_heads, self.head_dim

        # project → (B, H, T, Hd)
        def reshape(t):
            return t.view(B, T, H, Hd).transpose(1, 2)

        Q = reshape(self.q_proj(x))
        K = reshape(self.k_proj(x))
        V = reshape(self.v_proj(x))

        # scaled dot-product attention
        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(Hd)   # (B, H, T, T)
        if mask is not None:
            # mask: (B, T) → broadcast to (B, 1, 1, T)
            scores = scores.masked_fill(
                mask.unsqueeze(1).unsqueeze(2) == 0, float("-inf")
            )
        attn = self.dropout(F.softmax(scores, dim=-1))

        out = (attn @ V).transpose(1, 2).contiguous().view(B, T, D)
        return self.out_proj(out)


# ------------------------------------------------------------------
# 3. Feed-Forward Block
# ------------------------------------------------------------------

class FeedForward(nn.Module):
    """Position-wise feed-forward network: Linear → GELU → Linear."""

    def __init__(self, embed_dim: int, ff_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ------------------------------------------------------------------
# 4. Transformer Encoder Layer  (Attention + FFN + LayerNorm)
# ------------------------------------------------------------------

class TransformerEncoderLayer(nn.Module):

    def __init__(self, embed_dim: int, num_heads: int, ff_dim: int, dropout: float):
        super().__init__()
        self.attn  = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        self.ff    = FeedForward(embed_dim, ff_dim, dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.norm1(x + self.attn(x, mask))
        x = self.norm2(x + self.ff(x))
        return x


# ------------------------------------------------------------------
# 5. Full Sentiment Classifier
# ------------------------------------------------------------------

class SentimentClassifier(nn.Module):
    """
    Embedding → Positional Encoding → N × TransformerEncoderLayer
    → [CLS] pool → Linear classifier
    """

    def __init__(
        self,
        num_layers: int,
        vocab_size:  int = VOCAB_SIZE,
        embed_dim:   int = EMBED_DIM,
        num_heads:   int = NUM_HEADS,
        ff_dim:      int = FF_DIM,
        dropout:     float = DROPOUT,
        max_len:     int = MAX_LEN,
        num_classes: int = NUM_CLASSES,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.pos_enc   = PositionalEncoding(embed_dim, max_len, dropout)
        self.layers    = nn.ModuleList([
            TransformerEncoderLayer(embed_dim, num_heads, ff_dim, dropout)
            for _ in range(num_layers)
        ])
        self.dropout    = nn.Dropout(dropout)
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(
        self,
        input_ids:      torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        x = self.pos_enc(self.embedding(input_ids))   # (B, T, D)
        for layer in self.layers:
            x = layer(x, attention_mask)
        cls_token = x[:, 0, :]                        # [CLS] is position 0
        return self.classifier(self.dropout(cls_token))


# ------------------------------------------------------------------
# Quick test
# ------------------------------------------------------------------

if __name__ == "__main__":
    for name, n_layers in [("2L", 2), ("4L", 4), ("6L", 6)]:
        m = SentimentClassifier(num_layers=n_layers)
        total = sum(p.numel() for p in m.parameters())
        print(f"Variant {name}: {total:,} parameters")
