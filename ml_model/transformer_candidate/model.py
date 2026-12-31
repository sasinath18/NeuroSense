"""Compact Transformer Encoder for short wearable feature sequences."""
from __future__ import annotations

import torch
from torch import nn

class SmallTransformerEncoder(nn.Module):
    def __init__(self, n_features: int = 63, sequence_length: int = 4, d_model: int = 16, n_heads: int = 2, n_layers: int = 1, feedforward_dim: int = 32, dropout: float = 0.20):
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.projection = nn.Linear(n_features, d_model)
        self.position = nn.Parameter(torch.zeros(1, sequence_length, d_model))
        nn.init.normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, feedforward_dim, dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError("Expected (batch, sequence, features)")
        h = self.projection(x) + self.position[:, :x.shape[1], :]
        return self.head(self.norm(self.encoder(h).mean(dim=1))).squeeze(-1)
