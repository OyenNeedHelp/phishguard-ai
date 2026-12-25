"""
PhishGuard AI — Arsitektur Model Deep Learning (BiLSTM + Self-Attention)
"""

import torch
import torch.nn as nn


class BiLSTMAttentionClassifier(nn.Module):
    """
    Bidirectional LSTM dengan mekanisme Self-Attention Pooling
    untuk klasifikasi biner Email Phishing (0 = Safe, 1 = Phishing).
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        num_classes: int = 2,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.embed_dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        mask = (input_ids != 0)  # (B, L)
        emb = self.embed_dropout(self.embedding(input_ids))  # (B, L, E)
        lstm_out, _ = self.lstm(emb)  # (B, L, 2H)

        attn_scores = self.attention(lstm_out).squeeze(-1)  # (B, L)
        attn_scores = attn_scores.masked_fill(~mask, -1e9)
        attn_weights = torch.softmax(attn_scores, dim=1).unsqueeze(-1)  # (B, L, 1)

        context = torch.sum(lstm_out * attn_weights, dim=1)  # (B, 2H)
        logits = self.classifier(context)  # (B, num_classes)
        return logits
