"""Small channel-independent PyTorch baseline for variable-montage EEG."""

from __future__ import annotations

import torch
from torch import nn


class CompactEEGCNN(nn.Module):
    """A compact temporal CNN with shared per-channel filters and masked pooling.

    Input is ``(batch, channels, samples)``. Zero-padded channels are ignored
    during channel pooling, so recordings with different channel counts can be
    represented in one batch without inventing electrode locations.
    """

    def __init__(self, embedding_dim: int = 32) -> None:
        super().__init__()
        self.temporal = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=63, padding="same", bias=False),
            nn.BatchNorm1d(16),
            nn.GELU(),
            nn.AvgPool1d(kernel_size=4),
            nn.Conv1d(16, 16, kernel_size=15, padding="same", groups=16, bias=False),
            nn.Conv1d(16, embedding_dim, kernel_size=1, bias=False),
            nn.BatchNorm1d(embedding_dim),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim * 2, 32),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError("x must have shape (batch, channels, samples)")
        batch, channels, samples = x.shape
        channel_mask = torch.any(x != 0, dim=-1)
        if not bool(channel_mask.any(dim=1).all()):
            raise ValueError("each example must contain at least one non-padded channel")
        encoded = self.temporal(x.reshape(batch * channels, 1, samples)).squeeze(-1)
        encoded = encoded.reshape(batch, channels, -1)
        weights = channel_mask.to(encoded.dtype).unsqueeze(-1)
        mean_pool = (encoded * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        max_pool = encoded.masked_fill(~channel_mask.unsqueeze(-1), -torch.inf).amax(dim=1)
        return self.classifier(torch.cat([mean_pool, max_pool], dim=-1)).squeeze(-1)
