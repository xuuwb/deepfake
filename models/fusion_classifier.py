# -*- coding: utf-8 -*-
import torch
import torch.nn as nn

class FusionClassifier(nn.Module):
    def __init__(self, base_dim: int, extra_dim: int = 5, hidden: int = 512, num_classes: int = 2, dropout: float = 0.2):
        super().__init__()
        self.norm = nn.LayerNorm(base_dim + extra_dim)
        self.net = nn.Sequential(
            nn.Linear(base_dim + extra_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, base_vec: torch.Tensor, extra: torch.Tensor) -> torch.Tensor:
        x = torch.cat([base_vec, extra], dim=-1)
        x = self.norm(x)
        return self.net(x)
