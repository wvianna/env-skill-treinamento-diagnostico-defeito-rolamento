import numpy as np
import torch
import torch.nn as nn


class CNN1D(nn.Module):
    """CNN 1D sobre o vetor de amplitude espectral (entrada: N x 1 x n_bins)."""

    def __init__(self, n_bins, n_classes=4, dropout=0.3):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv1d(cin, cout, kernel_size=7, padding=3),
                nn.BatchNorm1d(cout),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(2),
            )

        self.features = nn.Sequential(block(1, 16), block(16, 32), block(32, 64))
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        if x.dim() == 2:  # aceita (N, n_bins) e vira (N, 1, n_bins)
            x = x.unsqueeze(1)
        return self.head(self.features(x))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
