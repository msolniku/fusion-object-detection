from __future__ import annotations

import torch
import torch.nn as nn


class RefinementNetwork(nn.Module):
    """
    Larger refinement head for score calibration.
    Input dimension: 17 (features from FeatureExtractor)
    Output: score in [0,1] indicating confidence of detection.

    Architecture:
        Linear(17, 256) + BN + ReLU + Dropout
        Linear(256, 256) + BN + ReLU + Dropout
        Linear(256, 128) + BN + ReLU + Dropout
        Linear(128, 64) + ReLU
        Linear(64, 1) + Sigmoid
    """

    def __init__(
        self,
        input_dim: int = 17,
        hidden_dim: int = 256,
        dropout: float = 0.2,
    ):
        super().__init__()

        self.input_dim = input_dim

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim, hidden_dim // 2),   # 128
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim // 2, hidden_dim // 4),   # 64
            nn.ReLU(inplace=True),

            nn.Linear(hidden_dim // 4, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: shape [batch, input_dim] or [input_dim]

        Returns:
            shape [batch] or scalar-like tensor after squeeze
        """
        if x.dim() == 1:
            x = x.unsqueeze(0)

        if x.size(-1) != self.input_dim:
            raise ValueError(
                f"Expected input_dim={self.input_dim}, got {x.size(-1)}"
            )

        out = self.net(x)
        return out.squeeze(-1)


# ==========================================================
# QUICK TEST
# ==========================================================
if __name__ == "__main__":
    print("🚀 Testing RefinementNetwork (input_dim=17)...")
    model = RefinementNetwork(input_dim=17)
    model.eval()
    x = torch.rand(4, 17)
    y = model(x)
    print("Input shape :", x.shape)
    print("Output shape:", y.shape)
    print("Output      :", y)
    print("✅ RefinementNetwork ready")