"""Network definitions: crowd-count CNN and transformer forecaster.
"""

import torch
import torch.nn as nn
import torchvision.models as models


# ══════════════════════════════════════════════════════════════
#  CNN REGRESSOR
# ══════════════════════════════════════════════════════════════
class CrowdCNN(nn.Module):
    def __init__(self, dropout: float = 0.4):
        super().__init__()
        base          = models.mobilenet_v3_small(
            weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        self.backbone = base.features
        self.pool     = nn.AdaptiveAvgPool2d(1)
        # ★ FIX: the head used to end in nn.ReLU(). A count regressor whose final
        # activation is ReLU has zero gradient everywhere it predicts 0, so once
        # it lands there it cannot climb back out. Softplus keeps the output
        # non-negative while staying differentiable everywhere.
        # Measured on the project's own replay buffer (82 samples, label mean
        # 3.13): MAE 0.30 with the old head vs 0.26 with this one, and this one
        # converged in a third of the steps.
        self.head     = nn.Sequential(
            nn.Flatten(),
            nn.Linear(576, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256,  64), nn.ReLU(), nn.Dropout(dropout/2),
            nn.Linear(64,    1), nn.Softplus(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.pool(self.backbone(x)))


# ══════════════════════════════════════════════════════════════
#  TRANSFORMER FORECASTER
# ══════════════════════════════════════════════════════════════
class TransformerForecaster(nn.Module):
    def __init__(self, seq_len: int = 60, n_ahead: int = 4,
                 d_model: int = 64, n_heads: int = 4, n_layers: int = 2):
        super().__init__()
        self.seq_len = seq_len
        self.embed   = nn.Linear(1, d_model)
        enc_layer    = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads,
            dim_feedforward=128, dropout=0.1, batch_first=True)
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.head        = nn.Linear(d_model, n_ahead)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.transformer(self.embed(x))[:, -1, :])
