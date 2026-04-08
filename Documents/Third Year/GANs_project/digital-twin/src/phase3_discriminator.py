from __future__ import annotations

import torch
import torch.nn as nn


class SiameseDiscriminator(nn.Module):
    """
    Siamese discriminator: compares (scenario_a, scenario_b) and outputs realism probability.
    """

    def __init__(self, scenario_dim: int):
        super().__init__()
        self.scenario_dim = int(scenario_dim)
        self.encoder = nn.Sequential(
            nn.Linear(self.scenario_dim, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 64),
        )
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, scenario_a: torch.Tensor, scenario_b: torch.Tensor) -> torch.Tensor:
        enc_a = self.encoder(scenario_a)
        enc_b = self.encoder(scenario_b)
        combined = torch.cat([enc_a, enc_b], dim=1)
        return self.classifier(combined)

