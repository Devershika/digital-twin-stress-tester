from __future__ import annotations

import torch
import torch.nn as nn


class Generator(nn.Module):
    """
    Outputs probability masks over all edges and nodes.
    """

    def __init__(self, noise_dim: int, n_edges: int, n_nodes: int):
        super().__init__()
        self.noise_dim = int(noise_dim)
        self.n_edges = int(n_edges)
        self.n_nodes = int(n_nodes)

        self.shared = nn.Sequential(
            nn.Linear(self.noise_dim, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 512),
            nn.LeakyReLU(0.2),
        )
        self.edge_head = nn.Linear(512, self.n_edges)
        self.node_head = nn.Linear(512, self.n_nodes)

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.shared(z)
        edge_probs = torch.sigmoid(self.edge_head(h))
        node_probs = torch.sigmoid(self.node_head(h))
        return edge_probs, node_probs

