"""
OmniLayer-style 4D Tucker-MoE linear: sequential contraction over batch × sequence.

Naming matches the PoC draft: factor_L, factor_E, factor_in, factor_out.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class OmniLayerTuckerMoE(nn.Module):
    """FFN-shaped map with shared core across layers and experts (scalar routing per forward)."""

    def __init__(
        self,
        num_layers: int,
        num_experts: int,
        d_in: int,
        d_out: int,
        rank_l: int,
        rank_e: int,
        rank_in: int,
        rank_out: int,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.d_in = d_in
        self.d_out = d_out
        self.rank_l = rank_l
        self.rank_e = rank_e
        self.rank_in = rank_in
        self.rank_out = rank_out

        self.core = nn.Parameter(torch.empty(rank_l, rank_e, rank_in, rank_out))
        self.factor_L = nn.Parameter(torch.empty(num_layers, rank_l))
        self.factor_E = nn.Parameter(torch.empty(num_experts, rank_e))
        self.factor_in = nn.Parameter(torch.empty(d_in, rank_in))
        self.factor_out = nn.Parameter(torch.empty(d_out, rank_out))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.core, std=0.02)
        nn.init.normal_(self.factor_L, std=0.02)
        nn.init.normal_(self.factor_E, std=0.02)
        nn.init.normal_(self.factor_in, std=0.02)
        nn.init.normal_(self.factor_out, std=0.02)

    def forward(self, x: torch.Tensor, layer_idx: int, expert_idx: int) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_in)
            layer_idx: in [0, num_layers)
            expert_idx: in [0, num_experts)
        Returns:
            (batch, seq_len, d_out)
        """
        if x.dim() != 3 or x.size(-1) != self.d_in:
            raise ValueError(f"x must be (B, S, {self.d_in}), got {tuple(x.shape)}")
        if not (0 <= layer_idx < self.num_layers):
            raise ValueError(f"layer_idx must be in [0, {self.num_layers}), got {layer_idx}")
        if not (0 <= expert_idx < self.num_experts):
            raise ValueError(f"expert_idx must be in [0, {self.num_experts}), got {expert_idx}")

        x_proj = torch.matmul(x, self.factor_in)
        a_l = self.factor_L[layer_idx]
        b_e = self.factor_E[expert_idx]
        core_le = torch.einsum("ijkl,i,j->kl", self.core, a_l, b_e)
        y_proj = torch.matmul(x_proj, core_le)
        return torch.matmul(y_proj, self.factor_out.t())
