"""
4D Tucker factorized linear map for MoE-style (layer, expert) conditioning.

Implements lazy materialization: never forms full D_in x D_out weights.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class TuckerMoELinear(nn.Module):
    """
    For fixed layer index l and expert index e (per row), computes
    y = x @ W_{l,e}^T in implicit form via Tucker sequential contraction.

    Shapes:
        core G: (R_L, R_E, R_in, R_out)
        A: (L, R_L), B: (E, R_E)
        C: (D_in, R_in), D: (D_out, R_out)
    """

    def __init__(
        self,
        num_layers: int,
        num_experts: int,
        d_in: int,
        d_out: int,
        rank_layer: int,
        rank_expert: int,
        rank_in: int,
        rank_out: int,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.d_in = d_in
        self.d_out = d_out
        self.r_L = rank_layer
        self.r_E = rank_expert
        self.r_in = rank_in
        self.r_out = rank_out

        self.core = nn.Parameter(torch.empty(rank_layer, rank_expert, rank_in, rank_out))
        self.A = nn.Parameter(torch.empty(num_layers, rank_layer))
        self.B = nn.Parameter(torch.empty(num_experts, rank_expert))
        self.C = nn.Parameter(torch.empty(d_in, rank_in))
        self.D = nn.Parameter(torch.empty(d_out, rank_out))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.core, std=0.02)
        nn.init.normal_(self.A, std=0.02)
        nn.init.normal_(self.B, std=0.02)
        nn.init.normal_(self.C, std=0.02)
        nn.init.normal_(self.D, std=0.02)

    def forward(
        self,
        x: torch.Tensor,
        layer_idx: int,
        expert_idx: torch.Tensor | int,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, D_in)
            layer_idx: int in [0, L)
            expert_idx: int or long tensor (B,) with values in [0, E)
        Returns:
            (B, D_out)
        """
        if x.dim() != 2 or x.size(-1) != self.d_in:
            raise ValueError(f"x must be (B, {self.d_in}), got {tuple(x.shape)}")

        a = self.A[layer_idx]
        x_tilde = x @ self.C

        if isinstance(expert_idx, int):
            b = self.B[expert_idx]
            g = torch.einsum("r,s,rsij->ij", a, b, self.core)
            y_tilde = x_tilde @ g
        else:
            if expert_idx.dim() != 1 or expert_idx.size(0) != x.size(0):
                raise ValueError("expert_idx must be (B,) when batched per row")
            b_rows = self.B[expert_idx.long()]
            g = torch.einsum("r,bs,rsij->bij", a, b_rows, self.core)
            y_tilde = torch.einsum("bi,bij->bj", x_tilde, g)

        return y_tilde @ self.D.T
