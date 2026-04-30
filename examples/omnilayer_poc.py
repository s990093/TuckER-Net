#!/usr/bin/env python3
"""
4D Tucker-MoE PyTorch PoC: parameter compression + forward/backward sanity.

Runs on CUDA, Apple MPS, or CPU. Use --fast for a quick smoke test on laptops.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
import torch.optim as optim

from tuckernet.omni_layer import OmniLayerTuckerMoE


def preferred_device(request: str) -> torch.device:
    req = request.lower().strip()
    if req == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        return torch.device("cuda")
    if req == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but not available.")
        return torch.device("mps")
    if req == "cpu":
        return torch.device("cpu")
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    raise ValueError("device must be one of: auto, cuda, mps, cpu")


def total_grad_norm(parameters: list[nn.Parameter]) -> float:
    total = torch.zeros((), dtype=torch.float64)
    for p in parameters:
        if p.grad is not None:
            total = total + p.grad.detach().float().reshape(-1).square().sum()
    return math.sqrt(total.item())


def tucker_parameter_count(model: OmniLayerTuckerMoE) -> int:
    return sum(p.numel() for p in model.parameters())


def standard_moe_param_count(num_layers: int, num_experts: int, d_in: int, d_out: int) -> int:
    """Naive storing one dense weight per (layer, expert)."""
    return num_layers * num_experts * d_in * d_out


def run_experiment(device: torch.device, steps: int, fast: bool) -> None:
    if fast:
        L, E = 8, 16
        d_in, d_out = 256, 512
        r_l, r_e, r_in, r_out = 4, 8, 64, 128
        batch_size, seq_len = 4, 32
    else:
        L, E = 32, 64
        d_in, d_out = 1024, 4096
        r_l, r_e, r_in, r_out = 8, 16, 256, 512
        batch_size, seq_len = 8, 128

    torch.manual_seed(0)
    model = OmniLayerTuckerMoE(L, E, d_in, d_out, r_l, r_e, r_in, r_out).to(device)

    naive = standard_moe_param_count(L, E, d_in, d_out)
    tucker = tucker_parameter_count(model)

    print("-" * 50)
    print(f"Device: {device}")
    print(f"Config: L={L}, E={E}, D_in={d_in}, D_out={d_out}, ranks=({r_l},{r_e},{r_in},{r_out})")
    print(f"B×S={batch_size}×{seq_len}")
    print(f"Traditional dense MoE params (upper bound): {naive / 1e6:.4f} M ({naive / 1e9:.4f} B)")
    print(f"4D Tucker-MoE params: {tucker / 1e6:.4f} M")
    print(f"Tucker / naive ratio: {100.0 * tucker / naive:.6f}%")
    print("-" * 50)

    x = torch.randn(batch_size, seq_len, d_in, device=device)
    target = torch.randn(batch_size, seq_len, d_out, device=device)
    layer_idx = 15 % L if L else 0
    expert_idx = 42 % E if E else 0

    optimizer = optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.MSELoss()

    print("Dummy training loop (loss + grad norm + |output|_inf)...")
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        output = model(x, layer_idx, expert_idx)
        loss = criterion(output, target)
        loss.backward()
        gn = total_grad_norm(list(model.parameters()))
        out_max = output.detach().abs().max().item()
        optimizer.step()
        print(
            f"Step {step + 1:2d} | loss={loss.item():.6f} | "
            f"|grad|_2={gn:.4e} | |out|_inf={out_max:.4f}"
        )

    print("PoC finished.")


def main() -> None:
    parser = argparse.ArgumentParser(description="OmniLayer Tucker-MoE PyTorch PoC")
    parser.add_argument("--device", type=str, default="auto", help="auto | cuda | mps | cpu")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--fast", action="store_true", help="smaller shapes for CPU / quick debug")
    args = parser.parse_args()

    device = preferred_device(args.device)
    run_experiment(device, steps=max(1, args.steps), fast=args.fast)


if __name__ == "__main__":
    main()
