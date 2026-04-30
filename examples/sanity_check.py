"""Smoke test: output shapes and gradient flow."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from tuckernet import TuckerMoELinear


def main() -> None:
    torch.manual_seed(0)
    B, d_in, d_out = 16, 64, 64
    L, E = 4, 6
    rL, rE, rin, rout = 3, 3, 16, 16

    layer = TuckerMoELinear(L, E, d_in, d_out, rL, rE, rin, rout)
    x = torch.randn(B, d_in, requires_grad=True)

    y1 = layer(x, layer_idx=1, expert_idx=2)
    assert y1.shape == (B, d_out), y1.shape
    y1.sum().backward()
    assert x.grad is not None
    print("scalar expert_idx: OK", y1.shape)

    x.grad = None
    e = torch.randint(0, E, (B,))
    y2 = layer(x, layer_idx=0, expert_idx=e)
    assert y2.shape == (B, d_out), y2.shape
    y2.sum().backward()
    assert x.grad is not None
    print("batched expert_idx: OK", y2.shape)

    # Compare to explicit small construction for one (l, e)
    l0, e0 = 2, 1
    a = layer.A[l0].detach()
    b = layer.B[e0].detach()
    g = torch.einsum("r,s,rsij->ij", a, b, layer.core.detach())
    w = layer.C.detach() @ g @ layer.D.detach().T
    y_ref = x.detach() @ w.T
    y_impl = layer(x.detach(), layer_idx=l0, expert_idx=e0)
    err = (y_ref - y_impl).abs().max().item()
    print(f"max |explicit - tuckER| for single (l,e): {err:.2e}")
    assert err < 1e-5, err

    print("All checks passed.")


if __name__ == "__main__":
    main()
