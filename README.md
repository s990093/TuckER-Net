# TuckER-Net

**Tucker Expert Routing Network** — 4D Tucker 分解將 **Layer** 納入張量維度，以延遲實例化與連續收縮實現跨層參數共享與極致壓縮的 MoE 風格線性變換。

[English abstract below](#abstract-english)

---

## 中文簡介

本專案探索將 MoE 的「層 × 專家 × 輸入/輸出維度」編碼進單一 **4D Tucker 核心** $\mathcal{G}$，並以因子矩陣 $A$（層）、$B$（專家）、$C$（輸入投影）、$D$（輸出投影）還原各 $(l,e)$ 上的有效權重，**不在 VRAM 中物化** 完整 $D_{in}\times D_{out}$ 矩陣。

**v0.1 路線**：先用純 PyTorch 實作論文中的 **Sequential Contraction** 前向與反傳，驗證 loss 與梯度行為；再視需求加入 **Triton**（NVIDIA）或 **MLX/Metal**（Apple Silicon）融合算子以緩解 memory-bound。

---

## Abstract (English)

Scaling deep Mixture-of-Experts (MoE) models inflates parameters and can hurt stability. **TuckER-Net** factorizes a 4D tensor with Tucker ranks over **layers** and **experts**, sharing a small core $\mathcal{G}$ and factor matrices $A,B,C,D$. The forward pass uses **lazy materialization** and **sequential contraction** so effective weights for layer $l$ and expert $e$ are never fully instantiated—reducing memory and enabling hardware-oriented kernel fusion later.

---

## Mathematical formulation

For layer index $l$ and expert index $e$, input $x \in \mathbb{R}^{D_{in}}$, output $y \in \mathbb{R}^{D_{out}}$:

| Object | Shape | Role |
|--------|--------|------|
| Core $\mathcal{G}$ | $R_L \times R_E \times R_{in} \times R_{out}$ | Shared 4D Tucker core |
| $A$ | $L \times R_L$ | Layer factors |
| $B$ | $E \times R_E$ | Expert factors |
| $C$ | $D_{in} \times R_{in}$ | Input projection |
| $D$ | $D_{out} \times R_{out}$ | Output projection |

### Sequential contraction forward (no full $W_{l,e}$)

1. **Input projection**  
   $\tilde{x} = x C \quad (1 \times R_{in})$

2. **Core contraction** (forms a small $R_{in}\times R_{out}$ matrix for this $(l,e)$)  
   $$\tilde{\mathcal{G}}_{l,e} = \sum_{r_1=1}^{R_L} \sum_{r_2=1}^{R_E} \mathcal{G}_{r_1, r_2, :, :} \cdot A_{l, r_1} \cdot B_{e, r_2}$$

3. **Core map**  
   $\tilde{y} = \tilde{x}\,\tilde{\mathcal{G}}_{l,e} \quad (1 \times R_{out})$

4. **Output projection**  
   $y = \tilde{y} D^\top \quad (1 \times D_{out})$

Complexity avoids $\mathcal{O}(D_{in} D_{out})$ dense matmul on the full weight; cost is driven by $R_L,R_E,R_{in},R_{out}$ and projections.

---

## Hardware notes

- **Pros**: Tiny footprint for $A,B,C,D,\mathcal{G}$ vs. storing every expert matrix per layer.
- **Bottleneck**: Naive PyTorch can be **memory-bandwidth** bound (many small reads/writes). **Mitigation**: fuse steps 1–4 in **Triton** (CUDA) or **MLX** (Apple Silicon) so intermediates stay in fast memory as much as possible.

---

## Suggested paper outline (ICLR / NeurIPS style)

1. **Introduction** — MoE scaling limits; representation redundancy; contribution list.  
2. **Related work** — MoE; low-rank & tensor decomposition (contrast to Kronecker-MoE); efficient sequence models.  
3. **Method** — 4D Tucker form; sequential contraction; complexity; fused kernels.  
4. **Experiments** — LM perplexity; ablations on ranks; visualization of layer similarity in $A$; throughput & peak memory.  
5. **Conclusion** — linear attention / other efficient blocks as future work.

---

## Alternative names (branding)

| Name | Idea |
|------|------|
| **TuckER-Net** (this repo) | Tucker + Expert Routing |
| Tesseract-MoE | 4D “hypercube” metaphor |
| OmniLayer-MoE | Cross-layer sharing emphasis |
| HoloMoE | “Holographic” small core, local projections |

---

## Repository layout

```
TuckER-Net/
├── README.md
├── requirements.txt
├── tuckernet/
│   ├── __init__.py
│   ├── layer.py          # TuckerMoELinear (PyTorch, batched experts)
│   └── omni_layer.py     # OmniLayerTuckerMoE (B×S×D_in)
├── examples/
│   ├── sanity_check.py   # shapes + backward smoke test
│   └── omnilayer_poc.py # compression + dummy MSE loop (CUDA / MPS / CPU)
└── kaggle/
    ├── README.md                         # upload instructions
    └── tucker_omnilayer_poc.ipynb       # standalone notebook for Kaggle
```

---

## Installation

```bash
cd TuckER-Net
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## Quick start

```bash
python examples/sanity_check.py
python examples/omnilayer_poc.py --device auto
# Smaller tensors for laptop CPU:
python examples/omnilayer_poc.py --fast --steps 10
```

**Kaggle:** Upload [`kaggle/tucker_omnilayer_poc.ipynb`](kaggle/tucker_omnilayer_poc.ipynb) as a new notebook (no git clone). Turn on **GPU** in session settings, then **Run All**. For CPU-only runs, set `FAST = True` in the first code cell.

Programmatic use:

```python
import torch
from tuckernet import TuckerMoELinear

layer = TuckerMoELinear(
    num_layers=12,
    num_experts=8,
    d_in=256,
    d_out=256,
    rank_layer=4,
    rank_expert=4,
    rank_in=32,
    rank_out=32,
)
x = torch.randn(16, 256, requires_grad=True)
# Per-token experts: indices (16,) in [0, 8)
e = torch.randint(0, 8, (16,))
y = layer(x, layer_idx=3, expert_idx=e)
y.sum().backward()
```

---

## Roadmap

- [x] PyTorch reference: sequential contraction + batched per-token experts  
- [x] OmniLayer PoC (`examples/omnilayer_poc.py`): param ratio + dummy training + grad norms  
- [ ] Router + top-k / load-balancing aux losses (full MoE block)  
- [ ] Triton fused forward (CUDA)  
- [ ] MLX path (Apple Silicon)  
- [ ] Small LM training recipe (config + data pipeline)  

---

## Citation

If you use this idea or code in research, please cite (bibtex TBD after publication).

---

## License

MIT (see `LICENSE` if present; add one if you need explicit licensing).
