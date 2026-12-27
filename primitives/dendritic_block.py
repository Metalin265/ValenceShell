"""Dendritic Local-Plasticity Primitive (`DendriticPlasticBlock`) and Matched Baselines.

Implements two-compartment (Basal + Apical) zero-global-backprop synaptic learning
for deep frozen Transformer backbones, alongside strictly parameter-matched baselines:
  1. `FullBackpropAdapter`  : Upper-bound multi-layer adapters trained via global `.backward()`
                              (with optional identical Fusi cascade + sparse subunit gating
                              for 100% apples-to-apples continual-learning comparison!).
  2. `LastLayerOnlyAdapter` : Matched-parameter O(1)-memory adapter at the final layer only.
  3. `ForwardSPSA_Adapter`  : Backprop-free zero-order MeZO/SPSA across the same 4 layers.
  4. `DendriticPlasticBlock` / `DendriticPlasticSystem` : Ours — 100% `torch.no_grad()`
     through all frozen backbone layers, calibrated via forward-only JVP probing (zero
     `.backward()` ever), storing apical operators strictly in compact low-rank factored
     form `(alpha * I + A @ B^T)` and per-head `(A_h, B_h)` of O(M * H * d * r_p) memory
     (eliminating O(M * H * d^2) static memory blow-up), paired with O(1)-memory readout
     attention routing, dendritic plateau gain stabilization, local homeostatic damping,
     and Fusi cascade energy-fuse consolidation.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Analytical derivatives (100% backprop-free local rules)
# ---------------------------------------------------------------------------

def silu_and_grad(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return SiLU(x) and analytical derivative dSiLU/dx without autograd."""
    sig = torch.sigmoid(x)
    act = x * sig
    grad = sig * (1.0 + x * (1.0 - sig))
    return act, grad


def norm_vjp(
    x: torch.Tensor,
    e_out: torch.Tensor,
    norm_mod: nn.Module,
) -> torch.Tensor:
    """Exact analytical VJP through LayerNorm, standard RMSNorm, or Gemma (1+w) RMSNorm."""
    orig_dtype = x.dtype
    xf = x.float()
    ef = e_out.float()
    eps = float(getattr(norm_mod, "eps", getattr(norm_mod, "variance_epsilon", 1e-6)))
    w = getattr(norm_mod, "weight", None)
    wf = w.float() if w is not None else None

    if isinstance(norm_mod, nn.LayerNorm):
        mu = xf.mean(dim=-1, keepdim=True)
        var = (xf - mu).pow(2).mean(dim=-1, keepdim=True)
        inv_std = torch.rsqrt(var + eps)
        x_hat = (xf - mu) * inv_std
        dy_g = ef * wf if wf is not None else ef
        mean1 = dy_g.mean(dim=-1, keepdim=True)
        mean2 = (dy_g * x_hat).mean(dim=-1, keepdim=True)
        return ((dy_g - mean1 - x_hat * mean2) * inv_std).to(orig_dtype)

    # RMSNorm family (LlamaRMSNorm, Qwen2RMSNorm, GemmaRMSNorm / Gemma3RMSNorm)
    cls_name = norm_mod.__class__.__name__.lower()
    if wf is not None:
        eff_w = (1.0 + wf) if "gemma" in cls_name else wf
        dy_g = ef * eff_w
    else:
        dy_g = ef
    ms = xf.pow(2).mean(dim=-1, keepdim=True)
    inv_rms = torch.rsqrt(ms + eps)
    x_hat = xf * inv_rms
    proj = (dy_g * x_hat).mean(dim=-1, keepdim=True)
    return ((dy_g - x_hat * proj) * inv_rms).to(orig_dtype)


def layernorm_vjp(
    x: torch.Tensor,
    e_out: torch.Tensor,
    ln: nn.Module,
) -> torch.Tensor:
    """Backward-compatible alias for `norm_vjp` (supports LayerNorm & RMSNorm)."""
    return norm_vjp(x, e_out, ln)


# ---------------------------------------------------------------------------
# Shared Sparse Subunit Gating & Fusi Consolidation Helper
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_fusi_subunit_mask(
    h: torch.Tensor,
    u: torch.Tensor,
    sparse_topk: int,
    fusi_fuse_enabled: bool,
    unit_anchored: torch.Tensor,
    unit_anchor_keys: torch.Tensor,
    unit_hardness: torch.Tensor,
    train_mode: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute identical top-k dendritic subunit mask for both Dendritic and FullBackprop+Fusi."""
    h_ctx = (h.mean(dim=1) if h.ndim == 3 else h).float()  # (B, d)
    h_norm = F.normalize(h_ctx, dim=-1)
    scores = (u.abs().mean(dim=1) if u.ndim == 3 else u.abs()).float()  # (B, r)

    if fusi_fuse_enabled and unit_anchored.any():
        k_norm = F.normalize(unit_anchor_keys.float(), dim=-1)  # (r, d)
        sim = torch.matmul(h_norm, k_norm.t())  # (B, r)
        anchored_f = unit_anchored.float().unsqueeze(0)  # (1, r)
        res_gate = torch.sigmoid((sim - 0.55) * 14.0)
        scores = scores * (1.0 - anchored_f) + (scores + 0.5) * anchored_f * res_gate
        if train_mode:
            uncons = (1.0 / (1.0 + 0.8 * unit_hardness.float())).unsqueeze(0)
            scores = scores * (anchored_f * res_gate + (1.0 - anchored_f) * uncons)

    topk_idx = torch.topk(scores, k=sparse_topk, dim=-1).indices
    mask_2d = torch.zeros_like(scores)
    mask_2d.scatter_(-1, topk_idx, 1.0)
    mask = (mask_2d.unsqueeze(1) if h.ndim == 3 else mask_2d).to(u.dtype)
    return mask, h_ctx.mean(dim=0).detach()


# ---------------------------------------------------------------------------
# Shared Basal Bottleneck (Zero-Init Residual Safety, bias=False on W_up)
# ---------------------------------------------------------------------------

class LowRankBasalAdapter(nn.Module):
    """Parameter-matched low-rank bottleneck: W_up @ (SiLU(W_down @ h) * mask).

    Supports optional Fusi cascade + sparse top-k subunit gating so `FullBackpropAdapter`
    can be evaluated under identical continual-learning mechanics as `DendriticPlasticBlock`.
    """

    def __init__(
        self,
        d_model: int,
        rank: int,
        init_scale: float = 0.08,
        fusi_fuse_enabled: bool = False,
        sparse_topk: Optional[int] = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.rank = rank
        self.fusi_fuse_enabled = fusi_fuse_enabled
        self.sparse_topk = sparse_topk

        self.w_down = nn.Parameter(torch.empty(rank, d_model))
        self.w_up = nn.Parameter(torch.zeros(d_model, rank))
        if rank <= d_model:
            nn.init.orthogonal_(self.w_down)
            self.w_down.data.mul_(init_scale * math.sqrt(d_model / max(1, rank)))
        else:
            nn.init.normal_(self.w_down, mean=0.0, std=init_scale / math.sqrt(d_model))

        # Identical Fusi consolidation buffers when enabled
        if fusi_fuse_enabled:
            self.register_buffer("unit_hardness", torch.zeros(rank))
            self.register_buffer("unit_activity_acc", torch.zeros(rank))
            self.register_buffer("unit_activity_steps", torch.tensor(0.0))
            self.register_buffer("unit_anchor_keys", torch.zeros(rank, d_model))
            self.register_buffer("unit_anchored", torch.zeros(rank, dtype=torch.bool))
            self._last_h_ctx: Optional[torch.Tensor] = None

    def forward(self, h: torch.Tensor, train_mode: bool = False) -> torch.Tensor:
        u = F.linear(h, self.w_down)
        a = F.silu(u)
        if self.sparse_topk is not None and self.sparse_topk < self.rank and self.fusi_fuse_enabled:
            mask, mean_ctx = compute_fusi_subunit_mask(
                h=h.detach(),
                u=u.detach(),
                sparse_topk=self.sparse_topk,
                fusi_fuse_enabled=self.fusi_fuse_enabled,
                unit_anchored=self.unit_anchored,
                unit_anchor_keys=self.unit_anchor_keys,
                unit_hardness=self.unit_hardness,
                train_mode=train_mode,
            )
            a = a * mask
            if train_mode:
                self._last_h_ctx = mean_ctx
                with torch.no_grad():
                    act_energy = a.detach().float().pow(2).mean(dim=(0, 1)) if a.ndim == 3 else a.detach().float().pow(2).mean(dim=0)
                    self.unit_activity_acc.add_(act_energy.to(self.unit_activity_acc.dtype))
                    self.unit_activity_steps.add_(1.0)
        return F.linear(a, self.w_up)

    @torch.no_grad()
    def consolidate_fusi(self, strength: float = 10.0) -> None:
        if not self.fusi_fuse_enabled or self.unit_activity_steps.item() <= 0:
            return
        mean_act = self.unit_activity_acc.float() / self.unit_activity_steps.float().clamp(min=1.0)
        w_up_norm = self.w_up.data.float().pow(2).sum(dim=0).sqrt()
        importance = mean_act * (w_up_norm + 1e-4)
        unanchored = ~self.unit_anchored
        if unanchored.any():
            imp_new = importance * unanchored.float()
            k_cons = self.sparse_topk if self.sparse_topk is not None else max(1, self.rank // 4)
            k_cons = min(k_cons, int(unanchored.sum().item()))
            top_ids = torch.topk(imp_new, k=k_cons).indices
            self.unit_hardness[top_ids] += strength
            if self._last_h_ctx is not None:
                self.unit_anchor_keys[top_ids] = self._last_h_ctx.to(
                    device=self.unit_anchor_keys.device, dtype=self.unit_anchor_keys.dtype
                ).unsqueeze(0)
                self.unit_anchored[top_ids] = True
        else:
            max_imp = importance.max().clamp(min=1e-8)
            self.unit_hardness.add_(strength * (importance / max_imp).to(self.unit_hardness.dtype))
        self.unit_activity_acc.zero_()
        self.unit_activity_steps.zero_()


# ---------------------------------------------------------------------------
# Frozen Transformer Backbone (Standard Pre-LN MHA + SiLU FFN)
# ---------------------------------------------------------------------------

class FrozenTransformerLayer(nn.Module):
    """Single Pre-LN Multi-Head Self-Attention + FFN Transformer block."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, res_scale: float = 1.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.res_scale = res_scale

        self.ln1 = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.ln2 = nn.LayerNorm(d_model)
        self.ff_in = nn.Linear(d_model, d_ff, bias=False)
        self.ff_out = nn.Linear(d_ff, d_model, bias=False)

        with torch.no_grad():
            self.o_proj.weight.mul_(res_scale)
            self.ff_out.weight.mul_(res_scale)

    def forward(
        self,
        h: torch.Tensor,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        bsz, seq_len, d = h.shape
        x = self.ln1(h)
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = F.softmax(scores, dim=-1)  # (B, H, T, T)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, d)
        h = h + self.o_proj(ctx)

        x2 = self.ln2(h)
        h = h + self.ff_out(F.silu(self.ff_in(x2)))

        if return_attn:
            return h, attn
        return h, None


class FrozenTransformerBackbone(nn.Module):
    """Deep L-layer frozen Transformer with optional intermediate adapter injection."""

    def __init__(
        self,
        n_layers: int,
        d_model: int,
        n_heads: int = 4,
        d_ff: Optional[int] = None,
        n_classes: int = 4,
        seed: int = 42,
    ):
        super().__init__()
        self.n_layers = n_layers
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_ff = d_ff if d_ff is not None else d_model * 2
        self.n_classes = n_classes

        res_scale = 1.0 / math.sqrt(max(1.0, float(n_layers)))
        self.layers = nn.ModuleList([
            FrozenTransformerLayer(d_model, n_heads, self.d_ff, res_scale=res_scale)
            for _ in range(n_layers)
        ])
        self.final_ln = nn.LayerNorm(d_model)
        self.readout_head = nn.Linear(d_model, n_classes, bias=False)

    def freeze_backbone(self, freeze_head: bool = True) -> None:
        for p in self.layers.parameters():
            p.requires_grad_(False)
        for p in self.final_ln.parameters():
            p.requires_grad_(False)
        if freeze_head:
            for p in self.readout_head.parameters():
                p.requires_grad_(False)

    def forward_from_layer(
        self,
        h: torch.Tensor,
        start_layer: int,
        apply_final_ln: bool = False,
    ) -> torch.Tensor:
        for idx in range(start_layer + 1, self.n_layers):
            h, _ = self.layers[idx](h, return_attn=False)
        return self.final_ln(h) if apply_final_ln else h

    def forward(
        self,
        x: torch.Tensor,
        adapters: Optional[Dict[int, nn.Module]] = None,
        return_pre_ln: bool = False,
        train_mode: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        h = x
        for idx, layer in enumerate(self.layers):
            h, _ = layer(h, return_attn=False)
            if adapters is not None and idx in adapters:
                ad = adapters[idx]
                if isinstance(ad, LowRankBasalAdapter):
                    h = h + ad(h, train_mode=train_mode)
                else:
                    h = h + ad(h)
        h_final = self.final_ln(h)
        logits = self.readout_head(h_final[:, -1, :])
        if return_pre_ln:
            return logits, h
        return logits


# ---------------------------------------------------------------------------
# Frozen Vector-Stage Transport Backbone (Test C: Real Gemma-3-1B Cache)
# ---------------------------------------------------------------------------

class FrozenResidualStage(nn.Module):
    """Frozen nonlinear inter-layer residual transport surrogate (e.g. Gemma layer 4->8)."""

    def __init__(self, d_model: int, hidden_dim: int = 384):
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, hidden_dim, bias=True)
        self.fc2 = nn.Linear(hidden_dim, d_model, bias=True)
        self.skip = nn.Linear(d_model, d_model, bias=True)
        nn.init.eye_(self.skip.weight)
        nn.init.zeros_(self.skip.bias)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.skip(h) + self.fc2(F.silu(self.fc1(self.ln(h))))


class FrozenVectorTransportBackbone(nn.Module):
    """Multi-stage frozen vector transport stack fitted on Gemma-3 `self_general`."""

    def __init__(self, d_model: int, n_stages: int = 4, n_classes: int = 8, hidden_dim: int = 384):
        super().__init__()
        self.n_layers = n_stages
        self.d_model = d_model
        self.n_classes = n_classes
        self.stages = nn.ModuleList([
            FrozenResidualStage(d_model, hidden_dim=hidden_dim) for _ in range(n_stages)
        ])
        self.final_ln = nn.LayerNorm(d_model)
        self.readout_head = nn.Linear(d_model, n_classes, bias=False)

    def freeze_backbone(self, freeze_head: bool = True) -> None:
        for p in self.stages.parameters():
            p.requires_grad_(False)
        for p in self.final_ln.parameters():
            p.requires_grad_(False)
        if freeze_head:
            for p in self.readout_head.parameters():
                p.requires_grad_(False)

    def forward_from_layer(
        self,
        h: torch.Tensor,
        start_layer: int,
        apply_final_ln: bool = False,
    ) -> torch.Tensor:
        for idx in range(start_layer + 1, self.n_layers):
            h = self.stages[idx](h)
        return self.final_ln(h) if apply_final_ln else h

    def forward(
        self,
        x: torch.Tensor,
        adapters: Optional[Dict[int, nn.Module]] = None,
        return_pre_ln: bool = False,
        train_mode: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        h = x
        for idx, stage in enumerate(self.stages):
            h = stage(h)
            if adapters is not None and idx in adapters:
                ad = adapters[idx]
                if isinstance(ad, LowRankBasalAdapter):
                    h = h + ad(h, train_mode=train_mode)
                else:
                    h = h + ad(h)
        h_final = self.final_ln(h)
        logits = self.readout_head(h_final)
        if return_pre_ln:
            return logits, h
        return logits


# ---------------------------------------------------------------------------
# Baseline 1: FullBackpropAdapter (Plain OR Fair + Fusi Fuse Control!)
# ---------------------------------------------------------------------------

class FullBackpropAdapter(nn.Module):
    """Multi-layer low-rank adapters trained via full global `.backward()`.

    When `fusi_fuse_enabled=True`, applies the EXACT same sparse top-k subunit
    gating, `unit_anchor_keys`, Fusi energy-fuse soft-thresholding, and metaplastic
    cascade damping as `DendriticPlasticBlock` — enabling 100% apples-to-apples
    continual-learning comparisons against global backpropagation!
    """

    def __init__(
        self,
        backbone: nn.Module,
        adapter_layers: Sequence[int],
        rank: int = 16,
        lr: float = 3e-3,
        weight_decay: float = 1e-4,
        init_scale: float = 0.08,
        fusi_fuse_enabled: bool = False,
        fusi_tau_base: float = 0.0,
        fusi_tau_scale: float = 0.02,
        fusi_kappa: float = 8.0,
        sparse_topk: Optional[int] = None,
    ):
        super().__init__()
        self.backbone = backbone
        self.adapter_layers = tuple(adapter_layers)
        self.d_model = backbone.d_model
        self.rank = rank
        self.lr = lr
        self.weight_decay = weight_decay
        self.fusi_fuse_enabled = fusi_fuse_enabled
        self.fusi_tau_base = fusi_tau_base
        self.fusi_tau_scale = fusi_tau_scale
        self.fusi_kappa = fusi_kappa

        self.adapters = nn.ModuleDict({
            str(l): LowRankBasalAdapter(
                self.d_model,
                rank,
                init_scale=init_scale,
                fusi_fuse_enabled=fusi_fuse_enabled,
                sparse_topk=sparse_topk,
            )
            for l in self.adapter_layers
        })
        if not fusi_fuse_enabled:
            self.optimizer = torch.optim.AdamW(
                self.adapters.parameters(), lr=lr, weight_decay=weight_decay
            )
            self._fusi_opt: Optional[Dict[str, Dict[str, torch.Tensor]]] = None
        else:
            self.optimizer = None
            # Identical decoupled per-block AdamW-Fuse moment state as DendriticPlasticBlock
            self._fusi_step: Dict[str, int] = {str(l): 0 for l in self.adapter_layers}
            self._fusi_opt = {}
            for k, ad in self.adapters.items():
                self._fusi_opt[k] = {
                    "m_down": torch.zeros_like(ad.w_down.data),
                    "v_down": torch.zeros_like(ad.w_down.data),
                    "m_up": torch.zeros_like(ad.w_up.data),
                    "v_up": torch.zeros_like(ad.w_up.data),
                }

    def count_trainable_params(self) -> int:
        return sum(p.numel() for p in self.adapters.parameters())

    def _adapter_map(self) -> Dict[int, nn.Module]:
        return {int(k): v for k, v in self.adapters.items()}

    def forward(self, x: torch.Tensor, train_mode: bool = False) -> torch.Tensor:
        return self.backbone(x, adapters=self._adapter_map(), train_mode=train_mode)

    def train_step(self, x: torch.Tensor, y: torch.Tensor) -> float:
        if not self.fusi_fuse_enabled:
            self.optimizer.zero_grad(set_to_none=True)
            logits = self.forward(x, train_mode=True)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.adapters.parameters(), max_norm=5.0)
            self.optimizer.step()
            return float(loss.item())

        # Fair FullBackprop + Fusi Fuse path: exact global autograd + identical Fusi update
        for p in self.adapters.parameters():
            p.grad = None
        logits = self.forward(x, train_mode=True)
        loss = F.cross_entropy(logits, y)
        loss.backward()

        with torch.no_grad():
            b1, b2, eps = 0.9, 0.999, 1e-8
            for k, ad in self.adapters.items():
                gd = ad.w_down.grad
                gu = ad.w_up.grad
                if gd is None or gu is None:
                    continue
                gnorm = torch.sqrt(gu.pow(2).sum() + gd.pow(2).sum()).clamp(min=1e-8)
                if gnorm > 5.0:
                    scale = 5.0 / gnorm
                    gu = gu * scale
                    gd = gd * scale

                tau = self.fusi_tau_base + self.fusi_tau_scale * ad.unit_hardness
                damp = 1.0 / (1.0 + self.fusi_kappa * ad.unit_hardness)
                gu = torch.sign(gu) * F.relu(gu.abs() - tau.unsqueeze(0))
                gd = torch.sign(gd) * F.relu(gd.abs() - tau.unsqueeze(1))
                wd_down_mask = (ad.unit_hardness < 0.5).float().unsqueeze(1)
                wd_up_mask = (ad.unit_hardness < 0.5).float().unsqueeze(0)

                self._fusi_step[k] += 1
                st = self._fusi_opt[k]
                if st["m_down"].device != ad.w_down.device:
                    for sk in list(st.keys()):
                        st[sk] = st[sk].to(device=ad.w_down.device, dtype=torch.float32)
                gd_f, gu_f = gd.float(), gu.float()
                bc1 = 1.0 - b1 ** self._fusi_step[k]
                bc2 = 1.0 - b2 ** self._fusi_step[k]

                ad.w_down.data.add_(ad.w_down.data * wd_down_mask.to(ad.w_down.dtype), alpha=-self.lr * self.weight_decay)
                st["m_down"].mul_(b1).add_(gd_f, alpha=1.0 - b1)
                st["v_down"].mul_(b2).addcmul_(gd_f, gd_f, value=1.0 - b2)
                step_d = (st["m_down"] / bc1) / ((st["v_down"] / bc2).sqrt().add_(eps))
                ad.w_down.data.add_((step_d * damp.float().unsqueeze(1)).to(ad.w_down.dtype), alpha=-self.lr)

                ad.w_up.data.add_(ad.w_up.data * wd_up_mask.to(ad.w_up.dtype), alpha=-self.lr * self.weight_decay)
                st["m_up"].mul_(b1).add_(gu_f, alpha=1.0 - b1)
                st["v_up"].mul_(b2).addcmul_(gu_f, gu_f, value=1.0 - b2)
                step_u = (st["m_up"] / bc1) / ((st["v_up"] / bc2).sqrt().add_(eps))
                ad.w_up.data.add_((step_u * damp.float().unsqueeze(0)).to(ad.w_up.dtype), alpha=-self.lr)

        return float(loss.item())

    @torch.no_grad()
    def consolidate_fusi(self, strength: float = 10.0) -> None:
        if not self.fusi_fuse_enabled:
            return
        for k, ad in self.adapters.items():
            ad.consolidate_fusi(strength=strength)
            self._fusi_step[k] = 0
            for buf in self._fusi_opt[k].values():
                buf.zero_()


# ---------------------------------------------------------------------------
# Baseline 2: LastLayerOnlyAdapter (Matched-Param O(1)-Memory Final Layer)
# ---------------------------------------------------------------------------

class LastLayerOnlyAdapter(nn.Module):
    """Places the full parameter budget (M * rank) strictly at the final layer L-1."""

    def __init__(
        self,
        backbone: nn.Module,
        adapter_layers: Sequence[int],
        rank: int = 16,
        lr: float = 3e-3,
        weight_decay: float = 1e-4,
        init_scale: float = 0.08,
    ):
        super().__init__()
        self.backbone = backbone
        self.d_model = backbone.d_model
        self.total_rank = rank * len(adapter_layers)
        self.adapter = LowRankBasalAdapter(self.d_model, self.total_rank, init_scale=init_scale)
        self.optimizer = torch.optim.AdamW(self.adapter.parameters(), lr=lr, weight_decay=weight_decay)

    def count_trainable_params(self) -> int:
        return sum(p.numel() for p in self.adapter.parameters())

    def _backbone_final_pre_ln(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            h = x
            if hasattr(self.backbone, "layers"):
                for layer in self.backbone.layers:
                    h, _ = layer(h, return_attn=False)
            else:
                for stage in self.backbone.stages:
                    h = stage(h)
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_last = self._backbone_final_pre_ln(x)
        h_adapted = h_last + self.adapter(h_last)
        h_final = self.backbone.final_ln(h_adapted)
        if h_final.ndim == 3:
            return self.backbone.readout_head(h_final[:, -1, :])
        return self.backbone.readout_head(h_final)

    def train_step(self, x: torch.Tensor, y: torch.Tensor) -> float:
        self.optimizer.zero_grad(set_to_none=True)
        logits = self.forward(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.adapter.parameters(), max_norm=5.0)
        self.optimizer.step()
        return float(loss.item())


# ---------------------------------------------------------------------------
# Baseline 3: ForwardSPSA_Adapter (Backprop-Free Zero-Order MeZO / SPSA)
# ---------------------------------------------------------------------------

class ForwardSPSA_Adapter(nn.Module):
    """Zero-order MeZO / SPSA random perturbation across intermediate layers."""

    def __init__(
        self,
        backbone: nn.Module,
        adapter_layers: Sequence[int],
        rank: int = 16,
        lr: float = 5e-3,
        eps: float = 1e-2,
        n_probes: int = 2,
        weight_decay: float = 1e-4,
        init_scale: float = 0.08,
    ):
        super().__init__()
        self.backbone = backbone
        self.adapter_layers = tuple(adapter_layers)
        self.d_model = backbone.d_model
        self.rank = rank
        self.lr = lr
        self.eps = eps
        self.n_probes = n_probes
        self.weight_decay = weight_decay

        self.adapters = nn.ModuleDict({
            str(l): LowRankBasalAdapter(self.d_model, rank, init_scale=init_scale)
            for l in self.adapter_layers
        })
        self._step = 0
        self._m: Dict[str, torch.Tensor] = {}
        self._v: Dict[str, torch.Tensor] = {}
        for name, p in self.adapters.named_parameters():
            self._m[name] = torch.zeros_like(p.data)
            self._v[name] = torch.zeros_like(p.data)

    def count_trainable_params(self) -> int:
        return sum(p.numel() for p in self.adapters.parameters())

    def _adapter_map(self) -> Dict[int, nn.Module]:
        return {int(k): v for k, v in self.adapters.items()}

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x, adapters=self._adapter_map())

    @torch.no_grad()
    def train_step(self, x: torch.Tensor, y: torch.Tensor) -> float:
        params = list(self.adapters.named_parameters())
        amap = self._adapter_map()
        grad_accum = {name: torch.zeros_like(p.data) for name, p in params}
        base_loss = 0.0

        for _ in range(self.n_probes):
            zs = {name: torch.randn_like(p.data) for name, p in params}
            for name, p in params:
                p.data.add_(zs[name], alpha=self.eps)
            loss_pos = float(F.cross_entropy(self.backbone(x, adapters=amap), y).item())
            for name, p in params:
                p.data.add_(zs[name], alpha=-2.0 * self.eps)
            loss_neg = float(F.cross_entropy(self.backbone(x, adapters=amap), y).item())
            for name, p in params:
                p.data.add_(zs[name], alpha=self.eps)

            proj_grad = (loss_pos - loss_neg) / (2.0 * self.eps)
            base_loss += 0.5 * (loss_pos + loss_neg)
            for name, _ in params:
                grad_accum[name].add_(zs[name], alpha=proj_grad / self.n_probes)

        self._step += 1
        b1, b2, eps_opt = 0.9, 0.999, 1e-8
        bc1 = 1.0 - b1 ** self._step
        bc2 = 1.0 - b2 ** self._step
        for name, p in params:
            if self._m[name].device != p.device:
                self._m[name] = self._m[name].to(device=p.device, dtype=torch.float32)
                self._v[name] = self._v[name].to(device=p.device, dtype=torch.float32)
            p.data.mul_(1.0 - self.lr * self.weight_decay)
            g = grad_accum[name].float()
            self._m[name].mul_(b1).add_(g, alpha=1.0 - b1)
            self._v[name].mul_(b2).addcmul_(g, g, value=1.0 - b2)
            m_hat = self._m[name] / bc1
            v_hat = self._v[name] / bc2
            p.data.add_((m_hat / v_hat.sqrt().add_(eps_opt)).to(p.dtype), alpha=-self.lr)

        return base_loss / max(1, self.n_probes)


# ---------------------------------------------------------------------------
# Ours: DendriticPlasticBlock (Low-Rank Factored Apical Operators!)
# ---------------------------------------------------------------------------

class DendriticPlasticBlock(nn.Module):
    """Single two-compartment cortical pyramidal dendritic plasticity block.

    Apical Storage Innovation (Round-2 Fix):
      Instead of dense O(H * d^2) feedback matrices, apical transport operators are
      stored strictly in compact low-rank SVD-factored form:
        - Same-token operator : J_self = alpha * I + P_self_A @ P_self_B^T
                                where P_self_A, P_self_B in R^{d x r_self}
        - Per-head cross-token: J_cross^{(h)} = P_cross_A[h] @ P_cross_B[h]^T
                                where P_cross_A, P_cross_B in R^{H x d x r_cross}
      Final layer (L-1) requires ZERO apical factor buffers (exact alpha = 1.0 identity)!
      Total static apical storage scales as O(M * H * d * r_p) instead of O(M * H * d^2).
    """

    def __init__(
        self,
        d_model: int,
        rank: int = 16,
        apical_mode: str = "proton_aligned",
        lr: float = 3e-3,
        weight_decay: float = 1e-4,
        homeo_lambda: float = 1e-4,
        plateau_norm: bool = True,
        fusi_fuse_enabled: bool = False,
        fusi_tau_base: float = 0.0,
        fusi_tau_scale: float = 0.02,
        fusi_kappa: float = 8.0,
        sparse_topk: Optional[int] = None,
        init_scale: float = 0.08,
    ):
        super().__init__()
        self.d_model = d_model
        self.rank = rank
        self.apical_mode = apical_mode
        self.lr = lr
        self.weight_decay = weight_decay
        self.homeo_lambda = homeo_lambda
        self.plateau_norm = plateau_norm
        self.fusi_fuse_enabled = fusi_fuse_enabled
        self.fusi_tau_base = fusi_tau_base
        self.fusi_tau_scale = fusi_tau_scale
        self.fusi_kappa = fusi_kappa
        self.sparse_topk = sparse_topk

        # Basal synaptic weights (exact parameter match to LowRankBasalAdapter)
        self.w_down = nn.Parameter(torch.empty(rank, d_model), requires_grad=False)
        self.w_up = nn.Parameter(torch.zeros(d_model, rank), requires_grad=False)
        if rank <= d_model:
            nn.init.orthogonal_(self.w_down)
            self.w_down.data.mul_(init_scale * math.sqrt(d_model / max(1, rank)))
        else:
            nn.init.normal_(self.w_down, mean=0.0, std=init_scale / math.sqrt(d_model))

        # Compact Low-Rank Factored Apical Transport State (ZERO unused dense d x d buffers!)
        self.P_self_alpha: float = 1.0
        self.P_self_A: Optional[torch.Tensor] = None       # (d, r_self)
        self.P_self_B: Optional[torch.Tensor] = None       # (d, r_self)
        self.P_cross_A: Optional[torch.Tensor] = None      # (H, d, r_cross)
        self.P_cross_B: Optional[torch.Tensor] = None      # (H, d, r_cross)
        # Only used by naive `random_dfa` ablation baseline
        self.P_rand: Optional[torch.Tensor] = None
        if apical_mode == "random_dfa":
            p_init = torch.empty(d_model, d_model)
            nn.init.orthogonal_(p_init)
            self.P_rand = p_init

        # Isolated local AdamW-Fuse buffers
        self._step = 0
        self.register_buffer("m_down", torch.zeros_like(self.w_down, dtype=torch.float32))
        self.register_buffer("v_down", torch.zeros_like(self.w_down, dtype=torch.float32))
        self.register_buffer("m_up", torch.zeros_like(self.w_up, dtype=torch.float32))
        self.register_buffer("v_up", torch.zeros_like(self.w_up, dtype=torch.float32))

        # Fusi Cascade per-subunit metaplastic consolidation state
        self.register_buffer("unit_hardness", torch.zeros(rank))
        self.register_buffer("unit_activity_acc", torch.zeros(rank))
        self.register_buffer("unit_activity_steps", torch.tensor(0.0))
        self.register_buffer("unit_anchor_keys", torch.zeros(rank, d_model))
        self.register_buffer("unit_anchored", torch.zeros(rank, dtype=torch.bool))
        self._last_h_ctx: Optional[torch.Tensor] = None

        # Dimensionless plateau gain ratio EMA: E[g_rms / top_rms]
        self.register_buffer("gain_ratio_ema", torch.tensor(0.0))

        # Local cached basal state (O(1) wrt backbone depth L)
        self._cache: Optional[Dict[str, torch.Tensor]] = None

    def count_trainable_params(self) -> int:
        return self.w_down.numel() + self.w_up.numel()

    def clear_cache(self) -> None:
        self._cache = None

    def cached_memory_bytes(self) -> int:
        if self._cache is None:
            return 0
        seen = set()
        total = 0
        for t in self._cache.values():
            if isinstance(t, torch.Tensor):
                ptr = t.untyped_storage().data_ptr()
                if ptr not in seen:
                    seen.add(ptr)
                    total += t.numel() * t.element_size()
        return total

    def static_apical_memory_bytes(self) -> int:
        """Exact static byte footprint of this block's apical feedback buffers."""
        total = 0
        for t in (self.P_self_A, self.P_self_B, self.P_cross_A, self.P_cross_B, self.P_rand):
            if isinstance(t, torch.Tensor):
                total += t.numel() * t.element_size()
        return total

    def _apply(self, fn):
        # Parameters (`w_down`, `w_up`) follow `fn` (including .half()/.bfloat16()), while all optimizer
        # moments, Fusi EMA buffers, and apical JVP factors stay strictly fp32 across device moves!
        cur_dev = self.m_down.device
        target_dev = fn(torch.zeros(1, device=cur_dev, dtype=torch.float32)).device
        for k, param in self._parameters.items():
            if param is not None:
                with torch.no_grad():
                    param_applied = fn(param.data)
                out_param = nn.Parameter(param_applied, param.requires_grad)
                self._parameters[k] = out_param
                if param.grad is not None:
                    with torch.no_grad():
                        grad_applied = fn(param.grad.data)
                    out_param.grad = grad_applied.requires_grad_(param.grad.requires_grad)
        for k, buf in self._buffers.items():
            if buf is not None:
                self._buffers[k] = buf.to(
                    device=target_dev,
                    dtype=torch.float32 if buf.is_floating_point() else buf.dtype,
                )
        for attr in ("P_self_A", "P_self_B", "P_cross_A", "P_cross_B", "P_rand", "_last_h_ctx"):
            val = getattr(self, attr, None)
            if isinstance(val, torch.Tensor):
                setattr(
                    self,
                    attr,
                    val.to(device=target_dev, dtype=torch.float32 if val.is_floating_point() else val.dtype),
                )
        if self._cache is not None:
            self._cache = {k: v.to(device=target_dev) for k, v in self._cache.items()}
        return self

    def get_extra_state(self) -> Dict[str, object]:
        return {
            "P_self_alpha": float(self.P_self_alpha),
            "P_self_A": self.P_self_A.detach().cpu() if self.P_self_A is not None else None,
            "P_self_B": self.P_self_B.detach().cpu() if self.P_self_B is not None else None,
            "P_cross_A": self.P_cross_A.detach().cpu() if self.P_cross_A is not None else None,
            "P_cross_B": self.P_cross_B.detach().cpu() if self.P_cross_B is not None else None,
            "P_rand": self.P_rand.detach().cpu() if self.P_rand is not None else None,
            "last_h_ctx": self._last_h_ctx.detach().cpu() if self._last_h_ctx is not None else None,
            "opt_step": int(self._step),
        }

    def set_extra_state(self, state: Dict[str, object]) -> None:
        if not state:
            return
        dev = self.w_down.device
        self.P_self_alpha = float(state.get("P_self_alpha", 1.0))
        self._step = int(state.get("opt_step", 0))
        for attr, key in (
            ("P_self_A", "P_self_A"),
            ("P_self_B", "P_self_B"),
            ("P_cross_A", "P_cross_A"),
            ("P_cross_B", "P_cross_B"),
            ("P_rand", "P_rand"),
            ("_last_h_ctx", "last_h_ctx"),
        ):
            t = state.get(key)
            setattr(self, attr, t.to(device=dev, dtype=torch.float32).contiguous() if isinstance(t, torch.Tensor) else None)

    @torch.no_grad()
    def set_factored_self_transport(
        self,
        alpha: float,
        A: Optional[torch.Tensor],
        B: Optional[torch.Tensor],
    ) -> None:
        self.P_self_alpha = float(alpha)
        self.P_self_A = A.contiguous() if A is not None else None
        self.P_self_B = B.contiguous() if B is not None else None

    @torch.no_grad()
    def set_factored_cross_transport(
        self,
        A_heads: Optional[torch.Tensor],
        B_heads: Optional[torch.Tensor],
    ) -> None:
        self.P_cross_A = A_heads.contiguous() if A_heads is not None else None
        self.P_cross_B = B_heads.contiguous() if B_heads is not None else None

    @torch.no_grad()
    def basal_forward(
        self,
        h: torch.Tensor,
        cache_for_update: bool = False,
        train_mode: bool = False,
    ) -> torch.Tensor:
        """Compute basal compartment response b = W_up @ (SiLU(W_down @ h) * mask)."""
        u = F.linear(h, self.w_down)
        a, act_grad = silu_and_grad(u)

        if self.sparse_topk is not None and self.sparse_topk < self.rank:
            mask, mean_ctx = compute_fusi_subunit_mask(
                h=h,
                u=u,
                sparse_topk=self.sparse_topk,
                fusi_fuse_enabled=self.fusi_fuse_enabled,
                unit_anchored=self.unit_anchored,
                unit_anchor_keys=self.unit_anchor_keys,
                unit_hardness=self.unit_hardness,
                train_mode=train_mode,
            )
            a = a * mask
            act_grad = act_grad * mask
            if cache_for_update and train_mode and self.fusi_fuse_enabled:
                self._last_h_ctx = mean_ctx

        b = F.linear(a, self.w_up)

        if cache_for_update:
            self._cache = {
                "h_in": h.detach(),
                "a_act": a.detach(),
                "act_grad": act_grad.detach(),
                "b_out": b.detach(),
            }
            if train_mode and self.fusi_fuse_enabled:
                act_energy = a.float().pow(2).mean(dim=(0, 1)) if a.ndim == 3 else a.float().pow(2).mean(dim=0)
                self.unit_activity_acc.add_(act_energy)
                self.unit_activity_steps.add_(1.0)
        return b

    @torch.no_grad()
    def _apply_self_apical(self, e: torch.Tensor) -> torch.Tensor:
        """Apply factored same-token apical operator: e @ (alpha * I + A @ B^T)."""
        if self.apical_mode == "random_dfa" and self.P_rand is not None:
            return torch.matmul(e, self.P_rand.to(device=e.device, dtype=e.dtype).t())
        out = e * self.P_self_alpha
        if self.P_self_A is not None and self.P_self_B is not None:
            # e: (..., d), A: (d, r_s), B: (d, r_s) -> (e @ A) @ B^T
            pa = self.P_self_A.to(device=e.device, dtype=e.dtype)
            pb = self.P_self_B.to(device=e.device, dtype=e.dtype)
            low = torch.matmul(e, pa)
            out = out + torch.matmul(low, pb.t())
        return out

    @torch.no_grad()
    def compute_apical_error(
        self,
        e_top: torch.Tensor,
        readout_attn_heads: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Project top-down surprise e_top via compact low-rank factored apical operators."""
        if e_top.ndim == 2:
            g_hat = self._apply_self_apical(e_top)
        else:
            # Same-token pathway
            g_hat = self._apply_self_apical(e_top)

            # Per-head low-rank factored cross-token attention-routed pathway
            if (
                self.apical_mode == "proton_aligned"
                and readout_attn_heads is not None
                and self.P_cross_A is not None
                and self.P_cross_B is not None
            ):
                pca = self.P_cross_A.to(device=e_top.device, dtype=e_top.dtype)
                pcb = self.P_cross_B.to(device=e_top.device, dtype=e_top.dtype)
                ro_h = readout_attn_heads.to(device=e_top.device, dtype=e_top.dtype)
                e_ro = e_top[:, -1, :]  # (B, d)
                # (B, d) x (H, d, r_c) -> (B, H, r_c) -> (B, H, d)
                z = torch.einsum("bd,hdr->bhr", e_ro, pca)
                head_proj = torch.einsum("bhr,hdr->bhd", z, pcb)
                # (B, H, T) x (B, H, d) -> (B, T, d)
                g_cross = torch.einsum("bht,bhd->btd", ro_h, head_proj)
                g_hat = g_hat + g_cross

        # Local homeostatic trust-region damping
        if self._cache is not None and self.homeo_lambda > 0.0:
            g_hat = g_hat + self.homeo_lambda * self._cache["b_out"]

        # Dendritic plateau gain stabilization (dimensionless gain ratio EMA in fp32)
        if self.plateau_norm:
            top_rms_val = float(e_top.float().pow(2).mean().sqrt().item())
            if top_rms_val > 1e-7:
                g_rms_val = max(float(g_hat.float().pow(2).mean().sqrt().item()), 1e-8)
                inst_ratio = min(max(g_rms_val / top_rms_val, 1e-4), 1e4)
                if self.gain_ratio_ema.item() <= 0.0:
                    self.gain_ratio_ema.fill_(inst_ratio)
                else:
                    self.gain_ratio_ema.mul_(0.95).add_(inst_ratio, alpha=0.05)
                r = self.gain_ratio_ema.item()
                if r < 0.2:
                    g_hat = g_hat * (0.2 / r)
                elif r > 5.0:
                    g_hat = g_hat * (5.0 / r)

        return g_hat

    @torch.no_grad()
    def local_plasticity_step(
        self,
        e_top: torch.Tensor,
        readout_attn_heads: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute analytical local three-factor gradients and apply decoupled AdamW-Fuse."""
        assert self._cache is not None, "basal_forward(..., cache_for_update=True) must run first"
        h_in = self._cache["h_in"]
        a_act = self._cache["a_act"]
        act_grad = self._cache["act_grad"]

        g_hat = self.compute_apical_error(e_top, readout_attn_heads=readout_attn_heads)

        if h_in.ndim == 3:
            h_flat = h_in.reshape(-1, self.d_model)
            a_flat = a_act.reshape(-1, self.rank)
            ag_flat = act_grad.reshape(-1, self.rank)
            g_flat = g_hat.reshape(-1, self.d_model)
        else:
            h_flat = h_in
            a_flat = a_act
            ag_flat = act_grad
            g_flat = g_hat

        # Three-factor analytical local gradients in fp32 (safe for bf16/fp16 backbones!)
        h_f = h_flat.float()
        a_f = a_flat.float()
        ag_f = ag_flat.float()
        g_f = g_flat.float()
        grad_up = torch.matmul(g_f.t(), a_f)
        delta_a = torch.matmul(g_f, self.w_up.float())
        delta_u = delta_a * ag_f
        grad_down = torch.matmul(delta_u.t(), h_f)

        gnorm = torch.sqrt(grad_up.pow(2).sum() + grad_down.pow(2).sum()).clamp(min=1e-8)
        if gnorm > 5.0:
            scale = 5.0 / gnorm
            grad_up.mul_(scale)
            grad_down.mul_(scale)

        if self.fusi_fuse_enabled:
            tau = self.fusi_tau_base + self.fusi_tau_scale * self.unit_hardness
            damp = 1.0 / (1.0 + self.fusi_kappa * self.unit_hardness)
            grad_up = torch.sign(grad_up) * F.relu(grad_up.abs() - tau.unsqueeze(0))
            grad_down = torch.sign(grad_down) * F.relu(grad_down.abs() - tau.unsqueeze(1))
            lr_up_scale = damp.unsqueeze(0)
            lr_down_scale = damp.unsqueeze(1)
            wd_down_mask = (self.unit_hardness < 0.5).float().unsqueeze(1)
            wd_up_mask = (self.unit_hardness < 0.5).float().unsqueeze(0)
        else:
            lr_up_scale = 1.0
            lr_down_scale = 1.0
            wd_down_mask = 1.0
            wd_up_mask = 1.0

        self._step += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        bc1 = 1.0 - b1 ** self._step
        bc2 = 1.0 - b2 ** self._step

        wd_f = self.w_down.data.float()
        wu_f = self.w_up.data.float()

        wd_f.add_(wd_f * wd_down_mask, alpha=-self.lr * self.weight_decay)
        self.m_down.mul_(b1).add_(grad_down, alpha=1.0 - b1)
        self.v_down.mul_(b2).addcmul_(grad_down, grad_down, value=1.0 - b2)
        step_d = (self.m_down / bc1) / ((self.v_down / bc2).sqrt().add_(eps))
        wd_f.add_(step_d * lr_down_scale, alpha=-self.lr)
        self.w_down.data.copy_(wd_f.to(self.w_down.dtype))

        wu_f.add_(wu_f * wd_up_mask, alpha=-self.lr * self.weight_decay)
        self.m_up.mul_(b1).add_(grad_up, alpha=1.0 - b1)
        self.v_up.mul_(b2).addcmul_(grad_up, grad_up, value=1.0 - b2)
        step_u = (self.m_up / bc1) / ((self.v_up / bc2).sqrt().add_(eps))
        wu_f.add_(step_u * lr_up_scale, alpha=-self.lr)
        self.w_up.data.copy_(wu_f.to(self.w_up.dtype))

        self.clear_cache()
        return g_hat

    @torch.no_grad()
    def consolidate_fusi(self, strength: float = 10.0) -> None:
        if not self.fusi_fuse_enabled or self.unit_activity_steps.item() <= 0:
            return
        mean_act = self.unit_activity_acc.float() / self.unit_activity_steps.float().clamp(min=1.0)
        w_up_norm = self.w_up.data.float().pow(2).sum(dim=0).sqrt()
        importance = mean_act * (w_up_norm + 1e-4)
        unanchored = ~self.unit_anchored
        if unanchored.any():
            imp_new = importance * unanchored.float()
            k_cons = self.sparse_topk if self.sparse_topk is not None else max(1, self.rank // 4)
            k_cons = min(k_cons, int(unanchored.sum().item()))
            top_ids = torch.topk(imp_new, k=k_cons).indices
            self.unit_hardness[top_ids] += strength
            if self._last_h_ctx is not None:
                self.unit_anchor_keys[top_ids] = self._last_h_ctx.to(
                    device=self.unit_anchor_keys.device, dtype=self.unit_anchor_keys.dtype
                ).unsqueeze(0)
                self.unit_anchored[top_ids] = True
        else:
            max_imp = importance.max().clamp(min=1e-8)
            self.unit_hardness.add_(strength * (importance / max_imp))
        self.unit_activity_acc.zero_()
        self.unit_activity_steps.zero_()
        self.m_down.zero_()
        self.m_up.zero_()
        self.v_down.zero_()
        self.v_up.zero_()
        self._step = 0


# ---------------------------------------------------------------------------
# Multi-Layer Dendritic System Wrapper (Low-Rank Factored JVP Calibration)
# ---------------------------------------------------------------------------

class DendriticPlasticSystem(nn.Module):
    """Coordinates M `DendriticPlasticBlock`s across a frozen L-layer backbone.

    Key properties:
      - Forward pass runs 100% under `torch.no_grad()` through all frozen layers.
      - Calibration probes self and per-head cross-token Jacobians ONCE at init via
        forward-only finite-difference JVPs (`torch.no_grad()`) and compresses them
        into exact SVD low-rank factors `(P_self_A, P_self_B)` and `(P_cross_A, P_cross_B)`.
      - Strictly O(1) activation memory wrt depth L AND compact O(M * H * d * r_p) static
        apical buffer footprint (eliminating dense d x d blow-up).
      - Supports optional sharpness-weighted attention routing (`sharpness_weighted=True`)
        so sharp retrieval heads stand out cleanly even when all 24 layers have active
        full-scale attention mixing!
    """

    def __init__(
        self,
        backbone: nn.Module,
        adapter_layers: Sequence[int],
        rank: int = 16,
        apical_mode: str = "proton_aligned",
        lr: float = 3e-3,
        weight_decay: float = 1e-4,
        homeo_lambda: float = 1e-4,
        plateau_norm: bool = True,
        fusi_fuse_enabled: bool = False,
        fusi_tau_base: float = 0.0,
        fusi_tau_scale: float = 0.02,
        fusi_kappa: float = 8.0,
        sparse_topk: Optional[int] = None,
        sharpness_weighted: bool = True,
        init_scale: float = 0.08,
    ):
        super().__init__()
        self.backbone = backbone
        self.adapter_layers = tuple(sorted(adapter_layers))
        self.d_model = backbone.d_model
        self.rank = rank
        self.apical_mode = apical_mode
        self.sharpness_weighted = sharpness_weighted

        self.blocks = nn.ModuleDict({
            str(l): DendriticPlasticBlock(
                d_model=self.d_model,
                rank=rank,
                apical_mode=apical_mode,
                lr=lr,
                weight_decay=weight_decay,
                homeo_lambda=homeo_lambda,
                plateau_norm=plateau_norm,
                fusi_fuse_enabled=fusi_fuse_enabled,
                fusi_tau_base=fusi_tau_base,
                fusi_tau_scale=fusi_tau_scale,
                fusi_kappa=fusi_kappa,
                sparse_topk=sparse_topk,
                init_scale=init_scale,
            )
            for l in self.adapter_layers
        })

        self._readout_attn_heads: Dict[int, torch.Tensor] = {}
        self._head_gains: Optional[torch.Tensor] = None
        if hasattr(backbone, "layers"):
            self._head_gains = self._compute_frozen_head_gains()

    @torch.no_grad()
    def _compute_frozen_head_gains(self) -> torch.Tensor:
        """Compute static per-layer, per-head VO Frobenius transport gain ||W_O^h||_F * ||W_V^h||_F."""
        n_l = len(self.backbone.layers)
        n_h = self.backbone.n_heads
        hd = self.d_model // n_h
        gains = torch.zeros(n_l, n_h)
        for idx, layer in enumerate(self.backbone.layers):
            wv = layer.v_proj.weight
            wo = layer.o_proj.weight
            for h_id in range(n_h):
                s = h_id * hd
                e = (h_id + 1) * hd
                gains[idx, h_id] = wv[s:e, :].norm().item() * wo[:, s:e].norm().item()
        return gains

    def count_trainable_params(self) -> int:
        return sum(b.count_trainable_params() for b in self.blocks.values())

    def clear_step_caches(self) -> None:
        for b in self.blocks.values():
            b.clear_cache()
        self._readout_attn_heads.clear()

    def total_cached_memory_bytes(self) -> int:
        total = sum(b.cached_memory_bytes() for b in self.blocks.values())
        seen = set()
        for t in self._readout_attn_heads.values():
            ptr = t.untyped_storage().data_ptr()
            if ptr not in seen:
                seen.add(ptr)
                total += t.numel() * t.element_size()
        return total

    def total_static_apical_memory_bytes(self) -> int:
        return sum(b.static_apical_memory_bytes() for b in self.blocks.values())

    @staticmethod
    def _attention_weight_factor(ro_row: torch.Tensor, g_kh: torch.Tensor, sharpness_weighted: bool) -> torch.Tensor:
        """Compute per-(batch, head) effective routing weight: VO-gain * optional Simpson sharpness."""
        # ro_row: (B, H, T), g_kh: (1, H, 1)
        if not sharpness_weighted:
            return g_kh.expand(ro_row.shape[0], -1, 1)
        # Concentration / inverse-participation sharpness over context tokens 0..T-2:
        #   uniform over K tokens -> ~1/K; sharp retrieval -> ~1.0!
        # Squaring (ctx_concentration^2) cleanly separates sharp retrieval heads from diffuse layers
        # in realistic multi-layer active-attention Transformers without any extra memory!
        ctx = ro_row[:, :, :-1]
        conc = ctx.pow(2).sum(dim=-1, keepdim=True)  # (B, H, 1) in [0, 1]
        return g_kh * (0.05 + conc.pow(2))

    @staticmethod
    def _compress_low_rank(U: torch.Tensor, V: torch.Tensor, max_rank: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact Eckart-Young rank-r compression of J = U @ V^T (where V has orthonormal columns)."""
        # Thin SVD of U (d, k) -> U = Q @ diag(S) @ W^T, so U @ V^T = (Q * S) @ (V @ W)^T
        q_u, s_u, vh_u = torch.linalg.svd(U, full_matrices=False)
        r = min(max_rank, s_u.shape[0])
        A = q_u[:, :r] * s_u[:r].unsqueeze(0)        # (d, r)
        B = torch.matmul(V, vh_u[:r, :].t())         # (d, r)
        return A, B

    @torch.no_grad()
    def calibrate_apical_transport(
        self,
        cal_x: torch.Tensor,
        n_probes: int = 64,
        eps: float = 1e-2,
        residual_prior: float = 1.0,
        apical_rank_self: Optional[int] = None,
        apical_rank_cross: Optional[int] = None,
    ) -> float:
        """One-time backprop-free calibration of low-rank factored apical operators.

        Returns exact wall-clock calibration time in seconds.
        """
        import time as _time
        t0 = _time.perf_counter()

        if self.apical_mode in ("random_dfa", "identity"):
            return _time.perf_counter() - t0

        is_seq = hasattr(self.backbone, "layers")
        layer_states: Dict[int, torch.Tensor] = {}
        layer_ro_attn: Dict[int, torch.Tensor] = {}

        h = cal_x
        if is_seq:
            for idx, layer in enumerate(self.backbone.layers):
                h, attn = layer(h, return_attn=True)
                if attn is not None:
                    layer_ro_attn[idx] = attn[:, :, -1, :].clone()
                if idx in self.adapter_layers:
                    layer_states[idx] = h.clone()
        else:
            for idx, stage in enumerate(self.backbone.stages):
                h = stage(h)
                if idx in self.adapter_layers:
                    layer_states[idx] = h.clone()

        d = self.d_model
        k_sub = min(n_probes, d)
        r_self = apical_rank_self if apical_rank_self is not None else min(k_sub, 48)
        if is_seq:
            d_head = d // self.backbone.n_heads
            r_cross = apical_rank_cross if apical_rank_cross is not None else min(k_sub, d_head, 24)
        else:
            r_cross = 0

        for l_idx in self.adapter_layers:
            block = self.blocks[str(l_idx)]

            # Final adapter layer L-1 sits directly before final_ln -> exact identity transport!
            # Needs ZERO static apical factor buffers (0.00 MB)!
            if l_idx == self.backbone.n_layers - 1:
                block.set_factored_self_transport(alpha=1.0, A=None, B=None)
                block.set_factored_cross_transport(None, None)
                continue

            h_l = layer_states[l_idx]

            # Orthonormal probe basis V (d, k_sub) anchored to calibration PCA subspace
            flat = h_l.reshape(-1, d).float()
            centered = flat - flat.mean(dim=0, keepdim=True)
            if flat.shape[0] >= 4:
                _, _, vh = torch.linalg.svd(centered, full_matrices=False)
                n_pca = min(k_sub, vh.shape[0])
                V_pca = vh[:n_pca].t()
                if n_pca < k_sub:
                    rand_extra = torch.randn(d, k_sub - n_pca, device=cal_x.device, dtype=torch.float32)
                    rand_extra = rand_extra - V_pca @ (V_pca.t() @ rand_extra)
                    q_extra, _ = torch.linalg.qr(rand_extra)
                    V = torch.cat([V_pca, q_extra[:, : k_sub - n_pca]], dim=1)
                else:
                    V = V_pca
            else:
                q_mat, _ = torch.linalg.qr(torch.randn(d, k_sub, device=cal_x.device, dtype=torch.float32))
                V = q_mat

            if not is_seq:
                b_cal = h_l.shape[0]
                U_accum = torch.zeros(d, k_sub, device=cal_x.device, dtype=torch.float32)
                chunk = 32
                for start in range(0, k_sub, chunk):
                    end = min(k_sub, start + chunk)
                    v_blk = V[:, start:end].t().to(h_l.dtype)
                    c_sz = end - start
                    h_base = h_l.unsqueeze(1).expand(b_cal, c_sz, d)
                    delta = v_blk.unsqueeze(0).expand(b_cal, c_sz, d)
                    y_pos = self.backbone.forward_from_layer(
                        (h_base + eps * delta).reshape(b_cal * c_sz, d), l_idx, apply_final_ln=False
                    ).reshape(b_cal, c_sz, d).float()
                    y_neg = self.backbone.forward_from_layer(
                        (h_base - eps * delta).reshape(b_cal * c_sz, d), l_idx, apply_final_ln=False
                    ).reshape(b_cal, c_sz, d).float()
                    U_accum[:, start:end] = ((y_pos - y_neg) / (2.0 * eps)).mean(dim=0).t()

                diag_gain = (U_accum * V).sum(dim=0).mean().clamp(min=0.1, max=2.0).item()
                alpha_s = residual_prior * diag_gain
                delta_U = U_accum - alpha_s * V
                A_s, B_s = self._compress_low_rank(delta_U, V, max_rank=min(r_self, k_sub))
                block.set_factored_self_transport(
                    alpha=alpha_s, A=A_s.to(block.w_down.dtype), B=B_s.to(block.w_down.dtype)
                )
                block.set_factored_cross_transport(None, None)
            else:
                b_cal, seq_len, _ = h_l.shape
                n_heads = self.backbone.n_heads
                U_self = torch.zeros(d, k_sub, device=cal_x.device, dtype=torch.float32)
                chunk = 16

                # 1) Same-token transport at readout token -1
                for start in range(0, k_sub, chunk):
                    end = min(k_sub, start + chunk)
                    c_sz = end - start
                    v_blk = V[:, start:end].t().to(h_l.dtype)
                    h_exp = h_l.unsqueeze(1).expand(b_cal, c_sz, seq_len, d)
                    delta = v_blk.view(1, c_sz, d).expand(b_cal, c_sz, d)
                    h_pos = h_exp.clone()
                    h_pos[:, :, -1, :].add_(delta, alpha=eps)
                    h_neg = h_exp.clone()
                    h_neg[:, :, -1, :].add_(delta, alpha=-eps)
                    y_pos = self.backbone.forward_from_layer(
                        h_pos.reshape(b_cal * c_sz, seq_len, d), l_idx, apply_final_ln=False
                    ).reshape(b_cal, c_sz, seq_len, d)[:, :, -1, :].float()
                    y_neg = self.backbone.forward_from_layer(
                        h_neg.reshape(b_cal * c_sz, seq_len, d), l_idx, apply_final_ln=False
                    ).reshape(b_cal, c_sz, seq_len, d)[:, :, -1, :].float()
                    U_self[:, start:end] = ((y_pos - y_neg) / (2.0 * eps)).mean(dim=0).t()

                diag_gain = (U_self * V).sum(dim=0).mean().clamp(min=0.1, max=2.0).item()
                alpha_s = residual_prior * diag_gain
                delta_U = U_self - alpha_s * V
                A_s, B_s = self._compress_low_rank(delta_U, V, max_rank=min(r_self, k_sub))
                block.set_factored_self_transport(
                    alpha=alpha_s, A=A_s.to(block.w_down.dtype), B=B_s.to(block.w_down.dtype)
                )

                # 2) Per-head low-rank cross-token transport (context 0..T-2 -> readout T-1)
                if self.apical_mode == "proton_aligned" and seq_len > 1:
                    A_sum = torch.zeros(b_cal, n_heads, seq_len - 1, device=cal_x.device, dtype=torch.float32)
                    w_tot = torch.zeros(b_cal, n_heads, 1, device=cal_x.device, dtype=torch.float32)
                    for k_down in range(l_idx + 1, self.backbone.n_layers):
                        g_kh = self._head_gains[k_down].to(cal_x.device, dtype=torch.float32).view(1, n_heads, 1)
                        ro_k = layer_ro_attn[k_down].float()  # (B_cal, H, T)
                        w_eff = self._attention_weight_factor(ro_k, g_kh, self.sharpness_weighted)
                        A_sum.add_(ro_k[:, :, :-1] * w_eff)
                        w_tot.add_(w_eff)
                    A_mean = A_sum / w_tot.clamp(min=1e-6)  # (B_cal, H, T-1)

                    eye_h = torch.eye(n_heads, device=cal_x.device, dtype=torch.float32).unsqueeze(0)
                    gram = torch.bmm(A_mean, A_mean.transpose(1, 2)) + 0.02 * eye_h
                    C_pinv = torch.linalg.solve(gram, A_mean).clamp(min=-3.0, max=3.0)

                    A_heads = torch.zeros(n_heads, d, r_cross, device=cal_x.device, dtype=torch.float32)
                    B_heads = torch.zeros(n_heads, d, r_cross, device=cal_x.device, dtype=torch.float32)
                    for h_id in range(n_heads):
                        if w_tot[:, h_id, :].max().item() < 1e-5 or A_mean[:, h_id, :].abs().max().item() < 1e-4:
                            continue
                        w_ctx = C_pinv[:, h_id, :].to(h_l.dtype)
                        U_h = torch.zeros(d, k_sub, device=cal_x.device, dtype=torch.float32)
                        for start in range(0, k_sub, chunk):
                            end = min(k_sub, start + chunk)
                            c_sz = end - start
                            v_blk = V[:, start:end].t().to(h_l.dtype)
                            pert = w_ctx.view(b_cal, 1, seq_len - 1, 1) * v_blk.view(1, c_sz, 1, d)
                            h_exp = h_l.unsqueeze(1).expand(b_cal, c_sz, seq_len, d)
                            h_pos = h_exp.clone()
                            h_pos[:, :, :-1, :].add_(pert, alpha=eps)
                            h_neg = h_exp.clone()
                            h_neg[:, :, :-1, :].add_(pert, alpha=-eps)
                            yc_pos = self.backbone.forward_from_layer(
                                h_pos.reshape(b_cal * c_sz, seq_len, d), l_idx, apply_final_ln=False
                            ).reshape(b_cal, c_sz, seq_len, d)[:, :, -1, :].float()
                            yc_neg = self.backbone.forward_from_layer(
                                h_neg.reshape(b_cal * c_sz, seq_len, d), l_idx, apply_final_ln=False
                            ).reshape(b_cal, c_sz, seq_len, d)[:, :, -1, :].float()
                            U_h[:, start:end] = ((yc_pos - yc_neg) / (2.0 * eps)).mean(dim=0).t()
                        Ah, Bh = self._compress_low_rank(U_h, V, max_rank=r_cross)
                        r_act = Ah.shape[1]
                        A_heads[h_id, :, :r_act] = Ah
                        B_heads[h_id, :, :r_act] = Bh

                    block.set_factored_cross_transport(
                        A_heads.to(block.w_down.dtype), B_heads.to(block.w_down.dtype)
                    )
                else:
                    block.set_factored_cross_transport(None, None)

        return _time.perf_counter() - t0

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        cache_for_update: bool = False,
        train_mode: bool = False,
        return_pre_ln: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        """Run 100% `torch.no_grad()` forward pass through frozen backbone + dendritic blocks."""
        self.clear_step_caches()
        is_seq = hasattr(self.backbone, "layers")
        h = x

        if is_seq:
            bsz, seq_len, _ = x.shape
            n_heads = self.backbone.n_heads
            track_attn = cache_for_update and (self.apical_mode == "proton_aligned")
            active_attn_sums: Dict[int, torch.Tensor] = {}
            active_weight_sums: Dict[int, torch.Tensor] = {}

            for idx, layer in enumerate(self.backbone.layers):
                need_attn = track_attn and len(active_attn_sums) > 0
                h, attn = layer(h, return_attn=need_attn)

                if need_attn and attn is not None:
                    g_kh = self._head_gains[idx].to(x.device, dtype=x.dtype).view(1, n_heads, 1)
                    ro_row = attn[:, :, -1, :]  # (B, H, T)
                    w_eff = self._attention_weight_factor(ro_row, g_kh, self.sharpness_weighted)  # (B, H, 1)
                    weighted_row = ro_row * w_eff
                    for prev_l in active_attn_sums:
                        active_attn_sums[prev_l].add_(weighted_row)
                        active_weight_sums[prev_l].add_(w_eff)

                if idx in self.adapter_layers:
                    block = self.blocks[str(idx)]
                    h = h + block.basal_forward(h, cache_for_update=cache_for_update, train_mode=train_mode)
                    if track_attn and idx < self.backbone.n_layers - 1:
                        active_attn_sums[idx] = torch.zeros(
                            bsz, n_heads, seq_len, device=x.device, dtype=x.dtype
                        )
                        active_weight_sums[idx] = torch.zeros(
                            bsz, n_heads, 1, device=x.device, dtype=x.dtype
                        )

            if track_attn:
                for l_idx, a_sum in active_attn_sums.items():
                    w_tot = active_weight_sums[l_idx].clamp(min=1e-6)
                    a_mean = a_sum / w_tot
                    a_mean[:, :, -1] = 0.0
                    self._readout_attn_heads[l_idx] = a_mean

            h_final = self.backbone.final_ln(h)
            logits = self.backbone.readout_head(h_final[:, -1, :])
        else:
            for idx, stage in enumerate(self.backbone.stages):
                h = stage(h)
                if idx in self.adapter_layers:
                    block = self.blocks[str(idx)]
                    h = h + block.basal_forward(h, cache_for_update=cache_for_update, train_mode=train_mode)
            h_final = self.backbone.final_ln(h)
            logits = self.backbone.readout_head(h_final)

        if return_pre_ln:
            return logits, h
        return logits

    @torch.no_grad()
    def compute_top_error(
        self,
        logits: torch.Tensor,
        y: torch.Tensor,
        h_pre_ln: torch.Tensor,
        ignore_index: int = -100,
    ) -> Tuple[float, torch.Tensor]:
        """Compute exact analytical top-level error e_top = dL/dh_{L,pre_LN} (ZERO autograd).

        Supports both single readout-token classification (`logits` (B, C), `y` (B,))
        and multi-token causal language modeling (`logits` (B, T, V), `y` (B, T)).
        """
        w_head = self.backbone.readout_head.weight
        if logits.ndim == 3 and y.ndim == 2:
            valid = y != ignore_index
            n_valid = int(valid.sum().item())
            if n_valid == 0:
                return 0.0, torch.zeros_like(h_pre_ln)
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                y.reshape(-1),
                ignore_index=ignore_index,
            )
            probs = F.softmax(logits.float(), dim=-1)
            safe_y = y.clamp(min=0)
            one_hot = F.one_hot(safe_y, num_classes=logits.shape[-1]).float()
            e_logits = ((probs - one_hot) * valid.unsqueeze(-1).float()) / float(n_valid)
            e_post_ln = torch.matmul(e_logits.to(w_head.dtype), w_head)
            e_top = norm_vjp(h_pre_ln, e_post_ln, self.backbone.final_ln)
            return float(loss.item()), e_top

        loss = F.cross_entropy(logits.float(), y)
        probs = F.softmax(logits.float(), dim=-1)
        one_hot = F.one_hot(y, num_classes=logits.shape[-1]).float()
        e_logits = ((probs - one_hot) / float(logits.shape[0])).to(w_head.dtype)
        e_post_ln = torch.matmul(e_logits, w_head)

        if h_pre_ln.ndim == 3:
            e_ro_pre = norm_vjp(h_pre_ln[:, -1, :], e_post_ln, self.backbone.final_ln)
            e_top = torch.zeros_like(h_pre_ln)
            e_top[:, -1, :] = e_ro_pre
        else:
            e_top = norm_vjp(h_pre_ln, e_post_ln, self.backbone.final_ln)
        return float(loss.item()), e_top

    @torch.no_grad()
    def train_step(self, x: torch.Tensor, y: torch.Tensor) -> float:
        logits, h_pre_ln = self.forward(x, cache_for_update=True, train_mode=True, return_pre_ln=True)
        loss_val, e_top = self.compute_top_error(logits, y, h_pre_ln)
        if float(e_top.abs().max().item()) == 0.0:
            for l_idx in self.adapter_layers:
                self.blocks[str(l_idx)].clear_cache()
            self._readout_attn_heads.clear()
            return loss_val

        for l_idx in self.adapter_layers:
            block = self.blocks[str(l_idx)]
            block.local_plasticity_step(
                e_top,
                readout_attn_heads=self._readout_attn_heads.get(l_idx),
            )
        self._readout_attn_heads.clear()
        return loss_val

    @torch.no_grad()
    def consolidate_fusi(self, strength: float = 10.0) -> None:
        for block in self.blocks.values():
            block.consolidate_fusi(strength=strength)

    def measure_gradient_alignment(self, x: torch.Tensor, y: torch.Tensor) -> Dict[int, Dict[str, float]]:
        """Diagnostic: compare local apical g_hat vs exact backprop dL/dh_l cosine similarity."""
        with torch.no_grad():
            logits, h_pre_ln = self.forward(x, cache_for_update=True, train_mode=False, return_pre_ln=True)
            _, e_top = self.compute_top_error(logits, y, h_pre_ln)
            apical_grads: Dict[int, torch.Tensor] = {}
            for l_idx in self.adapter_layers:
                b = self.blocks[str(l_idx)]
                apical_grads[l_idx] = b.compute_apical_error(
                    e_top,
                    readout_attn_heads=self._readout_attn_heads.get(l_idx),
                ).clone()
            self.clear_step_caches()

        is_seq = hasattr(self.backbone, "layers")
        tapped: Dict[int, torch.Tensor] = {}
        h = x.detach().clone().requires_grad_(True)
        if is_seq:
            for idx, layer in enumerate(self.backbone.layers):
                h, _ = layer(h, return_attn=False)
                if idx in self.adapter_layers:
                    b = self.blocks[str(idx)]
                    h = h + F.linear(F.silu(F.linear(h, b.w_down)), b.w_up)
                    h.retain_grad()
                    tapped[idx] = h
            h_f = self.backbone.final_ln(h)
            logits_ref = self.backbone.readout_head(h_f[:, -1, :])
        else:
            for idx, stage in enumerate(self.backbone.stages):
                h = stage(h)
                if idx in self.adapter_layers:
                    b = self.blocks[str(idx)]
                    h = h + F.linear(F.silu(F.linear(h, b.w_down)), b.w_up)
                    h.retain_grad()
                    tapped[idx] = h
            h_f = self.backbone.final_ln(h)
            logits_ref = self.backbone.readout_head(h_f)

        loss_ref = F.cross_entropy(logits_ref, y)
        loss_ref.backward()

        report: Dict[int, Dict[str, float]] = {}
        for l_idx in self.adapter_layers:
            g_exact = tapped[l_idx].grad.detach()
            g_est = apical_grads[l_idx]
            cos_all = F.cosine_similarity(g_est.reshape(1, -1), g_exact.reshape(1, -1)).item()
            entry = {"cos_all": float(cos_all)}
            if is_seq and g_exact.shape[1] > 1:
                cos_self = F.cosine_similarity(
                    g_est[:, -1, :].reshape(1, -1), g_exact[:, -1, :].reshape(1, -1)
                ).item()
                cos_ctx = F.cosine_similarity(
                    g_est[:, :-1, :].reshape(1, -1), g_exact[:, :-1, :].reshape(1, -1)
                ).item()
                entry["cos_readout"] = float(cos_self)
                entry["cos_context"] = float(cos_ctx)
            report[l_idx] = entry
        return report


# ---------------------------------------------------------------------------
# Exact Saved Activation + Static Apical Memory Accounting Utility (Test D)
# ---------------------------------------------------------------------------

def measure_step_memory_breakdown_mb(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
) -> Dict[str, float]:
    """Measure exact Saved Activation Memory AND Total Update Footprint (MB).

    Returns a dict with:
      - `autograd_saved_mb`: non-parameter activation tensors saved by PyTorch autograd.
      - `local_cache_mb`: explicit local basal + rollout tensors cached by Dendritic blocks.
      - `saved_activation_mb`: `autograd_saved_mb + local_cache_mb`.
      - `static_apical_buffers_mb`: exact static footprint of low-rank factored apical buffers.
      - `total_update_footprint_mb`: `saved_activation_mb + static_apical_buffers_mb`.
    """
    param_ptrs = {p.untyped_storage().data_ptr() for p in model.parameters()}
    if hasattr(model, "backbone"):
        param_ptrs |= {p.untyped_storage().data_ptr() for p in model.backbone.parameters()}
        param_ptrs |= {b.untyped_storage().data_ptr() for b in model.backbone.buffers()}

    saved_ptrs = set()
    saved_bytes = 0

    def pack_hook(t: torch.Tensor) -> torch.Tensor:
        nonlocal saved_bytes
        ptr = t.untyped_storage().data_ptr()
        if ptr not in param_ptrs and ptr not in saved_ptrs:
            saved_ptrs.add(ptr)
            saved_bytes += t.numel() * t.element_size()
        return t

    def unpack_hook(t: torch.Tensor) -> torch.Tensor:
        return t

    local_cache_bytes = 0
    static_apical_bytes = 0

    if isinstance(model, DendriticPlasticSystem):
        static_apical_bytes = model.total_static_apical_memory_bytes()
        with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
            with torch.no_grad():
                logits, h_pre_ln = model.forward(
                    x, cache_for_update=True, train_mode=True, return_pre_ln=True
                )
                local_cache_bytes = model.total_cached_memory_bytes()
                _, e_top = model.compute_top_error(logits, y, h_pre_ln)
                for l_idx in model.adapter_layers:
                    b = model.blocks[str(l_idx)]
                    b.local_plasticity_step(
                        e_top,
                        readout_attn_heads=model._readout_attn_heads.get(l_idx),
                    )
                model.clear_step_caches()
    else:
        with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
            model.train_step(x, y)

    mb = 1024.0 * 1024.0
    auto_mb = saved_bytes / mb
    cache_mb = local_cache_bytes / mb
    saved_act_mb = auto_mb + cache_mb
    apical_mb = static_apical_bytes / mb
    return {
        "autograd_saved_mb": round(auto_mb, 3),
        "local_cache_mb": round(cache_mb, 3),
        "saved_activation_mb": round(saved_act_mb, 3),
        "static_apical_buffers_mb": round(apical_mb, 3),
        "total_update_footprint_mb": round(saved_act_mb + apical_mb, 3),
    }


def compute_llama3_8b_projection_mb(
    d_model: int = 4096,
    n_heads: int = 32,
    n_adapter_layers: int = 4,
    r_self: int = 64,
    r_cross: int = 32,
) -> Dict[str, float]:
    """Exact static apical memory projection at Llama-3-8B scale (d=4096, H=32, M=4).

    Note: Final adapter layer L-1 has exact identity transport (0 MB), so only M-1=3
    intermediate layers require factored apical buffers.
    """
    m_active = max(1, n_adapter_layers - 1)
    mb = 1024.0 * 1024.0
    # Old dense layout: M-1 layers of (P_self [d,d] + P_cross [d,d] + P_cross_heads [H,d,d])
    dense_fp32_mb = (m_active * (n_heads + 2) * d_model * d_model * 4) / mb
    # New factored layout: M-1 layers of (2*d*r_self + 2*H*d*r_cross)
    factored_elems = m_active * (2 * d_model * r_self + 2 * n_heads * d_model * r_cross)
    factored_fp32_mb = (factored_elems * 4) / mb
    factored_bf16_mb = (factored_elems * 2) / mb
    return {
        "config": {
            "d_model": d_model,
            "n_heads": n_heads,
            "active_apical_layers": m_active,
            "r_self": r_self,
            "r_cross": r_cross,
        },
        "dense_fp32_mb": round(dense_fp32_mb, 2),
        "factored_fp32_mb": round(factored_fp32_mb, 2),
        "factored_bf16_mb": round(factored_bf16_mb, 2),
        "compression_ratio_fp32_x": round(dense_fp32_mb / max(1e-6, factored_fp32_mb), 2),
        "compression_ratio_bf16_x": round(dense_fp32_mb / max(1e-6, factored_bf16_mb), 2),
    }
