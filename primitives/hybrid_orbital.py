"""Orbital Hybridization Primitive (sp2 / sp3 Subspace Hybridization) & Matched Baselines.

Implements four vectorized, torch.compile-compatible routing operators over
(B, d) or (B, T, d) hidden states:
  1. StandardTopKMoE:      M low-rank experts (d -> r -> d), post-activation Top-k sum.
  2. SharedExpertTopKMoE:  DeepSeekMoE-style 1 always-on shared expert + M routed experts
                           at reduced rank for matched total params and ZERO key collisions.
  3. BilinearGateTopKMoE:  Strong ML baseline with Top-k experts + pairwise bilinear gate fusion.
  4. HybridOrbitalLayer:   Query-conditioned co-resonance-gated orthogonal subspace
                           hybridization (paired Householder R_m in SO(r) + exact Cayley
                           Q(x,S) in SO(k)^r) + sigma-bond energy preservation &
                           degree-1 scale-bounded pi-bond coupling with exact single-orbital
                           boundary collapse (beta -> 0). Supports controlled ablation modes:
                           "full", "rotor_only" (lambda_pi=0), and "pi_only" (R_m=I, Q=I).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Orthogonal Rotor Utilities (pure tensor ops, torch.compile-compatible)
# ---------------------------------------------------------------------------

def cayley_orthogonal_small(skew: torch.Tensor) -> torch.Tensor:
    """Exact orthogonal Cayley transform Q = (I + A)^{-1} (I - A) for skew-symmetric A.

    Uses the exact closed-form identity Q = I + (2 / (1 + 0.5 ||A||_F^2)) (A^2 - A)
    for k in {2, 3} (zero matrix inversion), and fp32-promoted batched linear solve
    for k >= 4 (safe on bfloat16 / float16 backbones).
    """
    k = skew.shape[-1]
    if k == 2 or k == 3:
        eye = torch.eye(k, device=skew.device, dtype=skew.dtype)
        half_frob_sq = 0.5 * (skew * skew).sum(dim=(-2, -1), keepdim=True)
        a2 = torch.matmul(skew, skew)
        return eye + (2.0 / (1.0 + half_frob_sq)) * (a2 - skew)
    skew_f = skew.float()
    eye_f = torch.eye(k, device=skew.device, dtype=torch.float32)
    return torch.linalg.solve(eye_f + skew_f, eye_f - skew_f).to(skew.dtype)


def apply_householder_pairs(
    u: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    inverse: bool = False,
) -> torch.Tensor:
    """Apply exact SO(r) rotation R = prod_l H(w2_l) H(w1_l) in O(L * r) time.

    Each pair H(w2) H(w1) is an exact proper rotation in SO(r) (det = +1, R^T R = I).
    When w2 == w1 (initialization), H(w1) H(w1) = I_r identically.
    """
    num_pairs = w1.shape[2]
    out = u
    if not inverse:
        for l in range(num_pairs):
            v1 = w1[:, :, l, :]
            out = out - 2.0 * (out * v1).sum(dim=-1, keepdim=True) * v1
            v2 = w2[:, :, l, :]
            out = out - 2.0 * (out * v2).sum(dim=-1, keepdim=True) * v2
    else:
        for l in range(num_pairs - 1, -1, -1):
            v2 = w2[:, :, l, :]
            out = out - 2.0 * (out * v2).sum(dim=-1, keepdim=True) * v2
            v1 = w1[:, :, l, :]
            out = out - 2.0 * (out * v1).sum(dim=-1, keepdim=True) * v1
    return out


def co_resonance_beta(alpha: torch.Tensor) -> torch.Tensor:
    """Normalized multi-orbital co-resonance overlap beta(alpha) in [0, 1].

    beta(alpha) = (k / (k - 1)) * (1 - sum_a alpha_a^2).
      - k = 1: identically 0.
      - k = 2: equals 4 * alpha_1 * alpha_2.
      - k = 3: equals 1.5 * (1 - sum_a alpha_a^2) in [0, 1].
    """
    k = alpha.shape[-1]
    if k <= 1:
        return alpha.new_zeros(alpha.shape[:-1] + (1,))
    raw = (float(k) / float(k - 1)) * (1.0 - (alpha * alpha).sum(dim=-1, keepdim=True))
    return raw.clamp(min=0.0, max=1.0)


def rms_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """C-infinity smooth unit-RMS normalization: x / sqrt(mean(x^2) + eps)."""
    return x / (x.pow(2).mean(dim=-1, keepdim=True) + eps).sqrt()


def soft_rms_bound(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Smooth bounded scaling x / (sqrt(mean(x^2) + eps) + 1.0). Preserves 0 -> 0."""
    return x / ((x.pow(2).mean(dim=-1, keepdim=True) + eps).sqrt() + 1.0)


# ---------------------------------------------------------------------------
# Shared Cosine-Key Router Mixin
# ---------------------------------------------------------------------------

class _CosineKeyRouterBase(nn.Module):
    """Base routing mixin with unit-normalized keys and optional active-expert masking."""

    def __init__(self, d_model: int, num_routed: int, temperature: float = 8.0):
        super().__init__()
        self.d_model = d_model
        self.num_routed = num_routed
        self.temperature = float(temperature)
        keys = F.normalize(torch.randn(num_routed, d_model), dim=-1)
        self.keys = nn.Parameter(keys)
        self.register_buffer("active_mask", torch.ones(num_routed, dtype=torch.bool))

    @torch.no_grad()
    def set_key(self, idx: int, vec: torch.Tensor) -> None:
        v = F.normalize(vec.detach().to(self.keys.device, self.keys.dtype).reshape(-1), dim=-1)
        self.keys.data[idx].copy_(v)

    @torch.no_grad()
    def set_active_count(self, count: int) -> None:
        mask = torch.zeros(self.num_routed, dtype=torch.bool, device=self.active_mask.device)
        mask[: max(1, min(count, self.num_routed))] = True
        self.active_mask.copy_(mask)

    def _route(
        self,
        x_flat: torch.Tensor,
        top_k: int,
        forced_indices: Optional[torch.Tensor] = None,
        forced_weights: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if forced_indices is not None:
            idx = forced_indices
            if forced_weights is not None:
                alpha = forced_weights
            else:
                alpha = x_flat.new_full(idx.shape, 1.0 / float(idx.shape[-1]))
            return idx, alpha

        x_norm = F.normalize(x_flat.float(), dim=-1, eps=1e-8)
        k_norm = F.normalize(self.keys.float(), dim=-1, eps=1e-8)
        logits = self.temperature * torch.matmul(x_norm, k_norm.T)

        neg_inf = torch.finfo(logits.dtype).min / 2.0
        logits = torch.where(self.active_mask.unsqueeze(0), logits, logits.new_full((), neg_inf))

        n_active = max(1, int(self.active_mask.sum().item()))
        eff_k = min(top_k, self.num_routed, n_active)
        top_vals, top_idx = torch.topk(logits, k=eff_k, dim=-1)
        alpha = F.softmax(top_vals, dim=-1).to(x_flat.dtype)
        return top_idx, alpha

    def count_total_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @staticmethod
    def _flatten_input(x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, ...]]:
        orig_shape = tuple(x.shape)
        if x.ndim == 2:
            return x, orig_shape
        return x.reshape(-1, orig_shape[-1]), orig_shape


# ---------------------------------------------------------------------------
# Baseline 1: StandardTopKMoE
# ---------------------------------------------------------------------------

class StandardTopKMoE(_CosineKeyRouterBase):
    """M low-rank experts (d -> r -> d), post-activation Top-k weighted sum."""

    def __init__(
        self,
        d_model: int,
        num_experts: int,
        rank: int,
        top_k: int = 2,
        temperature: float = 8.0,
    ):
        super().__init__(d_model=d_model, num_routed=num_experts, temperature=temperature)
        self.num_experts = num_experts
        self.rank = rank
        self.default_top_k = top_k

        self.w_down = nn.Parameter(torch.empty(num_experts, rank, d_model))
        self.w_up = nn.Parameter(torch.empty(num_experts, d_model, rank))
        self._init_weights()

    def _init_weights(self) -> None:
        bound_down = 1.0 / math.sqrt(self.d_model)
        bound_up = 1.0 / math.sqrt(self.rank)
        nn.init.uniform_(self.w_down, -bound_down, bound_down)
        nn.init.uniform_(self.w_up, -bound_up, bound_up)

    def set_bases_frozen(self, frozen: bool) -> None:
        self.keys.requires_grad_(False)
        self.w_down.requires_grad_(not frozen)
        self.w_up.requires_grad_(not frozen)

    def phase2_parameters(self) -> List[nn.Parameter]:
        # No dedicated compositional head exists; must adapt expert weights directly.
        return [self.w_down, self.w_up]

    def count_active_params(self, top_k: Optional[int] = None) -> int:
        k = self.default_top_k if top_k is None else min(top_k, self.num_experts)
        return self.keys.numel() + k * (2 * self.d_model * self.rank)

    def forward(
        self,
        x: torch.Tensor,
        top_k: Optional[int] = None,
        forced_indices: Optional[torch.Tensor] = None,
        forced_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x_flat, orig_shape = self._flatten_input(x)
        k = self.default_top_k if top_k is None else top_k
        idx, alpha = self._route(x_flat, k, forced_indices, forced_weights)

        wd = self.w_down[idx]
        wu = self.w_up[idx]
        u = torch.einsum("nd,nkrd->nkr", x_flat, wd)
        z = F.silu(u)
        y_k = torch.einsum("nkr,nkdr->nkd", z, wu)
        y = torch.einsum("nk,nkd->nd", alpha, y_k)
        return y.reshape(orig_shape)


# ---------------------------------------------------------------------------
# Baseline 2: SharedExpertTopKMoE (DeepSeekMoE style, collision-free M routed + 1 shared)
# ---------------------------------------------------------------------------

class SharedExpertTopKMoE(_CosineKeyRouterBase):
    """DeepSeekMoE-style: 1 always-on shared expert + M distinct routed experts.

    Every skill m in {0, ..., M-1} receives its own dedicated routed slot & key
    (ZERO modulo/slot collisions), while per-expert ranks (rank, shared_rank) are
    reduced proportionally so total parameter count matches StandardTopKMoE.
    """

    def __init__(
        self,
        d_model: int,
        num_experts: int,
        rank: int,
        shared_rank: Optional[int] = None,
        top_k: int = 2,
        temperature: float = 8.0,
    ):
        super().__init__(d_model=d_model, num_routed=num_experts, temperature=temperature)
        self.num_experts = num_experts
        self.rank = rank
        self.shared_rank = rank if shared_rank is None else shared_rank
        self.default_top_k = top_k

        # 1 always-on shared expert
        self.shared_down = nn.Parameter(torch.empty(self.shared_rank, d_model))
        self.shared_up = nn.Parameter(torch.empty(d_model, self.shared_rank))
        self.shared_gate = nn.Parameter(torch.tensor(0.0))

        # M distinct routed experts (zero slot overwrite!)
        self.w_down = nn.Parameter(torch.empty(num_experts, rank, d_model))
        self.w_up = nn.Parameter(torch.empty(num_experts, d_model, rank))
        self._init_weights()

    def _init_weights(self) -> None:
        bd = 1.0 / math.sqrt(self.d_model)
        bu = 1.0 / math.sqrt(self.rank)
        bsu = 1.0 / math.sqrt(self.shared_rank)
        nn.init.uniform_(self.shared_down, -bd, bd)
        nn.init.uniform_(self.shared_up, -bsu, bsu)
        nn.init.uniform_(self.w_down, -bd, bd)
        nn.init.uniform_(self.w_up, -bu, bu)

    def set_bases_frozen(self, frozen: bool) -> None:
        self.keys.requires_grad_(False)
        self.w_down.requires_grad_(not frozen)
        self.w_up.requires_grad_(not frozen)
        self.shared_down.requires_grad_(True)
        self.shared_up.requires_grad_(True)
        self.shared_gate.requires_grad_(True)

    def phase2_parameters(self) -> List[nn.Parameter]:
        return [self.shared_down, self.shared_up, self.shared_gate]

    def count_active_params(self, top_k: Optional[int] = None) -> int:
        k = self.default_top_k if top_k is None else min(top_k, self.num_experts)
        shared_p = 2 * self.d_model * self.shared_rank + 1
        routed_p = k * (2 * self.d_model * self.rank)
        return self.keys.numel() + shared_p + routed_p

    def forward(
        self,
        x: torch.Tensor,
        top_k: Optional[int] = None,
        forced_indices: Optional[torch.Tensor] = None,
        forced_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x_flat, orig_shape = self._flatten_input(x)
        k = self.default_top_k if top_k is None else top_k
        idx, alpha = self._route(x_flat, k, forced_indices, forced_weights)

        s_h = F.silu(F.linear(x_flat, self.shared_down))
        y_shared = F.linear(s_h, self.shared_up)

        wd = self.w_down[idx]
        wu = self.w_up[idx]
        u = torch.einsum("nd,nkrd->nkr", x_flat, wd)
        z = F.silu(u)
        y_k = torch.einsum("nkr,nkdr->nkd", z, wu)
        y_routed = torch.einsum("nk,nkd->nd", alpha, y_k)

        g = torch.sigmoid(self.shared_gate)
        y = g * y_shared + (1.0 - g) * y_routed
        return y.reshape(orig_shape)


# ---------------------------------------------------------------------------
# Baseline 3: BilinearGateTopKMoE (Strong ML Baseline)
# ---------------------------------------------------------------------------

class BilinearGateTopKMoE(_CosineKeyRouterBase):
    """Top-k experts + overlap-gated pairwise elementwise product fusion."""

    def __init__(
        self,
        d_model: int,
        num_experts: int,
        rank: int,
        fuse_rank: Optional[int] = None,
        top_k: int = 2,
        temperature: float = 8.0,
    ):
        super().__init__(d_model=d_model, num_routed=num_experts, temperature=temperature)
        self.num_experts = num_experts
        self.rank = rank
        self.fuse_rank = rank if fuse_rank is None else fuse_rank
        self.default_top_k = top_k

        self.w_down = nn.Parameter(torch.empty(num_experts, rank, d_model))
        self.w_up = nn.Parameter(torch.empty(num_experts, d_model, rank))

        self.p_left = nn.Parameter(torch.empty(self.fuse_rank, rank))
        self.p_right = nn.Parameter(torch.empty(self.fuse_rank, rank))
        self.w_bilin = nn.Parameter(torch.zeros(d_model, self.fuse_rank))
        self._init_weights()

    def _init_weights(self) -> None:
        bd = 1.0 / math.sqrt(self.d_model)
        bu = 1.0 / math.sqrt(self.rank)
        nn.init.uniform_(self.w_down, -bd, bd)
        nn.init.uniform_(self.w_up, -bu, bu)
        nn.init.uniform_(self.p_left, -bu, bu)
        nn.init.uniform_(self.p_right, -bu, bu)
        nn.init.zeros_(self.w_bilin)

    def set_bases_frozen(self, frozen: bool) -> None:
        self.keys.requires_grad_(False)
        self.w_down.requires_grad_(not frozen)
        self.w_up.requires_grad_(not frozen)
        self.p_left.requires_grad_(True)
        self.p_right.requires_grad_(True)
        self.w_bilin.requires_grad_(True)

    def phase2_parameters(self) -> List[nn.Parameter]:
        return [self.p_left, self.p_right, self.w_bilin]

    def count_active_params(self, top_k: Optional[int] = None) -> int:
        k = self.default_top_k if top_k is None else min(top_k, self.num_experts)
        base = self.keys.numel() + k * (2 * self.d_model * self.rank)
        if k <= 1:
            return base
        return base + self.p_left.numel() + self.p_right.numel() + self.w_bilin.numel()

    def forward(
        self,
        x: torch.Tensor,
        top_k: Optional[int] = None,
        forced_indices: Optional[torch.Tensor] = None,
        forced_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x_flat, orig_shape = self._flatten_input(x)
        k = self.default_top_k if top_k is None else top_k
        idx, alpha = self._route(x_flat, k, forced_indices, forced_weights)

        wd = self.w_down[idx]
        wu = self.w_up[idx]
        u = torch.einsum("nd,nkrd->nkr", x_flat, wd)
        z = F.silu(u)
        y_k = torch.einsum("nkr,nkdr->nkd", z, wu)
        y = torch.einsum("nk,nkd->nd", alpha, y_k)

        eff_k = idx.shape[-1]
        if eff_k >= 2:
            s_z = (z.pow(2).mean(dim=-1, keepdim=True) + 1e-6).sqrt()
            s_bar = torch.einsum("nk,nki->ni", alpha, s_z)
            z_l = rms_normalize(F.linear(z, self.p_left))
            z_r = rms_normalize(F.linear(z, self.p_right))
            h_bilin = x_flat.new_zeros((x_flat.shape[0], self.fuse_rank))
            for a in range(eff_k):
                for b in range(a + 1, eff_k):
                    w_ab = (4.0 * alpha[:, a] * alpha[:, b]).unsqueeze(-1)
                    h_bilin = h_bilin + w_ab * (z_l[:, a] * z_r[:, b])
            y = y + F.linear(s_bar * soft_rms_bound(h_bilin), self.w_bilin)

        return y.reshape(orig_shape)


# ---------------------------------------------------------------------------
# Ours: HybridOrbitalLayer (sp2/sp3 Cayley Subspace Hybridization + Ablation Hooks)
# ---------------------------------------------------------------------------

class HybridOrbitalLayer(_CosineKeyRouterBase):
    """sp2 / sp3 Quantum Orbital Hybridization Layer.

    Pure tensor ops, torch.compile-compatible, strictly norm-preserving in latent space:
      1. Exact O(L*r) SO(r) Orbital Frame Alignment via L paired Householder reflections
         (R_m = prod_l H(w2) H(w1) in SO(r), w2 = normalize(w1 + delta), delta=0 => R_m = I).
         Aligns independently trained orbitals into a common bonding frame: v_a = R_{i_a} u_a.
      2. Co-Resonance-Gated Inter-Orbital Cayley Rotor Q(x, S) in SO(k)^r:
         Exact closed-form scalar rotation for k=2, exact Rodrigues-Cayley for k=3.
         Rotates active orbital coordinates BEFORE SiLU activation: v_tilde = Q(x, S) v,
         strictly conserving sum_a ||v_tilde_a||^2 == sum_a ||u_a||^2.
      3. Hybridized sigma-Bond Readout:
         Conjugates back u_tilde_a = R_{i_a}^T v_tilde_a, activates SiLU(u_tilde_a),
         and reads out via W_{up, i_a} with co-resonance energy gain 1 + beta * tanh(sigma_gain).
      4. Scale-Bounded Single-Stage pi-Bond Coupling (ReZero-gated by tanh(pi_scale)):
         Forms strictly unit-RMS 2-way (sp2), 3-way (sp3), and hybridized interference lobes,
         projects into bond_rank, applies soft_rms_bound scaled by (beta * s_bar) so output
         units match O(RMS(u)) across all d_model and k without low-shot explosion.

    Controlled Ablation Modes (`ablation_mode`):
      - "full":       Both SO(r)/SO(k) orthogonal rotors + sigma_gain AND pi-bond head active.
      - "rotor_only": Pure pre-activation SO(r)/SO(k) subspace hybridization + sigma_gain
                      (pi_scale frozen at 0, y_pi identically 0).
      - "pi_only":    Pure post-activation pi-bond head (R_m = I, Q = I, sigma_gain = 0 frozen).
    """

    VALID_MODES = ("full", "rotor_only", "pi_only")

    def __init__(
        self,
        d_model: int,
        num_experts: int,
        rank: int,
        bond_rank: Optional[int] = None,
        num_householder_pairs: int = 2,
        top_k: int = 2,
        temperature: float = 8.0,
        ablation_mode: str = "full",
        zero_init_output: bool = False,
    ):
        super().__init__(d_model=d_model, num_routed=num_experts, temperature=temperature)
        assert ablation_mode in self.VALID_MODES, f"Unknown ablation_mode: {ablation_mode}"
        self.num_experts = num_experts
        self.rank = rank
        self.bond_rank = max(8, rank // 2) if bond_rank is None else bond_rank
        self.num_hpairs = num_householder_pairs
        self.default_top_k = top_k
        self.ablation_mode = ablation_mode
        self.zero_init_output = bool(zero_init_output)

        # Isolated orbital bases (d -> r -> d)
        self.w_down = nn.Parameter(torch.empty(num_experts, rank, d_model))
        self.w_up = nn.Parameter(torch.empty(num_experts, d_model, rank))

        # Exact O(L*r) SO(r) per-orbital alignment rotors (fixed unit base + learned delta)
        hh_base = F.normalize(torch.randn(num_experts, num_householder_pairs, rank), dim=-1)
        self.register_buffer("hh_base", hh_base)
        self.hh_delta = nn.Parameter(torch.zeros(num_experts, num_householder_pairs, rank))

        # Query- & pair-conditioned inter-orbital Cayley SO(k)^r generator
        self.orb_sig_s = nn.Parameter(torch.randn(num_experts, rank) * 0.25)
        self.orb_sig_t = nn.Parameter(torch.randn(num_experts, rank) * 0.25)
        self.orb_dyn_p = nn.Parameter(torch.randn(num_experts, rank) * 0.25)
        self.cayley_scale = nn.Parameter(torch.zeros(rank))

        # Co-resonance sigma-bond energy preservation scalar & ReZero pi-bond gate
        self.sigma_gain = nn.Parameter(torch.zeros(1))
        self.pi_scale = nn.Parameter(torch.zeros(1))

        # Minimal single-stage scale-bounded pi-bond head
        self.w_bond_pair = nn.Parameter(torch.empty(self.bond_rank, rank))
        self.w_bond_tri = nn.Parameter(torch.empty(self.bond_rank, rank))
        self.w_bond_int = nn.Parameter(torch.empty(self.bond_rank, rank))
        self.w_pi = nn.Parameter(torch.empty(d_model, self.bond_rank))

        self._init_weights()

    def _init_weights(self) -> None:
        bd = 1.0 / math.sqrt(self.d_model)
        bu = 1.0 / math.sqrt(self.rank)
        bpi = 0.25 / math.sqrt(self.bond_rank)
        nn.init.uniform_(self.w_down, -bd, bd)
        if self.zero_init_output:
            nn.init.zeros_(self.w_up)
            # Keep w_pi non-zero: pi_scale == 0 already guarantees exact 0.0 initial output (tanh(0)==0)
            # while avoiding a permanent zero-gradient saddle point on the pi-bond head!
            nn.init.uniform_(self.w_pi, -bpi, bpi)
        else:
            nn.init.uniform_(self.w_up, -bu, bu)
            nn.init.uniform_(self.w_pi, -bpi, bpi)
        nn.init.uniform_(self.w_bond_pair, -bu, bu)
        nn.init.uniform_(self.w_bond_tri, -bu, bu)
        nn.init.uniform_(self.w_bond_int, -bu, bu)
        nn.init.zeros_(self.hh_delta)
        nn.init.zeros_(self.cayley_scale)
        nn.init.zeros_(self.sigma_gain)
        nn.init.zeros_(self.pi_scale)

    def rotor_parameters(self) -> List[nn.Parameter]:
        return [
            self.hh_delta,
            self.orb_sig_s,
            self.orb_sig_t,
            self.orb_dyn_p,
            self.cayley_scale,
            self.sigma_gain,
        ]

    def pi_parameters(self) -> List[nn.Parameter]:
        return [
            self.pi_scale,
            self.w_bond_pair,
            self.w_bond_tri,
            self.w_bond_int,
            self.w_pi,
        ]

    def hybrid_parameters(self) -> List[nn.Parameter]:
        if self.ablation_mode == "rotor_only":
            return self.rotor_parameters()
        if self.ablation_mode == "pi_only":
            return self.pi_parameters()
        return self.rotor_parameters() + self.pi_parameters()

    def set_ablation_mode(self, mode: str) -> None:
        assert mode in self.VALID_MODES, f"Unknown ablation_mode: {mode}"
        self.ablation_mode = mode
        with torch.no_grad():
            if mode == "rotor_only":
                self.pi_scale.zero_()
            elif mode == "pi_only":
                self.hh_delta.zero_()
                self.cayley_scale.zero_()
                self.sigma_gain.zero_()

    def set_bases_frozen(self, frozen: bool) -> None:
        self.keys.requires_grad_(False)
        self.w_down.requires_grad_(not frozen)
        self.w_up.requires_grad_(not frozen)
        for p in self.rotor_parameters() + self.pi_parameters():
            p.requires_grad_(False)
        for p in self.hybrid_parameters():
            p.requires_grad_(True)

    def phase2_parameters(self) -> List[nn.Parameter]:
        return self.hybrid_parameters()

    def count_active_params(self, top_k: Optional[int] = None) -> int:
        k = self.default_top_k if top_k is None else min(top_k, self.num_experts)
        base = self.keys.numel() + k * (2 * self.d_model * self.rank)
        if k <= 1:
            return base
        rotor_p = 0
        if self.ablation_mode != "pi_only":
            rotor_p = (
                k * (self.num_hpairs * self.rank + 3 * self.rank)
                + self.cayley_scale.numel()
                + self.sigma_gain.numel()
            )
        pi_p = 0
        if self.ablation_mode != "rotor_only":
            pi_p = (
                self.pi_scale.numel()
                + self.w_bond_pair.numel()
                + (self.w_bond_tri.numel() if k >= 3 else 0)
                + self.w_bond_int.numel()
                + self.w_pi.numel()
            )
        return base + rotor_p + pi_p

    def _get_householder_vectors(self, idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        w1_all = self.hh_base
        w2_all = F.normalize(self.hh_base + self.hh_delta, dim=-1, eps=1e-8)
        return w1_all[idx], w2_all[idx]

    def forward(
        self,
        x: torch.Tensor,
        top_k: Optional[int] = None,
        forced_indices: Optional[torch.Tensor] = None,
        forced_weights: Optional[torch.Tensor] = None,
        return_diagnostics: bool = False,
    ):
        x_flat, orig_shape = self._flatten_input(x)
        k = self.default_top_k if top_k is None else top_k
        idx, alpha = self._route(x_flat, k, forced_indices, forced_weights)
        eff_k = idx.shape[-1]

        wd = self.w_down[idx]
        wu = self.w_up[idx]
        u = torch.einsum("nd,nkrd->nkr", x_flat, wd)

        if eff_k == 1:
            z = F.silu(u)
            y = torch.einsum("nk,nkr,nkdr->nd", alpha.to(z.dtype), z, wu)
            out = y.reshape(orig_shape)
            if return_diagnostics:
                return out, {"beta_mean": 0.0, "norm_err": 0.0}
            return out

        # --- Multi-orbital sp2 / sp3 hybridization (k >= 2) ---
        beta = co_resonance_beta(alpha)  # (N, 1)

        if self.ablation_mode == "pi_only":
            # Ablation: disable R_m and Q(x, S) identically (R_m = I, Q = I, sigma_gain = 0)
            v_tilde = u
            u_tilde = u
            sigma_scale = 1.0
        else:
            # 1. Exact O(L*r) SO(r) orbital alignment into universal bonding frame
            w1, w2 = self._get_householder_vectors(idx)
            v = apply_householder_pairs(u, w1, w2, inverse=False)  # ||v|| == ||u||

            # 2. Query- & pair-conditioned inter-orbital Cayley SO(k)^r rotation
            v_hat = rms_normalize(v)
            s_k = self.orb_sig_s[idx]
            t_k = self.orb_sig_t[idx]
            p_k = self.orb_dyn_p[idx]
            scale = 2.0 * torch.tanh(self.cayley_scale)

            if eff_k == 2:
                g01 = (s_k[:, 0] * t_k[:, 1] - t_k[:, 0] * s_k[:, 1]) + (
                    p_k[:, 0] * v_hat[:, 1] - v_hat[:, 0] * p_k[:, 1]
                )
                a = beta * scale.unsqueeze(0) * torch.tanh(g01)
                a2 = a * a
                inv_d = 1.0 / (1.0 + a2)
                cos_t = (1.0 - a2) * inv_d
                sin_t = (2.0 * a) * inv_d
                v0, v1 = v[:, 0], v[:, 1]
                v_tilde = torch.stack([cos_t * v0 - sin_t * v1, sin_t * v0 + cos_t * v1], dim=1)
            else:
                g_static = s_k.unsqueeze(2) * t_k.unsqueeze(1) - t_k.unsqueeze(2) * s_k.unsqueeze(1)
                g_dyn = p_k.unsqueeze(2) * v_hat.unsqueeze(1) - v_hat.unsqueeze(2) * p_k.unsqueeze(1)
                g_skew = torch.tanh(g_static + g_dyn)
                a_skew = (beta.unsqueeze(1).unsqueeze(2) * scale.view(1, 1, 1, -1)) * g_skew
                q_rot = cayley_orthogonal_small(a_skew.permute(0, 3, 1, 2))
                v_tilde = torch.einsum("nrab,nbr->nar", q_rot, v)

            # 3. Hybridized sigma-bond readout via single inverse Householder pass
            u_tilde = apply_householder_pairs(v_tilde, w1, w2, inverse=True)
            sigma_scale = 1.0 + beta * torch.tanh(self.sigma_gain)

        z_sigma = F.silu(u_tilde)
        y_k = torch.einsum("nkr,nkdr->nkd", z_sigma, wu)
        y_sigma = sigma_scale * torch.einsum("nk,nkd->nd", alpha, y_k)

        if self.ablation_mode == "rotor_only":
            out = y_sigma.reshape(orig_shape)
        else:
            # 4. Minimal scale-bounded pi-bond coupling (exact O(beta * s_bar) units, ReZero gated)
            s_v = (v_tilde.pow(2).mean(dim=-1, keepdim=True) + 1e-6).sqrt()
            s_bar = torch.einsum("nk,nki->ni", alpha, s_v)
            m_k = v_tilde / s_v

            h_pair = x_flat.new_zeros((x_flat.shape[0], self.rank))
            h_diff = x_flat.new_zeros((x_flat.shape[0], self.rank))
            for a in range(eff_k):
                for b in range(a + 1, eff_k):
                    w_ab = (4.0 * alpha[:, a] * alpha[:, b]).unsqueeze(-1)
                    h_pair = h_pair + w_ab * (m_k[:, a] * m_k[:, b])
                    h_diff = h_diff + w_ab * (m_k[:, a] - m_k[:, b])

            h_tri = x_flat.new_zeros((x_flat.shape[0], self.rank))
            if eff_k >= 3:
                for a in range(eff_k):
                    for b in range(a + 1, eff_k):
                        for c in range(b + 1, eff_k):
                            w_abc = (27.0 * alpha[:, a] * alpha[:, b] * alpha[:, c]).unsqueeze(-1)
                            h_tri = h_tri + w_abc * (m_k[:, a] * m_k[:, b] * m_k[:, c])

            h_int = beta * F.silu(torch.einsum("nk,nkr->nr", alpha, m_k)) + 0.5 * h_diff
            h_raw = (
                F.linear(h_pair, self.w_bond_pair)
                + F.linear(h_tri, self.w_bond_tri)
                + F.linear(h_int, self.w_bond_int)
            )
            h_pi = (beta * s_bar) * soft_rms_bound(h_raw)
            y_pi = torch.tanh(self.pi_scale) * F.linear(h_pi, self.w_pi)
            out = (y_sigma + y_pi).reshape(orig_shape)

        if return_diagnostics:
            u_e = u.pow(2).sum(dim=(-2, -1))
            ut_e = u_tilde.pow(2).sum(dim=(-2, -1))
            norm_err = ((ut_e - u_e).abs() / (u_e + 1e-8)).max().item()
            return out, {"beta_mean": beta.mean().item(), "norm_err": norm_err}
        return out


# ---------------------------------------------------------------------------
# Parameter-Budget-Matched Factory
# ---------------------------------------------------------------------------

def build_matched_models(
    d_model: int,
    num_experts: int,
    base_rank: int,
    top_k: int = 2,
    temperature: float = 8.0,
) -> Dict[str, nn.Module]:
    """Build all 4 operators at matched (or lower) total parameter budget vs StandardTopKMoE.

    All 4 models have all M distinct routed keys (ZERO slot/modulo collisions).
    """
    std = StandardTopKMoE(
        d_model=d_model,
        num_experts=num_experts,
        rank=base_rank,
        top_k=top_k,
        temperature=temperature,
    )
    budget = std.count_total_params()

    # SharedExpertTopKMoE: ALL M routed experts + 1 shared expert at reduced balanced rank <= budget
    # Start from balanced split M*r_routed + r_shared <= M*base_rank (zero key collision!)
    best_shared = None
    best_shared_params = -1
    r_init = max(2, (num_experts * base_rank) // (num_experts + 1))
    for r_rt in range(base_rank - 1, max(1, r_init - 2), -1):
        rem = num_experts * base_rank - num_experts * r_rt
        if rem < max(4, r_rt // 2):
            continue
        for r_sh in range(min(base_rank, rem), max(3, r_rt // 2) - 1, -1):
            cand = SharedExpertTopKMoE(
                d_model=d_model, num_experts=num_experts, rank=r_rt,
                shared_rank=r_sh, top_k=top_k, temperature=temperature,
            )
            p = cand.count_total_params()
            if p <= budget and p > best_shared_params:
                best_shared = cand
                best_shared_params = p
                break
    assert best_shared is not None

    # BilinearGateTopKMoE: compact fuse_rank preserves high single-skill rank & generalization
    max_fr = max(8, min(16, base_rank // 2))
    best_bilin = None
    for rb in range(base_rank, 1, -1):
        for fr in range(max_fr, 3, -1):
            cand = BilinearGateTopKMoE(
                d_model=d_model, num_experts=num_experts, rank=rb,
                fuse_rank=fr, top_k=top_k, temperature=temperature,
            )
            if cand.count_total_params() <= budget:
                best_bilin = cand
                break
        if best_bilin is not None:
            break

    # HybridOrbitalLayer: balanced bond_rank preserves high single-orbital rank & compositional capacity
    max_br = max(10, min(16, base_rank // 2 + 2))
    best_hyb = None
    for rh in range(base_rank, 1, -1):
        for br in range(max_br, 3, -1):
            cand = HybridOrbitalLayer(
                d_model=d_model, num_experts=num_experts, rank=rh,
                bond_rank=br, num_householder_pairs=2, top_k=top_k, temperature=temperature,
            )
            if cand.count_total_params() <= budget:
                best_hyb = cand
                break
        if best_hyb is not None:
            break

    assert best_bilin is not None and best_hyb is not None
    return {
        "StandardTopKMoE": std,
        "SharedExpertTopKMoE": best_shared,
        "BilinearGateTopKMoE": best_bilin,
        "HybridOrbitalLayer": best_hyb,
    }
