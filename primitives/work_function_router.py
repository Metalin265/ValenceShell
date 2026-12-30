"""Work-Function Router (Photoelectric Threshold Phi_i + Yukawa Screening) & Baselines.

Implements four clean, vectorized PyTorch `nn.Module` routers sharing a unified
`RouterOutput` contract:
  1. `StandardTopKSoftmaxRouter`  — Switch/Mixtral Top-k Softmax + load-balancing aux loss.
  2. `SigmoidTopKRouter`          — DeepSeek-V3 bias-adjusted Sigmoid Top-k (sum-to-1).
  3. `GlobalCosineGateRouter`     — ValenceShell v1 baseline (flat whitening, cos >= 0.55, tau=0.12).
  4. `WorkFunctionRouter`         — Ours: Yukawa-screened local potential wells (lambda_i coupled
                                    to local Pauli/lattice spacing d_nn), per-orbital photoelectric
                                    work functions Phi_i (with optional continuum vacuum floor r_vac),
                                    analytical Vacuum / Proton null-channel alpha_0(x) = 1 - sum_i alpha_i(x)
                                    (exact 0.0 emission below Phi_i with no Python if/else), and WKB
                                    quantum-tunneling surrogate gradient in the backward pass.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# Shared Data Structures & Neutral Whitener
# ==============================================================================

@dataclass
class RouterOutput:
    """Unified output contract across all router architectures."""
    alpha: torch.Tensor      # (..., M) routing weights over M experts, >= 0, sum <= 1
    alpha_0: torch.Tensor    # (...,)   explicit vacuum / Proton null-channel weight = 1 - sum(alpha)
    energies: torch.Tensor   # (..., M) pre-gate routing energies/logits (continuous OOD score source)
    ood_score: torch.Tensor  # (...,)   continuous in-domain confidence score for AUROC evaluation
    aux_loss: torch.Tensor   # scalar   auxiliary loss (0.0 if unused)


class ProtonWhitener(nn.Module):
    """Neutral-corpus centering + All-but-the-Top PC removal + unit-sphere normalization.

    Matches ValenceShell v1's `ProtonWhitener` (mean subtraction + top-k principal
    components fitted strictly on neutral reference representations).
    """

    def __init__(self, d_model: int, num_pcs: int = 5):
        super().__init__()
        self.d_model = d_model
        self.num_pcs = num_pcs
        self.register_buffer("mean", torch.zeros(d_model))
        self.register_buffer("top_pcs", torch.zeros(num_pcs, d_model))
        self.register_buffer("calibrated", torch.tensor(False))

    @torch.no_grad()
    def fit(self, vectors: torch.Tensor) -> "ProtonWhitener":
        x = vectors.float()
        mu = x.mean(dim=0)
        xc = x - mu
        _, _, vh = torch.linalg.svd(xc, full_matrices=False)
        k = min(self.num_pcs, vh.size(0))
        self.mean.copy_(mu)
        self.top_pcs.zero_()
        self.top_pcs[:k].copy_(vh[:k])
        self.calibrated.fill_(True)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        if bool(self.calibrated.item()):
            xc = xf - self.mean
            proj = torch.matmul(xc, self.top_pcs.T)
            xc = xc - torch.matmul(proj, self.top_pcs)
        else:
            xc = xf
        return F.normalize(xc, dim=-1, eps=1e-6)


# ==============================================================================
# WKB Quantum-Tunneling Photoelectric Autograd Operator
# ==============================================================================

class _PhotoelectricWKBFunction(torch.autograd.Function):
    """Exact photoelectric emission cutoff in forward; WKB quantum tunneling in backward.

    Forward:
        K = max(0, E - Phi)   (exact 0.0 whenever E <= Phi; zero leakage!)
    Backward:
        dK/dE   = 1                                     if E > Phi
                = kappa_tun * exp(-(Phi - E) / tau_tun) if E <= Phi
        dK/dPhi = -dK/dE
    """

    @staticmethod
    def forward(
        ctx,
        energy: torch.Tensor,
        phi: torch.Tensor,
        tau_tun: float,
        kappa_tun: float,
    ) -> torch.Tensor:
        diff = energy - phi
        ctx.save_for_backward(diff)
        ctx.energy_shape = energy.shape
        ctx.phi_shape = phi.shape
        ctx.tau_tun = float(tau_tun)
        ctx.kappa_tun = float(kappa_tun)
        return F.relu(diff)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (diff,) = ctx.saved_tensors
        tau_tun = ctx.tau_tun
        kappa_tun = ctx.kappa_tun

        sub_deficit = F.relu(-diff)
        wkb_tail = kappa_tun * torch.exp(-torch.clamp(sub_deficit / max(tau_tun, 1e-4), max=40.0))
        jac = torch.where(diff > 0.0, torch.ones_like(diff), wkb_tail)

        grad_raw = grad_output * jac
        grad_energy = grad_raw
        energy_shape = ctx.energy_shape
        while grad_energy.ndim > len(energy_shape):
            grad_energy = grad_energy.sum(dim=0)
        for dim, sz in enumerate(energy_shape):
            if sz == 1 and grad_energy.shape[dim] != 1:
                grad_energy = grad_energy.sum(dim=dim, keepdim=True)

        grad_phi = -grad_raw
        phi_shape = ctx.phi_shape
        while grad_phi.ndim > len(phi_shape):
            grad_phi = grad_phi.sum(dim=0)
        for dim, sz in enumerate(phi_shape):
            if sz == 1 and grad_phi.shape[dim] != 1:
                grad_phi = grad_phi.sum(dim=dim, keepdim=True)
        return grad_energy, grad_phi, None, None


def photoelectric_wkb(
    energy: torch.Tensor,
    phi: torch.Tensor,
    tau_tun: float = 0.18,
    kappa_tun: float = 0.5,
) -> torch.Tensor:
    return _PhotoelectricWKBFunction.apply(energy, phi, tau_tun, kappa_tun)


# ==============================================================================
# Baseline 1: Standard Top-K Softmax Router (Switch / Mixtral)
# ==============================================================================

class StandardTopKSoftmaxRouter(nn.Module):
    """Standard linear Top-k Softmax router with Switch/Mixtral auxiliary load-balancing loss."""

    def __init__(
        self,
        d_model: int,
        num_experts: int,
        top_k: int = 2,
        tau: float = 1.0,
        aux_loss_coef: float = 0.02,
        normalize_input: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self._requested_top_k = max(1, int(top_k))
        self.top_k = min(self._requested_top_k, num_experts)
        self.tau = float(tau)
        self.aux_loss_coef = float(aux_loss_coef)
        self.normalize_input = normalize_input
        self.gate = nn.Linear(d_model, num_experts, bias=False)
        nn.init.normal_(self.gate.weight, std=1.0 / math.sqrt(d_model))

    @torch.no_grad()
    def init_from_prototypes(self, prototypes: torch.Tensor):
        self.gate.weight.copy_(F.normalize(prototypes.float(), dim=-1, eps=1e-6))

    def forward(self, x: torch.Tensor) -> RouterOutput:
        orig_dtype = x.dtype
        q = F.normalize(x.float(), dim=-1, eps=1e-6) if self.normalize_input else x.float()
        logits = F.linear(q, self.gate.weight.float(), None) / max(self.tau, 1e-4)
        full_probs = F.softmax(logits, dim=-1)

        if self.top_k < self.num_experts:
            topk_vals, topk_idx = torch.topk(logits, k=self.top_k, dim=-1)
            topk_weights = F.softmax(topk_vals, dim=-1)
            alpha = torch.zeros_like(logits).scatter(-1, topk_idx, topk_weights)
        else:
            alpha = full_probs
            topk_idx = None

        flat_probs = full_probs.reshape(-1, self.num_experts)
        if flat_probs.size(0) > 0:
            top1 = topk_idx[..., 0].reshape(-1) if topk_idx is not None else logits.argmax(dim=-1).reshape(-1)
            f_i = F.one_hot(top1, num_classes=self.num_experts).float().mean(dim=0)
            p_i = flat_probs.mean(dim=0)
            aux_loss = self.aux_loss_coef * float(self.num_experts) * torch.sum(f_i * p_i)
        else:
            aux_loss = logits.new_tensor(0.0)

        alpha_0 = torch.zeros(logits.shape[:-1], device=logits.device, dtype=orig_dtype)
        ood_score = logits.max(dim=-1).values
        return RouterOutput(
            alpha=alpha.to(orig_dtype),
            alpha_0=alpha_0,
            energies=logits,
            ood_score=ood_score,
            aux_loss=aux_loss,
        )


# ==============================================================================
# Baseline 2: DeepSeek-V3 Style Bias-Adjusted Sigmoid Top-K Router
# ==============================================================================

class SigmoidTopKRouter(nn.Module):
    """DeepSeek-V3 auxiliary-loss-free bias-adjusted Sigmoid Top-k router."""

    def __init__(
        self,
        d_model: int,
        num_experts: int,
        top_k: int = 2,
        tau: float = 1.0,
        bias_update_rate: float = 0.01,
        normalize_input: bool = False,
        use_logit_bias: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self._requested_top_k = max(1, int(top_k))
        self.top_k = min(self._requested_top_k, num_experts)
        self.tau = float(tau)
        self.bias_update_rate = float(bias_update_rate)
        self.normalize_input = normalize_input
        self.gate = nn.Linear(d_model, num_experts, bias=use_logit_bias)
        nn.init.normal_(self.gate.weight, std=1.0 / math.sqrt(d_model))
        if self.gate.bias is not None:
            nn.init.zeros_(self.gate.bias)
        self.register_buffer("expert_bias", torch.zeros(num_experts))

    @torch.no_grad()
    def init_from_prototypes(self, prototypes: torch.Tensor):
        self.gate.weight.copy_(F.normalize(prototypes.float(), dim=-1, eps=1e-6))
        if self.gate.bias is not None:
            self.gate.bias.zero_()
        self.expert_bias.zero_()

    @torch.no_grad()
    def update_load_bias(self, alpha: torch.Tensor):
        flat = alpha.reshape(-1, self.num_experts)
        if flat.size(0) == 0:
            return
        active_load = (flat > 0).float().mean(dim=0)
        target_load = float(self.top_k) / float(self.num_experts)
        err = target_load - active_load
        self.expert_bias.add_(self.bias_update_rate * torch.sign(err))
        self.expert_bias.clamp_(-2.0, 2.0)

    def forward(self, x: torch.Tensor) -> RouterOutput:
        orig_dtype = x.dtype
        q = F.normalize(x.float(), dim=-1, eps=1e-6) if self.normalize_input else x.float()
        b_lin = self.gate.bias.float() if self.gate.bias is not None else None
        logits = F.linear(q, self.gate.weight.float(), b_lin) / max(self.tau, 1e-4)
        affinities = torch.sigmoid(logits)
        selection_scores = affinities + self.expert_bias.float()

        topk_idx = torch.topk(selection_scores, k=self.top_k, dim=-1).indices
        selected_aff = torch.gather(affinities, -1, topk_idx)
        norm_weights = selected_aff / (selected_aff.sum(dim=-1, keepdim=True) + 1e-8)
        alpha = torch.zeros_like(affinities).scatter(-1, topk_idx, norm_weights)

        alpha_0 = torch.zeros(logits.shape[:-1], device=logits.device, dtype=orig_dtype)
        ood_score = affinities.max(dim=-1).values
        aux_loss = logits.new_tensor(0.0)
        return RouterOutput(
            alpha=alpha.to(orig_dtype),
            alpha_0=alpha_0,
            energies=affinities,
            ood_score=ood_score,
            aux_loss=aux_loss,
        )


# ==============================================================================
# Post-Hoc OOD-Thresholded Wrapper (Fair Baseline for Always-On MoE Routers)
# ==============================================================================

class PostHocThresholdRouter(nn.Module):
    """Post-hoc OOD-thresholded wrapper around any always-on router (Softmax / Sigmoid).

    Calibrates a single global threshold strictly from unbiased out-of-fold (OOF/LOO)
    in-domain scores (e.g., 5th percentile, zero OOD peeking) and zeroes out `alpha`
    (`alpha_0 = 1.0`) whenever `ood_score < threshold`.
    """

    def __init__(self, base_router: nn.Module, threshold: float = -float("inf")):
        super().__init__()
        self.base_router = base_router
        self.register_buffer("threshold", torch.tensor(float(threshold)))

    @torch.no_grad()
    def set_threshold_from_scores(self, oof_scores: torch.Tensor, quantile: float = 0.05) -> float:
        q_val = torch.quantile(oof_scores.detach().float().reshape(-1), q=float(quantile))
        self.threshold.fill_(float(q_val.item()))
        return float(q_val.item())

    def forward(self, x: torch.Tensor) -> RouterOutput:
        out: RouterOutput = self.base_router(x)
        gate_open = (out.ood_score >= self.threshold).to(out.alpha.dtype)
        alpha = out.alpha * gate_open.unsqueeze(-1)
        alpha_0 = 1.0 - alpha.sum(dim=-1)
        return RouterOutput(
            alpha=alpha,
            alpha_0=alpha_0,
            energies=out.energies,
            ood_score=out.ood_score,
            aux_loss=out.aux_loss,
        )


# ==============================================================================
# Baseline 3: Global Cosine Gate Router (ValenceShell v1 Baseline)
# ==============================================================================

class GlobalCosineGateRouter(nn.Module):
    """ValenceShell v1 baseline: flat global whitening + fixed cosine threshold 0.55 + tau=0.12."""

    def __init__(
        self,
        d_model: int,
        num_experts: int,
        top_k: int = 2,
        threshold: float = 0.55,
        tau: float = 0.12,
        use_whitener: bool = False,
        num_pcs: int = 5,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self._requested_top_k = max(1, int(top_k))
        self.top_k = min(self._requested_top_k, num_experts)
        self.threshold = float(threshold)
        self.tau = float(tau)
        self.whitener = ProtonWhitener(d_model, num_pcs=num_pcs) if use_whitener else None
        self.keys = nn.Parameter(F.normalize(torch.randn(num_experts, d_model), dim=-1))

    @torch.no_grad()
    def fit_whitener(self, neutral_vectors: torch.Tensor):
        if self.whitener is not None:
            self.whitener.fit(neutral_vectors)

    @torch.no_grad()
    def init_from_prototypes(self, prototypes: torch.Tensor):
        self.keys.copy_(F.normalize(prototypes.float(), dim=-1, eps=1e-6))

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        if self.whitener is not None:
            return self.whitener(x)
        return F.normalize(x.float(), dim=-1, eps=1e-6)

    def forward(self, x: torch.Tensor) -> RouterOutput:
        orig_dtype = x.dtype
        q = self._encode(x)
        k_norm = F.normalize(self.keys.float(), dim=-1, eps=1e-6)
        cos_sim = torch.matmul(q, k_norm.T)
        logits = cos_sim / max(self.tau, 1e-4)

        if self.top_k < self.num_experts:
            topk_vals, topk_idx = torch.topk(logits, k=self.top_k, dim=-1)
            topk_weights = F.softmax(topk_vals, dim=-1)
            raw_alpha = torch.zeros_like(logits).scatter(-1, topk_idx, topk_weights)
        else:
            raw_alpha = F.softmax(logits, dim=-1)

        max_cos = cos_sim.max(dim=-1).values
        gate_open = (max_cos >= self.threshold).to(raw_alpha.dtype)
        alpha = raw_alpha * gate_open.unsqueeze(-1)
        alpha_0 = 1.0 - alpha.sum(dim=-1)
        aux_loss = cos_sim.new_tensor(0.0)
        return RouterOutput(
            alpha=alpha.to(orig_dtype),
            alpha_0=alpha_0.to(orig_dtype),
            energies=cos_sim,
            ood_score=max_cos,
            aux_loss=aux_loss,
        )


# ==============================================================================
# Ours: WorkFunctionRouter (Photoelectric Threshold Phi_i + Yukawa Screening)
# ==============================================================================

class WorkFunctionRouter(nn.Module):
    """Photoelectric Work-Function & Yukawa-Screened MoE Router.

    Physics Operators:
      1. Smooth chordal distance on S^{d-1}:
            r_i(q) = sqrt(max(2(1 - q^T k_hat_i), 0) + eps^2) - eps  in [0, 2]
      2. Harmonic Yukawa-Pauli local screening length lambda_i > 0:
            1 / lambda_i = 1 / lambda_base_i + kappa_pauli / (d_nn_i + eps_nn)
         where d_nn_i = min_{j != i} ||k_hat_i - k_hat_j||_2 automatically tightens
         screening in crowded clusters while remaining wide in sparse regions.
         `d_nn` is cached via `self.keys._version` so eval-time inference is O(B*M*d).
      3. Regularized Yukawa potential energy:
            u_i = r_i(q) / lambda_i
            E_i(q) = exp(-u_i) / (1 + beta_yuk * u_i)  in (0, 1]
      4. Photoelectric threshold Phi_i (optionally floored above the continuum
         vacuum energy E_Yukawa(r_vac; lambda_i) so unconstrained end-to-end
         gradient descent cannot melt Phi_i below orthogonal OOD space!) with WKB
         quantum-tunneling surrogate gradient:
            K_i(q) = PhotoelectricWKB(E_i(q), Phi_i)
         Forward: exact ReLU(E_i - Phi_i) -> exact 0.0 when E_i <= Phi_i.
         Backward: WKB tail kappa_tun * exp(-(Phi_i - E_i) / tau_tun).
      5. Analytical Vacuum / Proton Null-Channel (no external if/else!):
            g_i(q) = expm1(clamp(K_i(q) / tau_emit, max=20.0))  >= 0
            Z(q)   = gamma_0 + sum_{j in active_topk} g_j(q)
            alpha_i(q) = g_i(q) / Z(q),    alpha_0(q) = gamma_0 / Z(q)
         Guarantees sum_i alpha_i + alpha_0 == 1.0 always, and exact alpha == 0.0,
         alpha_0 == 1.0 whenever max_i(E_i - Phi_i) <= 0.
    """

    def __init__(
        self,
        d_model: int,
        num_experts: int,
        top_k: int = 2,
        init_lambda: float = 0.85,
        init_phi: float = 0.25,
        kappa_pauli: float = 0.65,
        beta_yuk: float = 0.5,
        tau_emit: float = 0.025,
        gamma_0: float = 0.30,
        tau_tun: float = 0.18,
        kappa_tun: float = 0.5,
        lambda_min: float = 0.06,
        lambda_max: float = 2.5,
        phi_min: float = 0.01,
        phi_max: float = 0.96,
        r_vac: float = 0.0,
        vac_capture_coef: float = 0.0,
        pauli_repulse_coef: float = 0.0,
        pauli_margin: float = 0.35,
        use_whitener: bool = False,
        num_pcs: int = 5,
        use_wkb: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self._requested_top_k = max(1, int(top_k))
        self.top_k = min(self._requested_top_k, num_experts)
        self.kappa_pauli = float(kappa_pauli)
        self.beta_yuk = float(beta_yuk)
        self.tau_emit = float(tau_emit)
        self.tau_tun = float(tau_tun)
        self.kappa_tun = float(kappa_tun)
        self.lambda_min = float(lambda_min)
        self.lambda_max = float(lambda_max)
        self.phi_min = float(phi_min)
        self.phi_max = float(phi_max)
        self.r_vac = float(r_vac)
        self.vac_capture_coef = float(vac_capture_coef)
        self.pauli_repulse_coef = float(pauli_repulse_coef)
        self.pauli_margin = float(pauli_margin)
        self.use_wkb = bool(use_wkb)

        self.whitener = ProtonWhitener(d_model, num_pcs=num_pcs) if use_whitener else None
        self.keys = nn.Parameter(F.normalize(torch.randn(num_experts, d_model), dim=-1))

        init_raw_lam = self._inv_softplus(max(init_lambda - lambda_min, 1e-3))
        self._init_raw_lam = float(init_raw_lam)
        self.raw_lambda = nn.Parameter(torch.full((num_experts,), init_raw_lam))

        init_phi_logit = self._inv_sigmoid_range(init_phi, phi_min, phi_max)
        self._init_phi_logit = float(init_phi_logit)
        self.raw_phi = nn.Parameter(torch.full((num_experts,), init_phi_logit))

        self.register_buffer("gamma_0", torch.tensor(float(gamma_0)))

        # Independent version- & object-id-keyed caches for d_nn and eval tensors
        self._cache_dnn_keys_ver: int = -1
        self._cache_dnn_keys_id: int = -1
        self._cache_eval_keys_ver: int = -1
        self._cache_eval_keys_id: int = -1
        self._cache_lam_ver: int = -1
        self._cache_lam_id: int = -1
        self._cache_phi_ver: int = -1
        self._cache_phi_id: int = -1
        self._cached_d_nn: Optional[torch.Tensor] = None
        self._cached_k_norm: Optional[torch.Tensor] = None
        self._cached_lam_eff: Optional[torch.Tensor] = None
        self._cached_phi_eff: Optional[torch.Tensor] = None
        self.register_load_state_dict_post_hook(lambda mod, _incompat: mod._invalidate_cache())

    @staticmethod
    def _inv_softplus(y: float) -> float:
        y = max(float(y), 1e-5)
        return math.log(math.expm1(y)) if y < 20.0 else y

    @staticmethod
    def _inv_sigmoid_range(val: float, lo: float, hi: float) -> float:
        p = (float(val) - lo) / max(hi - lo, 1e-6)
        p = min(max(p, 1e-4), 1.0 - 1e-4)
        return math.log(p / (1.0 - p))

    def _invalidate_cache(self):
        self._cache_dnn_keys_ver = -1
        self._cache_dnn_keys_id = -1
        self._cache_eval_keys_ver = -1
        self._cache_eval_keys_id = -1
        self._cache_lam_ver = -1
        self._cache_lam_id = -1
        self._cache_phi_ver = -1
        self._cache_phi_id = -1
        self._cached_d_nn = None
        self._cached_k_norm = None
        self._cached_lam_eff = None
        self._cached_phi_eff = None

    @torch.no_grad()
    def grow_experts(self, add_n: int) -> int:
        """Dynamically append `add_n` new experts without disturbing existing keys/thresholds."""
        n = int(add_n)
        if n <= 0:
            raise ValueError(f"grow_experts requires add_n > 0, got {add_n}")
        return self.resize_experts(self.num_experts + n)

    @torch.no_grad()
    def resize_experts(self, target_n: int) -> int:
        """Resize router bank to `target_n` experts (supports grow and trim for exact checkpoint reload)."""
        tgt = int(target_n)
        if tgt < 1:
            raise ValueError(f"resize_experts requires target_n >= 1, got {target_n}")
        cur = int(self.num_experts)
        if tgt == cur:
            return cur
        dev, dt = self.keys.device, self.keys.dtype
        rg_k = bool(self.keys.requires_grad)
        rg_l = bool(self.raw_lambda.requires_grad)
        rg_p = bool(self.raw_phi.requires_grad)
        if tgt > cur:
            add_n = tgt - cur
            # Match inactive-slot zero-norm convention in nearest_neighbor_spacing() and forward()
            # so unallocated slots never perturb d_nn or cause phantom OOD activations.
            new_k = torch.zeros(add_n, self.d_model, device=dev, dtype=dt)
            new_l = torch.full((add_n,), self._init_raw_lam, device=self.raw_lambda.device, dtype=self.raw_lambda.dtype)
            new_p = torch.full((add_n,), self._init_phi_logit, device=self.raw_phi.device, dtype=self.raw_phi.dtype)
            self.keys = nn.Parameter(torch.cat([self.keys.data, new_k], dim=0), requires_grad=rg_k)
            self.raw_lambda = nn.Parameter(torch.cat([self.raw_lambda.data, new_l], dim=0), requires_grad=rg_l)
            self.raw_phi = nn.Parameter(torch.cat([self.raw_phi.data, new_p], dim=0), requires_grad=rg_p)
        else:
            self.keys = nn.Parameter(self.keys.data[:tgt].contiguous(), requires_grad=rg_k)
            self.raw_lambda = nn.Parameter(self.raw_lambda.data[:tgt].contiguous(), requires_grad=rg_l)
            self.raw_phi = nn.Parameter(self.raw_phi.data[:tgt].contiguous(), requires_grad=rg_p)
        self.num_experts = tgt
        self.top_k = min(self._requested_top_k, tgt)
        self._invalidate_cache()
        return tgt

    @torch.no_grad()
    def fit_whitener(self, neutral_vectors: torch.Tensor):
        if self.whitener is not None:
            self.whitener.fit(neutral_vectors)

    @torch.no_grad()
    def init_from_prototypes(self, prototypes: torch.Tensor):
        self.keys.copy_(F.normalize(prototypes.float(), dim=-1, eps=1e-6))
        self._invalidate_cache()

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        if self.whitener is not None:
            return self.whitener(x)
        return F.normalize(x.float(), dim=-1, eps=1e-6)

    def yukawa_energy(self, r: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
        u = r / lam
        return torch.exp(-torch.clamp(u, max=40.0)) / (1.0 + self.beta_yuk * u)

    def yukawa_log_energy(self, r: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
        """Log Yukawa potential -u - log(1 + beta_yuk * u); clean gradient scale for supervised training."""
        u = r / lam
        return -u - torch.log1p(self.beta_yuk * u)

    def nearest_neighbor_spacing(self, k_norm: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Compute local lattice spacing d_nn_i = min_{j != i} ||k_i - k_j||_2 (detached & version-cached)."""
        if self.num_experts <= 1:
            return self.keys.new_full((self.num_experts,), 2.0, dtype=torch.float32)
        cur_ver = self.keys._version
        cur_id = id(self.keys)
        if (
            self._cached_d_nn is not None
            and self._cache_dnn_keys_ver == cur_ver
            and self._cache_dnn_keys_id == cur_id
            and self._cached_d_nn.device == self.keys.device
        ):
            return self._cached_d_nn
        with torch.no_grad():
            if k_norm is None:
                k_norm = F.normalize(self.keys.float(), dim=-1, eps=1e-6)
            else:
                k_norm = k_norm.float()
            cos_mat = torch.matmul(k_norm, k_norm.T).clamp(-1.0, 1.0)
            dist_sq = torch.clamp(2.0 * (1.0 - cos_mat), min=0.0)
            dist = torch.sqrt(dist_sq + 1e-12)
            eye = torch.eye(self.num_experts, device=k_norm.device, dtype=torch.bool)
            dist = dist.masked_fill(eye, float("inf"))
            # Exclude zero-norm inactive slots from neighbor spacing so they never act as phantom sqrt(2) neighbors
            zero_keys = k_norm.pow(2).sum(dim=-1) < 1e-10
            if zero_keys.any():
                dist = dist.masked_fill(zero_keys.unsqueeze(0), float("inf"))
                dist = dist.masked_fill(zero_keys.unsqueeze(1), float("inf"))
            d_nn = dist.min(dim=-1).values
            d_nn = torch.where(torch.isfinite(d_nn), d_nn, d_nn.new_full(d_nn.shape, 2.0))
            self._cached_d_nn = d_nn
            self._cache_dnn_keys_ver = cur_ver
            self._cache_dnn_keys_id = cur_id
        return d_nn

    def effective_lambda(self, k_norm: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Harmonic Yukawa-Pauli local screening length lambda_i."""
        lam_base = torch.clamp(F.softplus(self.raw_lambda.float()) + self.lambda_min, max=self.lambda_max)
        if self.kappa_pauli <= 0.0 or self.num_experts <= 1:
            return lam_base
        d_nn = self.nearest_neighbor_spacing(k_norm)
        eps_nn = 1e-3
        lam_eff = (lam_base * (d_nn + eps_nn)) / (d_nn + eps_nn + self.kappa_pauli * lam_base)
        return torch.clamp(lam_eff, min=self.lambda_min, max=self.lambda_max)

    def effective_phi(self, lam: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Per-orbital work function Phi_i, optionally floored above continuum vacuum E(r_vac; lam)."""
        raw_phi_f = self.raw_phi.float()
        if self.r_vac > 0.0:
            if lam is None:
                lam = self.effective_lambda()
            phi_floor = self.yukawa_energy(lam.new_full(lam.shape, self.r_vac), lam).detach()
            phi_floor = torch.clamp(phi_floor, min=self.phi_min, max=self.phi_max - 0.05)
        else:
            phi_floor = raw_phi_f.new_full(raw_phi_f.shape, self.phi_min)
        return phi_floor + (self.phi_max - phi_floor) * torch.sigmoid(raw_phi_f)

    @torch.no_grad()
    def set_lambda_target(self, target_lam: torch.Tensor):
        k_norm = F.normalize(self.keys, dim=-1, eps=1e-6)
        t = torch.clamp(target_lam.float().to(k_norm.device), min=self.lambda_min, max=self.lambda_max)
        if self.kappa_pauli > 0.0 and self.num_experts > 1:
            d_nn = self.nearest_neighbor_spacing(k_norm) + 1e-3
            max_ach = d_nn / self.kappa_pauli
            t_capped = torch.minimum(t, 0.92 * max_ach)
            lam_base = (t_capped * d_nn) / torch.clamp(d_nn - self.kappa_pauli * t_capped, min=1e-3)
            lam_base = torch.clamp(lam_base, min=self.lambda_min + 1e-3, max=self.lambda_max)
        else:
            lam_base = t
        vals = [self._inv_softplus(float(v.item()) - self.lambda_min) for v in lam_base]
        self.raw_lambda.copy_(torch.tensor(vals, device=k_norm.device, dtype=self.raw_lambda.dtype))
        self._invalidate_cache()

    @torch.no_grad()
    def set_phi_target(self, target_phi: torch.Tensor):
        lam = self.effective_lambda()
        if self.r_vac > 0.0:
            phi_floor = torch.clamp(
                self.yukawa_energy(lam.new_full(lam.shape, self.r_vac), lam),
                min=self.phi_min,
                max=self.phi_max - 0.05,
            )
        else:
            phi_floor = lam.new_full(lam.shape, self.phi_min)
        t = torch.maximum(target_phi.float().to(self.raw_phi.device), phi_floor + 1e-3).clamp(max=self.phi_max - 1e-3)
        vals = [
            self._inv_sigmoid_range(float(t[i].item()), float(phi_floor[i].item()), self.phi_max)
            for i in range(self.num_experts)
        ]
        self.raw_phi.copy_(torch.tensor(vals, device=self.raw_phi.device, dtype=self.raw_phi.dtype))
        self._invalidate_cache()

    @staticmethod
    def _auto_sample_z(n_i: int) -> float:
        """Unified sample-size-aware Blom order-statistic predictive quantile z(n_i).

        Computes the Blom (1958) optimal normal plotting position
            p_i = clamp((n_i - 3/8) / (n_i + 1/4), 0.55, 0.995)
        scaled by the finite-sample predictive std factor sqrt(1 + 1 / n_i):
            z(n_i) = Phi^{-1}(p_i) * sqrt(1 + 1 / n_i)
        Automatically adapts from z ~ 1.17 (n=4) and 1.38 (n=6) to 1.82 (n=16)
        and 2.10 (n=32) with zero per-dataset manual tuning.
        """
        n = max(int(n_i), 2)
        p = min(max((n - 0.375) / (n + 0.25), 0.55), 0.995)
        z_norm = math.sqrt(2.0) * float(torch.erfinv(torch.tensor(2.0 * p - 1.0)).item())
        return z_norm * math.sqrt(1.0 + 1.0 / float(n))

    @torch.no_grad()
    def calibrate_from_clusters(
        self,
        X: torch.Tensor,
        y: torch.Tensor,
        X_vacuum: Optional[torch.Tensor] = None,
        z_id: Optional[float] = None,
        lam_scale: float = 1.0,
        vac_quantile: float = 0.98,
        vac_margin: float = 0.01,
        use_loo_correction: bool = True,
        loo_power: float = 1.0,
    ):
        """Local cluster-density calibration of (lambda_i, Phi_i) strictly from training data.

        When `z_id is None` (default), automatically computes each cluster's per-orbital
        margin using `_auto_sample_z(n_i)` (Blom order-statistic predictive quantile).
        """
        q = self._encode(X)
        k_norm = F.normalize(self.keys, dim=-1, eps=1e-6)
        self._invalidate_cache()
        d_nn = self.nearest_neighbor_spacing(k_norm)

        target_lam = torch.empty(self.num_experts, device=q.device)
        mu_r = torch.empty(self.num_experts, device=q.device)
        sig_r = torch.empty(self.num_experts, device=q.device)
        z_vec = torch.empty(self.num_experts, device=q.device)

        for i in range(self.num_experts):
            mask = y == i
            qi = q[mask]
            n_i = qi.size(0)
            z_vec[i] = float(z_id) if z_id is not None else self._auto_sample_z(n_i)
            if n_i == 0:
                mu_r[i] = 0.5 * d_nn[i].clamp(max=1.2)
                sig_r[i] = 0.10
                target_lam[i] = mu_r[i] * lam_scale
                continue

            cos_i = torch.matmul(qi, k_norm[i]).clamp(-1.0, 1.0)
            r_direct = torch.sqrt(torch.clamp(2.0 * (1.0 - cos_i), min=0.0) + 1e-12)

            if use_loo_correction and 3 <= n_i <= 32:
                sum_q = qi.sum(dim=0, keepdim=True)
                cent_full = F.normalize(sum_q, dim=-1, eps=1e-6).squeeze(0)
                cent_loo = F.normalize(sum_q - qi, dim=-1, eps=1e-6)
                r_cent = torch.sqrt(torch.clamp(2.0 * (1.0 - torch.matmul(qi, cent_full)), min=0.0) + 1e-12)
                r_loo = torch.sqrt(torch.clamp(2.0 * (1.0 - (qi * cent_loo).sum(dim=-1)), min=0.0) + 1e-12)
                eta = (r_loo.mean() / (r_cent.mean() + 1e-6)).clamp(min=1.0, max=1.45)
                eta_eff = eta.pow(loo_power)
                r_unbiased = (r_direct * eta_eff).clamp(max=1.95)
            else:
                r_unbiased = r_direct

            m_i = r_unbiased.mean()
            s_i = r_unbiased.std(unbiased=(n_i > 1)) if n_i > 1 else r_unbiased.new_tensor(0.14)
            # Guard 1-shot / repeated-identical point clusters (zero empirical variance: n_i == 1 or m_i < 0.05, s_i < 0.02)
            # so single-fact orbitals cover close paraphrases (r_cut ~ 0.45-0.49, cos >= 0.88) while keeping OOD silent,
            # and guard n_i == 2 centroid-symmetry zero variance (r1 == r2 -> s_i == 0.0)!
            is_single_point = (n_i == 1) or (float(m_i.item()) < 0.05 and float(s_i.item()) < 0.02)
            if is_single_point:
                m_i = torch.clamp(m_i, min=0.28)
                s_i = torch.clamp(s_i, min=0.14)
            elif n_i == 2:
                s_i = torch.maximum(s_i, torch.clamp(0.15 * m_i, min=0.06))
            mu_r[i] = m_i
            sig_r[i] = s_i
            target_lam[i] = torch.clamp(lam_scale * m_i, min=self.lambda_min, max=self.lambda_max)

        self.set_lambda_target(target_lam)
        lam_eff = self.effective_lambda(k_norm)

        r_cut = torch.clamp(mu_r + z_vec * sig_r, min=0.05, max=1.95)
        phi_target = self.yukawa_energy(r_cut, lam_eff)

        if X_vacuum is not None and X_vacuum.size(0) > 0:
            q_vac = self._encode(X_vacuum)
            cos_vac = torch.matmul(q_vac, k_norm.T).clamp(-1.0, 1.0)
            r_vac = torch.sqrt(torch.clamp(2.0 * (1.0 - cos_vac), min=0.0) + 1e-12)
            e_vac = self.yukawa_energy(r_vac, lam_eff.unsqueeze(0))
            e_vac_hi = torch.quantile(e_vac, q=vac_quantile, dim=0) + vac_margin
            e_core = self.yukawa_energy(mu_r, lam_eff)
            phi_floor = torch.minimum(e_vac_hi, 0.85 * e_core)
            phi_target = torch.maximum(phi_target, phi_floor)

        self.set_phi_target(phi_target)

    def _get_eval_tensors(self):
        """Fast version-checked cached (k_norm, lam, phi) in float32 for O(B*M*d) inference."""
        kv, lv, pv = self.keys._version, self.raw_lambda._version, self.raw_phi._version
        kid, lid, pid = id(self.keys), id(self.raw_lambda), id(self.raw_phi)
        if (
            not self.training
            and self._cached_k_norm is not None
            and self._cache_eval_keys_ver == kv
            and self._cache_eval_keys_id == kid
            and self._cache_lam_ver == lv
            and self._cache_lam_id == lid
            and self._cache_phi_ver == pv
            and self._cache_phi_id == pid
            and self._cached_k_norm.device == self.keys.device
        ):
            return self._cached_k_norm, self._cached_lam_eff, self._cached_phi_eff

        k_norm = F.normalize(self.keys.float(), dim=-1, eps=1e-6)
        lam = self.effective_lambda(k_norm)
        phi = self.effective_phi(lam)
        if not self.training:
            self._cached_k_norm = k_norm.detach()
            self._cached_lam_eff = lam.detach()
            self._cached_phi_eff = phi.detach()
            self._cache_eval_keys_ver = kv
            self._cache_eval_keys_id = kid
            self._cache_lam_ver = lv
            self._cache_lam_id = lid
            self._cache_phi_ver = pv
            self._cache_phi_id = pid
        return k_norm, lam, phi

    def forward(self, x: torch.Tensor) -> RouterOutput:
        orig_dtype = x.dtype
        q = self._encode(x)
        k_norm, lam, phi = self._get_eval_tensors()

        cos_sim = torch.matmul(q, k_norm.T).clamp(-1.0, 1.0)
        eps = 1e-6
        r = torch.sqrt(torch.clamp(2.0 * (1.0 - cos_sim), min=0.0) + eps * eps) - eps

        view_shape = (1,) * (r.ndim - 1) + (self.num_experts,)
        lam_b = lam.view(view_shape)
        phi_b = phi.view(view_shape)

        E = self.yukawa_energy(r, lam_b)
        margin = E - phi_b
        zero_keys = k_norm.detach().pow(2).sum(dim=-1) < 1e-10
        if zero_keys.any():
            margin = margin.masked_fill(zero_keys.view(view_shape), -1e9)
            E_eff = E.masked_fill(zero_keys.view(view_shape), -1e9)
        else:
            E_eff = E

        if self.use_wkb:
            K = photoelectric_wkb(E_eff, phi_b, self.tau_tun, self.kappa_tun)
        else:
            K = F.relu(margin)

        g = torch.expm1(torch.clamp(K / max(self.tau_emit, 1e-4), max=20.0))

        if self.top_k < self.num_experts:
            topk_idx = torch.topk(margin, k=self.top_k, dim=-1).indices
            topk_mask = torch.zeros_like(margin, dtype=torch.bool).scatter(-1, topk_idx, True)
            if self.training and self.use_wkb:
                keep_mask = topk_mask | (margin <= 0.0)
            else:
                keep_mask = topk_mask
            g_sparse = g * keep_mask.to(g.dtype)
        else:
            g_sparse = g

        Z = self.gamma_0.float() + g_sparse.sum(dim=-1, keepdim=True)
        alpha = g_sparse / Z
        alpha_0 = (self.gamma_0.float() / Z).squeeze(-1)

        aux_loss = E.new_tensor(0.0)
        if self.training:
            if self.vac_capture_coef > 0.0:
                aux_loss = aux_loss + self.vac_capture_coef * alpha_0.mean()
            if self.pauli_repulse_coef > 0.0 and self.num_experts > 1:
                k_gram = torch.matmul(k_norm, k_norm.T)
                off_mask = ~torch.eye(self.num_experts, device=k_norm.device, dtype=torch.bool)
                rep = F.relu(k_gram[off_mask] - self.pauli_margin).pow(2).mean()
                aux_loss = aux_loss + self.pauli_repulse_coef * rep

        ood_score = margin.max(dim=-1).values
        return RouterOutput(
            alpha=alpha.to(orig_dtype),
            alpha_0=alpha_0.to(orig_dtype),
            energies=E,
            ood_score=ood_score,
            aux_loss=aux_loss,
        )
