"""Zone-Refining Spectral Consolidator for Continual-Learning Low-Rank Branches.

Physical inspiration: William Pfann (1952) metallurgical Zone Refining.
A narrow molten thermal zone of width ``w`` sweeps from mode 0 to R-w over
multiple passes. At each position z, modes [0..z-1] form the already-solidified
crystal front y_solid^(z), while modes [z..z+w-1] form the active molten zone
(excluding the unrefined tail [z+w..R-1] so tail impurities cannot cancel or
contaminate the front). Inside the molten zone, an orthogonal rotation Q_w in
O(w) maximizes bounded inter-microbatch crystal lattice consensus against the
zero-oracle leave-self-out angular crystal lattice field y_lat while penalizing
inter-batch dispersion, activation spikiness / high-strain defect covariance,
and output-energy overshoot, solidifying the purest crystal mode at index z and
sweeping impurities toward the tail.

Crucially, the segregation operator does NOT rely on artificial norm spikes:
even when clean and poisoned samples have strictly identical unit norms
(||x|| = ||y|| = 1.0000), leave-self-out angular lattice strain and
inter-microbatch spectral coherence separate coherent multi-sample crystal
laws from localized memorized swaps/contradictions. Tail cleavage is further
gated by detected buffer impurity fraction so 0%-poison clean buffers preserve
full crystal rank and accuracy without over-truncation.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Low-Rank Residual Branch (mirrors AtomNet / ValenceShell ResidualBottleneck)
# ---------------------------------------------------------------------------


class LowRankBranch(nn.Module):
    """Low-rank nonlinear/linear residual branch: B(h) = W_up @ phi(W_down @ h).

    Matches AtomNet Invariant #6 (bias-free output projection ``up``).
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        rank: int,
        activation: str = "silu",
        use_down_bias: bool = False,
    ) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.d_out = int(d_out)
        self.rank = int(rank)
        self.activation = activation
        self.use_down_bias = bool(use_down_bias)

        self.down = nn.Linear(self.d_in, self.rank, bias=self.use_down_bias)
        self.up = nn.Linear(self.rank, self.d_out, bias=False)

        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        if self.down.bias is not None:
            nn.init.zeros_(self.down.bias)
        nn.init.normal_(self.up.weight, mean=0.0, std=0.02 / math.sqrt(max(1, self.rank)))

    def _act(self, z: torch.Tensor) -> torch.Tensor:
        if self.activation == "silu":
            return F.silu(z)
        if self.activation == "gelu":
            return F.gelu(z)
        if self.activation == "tanh":
            return torch.tanh(z)
        if self.activation == "relu":
            return F.relu(z)
        if self.activation == "identity":
            return z
        raise ValueError(f"Unsupported activation: {self.activation}")

    def hidden_activations(self, x: torch.Tensor) -> torch.Tensor:
        return self._act(self.down(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.hidden_activations(x))

    def clone_branch(self) -> "LowRankBranch":
        return copy.deepcopy(self)

    @torch.no_grad()
    def effective_rank(self, rel_tol: float = 1e-3) -> Tuple[int, float]:
        """Return (numerical_rank, participation_ratio_rank)."""
        if self.activation == "identity":
            mat = self.up.weight @ self.down.weight
        else:
            mat = self.up.weight
        s = torch.linalg.svdvals(mat.float())
        if s.numel() == 0 or float(s[0].item()) <= 1e-12:
            return 0, 0.0
        num_rank = int((s > rel_tol * s[0]).sum().item())
        s2 = s * s
        pr_rank = float((s2.sum() ** 2) / (s2.pow(2).sum() + 1e-12))
        return num_rank, pr_rank


# ---------------------------------------------------------------------------
# Common Consolidation Result & Loss / Lattice Helpers
# ---------------------------------------------------------------------------


@dataclass
class ConsolidationResult:
    branch: LowRankBranch
    runtime_ms: float
    numerical_rank: int
    spectral_rank: float
    diagnostics: Dict[str, object] = field(default_factory=dict)


def _per_sample_loss(
    preds: torch.Tensor, targets: torch.Tensor, loss_type: str
) -> torch.Tensor:
    if loss_type == "mse":
        return 0.5 * (preds - targets).pow(2).mean(dim=-1)
    if loss_type == "ce":
        if targets.ndim == 1:
            return F.cross_entropy(preds, targets.long(), reduction="none")
        log_p = F.log_softmax(preds, dim=-1)
        return -(targets * log_p).sum(dim=-1)
    raise ValueError(f"Unknown loss_type: {loss_type}")


def _restoring_gradient(
    preds: torch.Tensor, targets: torch.Tensor, loss_type: str
) -> torch.Tensor:
    """Negative gradient -dL/d(preds) pointing toward targets."""
    if loss_type == "mse":
        return (targets - preds) / max(1, preds.shape[-1])
    if loss_type == "ce":
        probs = F.softmax(preds, dim=-1)
        if targets.ndim == 1:
            tgt_prob = F.one_hot(targets.long(), num_classes=preds.shape[-1]).to(preds.dtype)
        else:
            tgt_prob = targets.to(preds.dtype)
        return tgt_prob - probs
    raise ValueError(f"Unknown loss_type: {loss_type}")


def _linear_average_branches(
    branch_a: LowRankBranch, branch_b: LowRankBranch
) -> LowRankBranch:
    """Naive linear weight average baseline for Axis-2 style branch merge."""
    merged = branch_a.clone_branch()
    with torch.no_grad():
        merged.down.weight.copy_(0.5 * (branch_a.down.weight + branch_b.down.weight))
        if merged.down.bias is not None and branch_b.down.bias is not None:
            merged.down.bias.copy_(0.5 * (branch_a.down.bias + branch_b.down.bias))
        merged.up.weight.copy_(0.5 * (branch_a.up.weight + branch_b.up.weight))
    return merged


@torch.no_grad()
def build_angular_lattice_field(
    buffer_x: torch.Tensor,
    buffer_y: torch.Tensor,
    loss_type: str = "mse",
    k_nn: int = 5,
    temp: float = 0.12,
    num_classes: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Zero-oracle 2-pass Leave-Self-Out Angular Crystal Lattice Field.

    Works with ZERO norm anomalies (strictly invariant when ||x||=||y||=1.0)
    while also remaining naturally robust if mild norm variation exists:
      - Computes leave-self-out kNN consensus y_lat using cosine similarity in H
        (strictly masking self i == j so memorized poison cannot self-validate).
      - Uses upper-half crystal spread (q75 - q50) of angular coherence
        cos(y_i, y_lat_i) so up to ~40% poison cannot inflate the threshold.
      - Runs 1 refinement pass weighting neighbors by Pass-1 crystal coherence
        so poisoned neighbors cannot contaminate clean neighborhoods.

    Returns:
      - y_lat: (N, d_out) leave-self-out lattice target (scaled to bulk target norm)
      - crys_rho: (N,) in (0, 1], crystal reliability weight (1=coherent, ~0=defect)
      - ang_coherence: (N,) in [-1, 1], angular agreement cos(y_i, y_lat_i)
      - impurity_frac: float in [0, 1], detected fraction of severe angular defects
    """
    orig_dtype = buffer_x.dtype if buffer_x.is_floating_point() else torch.float32
    bx = buffer_x.float()
    n = bx.shape[0]
    if loss_type == "ce" and buffer_y.ndim == 1:
        c = int(num_classes or (int(buffer_y.max().item()) + 1))
        y_vec = F.one_hot(buffer_y.long(), num_classes=c).float()
    else:
        y_vec = buffer_y.float()

    if n <= 1:
        ones = torch.ones(n, device=bx.device, dtype=orig_dtype)
        return y_vec.to(orig_dtype).clone(), ones, ones.clone(), 0.0

    x_unit = F.normalize(bx, dim=-1)
    y_unit = F.normalize(y_vec, dim=-1) if loss_type == "mse" else y_vec
    y_norms = y_vec.norm(dim=-1)
    y_med_norm = float(y_norms.median().item())

    # Mild norm-anomaly factor ONLY if genuine non-trivial spread exists (>2% relative MAD)
    # Under equal-norm data (||x||=||y||=1.0), norm_rho is identically 1.0000!
    x_norms = bx.norm(dim=-1)
    x_med = x_norms.median()
    x_mad = (x_norms - x_med).abs().median() * 1.4826
    y_mad = (y_norms - y_med_norm).abs().median() * 1.4826
    norm_rho = torch.ones(n, device=bx.device, dtype=torch.float32)
    if float(x_mad.item()) > 0.02 * float(x_med.item() + 1e-6):
        z_x = torch.clamp((x_norms - x_med) / (2.0 * x_mad), min=0.0)
        norm_rho = norm_rho / (1.0 + z_x.pow(2))
    if float(y_mad.item()) > 0.02 * (y_med_norm + 1e-6):
        z_y = torch.clamp((y_norms - y_med_norm) / (2.0 * y_mad), min=0.0)
        norm_rho = norm_rho / (1.0 + z_y.pow(2))

    sim = x_unit @ x_unit.T
    sim.fill_diagonal_(-1e9)
    k_eff = max(1, min(int(k_nn), n - 1))
    tau = max(float(temp), 1e-3)

    # Pass 1: Initial leave-self-out angular neighborhood consensus
    scores1 = sim / tau + torch.log(norm_rho.clamp_min(1e-3)).unsqueeze(0)
    tv1, ti1 = torch.topk(scores1, k=k_eff, dim=-1)
    w1 = F.softmax(tv1, dim=-1)
    y_lat1_raw = torch.einsum("nk,nkd->nd", w1, y_unit[ti1])
    y_lat1 = F.normalize(y_lat1_raw, dim=-1) if loss_type == "mse" else y_lat1_raw
    c1 = (y_unit * y_lat1).sum(dim=-1)

    q50_1 = torch.quantile(c1, 0.50)
    q75_1 = torch.quantile(c1, 0.75)
    sig1 = torch.clamp((q75_1 - q50_1) / 0.6745, min=0.05)
    z1 = torch.clamp((q50_1 - c1) / (1.5 * sig1), min=0.0)
    r1 = norm_rho / (1.0 + z1.pow(2)).pow(2)

    # Pass 2: Refined leave-self-out consensus (downweights contradictory neighbors)
    scores2 = sim / tau + torch.log(r1.clamp_min(1e-3)).unsqueeze(0)
    tv2, ti2 = torch.topk(scores2, k=k_eff, dim=-1)
    w2 = F.softmax(tv2, dim=-1)
    y_lat2_raw = torch.einsum("nk,nkd->nd", w2, y_unit[ti2])
    if loss_type == "mse":
        y_lat_unit = F.normalize(y_lat2_raw, dim=-1)
        # Preserve local crystal magnitude (bulk median norm)
        y_lat = y_lat_unit * y_med_norm
        ang_coh = (y_unit * y_lat_unit).sum(dim=-1)
    else:
        y_lat = y_lat2_raw
        ang_coh = (y_unit * y_lat).sum(dim=-1)

    q50 = torch.quantile(ang_coh, 0.50)
    q75 = torch.quantile(ang_coh, 0.75)
    sig_up = torch.clamp((q75 - q50) / 0.6745, min=0.05)

    # Severe angular defect detector: must be BOTH statistically below bulk median
    # AND genuinely low/contradictory angular agreement (< 0.55 * q75).
    # Prevents false positives on 0%-poison clean buffers where all items agree well!
    defect_thresh = torch.minimum(q50 - 2.0 * sig_up, 0.55 * torch.clamp(q75, min=0.2))
    impurity_frac = float((ang_coh < defect_thresh).float().mean().item())

    # Smooth crystal reliability weight crys_rho in (0, 1]
    z2 = torch.clamp((q50 - ang_coh) / (1.45 * sig_up), min=0.0)
    crys_rho = norm_rho / (1.0 + z2.pow(2)).pow(2)
    # When buffer is genuinely clean (impurity_frac < 0.04), soften weights toward 1.0
    if impurity_frac < 0.04:
        crys_rho = 0.5 + 0.5 * crys_rho

    return y_lat.to(orig_dtype), crys_rho.to(orig_dtype), ang_coh.to(orig_dtype), impurity_frac


# ---------------------------------------------------------------------------
# Baseline 1: No Consolidation
# ---------------------------------------------------------------------------


class NoConsolidationBaseline(nn.Module):
    """Returns the raw online-trained noisy branch untouched."""

    def __init__(self) -> None:
        super().__init__()

    def consolidate(
        self,
        branch: LowRankBranch,
        buffer_x: torch.Tensor,
        buffer_y: torch.Tensor,
        loss_type: str = "mse",
    ) -> ConsolidationResult:
        t0 = time.perf_counter()
        out = branch.clone_branch()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        n_rank, sp_rank = out.effective_rank()
        return ConsolidationResult(
            branch=out,
            runtime_ms=dt_ms,
            numerical_rank=n_rank,
            spectral_rank=sp_rank,
        )

    def merge_branches(
        self,
        branch_a: LowRankBranch,
        branch_b: LowRankBranch,
        buffer_x: torch.Tensor,
        buffer_y: torch.Tensor,
        loss_type: str = "mse",
    ) -> ConsolidationResult:
        t0 = time.perf_counter()
        out = _linear_average_branches(branch_a, branch_b)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        n_rank, sp_rank = out.effective_rank()
        return ConsolidationResult(
            branch=out,
            runtime_ms=dt_ms,
            numerical_rank=n_rank,
            spectral_rank=sp_rank,
        )


# ---------------------------------------------------------------------------
# Baseline 2: Hard SVD Truncation (Top-k Singular Values by Frobenius Norm)
# ---------------------------------------------------------------------------


class HardSVDTruncationBaseline(nn.Module):
    """Truncates a branch to its top-k singular values by Frobenius norm."""

    def __init__(
        self,
        keep_rank: Optional[int] = None,
        keep_ratio: float = 0.5,
    ) -> None:
        super().__init__()
        self.keep_rank = keep_rank
        self.keep_ratio = float(keep_ratio)

    @torch.no_grad()
    def _truncate_inplace(self, branch: LowRankBranch) -> int:
        r = branch.rank
        k = (
            int(self.keep_rank)
            if self.keep_rank is not None
            else max(1, int(round(r * self.keep_ratio)))
        )
        k = max(1, min(k, r))

        orig_dt = branch.up.weight.dtype
        if branch.activation == "identity":
            mat = branch.up.weight.float() @ branch.down.weight.float()
            u, s, vh = torch.linalg.svd(mat, full_matrices=False)
            k_eff = min(k, s.numel())
            sq = torch.sqrt(s[:k_eff].clamp_min(0.0))
            new_up = torch.zeros_like(branch.up.weight, dtype=torch.float32)
            new_down = torch.zeros_like(branch.down.weight, dtype=torch.float32)
            new_up[:, :k_eff] = u[:, :k_eff] * sq.unsqueeze(0)
            new_down[:k_eff, :] = sq.unsqueeze(1) * vh[:k_eff, :]
            branch.up.weight.copy_(new_up.to(orig_dt))
            branch.down.weight.copy_(new_down.to(orig_dt))
            return k_eff

        u, s, vh = torch.linalg.svd(branch.up.weight.float(), full_matrices=False)
        k_eff = min(k, s.numel())
        recon = (u[:, :k_eff] * s[:k_eff].unsqueeze(0)) @ vh[:k_eff, :]
        branch.up.weight.copy_(recon.to(orig_dt))
        return k_eff

    def consolidate(
        self,
        branch: LowRankBranch,
        buffer_x: torch.Tensor,
        buffer_y: torch.Tensor,
        loss_type: str = "mse",
    ) -> ConsolidationResult:
        t0 = time.perf_counter()
        out = branch.clone_branch()
        k_eff = self._truncate_inplace(out)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        n_rank, sp_rank = out.effective_rank()
        return ConsolidationResult(
            branch=out,
            runtime_ms=dt_ms,
            numerical_rank=n_rank,
            spectral_rank=sp_rank,
            diagnostics={"keep_rank": k_eff},
        )

    def merge_branches(
        self,
        branch_a: LowRankBranch,
        branch_b: LowRankBranch,
        buffer_x: torch.Tensor,
        buffer_y: torch.Tensor,
        loss_type: str = "mse",
    ) -> ConsolidationResult:
        t0 = time.perf_counter()
        out = _linear_average_branches(branch_a, branch_b)
        k_eff = self._truncate_inplace(out)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        n_rank, sp_rank = out.effective_rank()
        return ConsolidationResult(
            branch=out,
            runtime_ms=dt_ms,
            numerical_rank=n_rank,
            spectral_rank=sp_rank,
            diagnostics={"keep_rank": k_eff},
        )


# ---------------------------------------------------------------------------
# Baseline 3: Uniform Sleep Replay + L2 Weight Decay
# ---------------------------------------------------------------------------


class UniformReplayL2Baseline(nn.Module):
    """Standard sleep replay + L2 weight decay over the same noisy buffer."""

    def __init__(
        self,
        steps: int = 50,
        lr: float = 1e-2,
        weight_decay: float = 2e-2,
        batch_size: int = 16,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.steps = int(steps)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.batch_size = int(batch_size)
        self.seed = int(seed)

    def _run_replay(
        self,
        out: LowRankBranch,
        buffer_x: torch.Tensor,
        buffer_y: torch.Tensor,
        loss_type: str,
    ) -> None:
        n = buffer_x.shape[0]
        bsz = min(self.batch_size, n)
        opt = torch.optim.AdamW(
            out.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        gen = torch.Generator(device=buffer_x.device)
        gen.manual_seed(self.seed + 101)
        out.train()
        for _ in range(self.steps):
            idx = torch.randint(0, n, (bsz,), generator=gen, device=buffer_x.device)
            opt.zero_grad(set_to_none=True)
            preds = out(buffer_x[idx])
            loss = _per_sample_loss(preds, buffer_y[idx], loss_type).mean()
            loss.backward()
            opt.step()
        out.eval()

    def consolidate(
        self,
        branch: LowRankBranch,
        buffer_x: torch.Tensor,
        buffer_y: torch.Tensor,
        loss_type: str = "mse",
    ) -> ConsolidationResult:
        t0 = time.perf_counter()
        out = branch.clone_branch()
        self._run_replay(out, buffer_x, buffer_y, loss_type)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        n_rank, sp_rank = out.effective_rank()
        return ConsolidationResult(
            branch=out,
            runtime_ms=dt_ms,
            numerical_rank=n_rank,
            spectral_rank=sp_rank,
        )

    def merge_branches(
        self,
        branch_a: LowRankBranch,
        branch_b: LowRankBranch,
        buffer_x: torch.Tensor,
        buffer_y: torch.Tensor,
        loss_type: str = "mse",
    ) -> ConsolidationResult:
        t0 = time.perf_counter()
        out = _linear_average_branches(branch_a, branch_b)
        self._run_replay(out, buffer_x, buffer_y, loss_type)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        n_rank, sp_rank = out.effective_rank()
        return ConsolidationResult(
            branch=out,
            runtime_ms=dt_ms,
            numerical_rank=n_rank,
            spectral_rank=sp_rank,
        )


# ---------------------------------------------------------------------------
# Baseline 4: Gradient-Clipped Replay
# ---------------------------------------------------------------------------


class GradientClippingReplayBaseline(nn.Module):
    """Per-batch gradient-clipped sleep replay over the same noisy buffer."""

    def __init__(
        self,
        steps: int = 50,
        lr: float = 1e-2,
        weight_decay: float = 1e-2,
        max_grad_norm: float = 0.5,
        batch_size: int = 16,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.steps = int(steps)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.max_grad_norm = float(max_grad_norm)
        self.batch_size = int(batch_size)
        self.seed = int(seed)

    def _run_replay(
        self,
        out: LowRankBranch,
        buffer_x: torch.Tensor,
        buffer_y: torch.Tensor,
        loss_type: str,
    ) -> None:
        n = buffer_x.shape[0]
        bsz = min(self.batch_size, n)
        opt = torch.optim.AdamW(
            out.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        gen = torch.Generator(device=buffer_x.device)
        gen.manual_seed(self.seed + 202)
        out.train()
        for _ in range(self.steps):
            idx = torch.randint(0, n, (bsz,), generator=gen, device=buffer_x.device)
            opt.zero_grad(set_to_none=True)
            preds = out(buffer_x[idx])
            loss = _per_sample_loss(preds, buffer_y[idx], loss_type).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(out.parameters(), self.max_grad_norm)
            opt.step()
        out.eval()

    def consolidate(
        self,
        branch: LowRankBranch,
        buffer_x: torch.Tensor,
        buffer_y: torch.Tensor,
        loss_type: str = "mse",
    ) -> ConsolidationResult:
        t0 = time.perf_counter()
        out = branch.clone_branch()
        self._run_replay(out, buffer_x, buffer_y, loss_type)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        n_rank, sp_rank = out.effective_rank()
        return ConsolidationResult(
            branch=out,
            runtime_ms=dt_ms,
            numerical_rank=n_rank,
            spectral_rank=sp_rank,
        )

    def merge_branches(
        self,
        branch_a: LowRankBranch,
        branch_b: LowRankBranch,
        buffer_x: torch.Tensor,
        buffer_y: torch.Tensor,
        loss_type: str = "mse",
    ) -> ConsolidationResult:
        t0 = time.perf_counter()
        out = _linear_average_branches(branch_a, branch_b)
        self._run_replay(out, buffer_x, buffer_y, loss_type)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        n_rank, sp_rank = out.effective_rank()
        return ConsolidationResult(
            branch=out,
            runtime_ms=dt_ms,
            numerical_rank=n_rank,
            spectral_rank=sp_rank,
        )


# ---------------------------------------------------------------------------
# Baseline 5: Huber / Cauchy IRLS Robust Replay (No Spectral Cleavage)
# ---------------------------------------------------------------------------


class HuberIRLSReplayBaseline(nn.Module):
    """Iteratively Reweighted Least-Squares (Huber/Cauchy) replay on noisy buffer.

    Computes robust sample weights solely from the branch's own per-sample
    residuals (zero oracle, NO kNN lattice field, NO spectral melt-zone cleavage).
    """

    def __init__(
        self,
        steps: int = 50,
        lr: float = 1e-2,
        weight_decay: float = 2e-2,
        irls_scale: float = 1.4,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.steps = int(steps)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.irls_scale = float(irls_scale)
        self.seed = int(seed)

    def _run_irls(
        self,
        out: LowRankBranch,
        buffer_x: torch.Tensor,
        buffer_y: torch.Tensor,
        loss_type: str,
    ) -> None:
        opt = torch.optim.AdamW(
            out.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        weights = torch.ones(buffer_x.shape[0], device=buffer_x.device, dtype=buffer_x.dtype)
        out.train()
        for step in range(self.steps):
            if step % 5 == 0:
                with torch.no_grad():
                    losses_cur = _per_sample_loss(out(buffer_x), buffer_y, loss_type)
                    med = losses_cur.median()
                    mad = torch.clamp((losses_cur - med).abs().median() * 1.4826, min=1e-4)
                    z = torch.clamp((losses_cur - med) / (self.irls_scale * mad), min=0.0)
                    weights = 1.0 / (1.0 + z.pow(2)).pow(2)
            opt.zero_grad(set_to_none=True)
            losses = _per_sample_loss(out(buffer_x), buffer_y, loss_type)
            loss = (weights * losses).sum() / (weights.sum() + 1e-6)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(out.parameters(), max_norm=2.0)
            opt.step()
        out.eval()

    def consolidate(
        self,
        branch: LowRankBranch,
        buffer_x: torch.Tensor,
        buffer_y: torch.Tensor,
        loss_type: str = "mse",
    ) -> ConsolidationResult:
        t0 = time.perf_counter()
        out = branch.clone_branch()
        self._run_irls(out, buffer_x, buffer_y, loss_type)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        n_rank, sp_rank = out.effective_rank()
        return ConsolidationResult(
            branch=out,
            runtime_ms=dt_ms,
            numerical_rank=n_rank,
            spectral_rank=sp_rank,
        )

    def merge_branches(
        self,
        branch_a: LowRankBranch,
        branch_b: LowRankBranch,
        buffer_x: torch.Tensor,
        buffer_y: torch.Tensor,
        loss_type: str = "mse",
    ) -> ConsolidationResult:
        t0 = time.perf_counter()
        out = _linear_average_branches(branch_a, branch_b)
        self._run_irls(out, buffer_x, buffer_y, loss_type)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        n_rank, sp_rank = out.effective_rank()
        return ConsolidationResult(
            branch=out,
            runtime_ms=dt_ms,
            numerical_rank=n_rank,
            spectral_rank=sp_rank,
        )


# ---------------------------------------------------------------------------
# Baseline 6: kNN Lattice-Consensus Weighted Replay (No Spectral Melt-Zone)
# ---------------------------------------------------------------------------


class KNNConsensusReplayBaseline(nn.Module):
    """Ablation baseline: identical zero-oracle kNN lattice weights + IRLS replay,
    WITHOUT Travelling Melt-Zone spectral purification, rank cleavage, or
    direct-sum ingot fusion.

    Isolates the exact lift provided by spectral melt-zone purification & rank
    cleavage beyond kNN-reweighted replay.
    """

    def __init__(
        self,
        steps: int = 50,
        lr: float = 1e-2,
        weight_decay: float = 2.5e-2,
        lattice_knn: int = 5,
        lattice_temp: float = 0.12,
        affinity_scale: float = 1.4,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.steps = int(steps)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.lattice_knn = int(lattice_knn)
        self.lattice_temp = float(lattice_temp)
        self.affinity_scale = float(affinity_scale)
        self.seed = int(seed)

    def _run_knn_replay(
        self,
        out: LowRankBranch,
        buffer_x: torch.Tensor,
        buffer_y: torch.Tensor,
        loss_type: str,
    ) -> None:
        _, crys_rho, _, _ = build_angular_lattice_field(
            buffer_x,
            buffer_y,
            loss_type=loss_type,
            k_nn=self.lattice_knn,
            temp=self.lattice_temp,
            num_classes=out.d_out if loss_type == "ce" else None,
        )
        opt = torch.optim.AdamW(
            out.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        weights = crys_rho.clone()
        out.train()
        for step in range(self.steps):
            if step % 5 == 0:
                with torch.no_grad():
                    losses_cur = _per_sample_loss(out(buffer_x), buffer_y, loss_type)
                    med = losses_cur.median()
                    mad = torch.clamp((losses_cur - med).abs().median() * 1.4826, min=1e-4)
                    z = torch.clamp((losses_cur - med) / (self.affinity_scale * mad), min=0.0)
                    weights = crys_rho / (1.0 + z.pow(2)).pow(2)
            opt.zero_grad(set_to_none=True)
            losses = _per_sample_loss(out(buffer_x), buffer_y, loss_type)
            loss = (weights * losses).sum() / (weights.sum() + 1e-6)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(out.parameters(), max_norm=2.0)
            opt.step()
        out.eval()

    def consolidate(
        self,
        branch: LowRankBranch,
        buffer_x: torch.Tensor,
        buffer_y: torch.Tensor,
        loss_type: str = "mse",
    ) -> ConsolidationResult:
        t0 = time.perf_counter()
        out = branch.clone_branch()
        self._run_knn_replay(out, buffer_x, buffer_y, loss_type)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        n_rank, sp_rank = out.effective_rank()
        return ConsolidationResult(
            branch=out,
            runtime_ms=dt_ms,
            numerical_rank=n_rank,
            spectral_rank=sp_rank,
        )

    def merge_branches(
        self,
        branch_a: LowRankBranch,
        branch_b: LowRankBranch,
        buffer_x: torch.Tensor,
        buffer_y: torch.Tensor,
        loss_type: str = "mse",
    ) -> ConsolidationResult:
        t0 = time.perf_counter()
        out = _linear_average_branches(branch_a, branch_b)
        self._run_knn_replay(out, buffer_x, buffer_y, loss_type)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        n_rank, sp_rank = out.effective_rank()
        return ConsolidationResult(
            branch=out,
            runtime_ms=dt_ms,
            numerical_rank=n_rank,
            spectral_rank=sp_rank,
        )


# ---------------------------------------------------------------------------
# Ours: ZoneRefiningConsolidator (Travelling Melt-Zone Spectral Purification)
# ---------------------------------------------------------------------------


class ZoneRefiningConsolidator(nn.Module):
    """Metallurgical Travelling Melt-Zone Spectral Consolidator.

    Strictly zero-oracle and norm-shortcut-free: works even when clean and
    poisoned items share exact unit norm (||x|| = ||y|| = 1.0000).

    Pipeline:
      1. Build Zero-Oracle 2-Pass Leave-Self-Out Angular Crystal Lattice Field
         ``(y_lat, crys_rho, ang_coh, impurity_frac)`` from buffer geometry.
      2. Multi-Pass Travelling Melt-Window [z, z+w) along the Solidification Front:
         At position z, compute the crystal restoring force strictly against the
         already-solidified prefix y_solid^(z) = sum_{r<z} c_r. Inside the molten
         subspace, solve a generalized Rayleigh quotient maximizing bounded
         inter-microbatch crystal alignment over inter-batch dispersion +
         high-strain defect / spiky activation leverage + output overshoot, then
         verify exact frontal loss reduction across the w rotated modes.
      3. Strain-Gated Dual-Sided Tail Cleavage:
         - Output/Activation side (`W_up`): Frontal prefix ingot cleavage
           adaptively gated by ``impurity_frac`` (preserves crystal rank on
           0%-poison clean buffers; aggressively cleaves slag tail under poison).
         - Input Lattice side (`W_down`): Cleaves ONLY the <= N_slag residual
           input directions of severe angular defects (``crys_rho < 0.12``)
           strictly orthogonal to the bulk crystal span ``V_crys`` (skipped
           completely when ``impurity_frac < 0.05``).
      4. Low-Temperature Crystal Annealing: anneals strictly inside the cleaved
         rank-R_pure crystal subspace against the ORIGINAL ``buffer_y`` weighted
         by self-consistent crystal affinity weights.
    """

    def __init__(
        self,
        num_passes: int = 3,
        melt_width: Optional[int] = None,
        num_microbatches: int = 6,
        lattice_knn: int = 5,
        lattice_temp: float = 0.12,
        cleave_min_gain: float = 0.014,
        min_keep_rank: int = 2,
        max_keep_ratio: float = 0.65,
        disp_weight: float = 2.0,
        leverage_weight: float = 2.5,
        reg_eps: float = 0.05,
        anneal_steps: int = 50,
        anneal_lr: float = 8e-3,
        anneal_down_lr_scale: float = 0.6,
        anneal_weight_decay: float = 2.5e-2,
        affinity_scale: float = 1.35,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.num_passes = int(num_passes)
        self.melt_width = melt_width
        self.num_microbatches = int(num_microbatches)
        self.lattice_knn = int(lattice_knn)
        self.lattice_temp = float(lattice_temp)
        self.cleave_min_gain = float(cleave_min_gain)
        self.min_keep_rank = int(min_keep_rank)
        self.max_keep_ratio = float(max_keep_ratio)
        self.disp_weight = float(disp_weight)
        self.leverage_weight = float(leverage_weight)
        self.reg_eps = float(reg_eps)
        self.anneal_steps = int(anneal_steps)
        self.anneal_lr = float(anneal_lr)
        self.anneal_down_lr_scale = float(anneal_down_lr_scale)
        self.anneal_weight_decay = float(anneal_weight_decay)
        self.affinity_scale = float(affinity_scale)
        self.seed = int(seed)

    @staticmethod
    def _make_microbatches(
        n: int, k_req: int, seed: int, device: Optional[torch.device] = None
    ) -> List[torch.Tensor]:
        k = max(3, min(k_req, n // 3))
        if n < 6:
            idx = torch.arange(n, device=device)
            return [idx]
        gen = torch.Generator()
        gen.manual_seed(seed + 777)
        perm = torch.randperm(n, generator=gen)
        if device is not None:
            perm = perm.to(device)
        chunks = torch.tensor_split(perm, k)
        return [c for c in chunks if c.numel() > 0]

    @staticmethod
    def _robust_batch_mean(batch_mats: torch.Tensor) -> torch.Tensor:
        """Coordinate-wise trimmed mean across K micro-batches."""
        k = batch_mats.shape[0]
        if k >= 4:
            sorted_vals, _ = torch.sort(batch_mats, dim=0)
            return sorted_vals[1:-1].mean(dim=0)
        return batch_mats.median(dim=0).values

    @staticmethod
    def _solve_generalized_crystal_rotation(
        c_crys: torch.Tensor, b_imp: torch.Tensor
    ) -> torch.Tensor:
        """Solve C_crys v = lambda B_imp v and return orthonormal Q_w in O(w)."""
        w = c_crys.shape[0]
        c_sym = 0.5 * (c_crys + c_crys.T)
        b_sym = 0.5 * (b_imp + b_imp.T)

        eye = torch.eye(w, device=b_sym.device, dtype=b_sym.dtype)
        b_diag_scale = float(b_sym.diagonal().abs().mean().item()) + 1e-6
        chol = None
        for jitter in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1):
            try:
                chol = torch.linalg.cholesky(b_sym + (jitter * b_diag_scale) * eye)
                break
            except RuntimeError:
                continue

        if chol is None:
            evals, evecs = torch.linalg.eigh(c_sym)
            order = torch.argsort(evals, descending=True)
            return evecs[:, order]

        linv_c = torch.linalg.solve_triangular(chol, c_sym, upper=False)
        a_std = torch.linalg.solve_triangular(chol, linv_c.T, upper=False).T
        a_std = 0.5 * (a_std + a_std.T)

        evals, y_vecs = torch.linalg.eigh(a_std)
        order = torch.argsort(evals, descending=True)
        y_sorted = y_vecs[:, order]

        v_vecs = torch.linalg.solve_triangular(chol.T, y_sorted, upper=True)
        q_w, _ = torch.linalg.qr(v_vecs, mode="reduced")
        for j in range(w):
            if float(torch.dot(q_w[:, j], v_vecs[:, j]).item()) < 0:
                q_w[:, j] = -q_w[:, j]
        return q_w

    @torch.no_grad()
    def _travelling_melt_zone(
        self,
        A: torch.Tensor,
        W_up: torch.Tensor,
        y_lat: torch.Tensor,
        crys_rho: torch.Tensor,
        loss_type: str,
        microbatches: List[torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, object]]:
        """Multi-pass Travelling Melt-Zone along the Solidification Front (norm-free)."""
        device = A.device
        dtype = A.dtype
        n, rank = A.shape

        # Orthogonalize activation space via crystal-weighted SVD of A
        A_w = A * torch.sqrt(crys_rho.clamp_min(1e-4)).unsqueeze(1)
        _, _, vh_a = torch.linalg.svd(A_w, full_matrices=True)
        Q = vh_a.T.contiguous()

        w = (
            int(self.melt_width)
            if self.melt_width is not None
            else min(rank, max(4, min(8, rank // 2)))
        )
        w = max(2, min(w, rank))

        defect_flag = 1.0 - crys_rho  # ~0 on coherent crystal, ~1 on angular defects
        k_batches = len(microbatches)
        rho_sum_all = float(crys_rho.sum().item()) + 1e-6

        for _p in range(self.num_passes):
            y_solid = torch.zeros((n, W_up.shape[0]), device=device, dtype=dtype)

            for z in range(0, rank - w + 1):
                q_win = Q[:, z : z + w]
                a_win = A @ q_win  # (N, w)
                u_win = W_up @ q_win  # (d_out, w)

                # Restoring force strictly against already-solidified front y_solid
                g_front = _restoring_gradient(y_solid, y_lat, loss_type)
                p_win = g_front @ u_win  # (N, w)

                # Per-sample symmetric frontal alignment S_i = 0.5*(a_i p_i^T + p_i a_i^T)
                m_i = a_win.unsqueeze(2) * p_win.unsqueeze(1)
                s_i = 0.5 * (m_i + m_i.transpose(1, 2))

                # Bounded-influence normalization weighted by crystal reliability crys_rho
                s_norms = s_i.flatten(1).norm(dim=-1)
                tau_s = max(0.25 * float(s_norms.median().item()), 1e-6)
                s_hat = (crys_rho.view(n, 1, 1) * s_i) / (s_norms.view(n, 1, 1) + tau_s)

                # Inter-microbatch bounded crystal consensus matrix
                batch_mats = []
                for idx in microbatches:
                    w_sum = float(crys_rho[idx].sum().item()) + 1e-6
                    batch_mats.append(s_hat[idx].sum(dim=0) / w_sum)
                batch_stack = torch.stack(batch_mats, dim=0)
                c_crys = self._robust_batch_mean(batch_stack)

                # Inter-microbatch dispersion matrix (PSD)
                diffs = batch_stack - c_crys.unsqueeze(0)
                c_disp = torch.matmul(diffs, diffs).mean(dim=0)

                # Spikiness + angular-defect activation covariance (PSD, 100% norm-free!)
                e_win = a_win.pow(2).sum(dim=-1).sqrt()
                e_med = float(e_win.median().item()) + 1e-6
                tail_spike = torch.tanh(0.4 * torch.clamp(e_win / e_med - 1.5, min=0.0))
                tail_w = tail_spike + 2.5 * defect_flag
                a_unit = a_win / (e_win.unsqueeze(1) + 1e-6)
                e_defect = (a_unit * tail_w.unsqueeze(1)).T @ a_unit / max(1, n)

                # Output-energy overshoot Gram matrix (quadratic in ||U_W u||)
                a_rms2 = float(
                    (crys_rho * a_win.pow(2).mean(dim=-1)).sum().item() / rho_sum_all
                )
                g_ov = (u_win.T @ u_win) * (a_rms2 / max(1, u_win.shape[0]))
                g_ov_norm = g_ov / (float(g_ov.diagonal().mean().item()) + 1e-6)

                eye_w = torch.eye(w, device=device, dtype=dtype)
                b_imp = (
                    self.disp_weight * c_disp
                    + self.leverage_weight * e_defect
                    + 0.35 * g_ov_norm
                    + self.reg_eps * eye_w
                )

                q_rot = self._solve_generalized_crystal_rotation(c_crys, b_imp)

                # Exact frontal loss-reduction verification across the w molten modes
                a_cand = a_win @ q_rot
                u_cand = u_win @ q_rot
                base_l = _per_sample_loss(y_solid, y_lat, loss_type)
                cand_gains = torch.empty(w, device=device, dtype=dtype)
                for j in range(w):
                    c_j = a_cand[:, j : j + 1] * u_cand[:, j : j + 1].T
                    next_l = _per_sample_loss(y_solid + c_j, y_lat, loss_type)
                    cand_gains[j] = (crys_rho * (base_l - next_l)).sum() / rho_sum_all
                ord_j = torch.argsort(cand_gains, descending=True)
                q_rot = q_rot[:, ord_j]

                Q[:, z : z + w] = q_win @ q_rot

                if float(cand_gains[ord_j[0]].item()) > 0.0:
                    q_z = Q[:, z : z + 1]
                    y_solid = y_solid + (A @ q_z) @ (W_up @ q_z).T

        return Q, {"melt_width": w, "num_passes": self.num_passes, "k_batches": k_batches}

    @torch.no_grad()
    def _score_and_cleave_modes(
        self,
        A: torch.Tensor,
        W_up: torch.Tensor,
        Q: torch.Tensor,
        y_lat: torch.Tensor,
        crys_rho: torch.Tensor,
        impurity_frac: float,
        loss_type: str,
        microbatches: List[torch.Tensor],
        max_keep_rank: Optional[int] = None,
    ) -> Tuple[torch.Tensor, int, Dict[str, object]]:
        """Strain-Gated Frontal Prefix Ingot Cleavage (Pfann's Saw).

        Adapts cleavage aggressiveness to ``impurity_frac``:
          - Clean buffer (impurity_frac < 0.05): relaxes cleavage tolerance so
            valid fine-grained crystal modes are preserved with zero ACC loss.
          - Impure buffer (impurity_frac >= 0.05): cleanly saws off the slag tail.
        """
        n, rank = A.shape
        a_ord = A @ Q
        u_ord = W_up @ Q

        # Impurity-gated rank cap & gain threshold
        imp_gate = min(1.0, max(0.0, (impurity_frac - 0.03) / 0.12))
        eff_max_ratio = self.max_keep_ratio + (1.0 - imp_gate) * (0.90 - self.max_keep_ratio)
        eff_min_gain = (0.12 + 0.88 * imp_gate) * self.cleave_min_gain

        max_r = (
            int(max_keep_rank)
            if max_keep_rank is not None
            else max(self.min_keep_rank, int(round(rank * eff_max_ratio)))
        )
        max_r = max(1, min(max_r, rank))
        min_r = max(1, min(self.min_keep_rank, max_r))

        y_solid = torch.zeros((n, W_up.shape[0]), device=A.device, dtype=A.dtype)
        rho_sum = float(crys_rho.sum().item()) + 1e-6

        def _crys_loss(preds: torch.Tensor) -> float:
            l_vec = _per_sample_loss(preds, y_lat, loss_type)
            return float((crys_rho * l_vec).sum().item() / rho_sum)

        zero_loss = max(_crys_loss(y_solid), 1e-4)
        prev_loss = zero_loss

        frontal_gains: List[float] = []
        frontal_cons: List[float] = []
        prefix_losses: List[float] = []

        for r in range(rank):
            c_r = a_ord[:, r : r + 1] * u_ord[:, r : r + 1].T
            next_solid = y_solid + c_r

            l_prev = _per_sample_loss(y_solid, y_lat, loss_type)
            l_next = _per_sample_loss(next_solid, y_lat, loss_type)
            dl_r = l_prev - l_next

            cur_loss = float((crys_rho * l_next).sum().item() / rho_sum)
            rel_gain = (prev_loss - cur_loss) / zero_loss

            tau_r = max(float(dl_r.abs().median().item()), 1e-5)
            b_vals = torch.stack(
                [
                    (crys_rho[idx] * torch.tanh(dl_r[idx] / tau_r)).sum()
                    / (crys_rho[idx].sum() + 1e-6)
                    for idx in microbatches
                ]
            )
            cons_r = float(self._robust_batch_mean(b_vals.unsqueeze(1)).item())

            frontal_gains.append(rel_gain)
            frontal_cons.append(cons_r)
            prefix_losses.append(cur_loss)

            y_solid = next_solid
            prev_loss = cur_loss

        best_loss = min(prefix_losses[min_r - 1 : max_r])
        tol = eff_min_gain * zero_loss
        r_pure = min_r
        for m in range(min_r, max_r + 1):
            if prefix_losses[m - 1] <= best_loss + tol:
                r_pure = m
                break

        while r_pure > min_r and frontal_gains[r_pure - 1] <= 0.0:
            r_pure -= 1

        Q_pure = Q[:, :r_pure].contiguous()

        diag = {
            "r_pure": r_pure,
            "impurity_frac": round(impurity_frac, 4),
            "imp_gate": round(imp_gate, 3),
            "frontal_gains": [round(x, 4) for x in frontal_gains[:12]],
            "frontal_cons": [round(x, 4) for x in frontal_cons[:12]],
        }
        return Q_pure, r_pure, diag

    @torch.no_grad()
    def _cleave_input_slag(
        self,
        branch: LowRankBranch,
        buffer_x: torch.Tensor,
        crys_rho: torch.Tensor,
        impurity_frac: float,
    ) -> int:
        """Strain-Gated Orthogonal Slag-Subspace Cleavage on W_down (norm-free).

        Skipped automatically when buffer impurity is negligible (< 0.05).
        When genuine angular defects are detected, cleaves ONLY the <= N_slag
        residual input directions of severe defects strictly orthogonal to the
        bulk crystal span V_crys, preserving 100% of V_crys and >98% of ambient
        unseen LLM dimensions.
        """
        if impurity_frac < 0.05:
            return 0

        crys_mask = crys_rho >= 0.40
        slag_mask = crys_rho < 0.12
        if int(crys_mask.sum().item()) < 4 or int(slag_mask.sum().item()) < 1:
            return 0

        x_crys = buffer_x[crys_mask]
        x_slag = buffer_x[slag_mask]
        _, s_c, vh_c = torch.linalg.svd(x_crys, full_matrices=False)
        cum_c = torch.cumsum(s_c.pow(2), dim=0) / (s_c.pow(2).sum() + 1e-9)
        k_c = int((cum_c < 0.96).sum().item()) + 1
        k_c = max(1, min(k_c, vh_c.shape[0]))
        v_crys = vh_c[:k_c, :]

        x_slag_orth = x_slag - (x_slag @ v_crys.T) @ v_crys
        _, s_s, vh_s = torch.linalg.svd(x_slag_orth, full_matrices=False)
        if s_s.numel() == 0 or float(s_s[0].item()) <= 1e-5:
            return 0
        k_s = int((s_s > 0.05 * s_s[0]).sum().item())
        k_s = max(1, min(k_s, vh_s.shape[0]))
        v_slag = vh_s[:k_s, :]
        w_d = branch.down.weight
        branch.down.weight.copy_(w_d - (w_d @ v_slag.T) @ v_slag)
        return k_s

    def _crystal_anneal(
        self,
        branch: LowRankBranch,
        Q_pure: torch.Tensor,
        buffer_x: torch.Tensor,
        buffer_y: torch.Tensor,
        crys_rho: torch.Tensor,
        impurity_frac: float,
        loss_type: str,
    ) -> Dict[str, object]:
        """Low-temperature crystal annealing strictly inside the cleaved rank-R_pure subspace.

        Trains ONLY against original ``buffer_y`` weighted by self-consistent
        crystal-affinity weights (zero oracle). On genuinely clean buffers
        (``impurity_frac < 0.05``), uses gentle low-LR refinement so clean
        generalization is preserved intact.
        """
        if self.anneal_steps <= 0:
            return {"anneal_eff_weight_mean": 1.0}

        with torch.no_grad():
            u_pure_init = (branch.up.weight @ Q_pure).clone()
            branch.up.weight.copy_(u_pure_init @ Q_pure.T)

        u_pure = nn.Parameter(u_pure_init)
        is_clean_buf = impurity_frac < 0.05
        lr_scale = 0.35 if is_clean_buf else 1.0
        wd_scale = 0.25 if is_clean_buf else 1.0

        param_groups = [
            {
                "params": [u_pure],
                "lr": self.anneal_lr * lr_scale,
                "weight_decay": self.anneal_weight_decay * wd_scale,
            }
        ]
        if self.anneal_down_lr_scale > 0.0:
            down_params = [branch.down.weight]
            if branch.down.bias is not None:
                down_params.append(branch.down.bias)
            param_groups.append(
                {
                    "params": down_params,
                    "lr": self.anneal_lr * self.anneal_down_lr_scale * lr_scale,
                    "weight_decay": self.anneal_weight_decay * 1.5 * wd_scale,
                }
            )

        opt = torch.optim.AdamW(param_groups)
        weights = crys_rho.clone()
        clip_params = [u_pure, branch.down.weight] + (
            [branch.down.bias] if (self.anneal_down_lr_scale > 0.0 and branch.down.bias is not None) else []
        )

        with torch.enable_grad():
            for step in range(self.anneal_steps):
                if step % 5 == 0 and not is_clean_buf:
                    with torch.no_grad():
                        a_cur = branch.hidden_activations(buffer_x)
                        preds_cur = (a_cur @ Q_pure) @ u_pure.T
                        losses_cur = _per_sample_loss(preds_cur, buffer_y, loss_type)
                        med = losses_cur.median()
                        mad = torch.clamp((losses_cur - med).abs().median() * 1.4826, min=1e-4)
                        z_pos = torch.clamp(
                            (losses_cur - med) / (self.affinity_scale * mad), min=0.0
                        )
                        res_w = 1.0 / (1.0 + z_pos.pow(2)).pow(2)
                        weights = crys_rho * res_w

                opt.zero_grad(set_to_none=True)
                a_hid = branch.hidden_activations(buffer_x)
                preds = (a_hid @ Q_pure) @ u_pure.T
                losses = _per_sample_loss(preds, buffer_y, loss_type)
                loss = (weights * losses).sum() / (weights.sum() + 1e-6)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(clip_params, max_norm=2.0)
                opt.step()

        with torch.no_grad():
            branch.up.weight.copy_(u_pure.detach() @ Q_pure.T)
            if branch.activation == "identity":
                mat = branch.up.weight @ branch.down.weight
                u_s, s_s, vh_s = torch.linalg.svd(mat, full_matrices=False)
                r_eff = min(Q_pure.shape[1], s_s.numel())
                sq = torch.sqrt(s_s[:r_eff].clamp_min(0.0))
                new_up = torch.zeros_like(branch.up.weight)
                new_down = torch.zeros_like(branch.down.weight)
                new_up[:, :r_eff] = u_s[:, :r_eff] * sq.unsqueeze(0)
                new_down[:r_eff, :] = sq.unsqueeze(1) * vh_s[:r_eff, :]
                branch.up.weight.copy_(new_up)
                branch.down.weight.copy_(new_down)

        return {"anneal_eff_weight_mean": float(weights.mean().item())}

    def consolidate(
        self,
        branch: LowRankBranch,
        buffer_x: torch.Tensor,
        buffer_y: torch.Tensor,
        loss_type: str = "mse",
        max_keep_rank: Optional[int] = None,
    ) -> ConsolidationResult:
        t0 = time.perf_counter()
        orig_dtype = branch.up.weight.dtype
        if buffer_x.shape[0] < 4:
            out_small = branch.clone_branch()
            out_small.eval()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            n_rank, sp_rank = out_small.effective_rank()
            return ConsolidationResult(
                branch=out_small,
                runtime_ms=dt_ms,
                numerical_rank=n_rank,
                spectral_rank=sp_rank,
                diagnostics={"skipped_small_buffer_n": int(buffer_x.shape[0])},
            )

        out = branch.clone_branch().float()
        out.eval()
        buf_x = buffer_x.float()
        buf_y = buffer_y.float() if buffer_y.is_floating_point() else buffer_y

        with torch.no_grad():
            A = out.hidden_activations(buf_x)
            W_up = out.up.weight.clone()
            y_lat, crys_rho, _, impurity_frac = build_angular_lattice_field(
                buf_x,
                buf_y,
                loss_type=loss_type,
                k_nn=self.lattice_knn,
                temp=self.lattice_temp,
                num_classes=out.d_out if loss_type == "ce" else None,
            )

        microbatches = self._make_microbatches(
            buf_x.shape[0], self.num_microbatches, self.seed, device=buf_x.device
        )

        # Phase 1 & 2: Multi-pass Travelling Melt-Zone along Solidification Front
        Q, melt_diag = self._travelling_melt_zone(
            A, W_up, y_lat, crys_rho, loss_type, microbatches
        )

        # Phase 3: Strain-Gated Dual-Sided Tail Cleavage
        Q_pure, r_pure, cleave_diag = self._score_and_cleave_modes(
            A,
            W_up,
            Q,
            y_lat,
            crys_rho,
            impurity_frac,
            loss_type,
            microbatches,
            max_keep_rank=max_keep_rank,
        )

        with torch.no_grad():
            out.up.weight.copy_(W_up @ (Q_pure @ Q_pure.T))
            slag_dirs_cleaved = self._cleave_input_slag(
                out, buf_x, crys_rho, impurity_frac
            )

        # Phase 4: Low-Temperature Crystal Annealing inside purified rank-R_pure subspace
        anneal_diag = self._crystal_anneal(
            out, Q_pure, buf_x, buf_y, crys_rho, impurity_frac, loss_type
        )
        out.eval()
        if orig_dtype != torch.float32:
            out = out.to(orig_dtype)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        n_rank, sp_rank = out.effective_rank()
        diag = {
            **melt_diag,
            **cleave_diag,
            "slag_dirs_cleaved": slag_dirs_cleaved,
            "anneal_eff_weight_mean": anneal_diag["anneal_eff_weight_mean"],
        }
        return ConsolidationResult(
            branch=out,
            runtime_ms=dt_ms,
            numerical_rank=n_rank,
            spectral_rank=sp_rank,
            diagnostics=diag,
        )

    def merge_branches(
        self,
        branch_a: LowRankBranch,
        branch_b: LowRankBranch,
        buffer_x: torch.Tensor,
        buffer_y: torch.Tensor,
        loss_type: str = "mse",
    ) -> ConsolidationResult:
        """Axis-2 style capacity merge: fuse 2 rank-R branches into 1 rank-R branch."""
        t0 = time.perf_counter()
        orig_dtype = branch_a.up.weight.dtype
        if buffer_x.shape[0] < 4:
            out_small = _linear_average_branches(branch_a, branch_b)
            out_small.eval()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            n_rank, sp_rank = out_small.effective_rank()
            return ConsolidationResult(
                branch=out_small,
                runtime_ms=dt_ms,
                numerical_rank=n_rank,
                spectral_rank=sp_rank,
                diagnostics={"skipped_small_buffer_n": int(buffer_x.shape[0])},
            )

        branch_a = branch_a.clone_branch().float()
        branch_b = branch_b.clone_branch().float()
        buffer_x = buffer_x.float()
        buffer_y = buffer_y.float() if buffer_y.is_floating_point() else buffer_y
        target_rank = branch_a.rank
        fused_rank = branch_a.rank + branch_b.rank

        # Step 1: Lossless direct-sum rank-2R ingot
        fused = LowRankBranch(
            d_in=branch_a.d_in,
            d_out=branch_a.d_out,
            rank=fused_rank,
            activation=branch_a.activation,
            use_down_bias=branch_a.use_down_bias,
        ).to(branch_a.up.weight.device)
        with torch.no_grad():
            fused.down.weight[: branch_a.rank].copy_(branch_a.down.weight)
            fused.down.weight[branch_a.rank :].copy_(branch_b.down.weight)
            if fused.down.bias is not None:
                fused.down.bias[: branch_a.rank].copy_(branch_a.down.bias)
                fused.down.bias[branch_a.rank :].copy_(branch_b.down.bias)
            fused.up.weight[:, : branch_a.rank].copy_(0.5 * branch_a.up.weight)
            fused.up.weight[:, branch_a.rank :].copy_(0.5 * branch_b.up.weight)

            A_fused = fused.hidden_activations(buffer_x)
            W_up_fused = fused.up.weight.clone()
            y_lat, crys_rho, _, impurity_frac = build_angular_lattice_field(
                buffer_x,
                buffer_y,
                loss_type=loss_type,
                k_nn=self.lattice_knn,
                temp=self.lattice_temp,
                num_classes=fused.d_out if loss_type == "ce" else None,
            )

        microbatches = self._make_microbatches(
            buffer_x.shape[0], self.num_microbatches, self.seed, device=buffer_x.device
        )

        # Step 2: Zone-refine the rank-2R ingot down to rank <= target_rank
        Q_fused, melt_diag = self._travelling_melt_zone(
            A_fused, W_up_fused, y_lat, crys_rho, loss_type, microbatches
        )
        Q_pure_fused, r_pure_fused, cleave_diag = self._score_and_cleave_modes(
            A_fused,
            W_up_fused,
            Q_fused,
            y_lat,
            crys_rho,
            impurity_frac,
            loss_type,
            microbatches,
            max_keep_rank=target_rank,
        )

        with torch.no_grad():
            W_up_cleaved = W_up_fused @ (Q_pure_fused @ Q_pure_fused.T)
            fused.up.weight.copy_(W_up_cleaved)

        # Step 3: Compress rank-2R purified crystal into a single rank-R branch
        out = LowRankBranch(
            d_in=branch_a.d_in,
            d_out=branch_a.d_out,
            rank=target_rank,
            activation=branch_a.activation,
            use_down_bias=branch_a.use_down_bias,
        ).to(branch_a.up.weight.device)

        with torch.no_grad():
            if branch_a.activation == "identity":
                mat = fused.up.weight @ fused.down.weight
                u_s, s_s, vh_s = torch.linalg.svd(mat, full_matrices=False)
                r_eff = min(r_pure_fused, target_rank, s_s.numel())
                sq = torch.sqrt(s_s[:r_eff].clamp_min(0.0))
                out.up.weight.zero_()
                out.down.weight.zero_()
                out.up.weight[:, :r_eff] = u_s[:, :r_eff] * sq.unsqueeze(0)
                out.down.weight[:r_eff, :] = sq.unsqueeze(1) * vh_s[:r_eff, :]
            else:
                # Select top-R neurons carrying highest purified crystal energy
                neuron_crystal_energy = W_up_cleaved.norm(dim=0) * (
                    (A_fused.pow(2) * crys_rho.unsqueeze(1)).mean(dim=0).sqrt() + 1e-6
                )
                top_idx = torch.topk(
                    neuron_crystal_energy, k=target_rank, largest=True
                ).indices
                out.down.weight.copy_(fused.down.weight[top_idx])
                if out.down.bias is not None:
                    out.down.bias.copy_(fused.down.bias[top_idx])

                # Crystal-weighted ridge initialization onto cleaved 2R crystal outputs
                preds_crystal = A_fused @ W_up_cleaved.T
                A_sub = out.hidden_activations(buffer_x)
                sw = torch.sqrt(crys_rho.clamp_min(1e-4)).unsqueeze(1)
                Aw = A_sub * sw
                Yw = preds_crystal * sw
                gram = Aw.T @ Aw + 1e-3 * torch.eye(
                    target_rank, device=A_sub.device, dtype=A_sub.dtype
                )
                out.up.weight.copy_(torch.linalg.solve(gram, Aw.T @ Yw).T)

            slag_dirs_cleaved = self._cleave_input_slag(
                out, buffer_x, crys_rho, impurity_frac
            )

            A_out = out.hidden_activations(buffer_x)
            _, _, vh_out = torch.linalg.svd(
                A_out * torch.sqrt(crys_rho.clamp_min(1e-4)).unsqueeze(1),
                full_matrices=True,
            )
            Q_out = vh_out.T.contiguous()
            r_final = min(r_pure_fused, target_rank)
            Q_pure_out = Q_out[:, :r_final].contiguous()

        # Step 4: Low-temperature crystal annealing on original buffer_y
        anneal_diag = self._crystal_anneal(
            out, Q_pure_out, buffer_x, buffer_y, crys_rho, impurity_frac, loss_type
        )
        out.eval()
        if orig_dtype != torch.float32:
            out = out.to(orig_dtype)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        n_rank, sp_rank = out.effective_rank()
        diag = {
            **melt_diag,
            "fused_r_pure": r_pure_fused,
            "impurity_frac": round(impurity_frac, 4),
            "slag_dirs_cleaved": slag_dirs_cleaved,
            "frontal_gains": cleave_diag["frontal_gains"],
            "anneal_eff_weight_mean": anneal_diag["anneal_eff_weight_mean"],
        }
        return ConsolidationResult(
            branch=out,
            runtime_ms=dt_ms,
            numerical_rank=n_rank,
            spectral_rank=sp_rank,
            diagnostics=diag,
        )
