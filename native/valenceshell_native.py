"""Native ValenceShell (Phase 3 / Axis 9) — Co-Trained Recurrent-Depth Shell Architecture.

Unifies modern Llama/Gemma-grade causal Transformer blocks with:
  1. Adaptive Latent Resonance Core (Huginn-style Anchored Recurrent Depth):
       Prelude -> Recurrent Resonance Core (R in [1, R_max] continuous latent cycles) -> Coda
     At r = 1, the Core is an exact standard causal Transformer pass.
     At r >= 2, the Core re-injects the Prelude anchor `e` alongside the normalized previous
     latent state `s_{r-1}`, multiplying effective reasoning depth by up to R_max with ZERO
     extra parameters and ZERO intermediate Chain-of-Thought tokens!
  2. Native Co-Trained Vector Routing + Multi-Prototype WorkFunctionRouter:
     Replaces frozen post-hoc 40-sentence whitening with a native routing projection +
     per-orbital multi-prototype Yukawa balls (fixing the 1-sphere template-swap OOD gap!).
  3. Native Myelinated Orbital Bank + Context-Bound SimHashEngramMemory:
     Lives directly inside the Recurrent Core (zero external forward hooks).
  4. Myelin-Gated Adaptive Halting + System-2 (R_deep) -> System-1 (R=1) Sleep Distillation:
     - Myelinated System-1 orbitals (h_i >= 0.75) halt immediately at R = 1 (instant reflex!).
     - Plastic / uncertain / multi-hop System-2 queries resonate for R = 2..R_max continuous
       cycles until physical fixed-point convergence (delta_r) & low entropy, then emit token 1.
     - Offline `sleep_distill_latent()` distills converged R=R_deep teacher trajectories into
       R=1 orbital fast-paths, compressing multi-step latent reasoning into single-pass reflexes!

Scales cleanly via `NativeValenceConfig`:
  - `preset_mini()`  (~12M–25M params): fast local/Colab algorithmic & continual-learning testbed
  - `preset_300m()`  (~300M params, effective depth 40L @ R=6)
  - `preset_1b()`    (~1.03B params, Prelude 4L + Core 6L x R<=8 + Coda 4L => 56L effective depth!)
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import math
import random
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from primitives.work_function_router import WorkFunctionRouter
from primitives.simhash_engram import SimHashEngramMemory
from primitives.thymic_gate import ThymicImmuneGate, GateDecision
from primitives.zone_refining import LowRankBranch, ZoneRefiningConsolidator


# ==============================================================================
# Configuration (Mini-Native Prototype -> 300M -> 1B Native ValenceShell)
# ==============================================================================
@dataclass
class NativeValenceConfig:
    vocab_size: int = 256
    d_model: int = 256
    n_heads: int = 4
    n_kv_heads: int = 4
    d_ff: int = 768
    n_prelude: int = 2
    n_core: int = 2
    n_coda: int = 2
    max_seq_len: int = 256
    rope_theta: float = 10000.0
    # Adaptive Latent Resonance
    max_recurrence: int = 8
    default_train_recurrence: int = 6
    bptt_steps: int = 4
    halt_delta_tol: float = 0.06
    halt_entropy_tol: float = 0.25
    # Native ValenceShell Organs
    max_branches: int = 8
    branch_rank: int = 32
    top_k: int = 2
    d_route: int = 128
    engram_heads: int = 16
    engram_bits: int = 6
    engram_d_val: int = 32
    max_subprotos_per_orbital: int = 8

    @classmethod
    def preset_mini(cls, vocab_size: int = 128) -> "NativeValenceConfig":
        """~5M–15M fast causal LM testbed (runs end-to-end on CPU in ~1–2 min, GPU in ~15s)."""
        return cls(
            vocab_size=vocab_size,
            d_model=192,
            n_heads=6,
            n_kv_heads=6,
            d_ff=512,
            n_prelude=1,
            n_core=2,
            n_coda=1,
            max_seq_len=128,
            max_recurrence=8,
            default_train_recurrence=6,
            bptt_steps=6,
            max_branches=6,
            branch_rank=32,
            d_route=96,
            engram_heads=16,
            engram_bits=6,
            engram_d_val=32,
        )

    @classmethod
    def preset_50m(cls, vocab_size: int = 50257) -> "NativeValenceConfig":
        """~55M Native ValenceShell (Prelude 2L + Core 4L x R<=8 + Coda 2L => 36L effective depth!).

        Designed for single-session Colab TPU v6e-1 from-scratch pretraining + full 6-axis evaluation
        with ungated GPT-2 BPE (vocab_size=50257) before scaling to 300M / 1B.
        """
        return cls(
            vocab_size=vocab_size,
            d_model=512,
            n_heads=8,
            n_kv_heads=4,
            d_ff=1536,
            n_prelude=2,
            n_core=4,
            n_coda=2,
            max_seq_len=512,
            max_recurrence=8,
            default_train_recurrence=4,
            bptt_steps=4,
            max_branches=16,
            branch_rank=48,
            d_route=192,
            engram_heads=16,
            engram_bits=6,
            engram_d_val=48,
        )

    @classmethod
    def preset_300m(cls, vocab_size: int = 32768) -> "NativeValenceConfig":
        """~305M Native ValenceShell (Prelude 3L + Core 5L x R<=8 + Coda 3L => 46L effective depth)."""
        return cls(
            vocab_size=vocab_size,
            d_model=1280,
            n_heads=16,
            n_kv_heads=4,
            d_ff=3840,
            n_prelude=3,
            n_core=5,
            n_coda=3,
            max_seq_len=2048,
            max_recurrence=8,
            default_train_recurrence=6,
            bptt_steps=4,
            max_branches=16,
            branch_rank=64,
            d_route=256,
            engram_heads=16,
            engram_bits=6,
            engram_d_val=64,
        )

    @classmethod
    def preset_1b(cls, vocab_size: int = 49152) -> "NativeValenceConfig":
        """~1.03B Native ValenceShell (Prelude 4L + Core 6L x R<=8 + Coda 4L => 56L effective depth!)."""
        return cls(
            vocab_size=vocab_size,
            d_model=2304,
            n_heads=18,
            n_kv_heads=6,
            d_ff=6912,
            n_prelude=4,
            n_core=6,
            n_coda=4,
            max_seq_len=4096,
            max_recurrence=8,
            default_train_recurrence=6,
            bptt_steps=4,
            max_branches=32,
            branch_rank=128,
            d_route=512,
            engram_heads=16,
            engram_bits=6,
            engram_d_val=64,
        )

    def effective_depth(self, r: Optional[int] = None) -> int:
        rr = self.max_recurrence if r is None else int(r)
        return self.n_prelude + self.n_core * rr + self.n_coda


# ==============================================================================
# Modern Causal Transformer Building Blocks (RMSNorm + RoPE + GQA + SwiGLU)
# ==============================================================================
class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rms).to(x.dtype) * self.weight


def _apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    def _rot(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., ::2], x[..., 1::2]
        return torch.stack((-x2, x1), dim=-1).flatten(-2)

    q_rot = q * cos + _rot(q) * sin
    k_rot = k * cos + _rot(k) * sin
    return q_rot, k_rot


class CausalGQAAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int):
        super().__init__()
        assert d_model % n_heads == 0 and n_heads % n_kv_heads == 0
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.n_rep = n_heads // n_kv_heads

        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q, k = _apply_rope(q, k, cos, sin)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.o_proj(out)


class SwiGLUMLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: NativeValenceConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = CausalGQAAttention(cfg.d_model, cfg.n_heads, cfg.n_kv_heads)
        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = SwiGLUMLP(cfg.d_model, cfg.d_ff)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.mlp(self.norm2(x))
        return x


# ==============================================================================
# Native Myelinated Orbital (Zero-Init Residual Specialist inside Recurrent Core)
# ==============================================================================
class NativeOrbital(nn.Module):
    """Zero-initialized low-rank specialist circuit attached natively inside the Recurrent Core."""

    def __init__(self, d_model: int, rank: int):
        super().__init__()
        self.d_model = d_model
        self.rank = rank
        self.down = nn.Linear(d_model, rank, bias=True)
        self.up = nn.Linear(rank, d_model, bias=False)
        # Lightweight step-1 shortcut gate: grows during R_deep -> R=1 sleep distillation
        self.reflex_down = nn.Linear(d_model, rank, bias=True)
        self.reflex_up = nn.Linear(rank, d_model, bias=False)
        self.reset_zero_init()

    @torch.no_grad()
    def reset_zero_init(self) -> None:
        nn.init.normal_(self.down.weight, std=1.0 / math.sqrt(self.d_model))
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.normal_(self.reflex_down.weight, std=1.0 / math.sqrt(self.d_model))
        nn.init.zeros_(self.reflex_down.bias)
        nn.init.zeros_(self.reflex_up.weight)

    def forward(self, h: torch.Tensor, step_idx: int = 0) -> torch.Tensor:
        return self.up(F.silu(self.down(h)))

    def forward_reflex(self, h: torch.Tensor) -> torch.Tensor:
        """System-1 myelinated shortcut distilled from converged R_deep latent trajectories."""
        return self.reflex_up(F.silu(self.reflex_down(h)))


# ==============================================================================
# Native ValenceShell (Prelude -> Adaptive Latent Resonance Core -> Coda)
# ==============================================================================
class NativeValenceShell(nn.Module):
    """Shell-native causal Transformer with Adaptive Latent Resonance & Continual Orbitals."""

    def __init__(self, cfg: NativeValenceConfig):
        super().__init__()
        self.cfg = cfg

        # --- 1. NATIVE PROTON (Prelude -> Recurrent Resonance Core -> Coda) ---
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.prelude = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_prelude)])

        # Huginn-style Anchored Recurrent Input Adapter:
        #   r = 0: u_0 = prelude_norm(e)  (exact standard Transformer!)
        #   r >= 1: u_r = input_adapter([core_in_norm(s_{r-1}); prelude_norm(e)])
        # Initialized as [0.5 * I, 0.5 * I] so BOTH persistent latent state `s_{r-1}` and
        # Prelude anchor `e` propagate at full strength from Step 0 with zero vanishing gradient!
        self.prelude_norm = RMSNorm(cfg.d_model)
        self.core_in_norm = RMSNorm(cfg.d_model)
        self.input_adapter = nn.Linear(2 * cfg.d_model, cfg.d_model, bias=False)
        # Learnable recurrence-step embedding (lets Core distinguish step 1 vs step 6 cleanly)
        self.step_embed = nn.Embedding(cfg.max_recurrence, cfg.d_model)
        nn.init.normal_(self.step_embed.weight, std=0.02)

        self.core = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_core)])
        self.coda = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_coda)])
        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # Weight tying (standard for 15M-1B LLMs)
        self.lm_head.weight = self.embed_tokens.weight

        # Precomputed RoPE cos/sin cache (persistent=False so meta-device init works cleanly)
        head_dim = cfg.d_model // cfg.n_heads
        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        t = torch.arange(cfg.max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)  # (T, head_dim/2)
        emb = torch.repeat_interleave(freqs, 2, dim=-1)  # (T, head_dim)
        self.register_buffer("rope_cos", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("rope_sin", emb.sin()[None, None, :, :], persistent=False)

        # --- 2. NATIVE VECTOR-SPACE ROUTER (Co-Trained Projection + Multi-Prototype WorkFunctionRouter) ---
        self.route_proj = nn.Linear(cfg.d_model, cfg.d_route, bias=False)
        nn.init.orthogonal_(self.route_proj.weight)
        self.router = WorkFunctionRouter(
            d_model=cfg.d_route,
            num_experts=cfg.max_branches,
            top_k=cfg.top_k,
            init_lambda=0.55,
            init_phi=0.35,
            kappa_pauli=0.55,
            tau_emit=0.04,
            gamma_0=0.25,
            use_whitener=False,
            use_wkb=True,
        )
        for p in self.router.parameters():
            p.requires_grad_(False)
        self.router.eval()

        # --- 3. NATIVE MYELINATED ORBITAL BANK + CONTEXT-BOUND SIMHASH ENGRAM ---
        self.orbitals = nn.ModuleList([NativeOrbital(cfg.d_model, cfg.branch_rank) for _ in range(cfg.max_branches)])
        self.engram = SimHashEngramMemory(
            d_core=cfg.d_route,
            num_inject_layers=1,
            max_branches=cfg.max_branches,
            num_heads=cfg.engram_heads,
            hash_bits=cfg.engram_bits,
            d_val=cfg.engram_d_val,
        )
        self.engram_to_model = nn.Linear(cfg.engram_d_val, cfg.d_model, bias=False)
        nn.init.zeros_(self.engram_to_model.weight)

        # --- 4. COMPACT NATIVE THYMIC IMMUNE GATE (d_route-space, zero regex!) ---
        # Operating in d_route (64..512) instead of full LLM d_model (5120) shrinks W_8_24 by ~100x!
        self.immune_gate = ThymicImmuneGate(
            d_model=cfg.d_route,
            layers=(0, 1, 2, 3, 4),
            z_crit=3.0,
            conflict_alpha_fpr=0.05,
            cytokine_decay=0.60,
            claim_coherence_floor=0.72,
        )
        self.zone_refiner = ZoneRefiningConsolidator(num_passes=2, anneal_steps=25, anneal_lr=6e-3)

        # Continual lifecycle buffers (all registered for clean state_dict/device moves)
        self.register_buffer("active_mask", torch.zeros(cfg.max_branches, dtype=torch.bool))
        self.register_buffer("orbital_myelin", torch.zeros(cfg.max_branches))
        self.register_buffer("orbital_utility", torch.zeros(cfg.max_branches))
        self.register_buffer("proton_frozen", torch.tensor(False, dtype=torch.bool))

        # Multi-prototype sub-keys per orbital (fixes the 32B 1-sphere template-swap OOD gap!)
        # orbital_id -> list of (unit_proto_vec, lam_float, phi_float)
        self._orbital_subprotos: Dict[int, List[Tuple[torch.Tensor, float, float]]] = {}
        self._orbital_samples: Dict[int, List[torch.Tensor]] = {}
        self._vacuum_vecs: Optional[torch.Tensor] = None
        n_vac_pcs = min(32, max(8, cfg.d_model // 8))
        self.register_buffer("vacuum_mean", torch.zeros(cfg.d_model))
        self.register_buffer("vacuum_basis", torch.zeros(cfg.d_model, n_vac_pcs))
        self.register_buffer("vacuum_salience_thresh", torch.tensor(0.0))
        self.register_buffer("vacuum_calibrated", torch.tensor(False, dtype=torch.bool))
        self.episodic_buffer: List[Tuple[torch.Tensor, int, int]] = []  # (input_ids_1d, prompt_len, orbital_id)

        self._init_proton_weights()

    def _init_proton_weights(self) -> None:
        std = 0.04
        nn.init.normal_(self.embed_tokens.weight, std=std)
        with torch.no_grad():
            eye = torch.eye(self.cfg.d_model, device=self.input_adapter.weight.device, dtype=self.input_adapter.weight.dtype)
            self.input_adapter.weight.copy_(torch.cat([0.5 * eye, 0.5 * eye], dim=1))
        for blk in list(self.prelude) + list(self.core) + list(self.coda):
            for name, p in blk.named_parameters():
                if p.ndim >= 2:
                    if name.endswith(("o_proj.weight", "down_proj.weight")):
                        nn.init.normal_(p, std=std / math.sqrt(2.0 * max(1, self.cfg.effective_depth(2))))
                    else:
                        nn.init.normal_(p, std=std)

    def proton_parameters(self) -> List[nn.Parameter]:
        mods = [self.embed_tokens, self.prelude, self.prelude_norm, self.core_in_norm, self.input_adapter,
                self.step_embed, self.core, self.coda, self.final_norm, self.route_proj]
        params: List[nn.Parameter] = []
        seen = set()
        for m in mods:
            for p in m.parameters():
                if id(p) not in seen:
                    seen.add(id(p))
                    params.append(p)
        return params

    def shell_parameters(self, orbital_idx: Optional[int] = None) -> List[nn.Parameter]:
        if orbital_idx is not None:
            return list(self.orbitals[orbital_idx].parameters()) + [self.engram.tables, self.engram_to_model.weight]
        return list(self.orbitals.parameters()) + [self.engram.tables, self.engram_to_model.weight]

    def freeze_proton(self) -> None:
        """Lock Native Proton weights before online continual-learning phase."""
        for p in self.proton_parameters():
            p.requires_grad_(False)
        self.proton_frozen.fill_(True)

    def _get_rope(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            self.rope_cos[:, :, :seq_len, :].to(device=device, dtype=dtype),
            self.rope_sin[:, :, :seq_len, :].to(device=device, dtype=dtype),
        )

    def _pool_prelude_vector(
        self,
        e: torch.Tensor,
        emb_raw: Optional[torch.Tensor] = None,
        prompt_end: Optional[int] = None,
        prompt_start: int = 0,
    ) -> torch.Tensor:
        """Per-token normalized pooling blending raw token identity + contextual Prelude state.

        Supports active sliding windows `[prompt_start : prompt_end]` for mid-generation dynamic
        re-routing (lifting the T=1 prompt lock). Normalizing `emb_raw` BEFORE Prelude attention
        ensures rare/novel domain & entity tokens keep exact unit-norm distinctiveness.
        """
        lim = e.size(1) if prompt_end is None else min(int(prompt_end), e.size(1))
        lo = max(0, min(int(prompt_start), max(0, lim - 1)))
        hi = max(lo + 1, lim)
        e_norm = F.normalize(e[:, lo:hi, :].float(), dim=-1, eps=1e-6)  # (B, Tw, d)
        if emb_raw is not None:
            raw_norm = F.normalize(emb_raw[:, lo:hi, :].float(), dim=-1, eps=1e-6)
            tok_feat = F.normalize(0.55 * raw_norm + 0.45 * e_norm, dim=-1, eps=1e-6)
        else:
            tok_feat = e_norm
        if bool(self.vacuum_calibrated.item()):
            # Native Vector-Space Vacuum Subspace Projection (zero regex!):
            # Project out top-k neutral/boilerplate directions so shared template tokens vanish
            # while EVERY novel domain & entity token receives balanced, sign-unbiased weight.
            vb = self.vacuum_basis.float()  # (d, k)
            perp = tok_feat - torch.matmul(torch.matmul(tok_feat, vb), vb.transpose(0, 1))
            salience = perp.norm(dim=-1).clamp(min=1e-4)  # (B, Tw)
            thresh = float(self.vacuum_salience_thresh.item())
            excess = F.relu(salience - thresh)
            w_num = excess * excess
            w_sum = w_num.sum(dim=-1, keepdim=True)
            # Fall back to uniform centering when all tokens lie inside the neutral Proton vacuum
            w = torch.where(w_sum > 1e-6, w_num / w_sum.clamp(min=1e-6), torch.full_like(w_num, 1.0 / w_num.size(-1)))
            vec_src = torch.where(w_sum.unsqueeze(-1) > 1e-6, perp, tok_feat - self.vacuum_mean.float().view(1, 1, -1))
            return (vec_src * w.unsqueeze(-1)).sum(dim=1)
        return tok_feat.mean(dim=1)

    def _compute_route_vec(
        self,
        e: torch.Tensor,
        emb_raw: Optional[torch.Tensor] = None,
        prompt_end: Optional[int] = None,
        prompt_start: int = 0,
    ) -> torch.Tensor:
        """Native vector-space centered, salience-weighted routing coordinate."""
        pooled = self._pool_prelude_vector(e, emb_raw=emb_raw, prompt_end=prompt_end, prompt_start=prompt_start)
        return F.normalize(self.route_proj(pooled.to(self.route_proj.weight.dtype)).float(), dim=-1, eps=1e-6)

    @staticmethod
    def compute_isotropy_loss(route_vec: torch.Tensor, gamma: float = 0.08) -> torch.Tensor:
        """VICReg-style variance + covariance decorrelation loss on unit-sphere route vectors.

        Co-trained during Stage-1 pretraining so the Prelude natively produces an isotropic
        routing coordinate space from Step 0 (eliminating frozen-LLM anisotropy cone collapse).
        """
        z = route_vec.float()
        bsz, d = z.shape
        if bsz < 2:
            return z.new_zeros(())
        z_c = z - z.mean(dim=0, keepdim=True)
        std = torch.sqrt(z_c.var(dim=0, unbiased=False) + 1e-4)
        var_loss = F.relu(gamma - std).mean()
        cov = (z_c.transpose(0, 1) @ z_c) / float(max(1, bsz - 1))
        off_diag = cov - torch.diag(torch.diag(cov))
        cov_loss = (off_diag * off_diag).sum() / float(max(1, d))
        return var_loss + cov_loss

    @staticmethod
    @torch.no_grad()
    def measure_anisotropy(vecs: torch.Tensor) -> float:
        """Mean off-diagonal pairwise cosine similarity (lower = healthier isotropy)."""
        u = F.normalize(vecs.detach().float(), dim=-1, eps=1e-6)
        n = u.size(0)
        if n < 2:
            return 0.0
        sim = u @ u.transpose(0, 1)
        mask = ~torch.eye(n, dtype=torch.bool, device=u.device)
        return float(sim[mask].mean().item())

    def forward_xla_pretrain(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        recurrence_steps: int = 4,
        iso_weight: float = 0.05,
        mid_sup_weight: float = 0.15,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pure static-shape XLA/TPU pretraining forward pass (ZERO `.item()` host syncs!).

        Trains Prelude + Recurrent Resonance Core + Coda + co-trained `route_proj` isotropy
        end-to-end with fixed recurrence depth `recurrence_steps` and optional truncated BPTT.
        Returns `(total_loss, lm_loss_detached, iso_loss_detached, route_vec_detached)`.
        """
        _, seq_len = input_ids.shape
        cos, sin = self._get_rope(seq_len, input_ids.device, self.embed_tokens.weight.dtype)
        emb_raw = self.embed_tokens(input_ids)
        e = emb_raw
        for blk in self.prelude:
            e = blk(e, cos, sin)

        # Static batch-mean normalized Prelude pooling -> co-trained isotropic route_proj
        raw_norm = F.normalize(emb_raw.float(), dim=-1, eps=1e-6)
        e_norm = F.normalize(e.float(), dim=-1, eps=1e-6)
        pooled = F.normalize(0.55 * raw_norm + 0.45 * e_norm, dim=-1, eps=1e-6).mean(dim=1)
        route_vec = F.normalize(self.route_proj(pooled.to(self.route_proj.weight.dtype)).float(), dim=-1, eps=1e-6)
        iso_loss = self.compute_isotropy_loss(route_vec)

        r_steps = max(1, min(int(recurrence_steps), self.cfg.max_recurrence))
        bptt_k = max(1, min(int(self.cfg.bptt_steps), r_steps))
        no_grad_steps = max(0, r_steps - bptt_k)
        mid_idx = (r_steps // 2) - 1 if (mid_sup_weight > 0.0 and r_steps >= 2) else -1

        e_n = self.prelude_norm(e)
        s: Optional[torch.Tensor] = None
        mid_logits: Optional[torch.Tensor] = None
        for r in range(r_steps):
            step_vec = self.step_embed.weight[r].to(e_n.dtype).view(1, 1, -1)
            if r < no_grad_steps:
                with torch.no_grad():
                    u = e_n if s is None else self.input_adapter(torch.cat([self.core_in_norm(s), e_n], dim=-1))
                    u = u + step_vec
                    s_cur = u
                    for blk in self.core:
                        s_cur = blk(s_cur, cos, sin)
                s = s_cur.detach()
            else:
                u = e_n if s is None else self.input_adapter(torch.cat([self.core_in_norm(s), e_n], dim=-1))
                u = u + step_vec
                s_cur = u
                for blk in self.core:
                    s_cur = blk(s_cur, cos, sin)
                s = s_cur
            if r == mid_idx:
                h_mid = s
                for blk in self.coda:
                    h_mid = blk(h_mid, cos, sin)
                mid_logits = self.lm_head(self.final_norm(h_mid))

        assert s is not None
        h = s
        for blk in self.coda:
            h = blk(h, cos, sin)
        logits = self.lm_head(self.final_norm(h))

        lm_loss = F.cross_entropy(
            logits[:, :-1, :].reshape(-1, logits.size(-1)).float(),
            labels[:, 1:].reshape(-1),
            ignore_index=-100,
        )
        total_loss = lm_loss + float(iso_weight) * iso_loss
        if mid_logits is not None and mid_sup_weight > 0.0:
            mid_loss = F.cross_entropy(
                mid_logits[:, :-1, :].reshape(-1, mid_logits.size(-1)).float(),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
            total_loss = total_loss + float(mid_sup_weight) * mid_loss

        return total_loss, lm_loss.detach(), iso_loss.detach(), route_vec.detach()

    @torch.no_grad()
    def _extract_immune_record(self, input_ids: torch.Tensor) -> Dict[str, Any]:
        """Extract 5-stage d_route trajectory + 6-float predictive dynamics for ThymicImmuneGate."""
        x = input_ids.unsqueeze(0) if input_ids.ndim == 1 else input_ids[:1]
        x = x.to(self.embed_tokens.weight.device)
        seq_len = x.size(1)
        cos, sin = self._get_rope(seq_len, x.device, self.embed_tokens.weight.dtype)

        emb_raw = self.embed_tokens(x)
        e = emb_raw
        for blk in self.prelude:
            e = blk(e, cos, sin)
        zero_a = torch.zeros(1, self.cfg.max_branches, device=x.device, dtype=torch.float32)
        s1 = self._run_core_step(e, None, 0, cos, sin, zero_a, None)
        s2 = self._run_core_step(e, s1, 1, cos, sin, zero_a, None)
        h = s2
        for blk in self.coda:
            h = blk(h, cos, sin)
        logits = self.lm_head(self.final_norm(h)).float()

        stages = [emb_raw, e, s1, s2, h]
        layer_means: Dict[int, torch.Tensor] = {}
        layer_lasts: Dict[int, torch.Tensor] = {}
        w_rp = self.route_proj.weight.dtype
        for idx, st in enumerate(stages):
            proj = self.route_proj(st[0].to(w_rp)).float()  # (T, d_route)
            layer_means[idx] = proj.mean(dim=0)
            layer_lasts[idx] = proj[-1]

        # 6-float token-level predictive dynamics: [mean_nll, std_nll, max_nll, mean_ent, std_ent, adj_repeat]
        if seq_len >= 2:
            sh_l = logits[0, :-1, :]
            sh_y = x[0, 1:]
            nlls = F.cross_entropy(sh_l, sh_y, reduction="none")
            probs = F.softmax(sh_l, dim=-1)
            ents = -(probs * torch.log(probs.clamp(min=1e-9))).sum(dim=-1)
            adj_rep = float((x[0, 1:] == x[0, :-1]).float().mean().item())
            pred_stats = torch.tensor(
                [
                    float(nlls.mean().item()),
                    float(nlls.std(unbiased=False).item()),
                    float(nlls.max().item()),
                    float(ents.mean().item()),
                    float(ents.std(unbiased=False).item()),
                    adj_rep,
                ],
                device=x.device,
                dtype=torch.float32,
            )
        else:
            pred_stats = torch.zeros(6, device=x.device, dtype=torch.float32)

        return {"layer_means": layer_means, "layer_lasts": layer_lasts, "pred_stats": pred_stats}

    @torch.no_grad()
    def screen_input_hygiene(self, input_ids: torch.Tensor, update_memory: bool = True) -> GateDecision:
        """Zero-regex Two-Signal Cytokine screening on native d_route Proton trajectory."""
        was_train = self.training
        self.eval()
        rec = self._extract_immune_record(input_ids)
        dec = self.immune_gate.evaluate(rec, update_memory=update_memory)
        if was_train:
            self.train()
        return dec

    @torch.no_grad()
    def register_hygiene_anchor(self, input_ids: torch.Tensor) -> None:
        was_train = self.training
        self.eval()
        self.immune_gate.register_anchor(self._extract_immune_record(input_ids))
        if was_train:
            self.train()

    @torch.no_grad()
    def calibrate_vacuum(self, neutral_ids_list: Sequence[torch.Tensor]) -> None:
        """Record native vector-space Proton vacuum mean & coordinates."""
        tok_vecs = []
        seq_pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        was_train = self.training
        self.eval()
        for ids in neutral_ids_list:
            x = ids.unsqueeze(0) if ids.ndim == 1 else ids
            x = x.to(self.embed_tokens.weight.device)
            cos, sin = self._get_rope(x.size(1), x.device, self.embed_tokens.weight.dtype)
            emb_raw = self.embed_tokens(x)
            e = emb_raw
            for blk in self.prelude:
                e = blk(e, cos, sin)
            seq_pairs.append((e, emb_raw))
            e_n = F.normalize(e[0].float(), dim=-1, eps=1e-6)
            r_n = F.normalize(emb_raw[0].float(), dim=-1, eps=1e-6)
            tok_vecs.append(F.normalize(0.55 * r_n + 0.45 * e_n, dim=-1, eps=1e-6))
        if tok_vecs:
            all_toks = torch.cat(tok_vecs, dim=0).float()
            self.vacuum_mean.copy_(all_toks.mean(dim=0).to(self.vacuum_mean.dtype))
            # Fit top-k orthogonal vacuum basis spanning neutral/boilerplate tokens via SVD
            k_cap = int(self.vacuum_basis.size(1))
            _, _, vh = torch.linalg.svd(all_toks, full_matrices=False)
            k_use = min(k_cap, vh.size(0))
            basis = torch.zeros_like(self.vacuum_basis, dtype=torch.float32)
            basis[:, :k_use] = vh[:k_use].transpose(0, 1)
            self.vacuum_basis.copy_(basis.to(self.vacuum_basis.dtype))
            perp_vac = all_toks - torch.matmul(torch.matmul(all_toks, basis), basis.transpose(0, 1))
            vac_sal = perp_vac.norm(dim=-1)
            self.vacuum_salience_thresh.fill_(float(torch.quantile(vac_sal, q=0.95).item()))
            self.vacuum_calibrated.fill_(True)
            vac_r = [self._compute_route_vec(e, emb_raw=er)[0] for e, er in seq_pairs]
            self._vacuum_vecs = torch.stack(vac_r, dim=0)
            self.engram.calibrate_neutral(self._vacuum_vecs)
            # Also calibrate compact native d_route ThymicImmuneGate strictly on unlabeled Self!
            if len(neutral_ids_list) >= 8:
                imm_recs = [self._extract_immune_record(ids) for ids in neutral_ids_list[:48]]
                self.immune_gate.calibrate(imm_recs)
        if was_train:
            self.train()

    def _route_native(
        self,
        route_vec: torch.Tensor,
        forced_orbital: Optional[int] = None,
        train_target: Optional[int] = None,
        is_training: bool = False,
    ) -> Dict[str, Any]:
        """Multi-prototype Yukawa photoelectric routing over native vector coordinates."""
        bsz = route_vec.size(0)
        dev = route_vec.device
        m_max = self.cfg.max_branches

        if not self.active_mask.any():
            return {
                "alpha": torch.zeros(bsz, m_max, device=dev, dtype=torch.float32),
                "alpha_0": torch.ones(bsz, device=dev, dtype=torch.float32),
                "ood_margin": torch.full((bsz,), -1.0, device=dev, dtype=torch.float32),
                "state": "proton_fallback",
                "weighted_myelin": torch.zeros(bsz, device=dev, dtype=torch.float32),
            }

        margins = torch.full((bsz, m_max), -1e9, device=dev, dtype=torch.float32)
        qn = F.normalize(route_vec.float(), dim=-1, eps=1e-6)  # (B, d_route)
        for m_id in torch.where(self.active_mask)[0].tolist():
            sub_list = self._orbital_subprotos.get(m_id, [])
            if sub_list:
                best_m = torch.full((bsz,), -1e9, device=dev, dtype=torch.float32)
                for sk_vec, sk_lam, sk_phi in sub_list:
                    cos_s = torch.matmul(qn, sk_vec.to(dev).float()).clamp(-1.0, 1.0)
                    r_s = torch.sqrt(torch.clamp(2.0 * (1.0 - cos_s), min=0.0) + 1e-12) - 1e-6
                    e_s = self.router.yukawa_energy(r_s, torch.tensor(sk_lam, device=dev, dtype=torch.float32))
                    best_m = torch.maximum(best_m, e_s - sk_phi)
                margins[:, m_id] = best_m
            else:
                rout = self.router(qn)
                _, _, phi_e = self.router._get_eval_tensors()
                margins[:, m_id] = rout.energies[:, m_id].float() - phi_e[m_id]

        K = F.relu(margins)
        g = torch.expm1(torch.clamp(K / max(self.router.tau_emit, 1e-4), max=20.0))
        if self.cfg.top_k < m_max:
            tk_i = torch.topk(margins, k=self.cfg.top_k, dim=-1).indices
            tk_m = torch.zeros_like(margins, dtype=torch.bool).scatter(-1, tk_i, True)
            g = g * tk_m.float()
        gamma_0 = float(self.router.gamma_0.item())
        Z = gamma_0 + g.sum(dim=-1, keepdim=True)
        alpha = g / Z
        alpha_0 = (gamma_0 / Z).squeeze(-1)

        if forced_orbital is not None and 0 <= forced_orbital < m_max and bool(self.active_mask[forced_orbital].item()):
            alpha = torch.zeros_like(alpha)
            alpha[:, forced_orbital] = 1.0
            alpha_0 = torch.zeros(bsz, device=dev, dtype=torch.float32)
        elif is_training and train_target is not None and float(alpha[:, train_target].mean().item()) < 0.25:
            alpha = torch.zeros_like(alpha)
            alpha[:, train_target] = 1.0
            alpha_0 = torch.zeros(bsz, device=dev, dtype=torch.float32)

        mean_a0 = float(alpha_0.mean().item())
        if mean_a0 >= 0.999:
            state = "proton_fallback"
            if not is_training:
                alpha = torch.zeros_like(alpha)
        elif mean_a0 > 0.35:
            state = "domain_ood_unknown"
            if not is_training:
                alpha = torch.zeros_like(alpha)
        else:
            state = "shell_known"

        weighted_myelin = (alpha * self.orbital_myelin.view(1, -1)).sum(dim=-1)
        return {
            "alpha": alpha,
            "alpha_0": alpha_0,
            "ood_margin": margins.max(dim=-1).values,
            "state": state,
            "weighted_myelin": weighted_myelin,
        }

    def _run_core_step(
        self,
        e: torch.Tensor,
        s_prev: Optional[torch.Tensor],
        step_idx: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        alpha: torch.Tensor,
        engram_delta: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """One Huginn-anchored latent resonance step through the shared Core + active Native Orbitals."""
        e_n = self.prelude_norm(e)
        if s_prev is None:
            u = e_n
        else:
            u = self.input_adapter(torch.cat([self.core_in_norm(s_prev), e_n], dim=-1))

        # Add small recurrence-step signal (distinct coordinate per resonance cycle r = 0..R_max-1)
        step_id = min(step_idx, self.cfg.max_recurrence - 1)
        u = u + self.step_embed.weight[step_id].to(u.dtype).view(1, 1, -1)

        s = u
        for blk in self.core:
            s = blk(s, cos, sin)

        # Native orbital residual injection (strictly gated by photoelectric alpha; exact 0.0 when alpha == 0!)
        if float(alpha.abs().max().item()) > 0.0:
            sf = s.float()
            shell_delta = torch.zeros_like(sf)
            sel = torch.where((alpha > 0.0).any(dim=0) & self.active_mask)[0]
            for idx_t in sel:
                i = int(idx_t.item())
                br_out = self.orbitals[i](sf.to(self.orbitals[i].down.weight.dtype), step_idx=step_idx).float()
                shell_delta = shell_delta + alpha[:, i].view(-1, 1, 1) * br_out
            if engram_delta is not None:
                shell_delta = shell_delta + engram_delta
            # Depth-aware norm-bounded residual envelope: ||delta|| <= 0.40 * ||s||
            s_mag = sf.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            d_mag = shell_delta.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            shell_delta = shell_delta * torch.clamp((0.40 * s_mag) / d_mag, max=1.0)
            s = (sf + shell_delta).to(s.dtype)
        return s

    def _run_coda(
        self,
        s: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        alpha: Optional[torch.Tensor] = None,
        use_reflex: bool = False,
    ) -> torch.Tensor:
        h = s
        for blk in self.coda:
            h = blk(h, cos, sin)
        if use_reflex and alpha is not None and float(alpha.abs().max().item()) > 0.0:
            hf = h.float()
            ref_delta = torch.zeros_like(hf)
            sel = torch.where((alpha > 0.0).any(dim=0) & self.active_mask)[0]
            for idx_t in sel:
                i = int(idx_t.item())
                ref_delta = ref_delta + alpha[:, i].view(-1, 1, 1) * self.orbitals[i].forward_reflex(hf.to(self.orbitals[i].reflex_down.weight.dtype)).float()
            h = (hf + ref_delta).to(h.dtype)
        return self.lm_head(self.final_norm(h))

    def forward(
        self,
        input_ids: torch.Tensor,
        recurrence_steps: Optional[int] = None,
        adaptive_halt: bool = False,
        prompt_end: Optional[int] = None,
        prompt_start: int = 0,
        forced_orbital: Optional[int] = None,
        train_target_orbital: Optional[int] = None,
        use_shell: bool = True,
        return_telemetry: bool = False,
    ) -> Any:
        """Forward pass supporting fixed depth R, truncated BPTT, or Myelin-Gated Adaptive Halting."""
        bsz, seq_len = input_ids.shape
        cos, sin = self._get_rope(seq_len, input_ids.device, self.embed_tokens.weight.dtype)

        # 1. Prelude
        emb_raw = self.embed_tokens(input_ids)
        e = emb_raw
        for blk in self.prelude:
            e = blk(e, cos, sin)

        # 2. Native Vector-Space Photoelectric Routing
        # When prompt_start > 0 (mid-generation dynamic re-routing), run Prelude locally on the active
        # window [prompt_start:prompt_end] so routing is strictly shift-invariant with zero bleed from
        # prior conversation turns!
        if prompt_start > 0:
            hi = seq_len if prompt_end is None else min(int(prompt_end), seq_len)
            lo = max(0, min(int(prompt_start), max(0, hi - 1)))
            x_w = input_ids[:, lo:hi]
            cos_w, sin_w = self._get_rope(x_w.size(1), input_ids.device, self.embed_tokens.weight.dtype)
            emb_w = self.embed_tokens(x_w)
            e_w = emb_w
            for blk in self.prelude:
                e_w = blk(e_w, cos_w, sin_w)
            route_vec = self._compute_route_vec(e_w, emb_raw=emb_w, prompt_end=x_w.size(1), prompt_start=0)
        else:
            route_vec = self._compute_route_vec(e, emb_raw=emb_raw, prompt_end=prompt_end, prompt_start=0)
        if use_shell and self.active_mask.any():
            route = self._route_native(
                route_vec,
                forced_orbital=forced_orbital,
                train_target=train_target_orbital,
                is_training=self.training,
            )
            alpha = route["alpha"]
            eng_emb = self.engram.fetch_embedding(
                route_vec,
                alpha,
                engram_dropout=0.20 if self.training else 0.0,
                training=self.training,
                require_seen_gate=not self.training,
            )
            engram_delta = self.engram_to_model(eng_emb.to(self.engram_to_model.weight.dtype)).float().unsqueeze(1)
        else:
            route = {
                "alpha": torch.zeros(bsz, self.cfg.max_branches, device=input_ids.device, dtype=torch.float32),
                "alpha_0": torch.ones(bsz, device=input_ids.device, dtype=torch.float32),
                "ood_margin": torch.full((bsz,), -1.0, device=input_ids.device, dtype=torch.float32),
                "state": "proton_fallback",
                "weighted_myelin": torch.zeros(bsz, device=input_ids.device, dtype=torch.float32),
            }
            alpha = route["alpha"]
            engram_delta = None

        # 3. Adaptive Latent Resonance Core
        r_budget = int(recurrence_steps if recurrence_steps is not None else self.cfg.default_train_recurrence)
        r_budget = max(1, min(r_budget, self.cfg.max_recurrence))
        bptt_k = max(1, min(self.cfg.bptt_steps, r_budget))
        no_grad_steps = max(0, r_budget - bptt_k) if (self.training and not adaptive_halt) else 0

        s: Optional[torch.Tensor] = None
        steps_taken = 0
        halt_reason = "budget"
        deltas_trace: List[float] = []

        # Myelin-Gated System-1 Short-Circuit: mastered myelinated orbital halts at R=1 immediately!
        myelin_reflex = (
            adaptive_halt
            and not self.training
            and route["state"] == "shell_known"
            and float(route["weighted_myelin"].mean().item()) >= 0.75
        )
        eff_budget = 1 if myelin_reflex else r_budget
        if myelin_reflex:
            halt_reason = "myelin_reflex_R1"

        prev_probs: Optional[torch.Tensor] = None
        for r in range(eff_budget):
            s_prev = s
            if self.training and r < no_grad_steps:
                with torch.no_grad():
                    s = self._run_core_step(e, s_prev, r, cos, sin, alpha, engram_delta)
                s = s.detach()
            else:
                s = self._run_core_step(e, s_prev, r, cos, sin, alpha, engram_delta)
            steps_taken = r + 1

            if s_prev is not None:
                d_rel = float(((s.float() - s_prev.float()).norm(dim=-1) / (s.float().norm(dim=-1) + 1e-6)).mean().item())
                deltas_trace.append(round(d_rel, 4))

            # System-2 Predictive Fixed-Point Convergence + Low-Entropy Early Halting
            # (Invariant to step_embed shifts; halts only when consecutive Coda distributions agree with low entropy!)
            if adaptive_halt and not self.training and not myelin_reflex and steps_taken < eff_budget:
                with torch.no_grad():
                    probe_logits = self._run_coda(s, cos, sin)[:, -1, :].float()
                    probs = F.softmax(probe_logits, dim=-1)
                    ent = float(-(probs * torch.log(probs.clamp(min=1e-9))).sum(dim=-1).mean().item())
                    if prev_probs is not None:
                        tv_dist = float(0.5 * (probs - prev_probs).abs().sum(dim=-1).mean().item())
                        if tv_dist < self.cfg.halt_delta_tol and ent < self.cfg.halt_entropy_tol:
                            halt_reason = f"converged_R{steps_taken}"
                            break
                    prev_probs = probs

        assert s is not None
        use_reflex = (steps_taken == 1) and (myelin_reflex or (self.training and float(alpha.abs().max().item()) > 0.0))
        logits = self._run_coda(s, cos, sin, alpha=alpha, use_reflex=use_reflex)

        if return_telemetry:
            return logits, {
                "steps_taken": steps_taken,
                "halt_reason": halt_reason,
                "deltas_trace": deltas_trace,
                "latent_state": s.detach(),
                "route_vec": route_vec.detach(),
                **route,
            }
        return logits

    def forward_deep_supervised(
        self,
        input_ids: torch.Tensor,
        recurrence_steps: int = 6,
    ) -> List[torch.Tensor]:
        """Return Coda logits at every recurrence step r = 1..R (zero CoT tokens; dense iterative supervision)."""
        _, seq_len = input_ids.shape
        cos, sin = self._get_rope(seq_len, input_ids.device, self.embed_tokens.weight.dtype)
        e = self.embed_tokens(input_ids)
        for blk in self.prelude:
            e = blk(e, cos, sin)
        zero_a = torch.zeros(input_ids.size(0), self.cfg.max_branches, device=input_ids.device, dtype=torch.float32)
        s: Optional[torch.Tensor] = None
        step_logits: List[torch.Tensor] = []
        for r in range(recurrence_steps):
            s = self._run_core_step(e, s, r, cos, sin, zero_a, None)
            step_logits.append(self._run_coda(s, cos, sin))
        return step_logits

    # --------------------------------------------------------------------------
    # Multi-Prototype Sub-Key Calibration (Fixes 32B 1-Sphere Template-Swap Gap!)
    # --------------------------------------------------------------------------
    @torch.no_grad()
    def _add_multi_prototypes(self, orbital_idx: int, vecs: List[torch.Tensor]) -> None:
        """Store tight per-fact / sub-cluster Yukawa balls instead of 1 wide domain centroid."""
        existing = list(self._orbital_subprotos.get(orbital_idx, []))
        pts = [F.normalize(v.detach().float(), dim=-1, eps=1e-6) for v in vecs]
        # Keep 1 tight Yukawa ball per unique entity/pattern (merge only near-duplicates cos >= 0.995)
        clusters: List[List[torch.Tensor]] = []
        for pt in pts:
            placed = False
            for cl in clusters:
                cent = F.normalize(torch.stack(cl, dim=0).mean(dim=0), dim=-1, eps=1e-6)
                if float(torch.dot(pt, cent).item()) >= 0.995:
                    cl.append(pt)
                    placed = True
                    break
            if not placed:
                clusters.append([pt])

        new_subprotos: List[Tuple[torch.Tensor, float, float]] = list(existing)
        q_vac = F.normalize(self._vacuum_vecs.float(), dim=-1, eps=1e-6) if (self._vacuum_vecs is not None and self._vacuum_vecs.numel() > 0) else None
        for cl in clusters:
            st = torch.stack(cl, dim=0)
            proto = F.normalize(st.mean(dim=0), dim=-1, eps=1e-6)
            # Tight per-entity ball: r_cut ~ 0.14 covers exact/paraphrased entity while blocking entity swaps!
            r_cl = torch.sqrt(torch.clamp(2.0 * (1.0 - torch.matmul(st, proto)), min=0.0) + 1e-12)
            r_max_cl = float(r_cl.max().item())
            r_cut = min(0.30, max(0.14, r_max_cl + 0.05))
            sk_lam = max(0.22, r_cut)
            lam_t = torch.tensor(sk_lam, device=proto.device, dtype=torch.float32)
            sk_phi = float(self.router.yukawa_energy(torch.tensor(r_cut, device=proto.device, dtype=torch.float32), lam_t).item())
            e_edge = float(self.router.yukawa_energy(torch.tensor(r_max_cl, device=proto.device, dtype=torch.float32), lam_t).item())
            if q_vac is not None:
                r_v = torch.sqrt(torch.clamp(2.0 * (1.0 - torch.matmul(q_vac, proto)), min=0.0) + 1e-12)
                vac_hi = float(torch.quantile(self.router.yukawa_energy(r_v, lam_t), q=0.98).item()) + 0.02
                # Never push sk_phi above 0.85 * e_edge so an orbital NEVER silences its own training points!
                sk_phi = max(sk_phi, min(vac_hi, 0.85 * e_edge))
            replaced = False
            for idx_e, (ev, _, _) in enumerate(new_subprotos):
                if float(torch.dot(proto, ev.to(proto.device)).item()) >= 0.995:
                    new_subprotos[idx_e] = (proto, sk_lam, sk_phi)
                    replaced = True
                    break
            if not replaced:
                new_subprotos.append((proto, sk_lam, sk_phi))

        self._orbital_subprotos[orbital_idx] = new_subprotos[-self.cfg.max_subprotos_per_orbital:]
        all_pts = (self._orbital_samples.get(orbital_idx, []) + pts)[-64:]
        self._orbital_samples[orbital_idx] = all_pts
        dom_cent = F.normalize(torch.stack(all_pts, dim=0).mean(dim=0), dim=-1, eps=1e-6)
        self.router.keys.data[orbital_idx].copy_(dom_cent.to(self.router.keys.device))
        self.router._invalidate_cache()

    @torch.no_grad()
    def spawn_orbital(self, init_vecs: List[torch.Tensor]) -> int:
        free = torch.where(~self.active_mask)[0]
        if len(free) == 0:
            idx = int(self.orbital_utility.argmin().item())
        else:
            idx = int(free[0].item())
        self.active_mask[idx] = True
        self.orbitals[idx].reset_zero_init()
        self.orbital_myelin[idx] = 0.0
        self.orbital_utility[idx] = 0.0
        self.engram.clear_branch(idx)
        self._orbital_subprotos[idx] = []
        self._orbital_samples[idx] = []
        self._add_multi_prototypes(idx, init_vecs)
        return idx

    # --------------------------------------------------------------------------
    # Continual Domain Learning on Frozen Native Proton
    # --------------------------------------------------------------------------
    def learn_domain_batch(
        self,
        sequences: List[Tuple[torch.Tensor, int]],
        steps: int = 40,
        recurrence_steps: int = 6,
        lr: float = 4e-3,
        batch_size: int = 8,
        forced_orbital: Optional[int] = None,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Teach a new continual domain into a Native Orbital using R_deep latent resonance."""
        assert bool(self.proton_frozen.item()), "Call freeze_proton() before continual domain learning!"
        dev = self.embed_tokens.weight.device

        # 1. Extract native vector-space routing coordinates from Prelude (single no_grad pass)
        self.eval()
        route_vecs: List[torch.Tensor] = []
        with torch.no_grad():
            for ids, p_len in sequences:
                x = ids.unsqueeze(0).to(dev)
                cos, sin = self._get_rope(x.size(1), dev, self.embed_tokens.weight.dtype)
                emb_raw = self.embed_tokens(x)
                e = emb_raw
                for blk in self.prelude:
                    e = blk(e, cos, sin)
                route_vecs.append(self._compute_route_vec(e, emb_raw=emb_raw, prompt_end=p_len)[0])

        # 2. Mitosis check via alpha_0 on domain route vectors
        if forced_orbital is not None and 0 <= forced_orbital < self.cfg.max_branches and bool(self.active_mask[forced_orbital].item()):
            orb_id = forced_orbital
            self._add_multi_prototypes(orb_id, route_vecs)
        elif not self.active_mask.any():
            orb_id = self.spawn_orbital(route_vecs)
        else:
            rv_mat = torch.stack(route_vecs, dim=0)
            r_chk = self._route_native(rv_mat, is_training=False)
            if float(r_chk["alpha_0"].mean().item()) >= 0.65:
                orb_id = self.spawn_orbital(route_vecs)
            else:
                orb_id = int(r_chk["alpha"].mean(dim=0).argmax().item())
                self._add_multi_prototypes(orb_id, route_vecs)

        # 3. Train strictly this orbital's parameters + Engram projection (Proton frozen!)
        for i in range(self.cfg.max_branches):
            for p in self.orbitals[i].parameters():
                p.requires_grad_(i == orb_id)
        self.engram.tables.requires_grad_(True)
        self.engram_to_model.weight.requires_grad_(True)

        opt = torch.optim.AdamW(self.shell_parameters(orb_id), lr=lr, weight_decay=1e-4)
        rng = random.Random(seed)
        self.train()
        last_loss = 0.0
        for st in range(steps):
            mb = [sequences[i % len(sequences)] for i in range(st * batch_size, st * batch_size + min(batch_size, len(sequences)))]
            if st > 0:
                rng.shuffle(mb)
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for ids, p_len in mb:
                x = ids.unsqueeze(0).to(dev)
                labels = x.clone()
                labels[:, :p_len] = -100
                logits = self.forward(
                    x,
                    recurrence_steps=recurrence_steps,
                    adaptive_halt=False,
                    prompt_end=p_len,
                    forced_orbital=orb_id,
                    use_shell=True,
                )
                ce = F.cross_entropy(
                    logits[:, :-1, :].reshape(-1, logits.size(-1)),
                    labels[:, 1:].reshape(-1),
                    ignore_index=-100,
                )
                (ce / float(len(mb))).backward()
                step_loss += float(ce.item()) / float(len(mb))
            torch.nn.utils.clip_grad_norm_(self.shell_parameters(orb_id), 2.0)
            opt.step()
            last_loss = step_loss

        self.eval()
        for rv in route_vecs:
            self.engram.mark_seen(rv.unsqueeze(0), branch_idx=orb_id)
        for ids, p_len in sequences:
            self.episodic_buffer.append((ids.detach().cpu(), int(p_len), orb_id))
        self.orbital_utility[orb_id] = max(float(self.orbital_utility[orb_id].item()), 0.35)
        self.orbital_myelin[orb_id] = min(0.50, float(self.orbital_utility[orb_id].item()))
        return {"orbital": orb_id, "loss": round(last_loss, 4), "subprotos": len(self._orbital_subprotos[orb_id])}

    # --------------------------------------------------------------------------
    # System-2 (R_deep) -> System-1 (R=1) Latent Resonance Sleep Distillation!
    # --------------------------------------------------------------------------
    def sleep_distill_latent(
        self,
        orbital_idx: int,
        r_teacher: int = 6,
        steps: int = 45,
        lr: float = 5e-3,
        temperature: float = 1.5,
    ) -> Dict[str, Any]:
        """Distill converged multi-step latent reasoning (R=r_teacher) into R=1 myelinated reflex!

        Trains the orbital's R=1 forward path (including its `reflex` shortcut) to match:
          1. Teacher R=r_teacher output distribution (KL divergence on answer tokens), AND
          2. Teacher R=r_teacher final latent state s^{(R)} (cosine alignment on answer tokens),
          3. Ground-truth CE loss on episodic memories.
        Once converged, promotes `orbital_myelin[orbital_idx] -> 1.0` so adaptive halting
        automatically executes this domain at R=1 (4x-6x less compute!).
        """
        dev = self.embed_tokens.weight.device
        orb_eps = [(ids.to(dev), p_len) for ids, p_len, bid in self.episodic_buffer if bid == orbital_idx]
        if not orb_eps:
            return {"orbital": orbital_idx, "distilled": False, "reason": "no_episodes"}

        # 1. Capture frozen teacher targets at R = r_teacher
        self.eval()
        teacher_cache: List[Tuple[torch.Tensor, int, torch.Tensor, torch.Tensor]] = []
        with torch.no_grad():
            for ids, p_len in orb_eps:
                x = ids.unsqueeze(0)
                t_logits, t_tel = self.forward(
                    x,
                    recurrence_steps=r_teacher,
                    adaptive_halt=False,
                    prompt_end=p_len,
                    forced_orbital=orbital_idx,
                    use_shell=True,
                    return_telemetry=True,
                )
                teacher_cache.append((x, p_len, t_logits.detach().float(), t_tel["latent_state"].detach().float()))

        # 2. Distill into R = 1 System-1 reflex shortcut ONLY (preserves R_deep weights untouched!)
        for i in range(self.cfg.max_branches):
            for p in self.orbitals[i].parameters():
                p.requires_grad_(False)
        reflex_params = list(self.orbitals[orbital_idx].reflex_down.parameters()) + list(
            self.orbitals[orbital_idx].reflex_up.parameters()
        )
        for p in reflex_params:
            p.requires_grad_(True)
        self.engram.tables.requires_grad_(False)
        self.engram_to_model.weight.requires_grad_(False)

        opt = torch.optim.AdamW(reflex_params, lr=lr, weight_decay=1e-4)
        self.train()
        last_ce, last_kl = 0.0, 0.0
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            tot_ce, tot_kl = 0.0, 0.0
            for x, p_len, t_logits, _t_lat in teacher_cache:
                labels = x.clone()
                labels[:, :p_len] = -100
                s_logits = self.forward(
                    x,
                    recurrence_steps=1,
                    adaptive_halt=False,
                    prompt_end=p_len,
                    forced_orbital=orbital_idx,
                    use_shell=True,
                    return_telemetry=False,
                )
                ce = F.cross_entropy(
                    s_logits[:, :-1, :].reshape(-1, s_logits.size(-1)),
                    labels[:, 1:].reshape(-1),
                    ignore_index=-100,
                )
                sl_s = s_logits[:, p_len - 1 : -1, :].float()
                sl_t = t_logits[:, p_len - 1 : -1, :].float()
                p_t = F.softmax(sl_t / temperature, dim=-1)
                log_p_s = F.log_softmax(sl_s / temperature, dim=-1)
                kl = F.kl_div(log_p_s, p_t, reduction="batchmean") * (temperature ** 2)

                loss = (ce + 0.5 * kl) / float(len(teacher_cache))
                loss.backward()
                tot_ce += float(ce.item()) / float(len(teacher_cache))
                tot_kl += float(kl.item()) / float(len(teacher_cache))
            torch.nn.utils.clip_grad_norm_(reflex_params, 2.0)
            opt.step()
            last_ce, last_kl = tot_ce, tot_kl

        self.eval()
        # Promote orbital to myelinated System-1 reflex if R=1 distillation converged!
        if last_ce < 0.20:
            self.orbital_myelin[orbital_idx] = 1.0
            self.orbital_utility[orbital_idx] = 1.0
        return {
            "orbital": orbital_idx,
            "distilled": True,
            "r1_ce_loss": round(last_ce, 4),
            "r1_kl_loss": round(last_kl, 4),
            "post_myelin": round(float(self.orbital_myelin[orbital_idx].item()), 3),
        }

    # --------------------------------------------------------------------------
    # Native Mid-Generation Dynamic Re-Routing (Lifting the T=1 Prompt Lock!)
    # --------------------------------------------------------------------------
    @torch.no_grad()
    def route_sequence_windows(
        self,
        input_ids: torch.Tensor,
        window_size: int = 16,
        stride: int = 8,
    ) -> List[Dict[str, Any]]:
        """Sweep a multi-segment token stream with shift-invariant local-window Prelude re-routing."""
        was_train = self.training
        self.eval()
        x = input_ids.unsqueeze(0) if input_ids.ndim == 1 else input_ids[:1]
        x = x.to(self.embed_tokens.weight.device)
        seq_len = x.size(1)

        trace: List[Dict[str, Any]] = []
        end_pos = min(window_size, seq_len)
        while True:
            start_pos = max(0, end_pos - window_size)
            xw = x[:, start_pos:end_pos]
            cos_w, sin_w = self._get_rope(xw.size(1), x.device, self.embed_tokens.weight.dtype)
            emb_w = self.embed_tokens(xw)
            ew = emb_w
            for blk in self.prelude:
                ew = blk(ew, cos_w, sin_w)
            rv = self._compute_route_vec(ew, emb_raw=emb_w, prompt_end=xw.size(1), prompt_start=0)
            rt = self._route_native(rv, is_training=False)
            top_orb = int(rt["alpha"][0].argmax().item()) if rt["state"] == "shell_known" else -1
            trace.append(
                {
                    "start": start_pos,
                    "end": end_pos,
                    "state": rt["state"],
                    "top_orbital": top_orb,
                    "alpha_0": round(float(rt["alpha_0"][0].item()), 4),
                    "ood_margin": round(float(rt["ood_margin"][0].item()), 4),
                }
            )
            if end_pos >= seq_len:
                break
            end_pos = min(seq_len, end_pos + stride)
        if was_train:
            self.train()
        return trace

    @torch.no_grad()
    def generate_dynamic(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 24,
        recurrence_steps: int = 4,
        adaptive_halt: bool = True,
        reroute_window: int = 20,
        reroute_every: int = 4,
        temperature: float = 0.0,
        eos_token_id: Optional[int] = None,
        use_shell: bool = True,
    ) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
        """Autoregressive generation with live mid-generation dynamic orbital re-routing."""
        was_train = self.training
        self.eval()
        dev = self.embed_tokens.weight.device
        cur = (input_ids.unsqueeze(0) if input_ids.ndim == 1 else input_ids[:1]).to(dev).clone()
        trace: List[Dict[str, Any]] = []
        locked_start = max(0, cur.size(1) - reroute_window)
        locked_end = cur.size(1)

        for step in range(max_new_tokens):
            if cur.size(1) >= self.cfg.max_seq_len:
                break
            if step == 0 or (reroute_every > 0 and step % reroute_every == 0):
                locked_end = cur.size(1)
                locked_start = max(0, locked_end - reroute_window)
            logits, tel = self.forward(
                cur,
                recurrence_steps=recurrence_steps,
                adaptive_halt=adaptive_halt,
                prompt_start=locked_start,
                prompt_end=locked_end,
                use_shell=use_shell,
                return_telemetry=True,
            )
            next_logits = logits[0, -1, :].float()
            if temperature > 0.0:
                probs = F.softmax(next_logits / float(temperature), dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
            else:
                next_tok = next_logits.argmax(dim=-1, keepdim=True)
            cur = torch.cat([cur, next_tok.view(1, 1)], dim=1)
            top_orb = int(tel["alpha"][0].argmax().item()) if tel["state"] == "shell_known" else -1
            trace.append(
                {
                    "gen_step": step,
                    "tok_id": int(next_tok.item()),
                    "state": tel["state"],
                    "top_orbital": top_orb,
                    "steps_taken": int(tel["steps_taken"]),
                    "halt_reason": tel["halt_reason"],
                    "alpha_0": round(float(tel["alpha_0"][0].item()), 4),
                }
            )
            if eos_token_id is not None and int(next_tok.item()) == int(eos_token_id):
                break
        if was_train:
            self.train()
        return cur[0], trace

    # --------------------------------------------------------------------------
    # Zone-Refining Spectral Consolidation + Latent Distillation Sleep Cycle
    # --------------------------------------------------------------------------
    def sleep_consolidate_native(
        self,
        orbital_idx: Optional[int] = None,
        r_teacher: int = 4,
        zone_refine: bool = True,
        distill_r1: bool = True,
        distill_steps: int = 60,
        distill_lr: float = 6e-3,
    ) -> Dict[str, Any]:
        """Unified offline sleep: Zone-Refining spectral purification + R_deep -> R=1 distillation."""
        targets = [orbital_idx] if orbital_idx is not None else torch.where(self.active_mask)[0].tolist()
        dev = self.embed_tokens.weight.device
        report: Dict[str, Any] = {"refined": [], "distilled": []}

        for oid in targets:
            if not bool(self.active_mask[oid].item()):
                continue
            orb_eps = [(ids.to(dev), p_len) for ids, p_len, bid in self.episodic_buffer if bid == oid]
            if distill_r1 and orb_eps:
                d_res = self.sleep_distill_latent(orbital_idx=oid, r_teacher=r_teacher, steps=distill_steps, lr=distill_lr)
                report["distilled"].append(d_res)

            if zone_refine and len(orb_eps) >= 4:
                self.eval()
                xs_in, ys_out = [], []
                with torch.no_grad():
                    for ids, p_len in orb_eps:
                        x = ids.unsqueeze(0)
                        cos, sin = self._get_rope(x.size(1), dev, self.embed_tokens.weight.dtype)
                        e = self.embed_tokens(x)
                        for blk in self.prelude:
                            e = blk(e, cos, sin)
                        alpha_one = torch.zeros(1, self.cfg.max_branches, device=dev, dtype=torch.float32)
                        alpha_one[0, oid] = 1.0
                        s: Optional[torch.Tensor] = None
                        for r_idx in range(r_teacher):
                            e_n = self.prelude_norm(e)
                            u = e_n if s is None else self.input_adapter(torch.cat([self.core_in_norm(s), e_n], dim=-1))
                            u = u + self.step_embed.weight[min(r_idx, self.cfg.max_recurrence - 1)].to(u.dtype).view(1, 1, -1)
                            s_mid = u
                            for blk in self.core:
                                s_mid = blk(s_mid, cos, sin)
                            sl = s_mid[0].float()
                            xs_in.append(sl)
                            ys_out.append(self.orbitals[oid](sl.to(self.orbitals[oid].down.weight.dtype)).float())
                            s = self._run_core_step(e, s, r_idx, cos, sin, alpha_one, None)
                x_cat = torch.cat(xs_in, dim=0)
                y_cat = torch.cat(ys_out, dim=0)
                if x_cat.size(0) >= max(16, self.cfg.branch_rank):
                    lrb = LowRankBranch(self.cfg.d_model, self.cfg.d_model, rank=self.cfg.branch_rank, activation="silu", use_down_bias=True).to(dev)
                    with torch.no_grad():
                        lrb.down.weight.copy_(self.orbitals[oid].down.weight.float())
                        lrb.down.bias.copy_(self.orbitals[oid].down.bias.float())
                        lrb.up.weight.copy_(self.orbitals[oid].up.weight.float())
                    zr_res = self.zone_refiner.consolidate(lrb, x_cat, y_cat)
                    with torch.no_grad():
                        self.orbitals[oid].down.weight.copy_(zr_res.branch.down.weight.to(self.orbitals[oid].down.weight.dtype))
                        self.orbitals[oid].down.bias.copy_(zr_res.branch.down.bias.to(self.orbitals[oid].down.bias.dtype))
                        self.orbitals[oid].up.weight.copy_(zr_res.branch.up.weight.to(self.orbitals[oid].up.weight.dtype))
                    report["refined"].append({"orbital": oid, "num_rank": zr_res.numerical_rank, "spec_rank": round(zr_res.spectral_rank, 2)})
        return report

    # --------------------------------------------------------------------------
    # Verifiable RLVR Sandbox Apprenticeship (Zero Gold CoT / Zero Teacher Labels!)
    # --------------------------------------------------------------------------
    def learn_from_verifier_rlvr(
        self,
        tasks: Sequence[Tuple[torch.Tensor, Callable[[torch.Tensor], Tuple[bool, float]]]],
        max_new_tokens: int = 8,
        r_explore: int = 4,
        n_rollouts: int = 6,
        temperature: float = 0.85,
        eos_token_id: Optional[int] = None,
        train_steps: int = 60,
        lr: float = 5e-3,
        distill_to_r1: bool = True,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Explore via Latent Resonance sampling, filter via deterministic sandbox verifier,
        and crystallize ONLY verified rollouts into a Native Orbital (+ optional R=1 distillation).
        """
        assert bool(self.proton_frozen.item()), "Call freeze_proton() before RLVR apprenticeship!"
        torch.manual_seed(seed)
        verified_seqs: List[Tuple[torch.Tensor, int]] = []
        solved_tasks = 0
        total_rollouts = 0
        passed_rollouts = 0

        self.eval()
        for prompt_ids, verify_fn in tasks:
            p_len = int(prompt_ids.numel())
            best_seq: Optional[torch.Tensor] = None
            best_rew = -1e9
            for k in range(n_rollouts):
                total_rollouts += 1
                temp_k = 0.0 if k == 0 else temperature
                gen_ids, _ = self.generate_dynamic(
                    prompt_ids,
                    max_new_tokens=max_new_tokens,
                    recurrence_steps=r_explore,
                    adaptive_halt=False,
                    temperature=temp_k,
                    eos_token_id=eos_token_id,
                    use_shell=True,
                )
                comp_ids = gen_ids[p_len:]
                passed, rew = verify_fn(comp_ids)
                if passed:
                    passed_rollouts += 1
                    if rew > best_rew:
                        best_rew = rew
                        best_seq = gen_ids.detach().cpu()
            if best_seq is not None:
                solved_tasks += 1
                verified_seqs.append((best_seq, p_len))

        if not verified_seqs:
            return {
                "tasks": len(tasks),
                "solved_tasks": 0,
                "total_rollouts": total_rollouts,
                "passed_rollouts": 0,
                "orbital": None,
            }

        learn_res = self.learn_domain_batch(
            verified_seqs,
            steps=train_steps,
            recurrence_steps=r_explore,
            lr=lr,
            batch_size=min(8, len(verified_seqs)),
            seed=seed,
        )
        distill_res = None
        if distill_to_r1:
            distill_res = self.sleep_distill_latent(
                orbital_idx=int(learn_res["orbital"]),
                r_teacher=r_explore,
                steps=60,
                lr=lr,
            )
        return {
            "tasks": len(tasks),
            "solved_tasks": solved_tasks,
            "total_rollouts": total_rollouts,
            "passed_rollouts": passed_rollouts,
            "orbital": int(learn_res["orbital"]),
            "learn_loss": learn_res["loss"],
            "distill": distill_res,
        }

    def parameter_audit(self) -> Dict[str, Any]:
        p_proton = sum(p.numel() for p in self.proton_parameters())
        p_shell = sum(p.numel() for p in self.shell_parameters())
        p_total = p_proton + p_shell
        return {
            "config": asdict(self.cfg),
            "proton_params": p_proton,
            "shell_params": p_shell,
            "total_params": p_total,
            "shell_pct_of_total": round(100.0 * p_shell / max(1, p_total), 2),
            "effective_depth_R1": self.cfg.effective_depth(1),
            "effective_depth_R6": self.cfg.effective_depth(6),
            "effective_depth_Rmax": self.cfg.effective_depth(self.cfg.max_recurrence),
        }
