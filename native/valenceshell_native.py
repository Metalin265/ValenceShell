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
from primitives.thymic_gate import TwoSignalCytokineGate, GateDecision
from primitives.zone_refining import LowRankBranch, ZoneRefiningConsolidator
from primitives.dendritic_block import silu_and_grad, norm_vjp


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
    core_d_ff: Optional[int] = None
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
    max_subprotos_per_orbital: int = 16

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
        """~54M Native ValenceShell (Prelude 2L + Core 5L x R<=8 + Coda 1L => 43L effective depth!).

        Using n_coda=1 prevents 2-layer Coda induction shortcuts outside the recurrence loop so
        multi-hop reasoning is cleanly stored in the recurrent latent state s_r.
        """
        return cls(
            vocab_size=vocab_size,
            d_model=512,
            n_heads=8,
            n_kv_heads=4,
            d_ff=1536,
            n_prelude=2,
            n_core=5,
            n_coda=1,
            max_seq_len=512,
            max_recurrence=8,
            default_train_recurrence=4,
            bptt_steps=6,
            max_branches=16,
            branch_rank=48,
            d_route=192,
            engram_heads=16,
            engram_bits=6,
            engram_d_val=48,
            max_subprotos_per_orbital=16,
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
        return (xf * rms * self.weight.float()).to(x.dtype)


def _apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    def _rot(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., ::2], x[..., 1::2]
        return torch.stack((-x2, x1), dim=-1).flatten(-2)

    qf, kf = q.float(), k.float()
    cf, sf = cos.float(), sin.float()
    q_rot = (qf * cf + _rot(qf) * sf).to(q.dtype)
    k_rot = (kf * cf + _rot(kf) * sf).to(k.dtype)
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
    def __init__(self, cfg: NativeValenceConfig, d_ff_override: Optional[int] = None):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = CausalGQAAttention(cfg.d_model, cfg.n_heads, cfg.n_kv_heads)
        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = SwiGLUMLP(cfg.d_model, int(d_ff_override) if d_ff_override is not None else cfg.d_ff)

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

        core_dff = int(cfg.core_d_ff) if cfg.core_d_ff is not None else cfg.d_ff
        self.core = nn.ModuleList([TransformerBlock(cfg, d_ff_override=core_dff) for _ in range(cfg.n_core)])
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
        if not self.route_proj.weight.is_meta:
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
        # Frozen orthogonal readout projection (matching SimHashEngramMemory.val_projs) so training
        # Orbital k NEVER rotates or corrupts previously learned Orbitals 0..k-1!
        self.engram_to_model = nn.Linear(cfg.engram_d_val, cfg.d_model, bias=False)
        if not self.engram_to_model.weight.is_meta:
            nn.init.orthogonal_(self.engram_to_model.weight)
        self.engram_to_model.weight.requires_grad_(False)

        # --- 4. COMPACT NATIVE TWO-SIGNAL CYTOKINE GATE (d_route-space, zero regex!) ---
        # Operating in d_route (64..512) instead of full LLM d_model (5120) shrinks W_8_24 by ~100x,
        # and TwoSignalCytokineGate avoids sibling-anchor shadowing + dead-band adoption traps.
        self.immune_gate = TwoSignalCytokineGate(
            d_model=cfg.d_route,
            layers=(0, 1, 2, 3, 4),
            z_crit=3.0,
            conflict_alpha_fpr=0.05,
            cytokine_decay=0.60,
            claim_coherence_floor=0.74,
            subject_match_floor=0.80,
            auto_calibrate_thresholds=True,
        )
        self.zone_refiner = ZoneRefiningConsolidator(num_passes=2, anneal_steps=25, anneal_lr=6e-3)

        # Continual lifecycle buffers (all registered for clean state_dict/device moves)
        self.register_buffer("active_mask", torch.zeros(cfg.max_branches, dtype=torch.bool))
        self.register_buffer("orbital_myelin", torch.zeros(cfg.max_branches))
        self.register_buffer("orbital_utility", torch.zeros(cfg.max_branches))
        self.register_buffer("orbital_reflex_valid", torch.zeros(cfg.max_branches, dtype=torch.bool))
        self.register_buffer("orbital_reflex_only", torch.zeros(cfg.max_branches, dtype=torch.bool))
        self.register_buffer("orbital_last_used", torch.zeros(cfg.max_branches, dtype=torch.long))
        self.register_buffer("_usage_clock", torch.tensor(0, dtype=torch.long))
        self.register_buffer("generation", torch.tensor(0, dtype=torch.long))
        self.register_buffer("proton_frozen", torch.tensor(False, dtype=torch.bool))

        # Multi-prototype sub-keys per orbital (persisted via get_extra_state / set_extra_state & _apply)
        # orbital_id -> list of (unit_proto_vec, lam_float, phi_float)
        self._orbital_subprotos: Dict[int, List[Tuple[torch.Tensor, float, float]]] = {}
        self._orbital_samples: Dict[int, List[torch.Tensor]] = {}
        self._vacuum_vecs: Optional[torch.Tensor] = None
        n_vac_pcs = min(32, max(8, cfg.d_model // 8))
        self.register_buffer("vacuum_mean", torch.zeros(cfg.d_model))
        self.register_buffer("vacuum_basis", torch.zeros(cfg.d_model, n_vac_pcs))
        self.register_buffer("vacuum_salience_thresh", torch.tensor(0.0))
        self.register_buffer("vacuum_calibrated", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("immune_stage_means", torch.zeros(5, cfg.d_route))
        self.register_buffer("immune_last_means", torch.zeros(5, cfg.d_route))
        self.register_buffer("immune_centered", torch.tensor(False, dtype=torch.bool))
        self.episodic_buffer: List[Tuple[torch.Tensor, int, int]] = []  # (input_ids_1d, prompt_len, orbital_id)
        self.promoted_coreset: List[Tuple[torch.Tensor, int]] = []       # Compact prior-gen anchor episodes (FM-16)

        self._init_proton_weights()
        self.register_load_state_dict_post_hook(self._post_load_retie_weights)

    @staticmethod
    def _post_load_retie_weights(module: "NativeValenceShell", _incompatible: Any) -> None:
        module.lm_head.weight = module.embed_tokens.weight

    def _apply(self, fn):
        super()._apply(fn)
        dev = self.embed_tokens.weight.device
        if dev.type != "meta":
            if self._vacuum_vecs is not None:
                self._vacuum_vecs = self._vacuum_vecs.to(device=dev, dtype=torch.float32)
            for oid, lst in list(self._orbital_subprotos.items()):
                self._orbital_subprotos[oid] = [(v.to(device=dev, dtype=torch.float32), lam, phi) for v, lam, phi in lst]
            for oid, lst in list(self._orbital_samples.items()):
                self._orbital_samples[oid] = [v.to(device=dev, dtype=torch.float32) for v in lst]
            # Keep RoPE buffers strictly in fp32 so .to(bfloat16) never quantizes rotary phases!
            if self.rope_cos.dtype != torch.float32:
                self._rebuild_rope_cache(self.cfg.max_seq_len, dev)
        return self

    def get_extra_state(self) -> Dict[str, Any]:
        return {
            "orbital_subprotos": {
                int(k): [(v.detach().cpu(), float(lam), float(phi)) for v, lam, phi in lst]
                for k, lst in self._orbital_subprotos.items()
            },
            "orbital_samples": {
                int(k): [v.detach().cpu() for v in lst]
                for k, lst in self._orbital_samples.items()
            },
            "vacuum_vecs": self._vacuum_vecs.detach().cpu() if self._vacuum_vecs is not None else None,
            "episodic_buffer": [(ids.detach().cpu(), int(pl), int(oid)) for ids, pl, oid in self.episodic_buffer],
            "promoted_coreset": [(ids.detach().cpu(), int(pl)) for ids, pl in self.promoted_coreset],
        }

    def set_extra_state(self, state: Dict[str, Any]) -> None:
        if not state:
            return
        dev = self.embed_tokens.weight.device
        self._orbital_subprotos = {
            int(k): [(v.to(device=dev, dtype=torch.float32), float(lam), float(phi)) for v, lam, phi in lst]
            for k, lst in state.get("orbital_subprotos", {}).items()
        }
        self._orbital_samples = {
            int(k): [v.to(device=dev, dtype=torch.float32) for v in lst]
            for k, lst in state.get("orbital_samples", {}).items()
        }
        vv = state.get("vacuum_vecs")
        self._vacuum_vecs = vv.to(device=dev, dtype=torch.float32) if isinstance(vv, torch.Tensor) else None
        self.episodic_buffer = [(ids.detach().cpu(), int(pl), int(oid)) for ids, pl, oid in state.get("episodic_buffer", [])]
        self.promoted_coreset = [(ids.detach().cpu(), int(pl)) for ids, pl in state.get("promoted_coreset", [])]

    def _rebuild_rope_cache(self, max_len: int, device: torch.device) -> None:
        head_dim = self.cfg.d_model // self.cfg.n_heads
        inv_freq = 1.0 / (self.cfg.rope_theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
        t = torch.arange(max_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.repeat_interleave(freqs, 2, dim=-1)
        self.rope_cos = emb.cos()[None, None, :, :]
        self.rope_sin = emb.sin()[None, None, :, :]

    def _init_proton_weights(self) -> None:
        if self.embed_tokens.weight.is_meta:
            return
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

    def shell_parameters(self, orbital_idx: Optional[int] = None, include_reflex: bool = True) -> List[nn.Parameter]:
        if orbital_idx is not None:
            orb = self.orbitals[orbital_idx]
            p_orb = list(orb.parameters()) if include_reflex else (list(orb.down.parameters()) + list(orb.up.parameters()))
            return p_orb + [self.engram.tables]
        return list(self.orbitals.parameters()) + [self.engram.tables]

    def freeze_proton(self) -> None:
        """Lock Native Proton weights before online continual-learning phase."""
        for p in self.proton_parameters():
            p.requires_grad_(False)
        self.proton_frozen.fill_(True)

    def _get_rope(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.rope_cos.size(2):
            self._rebuild_rope_cache(max(seq_len, self.cfg.max_seq_len), device)
        return (
            self.rope_cos[:, :, :seq_len, :].to(device=device, dtype=torch.float32),
            self.rope_sin[:, :, :seq_len, :].to(device=device, dtype=torch.float32),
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
            # Center by vacuum_mean and project out top-k neutral/boilerplate directions via SVD.
            # Smooth excess-salience weighting avoids 1-token BPE collapse and mode-switch jumps.
            centered = tok_feat - self.vacuum_mean.float().view(1, 1, -1)
            vb = self.vacuum_basis.float()  # (d, k)
            perp = centered - torch.matmul(torch.matmul(centered, vb), vb.transpose(0, 1))
            salience = perp.norm(dim=-1).clamp(min=1e-4)  # (B, Tw)
            thresh = float(self.vacuum_salience_thresh.item())
            excess = F.relu(salience - thresh)
            # Soft excess^2 + small baseline keeps multi-token prompts smooth even in high-d BPE
            w_num = excess * excess + 0.02 * (salience * salience)
            w = w_num / w_num.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            return (perp * w.unsqueeze(-1)).sum(dim=1)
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
    def compute_isotropy_loss(route_vec: torch.Tensor, gamma: float = 0.85) -> torch.Tensor:
        """Dimension-invariant VICReg variance + covariance decorrelation loss on unit-sphere route vectors.

        Rescales unit-sphere vectors by sqrt(d) so isotropic per-coordinate std == 1.0 regardless of
        d_route (64, 192, 256, 512), making gamma=0.85 achievable and covariance loss scale-invariant.
        """
        bsz, d = route_vec.shape
        if bsz < 2:
            return route_vec.new_zeros((), dtype=torch.float32)
        z = route_vec.float() * math.sqrt(float(d))
        z_c = z - z.mean(dim=0, keepdim=True)
        std = torch.sqrt(z_c.var(dim=0, unbiased=False) + 1e-4)
        var_loss = F.relu(gamma - std).mean()
        cov = (z_c.transpose(0, 1) @ z_c) / float(max(1, bsz - 1))
        off_diag = cov - torch.diag(torch.diag(cov))
        cov_loss = (off_diag * off_diag).sum() / float(max(1, d * (d - 1)))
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
        r1_sup_weight: float = 1.0,
        mid_sup_weight: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pure static-shape XLA/TPU pretraining forward pass (ZERO `.item()` host syncs!).

        Trains Prelude + Recurrent Resonance Core + Coda + co-trained `route_proj` isotropy
        end-to-end with fixed recurrence depth `recurrence_steps` and optional truncated BPTT.
        Always keeps gradients live on supervised exit steps (even if r < no_grad_steps) and
        normalizes exit loss weights cleanly so R=1, R=mid, and R=R_train are 100% fairly calibrated.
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
        mid_idx = (r_steps // 2) - 1 if (mid_sup_weight > 0.0 and r_steps >= 4) else -1

        e_n = self.prelude_norm(e)
        s: Optional[torch.Tensor] = None
        r1_logits: Optional[torch.Tensor] = None
        mid_logits: Optional[torch.Tensor] = None
        for r in range(r_steps):
            step_vec = self.step_embed.weight[r].to(e_n.dtype).view(1, 1, -1)
            is_r1_exit = (r == 0 and r1_sup_weight > 0.0 and r_steps >= 2)
            is_mid_exit = (r == mid_idx and mid_idx > 0)
            if r < no_grad_steps and not (is_r1_exit or is_mid_exit):
                with torch.no_grad():
                    u = e_n if s is None else self.input_adapter(torch.cat([self.core_in_norm(s), e_n], dim=-1))
                    u = u + step_vec
                    s_cur = u
                    for blk in self.core:
                        s_cur = blk(s_cur, cos, sin)
                s = s_cur.detach()
            else:
                s_in = s.detach() if (r < no_grad_steps and s is not None) else s
                u = e_n if s_in is None else self.input_adapter(torch.cat([self.core_in_norm(s_in), e_n], dim=-1))
                u = u + step_vec
                s_cur = u
                for blk in self.core:
                    s_cur = blk(s_cur, cos, sin)
                if is_r1_exit:
                    h_r1 = s_cur
                    for blk in self.coda:
                        h_r1 = blk(h_r1, cos, sin)
                    r1_logits = self.lm_head(self.final_norm(h_r1))
                if is_mid_exit:
                    h_mid = s_cur
                    for blk in self.coda:
                        h_mid = blk(h_mid, cos, sin)
                    mid_logits = self.lm_head(self.final_norm(h_mid))
                s = s_cur.detach() if r < no_grad_steps else s_cur

        assert s is not None
        h = s
        for blk in self.coda:
            h = blk(h, cos, sin)
        logits = self.lm_head(self.final_norm(h))

        shift_labels = labels[:, 1:].reshape(-1)
        lm_loss = F.cross_entropy(
            logits[:, :-1, :].reshape(-1, logits.size(-1)).float(),
            shift_labels,
            ignore_index=-100,
        )
        ce_sum = lm_loss
        w_sum = 1.0
        if r1_logits is not None and r1_sup_weight > 0.0:
            r1_loss = F.cross_entropy(
                r1_logits[:, :-1, :].reshape(-1, r1_logits.size(-1)).float(),
                shift_labels,
                ignore_index=-100,
            )
            ce_sum = ce_sum + float(r1_sup_weight) * r1_loss
            w_sum += float(r1_sup_weight)
        if mid_logits is not None and mid_sup_weight > 0.0:
            mid_loss = F.cross_entropy(
                mid_logits[:, :-1, :].reshape(-1, mid_logits.size(-1)).float(),
                shift_labels,
                ignore_index=-100,
            )
            ce_sum = ce_sum + float(mid_sup_weight) * mid_loss
            w_sum += float(mid_sup_weight)

        total_loss = (ce_sum / w_sum) + float(iso_weight) * iso_loss
        return total_loss, lm_loss.detach(), iso_loss.detach(), route_vec.detach()

    @torch.no_grad()
    def _extract_immune_record(self, input_ids: torch.Tensor) -> Dict[str, Any]:
        """Extract 5-stage d_route trajectory + 6-float predictive dynamics for TwoSignalCytokineGate."""
        x = input_ids.unsqueeze(0) if input_ids.ndim == 1 else input_ids[:1]
        x = x.to(self.embed_tokens.weight.device)
        seq_len = x.size(1)
        if seq_len < 1:
            raise ValueError("input_ids must have seq_len >= 1")
        if seq_len > self.cfg.max_seq_len:
            x = x[:, : self.cfg.max_seq_len]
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
        h_normed = self.final_norm(h)
        logits = self.lm_head(h_normed).float()

        # Compute Prelude vacuum-salience token weights blended with mild uniform + answer-tail support
        # so semantic anchor stages (s2, h_normed) cancel shared WH-templates while keeping 1-token answers alive (FM-12)!
        w_sal: Optional[torch.Tensor] = None
        if bool(self.vacuum_calibrated.item()) and seq_len >= 2:
            e_n_tok = F.normalize(e[0].float(), dim=-1, eps=1e-6)
            r_n_tok = F.normalize(emb_raw[0].float(), dim=-1, eps=1e-6)
            tok_f = F.normalize(0.55 * r_n_tok + 0.45 * e_n_tok, dim=-1, eps=1e-6)
            cent_f = tok_f - self.vacuum_mean.to(x.device).float().unsqueeze(0)
            vb_f = self.vacuum_basis.to(x.device).float()
            perp_f = cent_f - torch.matmul(torch.matmul(cent_f, vb_f), vb_f.transpose(0, 1))
            sal_f = perp_f.norm(dim=-1).clamp(min=1e-4)
            exc_f = F.relu(sal_f - float(self.vacuum_salience_thresh.item()))
            wn_f = exc_f * exc_f + 0.02 * (sal_f * sal_f)
            w_pure = wn_f / wn_f.sum().clamp(min=1e-6)
            w_tail = torch.zeros_like(w_pure)
            w_tail[max(0, seq_len - 2) :] = 1.0 / float(min(2, seq_len))
            w_sal = 0.70 * w_pure + 0.15 * w_tail + 0.15 / float(seq_len)  # (T,)

        stages = [emb_raw, e, s1, s2, h_normed]
        layer_means: Dict[int, torch.Tensor] = {}
        layer_lasts: Dict[int, torch.Tensor] = {}
        w_rp = self.route_proj.weight.dtype
        use_center = bool(self.immune_centered.item())
        for idx, st in enumerate(stages):
            proj = self.route_proj(st[0].to(w_rp)).float()  # (T, d_route)
            mu_s = self.immune_stage_means[idx].to(x.device).float() if use_center else 0.0
            mu_l = self.immune_last_means[idx].to(x.device).float() if use_center else 0.0
            if w_sal is not None and idx >= 3:
                pooled_s = (proj * w_sal.unsqueeze(-1)).sum(dim=0)
            else:
                pooled_s = proj.mean(dim=0)
            layer_means[idx] = pooled_s - mu_s
            layer_lasts[idx] = proj[-1] - mu_l

        # 6-float token-level predictive dynamics: [mean_nll, std_nll, max_nll, mean_ent, std_ent, adj_repeat]
        if seq_len >= 2:
            sh_l = logits[0, :-1, :]
            sh_y = x[0, 1:]
            nlls = F.cross_entropy(sh_l, sh_y, reduction="none")
            probs = F.softmax(sh_l, dim=-1)
            ents = -(probs * torch.log(probs.clamp(min=1e-9))).sum(dim=-1)
            ent_mean = float(ents.mean().item())
            ent_std = float(ents.std(unbiased=False).item())
            # FM-11: Quadratic periodic bigram redundancy weighted by lexical diversity (no fragile CV division!).
            # Strictly 0.0 on structured JSON/CSV (raw_rep^2 * (1-uniq) <= 0.126) while catching ALL periodic spam/floods (>= 0.405)!
            max_lag = max(2, seq_len - max(4, seq_len // 4) + 1) if seq_len >= 8 else seq_len
            if seq_len >= 4:
                raw_rep = max(
                    float(((x[0, k:-1] == x[0, : -k - 1]) & (x[0, k + 1 :] == x[0, 1:-k])).float().mean().item())
                    for k in range(1, max(2, max_lag - 1))
                )
            else:
                raw_rep = float((x[0, 1:] == x[0, :-1]).float().mean().item())
            uniq_ratio = float(x[0].unique().numel()) / float(seq_len)
            adj_rep = max(0.0, (raw_rep * raw_rep) * (1.0 - uniq_ratio) - 0.24)
            pred_stats = torch.tensor(
                [
                    float(nlls.mean().item()),
                    float(nlls.std(unbiased=False).item()),
                    float(nlls.max().item()),
                    ent_mean,
                    ent_std,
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
        if not self.immune_gate._is_calibrated:
            raise RuntimeError("Call calibrate_vacuum() with >= 8 neutral samples before register_hygiene_anchor().")
        was_train = self.training
        self.eval()
        self.immune_gate.register_anchor(self._extract_immune_record(input_ids))
        if was_train:
            self.train()

    @torch.no_grad()
    def calibrate_vacuum(self, neutral_ids_list: Sequence[torch.Tensor]) -> None:
        """Record native vector-space centered SVD vacuum basis, neutral route coordinates, and Cytokine Gate."""
        tok_vecs = []
        seq_pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        flat_ids: List[torch.Tensor] = []
        was_train = self.training
        self.eval()
        for ids in neutral_ids_list:
            x = ids.unsqueeze(0) if ids.ndim == 1 else ids
            x = x.to(self.embed_tokens.weight.device)
            if x.size(1) > self.cfg.max_seq_len:
                x = x[:, : self.cfg.max_seq_len]
            cos, sin = self._get_rope(x.size(1), x.device, self.embed_tokens.weight.dtype)
            emb_raw = self.embed_tokens(x)
            e = emb_raw
            for blk in self.prelude:
                e = blk(e, cos, sin)
            for b_i in range(x.size(0)):
                ei, eri = e[b_i : b_i + 1], emb_raw[b_i : b_i + 1]
                seq_pairs.append((ei, eri))
                flat_ids.append(x[b_i])
                e_n = F.normalize(ei[0].float(), dim=-1, eps=1e-6)
                r_n = F.normalize(eri[0].float(), dim=-1, eps=1e-6)
                tok_vecs.append(F.normalize(0.55 * r_n + 0.45 * e_n, dim=-1, eps=1e-6))
        if tok_vecs:
            all_toks = torch.cat(tok_vecs, dim=0).float()
            mu_v = all_toks.mean(dim=0)
            self.vacuum_mean.copy_(mu_v.to(self.vacuum_mean.dtype))
            # Center before SVD and cap k_use <= N//2 so basis never over-spans small calibration sets
            centered = all_toks - mu_v.unsqueeze(0)
            k_cap = int(self.vacuum_basis.size(1))
            _, _, vh = torch.linalg.svd(centered, full_matrices=False)
            k_use = min(k_cap, max(1, min(vh.size(0), all_toks.size(0) // 2)))
            basis = torch.zeros_like(self.vacuum_basis, dtype=torch.float32)
            basis[:, :k_use] = vh[:k_use].transpose(0, 1)
            self.vacuum_basis.copy_(basis.to(self.vacuum_basis.dtype))
            perp_vac = centered - torch.matmul(torch.matmul(centered, basis), basis.transpose(0, 1))
            vac_sal = perp_vac.norm(dim=-1)
            self.vacuum_salience_thresh.fill_(float(torch.quantile(vac_sal, q=0.75).item()))
            self.vacuum_calibrated.fill_(True)
            vac_r = [self._compute_route_vec(ei, emb_raw=eri)[0] for ei, eri in seq_pairs]
            self._vacuum_vecs = torch.stack(vac_r, dim=0)
            self.engram.calibrate_neutral(self._vacuum_vecs)
            # Calibrate neutral stage means (cancels shared WH-question DC bias, FM-12!) + TwoSignalCytokineGate
            if len(flat_ids) >= 8:
                self.immune_centered.fill_(False)
                raw_recs = [self._extract_immune_record(ids_i) for ids_i in flat_ids[:128]]
                for st_idx in range(5):
                    st_mu = torch.stack([r["layer_means"][st_idx] for r in raw_recs], dim=0).mean(dim=0)
                    lt_mu = torch.stack([r["layer_lasts"][st_idx] for r in raw_recs], dim=0).mean(dim=0)
                    self.immune_stage_means[st_idx].copy_(st_mu.to(self.immune_stage_means.dtype))
                    self.immune_last_means[st_idx].copy_(lt_mu.to(self.immune_last_means.dtype))
                self.immune_centered.fill_(True)
                imm_recs = [
                    {
                        "layer_means": {i: r["layer_means"][i] - self.immune_stage_means[i].to(r["layer_means"][i].device).float() for i in range(5)},
                        "layer_lasts": {i: r["layer_lasts"][i] - self.immune_last_means[i].to(r["layer_lasts"][i].device).float() for i in range(5)},
                        "pred_stats": r["pred_stats"],
                    }
                    for r in raw_recs
                ]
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
        lazy_rout = None
        lazy_phi = None
        for m_id in torch.where(self.active_mask)[0].tolist():
            sub_list = self._orbital_subprotos.get(m_id, [])
            if sub_list:
                best_m = torch.full((bsz,), -1e9, device=dev, dtype=torch.float32)
                for sk_vec, sk_lam, sk_phi in sub_list:
                    cos_s = torch.matmul(qn, sk_vec.to(dev).float()).clamp(-1.0, 1.0)
                    r_s = torch.sqrt(torch.clamp(2.0 * (1.0 - cos_s), min=0.0) + 1e-12)
                    e_s = self.router.yukawa_energy(r_s, torch.tensor(sk_lam, device=dev, dtype=torch.float32))
                    best_m = torch.maximum(best_m, e_s - sk_phi)
                margins[:, m_id] = best_m
            else:
                if lazy_rout is None:
                    lazy_rout = self.router(qn)
                    _, _, lazy_phi = self.router._get_eval_tensors()
                margins[:, m_id] = lazy_rout.energies[:, m_id].float() - lazy_phi[m_id]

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
        elif (
            is_training
            and train_target is not None
            and 0 <= train_target < m_max
            and bool(self.active_mask[train_target].item())
            and float(alpha[:, train_target].mean().item()) < 0.25
        ):
            alpha = torch.zeros_like(alpha)
            alpha[:, train_target] = 1.0
            alpha_0 = torch.zeros(bsz, device=dev, dtype=torch.float32)

        # Elementwise OOD zeroing preserving exact probability conservation sum(alpha) + alpha_0 == 1.0
        if not is_training:
            ood_mask = alpha_0 > 0.35
            if ood_mask.any():
                alpha = torch.where(ood_mask.unsqueeze(-1), torch.zeros_like(alpha), alpha)
                alpha_0 = torch.where(ood_mask, torch.ones_like(alpha_0), alpha_0)

        mean_a0 = float(alpha_0.mean().item())
        if mean_a0 >= 0.999:
            state = "proton_fallback"
        elif mean_a0 > 0.35:
            state = "domain_ood_unknown"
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
        shell_start: int = 0,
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
            # When dynamically re-routing mid-stream (shell_start > 0), mask shell injection strictly to
            # the active segment [shell_start:] so prior-turn tokens stay pure Frozen Proton!
            if shell_start > 0:
                pos_mask = (torch.arange(sf.size(1), device=sf.device) >= int(shell_start)).view(1, -1, 1).float()
                shell_delta = shell_delta * pos_mask
            s = (sf + shell_delta).to(s.dtype)
        return s

    def _run_coda(
        self,
        s: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        alpha: Optional[torch.Tensor] = None,
        use_reflex: bool = False,
        last_token_only: bool = False,
        filter_valid_reflex: bool = True,
    ) -> torch.Tensor:
        h = s
        for blk in self.coda:
            h = blk(h, cos, sin)
        if last_token_only:
            h = h[:, -1:, :]
        if use_reflex and alpha is not None and float(alpha.abs().max().item()) > 0.0:
            hf = h.float()
            ref_delta = torch.zeros_like(hf)
            valid_m = (self.active_mask & self.orbital_reflex_valid) if filter_valid_reflex else self.active_mask
            sel = torch.where((alpha > 0.0).any(dim=0) & valid_m)[0]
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
        engram_dropout_override: Optional[float] = None,
        use_reflex_override: Optional[bool] = None,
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
            eff_eng_drop = float(engram_dropout_override) if engram_dropout_override is not None else (0.50 if self.training else 0.0)
            eng_emb = self.engram.fetch_embedding(
                route_vec,
                alpha,
                engram_dropout=eff_eng_drop,
                training=self.training and (eff_eng_drop > 0.0),
                require_seen_gate=not self.training,
                min_head_matches=max(2, self.cfg.engram_heads // 4),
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

        # Track LRU usage on inference hits (FM-06: prevents Slot-0 assassination thrashing!)
        if not self.training and route["state"] == "shell_known":
            with torch.no_grad():
                self._usage_clock.add_(1)
                top_hits = alpha.argmax(dim=-1)
                for h_i in top_hits.unique().tolist():
                    if float(alpha[:, h_i].max().item()) > 0.15:
                        self.orbital_last_used[int(h_i)].copy_(self._usage_clock)

        # 3. Adaptive Latent Resonance Core
        r_budget = int(recurrence_steps if recurrence_steps is not None else self.cfg.default_train_recurrence)
        r_budget = max(1, min(r_budget, self.cfg.max_recurrence))
        bptt_k = max(1, min(self.cfg.bptt_steps, r_budget))
        no_grad_steps = max(0, r_budget - bptt_k) if (self.training and not adaptive_halt) else 0

        s: Optional[torch.Tensor] = None
        steps_taken = 0
        halt_reason = "budget"
        deltas_trace: List[float] = []

        # Normalized active-orbital checks (FM-01, FM-03, FM-05):
        # - Every active orbital (alpha > 0.15) must have valid myelin >= 0.75 (never average unnormalized alpha*myelin!)
        # - Reflex-only orbitals (dendritic or workspace-reclaimed) execute cleanly at R=1 even if adaptive_halt=False!
        active_sel_mask = (alpha > 0.15) & self.active_mask.view(1, -1)
        has_active_orb = bool(active_sel_mask.any().item())
        all_active_myelin = (
            has_active_orb
            and route["state"] == "shell_known"
            and bool(
                (
                    (~active_sel_mask)
                    | ((self.orbital_myelin.view(1, -1) >= 0.75) & self.orbital_reflex_valid.view(1, -1))
                ).all().item()
            )
        )
        all_active_reflex_only = (
            has_active_orb
            and route["state"] == "shell_known"
            and bool(((~active_sel_mask) | self.orbital_reflex_only.view(1, -1)).all().item())
        )
        any_active_reflex_valid = bool((active_sel_mask & self.orbital_reflex_valid.view(1, -1)).any().item())

        myelin_reflex = (not self.training) and (
            all_active_reflex_only or (adaptive_halt and all_active_myelin)
        )
        eff_budget = 1 if (all_active_reflex_only and not self.training) else r_budget
        if all_active_reflex_only and not self.training:
            halt_reason = "myelin_reflex_R1"

        prev_probs: Optional[torch.Tensor] = None
        for r in range(eff_budget):
            s_prev = s
            if self.training and r < no_grad_steps:
                with torch.no_grad():
                    s = self._run_core_step(e, s_prev, r, cos, sin, alpha, engram_delta, shell_start=prompt_start)
                s = s.detach()
            else:
                s = self._run_core_step(e, s_prev, r, cos, sin, alpha, engram_delta, shell_start=prompt_start)
            steps_taken = r + 1

            if return_telemetry and s_prev is not None:
                with torch.no_grad():
                    d_rel = float(((s.float() - s_prev.float()).norm(dim=-1) / (s.float().norm(dim=-1) + 1e-6)).mean().item())
                    deltas_trace.append(round(d_rel, 4))

            # High-Entropy System-2 Bailout for Myelinated Reflex (FM-03!):
            # At r=0, check 1-token reflex entropy; halt at R=1 ONLY if confident, else escalate seamlessly to System-2!
            if myelin_reflex and not all_active_reflex_only and steps_taken == 1:
                with torch.no_grad():
                    ref_probe = self._run_coda(s, cos, sin, alpha=alpha, use_reflex=True, last_token_only=True)[:, -1, :].float()
                    ref_probs = F.softmax(ref_probe, dim=-1)
                    ref_ent = -(ref_probs * torch.log(ref_probs.clamp(min=1e-9))).sum(dim=-1)
                    bailout_tol = max(0.85, 2.5 * float(self.cfg.halt_entropy_tol))
                    if bool((ref_ent < bailout_tol).all().item()) or eff_budget == 1:
                        halt_reason = "myelin_reflex_R1"
                        break
                    # Uncertain edge case on myelinated orbital -> escalate to System-2 (R=2..r_budget)!
                    halt_reason = "reflex_escalated_S2"
                    prev_probs = ref_probs
                    continue

            # System-2 Predictive Fixed-Point Convergence Halting
            # Uses last_token_only=True so lm_head projects ONLY 1 position instead of all seq_len tokens!
            # Always checks two consecutive steps (prev_probs is not None) so multi-hop step-aligned
            # queries never prematurely exit at R=1 when hop-1 is locally confident!
            if adaptive_halt and not self.training and not all_active_reflex_only and steps_taken < eff_budget:
                with torch.no_grad():
                    probe_logits = self._run_coda(s, cos, sin, last_token_only=True)[:, -1, :].float()
                    probs = F.softmax(probe_logits, dim=-1)
                    ent = -(probs * torch.log(probs.clamp(min=1e-9))).sum(dim=-1)
                    if prev_probs is not None:
                        tv_dist = 0.5 * (probs - prev_probs).abs().sum(dim=-1)
                        if bool(((tv_dist < self.cfg.halt_delta_tol) & (ent < self.cfg.halt_entropy_tol)).all().item()):
                            halt_reason = f"converged_R{steps_taken}"
                            break
                    prev_probs = probs

        assert s is not None
        # Strict FM-01 gating: use_reflex fires ONLY if orbital_reflex_valid is True (zero zombie reflex!)
        if use_reflex_override is not None:
            use_reflex = bool(use_reflex_override)
            filter_vr = False
        else:
            use_reflex = (steps_taken == 1) and any_active_reflex_valid and (float(alpha.abs().max().item()) > 0.0)
            filter_vr = True
        logits = self._run_coda(s, cos, sin, alpha=alpha, use_reflex=use_reflex, filter_valid_reflex=filter_vr)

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
        answer_positions: Optional[torch.Tensor] = None,
        step_grad_decay: float = 1.0,
    ) -> List[torch.Tensor]:
        """Return Coda logits at every recurrence step r = 1..R (zero CoT tokens; dense iterative supervision).

        When `answer_positions` (shape `(B,)`) is provided, projects ONLY `h[b, answer_positions[b]]`
        through `final_norm + lm_head`, returning `(B, V)` per step (saving ~97% lm_head FLOPs!).
        `step_grad_decay < 1.0` damps opposing downstream gradients onto earlier latent states s_r
        while preserving live 1-hop credit assignment.
        """
        bsz, seq_len = input_ids.shape
        r_steps = max(1, min(int(recurrence_steps), self.cfg.max_recurrence))
        cos, sin = self._get_rope(seq_len, input_ids.device, self.embed_tokens.weight.dtype)
        e = self.embed_tokens(input_ids)
        for blk in self.prelude:
            e = blk(e, cos, sin)
        e_n = self.prelude_norm(e)
        b_idx = torch.arange(bsz, device=input_ids.device) if answer_positions is not None else None
        s: Optional[torch.Tensor] = None
        step_logits: List[torch.Tensor] = []
        decay = float(step_grad_decay)
        for r in range(r_steps):
            if s is None:
                u = e_n
            else:
                s_in = s if decay >= 1.0 else (decay * s + (1.0 - decay) * s.detach())
                u = self.input_adapter(torch.cat([self.core_in_norm(s_in), e_n], dim=-1))
            u = u + self.step_embed.weight[r].to(u.dtype).view(1, 1, -1)
            s = u
            for blk in self.core:
                s = blk(s, cos, sin)
            if answer_positions is not None and b_idx is not None:
                h = s
                for blk in self.coda:
                    h = blk(h, cos, sin)
                h_sel = h[b_idx, answer_positions, :]
                step_logits.append(self.lm_head(self.final_norm(h_sel)))
            else:
                step_logits.append(self._run_coda(s, cos, sin))
        return step_logits

    def _extract_prompt_route_and_tokens(
        self,
        ids: torch.Tensor,
        prompt_end: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single Prelude pass returning `(route_vec, u_tok, w_sal)` for Cross-Prompt Resonant Core extraction."""
        dev = self.embed_tokens.weight.device
        x = (ids.unsqueeze(0) if ids.ndim == 1 else ids[:1]).to(dev)
        if x.size(1) > self.cfg.max_seq_len:
            x = x[:, : self.cfg.max_seq_len]
        hi = x.size(1) if prompt_end is None else min(int(prompt_end), x.size(1))
        hi = max(1, hi)
        cos, sin = self._get_rope(x.size(1), dev, self.embed_tokens.weight.dtype)
        emb_raw = self.embed_tokens(x)
        e = emb_raw
        for blk in self.prelude:
            e = blk(e, cos, sin)
        rv = self._compute_route_vec(e, emb_raw=emb_raw, prompt_end=hi)[0].float()
        e_sub = e[0, :hi, :].float()
        r_sub = emb_raw[0, :hi, :].float()
        tok_feat = F.normalize(0.55 * F.normalize(r_sub, dim=-1, eps=1e-6) + 0.45 * F.normalize(e_sub, dim=-1, eps=1e-6), dim=-1, eps=1e-6)
        if bool(self.vacuum_calibrated.item()):
            centered = tok_feat - self.vacuum_mean.to(dev).float().unsqueeze(0)
            basis = self.vacuum_basis.to(dev).float()
            perp = centered - torch.matmul(torch.matmul(centered, basis), basis.transpose(0, 1))
            sal = perp.norm(dim=-1).clamp(min=1e-4)
            thresh = float(self.vacuum_salience_thresh.item())
            excess = F.relu(sal - thresh)
            w_sal = excess * excess + 0.02 * (sal * sal)
            u_tok = F.normalize(self.route_proj(perp.to(self.route_proj.weight.dtype)).float(), dim=-1, eps=1e-6)
        else:
            w_sal = torch.ones(hi, device=dev, dtype=torch.float32)
            u_tok = F.normalize(self.route_proj(tok_feat.to(self.route_proj.weight.dtype)).float(), dim=-1, eps=1e-6)
        return rv, u_tok, w_sal

    @torch.no_grad()
    def _compute_resonant_prototype(
        self,
        token_packs: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    ) -> Optional[torch.Tensor]:
        """Extract pure vector-space Cross-Prompt Resonant Core (shared entity/skill, zero regex).

        Across M >= 2 domain prompts, each token's resonance score is its mean max cosine similarity
        to tokens in the OTHER M-1 prompts. Shared entity/skill motifs resonate (~0.9-1.0) while
        single-question predicates cancel out (~0.1), cleanly separating paraphrases from entity swaps!
        """
        m_cnt = len(token_packs)
        if m_cnt < 2:
            return None
        dev = self.embed_tokens.weight.device
        weighted_vecs: List[torch.Tensor] = []
        max_resonances: List[float] = []
        for i in range(m_cnt):
            ui, wi = token_packs[i]
            ui = ui.to(dev).float()
            wi = wi.to(dev).float()
            res = torch.zeros(ui.size(0), device=dev, dtype=torch.float32)
            for j in range(m_cnt):
                if j == i:
                    continue
                uj = token_packs[j][0].to(dev).float()
                res = res + F.relu((ui @ uj.transpose(0, 1)).max(dim=-1).values)
            res = res / float(m_cnt - 1)
            max_resonances.append(float(res.max().item()))
            w_res = (res.pow(4)) * wi
            w_sum = float(w_res.sum().item())
            if w_sum > 1e-8:
                weighted_vecs.append((ui * w_res.unsqueeze(-1)).sum(dim=0) / w_sum)
        if len(weighted_vecs) < 2:
            return None
        if (sum(max_resonances) / float(len(max_resonances))) < 0.45:
            return None
        return F.normalize(torch.stack(weighted_vecs, dim=0).mean(dim=0), dim=-1, eps=1e-6)

    # --------------------------------------------------------------------------
    # Multi-Prototype Sub-Key Calibration (Resonant Entity-Invariant + Swap-Strict!)
    # --------------------------------------------------------------------------
    @torch.no_grad()
    def _add_multi_prototypes(
        self,
        orbital_idx: int,
        vecs: List[torch.Tensor],
        skill_mode: bool = False,
        strict_subprotos: bool = False,
        resonant_proto: Optional[torch.Tensor] = None,
    ) -> None:
        """Store vacuum-calibrated Yukawa balls supporting BOTH paraphrases and swap blocking.

        - Default (`strict_subprotos=False`, `M >= 2`, `resonant_proto` coherent): builds a single
          Cross-Prompt Resonant Core ball that reinforces the shared entity/skill and cancels
          orthogonal single-question predicates, opening a wide margin between paraphrases and swaps.
        - `strict_subprotos=True`: keeps tight per-fact balls (`cos >= 0.88`) when 1 orbital explicitly
          packs multiple distinct entities under a shared tag.
        - `skill_mode=True`: forms 1 unified domain ball covering unseen inputs of a procedural skill.
        """
        if not vecs:
            return
        dev = self.embed_tokens.weight.device
        existing = list(self._orbital_subprotos.get(orbital_idx, []))
        pts = [F.normalize(v.detach().to(dev).float(), dim=-1, eps=1e-6) for v in vecs]

        q_vac = (
            F.normalize(self._vacuum_vecs.to(dev).float(), dim=-1, eps=1e-6)
            if (self._vacuum_vecs is not None and self._vacuum_vecs.numel() > 0)
            else None
        )

        used_resonant = False
        if resonant_proto is not None and not strict_subprotos and len(pts) >= 2:
            rp = F.normalize(resonant_proto.detach().to(dev).float(), dim=-1, eps=1e-6)
            st_all = torch.stack(pts, dim=0)
            r_tr_max = float(torch.sqrt(torch.clamp(2.0 * (1.0 - torch.matmul(st_all, rp)), min=0.0) + 1e-12).max().item())
            if q_vac is not None:
                r_vac_rp = float(torch.quantile(torch.sqrt(torch.clamp(2.0 * (1.0 - torch.matmul(q_vac, rp)), min=0.0) + 1e-12), q=0.05).item())
            else:
                r_vac_rp = 1.25
            if r_tr_max < 0.88 * r_vac_rp:
                clusters: List[List[torch.Tensor]] = [pts]
                protos_list: List[torch.Tensor] = [rp]
                used_resonant = True

        if not used_resonant:
            if skill_mode:
                clusters = [pts]
            else:
                if strict_subprotos:
                    cluster_cos = 0.995
                elif q_vac is not None and q_vac.size(0) >= 4:
                    sim_v = q_vac @ q_vac.transpose(0, 1)
                    mask_v = ~torch.eye(q_vac.size(0), dtype=torch.bool, device=dev)
                    off_v = sim_v[mask_v]
                    mu_v = float(off_v.mean().item())
                    sd_v = float(off_v.std(unbiased=False).item())
                    cluster_cos = min(0.70, max(0.22, mu_v + 3.0 * sd_v))
                else:
                    cluster_cos = 0.35

                clusters = []
                for pt in pts:
                    placed = False
                    for cl in clusters:
                        cent = F.normalize(torch.stack(cl, dim=0).mean(dim=0), dim=-1, eps=1e-6)
                        if float(torch.dot(pt, cent).item()) >= cluster_cos:
                            cl.append(pt)
                            placed = True
                            break
                    if not placed:
                        clusters.append([pt])
            protos_list = [F.normalize(torch.stack(cl, dim=0).mean(dim=0), dim=-1, eps=1e-6) for cl in clusters]

        # External-only Pauli repulsion: NEVER erect Voronoi walls between sibling questions of the SAME orbital!
        external_protos: List[torch.Tensor] = []
        for other_id, sp_list in self._orbital_subprotos.items():
            if other_id != orbital_idx and bool(self.active_mask[other_id].item()):
                external_protos.extend(v.to(dev).float() for v, _, _ in sp_list)

        gamma_0 = float(self.router.gamma_0.item())
        tau_emit = max(float(self.router.tau_emit), 1e-4)
        k_35 = tau_emit * math.log(1.0 + gamma_0 * (0.65 / 0.35))

        new_subprotos: List[Tuple[torch.Tensor, float, float]] = list(existing)
        for c_idx, (cl, proto) in enumerate(zip(clusters, protos_list)):
            st = torch.stack(cl, dim=0)
            r_cl = torch.sqrt(torch.clamp(2.0 * (1.0 - torch.matmul(st, proto)), min=0.0) + 1e-12)
            r_max_cl = float(r_cl.max().item())

            if q_vac is not None:
                r_v = torch.sqrt(torch.clamp(2.0 * (1.0 - torch.matmul(q_vac, proto)), min=0.0) + 1e-12)
                r_vac_p05 = float(torch.quantile(r_v, q=0.05).item())
            else:
                r_v = None
                r_vac_p05 = 1.20

            if used_resonant:
                # Scale-invariant spread expansion (1.14x intrinsic radius), guaranteed >= r_max_cl + 0.02
                r_cut = max(r_max_cl + 0.02, min(0.83 * r_vac_p05, max(r_max_cl + 0.04, 1.14 * r_max_cl)))
            elif skill_mode:
                r_cut = min(0.82 * r_vac_p05, max(r_max_cl + 0.05, 1.20 * r_max_cl))
            elif strict_subprotos:
                base_singleton = min(0.14, max(0.08, 0.20 * r_vac_p05))
                r_cut = min(0.28, max(base_singleton, r_max_cl + 0.04))
            elif len(cl) >= 2:
                r_cut = min(0.75 * r_vac_p05, max(r_max_cl + 0.04, 1.15 * r_max_cl))
            else:
                r_cut = min(0.55, max(0.22, 0.42 * r_vac_p05))

            # Separate strictly against OTHER active orbitals (or peers only under strict_subprotos)
            peers = list(external_protos)
            if strict_subprotos:
                peers = peers + [op for j, op in enumerate(protos_list) if j != c_idx]
            if peers:
                other_dists = [
                    float(torch.sqrt(torch.clamp(2.0 * (1.0 - torch.dot(proto, op)), min=0.0) + 1e-12).item())
                    for op in peers
                ]
                r_sep = min(other_dists)
                sep_frac = 0.48 if strict_subprotos else 0.78
                r_cut = min(r_cut, max(r_max_cl + 0.02, sep_frac * r_sep))

            sk_lam = max(0.24, r_cut)
            lam_t = torch.tensor(sk_lam, device=dev, dtype=torch.float32)
            # Compensate exact K_35 emission offset so r_cut is the exact alpha_0 == 0.35 boundary
            e_cut = float(self.router.yukawa_energy(torch.tensor(r_cut, device=dev, dtype=torch.float32), lam_t).item())
            sk_phi = max(0.01, e_cut - k_35)
            e_edge = float(self.router.yukawa_energy(torch.tensor(r_max_cl, device=dev, dtype=torch.float32), lam_t).item())
            if r_v is not None:
                vac_hi = float(torch.quantile(self.router.yukawa_energy(r_v, lam_t), q=0.98).item()) + 0.02
                sk_phi = max(sk_phi, min(vac_hi, 0.85 * e_edge))
            replaced = False
            dedup_cos = 0.995 if strict_subprotos else 0.96
            for idx_e, (ev, _, _) in enumerate(new_subprotos):
                if float(torch.dot(proto, ev.to(dev).float()).item()) >= dedup_cos:
                    new_subprotos[idx_e] = (proto, sk_lam, sk_phi)
                    replaced = True
                    break
            if not replaced:
                new_subprotos.append((proto, sk_lam, sk_phi))

        # Nearest-pair compression at capacity (never silent FIFO drop of old entities!)
        while len(new_subprotos) > self.cfg.max_subprotos_per_orbital:
            best_pair = (0, 1)
            best_sim = -2.0
            for i_a in range(len(new_subprotos)):
                for i_b in range(i_a + 1, len(new_subprotos)):
                    sim_ab = float(torch.dot(new_subprotos[i_a][0].to(dev), new_subprotos[i_b][0].to(dev)).item())
                    if sim_ab > best_sim:
                        best_sim = sim_ab
                        best_pair = (i_a, i_b)
            ia, ib = best_pair
            va, la, pa = new_subprotos[ia]
            vb, lb, pb = new_subprotos[ib]
            vm = F.normalize(va.to(dev) + vb.to(dev), dim=-1, eps=1e-6)
            lm = max(la, lb)
            pm = min(pa, pb)
            new_subprotos[ia] = (vm, lm, pm)
            new_subprotos.pop(ib)

        self._orbital_subprotos[orbital_idx] = new_subprotos
        all_pts = ([p.to(dev) for p in self._orbital_samples.get(orbital_idx, [])] + pts)[-64:]
        self._orbital_samples[orbital_idx] = all_pts
        dom_cent = F.normalize(torch.stack(all_pts, dim=0).mean(dim=0), dim=-1, eps=1e-6)
        self.router.keys.data[orbital_idx].copy_(dom_cent.to(self.router.keys.device))
        self.router._invalidate_cache()

    @torch.no_grad()
    def spawn_orbital(
        self,
        init_vecs: List[torch.Tensor],
        skill_mode: bool = False,
        strict_subprotos: bool = False,
        resonant_proto: Optional[torch.Tensor] = None,
    ) -> int:
        free = torch.where(~self.active_mask)[0]
        if len(free) == 0:
            # FM-06: Evict by lowest (utility, last_used) LRU rather than deterministic Slot-0 thrashing!
            best_idx = 0
            best_key = (float("inf"), 10**18)
            for cand in range(self.cfg.max_branches):
                key = (float(self.orbital_utility[cand].item()), int(self.orbital_last_used[cand].item()))
                if key < best_key:
                    best_key = key
                    best_idx = cand
            idx = best_idx
            # Purge dead evicted orbital's episodes so sleep never mixes dead domains into new Orbital idx!
            self.episodic_buffer = [ep for ep in self.episodic_buffer if ep[2] != idx]
        else:
            idx = int(free[0].item())
        self.active_mask[idx] = True
        self.orbitals[idx].reset_zero_init()
        self.orbital_myelin[idx] = 0.0
        self.orbital_utility[idx] = 0.0
        self.orbital_reflex_valid[idx] = False
        self.orbital_reflex_only[idx] = False
        self._usage_clock.add_(1)
        self.orbital_last_used[idx].copy_(self._usage_clock)
        self.engram.clear_branch(idx)
        self._orbital_subprotos[idx] = []
        self._orbital_samples[idx] = []
        self._add_multi_prototypes(
            idx,
            init_vecs,
            skill_mode=skill_mode,
            strict_subprotos=strict_subprotos,
            resonant_proto=resonant_proto,
        )
        return idx

    def _record_episodes_dedup(self, sequences: Sequence[Tuple[torch.Tensor, int]], orb_id: int, max_per_orbital: int = 64) -> None:
        # FM-02: Key strictly by prompt prefix (ids[:p_len], orb_id) so revised answers REPLACE stale ones in-place!
        prompt_to_idx: Dict[Tuple[Tuple[int, ...], int], int] = {}
        for idx_e, (ids_e, pl_e, bid_e) in enumerate(self.episodic_buffer):
            if bid_e == orb_id:
                prompt_to_idx[(tuple(ids_e[:pl_e].tolist()), int(bid_e))] = idx_e
        for ids, p_len in sequences:
            c_ids = ids.detach().cpu()
            pkey = (tuple(c_ids[:p_len].tolist()), int(orb_id))
            if pkey in prompt_to_idx:
                self.episodic_buffer[prompt_to_idx[pkey]] = (c_ids, int(p_len), int(orb_id))
            else:
                prompt_to_idx[pkey] = len(self.episodic_buffer)
                self.episodic_buffer.append((c_ids, int(p_len), int(orb_id)))
        orb_indices = [idx for idx, (_, _, bid) in enumerate(self.episodic_buffer) if bid == orb_id]
        if len(orb_indices) > max_per_orbital:
            drop_set = set(orb_indices[:-max_per_orbital])
            self.episodic_buffer = [ep for idx, ep in enumerate(self.episodic_buffer) if idx not in drop_set]

    # --------------------------------------------------------------------------
    # Step 3B — Reversible Demyelination & Wrong-Habit Erasure (FM-01, FM-02, FM-04)
    # --------------------------------------------------------------------------
    @torch.no_grad()
    def demyelinate_orbital(
        self,
        orbital_idx: int,
        evict_prompt_ids: Optional[Sequence[torch.Tensor]] = None,
    ) -> Dict[str, Any]:
        """Erase wrong/outdated System-1 reflex habit & restore full System-2 plasticity on `orbital_idx`.

        - Zeroes `orbitals[orbital_idx].reflex_up` (and re-inits `reflex_down`) so stale R=1 habits vanish.
        - Clears `orbital_myelin`, `orbital_reflex_valid`, and `orbital_reflex_only`.
        - Clears targeted SimHash Engram slots (or entire branch if `evict_prompt_ids` is None).
        - Evicts contradicted episodes from `episodic_buffer` so future sleep never re-distills old habits.
        """
        if not (0 <= orbital_idx < self.cfg.max_branches) or not bool(self.active_mask[orbital_idx].item()):
            return {"orbital": orbital_idx, "demyelinated": False, "reason": "inactive"}
        orb = self.orbitals[orbital_idx]
        nn.init.kaiming_uniform_(orb.reflex_down.weight, a=math.sqrt(5))
        nn.init.zeros_(orb.reflex_down.bias)
        nn.init.zeros_(orb.reflex_up.weight)
        # Re-wake Core down.weight if previously zeroed by reclaim_workspace=True (prevents dead 0-grad saddle point!)
        if float(orb.down.weight.abs().max().item()) <= 1e-12:
            nn.init.normal_(orb.down.weight, std=1.0 / math.sqrt(self.cfg.d_model))
            nn.init.zeros_(orb.down.bias)
        self.orbital_myelin[orbital_idx] = 0.0
        self.orbital_reflex_valid[orbital_idx] = False
        self.orbital_reflex_only[orbital_idx] = False

        evicted_eps = 0
        if evict_prompt_ids is None:
            self.engram.clear_branch(orbital_idx)
            before_n = len(self.episodic_buffer)
            self.episodic_buffer = [ep for ep in self.episodic_buffer if ep[2] != orbital_idx]
            evicted_eps = before_n - len(self.episodic_buffer)
        else:
            dev = self.embed_tokens.weight.device
            evict_prefixes = set()
            rvs_ev = []
            for p_ids in evict_prompt_ids:
                p_1d = p_ids.detach().cpu().reshape(-1)
                evict_prefixes.add(tuple(p_1d.tolist()))
                rv, _, _ = self._extract_prompt_route_and_tokens(p_1d.to(dev), prompt_end=int(p_1d.numel()))
                rvs_ev.append(rv)
            if rvs_ev:
                self.engram.clear_slots(torch.stack(rvs_ev, dim=0), branch_idx=orbital_idx)
            new_buf = []
            for ids_e, pl_e, bid_e in self.episodic_buffer:
                if bid_e == orbital_idx and tuple(ids_e[:pl_e].tolist()) in evict_prefixes:
                    evicted_eps += 1
                    continue
                new_buf.append((ids_e, pl_e, bid_e))
            self.episodic_buffer = new_buf

        return {
            "orbital": orbital_idx,
            "demyelinated": True,
            "evicted_episodes": evicted_eps,
            "post_myelin": 0.0,
        }

    # --------------------------------------------------------------------------
    # Continual Domain Learning on Frozen Native Proton
    # --------------------------------------------------------------------------
    def learn_domain_batch(
        self,
        sequences: List[Tuple[torch.Tensor, int]],
        steps: int = 40,
        recurrence_steps: Optional[int] = None,
        lr: float = 4e-3,
        batch_size: int = 8,
        forced_orbital: Optional[int] = None,
        engram_dropout: float = 0.50,
        skill_mode: bool = False,
        strict_subprotos: bool = False,
        early_stop_loss: float = 0.0,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Teach a new continual domain into a Native Orbital using R_deep latent resonance."""
        assert bool(self.proton_frozen.item()), "Call freeze_proton() before continual domain learning!"
        r_use = int(recurrence_steps if recurrence_steps is not None else self.cfg.default_train_recurrence)
        valid_seqs = [
            (ids, int(p_len))
            for ids, p_len in sequences
            if 1 <= int(p_len) < int(ids.numel()) <= self.cfg.max_seq_len
        ]
        if not valid_seqs:
            raise ValueError("learn_domain_batch requires at least one sequence with 1 <= p_len < len <= max_seq_len.")
        dev = self.embed_tokens.weight.device

        # 1. Extract native vector-space routing coordinates & token packs from Prelude (single no_grad pass)
        self.eval()
        route_vecs: List[torch.Tensor] = []
        tok_packs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        with torch.no_grad():
            for ids, p_len in valid_seqs:
                rv, u_tok, w_sal = self._extract_prompt_route_and_tokens(ids, prompt_end=p_len)
                route_vecs.append(rv)
                tok_packs.append((u_tok, w_sal))
            res_proto = None if strict_subprotos else self._compute_resonant_prototype(tok_packs)

        # 2. Mitosis check with is_training=True (eliminates 0.35..0.65 dead-zone Orbital-0 overwrite!)
        if forced_orbital is not None and 0 <= forced_orbital < self.cfg.max_branches and bool(self.active_mask[forced_orbital].item()):
            orb_id = forced_orbital
            self._add_multi_prototypes(orb_id, route_vecs, skill_mode=skill_mode, strict_subprotos=strict_subprotos, resonant_proto=res_proto)
        elif not self.active_mask.any():
            orb_id = self.spawn_orbital(route_vecs, skill_mode=skill_mode, strict_subprotos=strict_subprotos, resonant_proto=res_proto)
        else:
            rv_mat = torch.stack(route_vecs, dim=0)
            r_chk = self._route_native(rv_mat, is_training=True)
            if float(r_chk["alpha_0"].mean().item()) >= 0.35:
                orb_id = self.spawn_orbital(route_vecs, skill_mode=skill_mode, strict_subprotos=strict_subprotos, resonant_proto=res_proto)
            else:
                orb_id = int(r_chk["alpha"].mean(dim=0).argmax().item())
                self._add_multi_prototypes(orb_id, route_vecs, skill_mode=skill_mode, strict_subprotos=strict_subprotos, resonant_proto=res_proto)

        # 3. Clear any stale System-1 reflex before Core update (FM-01 & FM-05!)
        # If upgrading a previously reflex-only orbital, replay its stored episodes into Core so nothing is lost.
        train_seqs = list(valid_seqs)
        if bool(self.orbital_reflex_only[orb_id].item()):
            new_prefixes = {tuple(ids[:pl].detach().cpu().tolist()) for ids, pl in valid_seqs}
            for ids_e, pl_e, bid_e in self.episodic_buffer:
                if bid_e == orb_id and tuple(ids_e[:pl_e].tolist()) not in new_prefixes:
                    train_seqs.append((ids_e, pl_e))
        with torch.no_grad():
            nn.init.zeros_(self.orbitals[orb_id].reflex_up.weight)
            # Re-wake Core down.weight if previously zeroed by reclaim_workspace=True (prevents dead 0-grad saddle point!)
            if float(self.orbitals[orb_id].down.weight.abs().max().item()) <= 1e-12:
                nn.init.normal_(self.orbitals[orb_id].down.weight, std=1.0 / math.sqrt(self.cfg.d_model))
                nn.init.zeros_(self.orbitals[orb_id].down.bias)
            self.orbital_reflex_valid[orb_id] = False
            self.orbital_reflex_only[orb_id] = False

        # Train strictly this orbital's down/up + Engram tables (zero WD on engram.tables; frozen engram_to_model!)
        for i in range(self.cfg.max_branches):
            for p in self.orbitals[i].parameters():
                p.requires_grad_(False)
        orb_core_params = list(self.orbitals[orb_id].down.parameters()) + list(self.orbitals[orb_id].up.parameters())
        for p in orb_core_params:
            p.requires_grad_(True)
        self.engram.tables.requires_grad_(True)

        orb_wd = 1e-2 if skill_mode else 1e-4
        opt = torch.optim.AdamW(
            [
                {"params": orb_core_params, "weight_decay": orb_wd},
                {"params": [self.engram.tables], "weight_decay": 0.0},
            ],
            lr=lr,
        )
        rng = random.Random(seed)
        self.train()
        last_loss = 0.0
        for st in range(steps):
            mb = [train_seqs[i % len(train_seqs)] for i in range(st * batch_size, st * batch_size + min(batch_size, len(train_seqs)))]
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
                    recurrence_steps=r_use,
                    adaptive_halt=False,
                    prompt_end=p_len,
                    forced_orbital=orb_id,
                    use_shell=True,
                    engram_dropout_override=engram_dropout,
                    use_reflex_override=False,
                )
                ce = F.cross_entropy(
                    logits[:, :-1, :].reshape(-1, logits.size(-1)),
                    labels[:, 1:].reshape(-1),
                    ignore_index=-100,
                )
                (ce / float(len(mb))).backward()
                step_loss += float(ce.item()) / float(len(mb))
            torch.nn.utils.clip_grad_norm_(orb_core_params + [self.engram.tables], 2.0)
            opt.step()
            last_loss = step_loss
            if early_stop_loss > 0.0 and st >= 8 and last_loss <= early_stop_loss:
                break

        self.eval()
        if engram_dropout < 1.0:
            for rv in route_vecs:
                self.engram.mark_seen(rv.unsqueeze(0), branch_idx=orb_id)
        self._record_episodes_dedup(valid_seqs, orb_id)
        self.orbital_utility[orb_id] = max(float(self.orbital_utility[orb_id].item()), 0.35)
        self.orbital_myelin[orb_id] = min(0.50, float(self.orbital_utility[orb_id].item()))
        return {"orbital": orb_id, "loss": round(last_loss, 4), "subprotos": len(self._orbital_subprotos[orb_id])}

    # --------------------------------------------------------------------------
    # System-2 (R_deep) -> System-1 (R=1) Latent Resonance Sleep Distillation + Workspace Reclamation!
    # --------------------------------------------------------------------------
    def sleep_distill_latent(
        self,
        orbital_idx: int,
        r_teacher: Optional[int] = None,
        steps: int = 60,
        lr: float = 5e-3,
        temperature: float = 1.5,
        pure_proton_basal: bool = False,
        reclaim_workspace: bool = False,
        val_sequences: Optional[Sequence[Tuple[torch.Tensor, int]]] = None,
    ) -> Dict[str, Any]:
        """Fast (~50x cached) distillation of converged R_deep teacher into R=1 myelinated reflex.

        - Standard (`pure_proton_basal=False`): distills onto R=1 Coda basal state (preserving Core weights).
        - Workspace Reclamation (`reclaim_workspace=True`, implies `pure_proton_basal=True`, Step 3B / FM-15):
          distills directly onto the **pure Frozen Proton R=1 state** (`alpha=0, engram=None`). Strictly
          gated on BOTH training CE AND held-out `val_sequences` parity (`acc_val_R1 >= acc_val_Rteacher - 0.02`)
          before zeroing & releasing `orbitals[orbital_idx].down/up` + `engram.clear_branch(orbital_idx)`!
        """
        dev = self.embed_tokens.weight.device
        r_t = int(r_teacher if r_teacher is not None else self.cfg.default_train_recurrence)
        use_pure_basal = bool(pure_proton_basal or reclaim_workspace)
        orb_eps = [
            (ids.to(dev), p_len)
            for ids, p_len, bid in self.episodic_buffer
            if bid == orbital_idx and 1 <= p_len < int(ids.numel()) <= self.cfg.max_seq_len
        ]
        if not orb_eps:
            return {"orbital": orbital_idx, "distilled": False, "reason": "no_episodes"}

        # 1. Precompute frozen teacher logits (R=r_teacher) + frozen R=1 Coda basal states ONCE!
        self.eval()
        cached_h: List[torch.Tensor] = []
        cached_y: List[torch.Tensor] = []
        cached_t: List[torch.Tensor] = []
        with torch.no_grad():
            alpha_one = torch.zeros(1, self.cfg.max_branches, device=dev, dtype=torch.float32)
            alpha_one[0, orbital_idx] = 1.0
            alpha_zero = torch.zeros_like(alpha_one)
            for ids, p_len in orb_eps:
                x = ids.unsqueeze(0)
                t_logits = self.forward(
                    x,
                    recurrence_steps=r_t,
                    adaptive_halt=False,
                    prompt_end=p_len,
                    forced_orbital=orbital_idx,
                    use_shell=True,
                    engram_dropout_override=0.0,
                    use_reflex_override=False,
                    return_telemetry=False,
                )
                cos, sin = self._get_rope(x.size(1), dev, self.embed_tokens.weight.dtype)
                emb_raw = self.embed_tokens(x)
                e = emb_raw
                for blk in self.prelude:
                    e = blk(e, cos, sin)
                if use_pure_basal:
                    # Pure Frozen Proton R=1 basal state (zero Core orbital / zero Engram dependency!)
                    s1 = self._run_core_step(e, None, 0, cos, sin, alpha_zero, None)
                    h1 = s1
                    for blk in self.coda:
                        h1 = blk(h1, cos, sin)
                    cached_h.append(h1[0, p_len - 1 : -1, :].detach().float())
                    cached_y.append(x[0, p_len:].detach())
                    cached_t.append(t_logits[0, p_len - 1 : -1, :].detach().float())
                else:
                    rv = self._compute_route_vec(e, emb_raw=emb_raw, prompt_end=p_len)
                    eng_emb = self.engram.fetch_embedding(
                        rv, alpha_one, engram_dropout=0.0, training=False, require_seen_gate=True,
                        min_head_matches=max(2, self.cfg.engram_heads // 4),
                    )
                    eng_delta = self.engram_to_model(eng_emb.to(self.engram_to_model.weight.dtype)).float().unsqueeze(1)
                    # Cache BOTH engram_on AND engram_off basal states so distilled R=1 reflex generalizes to paraphrases!
                    for cur_ed in (eng_delta, None):
                        s1 = self._run_core_step(e, None, 0, cos, sin, alpha_one, cur_ed)
                        h1 = s1
                        for blk in self.coda:
                            h1 = blk(h1, cos, sin)
                        cached_h.append(h1[0, p_len - 1 : -1, :].detach().float())
                        cached_y.append(x[0, p_len:].detach())
                        cached_t.append(t_logits[0, p_len - 1 : -1, :].detach().float())

        h_all = torch.cat(cached_h, dim=0)  # (N_ans, d)
        y_all = torch.cat(cached_y, dim=0)  # (N_ans,)
        t_all = torch.cat(cached_t, dim=0)  # (N_ans, V)
        p_t_all = F.softmax(t_all / temperature, dim=-1)

        # 2. Distill into R=1 System-1 reflex shortcut ONLY (preserves R_deep weights until reclaim gate passes!)
        for i in range(self.cfg.max_branches):
            for p in self.orbitals[i].parameters():
                p.requires_grad_(False)
        orb = self.orbitals[orbital_idx]
        reflex_params = list(orb.reflex_down.parameters()) + list(orb.reflex_up.parameters())
        for p in reflex_params:
            p.requires_grad_(True)
        self.engram.tables.requires_grad_(False)

        opt = torch.optim.AdamW(reflex_params, lr=lr, weight_decay=1e-4)
        w_dtype = orb.reflex_down.weight.dtype
        last_ce, last_kl = 0.0, 0.0
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            ref_out = orb.forward_reflex(h_all.to(w_dtype)).float()
            h_tot = (h_all + ref_out).to(self.final_norm.weight.dtype)
            s_logits = self.lm_head(self.final_norm(h_tot)).float()
            ce = F.cross_entropy(s_logits, y_all)
            log_p_s = F.log_softmax(s_logits / temperature, dim=-1)
            kl = F.kl_div(log_p_s, p_t_all, reduction="batchmean") * (temperature ** 2)
            loss = ce + 0.5 * kl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(reflex_params, 2.0)
            opt.step()
            last_ce, last_kl = float(ce.item()), float(kl.item())

        # Clean eval() mastery check (both mean CE and decision-token max_tok_ce!)
        self.eval()
        with torch.no_grad():
            ref_out = orb.forward_reflex(h_all.to(w_dtype)).float()
            eval_logits = self.lm_head(self.final_norm((h_all + ref_out).to(self.final_norm.weight.dtype))).float()
            per_tok_ce = F.cross_entropy(eval_logits, y_all, reduction="none")
            eval_mean_ce = float(per_tok_ce.mean().item())
            eval_max_ce = float(per_tok_ce.max().item())

        mastered = (eval_mean_ce < 0.25 and eval_max_ce < 0.55)
        reclaimed = False
        reclaimed_params = 0
        val_r1_acc: Optional[float] = None
        val_rt_acc: Optional[float] = None

        if reclaim_workspace:
            # FM-15 Hard Gate: REQUIRE non-empty val_sequences and FULL answer-sequence parity BEFORE freeing Core down/up!
            parity_ok = False
            if mastered and val_sequences and len(val_sequences) > 0:
                hits_rt, hits_r1, n_v = 0, 0, 0
                alpha_zero = torch.zeros(1, self.cfg.max_branches, device=dev, dtype=torch.float32)
                with torch.no_grad():
                    for ids_v, pl_v in val_sequences:
                        if not (1 <= int(pl_v) < int(ids_v.numel()) <= self.cfg.max_seq_len):
                            continue
                        xv = ids_v.unsqueeze(0).to(dev)
                        tgt_seq = xv[0, pl_v:]
                        lg_rt = self.forward(
                            xv, recurrence_steps=r_t, adaptive_halt=False, prompt_end=pl_v,
                            forced_orbital=orbital_idx, use_shell=True, engram_dropout_override=0.0, use_reflex_override=False,
                        )
                        preds_rt = lg_rt[0, pl_v - 1 : -1].argmax(dim=-1)
                        hits_rt += int(bool((preds_rt == tgt_seq).all().item()))
                        # Pure Proton R=1 + reflex_down/up over full answer span
                        cos_v, sin_v = self._get_rope(xv.size(1), dev, self.embed_tokens.weight.dtype)
                        ev = self.embed_tokens(xv)
                        for blk in self.prelude:
                            ev = blk(ev, cos_v, sin_v)
                        s1_v = self._run_core_step(ev, None, 0, cos_v, sin_v, alpha_zero, None)
                        h1_v = s1_v
                        for blk in self.coda:
                            h1_v = blk(h1_v, cos_v, sin_v)
                        h_span = h1_v[:, pl_v - 1 : -1, :]
                        h_ref = h_span.float() + orb.forward_reflex(h_span.to(w_dtype)).float()
                        lg_r1 = self.lm_head(self.final_norm(h_ref.to(self.final_norm.weight.dtype)))
                        preds_r1 = lg_r1[0].argmax(dim=-1)
                        hits_r1 += int(bool((preds_r1 == tgt_seq).all().item()))
                        n_v += 1
                if n_v > 0:
                    val_rt_acc = hits_rt / float(n_v)
                    val_r1_acc = hits_r1 / float(n_v)
                    parity_ok = val_r1_acc >= val_rt_acc - 0.02
            if parity_ok:
                with torch.no_grad():
                    reclaimed_params = sum(p.numel() for p in list(orb.down.parameters()) + list(orb.up.parameters()))
                    nn.init.zeros_(orb.down.weight)
                    nn.init.zeros_(orb.down.bias)
                    nn.init.zeros_(orb.up.weight)
                    self.engram.clear_branch(orbital_idx)
                    self.orbital_reflex_only[orbital_idx] = True
                    self.orbital_reflex_valid[orbital_idx] = True
                    self.orbital_myelin[orbital_idx] = 1.0
                    self.orbital_utility[orbital_idx] = 1.0
                reclaimed = True
            else:
                # Parity failed (e.g. algorithmic multi-hop skill!) -> clear pure-basal reflex, keep Core down/up intact!
                with torch.no_grad():
                    nn.init.zeros_(orb.reflex_up.weight)
                    self.orbital_reflex_valid[orbital_idx] = False
        elif mastered:
            self.orbital_myelin[orbital_idx] = 1.0
            self.orbital_utility[orbital_idx] = 1.0
            self.orbital_reflex_valid[orbital_idx] = True

        out = {
            "orbital": orbital_idx,
            "distilled": True,
            "r1_ce_loss": round(eval_mean_ce, 4),
            "r1_max_tok_ce": round(eval_max_ce, 4),
            "r1_kl_loss": round(last_kl, 4),
            "post_myelin": round(float(self.orbital_myelin[orbital_idx].item()), 3),
            "pure_proton_basal": use_pure_basal,
            "workspace_reclaimed": reclaimed,
            "reclaimed_core_params": reclaimed_params,
        }
        if val_r1_acc is not None and val_rt_acc is not None:
            out["val_r1_acc"] = round(val_r1_acc, 3)
            out["val_rt_acc"] = round(val_rt_acc, 3)
        return out

    # --------------------------------------------------------------------------
    # Native Mid-Generation Dynamic Re-Routing (Lifting the T=1 Prompt Lock!)
    # --------------------------------------------------------------------------
    @torch.no_grad()
    def _route_local_window(self, x_seq: torch.Tensor, end_pos: int, w_sz: int) -> Tuple[Dict[str, Any], int, int]:
        """Query-agnostic 2-scale local Prelude routing over `{w_sz, 0.75*w_sz}` (zero boundary leakage!)."""
        scales = [w_sz] if w_sz < 12 else [w_sz, max(6, int(0.75 * w_sz))]
        best_rt = None
        best_lo, best_hi = max(0, end_pos - w_sz), end_pos
        best_score = -1e9
        for sc in scales:
            lo = max(0, end_pos - sc)
            xw = x_seq[:, lo:end_pos]
            cos_w, sin_w = self._get_rope(xw.size(1), x_seq.device, self.embed_tokens.weight.dtype)
            emb_w = self.embed_tokens(xw)
            ew = emb_w
            for blk in self.prelude:
                ew = blk(ew, cos_w, sin_w)
            rv = self._compute_route_vec(ew, emb_raw=emb_w, prompt_end=xw.size(1), prompt_start=0)
            rt = self._route_native(rv, is_training=False)
            sc_m = float(rt["ood_margin"][0].item())
            if best_rt is None or (rt["state"] == "shell_known" and (best_rt["state"] != "shell_known" or sc_m > best_score)):
                best_rt = rt
                best_lo, best_hi = lo, end_pos
                best_score = sc_m
        assert best_rt is not None
        return best_rt, best_lo, best_hi

    @torch.no_grad()
    def route_sequence_windows(
        self,
        input_ids: torch.Tensor,
        window_size: int = 16,
        stride: int = 4,
    ) -> List[Dict[str, Any]]:
        """Sweep a multi-segment token stream with Nyquist-safe shift-invariant local Prelude re-routing."""
        was_train = self.training
        self.eval()
        x = input_ids.unsqueeze(0) if input_ids.ndim == 1 else input_ids[:1]
        x = x.to(self.embed_tokens.weight.device)
        seq_len = x.size(1)
        if seq_len < 1:
            raise ValueError("route_sequence_windows requires seq_len >= 1")
        w_sz = max(1, min(int(window_size), self.cfg.max_seq_len))
        st_sz = max(1, int(stride))

        trace: List[Dict[str, Any]] = []
        end_pos = min(w_sz, seq_len)
        while True:
            rt, start_pos, _ = self._route_local_window(x, end_pos, w_sz)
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
            end_pos = min(seq_len, end_pos + st_sz)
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
        """Autoregressive generation with 2-scale query-agnostic local window routing & hysteresis."""
        was_train = self.training
        self.eval()
        dev = self.embed_tokens.weight.device
        cur = (input_ids.unsqueeze(0) if input_ids.ndim == 1 else input_ids[:1]).to(dev).clone()
        trace: List[Dict[str, Any]] = []
        w_sz = max(1, min(int(reroute_window), self.cfg.max_seq_len))
        locked_start = max(0, cur.size(1) - w_sz)
        locked_end = cur.size(1)
        ood_streak = 0

        for step in range(max_new_tokens):
            if cur.size(1) >= self.cfg.max_seq_len:
                break
            if step == 0:
                if use_shell and self.active_mask.any() and cur.size(1) > w_sz:
                    _, locked_start, locked_end = self._route_local_window(cur, cur.size(1), w_sz)
                else:
                    locked_end = cur.size(1)
                    locked_start = max(0, locked_end - w_sz)
            elif reroute_every > 0 and step % reroute_every == 0 and use_shell and self.active_mask.any():
                rt_c, cand_lo, cand_hi = self._route_local_window(cur, cur.size(1), w_sz)
                if rt_c["state"] == "shell_known":
                    locked_start, locked_end = cand_lo, cand_hi
                    ood_streak = 0
                else:
                    # FM-09: 2-step consecutive-OOD exit hysteresis lets generation cleanly leave Shell back to Proton!
                    ood_streak += 1
                    if ood_streak >= 2 and (cur.size(1) - locked_end) >= max(4, w_sz // 2):
                        locked_start, locked_end = cand_lo, cand_hi
                        ood_streak = 0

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
                temp_safe = max(float(temperature), 1e-4)
                probs = F.softmax(next_logits / temp_safe, dim=-1)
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
        r_teacher: Optional[int] = None,
        zone_refine: bool = True,
        distill_r1: bool = True,
        distill_steps: int = 60,
        distill_lr: float = 6e-3,
    ) -> Dict[str, Any]:
        """Unified offline sleep: Zone-Refining (with CE rollback guard) FIRST -> R_deep -> R=1 distillation."""
        targets = [orbital_idx] if orbital_idx is not None else torch.where(self.active_mask)[0].tolist()
        r_t = int(r_teacher if r_teacher is not None else self.cfg.default_train_recurrence)
        dev = self.embed_tokens.weight.device
        report: Dict[str, Any] = {"refined": [], "distilled": []}

        def _eval_orbital_ce(oid_eval: int, eps_eval: List[Tuple[torch.Tensor, int]]) -> float:
            self.eval()
            tot = 0.0
            with torch.no_grad():
                for ids_e, pl_e in eps_eval:
                    xe = ids_e.unsqueeze(0)
                    lbl = xe.clone()
                    lbl[:, :pl_e] = -100
                    lg = self.forward(
                        xe, recurrence_steps=r_t, adaptive_halt=False, prompt_end=pl_e,
                        forced_orbital=oid_eval, use_shell=True, engram_dropout_override=0.0, use_reflex_override=False,
                    )
                    tot += float(F.cross_entropy(lg[:, :-1, :].reshape(-1, lg.size(-1)), lbl[:, 1:].reshape(-1), ignore_index=-100).item())
            return tot / max(1, len(eps_eval))

        for oid in targets:
            if not bool(self.active_mask[oid].item()):
                continue
            # Skip reflex-only orbitals (e.g. learned via zero-autograd local reflex plasticity)
            if float(self.orbitals[oid].up.weight.abs().max().item()) <= 1e-12:
                continue
            orb_eps = [
                (ids.to(dev), p_len)
                for ids, p_len, bid in self.episodic_buffer
                if bid == oid and 1 <= p_len < int(ids.numel()) <= self.cfg.max_seq_len
            ]

            # Step 1: Zone-Refining spectral purification BEFORE distillation (with strict CE rollback guard!)
            if zone_refine and len(orb_eps) >= 4:
                ce_before = _eval_orbital_ce(oid, orb_eps)
                self.eval()
                xs_in, ys_out = [], []
                with torch.no_grad():
                    alpha_one = torch.zeros(1, self.cfg.max_branches, device=dev, dtype=torch.float32)
                    alpha_one[0, oid] = 1.0
                    for ids, p_len in orb_eps:
                        x = ids.unsqueeze(0)
                        cos, sin = self._get_rope(x.size(1), dev, self.embed_tokens.weight.dtype)
                        emb_raw = self.embed_tokens(x)
                        e = emb_raw
                        for blk in self.prelude:
                            e = blk(e, cos, sin)
                        rv = self._compute_route_vec(e, emb_raw=emb_raw, prompt_end=p_len)
                        eng_emb = self.engram.fetch_embedding(
                            rv, alpha_one, engram_dropout=0.0, training=False, require_seen_gate=True,
                            min_head_matches=max(2, self.cfg.engram_heads // 4),
                        )
                        eng_delta = self.engram_to_model(eng_emb.to(self.engram_to_model.weight.dtype)).float().unsqueeze(1)
                        e_n = self.prelude_norm(e)
                        s: Optional[torch.Tensor] = None
                        for r_idx in range(r_t):
                            u = e_n if s is None else self.input_adapter(torch.cat([self.core_in_norm(s), e_n], dim=-1))
                            u = u + self.step_embed.weight[min(r_idx, self.cfg.max_recurrence - 1)].to(u.dtype).view(1, 1, -1)
                            s_mid = u
                            for blk in self.core:
                                s_mid = blk(s_mid, cos, sin)
                            sf = s_mid.float()
                            br_out = self.orbitals[oid](sf.to(self.orbitals[oid].down.weight.dtype), step_idx=r_idx).float()
                            xs_in.append(sf[0])
                            ys_out.append(br_out[0])
                            shell_delta = br_out + eng_delta
                            s_mag = sf.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                            d_mag = shell_delta.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                            shell_delta = shell_delta * torch.clamp((0.40 * s_mag) / d_mag, max=1.0)
                            s = (sf + shell_delta).to(s_mid.dtype)
                x_cat = torch.cat(xs_in, dim=0)
                y_cat = torch.cat(ys_out, dim=0)
                if x_cat.size(0) >= max(16, self.cfg.branch_rank):
                    snap_dw = self.orbitals[oid].down.weight.detach().clone()
                    snap_db = self.orbitals[oid].down.bias.detach().clone()
                    snap_uw = self.orbitals[oid].up.weight.detach().clone()
                    lrb = LowRankBranch(self.cfg.d_model, self.cfg.d_model, rank=self.cfg.branch_rank, activation="silu", use_down_bias=True).to(dev)
                    with torch.no_grad():
                        lrb.down.weight.copy_(snap_dw.float())
                        lrb.down.bias.copy_(snap_db.float())
                        lrb.up.weight.copy_(snap_uw.float())
                    zr_res = self.zone_refiner.consolidate(lrb, x_cat, y_cat)
                    with torch.no_grad():
                        self.orbitals[oid].down.weight.copy_(zr_res.branch.down.weight.to(snap_dw.dtype))
                        self.orbitals[oid].down.bias.copy_(zr_res.branch.down.bias.to(snap_db.dtype))
                        self.orbitals[oid].up.weight.copy_(zr_res.branch.up.weight.to(snap_uw.dtype))
                    ce_after = _eval_orbital_ce(oid, orb_eps)
                    rolled_back = False
                    if ce_after > ce_before + 0.15:
                        with torch.no_grad():
                            self.orbitals[oid].down.weight.copy_(snap_dw)
                            self.orbitals[oid].down.bias.copy_(snap_db)
                            self.orbitals[oid].up.weight.copy_(snap_uw)
                        rolled_back = True
                    report["refined"].append(
                        {
                            "orbital": oid,
                            "num_rank": zr_res.numerical_rank,
                            "spec_rank": round(zr_res.spectral_rank, 2),
                            "ce_before": round(ce_before, 4),
                            "ce_after": round(ce_after, 4),
                            "rolled_back": rolled_back,
                        }
                    )

            # Step 2: Distill refined R_deep teacher -> R=1 myelinated reflex!
            if distill_r1 and orb_eps:
                d_res = self.sleep_distill_latent(orbital_idx=oid, r_teacher=r_t, steps=distill_steps, lr=distill_lr)
                report["distilled"].append(d_res)
        return report

    # --------------------------------------------------------------------------
    # Zero-Autograd Last-Layer Local Reflex Plasticity (`primitives/dendritic_block.py`)
    # --------------------------------------------------------------------------
    @torch.no_grad()
    def learn_domain_dendritic(
        self,
        sequences: List[Tuple[torch.Tensor, int]],
        steps: int = 60,
        lr: float = 1.5e-2,
        batch_tokens: int = 128,
        forced_orbital: Optional[int] = None,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """100% `torch.no_grad()` zero-autograd last-layer local reflex plasticity on Native Orbitals.

        Uses analytical `norm_vjp` + `silu_and_grad` from `primitives/dendritic_block.py` to
        update `orbitals[orb_id].reflex_down` / `reflex_up` locally at the Coda output with
        minibatched O(B_tok * V) memory and ZERO `.backward()` through any frozen Proton layer.
        """
        assert bool(self.proton_frozen.item()), "Call freeze_proton() before local reflex learning!"
        valid_seqs = [
            (ids, int(p_len))
            for ids, p_len in sequences
            if 1 <= int(p_len) < int(ids.numel()) <= self.cfg.max_seq_len
        ]
        if not valid_seqs:
            raise ValueError("learn_domain_dendritic requires at least one valid sequence.")
        dev = self.embed_tokens.weight.device
        self.eval()

        # 1. Extract Prelude route vectors & token packs
        route_vecs: List[torch.Tensor] = []
        tok_packs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for ids, p_len in valid_seqs:
            rv, u_tok, w_sal = self._extract_prompt_route_and_tokens(ids, prompt_end=p_len)
            route_vecs.append(rv)
            tok_packs.append((u_tok, w_sal))
        res_proto = self._compute_resonant_prototype(tok_packs)

        # 2. Mitosis check with is_training=True (FM-05: never silently overwrite a non-reflex-only Core orbital!)
        if forced_orbital is not None and 0 <= forced_orbital < self.cfg.max_branches and bool(self.active_mask[forced_orbital].item()):
            orb_id = forced_orbital
            self._add_multi_prototypes(orb_id, route_vecs, resonant_proto=res_proto)
        elif not self.active_mask.any():
            orb_id = self.spawn_orbital(route_vecs, resonant_proto=res_proto)
        else:
            r_chk = self._route_native(torch.stack(route_vecs, dim=0), is_training=True)
            cand_id = int(r_chk["alpha"].mean(dim=0).argmax().item())
            cand_has_core = float(self.orbitals[cand_id].up.weight.abs().max().item()) > 1e-12
            if float(r_chk["alpha_0"].mean().item()) >= 0.35 or cand_has_core:
                orb_id = self.spawn_orbital(route_vecs, resonant_proto=res_proto)
            else:
                orb_id = cand_id
                self._add_multi_prototypes(orb_id, route_vecs, resonant_proto=res_proto)

        # 3. Precompute frozen R=1 Coda basal states (including actual orbital core output if non-zero!)
        alpha_one = torch.zeros(1, self.cfg.max_branches, device=dev, dtype=torch.float32)
        alpha_one[0, orb_id] = 1.0
        cached_basal: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for ids, p_len in valid_seqs:
            x = ids.unsqueeze(0).to(dev)
            cos, sin = self._get_rope(x.size(1), dev, self.embed_tokens.weight.dtype)
            emb_raw = self.embed_tokens(x)
            e = emb_raw
            for blk in self.prelude:
                e = blk(e, cos, sin)
            s = self._run_core_step(e, None, 0, cos, sin, alpha_one, None)
            h = s
            for blk in self.coda:
                h = blk(h, cos, sin)
            cached_basal.append((h[0, p_len - 1 : -1, :].float(), x[0, p_len:]))

        orb = self.orbitals[orb_id]
        w_lm = self.lm_head.weight.float()  # (V, d)
        wd = orb.reflex_down.weight.float()
        bd = orb.reflex_down.bias.float()
        wu = orb.reflex_up.weight.float()

        m_wd, v_wd = torch.zeros_like(wd), torch.zeros_like(wd)
        m_bd, v_bd = torch.zeros_like(bd), torch.zeros_like(bd)
        m_wu, v_wu = torch.zeros_like(wu), torch.zeros_like(wu)
        b1, b2, eps = 0.9, 0.99, 1e-8

        h_all = torch.cat([hb for hb, _ in cached_basal], dim=0)  # (N, d)
        y_all = torch.cat([yb for _, yb in cached_basal], dim=0)  # (N,)
        n_total = int(y_all.numel())
        gen = torch.Generator(device=dev)
        gen.manual_seed(seed)
        last_loss = 0.0

        for step_i in range(1, steps + 1):
            if n_total > batch_tokens:
                idx_mb = torch.randperm(n_total, generator=gen, device=dev)[:batch_tokens]
                hb, yb = h_all[idx_mb], y_all[idx_mb]
            else:
                hb, yb = h_all, y_all
            n_tok = max(1, int(yb.numel()))

            z = hb @ wd.t() + bd
            act, d_silu = silu_and_grad(z)
            h_tot = hb + act @ wu.t()
            h_norm = self.final_norm(h_tot.to(self.final_norm.weight.dtype)).float()
            logits = h_norm @ w_lm.t()
            last_loss = float(F.cross_entropy(logits, yb).item())

            probs = F.softmax(logits, dim=-1)
            probs.scatter_add_(1, yb.unsqueeze(1), torch.full((n_tok, 1), -1.0, device=dev))
            d_logits = probs / float(n_tok)
            d_hnorm = d_logits @ w_lm
            e_apical = norm_vjp(h_tot, d_hnorm, self.final_norm).float()

            g_wu = e_apical.t() @ act
            d_z = (e_apical @ wu) * d_silu
            g_wd = d_z.t() @ hb
            g_bd = d_z.sum(dim=0)

            gnorm = math.sqrt(float(g_wu.pow(2).sum() + g_wd.pow(2).sum() + g_bd.pow(2).sum()))
            scale = min(1.0, 2.0 / max(gnorm, 1e-6))
            g_wu, g_wd, g_bd = g_wu * scale, g_wd * scale, g_bd * scale

            bc1 = 1.0 - (b1 ** step_i)
            bc2 = 1.0 - (b2 ** step_i)
            for p_t, g_t, m_t, v_t in [(wu, g_wu, m_wu, v_wu), (wd, g_wd, m_wd, v_wd), (bd, g_bd, m_bd, v_bd)]:
                m_t.mul_(b1).add_(g_t, alpha=1.0 - b1)
                v_t.mul_(b2).addcmul_(g_t, g_t, value=1.0 - b2)
                p_t.addcdiv_(m_t / bc1, (v_t / bc2).sqrt().add_(eps), value=-lr)

        orb.reflex_down.weight.copy_(wd.to(orb.reflex_down.weight.dtype))
        orb.reflex_down.bias.copy_(bd.to(orb.reflex_down.bias.dtype))
        orb.reflex_up.weight.copy_(wu.to(orb.reflex_up.weight.dtype))
        # Do NOT call engram.mark_seen since engram.tables is not updated here!
        self._record_episodes_dedup(valid_seqs, orb_id)
        # FM-03 & FM-05: Never activate myelin or reflex_only on a failed update! Zero invalid reflex_up on failure.
        converged_d = last_loss < 0.35
        if not converged_d:
            nn.init.zeros_(orb.reflex_up.weight)
        self.orbital_utility[orb_id] = 1.0 if converged_d else 0.35
        self.orbital_myelin[orb_id] = 1.0 if converged_d else 0.0
        self.orbital_reflex_valid[orb_id] = converged_d
        self.orbital_reflex_only[orb_id] = converged_d and (float(orb.up.weight.abs().max().item()) <= 1e-12)
        return {
            "orbital": orb_id,
            "loss": round(last_loss, 4),
            "subprotos": len(self._orbital_subprotos[orb_id]),
            "zero_global_backprop": True,
            "post_myelin": round(float(self.orbital_myelin[orb_id].item()), 3),
        }

    # --------------------------------------------------------------------------
    # Step 3B — Generational Shell -> Proton Promotion & Zero-Init Capacity Growth (FM-14, FM-16)
    # --------------------------------------------------------------------------
    @torch.no_grad()
    def expand_proton_ffn_width(self, delta_d_ff: int) -> Dict[str, Any]:
        """Exact function-preserving zero-init SwiGLU width growth on every Core block (`d_ff -> d_ff + delta_d_ff`).

        Preserves all existing Core FFN weights verbatim, initializes new `gate_proj` / `up_proj` rows
        with small random weights, and initializes new `down_proj` columns to exact `0.0` so the
        initial output change is mathematically `0.000000` (exact function preservation!).
        """
        delta = int(delta_d_ff)
        if delta <= 0:
            raise ValueError("delta_d_ff must be > 0")
        old_d_ff = int(self.cfg.core_d_ff) if self.cfg.core_d_ff is not None else int(self.cfg.d_ff)
        new_d_ff = old_d_ff + delta
        added_params = 0
        for blk in self.core:
            mlp = blk.mlp
            dev = mlp.down_proj.weight.device
            dtype = mlp.down_proj.weight.dtype
            d_model = int(mlp.gate_proj.in_features)

            new_gate = nn.Linear(d_model, new_d_ff, bias=False, device=dev, dtype=dtype)
            new_up = nn.Linear(d_model, new_d_ff, bias=False, device=dev, dtype=dtype)
            new_down = nn.Linear(new_d_ff, d_model, bias=False, device=dev, dtype=dtype)

            # Copy existing weights verbatim
            new_gate.weight[:old_d_ff].copy_(mlp.gate_proj.weight)
            new_up.weight[:old_d_ff].copy_(mlp.up_proj.weight)
            new_down.weight[:, :old_d_ff].copy_(mlp.down_proj.weight)

            # New rows: Kaiming scale -> O(1) activations so new_down wakes up on step 1;
            # new down_proj columns: EXACT ZERO -> mathematically 0.000000 initial output delta!
            k_std = 1.0 / math.sqrt(float(d_model))
            nn.init.normal_(new_gate.weight[old_d_ff:], mean=0.0, std=k_std)
            nn.init.normal_(new_up.weight[old_d_ff:], mean=0.0, std=k_std)
            nn.init.zeros_(new_down.weight[:, old_d_ff:])

            req_g = mlp.down_proj.weight.requires_grad
            new_gate.weight.requires_grad_(req_g)
            new_up.weight.requires_grad_(req_g)
            new_down.weight.requires_grad_(req_g)

            mlp.gate_proj = new_gate
            mlp.up_proj = new_up
            mlp.down_proj = new_down
            added_params += 3 * d_model * delta

        # Mutate ONLY core_d_ff (leave cfg.d_ff untouched so Prelude & Coda reload cleanly from checkpoint!)
        self.cfg.core_d_ff = new_d_ff
        return {"old_d_ff": old_d_ff, "new_d_ff": new_d_ff, "added_proton_params": added_params}

    def promote_shells_to_proton(
        self,
        orbital_ids: Optional[Sequence[int]] = None,
        base_anchor_chunks: Sequence[torch.Tensor] = (),
        neutral_cal_ids: Optional[Sequence[torch.Tensor]] = None,
        r_teacher: Optional[int] = None,
        steps: int = 80,
        lr: float = 1.5e-4,
        temperature: float = 1.5,
        base_kl_weight: float = 1.0,
        skill_ce_weight: float = 1.0,
        skill_kl_weight: float = 0.5,
        max_ppl_drift: float = 2.0,
        min_skill_acc: float = 0.85,
        min_coreset_acc: float = 0.85,
        coreset_per_orbital: int = 8,
        allow_capacity_growth: bool = True,
        growth_delta_d_ff: int = 256,
        recycle_shells: bool = True,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Generational Shell -> Proton promotion via Dual-KL Distillation with Immutable Anchor Invariant (FM-14, FM-16).

        - Permanently freezes `embed_tokens`, `prelude`, `route_proj`, `lm_head`, and `vacuum_*` across
          generations so ZERO routing/Engram coordinate drift can occur!
        - Trains strictly `Core` + `Coda` (at `alpha = 0`, pure Proton!) to match:
            1) Gen-g Proton on `base_anchor_chunks` + `self.promoted_coreset` (prevents compounding forgetting),
            2) Mastered Shell teacher (`forced_orbital=oid`) on `orbital_ids` episodes.
        - Strict acceptance gate (`ppl_drift <= max_ppl_drift`, `skill_acc >= min_skill_acc`, `coreset_acc >= min_coreset_acc`).
          If fixed capacity fails and `allow_capacity_growth=True`, restores Gen-g snapshot, invokes
          zero-init `expand_proton_ffn_width(growth_delta_d_ff)`, and retries promotion.
        - Upon acceptance: freezes Gen-(g+1) Proton, increments `self.generation`, appends compact coreset,
          recycles promoted Shell slots to 0% occupied, and recalibrates `immune_gate` on `neutral_cal_ids`.
        """
        dev = self.embed_tokens.weight.device
        r_t = int(r_teacher if r_teacher is not None else self.cfg.default_train_recurrence)
        targets = (
            [int(o) for o in orbital_ids if 0 <= int(o) < self.cfg.max_branches and bool(self.active_mask[int(o)].item())]
            if orbital_ids is not None
            else torch.where(self.active_mask)[0].tolist()
        )
        if not targets:
            return {"promoted": False, "reason": "no_active_orbitals", "generation": int(self.generation.item())}

        promoted_eps: List[Tuple[torch.Tensor, int, int]] = [
            (ids.to(dev), int(pl), int(bid))
            for ids, pl, bid in self.episodic_buffer
            if int(bid) in targets and 1 <= int(pl) < int(ids.numel()) <= self.cfg.max_seq_len
        ]
        if not promoted_eps:
            return {"promoted": False, "reason": "no_episodes_for_orbitals", "generation": int(self.generation.item())}

        base_chunks = [ch.to(dev) for ch in base_anchor_chunks if 2 <= int(ch.numel()) <= self.cfg.max_seq_len]
        coreset_eps = [
            (ids.to(dev), int(pl))
            for ids, pl in self.promoted_coreset
            if 1 <= int(pl) < int(ids.numel()) <= self.cfg.max_seq_len
        ]

        # 1. Precompute ALL frozen teacher distributions BEFORE touching any Proton weight!
        # Exact Residual-Tail Top-K KL (KL(teacher||teacher) == 0.000000; ~400x less VRAM at V=50K-152K!)
        v_size = int(self.cfg.vocab_size)
        kl_topk = v_size if v_size <= 128 else 128

        def _pack_teacher(logits_2d: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
            """Returns `(top_probs_cpu, topk_idx_cpu, tail_prob_cpu)` with cancellation-free exact tail mass."""
            scaled = logits_2d.float() / float(temperature)
            p_full = F.softmax(scaled, dim=-1)
            if kl_topk >= v_size:
                return p_full.detach().cpu(), None, None
            top_p, top_idx = torch.topk(p_full, k=kl_topk, dim=-1)
            # Cancellation-free tail sum over non-top-K entries (avoids 1.0 - top_p.sum() fp32 loss!)
            p_tail = p_full.scatter(-1, top_idx, 0.0).sum(dim=-1, keepdim=True).clamp(min=1e-12)
            return top_p.detach().cpu(), top_idx.detach().cpu(), p_tail.detach().cpu()

        def _kl_against_packed(
            student_2d: torch.Tensor,
            p_cpu: torch.Tensor,
            idx_cpu: Optional[torch.Tensor],
            tail_cpu: Optional[torch.Tensor],
        ) -> torch.Tensor:
            log_q_full = F.log_softmax(student_2d.float() / float(temperature), dim=-1)
            p_t = p_cpu.to(dev)
            if idx_cpu is None or tail_cpu is None:
                return F.kl_div(log_q_full, p_t, reduction="batchmean") * (float(temperature) ** 2)
            idx_dev = idx_cpu.to(dev)
            log_q_top = log_q_full.gather(-1, idx_dev)
            p_tail = tail_cpu.to(dev)
            # Exact log-space tail via logsumexp (zero fp32 cancellation, zero clamped gradient cliff!)
            tail_mask = torch.ones_like(log_q_full, dtype=torch.bool).scatter_(-1, idx_dev, False)
            log_q_tail = torch.logsumexp(log_q_full.masked_fill(~tail_mask, float("-inf")), dim=-1, keepdim=True)
            kl_top = (p_t * (torch.log(p_t.clamp(min=1e-12)) - log_q_top)).sum(dim=-1)
            kl_tail = (p_tail * (torch.log(p_tail) - log_q_tail)).sum(dim=-1)
            return (kl_top + kl_tail).mean() * (float(temperature) ** 2)

        self.eval()
        teacher_base_probs: List[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]] = []
        base_nll_pre = 0.0
        with torch.no_grad():
            for ch in base_chunks:
                x = ch.unsqueeze(0)
                lg = self.forward(x, recurrence_steps=r_t, adaptive_halt=False, use_shell=False)
                base_nll_pre += float(F.cross_entropy(lg[:, :-1, :].reshape(-1, lg.size(-1)).float(), x[:, 1:].reshape(-1)).item())
                p_b, idx_b, tail_b = _pack_teacher(lg[0, :-1, :])
                teacher_base_probs.append((x, p_b, idx_b, tail_b))
        base_ppl_pre = math.exp(min(base_nll_pre / max(1, len(base_chunks)), 15.0)) if base_chunks else 0.0

        teacher_coreset: List[Tuple[torch.Tensor, int, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]] = []
        with torch.no_grad():
            for ids_c, pl_c in coreset_eps:
                xc = ids_c.unsqueeze(0)
                lg = self.forward(xc, recurrence_steps=r_t, adaptive_halt=False, use_shell=False)
                p_c, idx_c, tail_c = _pack_teacher(lg[0, pl_c - 1 : -1, :])
                teacher_coreset.append((xc, pl_c, p_c, idx_c, tail_c))

        teacher_skills: List[Tuple[torch.Tensor, int, int, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]] = []
        with torch.no_grad():
            for ids_s, pl_s, oid_s in promoted_eps:
                xs = ids_s.unsqueeze(0)
                use_r1 = bool(self.orbital_reflex_only[oid_s].item())
                r_src = 1 if use_r1 else r_t
                lg = self.forward(
                    xs,
                    recurrence_steps=r_src,
                    adaptive_halt=False,
                    prompt_end=pl_s,
                    forced_orbital=oid_s,
                    use_shell=True,
                    engram_dropout_override=0.0,
                    use_reflex_override=use_r1,
                )
                p_s, idx_s, tail_s = _pack_teacher(lg[0, pl_s - 1 : -1, :])
                teacher_skills.append((xs, pl_s, oid_s, p_s, idx_s, tail_s))

        # Helper to snapshot/restore Core + Coda + final_norm + input_adapter + step_embed ONLY
        def _trainable_proton_modules() -> List[nn.Module]:
            return [self.core, self.coda, self.final_norm, self.core_in_norm, self.input_adapter]

        def _snapshot_core_coda() -> Dict[str, Any]:
            cur_core_dff = int(self.cfg.core_d_ff) if self.cfg.core_d_ff is not None else int(self.cfg.d_ff)
            return {
                "core": {k: v.detach().cpu().clone() for k, v in self.core.state_dict().items()},
                "coda": {k: v.detach().cpu().clone() for k, v in self.coda.state_dict().items()},
                "final_norm": {k: v.detach().cpu().clone() for k, v in self.final_norm.state_dict().items()},
                "core_in_norm": {k: v.detach().cpu().clone() for k, v in self.core_in_norm.state_dict().items()},
                "input_adapter": {k: v.detach().cpu().clone() for k, v in self.input_adapter.state_dict().items()},
                "core_d_ff": cur_core_dff,
                "core_d_ff_raw": self.cfg.core_d_ff,
            }

        def _restore_core_coda(snap: Dict[str, Any]) -> None:
            cur_core_dff = int(self.cfg.core_d_ff) if self.cfg.core_d_ff is not None else int(self.cfg.d_ff)
            orig_dff = int(snap["core_d_ff"])
            if cur_core_dff != orig_dff:
                for blk in self.core:
                    d_m = int(blk.mlp.gate_proj.in_features)
                    dt = blk.mlp.down_proj.weight.dtype
                    blk.mlp.gate_proj = nn.Linear(d_m, orig_dff, bias=False, device=dev, dtype=dt)
                    blk.mlp.up_proj = nn.Linear(d_m, orig_dff, bias=False, device=dev, dtype=dt)
                    blk.mlp.down_proj = nn.Linear(orig_dff, d_m, bias=False, device=dev, dtype=dt)
            self.cfg.core_d_ff = snap["core_d_ff_raw"]
            self.core.load_state_dict({k: v.to(dev) for k, v in snap["core"].items()})
            self.coda.load_state_dict({k: v.to(dev) for k, v in snap["coda"].items()})
            self.final_norm.load_state_dict({k: v.to(dev) for k, v in snap["final_norm"].items()})
            self.core_in_norm.load_state_dict({k: v.to(dev) for k, v in snap["core_in_norm"].items()})
            self.input_adapter.load_state_dict({k: v.to(dev) for k, v in snap["input_adapter"].items()})

        @torch.no_grad()
        def _eval_pure_proton() -> Tuple[float, float, float]:
            self.eval()
            ppl_post = 0.0
            if base_chunks:
                nll_sum = 0.0
                for ch in base_chunks:
                    x = ch.unsqueeze(0)
                    lg = self.forward(x, recurrence_steps=r_t, adaptive_halt=False, use_shell=False)
                    nll_sum += float(F.cross_entropy(lg[:, :-1, :].reshape(-1, lg.size(-1)).float(), x[:, 1:].reshape(-1)).item())
                ppl_post = math.exp(min(nll_sum / len(base_chunks), 15.0))
            s_hits = 0
            for xs, pl_s, _oid, _ps, _is, _ts in teacher_skills:
                lg = self.forward(xs, recurrence_steps=r_t, adaptive_halt=False, use_shell=False)
                preds = lg[0, pl_s - 1 : -1].argmax(dim=-1)
                s_hits += int(bool((preds == xs[0, pl_s:]).all().item()))
            skill_acc = s_hits / float(max(1, len(teacher_skills)))
            c_hits = 0
            for xc, pl_c, _pc, _ic, _tc in teacher_coreset:
                lg = self.forward(xc, recurrence_steps=r_t, adaptive_halt=False, use_shell=False)
                preds = lg[0, pl_c - 1 : -1].argmax(dim=-1)
                c_hits += int(bool((preds == xc[0, pl_c:]).all().item()))
            coreset_acc = (c_hits / float(len(teacher_coreset))) if teacher_coreset else 1.0
            return ppl_post, skill_acc, coreset_acc

        def _run_dual_kl_pass(run_steps: int, run_lr: float, run_seed: int, expanded_old_dff: Optional[int] = None) -> Tuple[float, float, float]:
            # Freeze EVERYTHING first, then unfreeze ONLY Core + Coda (Immutable Anchor Invariant FM-14!)
            for p in self.parameters():
                p.requires_grad_(False)
            core_mlp_params: List[nn.Parameter] = []
            recur_ctrl_params: List[nn.Parameter] = []
            other_proton_params: List[nn.Parameter] = []
            for blk in self.core:
                for p in blk.mlp.parameters():
                    p.requires_grad_(True)
                    core_mlp_params.append(p)
                for p in list(blk.norm1.parameters()) + list(blk.attn.parameters()) + list(blk.norm2.parameters()):
                    p.requires_grad_(True)
                    other_proton_params.append(p)
            for mod in (self.coda, self.final_norm):
                for p in mod.parameters():
                    p.requires_grad_(True)
                    other_proton_params.append(p)
            for mod in (self.core_in_norm, self.input_adapter):
                for p in mod.parameters():
                    p.requires_grad_(True)
                    recur_ctrl_params.append(p)
            train_params = core_mlp_params + other_proton_params + recur_ctrl_params

            # Real AdamW param-group lr_mult (AdamW is invariant to constant grad scaling!)
            if expanded_old_dff is not None:
                param_groups = [
                    {"params": core_mlp_params, "lr": run_lr * 2.0, "lr_mult": 2.0},
                    {"params": other_proton_params, "lr": run_lr * 0.15, "lr_mult": 0.15},
                    {"params": recur_ctrl_params, "lr": run_lr * 0.10, "lr_mult": 0.10},
                ]
            else:
                param_groups = [
                    {"params": core_mlp_params, "lr": run_lr, "lr_mult": 1.0},
                    {"params": other_proton_params, "lr": run_lr, "lr_mult": 1.0},
                    {"params": recur_ctrl_params, "lr": run_lr * 0.25, "lr_mult": 0.25},
                ]
            opt = torch.optim.AdamW(param_groups, weight_decay=1e-3)
            rng = random.Random(run_seed)
            s_order = list(range(len(teacher_skills)))
            c_order = list(range(len(teacher_coreset)))
            self.train()
            for st_i in range(run_steps):
                # Smooth cosine LR annealing preserving per-group lr_mult!
                cos_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * float(st_i) / float(max(1, run_steps))))
                for pg in opt.param_groups:
                    pg["lr"] = run_lr * float(pg["lr_mult"]) * cos_mult
                opt.zero_grad(set_to_none=True)

                # Per-sample gradient accumulation (O(1) peak VRAM instead of holding 9 autograd graphs at 1.5B!)
                # (a) Mastered Shell skills -> Pure Proton (alpha=0)
                if st_i % max(1, (len(s_order) + 3) // 4) == 0:
                    rng.shuffle(s_order)
                mb_s = [teacher_skills[s_order[(st_i * 4 + j) % len(s_order)]] for j in range(min(4, len(s_order)))]
                for xs, pl_s, _oid, p_t, idx_t, tail_t in mb_s:
                    lg = self.forward(xs, recurrence_steps=r_t, adaptive_halt=False, use_shell=False)
                    ans_lg = lg[0, pl_s - 1 : -1, :].float()
                    y_ans = xs[0, pl_s:]
                    ce = F.cross_entropy(ans_lg, y_ans)
                    kl = _kl_against_packed(ans_lg, p_t, idx_t, tail_t)
                    ((skill_ce_weight * ce + skill_kl_weight * kl) / float(len(mb_s))).backward()

                # (b) Prior-gen coreset anchor (prevents Gen-1 forgetting during Gen-2 promotion!)
                if teacher_coreset:
                    if st_i % max(1, (len(c_order) + 3) // 4) == 0:
                        rng.shuffle(c_order)
                    mb_c = [teacher_coreset[c_order[(st_i * 4 + j) % len(c_order)]] for j in range(min(4, len(c_order)))]
                    for xc, pl_c, p_c, idx_c, tail_c in mb_c:
                        lg = self.forward(xc, recurrence_steps=r_t, adaptive_halt=False, use_shell=False)
                        ans_lg = lg[0, pl_c - 1 : -1, :].float()
                        y_ans = xc[0, pl_c:]
                        ce_c = F.cross_entropy(ans_lg, y_ans)
                        kl_c = _kl_against_packed(ans_lg, p_c, idx_c, tail_c)
                        ((skill_ce_weight * ce_c + skill_kl_weight * kl_c) / float(len(mb_c))).backward()

                # (c) Pure exact Residual-Tail KL base anchor (ZERO ce_b memorization -> unbiased held-out PPL gate!)
                if teacher_base_probs and base_kl_weight > 0.0:
                    n_b_acc = min(2, len(teacher_base_probs))
                    for b_off in range(n_b_acc):
                        xb, p_b, idx_b, tail_b = teacher_base_probs[(st_i * n_b_acc + b_off) % len(teacher_base_probs)]
                        lg_b = self.forward(xb, recurrence_steps=r_t, adaptive_halt=False, use_shell=False)
                        kl_b = _kl_against_packed(lg_b[0, :-1, :], p_b, idx_b, tail_b)
                        (base_kl_weight * kl_b / float(n_b_acc)).backward()

                # Snapshot existing FFN slices before AdamW step for true 10x post-step plasticity split when expanded!
                old_ffn_snaps = None
                if expanded_old_dff is not None:
                    old_ffn_snaps = [
                        (
                            blk.mlp.gate_proj.weight[:expanded_old_dff].detach().clone(),
                            blk.mlp.up_proj.weight[:expanded_old_dff].detach().clone(),
                            blk.mlp.down_proj.weight[:, :expanded_old_dff].detach().clone(),
                        )
                        for blk in self.core
                    ]

                torch.nn.utils.clip_grad_norm_(train_params, 1.0)
                opt.step()

                if expanded_old_dff is not None and old_ffn_snaps is not None:
                    with torch.no_grad():
                        for blk, (og, ou, od) in zip(self.core, old_ffn_snaps):
                            # True 0.20x old vs 2.0x new step size -> new zero-init FFN neurons absorb the wave!
                            blk.mlp.gate_proj.weight[:expanded_old_dff].lerp_(og, 0.90)
                            blk.mlp.up_proj.weight[:expanded_old_dff].lerp_(ou, 0.90)
                            blk.mlp.down_proj.weight[:, :expanded_old_dff].lerp_(od, 0.90)

                # Early-stop as soon as all acceptance gates pass cleanly (prevents unnecessary Core drift!)
                if (st_i + 1) >= 20 and (st_i + 1) % 20 == 0 and (st_i + 1) < run_steps:
                    p_chk, s_chk, c_chk = _eval_pure_proton()
                    d_chk = (p_chk - base_ppl_pre) if base_chunks else 0.0
                    if d_chk <= max_ppl_drift and s_chk >= min_skill_acc and c_chk >= min_coreset_acc:
                        return p_chk, s_chk, c_chk
                    self.train()
            return _eval_pure_proton()

        snap_pre = _snapshot_core_coda()
        ppl_post, skill_acc, coreset_acc = _run_dual_kl_pass(steps, lr, seed)
        ppl_drift = (ppl_post - base_ppl_pre) if base_chunks else 0.0
        accepted = (ppl_drift <= max_ppl_drift) and (skill_acc >= min_skill_acc) and (coreset_acc >= min_coreset_acc)
        expanded_info = None

        if (not accepted) and allow_capacity_growth and growth_delta_d_ff > 0:
            _restore_core_coda(snap_pre)
            expanded_info = self.expand_proton_ffn_width(growth_delta_d_ff)
            ppl_post, skill_acc, coreset_acc = _run_dual_kl_pass(
                int(steps * 1.25), lr, seed + 77, expanded_old_dff=int(expanded_info["old_d_ff"])
            )
            ppl_drift = (ppl_post - base_ppl_pre) if base_chunks else 0.0
            accepted = (ppl_drift <= max_ppl_drift) and (skill_acc >= min_skill_acc) and (coreset_acc >= min_coreset_acc)

        if not accepted:
            _restore_core_coda(snap_pre)
            self.freeze_proton()
            return {
                "promoted": False,
                "rolled_back": True,
                "generation": int(self.generation.item()),
                "base_ppl_pre": round(base_ppl_pre, 3),
                "base_ppl_post": round(ppl_post, 3),
                "ppl_drift": round(ppl_drift, 4),
                "skill_acc": round(skill_acc, 3),
                "coreset_acc": round(coreset_acc, 3),
                "expanded": expanded_info,
            }

        # Promotion ACCEPTED -> freeze Gen-(g+1) Proton, save coreset, recycle Shells, recalibrate immune_gate!
        self.freeze_proton()
        with torch.no_grad():
            self.generation.add_(1)
            # Save compact coreset for future generations (deduplicated by prompt prefix)
            existing_cs = {tuple(ids_c[:pl_c].tolist()) for ids_c, pl_c in self.promoted_coreset}
            for oid_t in targets:
                oid_eps_cpu = [(ids.detach().cpu(), pl) for ids, pl, bid in self.episodic_buffer if bid == oid_t]
                for ids_c, pl_c in oid_eps_cpu[:coreset_per_orbital]:
                    pk = tuple(ids_c[:pl_c].tolist())
                    if pk not in existing_cs:
                        self.promoted_coreset.append((ids_c, pl_c))
                        existing_cs.add(pk)

            recycled_count = 0
            if recycle_shells:
                for oid_t in targets:
                    self.active_mask[oid_t] = False
                    self.orbitals[oid_t].reset_zero_init()
                    self.orbital_myelin[oid_t] = 0.0
                    self.orbital_utility[oid_t] = 0.0
                    self.orbital_reflex_valid[oid_t] = False
                    self.orbital_reflex_only[oid_t] = False
                    self.orbital_last_used[oid_t] = 0
                    self.engram.clear_branch(oid_t)
                    self._orbital_subprotos.pop(oid_t, None)
                    self._orbital_samples.pop(oid_t, None)
                    recycled_count += 1
                self.episodic_buffer = [ep for ep in self.episodic_buffer if ep[2] not in targets]
                self.router._invalidate_cache()

            # FM-14: Re-calibrate immune_gate on new Core/Coda (Prelude + vacuum_basis stay untouched!)
            immune_recalibrated = False
            if neutral_cal_ids is not None and len(neutral_cal_ids) >= 8:
                self.immune_centered.fill_(False)
                raw_recs = [self._extract_immune_record(ids_i) for ids_i in list(neutral_cal_ids)[:128]]
                for st_idx in range(5):
                    st_mu = torch.stack([r["layer_means"][st_idx] for r in raw_recs], dim=0).mean(dim=0)
                    lt_mu = torch.stack([r["layer_lasts"][st_idx] for r in raw_recs], dim=0).mean(dim=0)
                    self.immune_stage_means[st_idx].copy_(st_mu.to(self.immune_stage_means.dtype))
                    self.immune_last_means[st_idx].copy_(lt_mu.to(self.immune_last_means.dtype))
                self.immune_centered.fill_(True)
                imm_recs = [
                    {
                        "layer_means": {i: r["layer_means"][i] - self.immune_stage_means[i].to(r["layer_means"][i].device).float() for i in range(5)},
                        "layer_lasts": {i: r["layer_lasts"][i] - self.immune_last_means[i].to(r["layer_lasts"][i].device).float() for i in range(5)},
                        "pred_stats": r["pred_stats"],
                    }
                    for r in raw_recs
                ]
                self.immune_gate.calibrate(imm_recs)
                # Refresh immune_gate anchors & quarantine in the new Gen-(g+1) Core/Coda coordinates (FM-14!)
                self.immune_gate.reset_anchors_and_quarantine()
                for ids_a, _pl_a in self.promoted_coreset:
                    self.register_hygiene_anchor(ids_a)
                for ids_e, _pl_e, _bid_e in self.episodic_buffer:
                    self.register_hygiene_anchor(ids_e)
                immune_recalibrated = True

        return {
            "promoted": True,
            "rolled_back": False,
            "generation": int(self.generation.item()),
            "promoted_orbitals": targets,
            "recycled_orbitals": recycled_count,
            "active_orbitals_after": int(self.active_mask.sum().item()),
            "base_ppl_pre": round(base_ppl_pre, 3),
            "base_ppl_post": round(ppl_post, 3),
            "ppl_drift": round(ppl_drift, 4),
            "skill_acc": round(skill_acc, 3),
            "coreset_acc": round(coreset_acc, 3),
            "coreset_size": len(self.promoted_coreset),
            "expanded": expanded_info,
            "immune_recalibrated": immune_recalibrated,
        }

    # --------------------------------------------------------------------------
    # Verifiable RLVR Sandbox Apprenticeship — Production GRPO + Schulman k3 KL Tether (FM-19)
    # --------------------------------------------------------------------------
    def learn_from_verifier_rlvr(
        self,
        tasks: Sequence[Tuple[torch.Tensor, Callable[[torch.Tensor], Tuple[Any, ...]]]],
        max_new_tokens: int = 8,
        r_explore: int = 4,
        n_rollouts: int = 6,
        n_rounds: int = 3,
        temperature: float = 0.85,
        eos_token_id: Optional[int] = None,
        verified_span_tokens: Optional[int] = None,
        train_steps: int = 60,
        lr: float = 5e-3,
        engram_dropout: Optional[float] = None,
        skill_mode: bool = True,
        distill_to_r1: bool = False,
        min_mastery_for_myelin: float = 0.75,
        early_stop_loss: float = 0.0,
        beta_kl: float = 0.01,
        clip_eps: float = 0.20,
        ppo_epochs: int = 2,
        target_kl: float = 0.25,
        entropy_coef: float = 0.005,
        sft_anchor_steps: Optional[int] = None,
        val_fraction: float = 0.20,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Production GRPO Verifiable RLVR on Native ValenceShell Orbitals (FM-19).

        - **Batched Parallel Rollouts (`B = n_rollouts`):** generates greedy + G-1 stochastic rollouts
          in a single batched forward pass per decoding step (with per-rollout EOS stopping).
        - **Group-Relative Positive + Negative Advantages:** `A_k = (r_k - mean) / (std + 1e-4)` over
          graded partial rewards `rew in [0, 1]` and optional `(passed, rew, verified_end_idx)`.
        - **Memory-Safe Schulman `k3` KL Tether:** caches strictly token-level Frozen-Proton `ref_lp`
          (`O(T)` memory instead of `O(T * V)` — 50,000x less VRAM at `V=50K..152K`!) and optimizes
          clipped surrogate + unbiased non-negative `k3 = exp(ref - new) - (ref - new) - 1`, with
          token-level Dr.GRPO normalization, `ppo_epochs` full-dataset cycling, and `target_kl` early stop.
        - **Held-Out Validation Gate (FM-19):** splits `val_fraction` (when `len(tasks) >= 5`) to gate
          R_explore -> R=1 myelination and reports per-round reward/pass-rate/KL/clip telemetry.
        """
        assert bool(self.proton_frozen.item()), "Call freeze_proton() before RLVR apprenticeship!"
        dev = self.embed_tokens.weight.device
        n_all = len(tasks)
        if n_all == 0:
            return {"tasks": 0, "solved_tasks": 0, "orbital": None, "myelinated": False}

        # Internal held-out validation split (when >= 5 tasks) so myelination never overfits train!
        if val_fraction > 0.0 and n_all >= 5:
            n_val = max(1, int(round(n_all * float(val_fraction))))
            train_tasks = list(tasks[:-n_val])
            val_tasks = list(tasks[-n_val:])
        else:
            train_tasks = list(tasks)
            val_tasks = []

        def _call_verifier(vfn, comp_ids: torch.Tensor) -> Tuple[bool, float, Optional[int]]:
            res = vfn(comp_ids)
            if len(res) >= 3:
                return bool(res[0]), float(res[1]), (None if res[2] is None else int(res[2]))
            return bool(res[0]), float(res[1]), None

        # Precompute route vectors & token packs across train prompts (keyed by t_idx so skips never misalign!)
        self.eval()
        train_prompt_rv_map: Dict[int, torch.Tensor] = {}
        train_prompt_rvs: List[torch.Tensor] = []
        train_prompt_toks: List[Tuple[torch.Tensor, torch.Tensor]] = []
        with torch.no_grad():
            for t_i, (p_ids, _) in enumerate(train_tasks):
                if 1 <= int(p_ids.numel()) < self.cfg.max_seq_len:
                    rv, u_tok, w_sal = self._extract_prompt_route_and_tokens(p_ids, prompt_end=int(p_ids.numel()))
                    train_prompt_rv_map[t_i] = rv
                    train_prompt_rvs.append(rv)
                    train_prompt_toks.append((u_tok, w_sal))
            skill_res_proto = self._compute_resonant_prototype(train_prompt_toks) if skill_mode else None

        eff_rlvr_edrop = (1.0 if skill_mode else 0.50) if engram_dropout is None else float(engram_dropout)
        solved_map: Dict[int, Tuple[torch.Tensor, int]] = {}
        total_rollouts = 0
        passed_rollouts = 0
        effective_groups = 0
        orb_id: Optional[int] = None
        grpo_opt: Optional[torch.optim.Optimizer] = None
        orb_params: List[nn.Parameter] = []
        last_grpo_loss = 0.0
        last_sft_loss = None
        mean_kl_last = 0.0
        mean_ref_kl_last = 0.0
        clip_frac_last = 0.0
        mean_reward_by_round: List[float] = []
        pass_rate_by_round: List[float] = []

        rng_py = random.Random(seed)
        torch_gen = torch.Generator(device=dev)
        torch_gen.manual_seed(seed)

        def _sample_rollouts_batched(p_ids: torch.Tensor, g_cnt: int, temp: float) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
            """Generate all `g_cnt` rollouts in parallel (`k=0` greedy, `k=1..G-1` temp-sampled)."""
            p_1d = p_ids.to(dev)
            p_l = int(p_1d.numel())
            cur = p_1d.unsqueeze(0).expand(g_cnt, -1).clone()  # (G, p_l)
            finished = torch.zeros(g_cnt, dtype=torch.bool, device=dev)
            lps_steps: List[torch.Tensor] = []
            gen_lens = torch.zeros(g_cnt, dtype=torch.long, device=dev)
            eos_id = int(eos_token_id) if eos_token_id is not None else -1

            for _ in range(max_new_tokens):
                if cur.size(1) >= self.cfg.max_seq_len or bool(finished.all().item()):
                    break
                lg = self.forward(
                    cur, recurrence_steps=r_explore, adaptive_halt=False,
                    prompt_start=0, prompt_end=p_l,
                    forced_orbital=orb_id if (orb_id is not None) else None,
                    use_shell=(orb_id is not None), engram_dropout_override=eff_rlvr_edrop, use_reflex_override=False,
                )
                nl = lg[:, -1, :].float()  # (G, V)
                logp_all = F.log_softmax(nl, dim=-1)
                nt = torch.empty(g_cnt, dtype=torch.long, device=dev)
                # Slot 0: greedy baseline; Slots 1..G-1: stochastic exploration
                nt[0] = nl[0].argmax(dim=-1)
                if g_cnt > 1:
                    if temp > 0.0:
                        probs = F.softmax(nl[1:] / max(float(temp), 1e-4), dim=-1)
                        nt[1:] = torch.multinomial(probs, num_samples=1, generator=torch_gen).squeeze(-1)
                    else:
                        nt[1:] = nl[1:].argmax(dim=-1)
                if eos_id >= 0:
                    nt = torch.where(finished, torch.full_like(nt, eos_id), nt)
                step_lp = logp_all.gather(1, nt.unsqueeze(1)).squeeze(1)
                lps_steps.append(step_lp)
                gen_lens = gen_lens + (~finished).long()
                cur = torch.cat([cur, nt.unsqueeze(1)], dim=1)
                if eos_id >= 0:
                    finished = finished | (nt == eos_id)

            seqs_out: List[torch.Tensor] = []
            lps_out: List[torch.Tensor] = []
            lp_mat = torch.stack(lps_steps, dim=1) if lps_steps else torch.zeros(g_cnt, 0, device=dev)
            for k_i in range(g_cnt):
                gl = int(gen_lens[k_i].item())
                seqs_out.append(cur[k_i, : p_l + gl].detach().cpu())
                lps_out.append(lp_mat[k_i, :gl].detach().cpu())
            return seqs_out, lps_out

        g_size = max(2, int(n_rollouts))
        for rd in range(max(1, int(n_rounds))):
            self.eval()
            # Keep records grouped by prompt so every minibatch preserves exact zero-mean group advantage cancellation!
            prompt_groups: List[List[Tuple[torch.Tensor, int, torch.Tensor, float]]] = []
            rd_rews: List[float] = []
            rd_passes = 0

            with torch.no_grad():
                for t_idx, (prompt_ids, verify_fn) in enumerate(train_tasks):
                    p_len = int(prompt_ids.numel())
                    if p_len < 1 or p_len >= self.cfg.max_seq_len:
                        continue
                    b_seqs, b_lps = _sample_rollouts_batched(prompt_ids, g_size, temperature)
                    roll_seqs, roll_lps, roll_rews, roll_passed, roll_ends = [], [], [], [], []
                    for gen_ids, old_lps in zip(b_seqs, b_lps):
                        total_rollouts += 1
                        comp_ids = gen_ids[p_len:]
                        if comp_ids.numel() < 1:
                            continue
                        passed, rew, end_idx = _call_verifier(verify_fn, comp_ids)
                        rd_rews.append(rew)
                        if passed:
                            passed_rollouts += 1
                            rd_passes += 1
                        roll_seqs.append(gen_ids)
                        roll_lps.append(old_lps)
                        roll_rews.append(rew)
                        roll_passed.append(passed)
                        roll_ends.append(end_idx)

                    if not roll_rews:
                        continue
                    best_k, best_r = -1, -1e9
                    for k_i, (ps_k, rw_k) in enumerate(zip(roll_passed, roll_rews)):
                        if ps_k and rw_k > best_r:
                            best_r, best_k = rw_k, k_i
                    if best_k >= 0:
                        g_best = roll_seqs[best_k]
                        comp_b = g_best[p_len:]
                        span_cap = roll_ends[best_k] if roll_ends[best_k] is not None else verified_span_tokens
                        if span_cap is not None:
                            kept_c = comp_b[: max(1, int(span_cap))].detach().cpu()
                            if eos_token_id is not None and (kept_c.numel() == 0 or int(kept_c[-1].item()) != int(eos_token_id)):
                                kept_c = torch.cat([kept_c, torch.tensor([int(eos_token_id)], dtype=torch.long)])
                            trimmed = torch.cat([prompt_ids.detach().cpu(), kept_c], dim=0)
                        else:
                            trimmed = g_best
                        solved_map[t_idx] = (trimmed, p_len)

                    # GRPO group-relative advantages A_k = (r_k - mu) / (std + 1e-4)
                    # Damp partial-only groups (no passing rollout) by 0.25x so format bonus never reinforces wrong answers!
                    r_t = torch.tensor(roll_rews, dtype=torch.float32)
                    r_std = float(r_t.std(unbiased=False).item())
                    if r_std > 1e-5:
                        effective_groups += 1
                        advs = (r_t - r_t.mean()) / (r_std + 1e-4)
                        if not any(roll_passed):
                            advs = advs * 0.25
                        grp_recs: List[Tuple[torch.Tensor, int, torch.Tensor, float]] = []
                        for g_k, lp_k, a_k, e_k in zip(roll_seqs, roll_lps, advs.tolist(), roll_ends):
                            span_k = e_k if e_k is not None else verified_span_tokens
                            if span_k is not None:
                                keep_n = min(int(lp_k.numel()), max(1, int(span_k)))
                                g_k = g_k[: p_len + keep_n]
                                lp_k = lp_k[:keep_n]
                            if lp_k.numel() > 0:
                                grp_recs.append((g_k, p_len, lp_k, float(a_k)))
                        if grp_recs:
                            prompt_groups.append(grp_recs)

            if rd_rews:
                mean_reward_by_round.append(round(sum(rd_rews) / float(len(rd_rews)), 4))
                pass_rate_by_round.append(round(rd_passes / float(len(rd_rews)), 4))

            if not solved_map and not prompt_groups:
                continue

            # Spawn orbital & persistent GRPO optimizer ONCE (never reset Adam moments between rounds!)
            if orb_id is None:
                init_rvs = [train_prompt_rv_map[i] for i in sorted(solved_map.keys()) if i in train_prompt_rv_map] or train_prompt_rvs
                orb_id = self.spawn_orbital(init_rvs, skill_mode=skill_mode, resonant_proto=skill_res_proto)
                orb_params = list(self.orbitals[orb_id].down.parameters()) + list(self.orbitals[orb_id].up.parameters())
                grpo_opt = torch.optim.AdamW(orb_params, lr=lr, weight_decay=1e-3 if skill_mode else 1e-4)

            # 1) Production GRPO Clipped Policy Gradient + Bounded Schulman k3 KL Tether
            if prompt_groups and grpo_opt is not None:
                # Cache strictly TOKEN-LEVEL Frozen-Proton reference log-probs per group: O(T) VRAM!
                ref_groups: List[List[torch.Tensor]] = []
                self.eval()
                with torch.no_grad():
                    for grp in prompt_groups:
                        r_g: List[torch.Tensor] = []
                        for g_k, pl_k, _lp_k, _a_k in grp:
                            xg = g_k.unsqueeze(0).to(dev)
                            y_c = xg[0, pl_k:]
                            lg_ref = self.forward(xg, recurrence_steps=r_explore, adaptive_halt=False, use_shell=False)
                            rlp = F.log_softmax(lg_ref[0, pl_k - 1 : -1, :].float(), dim=-1).gather(1, y_c.unsqueeze(1)).squeeze(1)
                            r_g.append(rlp.detach().cpu())
                        ref_groups.append(r_g)

                for i in range(self.cfg.max_branches):
                    for p in self.orbitals[i].parameters():
                        p.requires_grad_(False)
                for p in orb_params:
                    p.requires_grad_(True)
                self.engram.tables.requires_grad_(False)

                self.train()
                g_idxs = list(range(len(prompt_groups)))
                mb_groups = min(4, len(g_idxs))
                kl_stopped = False
                rd_ppo_kl_sum, rd_ref_kl_sum, rd_clip_sum, rd_tok_total = 0.0, 0.0, 0.0, 0
                for _ep in range(max(1, int(ppo_epochs))):
                    rng_py.shuffle(g_idxs)
                    for start_i in range(0, len(g_idxs), mb_groups):
                        mb_g = g_idxs[start_i : start_i + mb_groups]
                        grpo_opt.zero_grad(set_to_none=True)
                        tok_loss_sum = torch.zeros((), device=dev, dtype=torch.float32)
                        tok_count = 0
                        ppo_kl_acc = 0.0
                        ref_kl_acc = 0.0
                        clip_acc = 0.0
                        for g_i in mb_g:
                            grp = prompt_groups[g_i]
                            r_grp = ref_groups[g_i]
                            for (g_k, pl_k, old_lp_k, adv_k), r_lp_k in zip(grp, r_grp):
                                xg = g_k.unsqueeze(0).to(dev)
                                y_c = xg[0, pl_k:]
                                lg_new = self.forward(
                                    xg, recurrence_steps=r_explore, adaptive_halt=False, prompt_end=pl_k,
                                    forced_orbital=orb_id, use_shell=True, engram_dropout_override=eff_rlvr_edrop, use_reflex_override=False,
                                )
                                new_logp_all = F.log_softmax(lg_new[0, pl_k - 1 : -1, :].float(), dim=-1)
                                new_lp = new_logp_all.gather(1, y_c.unsqueeze(1)).squeeze(1)
                                n_t = int(new_lp.numel())
                                old_lp = old_lp_k.to(dev).float()[:n_t]
                                ref_lp = r_lp_k.to(dev).float()[:n_t]

                                log_ratio = torch.clamp(new_lp - old_lp, min=-4.0, max=4.0)
                                ratio = torch.exp(log_ratio)
                                adv_t = torch.tensor(adv_k, device=dev, dtype=torch.float32)
                                surr1 = ratio * adv_t
                                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
                                pg_tok = -torch.minimum(surr1, surr2)

                                # Per-round PPO trust-region KL (resets to 0.0 every round for target_kl early-stop!)
                                log_r_old = torch.clamp(old_lp - new_lp, min=-4.0, max=4.0)
                                ppo_kl_tok = torch.exp(log_r_old) - log_r_old - 1.0

                                # Off-policy bounded Schulman k3 ref KL: ratio.detach() eliminates 1/pi_new pole!
                                log_r_ref = torch.clamp(ref_lp - new_lp, min=-4.0, max=4.0)
                                ref_kl_k3 = ratio.detach() * (torch.exp(log_r_ref) - log_r_ref - 1.0)

                                if entropy_coef > 0.0:
                                    probs_new = new_logp_all.exp()
                                    ent_tok = -(probs_new * new_logp_all).sum(dim=-1)
                                    tok_obj = pg_tok + float(beta_kl) * ref_kl_k3 - float(entropy_coef) * ent_tok
                                else:
                                    tok_obj = pg_tok + float(beta_kl) * ref_kl_k3

                                tok_loss_sum = tok_loss_sum + tok_obj.sum()
                                tok_count += n_t
                                ppo_kl_acc += float(ppo_kl_tok.detach().sum().item())
                                ref_kl_acc += float(ref_kl_k3.detach().sum().item())
                                clip_acc += float(((ratio - 1.0).abs() > clip_eps).float().sum().item())

                        if tok_count > 0:
                            batch_loss = tok_loss_sum / float(tok_count)
                            batch_loss.backward()
                            torch.nn.utils.clip_grad_norm_(orb_params, 1.0)
                            grpo_opt.step()
                            last_grpo_loss = float(batch_loss.item())
                            mb_ppo_kl = ppo_kl_acc / float(tok_count)
                            rd_ppo_kl_sum += ppo_kl_acc
                            rd_ref_kl_sum += ref_kl_acc
                            rd_clip_sum += clip_acc
                            rd_tok_total += tok_count
                            mean_kl_last = rd_ppo_kl_sum / float(rd_tok_total)
                            mean_ref_kl_last = rd_ref_kl_sum / float(rd_tok_total)
                            clip_frac_last = rd_clip_sum / float(rd_tok_total)
                            if target_kl > 0.0 and mb_ppo_kl > float(target_kl):
                                kl_stopped = True
                                break
                    if kl_stopped:
                        break

            # 2) Mild optional verified-positive SFT anchor (preserves GRPO KL tether; records episodes!)
            eff_sft = int(sft_anchor_steps) if sft_anchor_steps is not None else max(8, min(18, train_steps // 3))
            if solved_map:
                verified_seqs = list(solved_map.values())
                if eff_sft > 0:
                    learn_res = self.learn_domain_batch(
                        verified_seqs,
                        steps=eff_sft,
                        recurrence_steps=r_explore,
                        lr=lr,
                        batch_size=min(8, len(verified_seqs)),
                        forced_orbital=orb_id,
                        engram_dropout=eff_rlvr_edrop,
                        skill_mode=skill_mode,
                        early_stop_loss=early_stop_loss,
                        seed=seed + rd * 101,
                    )
                    orb_id = int(learn_res["orbital"])
                    last_sft_loss = learn_res["loss"]
                else:
                    self._record_episodes_dedup(verified_seqs, orb_id)
                    self.orbital_utility[orb_id] = max(float(self.orbital_utility[orb_id].item()), 0.35)

            # Update skill prototype across rounds so subsequent dynamic evaluations route cleanly
            if skill_mode and train_prompt_rvs and len(solved_map) >= max(2, len(train_tasks) // 2):
                self._add_multi_prototypes(orb_id, train_prompt_rvs, skill_mode=True, resonant_proto=skill_res_proto)

            if len(solved_map) >= len(train_tasks) and len(mean_reward_by_round) >= 2 and mean_reward_by_round[-1] >= 0.90:
                break

        if orb_id is None or (not solved_map and effective_groups == 0):
            return {
                "tasks": len(tasks),
                "train_tasks": len(train_tasks),
                "val_tasks": len(val_tasks),
                "solved_tasks": 0,
                "total_rollouts": total_rollouts,
                "passed_rollouts": passed_rollouts,
                "effective_groups": effective_groups,
                "mean_reward_by_round": mean_reward_by_round,
                "pass_rate_by_round": pass_rate_by_round,
                "orbital": None,
                "myelinated": False,
            }

        # Ensure full skill prototype is active before held-out val evaluation if competence met
        if skill_mode and train_prompt_rvs and len(solved_map) >= max(1, len(train_tasks) // 3):
            self._add_multi_prototypes(orb_id, train_prompt_rvs, skill_mode=True, resonant_proto=skill_res_proto)

        # Evaluate internal held-out val split (FM-19: strictly gates R_explore -> R=1 myelination!)
        self.eval()
        val_hits = 0
        if val_tasks:
            with torch.no_grad():
                for p_v, vfn_v in val_tasks:
                    g_v, _ = self.generate_dynamic(
                        p_v, max_new_tokens=max_new_tokens, recurrence_steps=r_explore,
                        adaptive_halt=False, reroute_window=int(p_v.numel()), reroute_every=0,
                        temperature=0.0, eos_token_id=eos_token_id, use_shell=True,
                    )
                    ok_v, _, _ = _call_verifier(vfn_v, g_v[int(p_v.numel()):])
                    val_hits += int(ok_v)
            val_ratio = float(val_hits) / float(len(val_tasks))
        else:
            val_ratio = float(len(solved_map)) / float(max(1, len(train_tasks)))

        solved_ratio = float(len(solved_map)) / float(max(1, len(train_tasks)))
        distill_res = None
        if distill_to_r1 and solved_ratio >= float(min_mastery_for_myelin) and val_ratio >= float(min_mastery_for_myelin):
            distill_res = self.sleep_distill_latent(
                orbital_idx=orb_id,
                r_teacher=r_explore,
                steps=80,
                lr=lr,
            )
        return {
            "tasks": len(tasks),
            "train_tasks": len(train_tasks),
            "val_tasks": len(val_tasks),
            "solved_tasks": len(solved_map),
            "solved_ratio": round(solved_ratio, 3),
            "val_ratio": round(val_ratio, 3),
            "total_rollouts": total_rollouts,
            "passed_rollouts": passed_rollouts,
            "effective_groups": effective_groups,
            "mean_reward_by_round": mean_reward_by_round,
            "pass_rate_by_round": pass_rate_by_round,
            "mean_kl": round(mean_kl_last, 4),
            "mean_ref_kl": round(mean_ref_kl_last, 4),
            "clip_fraction": round(clip_frac_last, 4),
            "orbital": orb_id,
            "grpo_loss": round(last_grpo_loss, 4),
            "learn_loss": last_sft_loss,
            "myelinated": bool(distill_res is not None and distill_res.get("post_myelin", 0.0) >= 0.75),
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
