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
        )
        self.zone_refiner = ZoneRefiningConsolidator(num_passes=2, anneal_steps=25, anneal_lr=6e-3)

        # Continual lifecycle buffers (all registered for clean state_dict/device moves)
        self.register_buffer("active_mask", torch.zeros(cfg.max_branches, dtype=torch.bool))
        self.register_buffer("orbital_myelin", torch.zeros(cfg.max_branches))
        self.register_buffer("orbital_utility", torch.zeros(cfg.max_branches))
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
        self.episodic_buffer: List[Tuple[torch.Tensor, int, int]] = []  # (input_ids_1d, prompt_len, orbital_id)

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

        stages = [emb_raw, e, s1, s2, h_normed]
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
            # Calibrate compact native d_route TwoSignalCytokineGate strictly on unlabeled Self!
            if len(flat_ids) >= 8:
                imm_recs = [self._extract_immune_record(ids_i) for ids_i in flat_ids[:128]]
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
        last_token_only: bool = False,
    ) -> torch.Tensor:
        h = s
        for blk in self.coda:
            h = blk(h, cos, sin)
        if last_token_only:
            h = h[:, -1:, :]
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
            eff_eng_drop = float(engram_dropout_override) if engram_dropout_override is not None else (0.20 if self.training else 0.0)
            eng_emb = self.engram.fetch_embedding(
                route_vec,
                alpha,
                engram_dropout=eff_eng_drop,
                training=self.training and (eff_eng_drop > 0.0),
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
            and bool((route["weighted_myelin"] >= 0.75).all().item())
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

            if return_telemetry and s_prev is not None:
                with torch.no_grad():
                    d_rel = float(((s.float() - s_prev.float()).norm(dim=-1) / (s.float().norm(dim=-1) + 1e-6)).mean().item())
                    deltas_trace.append(round(d_rel, 4))

            # System-2 Predictive Fixed-Point Convergence + Low-Entropy Early Halting
            # Uses last_token_only=True so lm_head projects ONLY 1 position instead of all seq_len tokens!
            if adaptive_halt and not self.training and not myelin_reflex and steps_taken < eff_budget:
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
        # Because reflex_up.weight is zero-initialized, undistilled orbitals output exact 0.0 at R=1,
        # while distilled/dendritic orbitals execute cleanly at R=1 regardless of adaptive_halt flag!
        if use_reflex_override is not None:
            use_reflex = bool(use_reflex_override)
        else:
            use_reflex = (steps_taken == 1) and (float(alpha.abs().max().item()) > 0.0)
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
        r_steps = max(1, min(int(recurrence_steps), self.cfg.max_recurrence))
        cos, sin = self._get_rope(seq_len, input_ids.device, self.embed_tokens.weight.dtype)
        e = self.embed_tokens(input_ids)
        for blk in self.prelude:
            e = blk(e, cos, sin)
        e_n = self.prelude_norm(e)
        s: Optional[torch.Tensor] = None
        step_logits: List[torch.Tensor] = []
        for r in range(r_steps):
            u = e_n if s is None else self.input_adapter(torch.cat([self.core_in_norm(s), e_n], dim=-1))
            u = u + self.step_embed.weight[r].to(u.dtype).view(1, 1, -1)
            s = u
            for blk in self.core:
                s = blk(s, cos, sin)
            step_logits.append(self._run_coda(s, cos, sin))
        return step_logits

    # --------------------------------------------------------------------------
    # Multi-Prototype Sub-Key Calibration (Fixes 32B 1-Sphere Template-Swap Gap!)
    # --------------------------------------------------------------------------
    @torch.no_grad()
    def _add_multi_prototypes(
        self,
        orbital_idx: int,
        vecs: List[torch.Tensor],
        skill_mode: bool = False,
    ) -> None:
        """Store data-calibrated Yukawa balls (tight per-entity balls OR unified skill ball)."""
        if not vecs:
            return
        dev = self.embed_tokens.weight.device
        existing = list(self._orbital_subprotos.get(orbital_idx, []))
        pts = [F.normalize(v.detach().to(dev).float(), dim=-1, eps=1e-6) for v in vecs]

        if skill_mode:
            clusters: List[List[torch.Tensor]] = [pts]
        else:
            # Cluster tightly shared entity/paraphrase variants (cos >= 0.88) while keeping distinct entities separate
            clusters = []
            for pt in pts:
                placed = False
                for cl in clusters:
                    cent = F.normalize(torch.stack(cl, dim=0).mean(dim=0), dim=-1, eps=1e-6)
                    if float(torch.dot(pt, cent).item()) >= 0.88:
                        cl.append(pt)
                        placed = True
                        break
                if not placed:
                    clusters.append([pt])

        protos_list = [F.normalize(torch.stack(cl, dim=0).mean(dim=0), dim=-1, eps=1e-6) for cl in clusters]
        # Gather external prototypes from other active orbitals + existing sub-prototypes for cross-orbital r_sep
        external_protos: List[torch.Tensor] = []
        for other_id, sp_list in self._orbital_subprotos.items():
            if other_id != orbital_idx and bool(self.active_mask[other_id].item()):
                external_protos.extend(v.to(dev).float() for v, _, _ in sp_list)

        new_subprotos: List[Tuple[torch.Tensor, float, float]] = list(existing)
        q_vac = (
            F.normalize(self._vacuum_vecs.to(dev).float(), dim=-1, eps=1e-6)
            if (self._vacuum_vecs is not None and self._vacuum_vecs.numel() > 0)
            else None
        )
        for c_idx, (cl, proto) in enumerate(zip(clusters, protos_list)):
            st = torch.stack(cl, dim=0)
            r_cl = torch.sqrt(torch.clamp(2.0 * (1.0 - torch.matmul(st, proto)), min=0.0) + 1e-12)
            r_max_cl = float(r_cl.max().item())

            if q_vac is not None:
                r_v = torch.sqrt(torch.clamp(2.0 * (1.0 - torch.matmul(q_vac, proto)), min=0.0) + 1e-12)
                r_vac_p05 = float(torch.quantile(r_v, q=0.05).item())
            else:
                r_v = None
                r_vac_p05 = 1.0

            if skill_mode:
                # Wider domain-level skill ball covering unseen inputs of the same skill family
                r_cut = min(0.75 * r_vac_p05, max(0.32, r_max_cl + 0.14))
            else:
                # Data-calibrated factual ball: covers paraphrase spread while blocking entity swaps!
                base_singleton = min(0.38, max(0.18, 0.28 * r_vac_p05))
                r_cut = min(0.48, max(base_singleton, r_max_cl + 0.08))

            # Respect separation from ALL other prototypes (current + existing + other active orbitals)
            peers = [op for j, op in enumerate(protos_list) if j != c_idx] + [
                ev.to(dev).float() for ev, _, _ in existing if float(torch.dot(proto, ev.to(dev).float()).item()) < 0.96
            ] + external_protos
            if peers:
                other_dists = [
                    float(torch.sqrt(torch.clamp(2.0 * (1.0 - torch.dot(proto, op)), min=0.0) + 1e-12).item())
                    for op in peers
                ]
                r_sep = min(other_dists)
                # Never shrink below r_max_cl + 0.03 (guarantees zero self-silencing!)
                r_cut = min(r_cut, max(r_max_cl + 0.03, 0.48 * r_sep))

            sk_lam = max(0.24, r_cut)
            lam_t = torch.tensor(sk_lam, device=dev, dtype=torch.float32)
            sk_phi = float(self.router.yukawa_energy(torch.tensor(r_cut, device=dev, dtype=torch.float32), lam_t).item())
            e_edge = float(self.router.yukawa_energy(torch.tensor(r_max_cl, device=dev, dtype=torch.float32), lam_t).item())
            if r_v is not None:
                vac_hi = float(torch.quantile(self.router.yukawa_energy(r_v, lam_t), q=0.98).item()) + 0.02
                sk_phi = max(sk_phi, min(vac_hi, 0.85 * e_edge))
            replaced = False
            for idx_e, (ev, _, _) in enumerate(new_subprotos):
                if float(torch.dot(proto, ev.to(dev).float()).item()) >= 0.96:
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
    def spawn_orbital(self, init_vecs: List[torch.Tensor], skill_mode: bool = False) -> int:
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
        self._add_multi_prototypes(idx, init_vecs, skill_mode=skill_mode)
        return idx

    def _record_episodes_dedup(self, sequences: Sequence[Tuple[torch.Tensor, int]], orb_id: int, max_per_orbital: int = 64) -> None:
        existing_keys = {
            (tuple(ids.tolist()), int(pl), int(bid))
            for ids, pl, bid in self.episodic_buffer
            if bid == orb_id
        }
        for ids, p_len in sequences:
            c_ids = ids.detach().cpu()
            key = (tuple(c_ids.tolist()), int(p_len), int(orb_id))
            if key not in existing_keys:
                self.episodic_buffer.append((c_ids, int(p_len), int(orb_id)))
                existing_keys.add(key)
        orb_indices = [idx for idx, (_, _, bid) in enumerate(self.episodic_buffer) if bid == orb_id]
        if len(orb_indices) > max_per_orbital:
            drop_set = set(orb_indices[:-max_per_orbital])
            self.episodic_buffer = [ep for idx, ep in enumerate(self.episodic_buffer) if idx not in drop_set]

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
        engram_dropout: float = 0.20,
        skill_mode: bool = False,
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

        # 1. Extract native vector-space routing coordinates from Prelude (single no_grad pass)
        self.eval()
        route_vecs: List[torch.Tensor] = []
        with torch.no_grad():
            for ids, p_len in valid_seqs:
                x = ids.unsqueeze(0).to(dev)
                cos, sin = self._get_rope(x.size(1), dev, self.embed_tokens.weight.dtype)
                emb_raw = self.embed_tokens(x)
                e = emb_raw
                for blk in self.prelude:
                    e = blk(e, cos, sin)
                route_vecs.append(self._compute_route_vec(e, emb_raw=emb_raw, prompt_end=p_len)[0])

        # 2. Mitosis check with is_training=True (eliminates 0.35..0.65 dead-zone Orbital-0 overwrite!)
        if forced_orbital is not None and 0 <= forced_orbital < self.cfg.max_branches and bool(self.active_mask[forced_orbital].item()):
            orb_id = forced_orbital
            self._add_multi_prototypes(orb_id, route_vecs, skill_mode=skill_mode)
        elif not self.active_mask.any():
            orb_id = self.spawn_orbital(route_vecs, skill_mode=skill_mode)
        else:
            rv_mat = torch.stack(route_vecs, dim=0)
            r_chk = self._route_native(rv_mat, is_training=True)
            if float(r_chk["alpha_0"].mean().item()) >= 0.35:
                orb_id = self.spawn_orbital(route_vecs, skill_mode=skill_mode)
            else:
                orb_id = int(r_chk["alpha"].mean(dim=0).argmax().item())
                self._add_multi_prototypes(orb_id, route_vecs, skill_mode=skill_mode)

        # 3. Train strictly this orbital's down/up + Engram tables (zero WD on engram.tables; frozen engram_to_model!)
        for i in range(self.cfg.max_branches):
            for p in self.orbitals[i].parameters():
                p.requires_grad_(False)
        orb_core_params = list(self.orbitals[orb_id].down.parameters()) + list(self.orbitals[orb_id].up.parameters())
        for p in orb_core_params:
            p.requires_grad_(True)
        self.engram.tables.requires_grad_(True)

        opt = torch.optim.AdamW(
            [
                {"params": orb_core_params, "weight_decay": 1e-4},
                {"params": [self.engram.tables], "weight_decay": 0.0},
            ],
            lr=lr,
        )
        rng = random.Random(seed)
        self.train()
        last_loss = 0.0
        for st in range(steps):
            mb = [valid_seqs[i % len(valid_seqs)] for i in range(st * batch_size, st * batch_size + min(batch_size, len(valid_seqs)))]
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

        self.eval()
        for rv in route_vecs:
            self.engram.mark_seen(rv.unsqueeze(0), branch_idx=orb_id)
        self._record_episodes_dedup(valid_seqs, orb_id)
        self.orbital_utility[orb_id] = max(float(self.orbital_utility[orb_id].item()), 0.35)
        self.orbital_myelin[orb_id] = min(0.50, float(self.orbital_utility[orb_id].item()))
        return {"orbital": orb_id, "loss": round(last_loss, 4), "subprotos": len(self._orbital_subprotos[orb_id])}

    # --------------------------------------------------------------------------
    # System-2 (R_deep) -> System-1 (R=1) Latent Resonance Sleep Distillation!
    # --------------------------------------------------------------------------
    def sleep_distill_latent(
        self,
        orbital_idx: int,
        r_teacher: Optional[int] = None,
        steps: int = 60,
        lr: float = 5e-3,
        temperature: float = 1.5,
    ) -> Dict[str, Any]:
        """Fast (~50x cached) distillation of converged R_deep teacher into R=1 myelinated reflex.

        Precomputes frozen R=r_teacher logits and frozen R=1 Coda basal activations ONCE in
        `torch.no_grad()` (with engram_dropout=0.0), then trains ONLY `reflex_down`/`reflex_up`
        using exact token-averaged 2D KL + ground-truth CE on answer positions, gated by clean
        `eval()` mean_ce & max_tok_ce mastery before promoting `orbital_myelin -> 1.0`.
        """
        dev = self.embed_tokens.weight.device
        r_t = int(r_teacher if r_teacher is not None else self.cfg.default_train_recurrence)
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
                # Exact R=1 basal Coda output h (matching eval with engram_dropout=0.0 & require_seen_gate=True)
                cos, sin = self._get_rope(x.size(1), dev, self.embed_tokens.weight.dtype)
                emb_raw = self.embed_tokens(x)
                e = emb_raw
                for blk in self.prelude:
                    e = blk(e, cos, sin)
                rv = self._compute_route_vec(e, emb_raw=emb_raw, prompt_end=p_len)
                eng_emb = self.engram.fetch_embedding(rv, alpha_one, engram_dropout=0.0, training=False, require_seen_gate=True)
                eng_delta = self.engram_to_model(eng_emb.to(self.engram_to_model.weight.dtype)).float().unsqueeze(1)
                s1 = self._run_core_step(e, None, 0, cos, sin, alpha_one, eng_delta)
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

        # 2. Distill into R=1 System-1 reflex shortcut ONLY (preserves R_deep weights untouched!)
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
            # Exact 2D token-averaged KL (shape (N_ans, V) -> divides by N_ans, NOT 1!)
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

        if eval_mean_ce < 0.25 and eval_max_ce < 0.55:
            self.orbital_myelin[orbital_idx] = 1.0
            self.orbital_utility[orbital_idx] = 1.0
        return {
            "orbital": orbital_idx,
            "distilled": True,
            "r1_ce_loss": round(eval_mean_ce, 4),
            "r1_max_tok_ce": round(eval_max_ce, 4),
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
        if seq_len < 1:
            raise ValueError("route_sequence_windows requires seq_len >= 1")
        w_sz = max(1, min(int(window_size), self.cfg.max_seq_len))
        st_sz = max(1, int(stride))

        trace: List[Dict[str, Any]] = []
        end_pos = min(w_sz, seq_len)
        while True:
            start_pos = max(0, end_pos - w_sz)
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
        """Autoregressive generation with live mid-generation dynamic orbital re-routing & hysteresis."""
        was_train = self.training
        self.eval()
        dev = self.embed_tokens.weight.device
        cur = (input_ids.unsqueeze(0) if input_ids.ndim == 1 else input_ids[:1]).to(dev).clone()
        trace: List[Dict[str, Any]] = []
        w_sz = max(1, min(int(reroute_window), self.cfg.max_seq_len))
        locked_start = max(0, cur.size(1) - w_sz)
        locked_end = cur.size(1)

        for step in range(max_new_tokens):
            if cur.size(1) >= self.cfg.max_seq_len:
                break
            if step == 0:
                locked_end = cur.size(1)
                locked_start = max(0, locked_end - w_sz)
            elif reroute_every > 0 and step % reroute_every == 0:
                # Hysteresis check: switch mid-generation ONLY if the new trailing window cleanly
                # matches a known orbital (prevents dropping mid-answer to proton_fallback!)
                cand_end = cur.size(1)
                cand_start = max(0, cand_end - w_sz)
                xw = cur[:, cand_start:cand_end]
                cos_w, sin_w = self._get_rope(xw.size(1), dev, self.embed_tokens.weight.dtype)
                emb_w = self.embed_tokens(xw)
                ew = emb_w
                for blk in self.prelude:
                    ew = blk(ew, cos_w, sin_w)
                rv_c = self._compute_route_vec(ew, emb_raw=emb_w, prompt_end=xw.size(1), prompt_start=0)
                rt_c = self._route_native(rv_c, is_training=False)
                if rt_c["state"] == "shell_known":
                    locked_start, locked_end = cand_start, cand_end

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
                        eng_emb = self.engram.fetch_embedding(rv, alpha_one, engram_dropout=0.0, training=False, require_seen_gate=True)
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

        # 1. Extract Prelude route vectors
        route_vecs: List[torch.Tensor] = []
        for ids, p_len in valid_seqs:
            x = ids.unsqueeze(0).to(dev)
            cos, sin = self._get_rope(x.size(1), dev, self.embed_tokens.weight.dtype)
            emb_raw = self.embed_tokens(x)
            e = emb_raw
            for blk in self.prelude:
                e = blk(e, cos, sin)
            route_vecs.append(self._compute_route_vec(e, emb_raw=emb_raw, prompt_end=p_len)[0])

        # 2. Mitosis check with is_training=True (eliminates 0.35..0.65 dead-zone Orbital-0 overwrite!)
        if forced_orbital is not None and 0 <= forced_orbital < self.cfg.max_branches and bool(self.active_mask[forced_orbital].item()):
            orb_id = forced_orbital
            self._add_multi_prototypes(orb_id, route_vecs)
        elif not self.active_mask.any():
            orb_id = self.spawn_orbital(route_vecs)
        else:
            r_chk = self._route_native(torch.stack(route_vecs, dim=0), is_training=True)
            if float(r_chk["alpha_0"].mean().item()) >= 0.35:
                orb_id = self.spawn_orbital(route_vecs)
            else:
                orb_id = int(r_chk["alpha"].mean(dim=0).argmax().item())
                self._add_multi_prototypes(orb_id, route_vecs)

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
        # Reflex-only orbital always halts at R=1 when converged (and executes at R=1 even if adaptive_halt=False)
        self.orbital_utility[orb_id] = 1.0 if last_loss < 0.35 else 0.75
        self.orbital_myelin[orb_id] = 1.0 if last_loss < 0.35 else 0.75
        return {
            "orbital": orb_id,
            "loss": round(last_loss, 4),
            "subprotos": len(self._orbital_subprotos[orb_id]),
            "zero_global_backprop": True,
            "post_myelin": round(float(self.orbital_myelin[orb_id].item()), 3),
        }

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
        engram_dropout: float = 0.50,
        skill_mode: bool = True,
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
            if p_len < 1 or p_len >= self.cfg.max_seq_len:
                continue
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
                    reroute_window=p_len,
                    reroute_every=0,
                    temperature=temp_k,
                    eos_token_id=eos_token_id,
                    use_shell=True,
                )
                comp_ids = gen_ids[p_len:]
                if comp_ids.numel() < 1:
                    continue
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
            engram_dropout=engram_dropout,
            skill_mode=skill_mode,
            seed=seed,
        )
        distill_res = None
        if distill_to_r1:
            distill_res = self.sleep_distill_latent(
                orbital_idx=int(learn_res["orbital"]),
                r_teacher=r_explore,
                steps=80,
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
