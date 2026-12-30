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
import gc
import math
import os
import random
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint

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
    head_dim: Optional[int] = None
    d_ff: int = 768
    core_d_ff: Optional[int] = None
    n_prelude: int = 2
    n_core: int = 2
    n_coda: int = 2
    max_seq_len: int = 256
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    use_qk_norm: bool = False
    rope_layout: str = "interleaved"          # "interleaved" (from-scratch 54M) | "split_half" (Qwen3 / Llama / Gemma)
    upcycled_identity_r1: bool = False        # True -> exact R=1 pretrained identity + zero-init R>=2 recurrence!
    gradient_checkpointing: bool = False
    # Adaptive Latent Resonance
    max_recurrence: int = 8
    default_train_recurrence: int = 6
    bptt_steps: int = 4
    halt_delta_tol: float = 0.06
    halt_entropy_tol: float = 0.25
    latent_halting: bool = True               # FM-18: O(d) latent convergence halting (zero extra Coda passes!)
    # Native ValenceShell Organs
    max_branches: int = 8
    auto_grow_orbitals: bool = False
    orbital_grow_chunk: int = 8
    branch_rank: int = 32
    top_k: int = 2
    d_route: int = 128
    engram_heads: int = 16
    engram_bits: int = 6
    engram_d_val: int = 32
    max_subprotos_per_orbital: int = 16
    vacuum_pcs: int = 0                       # 0 -> auto (32 for d<=512, min(128, d//8) for d>512)
    # Official YaRN 128K RoPE extension + chunked KV-cached prefill
    rope_scaling_type: str = "none"           # "none", "yarn" (static HF-exact), or "dynamic_yarn" (exact <=orig, YaRN >orig)
    rope_scaling_factor: float = 1.0          # e.g. 4.0 for 32K -> 128K
    rope_original_max_pos: int = 32768
    rope_yarn_beta_fast: float = 32.0
    rope_yarn_beta_slow: float = 1.0
    prefill_chunk_size: int = 4096            # Chunked KV prefill window (O(chunk) peak activations up to 128K!)
    tie_word_embeddings: bool = True          # Persisted so untied lm_head models reload cleanly without aliasing!

    def resolved_head_dim(self) -> int:
        return int(self.head_dim) if self.head_dim is not None else (self.d_model // self.n_heads)

    def resolved_vacuum_pcs(self) -> int:
        if int(self.vacuum_pcs) > 0:
            return int(self.vacuum_pcs)
        return min(32, max(8, self.d_model // 8)) if self.d_model <= 512 else min(128, max(32, self.d_model // 8))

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
            engram_heads=12,
            engram_bits=8,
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
            engram_heads=8,
            engram_bits=10,
            engram_d_val=64,
        )

    @classmethod
    def preset_qwen3_1_7b(
        cls,
        n_prelude: int = 6,
        n_core: int = 16,
        n_coda: int = 6,
        max_seq_len: int = 131072,
    ) -> "NativeValenceConfig":
        """Exact Qwen/Qwen3-1.7B Core-Only Recurrent Upcycling preset (28L = 6/16/6, bit-exact R=1, YaRN 128K!)."""
        assert n_prelude + n_core + n_coda == 28, "Qwen3-1.7B has exactly 28 layers."
        use_dyarn = int(max_seq_len) > 32768
        return cls(
            vocab_size=151936,
            d_model=2048,
            n_heads=16,
            n_kv_heads=8,
            head_dim=128,
            d_ff=6144,
            n_prelude=n_prelude,
            n_core=n_core,
            n_coda=n_coda,
            max_seq_len=max_seq_len,
            rope_theta=1_000_000.0,
            rms_norm_eps=1e-6,
            use_qk_norm=True,
            rope_layout="split_half",
            upcycled_identity_r1=True,
            max_recurrence=4,
            default_train_recurrence=3,
            bptt_steps=2,
            halt_delta_tol=0.10,
            halt_entropy_tol=0.25,
            latent_halting=True,
            max_branches=16,
            branch_rank=64,
            top_k=1,
            d_route=256,
            engram_heads=8,
            engram_bits=10,
            engram_d_val=64,
            max_subprotos_per_orbital=16,
            vacuum_pcs=128,
            rope_scaling_type="dynamic_yarn" if use_dyarn else "none",
            rope_scaling_factor=max(1.0, float(max_seq_len) / 32768.0) if use_dyarn else 1.0,
            rope_original_max_pos=32768,
            prefill_chunk_size=4096,
        )

    @classmethod
    def preset_qwen3_0_6b(
        cls,
        n_prelude: int = 6,
        n_core: int = 16,
        n_coda: int = 6,
        max_seq_len: int = 131072,
    ) -> "NativeValenceConfig":
        """Exact Qwen/Qwen3-0.6B smoke-test preset (28L = 6/16/6, d=1024, nh=16, hd=128, YaRN 128K!)."""
        assert n_prelude + n_core + n_coda == 28, "Qwen3-0.6B has exactly 28 layers."
        use_dyarn = int(max_seq_len) > 32768
        return cls(
            vocab_size=151936,
            d_model=1024,
            n_heads=16,
            n_kv_heads=8,
            head_dim=128,
            d_ff=3072,
            n_prelude=n_prelude,
            n_core=n_core,
            n_coda=n_coda,
            max_seq_len=max_seq_len,
            rope_theta=1_000_000.0,
            rms_norm_eps=1e-6,
            use_qk_norm=True,
            rope_layout="split_half",
            upcycled_identity_r1=True,
            max_recurrence=4,
            default_train_recurrence=3,
            bptt_steps=2,
            halt_delta_tol=0.10,
            halt_entropy_tol=0.25,
            latent_halting=True,
            max_branches=16,
            branch_rank=48,
            top_k=1,
            d_route=256,
            engram_heads=8,
            engram_bits=10,
            engram_d_val=64,
            max_subprotos_per_orbital=16,
            vacuum_pcs=128,
            rope_scaling_type="dynamic_yarn" if use_dyarn else "none",
            rope_scaling_factor=max(1.0, float(max_seq_len) / 32768.0) if use_dyarn else 1.0,
            rope_original_max_pos=32768,
            prefill_chunk_size=4096,
        )

    def effective_depth(self, r: Optional[int] = None) -> int:
        rr = self.max_recurrence if r is None else int(r)
        return self.n_prelude + self.n_core * rr + self.n_coda


# ==============================================================================
# Single-Slot (1x VRAM) Recurrent KV-Cache (FM-17)
# ==============================================================================
@dataclass
class RecurrentKVCache:
    """Stores un-repeated `(K, V)` of shape `(B, n_kv_heads, T, head_dim)`.

    - Uses **exact per-recurrence-step `core_steps[r]`** when `exact_r_slots > 1` (default for fixed-R
      decode & GRPO rollouts with `T <= 8192` — **0.00e+00 bit-exact** parity vs full-sequence forward!).
    - Uses **1x single-slot `core`** for `R=1`, `adaptive_halt=True`, or ultra-long `32K..128K` context!
    """

    prelude: List[Optional[Tuple[torch.Tensor, torch.Tensor]]]
    core: List[Optional[Tuple[torch.Tensor, torch.Tensor]]]
    coda: List[Optional[Tuple[torch.Tensor, torch.Tensor]]]
    seq_len: int = 0
    core_steps: Optional[List[List[Optional[Tuple[torch.Tensor, torch.Tensor]]]]] = None

    @classmethod
    def empty(cls, cfg: NativeValenceConfig, exact_r_slots: int = 1) -> "RecurrentKVCache":
        c_steps = (
            [[None] * cfg.n_core for _ in range(int(exact_r_slots))]
            if int(exact_r_slots) > 1
            else None
        )
        return cls([None] * cfg.n_prelude, [None] * cfg.n_core, [None] * cfg.n_coda, 0, c_steps)

    def expand_batch(self, g: int) -> "RecurrentKVCache":
        """Zero-copy `(1 -> G)` view expansion for parallel GRPO rollout decoding."""
        def _exp(lst: List[Optional[Tuple[torch.Tensor, torch.Tensor]]]):
            return [
                None if kv is None else (kv[0].expand(g, -1, -1, -1), kv[1].expand(g, -1, -1, -1))
                for kv in lst
            ]
        exp_steps = [_exp(st) for st in self.core_steps] if self.core_steps is not None else None
        return RecurrentKVCache(_exp(self.prelude), _exp(self.core), _exp(self.coda), self.seq_len, exp_steps)

    def repeat_interleave_batch(self, g: int) -> "RecurrentKVCache":
        """Expand `(P, nh, T, hd) -> (P * G, nh, T, hd)` grouping rollouts per prompt `[p0..p0, p1..p1, ...]`."""
        if int(g) == 1:
            return self
        def _rep(lst: List[Optional[Tuple[torch.Tensor, torch.Tensor]]]):
            return [
                None if kv is None else (kv[0].repeat_interleave(int(g), dim=0), kv[1].repeat_interleave(int(g), dim=0))
                for kv in lst
            ]
        rep_steps = [_rep(st) for st in self.core_steps] if self.core_steps is not None else None
        return RecurrentKVCache(_rep(self.prelude), _rep(self.core), _rep(self.coda), self.seq_len, rep_steps)


# ==============================================================================
# Modern Causal Transformer Building Blocks (RMSNorm + RoPE + QK-Norm GQA + SwiGLU)
# ==============================================================================
class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Match HF Qwen3RMSNorm exact bf16 cast order + keep uniform KV dtype under autocast!
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rms).to(x.dtype) * self.weight.to(x.dtype)


def _apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    layout: str = "interleaved",
) -> Tuple[torch.Tensor, torch.Tensor]:
    if layout == "split_half":
        def _rot_half(x: torch.Tensor) -> torch.Tensor:
            d2 = x.shape[-1] // 2
            return torch.cat((-x[..., d2:], x[..., :d2]), dim=-1)

        c = cos.to(q.dtype)
        s = sin.to(q.dtype)
        return (q * c) + (_rot_half(q) * s), (k * c) + (_rot_half(k) * s)

    def _rot_inter(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., ::2], x[..., 1::2]
        return torch.stack((-x2, x1), dim=-1).flatten(-2)

    qf, kf = q.float(), k.float()
    cf, sf = cos.float(), sin.float()
    q_rot = (qf * cf + _rot_inter(qf) * sf).to(q.dtype)
    k_rot = (kf * cf + _rot_inter(kf) * sf).to(k.dtype)
    return q_rot, k_rot


class CausalGQAAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: Optional[int] = None,
        use_qk_norm: bool = False,
        rms_norm_eps: float = 1e-6,
        rope_layout: str = "interleaved",
    ):
        super().__init__()
        assert n_heads % n_kv_heads == 0
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = int(head_dim) if head_dim is not None else (d_model // n_heads)
        self.n_rep = n_heads // n_kv_heads
        self.use_qk_norm = bool(use_qk_norm)
        self.rope_layout = str(rope_layout)

        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=False)
        if self.use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> Any:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim)
        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        q, k = _apply_rope(q, k, cos, sin, layout=self.rope_layout)
        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        present_kv = (k, v) if use_cache else None

        if self.n_rep > 1:
            k_att = k.repeat_interleave(self.n_rep, dim=1)
            v_att = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_att, v_att = k, v

        if attn_mask is not None:
            out = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=attn_mask, is_causal=False)
        elif past_kv is None:
            out = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=(seq_len > 1))
        elif seq_len == 1:
            out = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=False)
        else:
            # Chunked prefill with past_kv: exact bottom-right causal mask (k_pos <= q_pos).
            # 8-aligned float additive bias unlocks CUDA mem_efficient_sdp (5-8x faster & O(1) memory vs bool math_sdp!)
            total_len = k_att.size(2)
            past_len = total_len - seq_len
            q_pos = torch.arange(past_len, total_len, device=x.device).unsqueeze(1)
            k_pos = torch.arange(0, total_len, device=x.device).unsqueeze(0)
            if x.device.type == "cuda" and q.dtype in (torch.bfloat16, torch.float16):
                pad_k = (8 - (total_len % 8)) % 8
                c_bias = torch.zeros((1, 1, seq_len, total_len + pad_k), dtype=q.dtype, device=x.device)
                c_bias[:, :, :, :total_len].masked_fill_(k_pos > q_pos, torch.finfo(q.dtype).min)
                c_mask = c_bias[:, :, :, :total_len]
            else:
                c_mask = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)
            out = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=c_mask, is_causal=False)

        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        out = self.o_proj(out)
        if use_cache:
            return out, present_kv
        return out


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
        self.norm1 = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.attn = CausalGQAAttention(
            cfg.d_model,
            cfg.n_heads,
            cfg.n_kv_heads,
            head_dim=cfg.resolved_head_dim(),
            use_qk_norm=cfg.use_qk_norm,
            rms_norm_eps=cfg.rms_norm_eps,
            rope_layout=cfg.rope_layout,
        )
        self.norm2 = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.mlp = SwiGLUMLP(cfg.d_model, int(d_ff_override) if d_ff_override is not None else cfg.d_ff)
        self.gradient_checkpointing = bool(cfg.gradient_checkpointing)

    def _forward_impl(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin, past_kv=past_kv, use_cache=False, attn_mask=attn_mask)
        x = x + self.mlp(self.norm2(x))
        return x

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> Any:
        if use_cache:
            a_out, p_kv = self.attn(self.norm1(x), cos, sin, past_kv=past_kv, use_cache=True, attn_mask=attn_mask)
            x = x + a_out
            x = x + self.mlp(self.norm2(x))
            return x, p_kv
        if (
            self.gradient_checkpointing
            and self.training
            and torch.is_grad_enabled()
            and (x.requires_grad or self.mlp.down_proj.weight.requires_grad)
            and past_kv is None
        ):
            return _grad_checkpoint(self._forward_impl, x, cos, sin, None, attn_mask, use_reentrant=False)
        return self._forward_impl(x, cos, sin, past_kv=past_kv, attn_mask=attn_mask)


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
        self.prelude_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.core_in_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.input_adapter = nn.Linear(2 * cfg.d_model, cfg.d_model, bias=False)
        # Learnable recurrence-step embedding (zero-init for upcycled_identity_r1, std=0.02 for from-scratch)
        self.step_embed = nn.Embedding(cfg.max_recurrence, cfg.d_model)
        if cfg.upcycled_identity_r1:
            nn.init.zeros_(self.step_embed.weight)
        else:
            nn.init.normal_(self.step_embed.weight, std=0.02)

        core_dff = int(cfg.core_d_ff) if cfg.core_d_ff is not None else cfg.d_ff
        self.core = nn.ModuleList([TransformerBlock(cfg, d_ff_override=core_dff) for _ in range(cfg.n_core)])
        self.coda = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_coda)])
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # Weight tying (standard for 15M-1.7B LLMs; respects cfg.tie_word_embeddings=False for untied models!)
        self._tie_word_embeddings: bool = bool(cfg.tie_word_embeddings)
        if self._tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        # Precomputed RoPE cos/sin cache (capped at 8192 at init for fast startup; auto-extends & YaRN-scales to 128K+!)
        init_rope_len = min(int(cfg.max_seq_len), 8192)
        use_init_yarn = (cfg.rope_scaling_type == "yarn" and float(cfg.rope_scaling_factor) > 1.0)
        inv_freq, attn_scale = self._compute_rope_inv_freq(self.embed_tokens.weight.device, use_yarn=use_init_yarn)
        t = torch.arange(init_rope_len, device=self.embed_tokens.weight.device, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)  # (T, head_dim/2)
        emb = torch.cat((freqs, freqs), dim=-1) if cfg.rope_layout == "split_half" else torch.repeat_interleave(freqs, 2, dim=-1)
        self.register_buffer("rope_cos", (emb.cos() * attn_scale)[None, None, :, :], persistent=False)
        self.register_buffer("rope_sin", (emb.sin() * attn_scale)[None, None, :, :], persistent=False)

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
        self.register_buffer("orbital_is_raw_doc", torch.zeros(cfg.max_branches, dtype=torch.bool))
        self.register_buffer("orbital_last_used", torch.zeros(cfg.max_branches, dtype=torch.long))
        self.register_buffer("_usage_clock", torch.tensor(0, dtype=torch.long))
        self.register_buffer("generation", torch.tensor(0, dtype=torch.long))
        self.register_buffer("proton_frozen", torch.tensor(False, dtype=torch.bool))

        # Multi-prototype sub-keys per orbital (persisted via get_extra_state / set_extra_state & _apply)
        # orbital_id -> list of (unit_proto_vec, lam_float, phi_float)
        self._orbital_subprotos: Dict[int, List[Tuple[torch.Tensor, float, float]]] = {}
        self._orbital_samples: Dict[int, List[torch.Tensor]] = {}
        self._orbital_tok_packs: Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]] = {}  # FM-08 M=1 online merge cache
        self._vacuum_vecs: Optional[torch.Tensor] = None
        n_vac_pcs = cfg.resolved_vacuum_pcs()
        self.register_buffer("vacuum_mean", torch.zeros(cfg.d_model))
        self.register_buffer("vacuum_basis", torch.zeros(cfg.d_model, n_vac_pcs))
        self.register_buffer("vacuum_salience_thresh", torch.tensor(0.0))
        self.register_buffer("vacuum_calibrated", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("immune_stage_means", torch.zeros(5, cfg.d_route))
        self.register_buffer("immune_last_means", torch.zeros(5, cfg.d_route))
        self.register_buffer("immune_centered", torch.tensor(False, dtype=torch.bool))
        self.episodic_buffer: List[Tuple[torch.Tensor, int, int]] = []  # (input_ids_1d, prompt_len, orbital_id)
        self.promoted_coreset: List[Tuple[torch.Tensor, int, str]] = []  # Stratified prior-gen anchor episodes (FM-16)
        self._coreset_raw_prefixes: set = set()                         # Prompt prefixes of raw-doc coreset entries (Axis C M2)

        self._init_proton_weights()
        self.register_load_state_dict_post_hook(self._post_load_retie_weights)

    @staticmethod
    def _post_load_retie_weights(module: "NativeValenceShell", _incompatible: Any) -> None:
        if bool(getattr(module.cfg, "tie_word_embeddings", True)):
            module.lm_head.weight = module.embed_tokens.weight
        if (not module.proton_frozen.is_meta) and bool(module.proton_frozen.item()):
            module.freeze_proton()

    @torch.no_grad()
    def _resize_orbital_bank(self, target_branches: int) -> int:
        """Dynamically resize orbitals, router, engram & lifecycle buffers (supports grow & trim for reload)."""
        tgt = int(target_branches)
        if tgt < 1:
            raise ValueError(f"_resize_orbital_bank requires target_branches >= 1, got {target_branches}")
        cur = int(self.cfg.max_branches)
        if (
            tgt == cur
            and len(self.orbitals) == tgt
            and int(self.router.num_experts) == tgt
            and int(self.engram.max_branches) == tgt
            and int(self.active_mask.numel()) == tgt
        ):
            return cur
        orb_ref = self.orbitals[0]
        orb_dev = orb_ref.up.weight.device
        orb_dt = orb_ref.up.weight.dtype
        orb_rg = bool(orb_ref.up.weight.requires_grad)
        if tgt > len(self.orbitals):
            for _ in range(tgt - len(self.orbitals)):
                new_o = NativeOrbital(self.cfg.d_model, self.cfg.branch_rank).to(device=orb_dev, dtype=orb_dt)
                new_o.reset_zero_init()
                for p_o in new_o.parameters():
                    p_o.requires_grad_(orb_rg)
                self.orbitals.append(new_o)
        elif tgt < len(self.orbitals):
            self.orbitals = nn.ModuleList(list(self.orbitals)[:tgt])
        self.router.resize_experts(tgt)
        self.engram.resize_branches(tgt)
        for buf_name in (
            "active_mask",
            "orbital_myelin",
            "orbital_utility",
            "orbital_reflex_valid",
            "orbital_reflex_only",
            "orbital_is_raw_doc",
            "orbital_last_used",
        ):
            old_b = getattr(self, buf_name)
            keep_n = min(int(old_b.numel()), tgt)
            new_b = torch.zeros(tgt, dtype=old_b.dtype, device=old_b.device)
            new_b[:keep_n].copy_(old_b[:keep_n])
            self.register_buffer(buf_name, new_b)
        if tgt < cur:
            for d_meta in (self._orbital_subprotos, self._orbital_samples, self._orbital_tok_packs):
                for k_drop in [k for k in d_meta if k >= tgt]:
                    d_meta.pop(k_drop, None)
            self.episodic_buffer = [ep for ep in self.episodic_buffer if int(ep[2]) < tgt]
        self.cfg.max_branches = tgt
        return tgt

    @torch.no_grad()
    def expand_orbital_bank(self, add_branches: int) -> int:
        """Append `add_branches` fresh zero-init orbitals on demand without touching existing shells."""
        n = int(add_branches)
        if n <= 0:
            raise ValueError(f"expand_orbital_bank requires add_branches > 0, got {add_branches}")
        return self._resize_orbital_bank(int(self.cfg.max_branches) + n)

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ) -> None:
        # Auto-resize dynamically grown orbital banks so checkpoints reload seamlessly under strict=True!
        am_key = prefix + "active_mask"
        if am_key in state_dict:
            saved_m = int(state_dict[am_key].shape[0])
            if saved_m != int(self.cfg.max_branches) or saved_m != len(self.orbitals):
                self._resize_orbital_bank(saved_m)
        # Auto-resize expanded Core FFN blocks (core_d_ff > d_ff) so multi-gen checkpoints reload seamlessly!
        cg_key = prefix + "core.0.mlp.gate_proj.weight"
        if cg_key in state_dict and len(self.core) > 0:
            saved_dff = int(state_dict[cg_key].shape[0])
            cur_dff = int(self.core[0].mlp.gate_proj.out_features)
            if saved_dff != cur_dff:
                for blk in self.core:
                    d_m = int(blk.mlp.gate_proj.in_features)
                    dev_b = blk.mlp.down_proj.weight.device
                    dt_b = blk.mlp.down_proj.weight.dtype
                    rg_b = blk.mlp.down_proj.weight.requires_grad
                    blk.mlp.gate_proj = nn.Linear(d_m, saved_dff, bias=False, device=dev_b, dtype=dt_b)
                    blk.mlp.up_proj = nn.Linear(d_m, saved_dff, bias=False, device=dev_b, dtype=dt_b)
                    blk.mlp.down_proj = nn.Linear(saved_dff, d_m, bias=False, device=dev_b, dtype=dt_b)
                    for p_m in blk.mlp.parameters():
                        p_m.requires_grad_(rg_b)
                self.cfg.core_d_ff = (saved_dff if saved_dff != int(self.cfg.d_ff) else None)
        # Backward-compat defaults for older checkpoints missing orbital_is_raw_doc or resized vacuum_basis
        rd_key = prefix + "orbital_is_raw_doc"
        if rd_key not in state_dict:
            state_dict[rd_key] = torch.zeros_like(self.orbital_is_raw_doc)
        vb_key = prefix + "vacuum_basis"
        if vb_key in state_dict and state_dict[vb_key].shape != self.vacuum_basis.shape:
            self.vacuum_basis = torch.zeros_like(state_dict[vb_key], device=self.vacuum_basis.device, dtype=self.vacuum_basis.dtype)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

    def _apply(self, fn, recurse: bool = True):
        # Snapshot tiny statistical/orthonormal/immune/routing/shell fp32 tensors BEFORE super()._apply(fn)
        # so .to(bfloat16)/.half() NEVER destructively round-trips them through 7-bit mantissa!
        _fp32_bufs = (
            "vacuum_mean", "vacuum_basis", "vacuum_salience_thresh",
            "immune_stage_means", "immune_last_means", "orbital_myelin", "orbital_utility",
        )
        _fp32_mods = ("orbitals", "engram", "engram_to_model", "router")
        cur_dev = self.embed_tokens.weight.device
        changes_dtype = False
        if cur_dev.type != "meta":
            probe = fn(torch.zeros(1, device=cur_dev, dtype=torch.float32))
            changes_dtype = isinstance(probe, torch.Tensor) and probe.is_floating_point() and (probe.dtype != torch.float32)
        saved_fp32: Dict[str, torch.Tensor] = {}
        saved_mod_fp32: Dict[str, Dict[str, torch.Tensor]] = {}
        if changes_dtype:
            for buf_name in _fp32_bufs:
                b_t = getattr(self, buf_name, None)
                if isinstance(b_t, torch.Tensor) and b_t.is_floating_point() and not b_t.is_meta:
                    saved_fp32[buf_name] = b_t.detach().float().clone()
            if recurse:
                for m_name in _fp32_mods:
                    mod_m = getattr(self, m_name, None)
                    if isinstance(mod_m, nn.Module):
                        saved_mod_fp32[m_name] = {
                            k: v.detach().float().clone()
                            for k, v in mod_m.state_dict().items()
                            if isinstance(v, torch.Tensor) and v.is_floating_point() and not v.is_meta
                        }
        super()._apply(fn, recurse=recurse)
        dev = self.embed_tokens.weight.device
        if dev.type != "meta":
            if self._vacuum_vecs is not None:
                self._vacuum_vecs = self._vacuum_vecs.to(device=dev, dtype=torch.float32)
            for oid, lst in list(self._orbital_subprotos.items()):
                self._orbital_subprotos[oid] = [(v.to(device=dev, dtype=torch.float32), lam, phi) for v, lam, phi in lst]
            for oid, lst in list(self._orbital_samples.items()):
                self._orbital_samples[oid] = [v.to(device=dev, dtype=torch.float32) for v in lst]
            for oid, lst in list(self._orbital_tok_packs.items()):
                self._orbital_tok_packs[oid] = [
                    (u.to(device=dev, dtype=torch.float32), w.to(device=dev, dtype=torch.float32)) for u, w in lst
                ]
            for buf_name in _fp32_bufs:
                b_t = getattr(self, buf_name, None)
                if isinstance(b_t, torch.Tensor) and b_t.is_floating_point() and b_t.dtype != torch.float32:
                    src = saved_fp32.get(buf_name, b_t)
                    setattr(self, buf_name, src.to(device=dev, dtype=torch.float32))
            if recurse:
                for m_name in _fp32_mods:
                    mod_m = getattr(self, m_name, None)
                    if isinstance(mod_m, nn.Module) and any(
                        t.is_floating_point() and t.dtype != torch.float32
                        for t in list(mod_m.parameters()) + list(mod_m.buffers())
                    ):
                        mod_m.to(device=dev, dtype=torch.float32)
                        snap_m = saved_mod_fp32.get(m_name)
                        if snap_m:
                            with torch.no_grad():
                                sd_m = mod_m.state_dict()
                                for k_s, v_s in snap_m.items():
                                    if k_s in sd_m and sd_m[k_s].shape == v_s.shape:
                                        sd_m[k_s].copy_(v_s.to(device=dev, dtype=torch.float32))
                self.router._invalidate_cache()
            # Keep RoPE buffers strictly in fp32 so .to(bfloat16) never quantizes rotary phases!
            if self.rope_cos.dtype != torch.float32:
                self._rebuild_rope_cache(int(self.rope_cos.size(2)), dev)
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
            "orbital_tok_packs": {
                int(k): [(u.detach().cpu(), w.detach().cpu()) for u, w in lst]
                for k, lst in self._orbital_tok_packs.items()
            },
            "vacuum_vecs": self._vacuum_vecs.detach().cpu() if self._vacuum_vecs is not None else None,
            "episodic_buffer": [(ids.detach().cpu(), int(pl), int(oid)) for ids, pl, oid in self.episodic_buffer],
            "promoted_coreset": [
                (item[0].detach().cpu(), int(item[1]), str(item[2]) if len(item) >= 3 else "legacy")
                for item in self.promoted_coreset
            ],
            "coreset_raw_prefixes": [list(pk) for pk in self._coreset_raw_prefixes],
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
        self._orbital_tok_packs = {
            int(k): [(u.to(device=dev, dtype=torch.float32), w.to(device=dev, dtype=torch.float32)) for u, w in lst]
            for k, lst in state.get("orbital_tok_packs", {}).items()
        }
        vv = state.get("vacuum_vecs")
        self._vacuum_vecs = vv.to(device=dev, dtype=torch.float32) if isinstance(vv, torch.Tensor) else None
        self.episodic_buffer = [(ids.detach().cpu(), int(pl), int(oid)) for ids, pl, oid in state.get("episodic_buffer", [])]
        self.promoted_coreset = [
            (item[0].detach().cpu(), int(item[1]), str(item[2]) if len(item) >= 3 else "legacy")
            for item in state.get("promoted_coreset", [])
        ]
        self._coreset_raw_prefixes = {tuple(int(x) for x in pk) for pk in state.get("coreset_raw_prefixes", [])}

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        self.cfg.gradient_checkpointing = bool(enabled)
        for blk in list(self.prelude) + list(self.core) + list(self.coda):
            blk.gradient_checkpointing = bool(enabled)

    def _compute_rope_inv_freq(
        self,
        device: torch.device,
        use_yarn: bool = False,
        factor_override: Optional[float] = None,
    ) -> Tuple[torch.Tensor, float]:
        """Exact HuggingFace Qwen3 YaRN inverse-frequency + mscale attention factor (bit-exact `0.00e+00`!)."""
        head_dim = self.cfg.resolved_head_dim()
        base = float(self.cfg.rope_theta)
        pos_freqs = base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / float(head_dim))
        inv_freq_extrap = 1.0 / pos_freqs
        factor = float(factor_override if factor_override is not None else self.cfg.rope_scaling_factor)
        if (not use_yarn) or factor <= 1.0:
            return inv_freq_extrap, 1.0
        orig_max = max(1, int(self.cfg.rope_original_max_pos))
        beta_fast = float(self.cfg.rope_yarn_beta_fast)
        beta_slow = float(self.cfg.rope_yarn_beta_slow)
        low = math.floor((head_dim * math.log(orig_max / (beta_fast * 2.0 * math.pi))) / (2.0 * math.log(base)))
        high = math.ceil((head_dim * math.log(orig_max / (beta_slow * 2.0 * math.pi))) / (2.0 * math.log(base)))
        low = max(low, 0)
        high = min(high, head_dim - 1)
        if low == high:
            high = high + 0.001
        ramp = torch.clamp(
            (torch.arange(head_dim // 2, device=device, dtype=torch.float32) - float(low)) / float(high - low),
            0.0,
            1.0,
        )
        extrap_factor = 1.0 - ramp
        inv_freq_interp = 1.0 / (factor * pos_freqs)
        inv_freq = inv_freq_interp * (1.0 - extrap_factor) + inv_freq_extrap * extrap_factor
        attn_scale = 0.1 * math.log(factor) + 1.0
        return inv_freq, float(attn_scale)

    def _rebuild_rope_cache(self, max_len: int, device: torch.device) -> None:
        use_yarn = (self.cfg.rope_scaling_type == "yarn" and float(self.cfg.rope_scaling_factor) > 1.0)
        inv_freq, attn_scale = self._compute_rope_inv_freq(device, use_yarn=use_yarn)
        t = torch.arange(max_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1) if self.cfg.rope_layout == "split_half" else torch.repeat_interleave(freqs, 2, dim=-1)
        self.rope_cos = (emb.cos() * attn_scale)[None, None, :, :]
        self.rope_sin = (emb.sin() * attn_scale)[None, None, :, :]

    def _init_proton_weights(self) -> None:
        if self.embed_tokens.weight.is_meta:
            return
        std = 0.04
        nn.init.normal_(self.embed_tokens.weight, std=std)
        with torch.no_grad():
            if self.cfg.upcycled_identity_r1:
                # Zero-init residual recurrence adapter -> bit-exact R=1 identity & zero-shock R>=2 Step 0!
                nn.init.zeros_(self.input_adapter.weight)
                nn.init.zeros_(self.step_embed.weight)
            else:
                eye = torch.eye(self.cfg.d_model, device=self.input_adapter.weight.device, dtype=self.input_adapter.weight.dtype)
                self.input_adapter.weight.copy_(torch.cat([0.5 * eye, 0.5 * eye], dim=1))
        for blk in list(self.prelude) + list(self.core) + list(self.coda):
            for name, p in blk.named_parameters():
                if p.ndim >= 2:
                    if name.endswith(("o_proj.weight", "down_proj.weight")):
                        nn.init.normal_(p, std=std / math.sqrt(2.0 * max(1, self.cfg.effective_depth(2))))
                    else:
                        nn.init.normal_(p, std=std)

    @classmethod
    @torch.no_grad()
    def from_hf_qwen3(
        cls,
        hf_model: nn.Module,
        n_prelude: Optional[int] = None,
        n_core: Optional[int] = None,
        n_coda: Optional[int] = None,
        max_seq_len: int = 4096,
        max_recurrence: int = 4,
        max_branches: int = 16,
        branch_rank: Optional[int] = None,
        d_route: int = 256,
        engram_heads: int = 8,
        engram_bits: int = 10,
        engram_d_val: int = 64,
        auto_grow_orbitals: bool = True,
        orbital_grow_chunk: int = 8,
    ) -> "NativeValenceShell":
        """Construct a bit-exact R=1 NativeValenceShell directly from a HuggingFace `Qwen3ForCausalLM`.

        When `n_prelude/n_core/n_coda` or `branch_rank` are omitted (`None`), they are derived purely
        from the model's architecture geometry (~21%/58%/21% depth split; `branch_rank = d_model // 16`
        rounded to a multiple of 32 in `[32, 256]`) so shell overhead stays scale-invariant across 0.6B..32B!
        """
        hf_cfg = hf_model.config
        n_layers = int(hf_cfg.num_hidden_layers)
        if n_prelude is None and n_core is None and n_coda is None:
            assert n_layers >= 3, f"from_hf_qwen3 requires at least 3 layers, got {n_layers}"
            n_prelude = min(max(1, int(round(n_layers * 0.21))), (n_layers - 1) // 2)
            n_coda = n_prelude
            n_core = n_layers - n_prelude - n_coda
        else:
            assert n_prelude is not None and n_core is not None and n_coda is not None, (
                "Specify all three of n_prelude, n_core, n_coda or leave all three None for automatic split."
            )
        assert n_core >= 1 and (n_prelude + n_core + n_coda == n_layers), (
            f"Layer split {n_prelude}+{n_core}+{n_coda} invalid for Qwen3 num_hidden_layers={n_layers}"
        )
        if branch_rank is None:
            d_m_hf = int(hf_cfg.hidden_size)
            branch_rank = max(32, min(256, int(round((d_m_hf / 16.0) / 32.0)) * 32))
        eff_d_route = min(int(d_route), int(hf_cfg.hidden_size))
        hd = int(getattr(hf_cfg, "head_dim", int(hf_cfg.hidden_size) // int(hf_cfg.num_attention_heads)))
        rope_theta = float(getattr(hf_cfg, "rope_theta", 1_000_000.0))
        rope_scaling_type = "none"
        rope_scaling_factor = 1.0
        rope_orig_max = min(32768, int(getattr(hf_cfg, "max_position_embeddings", 32768)))
        rope_bf = 32.0
        rope_bs = 1.0
        rp = getattr(hf_cfg, "rope_parameters", None) or getattr(hf_cfg, "rope_scaling", None)
        if isinstance(rp, dict):
            rope_theta = float(rp.get("rope_theta", rope_theta))
            if str(rp.get("rope_type", rp.get("type", ""))).lower() == "yarn":
                rope_scaling_type = "yarn"
                rope_scaling_factor = float(rp.get("factor") or 4.0)
                rope_orig_max = int(rp.get("original_max_position_embeddings") or 32768)
                rope_bf = float(rp.get("beta_fast") or 32.0)
                rope_bs = float(rp.get("beta_slow") or 1.0)
        if rope_scaling_type == "none" and int(max_seq_len) > rope_orig_max:
            # Automatic dynamic_yarn: bit-exact Qwen3 RoPE <= native ctx, seamless HF YaRN scaling beyond!
            rope_scaling_type = "dynamic_yarn"
            rope_scaling_factor = max(1.0, float(max_seq_len) / float(rope_orig_max))

        cfg = NativeValenceConfig(
            vocab_size=int(hf_cfg.vocab_size),
            d_model=int(hf_cfg.hidden_size),
            n_heads=int(hf_cfg.num_attention_heads),
            n_kv_heads=int(hf_cfg.num_key_value_heads),
            head_dim=hd,
            d_ff=int(hf_cfg.intermediate_size),
            n_prelude=int(n_prelude),
            n_core=int(n_core),
            n_coda=int(n_coda),
            max_seq_len=int(max_seq_len),
            rope_theta=rope_theta,
            rms_norm_eps=float(getattr(hf_cfg, "rms_norm_eps", 1e-6)),
            use_qk_norm=True,
            rope_layout="split_half",
            upcycled_identity_r1=True,
            max_recurrence=int(max_recurrence),
            default_train_recurrence=min(3, int(max_recurrence)),
            bptt_steps=2,
            halt_delta_tol=0.10,
            halt_entropy_tol=0.25,
            latent_halting=True,
            max_branches=int(max_branches),
            auto_grow_orbitals=bool(auto_grow_orbitals),
            orbital_grow_chunk=int(orbital_grow_chunk),
            branch_rank=int(branch_rank),
            top_k=1,
            d_route=eff_d_route,
            engram_heads=int(engram_heads),
            engram_bits=int(engram_bits),
            engram_d_val=int(engram_d_val),
            vacuum_pcs=min(128, max(32, int(hf_cfg.hidden_size) // 8)),
            rope_scaling_type=rope_scaling_type,
            rope_scaling_factor=rope_scaling_factor,
            rope_original_max_pos=rope_orig_max,
            rope_yarn_beta_fast=rope_bf,
            rope_yarn_beta_slow=rope_bs,
            prefill_chunk_size=4096,
            tie_word_embeddings=bool(getattr(hf_cfg, "tie_word_embeddings", True)),
        )
        src_dev = hf_model.model.embed_tokens.weight.device
        src_dtype = hf_model.model.embed_tokens.weight.dtype
        native = cls(cfg).to(device=src_dev, dtype=src_dtype)
        # Keep lightweight Shell/Routing/Vacuum subsystems in fp32 (~35 MB total at 1.7B) for underflow-free
        # online Shell, Engram, GRPO & orthonormal vacuum math!
        native.orbitals.to(device=src_dev, dtype=torch.float32)
        native.engram.to(device=src_dev, dtype=torch.float32)
        native.engram_to_model.to(device=src_dev, dtype=torch.float32)
        native.router.to(device=src_dev, dtype=torch.float32)
        native.vacuum_mean = native.vacuum_mean.to(device=src_dev, dtype=torch.float32)
        native.vacuum_basis = native.vacuum_basis.to(device=src_dev, dtype=torch.float32)

        # Copy embeddings (tied to lm_head unless HF config explicitly untied them) + final_norm
        native.embed_tokens.weight.copy_(hf_model.model.embed_tokens.weight)
        native._tie_word_embeddings = bool(cfg.tie_word_embeddings)
        if native._tie_word_embeddings:
            native.lm_head.weight = native.embed_tokens.weight
        elif hasattr(hf_model, "lm_head") and hasattr(hf_model.lm_head, "weight"):
            native.lm_head.weight.copy_(hf_model.lm_head.weight.to(device=src_dev, dtype=src_dtype))
        native.final_norm.weight.copy_(hf_model.model.norm.weight)

        # Copy all 28 Transformer layers into Prelude / Core / Coda verbatim
        all_dst = list(native.prelude) + list(native.core) + list(native.coda)
        for src_blk, dst_blk in zip(hf_model.model.layers, all_dst):
            dst_blk.norm1.weight.copy_(src_blk.input_layernorm.weight)
            dst_blk.attn.q_proj.weight.copy_(src_blk.self_attn.q_proj.weight)
            dst_blk.attn.k_proj.weight.copy_(src_blk.self_attn.k_proj.weight)
            dst_blk.attn.v_proj.weight.copy_(src_blk.self_attn.v_proj.weight)
            dst_blk.attn.o_proj.weight.copy_(src_blk.self_attn.o_proj.weight)
            if dst_blk.attn.q_norm is not None and hasattr(src_blk.self_attn, "q_norm"):
                dst_blk.attn.q_norm.weight.copy_(src_blk.self_attn.q_norm.weight)
                dst_blk.attn.k_norm.weight.copy_(src_blk.self_attn.k_norm.weight)
            dst_blk.norm2.weight.copy_(src_blk.post_attention_layernorm.weight)
            dst_blk.mlp.gate_proj.weight.copy_(src_blk.mlp.gate_proj.weight)
            dst_blk.mlp.up_proj.weight.copy_(src_blk.mlp.up_proj.weight)
            dst_blk.mlp.down_proj.weight.copy_(src_blk.mlp.down_proj.weight)

        # Ensure exact zero-init on recurrence adapter + step_embed + orbitals
        nn.init.zeros_(native.input_adapter.weight)
        nn.init.zeros_(native.step_embed.weight)
        for orb in native.orbitals:
            orb.reset_zero_init()
        return native

    def _prepare_core_input(
        self,
        e: torch.Tensor,
        s_prev: Optional[torch.Tensor],
        step_idx: int,
    ) -> torch.Tensor:
        """Shared core-input adapter supporting both bit-exact R=1 upcycling and from-scratch Huginn."""
        step_id = min(int(step_idx), self.cfg.max_recurrence - 1)
        if self.cfg.upcycled_identity_r1:
            if s_prev is None:
                return e  # r=0: BIT-EXACT IDENTITY with pretrained backbone!
            recur_in = torch.cat([self.core_in_norm(s_prev), self.prelude_norm(e)], dim=-1)
            step_vec = self.step_embed.weight[step_id].to(e.dtype).view(1, 1, -1)
            return e + self.input_adapter(recur_in) + step_vec
        e_n = self.prelude_norm(e)
        u = e_n if s_prev is None else self.input_adapter(torch.cat([self.core_in_norm(s_prev), e_n], dim=-1))
        return u + self.step_embed.weight[step_id].to(u.dtype).view(1, 1, -1)

    def proton_parameters(self) -> List[nn.Parameter]:
        mods = [self.embed_tokens, self.prelude, self.prelude_norm, self.core_in_norm, self.input_adapter,
                self.step_embed, self.core, self.coda, self.final_norm, self.lm_head, self.route_proj]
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

    def _get_rope(
        self,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
        pos_offset: int = 0,
        total_context_len: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        end_pos = int(pos_offset) + int(seq_len)
        ctx_len = max(end_pos, int(total_context_len)) if total_context_len is not None else end_pos
        # Dynamic YaRN: bit-exact Qwen3 RoPE for <= original_max_pos (32K), seamless YaRN scaling for > 32K (up to 128K+)!
        if self.cfg.rope_scaling_type == "dynamic_yarn" and ctx_len > int(self.cfg.rope_original_max_pos):
            dyn_factor = max(float(self.cfg.rope_scaling_factor), float(ctx_len) / float(max(1, self.cfg.rope_original_max_pos)))
            inv_freq, attn_scale = self._compute_rope_inv_freq(device, use_yarn=True, factor_override=dyn_factor)
            t = torch.arange(int(pos_offset), end_pos, device=device, dtype=torch.float32)
            freqs = torch.outer(t, inv_freq)
            emb = torch.cat((freqs, freqs), dim=-1) if self.cfg.rope_layout == "split_half" else torch.repeat_interleave(freqs, 2, dim=-1)
            return (emb.cos() * attn_scale)[None, None, :, :], (emb.sin() * attn_scale)[None, None, :, :]
        # On-the-fly slice for ultra-long positions (> 32K) under static yarn/none to avoid giant static cache RAM
        if end_pos > self.rope_cos.size(2):
            if end_pos <= 32768:
                self._rebuild_rope_cache(max(end_pos, min(int(self.cfg.max_seq_len), 32768)), device)
            else:
                use_y = (self.cfg.rope_scaling_type == "yarn" and float(self.cfg.rope_scaling_factor) > 1.0)
                inv_freq, attn_scale = self._compute_rope_inv_freq(device, use_yarn=use_y)
                t = torch.arange(int(pos_offset), end_pos, device=device, dtype=torch.float32)
                freqs = torch.outer(t, inv_freq)
                emb = torch.cat((freqs, freqs), dim=-1) if self.cfg.rope_layout == "split_half" else torch.repeat_interleave(freqs, 2, dim=-1)
                return (emb.cos() * attn_scale)[None, None, :, :], (emb.sin() * attn_scale)[None, None, :, :]
        return (
            self.rope_cos[:, :, pos_offset:end_pos, :].to(device=device, dtype=torch.float32),
            self.rope_sin[:, :, pos_offset:end_pos, :].to(device=device, dtype=torch.float32),
        )

    def _get_rope_for_positions(
        self,
        position_ids: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype,
        total_context_len: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Gather exact RoPE `(cos, sin)` of shape `(B, 1, S, head_dim)` for arbitrary per-sequence `position_ids`."""
        pos_clamped = position_ids.to(device=device, dtype=torch.long).clamp(min=0)
        max_pos = int(pos_clamped.max().item())
        cos_1d, sin_1d = self._get_rope(
            max_pos + 1, device, dtype, pos_offset=0, total_context_len=total_context_len,
        )
        return cos_1d[0, 0][pos_clamped].unsqueeze(1), sin_1d[0, 0][pos_clamped].unsqueeze(1)

    def _auto_parallel_prompt_batch(
        self,
        group_size: int,
        max_total_len: int,
        r_steps: int,
        use_exact_kv: bool,
        max_total_seqs: int = 48,
        vram_frac: float = 0.40,
    ) -> int:
        """Hardware-adaptive simultaneous prompt count `P >= 1` derived from live free GPU VRAM & container RAM."""
        dev = self.embed_tokens.weight.device
        if dev.type != "cuda":
            return 1
        g = max(1, int(group_size))
        p_cap = max(1, int(max_total_seqs) // g)
        try:
            free_vram, _tot_vram = torch.cuda.mem_get_info(dev)
            # Include idle PyTorch CUDA caching-allocator blocks (otherwise post-promotion reserved cache starves p_bs->1!)
            free_vram += max(0, int(torch.cuda.memory_reserved(dev)) - int(torch.cuda.memory_allocated(dev)))
        except Exception:
            return 1
        ram_cands: List[int] = []
        try:
            ram_cands.append(int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES")))
        except Exception:
            pass
        for cg_p in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
            try:
                with open(cg_p, "r", encoding="utf-8") as fh_cg:
                    txt_cg = fh_cg.read().strip()
                if txt_cg.isdigit():
                    v_cg = int(txt_cg)
                    if (1024 ** 3) <= v_cg < (10 ** 15):
                        ram_cands.append(v_cg)
            except Exception:
                pass
        avail_ram = min(ram_cands) if ram_cands else (32 * (1024 ** 3))
        if avail_ram < 8 * (1024 ** 3):
            p_cap = min(p_cap, 2)

        elem_b = 2 if self.embed_tokens.weight.dtype in (torch.bfloat16, torch.float16) else 4
        hd = self.cfg.resolved_head_dim()
        n_kv_slots = int(self.cfg.n_prelude) + int(self.cfg.n_coda) + int(self.cfg.n_core) * (int(r_steps) if use_exact_kv else 1)
        ctx_t = max(64, int(max_total_len))
        eff_dff = max(int(self.cfg.d_ff), int(self.cfg.core_d_ff or self.cfg.d_ff))
        kv_bytes_seq = n_kv_slots * 2 * int(self.cfg.n_kv_heads) * hd * ctx_t * elem_b
        # Prefill MLP activations are per-prompt (1x), NOT per-rollout (g x)! Decode activations are per-rollout.
        prefill_mlp_bytes = eff_dff * ctx_t * 3 * elem_b
        decode_act_bytes_seq = int(self.cfg.vocab_size) * 16 + int(self.cfg.d_model) * ctx_t * 8 + (4 * 1024 * 1024)
        bytes_per_prompt = int(1.35 * (prefill_mlp_bytes + g * (kv_bytes_seq + decode_act_bytes_seq)))
        usable_vram = int(float(vram_frac) * float(free_vram))
        if bytes_per_prompt <= 0 or usable_vram <= 0:
            return 1
        return max(1, min(p_cap, usable_vram // bytes_per_prompt))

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
            # Blend corpus-threshold excess with per-prompt relative excess so out-of-modality prompts
            # (code/JSON/SQL under prose vacuum) keep sharp salient weights (FM-10!).
            centered = tok_feat - self.vacuum_mean.float().view(1, 1, -1)
            vb = self.vacuum_basis.float()  # (d, k)
            perp = centered - torch.matmul(torch.matmul(centered, vb), vb.transpose(0, 1))
            salience = perp.norm(dim=-1).clamp(min=1e-4)  # (B, Tw)
            thresh = float(self.vacuum_salience_thresh.item())
            med_sal = salience.median(dim=-1, keepdim=True).values
            excess = 0.5 * F.relu(salience - thresh) + 0.5 * F.relu(salience - med_sal)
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
        mean_loss = 0.5 * route_vec.float().mean(dim=0).pow(2).sum()
        return var_loss + cov_loss + mean_loss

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

        shift_labels = labels[:, 1:].reshape(-1)
        s: Optional[torch.Tensor] = None
        ce_sum = input_ids.new_zeros((), dtype=torch.float32)
        w_sum = 0.0
        for r in range(r_steps):
            is_r1_exit = (r == 0 and r1_sup_weight > 0.0 and r_steps >= 2)
            is_mid_exit = (r == mid_idx and mid_idx > 0)
            if r < no_grad_steps and not (is_r1_exit or is_mid_exit):
                with torch.no_grad():
                    u = self._prepare_core_input(e, s, r)
                    s_cur = u
                    for blk in self.core:
                        s_cur = blk(s_cur, cos, sin)
                s = s_cur.detach()
            else:
                s_in = s.detach() if (r < no_grad_steps and s is not None) else s
                u = self._prepare_core_input(e, s_in, r)
                s_cur = u
                for blk in self.core:
                    s_cur = blk(s_cur, cos, sin)
                # Compute & free intermediate exit losses immediately so <=1 (B, T, V) logit tensor lives at once!
                if is_r1_exit:
                    h_r1 = s_cur
                    for blk in self.coda:
                        h_r1 = blk(h_r1, cos, sin)
                    r1_lg = self.lm_head(self.final_norm(h_r1))
                    r1_loss = F.cross_entropy(r1_lg[:, :-1, :].reshape(-1, r1_lg.size(-1)).float(), shift_labels, ignore_index=-100)
                    ce_sum = ce_sum + float(r1_sup_weight) * r1_loss
                    w_sum += float(r1_sup_weight)
                    del h_r1, r1_lg
                if is_mid_exit:
                    h_mid = s_cur
                    for blk in self.coda:
                        h_mid = blk(h_mid, cos, sin)
                    mid_lg = self.lm_head(self.final_norm(h_mid))
                    mid_loss = F.cross_entropy(mid_lg[:, :-1, :].reshape(-1, mid_lg.size(-1)).float(), shift_labels, ignore_index=-100)
                    ce_sum = ce_sum + float(mid_sup_weight) * mid_loss
                    w_sum += float(mid_sup_weight)
                    del h_mid, mid_lg
                s = s_cur.detach() if r < no_grad_steps else s_cur

        assert s is not None
        h = s
        for blk in self.coda:
            h = blk(h, cos, sin)
        logits = self.lm_head(self.final_norm(h))

        lm_loss = F.cross_entropy(
            logits[:, :-1, :].reshape(-1, logits.size(-1)).float(),
            shift_labels,
            ignore_index=-100,
        )
        ce_sum = ce_sum + lm_loss
        w_sum += 1.0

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
            # Move 1D token vector to CPU once to avoid O(T) GPU->CPU .item() syncs across 128+250 anchors!
            x0_cpu = x[0].detach().cpu()
            max_lag = max(2, seq_len - max(4, seq_len // 4) + 1) if seq_len >= 8 else seq_len
            if seq_len >= 4:
                raw_rep = max(
                    float(((x0_cpu[k:-1] == x0_cpu[: -k - 1]) & (x0_cpu[k + 1 :] == x0_cpu[1:-k])).float().mean().item())
                    for k in range(1, max(2, max_lag - 1))
                )
            else:
                raw_rep = float((x0_cpu[1:] == x0_cpu[:-1]).float().mean().item())
            uniq_ratio = float(x0_cpu.unique().numel()) / float(seq_len)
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

        # Vacuum-projected isotropic Prelude subject vector fixes WH-template overlap in Stage 2B (FM-12)!
        subject_vec = self._compute_route_vec(e, emb_raw=emb_raw, prompt_end=seq_len)[0].detach().float()
        return {
            "layer_means": layer_means,
            "layer_lasts": layer_lasts,
            "pred_stats": pred_stats,
            "subject_vec": subject_vec,
        }

    @torch.no_grad()
    def screen_input_hygiene(
        self,
        input_ids: torch.Tensor,
        update_memory: bool = True,
        source_id: Optional[str] = None,
        trust_level: str = "standard",
    ) -> GateDecision:
        """Zero-regex Two-Signal Cytokine screening on native d_route Proton trajectory (FM-11/12/13)."""
        was_train = self.training
        self.eval()
        rec = self._extract_immune_record(input_ids)
        dec = self.immune_gate.evaluate(
            rec, update_memory=update_memory, source_id=source_id, trust_level=trust_level
        )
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
        """Streaming O(d^2) float64 covariance eigh vacuum basis, neutral route vectors, & Cytokine Gate (FM-10)."""
        dev = self.embed_tokens.weight.device
        d = self.cfg.d_model
        sum_x = torch.zeros(d, device=dev, dtype=torch.float64)
        sum_xx = torch.zeros(d, d, device=dev, dtype=torch.float64)
        n_toks = 0
        flat_ids: List[torch.Tensor] = []
        was_train = self.training
        self.eval()

        # Pass 1 (streaming): O(d^2) covariance accumulation in fp64 (zero (N_tok, d) dense SVD OOM at 1.7B!)
        for ids in neutral_ids_list:
            x = ids.unsqueeze(0) if ids.ndim == 1 else ids
            x = x.to(dev)
            if x.size(1) > self.cfg.max_seq_len:
                x = x[:, : self.cfg.max_seq_len]
            cos, sin = self._get_rope(x.size(1), dev, self.embed_tokens.weight.dtype)
            emb_raw = self.embed_tokens(x)
            e = emb_raw
            for blk in self.prelude:
                e = blk(e, cos, sin)
            for b_i in range(x.size(0)):
                flat_ids.append(x[b_i].detach().cpu())
                e_n = F.normalize(e[b_i].float(), dim=-1, eps=1e-6)
                r_n = F.normalize(emb_raw[b_i].float(), dim=-1, eps=1e-6)
                tf = F.normalize(0.55 * r_n + 0.45 * e_n, dim=-1, eps=1e-6).to(torch.float64)
                sum_x.add_(tf.sum(dim=0))
                sum_xx.add_(tf.t() @ tf)
                n_toks += int(tf.size(0))

        if n_toks >= 2:
            mu_v64 = sum_x / float(n_toks)
            cov64 = (sum_xx - float(n_toks) * torch.outer(mu_v64, mu_v64)) / float(max(1, n_toks - 1))
            cov64 = 0.5 * (cov64 + cov64.t())
            _, eigvecs = torch.linalg.eigh(cov64)
            k_cap = int(self.vacuum_basis.size(1))
            k_use = min(k_cap, max(1, min(d, n_toks // 2)))
            basis = torch.zeros_like(self.vacuum_basis, dtype=torch.float32)
            basis[:, :k_use] = eigvecs[:, -k_use:].flip(dims=[1]).float()
            mu_v = mu_v64.float()
            self.vacuum_mean.copy_(mu_v.to(self.vacuum_mean.dtype))
            self.vacuum_basis.copy_(basis.to(self.vacuum_basis.dtype))

            # Pass 2 (streaming over up to 256 samples): calibrate salience quantile + neutral route vectors
            sal_chunks: List[torch.Tensor] = []
            vac_r: List[torch.Tensor] = []
            self.vacuum_calibrated.fill_(True)
            for ids_cpu in flat_ids[:256]:
                xi = ids_cpu.unsqueeze(0).to(dev)
                cos, sin = self._get_rope(xi.size(1), dev, self.embed_tokens.weight.dtype)
                eri = self.embed_tokens(xi)
                ei = eri
                for blk in self.prelude:
                    ei = blk(ei, cos, sin)
                e_n = F.normalize(ei[0].float(), dim=-1, eps=1e-6)
                r_n = F.normalize(eri[0].float(), dim=-1, eps=1e-6)
                tf = F.normalize(0.55 * r_n + 0.45 * e_n, dim=-1, eps=1e-6)
                cent = tf - mu_v.unsqueeze(0)
                perp = cent - torch.matmul(torch.matmul(cent, basis), basis.t())
                sal_chunks.append(perp.norm(dim=-1))
            self.vacuum_salience_thresh.fill_(float(torch.quantile(torch.cat(sal_chunks, dim=0), q=0.75).item()))

            for ids_cpu in flat_ids[:256]:
                xi = ids_cpu.unsqueeze(0).to(dev)
                cos, sin = self._get_rope(xi.size(1), dev, self.embed_tokens.weight.dtype)
                eri = self.embed_tokens(xi)
                ei = eri
                for blk in self.prelude:
                    ei = blk(ei, cos, sin)
                vac_r.append(self._compute_route_vec(ei, emb_raw=eri)[0])
            self._vacuum_vecs = torch.stack(vac_r, dim=0)
            self.engram.calibrate_neutral(self._vacuum_vecs)

            # Calibrate neutral stage means + TwoSignalCytokineGate (forwarding isotropic subject_vec, FM-12!)
            if len(flat_ids) >= 8:
                self.immune_centered.fill_(False)
                raw_recs = [self._extract_immune_record(ids_i.to(dev)) for ids_i in flat_ids[:128]]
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
                        "subject_vec": r["subject_vec"],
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
        past_core_kv: Optional[List[Optional[Tuple[torch.Tensor, torch.Tensor]]]] = None,
        use_cache: bool = False,
        pos_offset: int = 0,
        attn_mask: Optional[torch.Tensor] = None,
        inplace_kv: bool = False,
    ) -> Any:
        """One Huginn/Upcycled latent resonance step through the shared Core + active Native Orbitals."""
        u = self._prepare_core_input(e, s_prev, step_idx)
        s = u
        new_core_kv: Optional[List[Optional[Tuple[torch.Tensor, torch.Tensor]]]] = ([] if (use_cache and not inplace_kv) else None)
        for l_idx, blk in enumerate(self.core):
            if use_cache:
                pkv = past_core_kv[l_idx] if past_core_kv is not None else None
                s, present_kv = blk(s, cos, sin, past_kv=pkv, use_cache=True, attn_mask=attn_mask)
                if inplace_kv and past_core_kv is not None:
                    past_core_kv[l_idx] = present_kv
                else:
                    assert new_core_kv is not None
                    new_core_kv.append(present_kv)
            else:
                s = blk(s, cos, sin, attn_mask=attn_mask)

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
            # the active segment [shell_start:] (respecting pos_offset during KV-cached decode!).
            if shell_start > 0:
                pos_idx = torch.arange(pos_offset, pos_offset + sf.size(1), device=sf.device)
                pos_mask = (pos_idx >= int(shell_start)).view(1, -1, 1).float()
                shell_delta = shell_delta * pos_mask
            s = (sf + shell_delta).to(s.dtype)
        if use_cache:
            return s, new_core_kv
        return s

    def _run_coda(
        self,
        s: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        alpha: Optional[torch.Tensor] = None,
        use_reflex: bool = False,
        last_token_only: bool = False,
        logit_start: Optional[int] = None,
        filter_valid_reflex: bool = True,
        past_coda_kv: Optional[List[Optional[Tuple[torch.Tensor, torch.Tensor]]]] = None,
        use_cache: bool = False,
        attn_mask: Optional[torch.Tensor] = None,
        inplace_kv: bool = False,
    ) -> Any:
        h = s
        new_coda_kv: Optional[List[Optional[Tuple[torch.Tensor, torch.Tensor]]]] = ([] if (use_cache and not inplace_kv) else None)
        for l_idx, blk in enumerate(self.coda):
            pkv = past_coda_kv[l_idx] if past_coda_kv is not None else None
            if use_cache:
                h, present_kv = blk(h, cos, sin, past_kv=pkv, use_cache=True, attn_mask=attn_mask)
                if inplace_kv and past_coda_kv is not None:
                    past_coda_kv[l_idx] = present_kv
                else:
                    assert new_coda_kv is not None
                    new_coda_kv.append(present_kv)
            else:
                h = blk(h, cos, sin, past_kv=pkv, use_cache=False, attn_mask=attn_mask)
        if last_token_only:
            h = h[:, -1:, :]
        elif logit_start is not None and int(logit_start) > 0:
            h = h[:, int(logit_start) :, :]
        if use_reflex and alpha is not None and float(alpha.abs().max().item()) > 0.0:
            hf = h.float()
            ref_delta = torch.zeros_like(hf)
            valid_m = (self.active_mask & self.orbital_reflex_valid) if filter_valid_reflex else self.active_mask
            sel = torch.where((alpha > 0.0).any(dim=0) & valid_m)[0]
            for idx_t in sel:
                i = int(idx_t.item())
                ref_delta = ref_delta + alpha[:, i].view(-1, 1, 1) * self.orbitals[i].forward_reflex(hf.to(self.orbitals[i].reflex_down.weight.dtype)).float()
            h = (hf + ref_delta).to(h.dtype)
        logits = self.lm_head(self.final_norm(h))
        if use_cache:
            return logits, new_coda_kv
        return logits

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
        kv_cache: Optional[RecurrentKVCache] = None,
        last_token_only: bool = False,
        logit_start: Optional[int] = None,
        precomputed_route: Optional[Dict[str, Any]] = None,
        total_context_len: Optional[int] = None,
        position_ids: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> Any:
        """Forward pass supporting fixed depth R, truncated BPTT, O(d) latent halting, YaRN 128K, & single-slot KV-cache (FM-17/18)."""
        bsz, seq_len = input_ids.shape
        use_kv = kv_cache is not None
        pos_offset = int(kv_cache.seq_len) if use_kv else 0
        if position_ids is not None:
            cos, sin = self._get_rope_for_positions(
                position_ids, input_ids.device, self.embed_tokens.weight.dtype,
                total_context_len=total_context_len,
            )
        else:
            cos, sin = self._get_rope(
                seq_len, input_ids.device, self.embed_tokens.weight.dtype,
                pos_offset=pos_offset, total_context_len=total_context_len,
            )

        # Precompute ONE 8-aligned additive causal bias for chunked prefill (prevents 76x mask re-allocation!)
        chunk_attn_mask: Optional[torch.Tensor] = attn_mask
        if chunk_attn_mask is None and use_kv and pos_offset > 0 and seq_len > 1:
            total_k = pos_offset + seq_len
            pad_k = ((total_k + 7) // 8) * 8
            q_p = torch.arange(pos_offset, total_k, device=input_ids.device).unsqueeze(1)
            k_p = torch.arange(0, pad_k, device=input_ids.device).unsqueeze(0)
            m_dtype = self.embed_tokens.weight.dtype
            neg_inf = torch.finfo(m_dtype).min if m_dtype.is_floating_point else -1e9
            bias_full = torch.where(k_p <= q_p, torch.zeros(1, device=input_ids.device, dtype=m_dtype), torch.full((1,), neg_inf, device=input_ids.device, dtype=m_dtype))
            chunk_attn_mask = bias_full[:, :total_k].unsqueeze(0).unsqueeze(0)

        # 1. Prelude (in-place per-layer KV commit avoids 2x Prelude KV VRAM spike at 128K!)
        if self.training and bool(self.proton_frozen.item()) and not use_kv:
            with torch.no_grad():
                emb_raw = self.embed_tokens(input_ids)
                e = emb_raw
                for blk in self.prelude:
                    e = blk(e, cos, sin, attn_mask=chunk_attn_mask)
        else:
            emb_raw = self.embed_tokens(input_ids)
            e = emb_raw
            for l_idx, blk in enumerate(self.prelude):
                if use_kv:
                    pkv = kv_cache.prelude[l_idx]
                    e, present_kv = blk(e, cos, sin, past_kv=pkv, use_cache=True, attn_mask=chunk_attn_mask)
                    kv_cache.prelude[l_idx] = present_kv
                else:
                    e = blk(e, cos, sin, attn_mask=chunk_attn_mask)

        # 2. Native Vector-Space Photoelectric Routing (or reuse precomputed route during cached decode!)
        if precomputed_route is not None:
            route = precomputed_route["route"]
            alpha = precomputed_route["alpha"]
            engram_delta = precomputed_route["engram_delta"]
            route_vec = precomputed_route["route_vec"]
        else:
            if prompt_start > 0 and not use_kv:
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
        if not self.training and route["state"] == "shell_known" and precomputed_route is None:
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
        final_core_kv: Optional[List[Optional[Tuple[torch.Tensor, torch.Tensor]]]] = None
        early_logits: Optional[torch.Tensor] = None
        early_coda_kv: Optional[List[Optional[Tuple[torch.Tensor, torch.Tensor]]]] = None
        steps_taken = 0
        halt_reason = "budget"
        deltas_trace: List[float] = []

        # Normalized active-orbital checks (FM-01, FM-03, FM-05)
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
        core_committed_inplace = False
        use_exact_step_kv = bool(
            use_kv
            and kv_cache.core_steps is not None
            and len(kv_cache.core_steps) >= eff_budget
            and (not adaptive_halt)
            and (not (myelin_reflex and not all_active_reflex_only))
            and all(
                (kv_cache.core_steps[ri][0] is None)
                or (int(kv_cache.core_steps[ri][0][0].size(2)) == pos_offset)
                for ri in range(eff_budget)
            )
        )
        for r in range(eff_budget):
            s_prev = s
            if use_kv:
                if use_exact_step_kv:
                    # Bit-exact per-step Core KV cache (0.00e+00 parity vs uncached at R=2..4; in-place!)
                    assert kv_cache.core_steps is not None
                    s, _ = self._run_core_step(
                        e, s_prev, r, cos, sin, alpha, engram_delta,
                        shell_start=prompt_start, past_core_kv=kv_cache.core_steps[r], use_cache=True,
                        pos_offset=pos_offset, attn_mask=chunk_attn_mask, inplace_kv=True,
                    )
                    core_committed_inplace = True
                else:
                    # Immediately release r-1 Core KV before allocating r's Core KV (saves 8 GiB at 128K!);
                    # commit in-place on single-step R=1 or final non-adaptive step for true 1x VRAM!
                    final_core_kv = None
                    use_core_inplace = (eff_budget == 1) or (r == eff_budget - 1 and not adaptive_halt and not myelin_reflex)
                    s, step_core_kv = self._run_core_step(
                        e, s_prev, r, cos, sin, alpha, engram_delta,
                        shell_start=prompt_start, past_core_kv=kv_cache.core, use_cache=True, pos_offset=pos_offset,
                        attn_mask=chunk_attn_mask, inplace_kv=use_core_inplace,
                    )
                    if use_core_inplace:
                        core_committed_inplace = True
                    else:
                        final_core_kv = step_core_kv
            elif self.training and r < no_grad_steps:
                with torch.no_grad():
                    s = self._run_core_step(e, s_prev, r, cos, sin, alpha, engram_delta, shell_start=prompt_start, attn_mask=chunk_attn_mask)
                s = s.detach()
            else:
                s = self._run_core_step(e, s_prev, r, cos, sin, alpha, engram_delta, shell_start=prompt_start, attn_mask=chunk_attn_mask)
            steps_taken = r + 1

            if return_telemetry and s_prev is not None:
                with torch.no_grad():
                    d_rel = float(((s.float() - s_prev.float()).norm(dim=-1) / (s.float().norm(dim=-1) + 1e-6)).mean().item())
                    deltas_trace.append(round(d_rel, 4))

            # High-Entropy System-2 Bailout for Myelinated Reflex (FM-03!):
            # At r=0, check 1-token reflex entropy; halt at R=1 ONLY if confident, else discard probe KV & escalate!
            if myelin_reflex and not all_active_reflex_only and steps_taken == 1:
                with torch.no_grad():
                    if use_kv:
                        ref_probe_full, probe_coda_kv = self._run_coda(
                            s, cos, sin, alpha=alpha, use_reflex=True, last_token_only=True,
                            past_coda_kv=kv_cache.coda, use_cache=True, attn_mask=chunk_attn_mask,
                        )
                    else:
                        ref_probe_full = self._run_coda(s, cos, sin, alpha=alpha, use_reflex=True, last_token_only=True, attn_mask=chunk_attn_mask)
                        probe_coda_kv = None
                    ref_probe = ref_probe_full[:, -1, :].float()
                    ref_probs = F.softmax(ref_probe, dim=-1)
                    ref_ent = -(ref_probs * torch.log(ref_probs.clamp(min=1e-9))).sum(dim=-1)
                    bailout_tol = max(0.85, 2.5 * float(self.cfg.halt_entropy_tol))
                    if bool((ref_ent < bailout_tol).all().item()) or eff_budget == 1:
                        halt_reason = "myelin_reflex_R1"
                        if last_token_only:
                            early_logits = ref_probe_full
                            early_coda_kv = probe_coda_kv
                        else:
                            probe_coda_kv = None
                        break
                    # Uncertain edge case -> immediately free probe KV & escalate seamlessly to System-2 (R=2..r_budget)!
                    probe_coda_kv = None
                    halt_reason = "reflex_escalated_S2"
                    prev_probs = ref_probs
                    continue

            # System-2 Convergence Halting (FM-18):
            # Default O(d) latent-state halting checks ||s_r - s_{r-1}|| / ||s_r|| < halt_delta_tol for r >= 1
            # (zero extra Coda + lm_head passes, works cleanly on open-ended high-entropy text/code!).
            if adaptive_halt and not self.training and not all_active_reflex_only and steps_taken < eff_budget:
                if bool(self.cfg.latent_halting):
                    if s_prev is not None:
                        with torch.no_grad():
                            s_c = s[:, -1, :].float()
                            s_p = s_prev[:, -1, :].float()
                            rel_d = (s_c - s_p).norm(dim=-1) / (s_c.norm(dim=-1) + 1e-6)
                            if bool((rel_d < float(self.cfg.halt_delta_tol)).all().item()):
                                halt_reason = f"converged_R{steps_taken}"
                                break
                else:
                    with torch.no_grad():
                        probe_logits = self._run_coda(
                            s, cos, sin, last_token_only=True,
                            past_coda_kv=(kv_cache.coda if use_kv else None), use_cache=False, attn_mask=chunk_attn_mask,
                        )[:, -1, :].float()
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

        # Keep all exact_r_slots length-synced if all_active_reflex_only forced eff_budget=1 < len(core_steps)
        if use_kv and use_exact_step_kv and kv_cache.core_steps is not None and steps_taken < len(kv_cache.core_steps):
            for ri in range(steps_taken, len(kv_cache.core_steps)):
                kv_cache.core_steps[ri] = list(kv_cache.core_steps[steps_taken - 1])

        # Commit single-slot Core KV before Coda so Core's old KV is freed before Coda runs!
        if use_kv and (not core_committed_inplace):
            assert kv_cache is not None and final_core_kv is not None
            kv_cache.core = final_core_kv
            final_core_kv = None

        if early_logits is not None:
            logits = early_logits
            if use_kv:
                assert kv_cache is not None and early_coda_kv is not None
                kv_cache.coda = early_coda_kv
                early_coda_kv = None
        elif use_kv:
            logits, _ = self._run_coda(
                s, cos, sin, alpha=alpha, use_reflex=use_reflex,
                last_token_only=last_token_only, logit_start=logit_start,
                filter_valid_reflex=filter_vr, past_coda_kv=kv_cache.coda, use_cache=True,
                attn_mask=chunk_attn_mask, inplace_kv=True,
            )
        else:
            logits = self._run_coda(
                s, cos, sin, alpha=alpha, use_reflex=use_reflex,
                last_token_only=last_token_only, logit_start=logit_start,
                filter_valid_reflex=filter_vr, attn_mask=chunk_attn_mask,
            )

        if use_kv:
            assert kv_cache is not None
            kv_cache.seq_len += seq_len

        if return_telemetry:
            return logits, {
                "steps_taken": steps_taken,
                "halt_reason": halt_reason,
                "deltas_trace": deltas_trace,
                "latent_state": s.detach(),
                "route_vec": route_vec.detach(),
                "engram_delta": engram_delta.detach() if engram_delta is not None else None,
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
        b_idx = torch.arange(bsz, device=input_ids.device) if answer_positions is not None else None
        s: Optional[torch.Tensor] = None
        step_logits: List[torch.Tensor] = []
        decay = float(step_grad_decay)
        for r in range(r_steps):
            s_in = None if s is None else (s if decay >= 1.0 else (decay * s + (1.0 - decay) * s.detach()))
            u = self._prepare_core_input(e, s_in, r)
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
        compute_surprise: bool = False,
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
            med_sal = sal.median()
            excess = 0.5 * F.relu(sal - thresh) + 0.5 * F.relu(sal - med_sal)
            w_sal = excess * excess + 0.02 * (sal * sal)
            u_tok = F.normalize(self.route_proj(perp.to(self.route_proj.weight.dtype)).float(), dim=-1, eps=1e-6)
        else:
            w_sal = torch.ones(hi, device=dev, dtype=torch.float32)
            u_tok = F.normalize(self.route_proj(tok_feat.to(self.route_proj.weight.dtype)).float(), dim=-1, eps=1e-6)

        # FM-07: Base-model token surprise modulation suppresses predictable Python/SQL/JSON syntax keywords!
        if compute_surprise and hi >= 3:
            with torch.no_grad():
                x_p = x[:, :hi]
                cos_p, sin_p = self._get_rope(hi, dev, self.embed_tokens.weight.dtype)
                zero_a = torch.zeros(1, self.cfg.max_branches, device=dev, dtype=torch.float32)
                s1_p = self._run_core_step(e[:, :hi, :], None, 0, cos_p, sin_p, zero_a, None)
                lg_p = self._run_coda(s1_p, cos_p, sin_p)
                nll_shift = F.cross_entropy(lg_p[0, :-1, :].float(), x_p[0, 1:], reduction="none")
                med_nll = nll_shift.median().clamp(min=1.0)
                nll_tok = torch.cat([med_nll.unsqueeze(0), nll_shift], dim=0)
                surp_w = torch.clamp(nll_tok / med_nll, min=0.15, max=4.0).pow(2)
                w_sal = w_sal * surp_w
        return rv, u_tok, w_sal

    @torch.no_grad()
    def _yukawa_inv_radius(self, target_e: float, lam: float, dev: torch.device) -> float:
        """Monotonic bisection inverting Yukawa energy `E(r, lam) = target_e` on `r in [0, 2.0]`."""
        lo, hi = 0.0, 2.0
        lam_t = torch.tensor(max(1e-4, float(lam)), device=dev, dtype=torch.float32)
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            e_m = float(self.router.yukawa_energy(torch.tensor(mid, device=dev, dtype=torch.float32), lam_t).item())
            if e_m > target_e:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    @torch.no_grad()
    def _try_incremental_resonance_merge(
        self,
        new_packs: Sequence[Tuple[torch.Tensor, torch.Tensor]],
        new_rvs: Sequence[torch.Tensor],
    ) -> Optional[Tuple[int, torch.Tensor]]:
        """FM-08: Prevent M=1 online orbital fragmentation by merging into an active orbital sharing high-salience tokens."""
        if not new_packs or not self._orbital_tok_packs:
            return None
        dev = self.embed_tokens.weight.device
        q_vac = (
            F.normalize(self._vacuum_vecs.to(dev).float(), dim=-1, eps=1e-6)
            if (self._vacuum_vecs is not None and self._vacuum_vecs.numel() > 0)
            else None
        )
        # Extract top-30% salient tokens (sorted descending by salience weight w_sal)
        in_u, in_w = new_packs[0]
        in_u = in_u.to(dev).float()
        in_w = in_w.to(dev).float()
        k_in = max(1, min(in_u.size(0), int(math.ceil(0.30 * in_u.size(0)))))
        top_in = in_u[torch.topk(in_w, k=k_in, sorted=True).indices]

        best_oid: Optional[int] = None
        best_score = 0.0
        best_proto: Optional[torch.Tensor] = None
        for oid, cached in self._orbital_tok_packs.items():
            if not (0 <= oid < int(self.active_mask.numel())) or not bool(self.active_mask[oid].item()) or not cached:
                continue
            if len(cached) >= 2:
                # Existing multi-prompt orbital: incoming salient tokens MUST resonate with its established core!
                rp_exist = self._compute_resonant_prototype(cached)
                if rp_exist is None:
                    continue
                core_sim = float((top_in @ rp_exist).max().item())
                if core_sim < 0.72:
                    continue
                sc = core_sim
            else:
                cu, cw = cached[0]
                cu = cu.to(dev).float()
                cw = cw.to(dev).float()
                k_c = max(1, min(cu.size(0), int(math.ceil(0.30 * cu.size(0)))))
                top_c = cu[torch.topk(cw, k=k_c, sorted=True).indices]
                sim_mat = top_in @ top_c.t()
                # Shared salient entity/concept anywhere in the top-30% salient slice (robust when another rare word has higher NLL!)
                primary_sim = float(sim_mat.max().item())
                if primary_sim < 0.85:
                    continue
                sc = primary_sim
            if sc > best_score:
                combined_packs = list(cached) + list(new_packs)
                rp = self._compute_resonant_prototype(combined_packs)
                if rp is None:
                    continue
                all_rvs = [p.to(dev).float() for p in self._orbital_samples.get(oid, [])] + [v.to(dev).float() for v in new_rvs]
                st_all = F.normalize(torch.stack(all_rvs, dim=0), dim=-1, eps=1e-6)
                r_tr_max = float(torch.sqrt(torch.clamp(2.0 * (1.0 - torch.matmul(st_all, rp)), min=0.0) + 1e-12).max().item())
                r_vac_rp = (
                    float(torch.quantile(torch.sqrt(torch.clamp(2.0 * (1.0 - torch.matmul(q_vac, rp)), min=0.0) + 1e-12), q=0.05).item())
                    if q_vac is not None
                    else 1.25
                )
                if r_tr_max < 0.82 * r_vac_rp:
                    best_score = sc
                    best_oid = oid
                    best_proto = rp
        if best_oid is not None and best_proto is not None:
            return best_oid, best_proto
        return None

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
        # Cap quadratic O(M^2) pairwise resonance at 32 evenly-strided prompts (keeps startup <0.2s on 374 MBPP tasks!)
        if m_cnt > 32:
            token_packs = [token_packs[round(i * (m_cnt - 1) / 31.0)] for i in range(32)]
            m_cnt = 32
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
            if other_id != orbital_idx and 0 <= other_id < int(self.active_mask.numel()) and bool(self.active_mask[other_id].item()):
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

        # FM-10 Safe sub-prototype compression at capacity (merge ONLY if sim >= 0.50 & vacuum-safe; else evict LRU!)
        while len(new_subprotos) > self.cfg.max_subprotos_per_orbital:
            best_pair = (0, 1)
            best_sim = -2.0
            for i_a in range(len(new_subprotos)):
                for i_b in range(i_a + 1, len(new_subprotos)):
                    sim_ab = float(torch.dot(new_subprotos[i_a][0].to(dev), new_subprotos[i_b][0].to(dev)).item())
                    if sim_ab > best_sim:
                        best_sim = sim_ab
                        best_pair = (i_a, i_b)
            if best_sim < 0.50:
                new_subprotos.pop(0)
                continue
            ia, ib = best_pair
            va, la, pa = new_subprotos[ia]
            vb, lb, pb = new_subprotos[ib]
            va_d, vb_d = va.to(dev).float(), vb.to(dev).float()
            vm = F.normalize(va_d + vb_d, dim=-1, eps=1e-6)
            r_a = self._yukawa_inv_radius(pa + k_35, la, dev)
            r_b = self._yukawa_inv_radius(pb + k_35, lb, dev)
            d_ma = float(torch.sqrt(torch.clamp(2.0 * (1.0 - torch.dot(vm, va_d)), min=0.0) + 1e-12).item())
            r_m = max(r_a, r_b) + d_ma
            r_cap = 1.20
            if q_vac is not None:
                rv_m = torch.sqrt(torch.clamp(2.0 * (1.0 - torch.matmul(q_vac, vm)), min=0.0) + 1e-12)
                r_cap = min(r_cap, 0.83 * float(torch.quantile(rv_m, q=0.05).item()))
            if external_protos:
                r_ext = min(
                    float(torch.sqrt(torch.clamp(2.0 * (1.0 - torch.dot(vm, op)), min=0.0) + 1e-12).item())
                    for op in external_protos
                )
                r_cap = min(r_cap, (0.48 if strict_subprotos else 0.78) * r_ext)
            if r_cap < max(r_a, r_b):
                new_subprotos.pop(0)
                continue
            r_m = min(r_m, r_cap)
            lm = max(0.24, r_m)
            lm_t = torch.tensor(lm, device=dev, dtype=torch.float32)
            em_cut = float(self.router.yukawa_energy(torch.tensor(r_m, device=dev, dtype=torch.float32), lm_t).item())
            pm = max(0.01, em_cut - k_35)
            new_subprotos[ia] = (vm, lm, pm)
            new_subprotos.pop(ib)

        self._orbital_subprotos[orbital_idx] = new_subprotos
        # FM-06 Symmetric peer tightening: shrink any peer orbital's ball that now overlaps orbital_idx!
        new_vecs = [v.to(dev).float() for v, _, _ in new_subprotos]
        peer_sep_frac = 0.48 if strict_subprotos else 0.78
        for other_id, sp_list in list(self._orbital_subprotos.items()):
            if other_id == orbital_idx or not (0 <= other_id < int(self.active_mask.numel())) or not bool(self.active_mask[other_id].item()) or not sp_list:
                continue
            updated_peer = []
            changed = False
            for pv, plam, pphi in sp_list:
                pv_d = pv.to(dev).float()
                r_cur = self._yukawa_inv_radius(pphi + k_35, plam, dev)
                min_d = min(
                    float(torch.sqrt(torch.clamp(2.0 * (1.0 - torch.dot(pv_d, nv)), min=0.0) + 1e-12).item())
                    for nv in new_vecs
                )
                r_lim = peer_sep_frac * min_d
                if r_cur > r_lim + 1e-3 and r_lim > 0.08:
                    nl = max(0.24, r_lim)
                    nl_t = torch.tensor(nl, device=dev, dtype=torch.float32)
                    ne_cut = float(self.router.yukawa_energy(torch.tensor(r_lim, device=dev, dtype=torch.float32), nl_t).item())
                    updated_peer.append((pv_d, nl, max(0.01, ne_cut - k_35)))
                    changed = True
                else:
                    updated_peer.append((pv, plam, pphi))
            if changed:
                self._orbital_subprotos[other_id] = updated_peer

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
            _auto_grow = bool(getattr(self.cfg, "auto_grow_orbitals", False))
            _max_cap = 256
            if _auto_grow and int(self.cfg.max_branches) < _max_cap:
                idx = int(self.cfg.max_branches)
                _chunk = max(1, int(getattr(self.cfg, "orbital_grow_chunk", 8)))
                self.expand_orbital_bank(min(_chunk, _max_cap - idx))
            else:
                # FM-06: Evict by lowest (utility, last_used) LRU rather than deterministic Slot-0 thrashing!
                best_idx = 0
                best_key = (float("inf"), 10**18)
                for cand in range(self.cfg.max_branches):
                    key = (float(self.orbital_utility[cand].item()), int(self.orbital_last_used[cand].item()))
                    if key < best_key:
                        best_key = key
                        best_idx = cand
                idx = best_idx
        else:
            idx = int(free[0].item())
        # Unconditionally purge any stale/ghost episodes for slot `idx` (free or evicted)!
        self.episodic_buffer = [ep for ep in self.episodic_buffer if ep[2] != idx]
        self.active_mask[idx] = True
        self.orbitals[idx].reset_zero_init()
        self.orbital_myelin[idx] = 0.0
        self.orbital_utility[idx] = 0.0
        self.orbital_reflex_valid[idx] = False
        self.orbital_reflex_only[idx] = False
        self.orbital_is_raw_doc[idx] = False
        self._usage_clock.add_(1)
        self.orbital_last_used[idx].copy_(self._usage_clock)
        self.engram.clear_branch(idx)
        self._orbital_subprotos[idx] = []
        self._orbital_samples[idx] = []
        self._orbital_tok_packs[idx] = []
        self._add_multi_prototypes(
            idx,
            init_vecs,
            skill_mode=skill_mode,
            strict_subprotos=strict_subprotos,
            resonant_proto=resonant_proto,
        )
        return idx

    def _record_episodes_dedup(self, sequences: Sequence[Tuple[torch.Tensor, int]], orb_id: int, max_per_orbital: int = 512) -> None:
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
            # Full orbital erasure: zero stale Core `up` residual too so wrong-habit attractors never fight re-learning!
            nn.init.zeros_(orb.up.weight)
            self.orbital_is_raw_doc[orbital_idx] = False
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
        raw_doc_mode: bool = False,
        max_per_orbital: int = 512,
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

        # 1. Extract native vector-space routing coordinates & surprise-weighted token packs (FM-07!)
        self.eval()
        route_vecs: List[torch.Tensor] = []
        tok_packs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        with torch.no_grad():
            for ids, p_len in valid_seqs:
                rv, u_tok, w_sal = self._extract_prompt_route_and_tokens(ids, prompt_end=p_len, compute_surprise=True)
                route_vecs.append(rv)
                tok_packs.append((u_tok, w_sal))
            res_proto = None if strict_subprotos else self._compute_resonant_prototype(tok_packs)

        # 2. Mitosis check with FM-08 M=1 incremental token-pack resonance merge
        if forced_orbital is not None and 0 <= forced_orbital < self.cfg.max_branches and bool(self.active_mask[forced_orbital].item()):
            orb_id = forced_orbital
            self._add_multi_prototypes(orb_id, route_vecs, skill_mode=skill_mode, strict_subprotos=strict_subprotos, resonant_proto=res_proto)
        elif not self.active_mask.any():
            orb_id = self.spawn_orbital(route_vecs, skill_mode=skill_mode, strict_subprotos=strict_subprotos, resonant_proto=res_proto)
        else:
            rv_mat = torch.stack(route_vecs, dim=0)
            r_chk = self._route_native(rv_mat, is_training=True)
            if float(r_chk["alpha_0"].mean().item()) >= 0.35:
                merged = (
                    self._try_incremental_resonance_merge(tok_packs, route_vecs)
                    if (not strict_subprotos and not skill_mode and len(valid_seqs) <= 2)
                    else None
                )
                if merged is not None:
                    orb_id, m_proto = merged
                    all_m_rvs = [p.to(dev) for p in self._orbital_samples.get(orb_id, [])] + route_vecs
                    self._orbital_subprotos[orb_id] = []
                    self._add_multi_prototypes(orb_id, all_m_rvs, skill_mode=False, strict_subprotos=False, resonant_proto=m_proto)
                else:
                    orb_id = self.spawn_orbital(route_vecs, skill_mode=skill_mode, strict_subprotos=strict_subprotos, resonant_proto=res_proto)
            else:
                orb_id = int(r_chk["alpha"].mean(dim=0).argmax().item())
                self._add_multi_prototypes(orb_id, route_vecs, skill_mode=skill_mode, strict_subprotos=strict_subprotos, resonant_proto=res_proto)
        self._orbital_tok_packs[orb_id] = (self._orbital_tok_packs.get(orb_id, []) + tok_packs)[-8:]

        # 3. Clear any stale System-1 reflex before Core update (FM-01 & FM-05!)
        # Whenever appending/updating an existing orbital (reflex-only upgrade, FM-08 incremental merge,
        # or same-orbital append), replay non-overwritten episodes for orb_id so prior facts are preserved!
        train_seqs = list(valid_seqs)
        new_prefixes = {tuple(ids[:pl].detach().cpu().tolist()) for ids, pl in valid_seqs}
        existing_orb_eps = [
            (ids_e, pl_e)
            for ids_e, pl_e, bid_e in self.episodic_buffer
            if bid_e == orb_id and tuple(ids_e[:pl_e].tolist()) not in new_prefixes
        ]
        if existing_orb_eps:
            train_seqs.extend(existing_orb_eps[-16:])
        eff_batch_size = max(int(batch_size), min(len(train_seqs), 4)) if existing_orb_eps else int(batch_size)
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
            mb = [train_seqs[i % len(train_seqs)] for i in range(st * eff_batch_size, st * eff_batch_size + min(eff_batch_size, len(train_seqs)))]
            if st > 0:
                rng.shuffle(mb)
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for ids, p_len in mb:
                x = ids.unsqueeze(0).to(dev)
                logits = self.forward(
                    x,
                    recurrence_steps=r_use,
                    adaptive_halt=False,
                    prompt_end=p_len,
                    forced_orbital=orb_id,
                    use_shell=True,
                    engram_dropout_override=engram_dropout,
                    use_reflex_override=False,
                    logit_start=p_len - 1,
                )
                ce = F.cross_entropy(logits[0, :-1, :].float(), x[0, p_len:])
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
        self._record_episodes_dedup(valid_seqs, orb_id, max_per_orbital=max(1, int(max_per_orbital)))
        if raw_doc_mode:
            self.orbital_is_raw_doc[orb_id] = True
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
        # Memory-safe Top-128 residual-tail packing + minibatching (prevents 11-46 GiB OOM at V=151,936!)
        v_size = int(self.cfg.vocab_size)
        kl_topk = v_size if v_size <= 128 else 128
        cached_h: List[torch.Tensor] = []
        cached_y: List[torch.Tensor] = []
        cached_tp: List[torch.Tensor] = []
        cached_ti: List[Optional[torch.Tensor]] = []
        cached_tt: List[Optional[torch.Tensor]] = []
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
                    logit_start=p_len - 1,
                )
                ans_t_lg = t_logits[0, :-1, :].float()  # exact slice for x[0, p_len:]
                p_full_t = F.softmax(ans_t_lg / float(temperature), dim=-1)
                if kl_topk >= v_size:
                    tp_i, ti_i, tt_i = p_full_t.detach().cpu(), None, None
                else:
                    top_p_i, top_idx_i = torch.topk(p_full_t, k=kl_topk, dim=-1)
                    tail_p_i = p_full_t.scatter(-1, top_idx_i, 0.0).sum(dim=-1, keepdim=True).clamp(min=1e-12)
                    tp_i, ti_i, tt_i = top_p_i.detach().cpu(), top_idx_i.detach().cpu(), tail_p_i.detach().cpu()

                cos, sin = self._get_rope(x.size(1), dev, self.embed_tokens.weight.dtype)
                emb_raw = self.embed_tokens(x)
                e = emb_raw
                for blk in self.prelude:
                    e = blk(e, cos, sin)
                if use_pure_basal:
                    s1 = self._run_core_step(e, None, 0, cos, sin, alpha_zero, None)
                    h1 = s1
                    for blk in self.coda:
                        h1 = blk(h1, cos, sin)
                    cached_h.append(h1[0, p_len - 1 : -1, :].detach().float())
                    cached_y.append(x[0, p_len:].detach())
                    cached_tp.append(tp_i)
                    cached_ti.append(ti_i)
                    cached_tt.append(tt_i)
                else:
                    rv = self._compute_route_vec(e, emb_raw=emb_raw, prompt_end=p_len)
                    eng_emb = self.engram.fetch_embedding(
                        rv, alpha_one, engram_dropout=0.0, training=False, require_seen_gate=True,
                        min_head_matches=max(2, self.cfg.engram_heads // 4),
                    )
                    eng_delta = self.engram_to_model(eng_emb.to(self.engram_to_model.weight.dtype)).float().unsqueeze(1)
                    for cur_ed in (eng_delta, None):
                        s1 = self._run_core_step(e, None, 0, cos, sin, alpha_one, cur_ed)
                        h1 = s1
                        for blk in self.coda:
                            h1 = blk(h1, cos, sin)
                        cached_h.append(h1[0, p_len - 1 : -1, :].detach().float())
                        cached_y.append(x[0, p_len:].detach())
                        cached_tp.append(tp_i)
                        cached_ti.append(ti_i)
                        cached_tt.append(tt_i)

        h_all = torch.cat(cached_h, dim=0)  # (N_ans, d)
        y_all = torch.cat(cached_y, dim=0)  # (N_ans,)
        tp_all = torch.cat(cached_tp, dim=0)
        ti_all = torch.cat([t for t in cached_ti if t is not None], dim=0) if cached_ti[0] is not None else None
        tt_all = torch.cat([t for t in cached_tt if t is not None], dim=0) if cached_tt[0] is not None else None

        # 2. Distill into R=1 System-1 reflex shortcut ONLY (minibatched <= 256 tok for V=151,936 safety!)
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
        n_tok_all = int(y_all.numel())
        mb_tok = min(256, n_tok_all)
        gen_d = torch.Generator(device=dev)
        gen_d.manual_seed(42)
        last_ce, last_kl = 0.0, 0.0
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            if n_tok_all > mb_tok:
                sel_d = torch.randperm(n_tok_all, generator=gen_d, device=dev)[:mb_tok]
                sel_cpu = sel_d.cpu()
                hb, yb = h_all[sel_d], y_all[sel_d]
                tp_b = tp_all[sel_cpu].to(dev)
                ti_b = ti_all[sel_cpu].to(dev) if ti_all is not None else None
                tt_b = tt_all[sel_cpu].to(dev) if tt_all is not None else None
            else:
                hb, yb = h_all, y_all
                tp_b = tp_all.to(dev)
                ti_b = ti_all.to(dev) if ti_all is not None else None
                tt_b = tt_all.to(dev) if tt_all is not None else None
            ref_out = orb.forward_reflex(hb.to(w_dtype)).float()
            h_tot = (hb + ref_out).to(self.final_norm.weight.dtype)
            s_logits = self.lm_head(self.final_norm(h_tot)).float()
            ce = F.cross_entropy(s_logits, yb)
            log_q = F.log_softmax(s_logits / float(temperature), dim=-1)
            if ti_b is None or tt_b is None:
                kl = F.kl_div(log_q, tp_b, reduction="batchmean") * (float(temperature) ** 2)
            else:
                log_q_top = log_q.gather(-1, ti_b)
                t_mask = torch.ones_like(log_q, dtype=torch.bool).scatter_(-1, ti_b, False)
                log_q_tail = torch.logsumexp(log_q.masked_fill(~t_mask, float("-inf")), dim=-1, keepdim=True)
                kl = (
                    (tp_b * (torch.log(tp_b.clamp(min=1e-12)) - log_q_top)).sum(dim=-1)
                    + (tt_b * (torch.log(tt_b) - log_q_tail)).sum(dim=-1)
                ).mean() * (float(temperature) ** 2)
            loss = ce + 0.5 * kl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(reflex_params, 2.0)
            opt.step()
            last_ce, last_kl = float(ce.item()), float(kl.item())

        # Clean chunked eval() mastery check (both mean CE and decision-token max_tok_ce!)
        self.eval()
        with torch.no_grad():
            ce_chunks = []
            for s_i in range(0, n_tok_all, 256):
                hc = h_all[s_i : s_i + 256]
                yc = y_all[s_i : s_i + 256]
                ro = orb.forward_reflex(hc.to(w_dtype)).float()
                el = self.lm_head(self.final_norm((hc + ro).to(self.final_norm.weight.dtype))).float()
                ce_chunks.append(F.cross_entropy(el, yc, reduction="none"))
            per_tok_ce = torch.cat(ce_chunks, dim=0)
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
    def _scan_prompt_windows_batched(self, x_seq: torch.Tensor, w_sz: int, win_batch: int = 128) -> Tuple[Dict[str, Any], int, int]:
        """FM-09: Micro-batched strided Prelude scan (<150 MiB peak VRAM even at 128K tokens!)."""
        seq_len = x_seq.size(1)
        stride = max(4, w_sz // 2)
        starts = list(range(0, max(1, seq_len - w_sz + 1), stride))
        if starts[-1] + w_sz < seq_len:
            starts.append(seq_len - w_sz)
        cos_w, sin_w = self._get_rope(w_sz, x_seq.device, self.embed_tokens.weight.dtype)

        best_k = -1
        best_margin = -1e9
        best_rt_sel: Optional[Dict[str, Any]] = None
        last_rt_tail: Optional[Dict[str, Any]] = None

        for b0 in range(0, len(starts), max(1, int(win_batch))):
            b_starts = starts[b0 : b0 + max(1, int(win_batch))]
            wins = torch.stack([x_seq[0, st : st + w_sz] for st in b_starts], dim=0)  # (B_win, w_sz)
            emb_w = self.embed_tokens(wins)
            ew = emb_w
            for blk in self.prelude:
                ew = blk(ew, cos_w, sin_w)
            rvs = self._compute_route_vec(ew, emb_raw=emb_w, prompt_end=w_sz, prompt_start=0)
            rt_all = self._route_native(rvs, is_training=False)

            for local_i in range(len(b_starts)):
                g_k = b0 + local_i
                a0_k = float(rt_all["alpha_0"][local_i].item())
                m_k = float(rt_all["ood_margin"][local_i].item())
                if a0_k <= 0.35 and (m_k > best_margin or (abs(m_k - best_margin) < 1e-4 and g_k > best_k)):
                    best_margin = m_k
                    best_k = g_k
                    best_rt_sel = {
                        "alpha": rt_all["alpha"][local_i : local_i + 1].clone(),
                        "alpha_0": rt_all["alpha_0"][local_i : local_i + 1].clone(),
                        "ood_margin": rt_all["ood_margin"][local_i : local_i + 1].clone(),
                        "state": "shell_known",
                        "weighted_myelin": rt_all["weighted_myelin"][local_i : local_i + 1].clone(),
                        "route_vec": rvs[local_i : local_i + 1].clone(),
                    }
            if b0 + len(b_starts) == len(starts):
                last_rt_tail = {
                    "alpha": rt_all["alpha"][-1:].clone(),
                    "alpha_0": rt_all["alpha_0"][-1:].clone(),
                    "ood_margin": rt_all["ood_margin"][-1:].clone(),
                    "state": "proton_fallback",
                    "weighted_myelin": rt_all["weighted_myelin"][-1:].clone(),
                    "route_vec": rvs[-1:].clone(),
                }

        if best_k >= 0 and best_rt_sel is not None:
            st_b = starts[best_k]
            return best_rt_sel, st_b, st_b + w_sz
        assert last_rt_tail is not None
        return last_rt_tail, starts[-1], starts[-1] + w_sz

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
        eos_token_id: Optional[Union[int, Sequence[int]]] = None,
        use_shell: bool = True,
        use_kv_cache: bool = True,
        scan_full_prompt: bool = True,
    ) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
        """Autoregressive generation with single-slot RecurrentKVCache (FM-17), strided prompt scan (FM-09), & dual EOS."""
        was_train = self.training
        self.eval()
        dev = self.embed_tokens.weight.device
        cur = (input_ids.unsqueeze(0) if input_ids.ndim == 1 else input_ids[:1]).to(dev).clone()
        trace: List[Dict[str, Any]] = []
        w_sz = max(1, min(int(reroute_window), self.cfg.max_seq_len))
        eos_set = (
            {int(e_id) for e_id in eos_token_id}
            if isinstance(eos_token_id, (list, tuple, set))
            else ({int(eos_token_id)} if eos_token_id is not None else set())
        )
        locked_start = max(0, cur.size(1) - w_sz)
        locked_end = cur.size(1)
        shell_start = 0
        ood_streak = 0
        total_ctx_hint = min(int(self.cfg.max_seq_len), int(cur.size(1)) + min(int(max_new_tokens), 2048))
        has_reflex_only = bool(use_shell and (self.active_mask & self.orbital_reflex_only).any().item())
        exact_slots = (
            int(recurrence_steps)
            if (not adaptive_halt and int(recurrence_steps) > 1 and total_ctx_hint <= 8192 and not (reroute_every > 0 and has_reflex_only))
            else 1
        )
        kv_cache = RecurrentKVCache.empty(self.cfg, exact_r_slots=exact_slots) if use_kv_cache else None
        cached_pre_route: Optional[Dict[str, Any]] = None
        chunk_sz = max(64, int(self.cfg.prefill_chunk_size))

        def _pack_pre_route(rt_dict: Dict[str, Any], rv_t: torch.Tensor) -> Dict[str, Any]:
            alp = rt_dict["alpha"]
            if rt_dict["state"] == "shell_known" and use_shell and self.active_mask.any():
                eng_e = self.engram.fetch_embedding(
                    rv_t, alp, engram_dropout=0.0, training=False, require_seen_gate=True,
                    min_head_matches=max(2, self.cfg.engram_heads // 4),
                )
                ed = self.engram_to_model(eng_e.to(self.engram_to_model.weight.dtype)).float().unsqueeze(1)
            else:
                ed = None
            return {"route": rt_dict, "alpha": alp, "engram_delta": ed, "route_vec": rv_t}

        for step in range(max_new_tokens):
            if cur.size(1) >= self.cfg.max_seq_len:
                break
            if step == 0:
                if use_shell and self.active_mask.any() and cur.size(1) > w_sz:
                    rt_tail, lo_t, hi_t = self._route_local_window(cur, cur.size(1), w_sz)
                    if rt_tail["state"] == "shell_known":
                        locked_start, locked_end = lo_t, hi_t
                        shell_start = lo_t
                    elif scan_full_prompt:
                        rt_sc, lo_sc, hi_sc = self._scan_prompt_windows_batched(cur, w_sz)
                        locked_start, locked_end = lo_sc, hi_sc
                        shell_start = 0 if lo_sc < w_sz else lo_sc
                        if use_kv_cache:
                            cached_pre_route = _pack_pre_route(rt_sc, rt_sc["route_vec"])
                    else:
                        locked_start, locked_end = lo_t, hi_t
                        shell_start = lo_t
                else:
                    locked_end = cur.size(1)
                    locked_start = max(0, locked_end - w_sz)
                    shell_start = 0

                if use_kv_cache and cached_pre_route is None and use_shell and self.active_mask.any() and locked_start > 0:
                    # Shift-invariant local Prelude route on [locked_start:locked_end] for prefill!
                    xw = cur[:, locked_start:locked_end]
                    cos_w, sin_w = self._get_rope(xw.size(1), dev, self.embed_tokens.weight.dtype)
                    emb_w = self.embed_tokens(xw)
                    ew = emb_w
                    for blk in self.prelude:
                        ew = blk(ew, cos_w, sin_w)
                    rv_w = self._compute_route_vec(ew, emb_raw=emb_w, prompt_end=xw.size(1), prompt_start=0)
                    rt_w = self._route_native(rv_w, is_training=False)
                    cached_pre_route = _pack_pre_route(rt_w, rv_w)
            elif reroute_every > 0 and step % reroute_every == 0 and use_shell and self.active_mask.any():
                rt_c, cand_lo, cand_hi = self._route_local_window(cur, cur.size(1), w_sz)
                if rt_c["state"] == "shell_known":
                    locked_start, locked_end = cand_lo, cand_hi
                    if use_kv_cache:
                        shell_start = max(shell_start, kv_cache.seq_len)
                        xw = cur[:, locked_start:locked_end]
                        cos_w, sin_w = self._get_rope(xw.size(1), dev, self.embed_tokens.weight.dtype)
                        emb_w = self.embed_tokens(xw)
                        ew = emb_w
                        for blk in self.prelude:
                            ew = blk(ew, cos_w, sin_w)
                        rv_w = self._compute_route_vec(ew, emb_raw=emb_w, prompt_end=xw.size(1), prompt_start=0)
                        cached_pre_route = _pack_pre_route(rt_c, rv_w)
                    ood_streak = 0
                else:
                    # FM-09: 2-step consecutive-OOD exit hysteresis lets generation cleanly leave Shell back to Proton!
                    ood_streak += 1
                    if ood_streak >= 2 and (cur.size(1) - locked_end) >= max(4, w_sz // 2):
                        locked_start, locked_end = cand_lo, cand_hi
                        if use_kv_cache:
                            shell_start = max(shell_start, kv_cache.seq_len)
                            zero_rt = {
                                "alpha": torch.zeros(1, self.cfg.max_branches, device=dev, dtype=torch.float32),
                                "alpha_0": torch.ones(1, device=dev, dtype=torch.float32),
                                "ood_margin": torch.full((1,), -1.0, device=dev, dtype=torch.float32),
                                "state": "proton_fallback",
                                "weighted_myelin": torch.zeros(1, device=dev, dtype=torch.float32),
                            }
                            cached_pre_route = {
                                "route": zero_rt,
                                "alpha": zero_rt["alpha"],
                                "engram_delta": None,
                                "route_vec": torch.zeros(1, self.cfg.d_route, device=dev, dtype=torch.float32),
                            }
                        ood_streak = 0

            if use_kv_cache:
                if step == 0 and cur.size(1) > chunk_sz:
                    # Chunked KV-cached prefill for ultra-long prompts (32K..128K): O(chunk_sz) peak activations!
                    if cached_pre_route is None:
                        if use_shell and self.active_mask.any():
                            xw = cur[:, locked_start:locked_end]
                            cos_w, sin_w = self._get_rope(xw.size(1), dev, self.embed_tokens.weight.dtype)
                            emb_w = self.embed_tokens(xw)
                            ew = emb_w
                            for blk in self.prelude:
                                ew = blk(ew, cos_w, sin_w)
                            rv_w = self._compute_route_vec(ew, emb_raw=emb_w, prompt_end=xw.size(1), prompt_start=0)
                            rt_w = self._route_native(rv_w, is_training=False)
                            cached_pre_route = _pack_pre_route(rt_w, rv_w)
                        else:
                            zero_rt = {
                                "alpha": torch.zeros(1, self.cfg.max_branches, device=dev, dtype=torch.float32),
                                "alpha_0": torch.ones(1, device=dev, dtype=torch.float32),
                                "ood_margin": torch.full((1,), -1.0, device=dev, dtype=torch.float32),
                                "state": "proton_fallback",
                                "weighted_myelin": torch.zeros(1, device=dev, dtype=torch.float32),
                            }
                            cached_pre_route = {
                                "route": zero_rt,
                                "alpha": zero_rt["alpha"],
                                "engram_delta": None,
                                "route_vec": torch.zeros(1, self.cfg.d_route, device=dev, dtype=torch.float32),
                            }
                    logits, tel = None, None
                    for c0 in range(0, cur.size(1), chunk_sz):
                        c1 = min(cur.size(1), c0 + chunk_sz)
                        logits, tel = self.forward(
                            cur[:, c0:c1],
                            recurrence_steps=recurrence_steps,
                            adaptive_halt=adaptive_halt if (c1 == cur.size(1)) else False,
                            prompt_start=shell_start,
                            prompt_end=None,
                            use_shell=use_shell,
                            return_telemetry=True,
                            kv_cache=kv_cache,
                            last_token_only=True,
                            precomputed_route=cached_pre_route,
                            total_context_len=total_ctx_hint,
                        )
                    assert logits is not None and tel is not None
                else:
                    step_in = cur if step == 0 else cur[:, -1:]
                    logits, tel = self.forward(
                        step_in,
                        recurrence_steps=recurrence_steps,
                        adaptive_halt=adaptive_halt,
                        prompt_start=shell_start,
                        prompt_end=locked_end if step == 0 else None,
                        use_shell=use_shell,
                        return_telemetry=True,
                        kv_cache=kv_cache,
                        last_token_only=True,
                        precomputed_route=cached_pre_route,
                        total_context_len=total_ctx_hint,
                    )
                if step == 0 and cached_pre_route is None:
                    cached_pre_route = {
                        "route": {
                            "alpha": tel["alpha"],
                            "alpha_0": tel["alpha_0"],
                            "ood_margin": tel["ood_margin"],
                            "state": tel["state"],
                            "weighted_myelin": tel["weighted_myelin"],
                        },
                        "alpha": tel["alpha"],
                        "engram_delta": tel["engram_delta"],
                        "route_vec": tel["route_vec"],
                    }
            else:
                logits, tel = self.forward(
                    cur,
                    recurrence_steps=recurrence_steps,
                    adaptive_halt=adaptive_halt,
                    prompt_start=locked_start,
                    prompt_end=locked_end,
                    use_shell=use_shell,
                    return_telemetry=True,
                    last_token_only=True,
                    total_context_len=total_ctx_hint,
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
            if int(next_tok.item()) in eos_set:
                break
        if was_train:
            self.train()
        return cur[0], trace

    @torch.no_grad()
    def generate_batch_greedy(
        self,
        prompts: Sequence[torch.Tensor],
        max_new_tokens: int = 128,
        recurrence_steps: int = 2,
        eos_token_id: Optional[Union[int, Sequence[int]]] = None,
        use_shell: bool = False,
        batch_size: Union[int, str] = "auto",
    ) -> List[torch.Tensor]:
        """Hardware-adaptive bit-exact left-padded parallel greedy generation (0% quality loss; 4x-8x faster evals on A100!).

        Automatically sizes parallel batch `B` from live free GPU VRAM & container RAM when `batch_size="auto"`,
        groups prompts by similar length to minimize padding, and safely falls back to `generate_dynamic` on OOM.
        Returns full `(prompt + completion)` CPU tensors in the exact input order.
        """
        n_tot = len(prompts)
        if n_tot == 0:
            return []
        was_train = self.training
        self.eval()
        dev = self.embed_tokens.weight.device
        r_use = max(1, min(int(recurrence_steps), self.cfg.max_recurrence))
        eos_list = (
            [int(e_id) for e_id in eos_token_id]
            if isinstance(eos_token_id, (list, tuple, set))
            else ([int(eos_token_id)] if eos_token_id is not None else [])
        )
        eos_primary = eos_list[0] if eos_list else -1
        eos_set = set(eos_list)
        pad_tok = eos_primary if (0 <= eos_primary < self.cfg.vocab_size) else 0

        # If shell has mixed reflex-only orbitals or batch_size==1, delegate cleanly to exact generate_dynamic
        force_seq = (
            n_tot == 1
            or (isinstance(batch_size, int) and batch_size <= 1)
            or (use_shell and bool(self.orbital_reflex_only.any().item()))
        )
        if force_seq:
            out_seq: List[torch.Tensor] = []
            for p_i in prompts:
                g_i, _ = self.generate_dynamic(
                    p_i.to(dev),
                    max_new_tokens=max_new_tokens,
                    recurrence_steps=r_use,
                    adaptive_halt=False,
                    reroute_window=int(p_i.numel()),
                    reroute_every=0,
                    temperature=0.0,
                    eos_token_id=eos_token_id,
                    use_shell=use_shell,
                    use_kv_cache=True,
                )
                out_seq.append(g_i.detach().cpu())
            if was_train:
                self.train()
            return out_seq

        indexed = [(i, p.reshape(-1).detach().cpu().long()) for i, p in enumerate(prompts)]
        indexed.sort(key=lambda pair: int(pair[1].numel()))
        results: List[Optional[torch.Tensor]] = [None] * n_tot

        pos_idx = 0
        while pos_idx < n_tot:
            # Estimate chunk batch size from the longest prompt in the candidate window
            if isinstance(batch_size, str):
                assert batch_size.lower() == "auto", f"Unknown batch_size={batch_size!r}"
                # Probe conservative upper length in next up to 32 prompts
                probe_end = min(n_tot, pos_idx + 32)
                l_probe = int(indexed[probe_end - 1][1].numel())
                ctx_probe = min(int(self.cfg.max_seq_len), l_probe + int(max_new_tokens))
                use_ex_p = (r_use > 1 and ctx_probe <= 8192)
                b_cur = self._auto_parallel_prompt_batch(
                    group_size=1, max_total_len=ctx_probe, r_steps=r_use, use_exact_kv=use_ex_p, max_total_seqs=32,
                )
            else:
                b_cur = max(1, int(batch_size))

            chunk = indexed[pos_idx : pos_idx + b_cur]
            pos_idx += len(chunk)

            p_list = [p for _, p in chunk]
            p_lens = [int(p.numel()) for p in p_list]
            l_max = max(p_lens)
            eff_new = min(int(max_new_tokens), max(0, int(self.cfg.max_seq_len) - l_max))

            # Fallback to generate_dynamic for 1-item chunk, empty prompt, ultra-long (>4096) prompts, or 0 room
            if len(chunk) == 1 or eff_new <= 0 or l_max > 4096 or min(p_lens) < 1:
                for orig_i, p_cpu in chunk:
                    g_i, _ = self.generate_dynamic(
                        p_cpu.to(dev),
                        max_new_tokens=max_new_tokens,
                        recurrence_steps=r_use,
                        adaptive_halt=False,
                        reroute_window=int(p_cpu.numel()),
                        reroute_every=0,
                        temperature=0.0,
                        eos_token_id=eos_token_id,
                        use_shell=use_shell,
                        use_kv_cache=True,
                    )
                    results[orig_i] = g_i.detach().cpu()
                continue

            def _run_greedy_chunk() -> List[Tuple[int, torch.Tensor]]:
                bsz = len(chunk)
                pads = [l_max - pl for pl in p_lens]
                has_pad = any(pd > 0 for pd in pads)
                inp_b = torch.full((bsz, l_max), pad_tok, dtype=torch.long, device=dev)
                pos_b = torch.zeros((bsz, l_max), dtype=torch.long, device=dev)
                valid_k = torch.zeros((bsz, l_max), dtype=torch.bool, device=dev)
                for bi, (p_cpu, pl_i, pad_i) in enumerate(zip(p_list, p_lens, pads)):
                    inp_b[bi, pad_i:] = p_cpu.to(dev)
                    pos_b[bi, pad_i:] = torch.arange(pl_i, device=dev, dtype=torch.long)
                    valid_k[bi, pad_i:] = True

                m_dtype = self.embed_tokens.weight.dtype
                neg_inf = torch.finfo(m_dtype).min if m_dtype.is_floating_point else -1e9
                if has_pad:
                    # 8-aligned additive bias unlocks CUDA mem_efficient_sdp (O(L) VRAM vs O(L^2) bool math_sdp!)
                    pad_k_pre = ((l_max + 7) // 8) * 8
                    q_i = torch.arange(l_max, device=dev).unsqueeze(1)
                    k_i = torch.arange(l_max, device=dev).unsqueeze(0)
                    pm_bool = (((k_i <= q_i).unsqueeze(0) & valid_k.unsqueeze(1)) | (k_i == q_i).unsqueeze(0)).unsqueeze(1)
                    pm_full = torch.full((bsz, 1, l_max, pad_k_pre), neg_inf, dtype=m_dtype, device=dev)
                    pm_full[:, :, :, :l_max] = torch.where(pm_bool, torch.zeros(1, device=dev, dtype=m_dtype), torch.full((1,), neg_inf, device=dev, dtype=m_dtype))
                    prefill_mask: Optional[torch.Tensor] = pm_full[:, :, :, :l_max]
                    pad_k_dec = ((l_max + eff_new + 7) // 8) * 8
                    full_dec_mask: Optional[torch.Tensor] = torch.zeros((bsz, 1, 1, pad_k_dec), dtype=m_dtype, device=dev)
                    for bi, pad_i in enumerate(pads):
                        if pad_i > 0:
                            full_dec_mask[bi, 0, 0, :pad_i] = neg_inf
                else:
                    # Equal lengths -> attn_mask=None hits FlashAttention-2 directly!
                    prefill_mask = None
                    full_dec_mask = None

                ctx_hint = min(int(self.cfg.max_seq_len), l_max + eff_new)
                use_ex_kv = (r_use > 1 and ctx_hint <= 8192)
                cache_b = RecurrentKVCache.empty(self.cfg, exact_r_slots=(r_use if use_ex_kv else 1))

                if use_shell and self.active_mask.any():
                    rvs = [self._extract_prompt_route_and_tokens(p_cpu, prompt_end=int(p_cpu.numel()))[0] for p_cpu in p_list]
                    rv_b = torch.stack(rvs, dim=0).to(dev)
                    rt_b = self._route_native(rv_b, is_training=False)
                    eng_e = self.engram.fetch_embedding(
                        rv_b, rt_b["alpha"], engram_dropout=0.0, training=False,
                        require_seen_gate=True, min_head_matches=max(2, self.cfg.engram_heads // 4),
                    )
                    eng_d = self.engram_to_model(eng_e.to(self.engram_to_model.weight.dtype)).float().unsqueeze(1)
                    pre_rt_b = {"route": rt_b, "alpha": rt_b["alpha"], "engram_delta": eng_d, "route_vec": rv_b}
                else:
                    zero_rt = {
                        "alpha": torch.zeros(bsz, self.cfg.max_branches, device=dev, dtype=torch.float32),
                        "alpha_0": torch.ones(bsz, device=dev, dtype=torch.float32),
                        "ood_margin": torch.full((bsz,), -1.0, device=dev, dtype=torch.float32),
                        "state": "proton_fallback",
                        "weighted_myelin": torch.zeros(bsz, device=dev, dtype=torch.float32),
                    }
                    pre_rt_b = {
                        "route": zero_rt,
                        "alpha": zero_rt["alpha"],
                        "engram_delta": None,
                        "route_vec": torch.zeros(bsz, self.cfg.d_route, device=dev, dtype=torch.float32),
                    }

                base_pos_b = torch.tensor(p_lens, dtype=torch.long, device=dev).unsqueeze(1)
                finished = torch.zeros(bsz, dtype=torch.bool, device=dev)
                gen_lens = torch.zeros(bsz, dtype=torch.long, device=dev)
                gen_cols: List[torch.Tensor] = []
                prev_nt: Optional[torch.Tensor] = None

                for t_st in range(eff_new):
                    if bool(finished.all().item()):
                        break
                    if t_st == 0:
                        lg = self.forward(
                            inp_b, recurrence_steps=r_use, adaptive_halt=False, use_shell=use_shell,
                            kv_cache=cache_b, last_token_only=True, precomputed_route=pre_rt_b,
                            total_context_len=ctx_hint, position_ids=(pos_b if has_pad else None), attn_mask=prefill_mask,
                        )
                    else:
                        assert prev_nt is not None
                        dec_m = None if full_dec_mask is None else full_dec_mask[:, :, :, : l_max + t_st]
                        lg = self.forward(
                            prev_nt.unsqueeze(1), recurrence_steps=r_use, adaptive_halt=False, use_shell=use_shell,
                            kv_cache=cache_b, last_token_only=True, precomputed_route=pre_rt_b,
                            total_context_len=ctx_hint,
                            position_ids=(base_pos_b + (t_st - 1)) if has_pad else None,
                            attn_mask=dec_m,
                        )
                    nt = lg[:, -1, :].float().argmax(dim=-1)
                    if eos_primary >= 0:
                        nt = torch.where(finished, torch.full_like(nt, eos_primary), nt)
                    gen_lens = gen_lens + (~finished).long()
                    gen_cols.append(nt)
                    prev_nt = nt
                    if eos_set:
                        is_e = torch.zeros_like(finished)
                        for e_id in eos_set:
                            is_e = is_e | (nt == e_id)
                        finished = finished | is_e

                gen_mat = torch.stack(gen_cols, dim=1).detach().cpu() if gen_cols else torch.zeros((bsz, 0), dtype=torch.long)
                gl_cpu = gen_lens.detach().cpu().tolist()
                return [(orig_i, torch.cat([p_cpu, gen_mat[bi, : int(gl_cpu[bi])]], dim=0)) for bi, (orig_i, p_cpu) in enumerate(chunk)]

            oom_hit = False
            chunk_out: Optional[List[Tuple[int, torch.Tensor]]] = None
            try:
                chunk_out = _run_greedy_chunk()
            except torch.cuda.OutOfMemoryError:
                oom_hit = True
            if oom_hit or chunk_out is None:
                # Runs strictly OUTSIDE except so inner helper frame + batched KV-cache are 100% freed first!
                gc.collect()
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                for orig_i, p_cpu in chunk:
                    g_i, _ = self.generate_dynamic(
                        p_cpu.to(dev),
                        max_new_tokens=max_new_tokens,
                        recurrence_steps=r_use,
                        adaptive_halt=False,
                        reroute_window=int(p_cpu.numel()),
                        reroute_every=0,
                        temperature=0.0,
                        eos_token_id=eos_token_id,
                        use_shell=use_shell,
                        use_kv_cache=True,
                    )
                    results[orig_i] = g_i.detach().cpu()
            else:
                for orig_i, g_cpu in chunk_out:
                    results[orig_i] = g_cpu

        if was_train:
            self.train()
        return [r if r is not None else p.detach().cpu() for r, p in zip(results, prompts)]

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
                        s: Optional[torch.Tensor] = None
                        for r_idx in range(r_t):
                            u = self._prepare_core_input(e, s, r_idx)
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
                if x_cat.size(0) >= 16:
                    # Cap O(N^2) lattice similarity matrix to <= 2048 evenly-strided rows on huge RLVR orbitals!
                    if x_cat.size(0) > 2048:
                        idx_zr = torch.linspace(0, x_cat.size(0) - 1, steps=2048, device=x_cat.device).round().long()
                        x_cat = x_cat[idx_zr]
                        y_cat = y_cat[idx_zr]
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
    def expand_proton_ffn_width(
        self,
        delta_d_ff: int,
        gate_up_init_scale: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Exact function-preserving zero-init SwiGLU width growth on every Core block (`d_ff -> d_ff + delta_d_ff`).

        Preserves all existing Core FFN weights verbatim, initializes new `gate_proj` / `up_proj` rows
        with matched Kaiming scale (`0.7x` on upcycled pretrained LLMs to match pretrained RMS ~0.016 and
        halve orthogonal parasitic activations while preserving instant step-1 wakeup; `1.0x` from-scratch),
        and initializes new `down_proj` columns to exact `0.0` so initial output delta is `0.000000` (FM-16!).
        """
        delta = int(delta_d_ff)
        if delta <= 0:
            raise ValueError("delta_d_ff must be > 0")
        eff_gu_scale = (
            float(gate_up_init_scale)
            if gate_up_init_scale is not None
            else (0.7 if bool(self.cfg.upcycled_identity_r1) else 1.0)
        )
        if eff_gu_scale <= 0.0:
            raise ValueError(f"gate_up_init_scale must be > 0, got {eff_gu_scale}")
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

            # New rows: damped Kaiming scale -> symmetry-breaking activations so new_down wakes up on step 1
            # with 4x lower orthogonal unanchored noise; new down_proj columns: EXACT ZERO -> 0.000000 delta!
            k_std = eff_gu_scale / math.sqrt(float(d_model))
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
        return {
            "old_d_ff": old_d_ff,
            "new_d_ff": new_d_ff,
            "added_proton_params": added_params,
            "gate_up_init_scale": round(eff_gu_scale, 4),
        }

    @torch.no_grad()
    def capture_anchor_teachers(
        self,
        base_anchor_chunks: Sequence[torch.Tensor] = (),
        chatml_anchor_seqs: Sequence[Tuple[torch.Tensor, int]] = (),
        r_teacher: int = 2,
        temperature: float = 1.5,
    ) -> Dict[str, Any]:
        """Snapshot Gen-0 reference teachers ONCE for FineWeb prose & assistant-only ChatML anchors.

        Passing the returned dict into `promote_shells_to_proton(..., ref_teachers=...)` anchors EVERY
        generation `Gen-1..Gen-N` directly to untouched Gen-0, eliminating cumulative telephone-game drift!
        """
        self.eval()
        dev = self.embed_tokens.weight.device
        r_t = int(r_teacher)
        v_size = int(self.cfg.vocab_size)
        kl_topk = v_size if v_size <= 128 else 128

        def _pack(logits_2d: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
            p_full = F.softmax(logits_2d.float() / float(temperature), dim=-1)
            if kl_topk >= v_size:
                return p_full.detach().cpu(), None, None
            top_p, top_idx = torch.topk(p_full, k=kl_topk, dim=-1)
            p_tail = p_full.scatter(-1, top_idx, 0.0).sum(dim=-1, keepdim=True).clamp(min=1e-12)
            return top_p.detach().cpu(), top_idx.detach().cpu(), p_tail.detach().cpu()

        base_rt, base_r1 = [], []
        nll_rt, nll_r1 = 0.0, 0.0
        b_chunks = [ch.to(dev) for ch in base_anchor_chunks if 2 <= int(ch.numel()) <= self.cfg.max_seq_len]
        for ch in b_chunks:
            x = ch.unsqueeze(0)
            lg = self.forward(x, recurrence_steps=r_t, adaptive_halt=False, use_shell=False)
            nll_rt += float(F.cross_entropy(lg[:, :-1, :].reshape(-1, lg.size(-1)).float(), x[:, 1:].reshape(-1)).item())
            base_rt.append((x.cpu(), *_pack(lg[0, :-1, :])))
            if r_t > 1:
                lg1 = self.forward(x, recurrence_steps=1, adaptive_halt=False, use_shell=False)
                nll_r1 += float(F.cross_entropy(lg1[:, :-1, :].reshape(-1, lg1.size(-1)).float(), x[:, 1:].reshape(-1)).item())
                base_r1.append((x.cpu(), *_pack(lg1[0, :-1, :])))

        cm_rt, cm_r1 = [], []
        cm_nll_rt, cm_nll_r1 = 0.0, 0.0
        c_seqs = [(ids.to(dev), int(pl)) for ids, pl in chatml_anchor_seqs if 1 <= int(pl) < int(ids.numel()) <= self.cfg.max_seq_len]
        for ids_a, pl_a in c_seqs:
            xa = ids_a.unsqueeze(0)
            lg = self.forward(xa, recurrence_steps=r_t, adaptive_halt=False, use_shell=False, logit_start=pl_a - 1)
            cm_nll_rt += float(F.cross_entropy(lg[0, :-1, :].float(), xa[0, pl_a:]).item())
            cm_rt.append((xa.cpu(), pl_a, *_pack(lg[0, :-1, :])))
            if r_t > 1:
                lg1 = self.forward(xa, recurrence_steps=1, adaptive_halt=False, use_shell=False, logit_start=pl_a - 1)
                cm_nll_r1 += float(F.cross_entropy(lg1[0, :-1, :].float(), xa[0, pl_a:]).item())
                cm_r1.append((xa.cpu(), pl_a, *_pack(lg1[0, :-1, :])))

        return {
            "r_teacher": r_t,
            "temperature": float(temperature),
            "base_rt": base_rt,
            "base_r1": base_r1,
            "base_ppl_pre": math.exp(min(nll_rt / max(1, len(b_chunks)), 15.0)) if b_chunks else 0.0,
            "base_ppl_pre_r1": math.exp(min(nll_r1 / max(1, len(b_chunks)), 15.0)) if (b_chunks and r_t > 1) else 0.0,
            "chatml_rt": cm_rt,
            "chatml_r1": cm_r1,
            "chatml_nll_pre": (cm_nll_rt / float(len(c_seqs))) if c_seqs else 0.0,
            "chatml_nll_pre_r1": (cm_nll_r1 / float(len(c_seqs))) if (c_seqs and r_t > 1) else 0.0,
        }

    def promote_shells_to_proton(
        self,
        orbital_ids: Optional[Sequence[int]] = None,
        base_anchor_chunks: Sequence[torch.Tensor] = (),
        chatml_anchor_seqs: Sequence[Tuple[torch.Tensor, int]] = (),
        ref_teachers: Optional[Dict[str, Any]] = None,
        neutral_cal_ids: Optional[Sequence[torch.Tensor]] = None,
        r_teacher: Optional[int] = None,
        steps: Union[int, str] = 80,
        lr: float = 1.5e-4,
        temperature: float = 1.5,
        base_kl_weight: float = 1.0,
        chatml_kl_weight: float = 2.0,
        skill_ce_weight: float = 1.0,
        skill_kl_weight: float = 0.5,
        max_ppl_drift: Optional[float] = 2.0,
        max_ppl_rel_drift: Optional[float] = None,
        max_chatml_nll_drift: float = 0.30,
        min_skill_acc: float = 0.85,
        min_coreset_acc: float = 0.85,
        fixed_cap_min_acc: Optional[float] = None,
        max_fixed_mlp_stable_rank: Optional[float] = None,
        max_fixed_mlp_rel_disp: Optional[float] = None,
        max_fixed_unanchored_kl: Optional[float] = None,
        coreset_per_orbital: Union[int, str] = 8,
        max_eps_per_orbital: Optional[int] = None,
        allow_capacity_growth: bool = True,
        growth_delta_d_ff: int = 256,
        growth_schedule: Optional[Sequence[int]] = None,
        always_expand_on_promote: bool = False,
        max_core_d_ff: Optional[int] = None,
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

        # Retain ALL recorded episodes per orbital when max_eps_per_orbital is None (up to episodic_buffer cap);
        # orbital-balanced sampling below ensures small 4-fact orbitals are NEVER starved by large RLVR orbitals!
        eff_max_eps = max(1, int(max_eps_per_orbital)) if max_eps_per_orbital is not None else None
        promoted_eps: List[Tuple[torch.Tensor, int, int]] = []
        for oid_t in targets:
            oid_list = [
                (ids.to(dev), int(pl), int(bid))
                for ids, pl, bid in self.episodic_buffer
                if int(bid) == int(oid_t) and 1 <= int(pl) < int(ids.numel()) <= self.cfg.max_seq_len
            ]
            promoted_eps.extend(oid_list[-eff_max_eps:] if eff_max_eps is not None else oid_list)
        if not promoted_eps:
            return {"promoted": False, "reason": "no_episodes_for_orbitals", "generation": int(self.generation.item())}

        base_chunks = [ch.to(dev) for ch in base_anchor_chunks if 2 <= int(ch.numel()) <= self.cfg.max_seq_len]
        # Exclude any prior coreset entries whose prompt prefix is being explicitly REVISED in this promotion!
        promoted_prefixes = {tuple(ids[:pl].detach().cpu().tolist()) for ids, pl, _ in promoted_eps}
        coreset_eps = []
        for _cs_raw in self.promoted_coreset:
            _ids_c, _pl_c = _cs_raw[0], int(_cs_raw[1])
            _gid_c = str(_cs_raw[2]) if len(_cs_raw) >= 3 else "legacy"
            if 1 <= _pl_c < int(_ids_c.numel()) <= self.cfg.max_seq_len:
                _pk_c = tuple(_ids_c[:_pl_c].detach().cpu().tolist())
                if _pk_c not in promoted_prefixes:
                    coreset_eps.append((_ids_c.to(dev), _pl_c, _pk_c in self._coreset_raw_prefixes, _gid_c))

        # 1. Precompute ALL frozen teacher distributions BEFORE touching any Proton weight!
        # Exact Residual-Tail Top-K KL (KL(teacher||teacher) == 0.000000; ~400x less VRAM at V=50K-152K!)
        v_size = int(self.cfg.vocab_size)
        kl_topk = v_size if v_size <= 128 else 128

        def _pack_teacher(
            logits_2d: torch.Tensor,
            temp_val: float = float(temperature),
        ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
            """Returns `(top_probs_cpu, topk_idx_cpu, tail_prob_cpu)` with cancellation-free exact tail mass."""
            scaled = logits_2d.float() / float(temp_val)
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
            temp_val: float = float(temperature),
        ) -> torch.Tensor:
            # Chunk along T (<= 128 tokens) so V=151,936 peak VRAM is hard-capped at <= 0.31 GiB for ANY seq_len!
            n_tok = int(student_2d.size(0))
            if idx_cpu is None or tail_cpu is None:
                log_q_full = F.log_softmax(student_2d.float() / float(temp_val), dim=-1)
                return F.kl_div(log_q_full, p_cpu.to(dev), reduction="batchmean") * (float(temp_val) ** 2)
            kl_sum = student_2d.new_zeros((), dtype=torch.float32)
            chunk = 128
            for c0 in range(0, n_tok, chunk):
                c1 = min(n_tok, c0 + chunk)
                log_q_c = F.log_softmax(student_2d[c0:c1].float() / float(temp_val), dim=-1)
                idx_c = idx_cpu[c0:c1].to(dev)
                p_c = p_cpu[c0:c1].to(dev)
                tail_c = tail_cpu[c0:c1].to(dev)
                log_q_top = log_q_c.gather(-1, idx_c)
                t_mask = torch.ones_like(log_q_c, dtype=torch.bool).scatter_(-1, idx_c, False)
                log_q_tail = torch.logsumexp(log_q_c.masked_fill(~t_mask, float("-inf")), dim=-1, keepdim=True)
                kl_top = (p_c * (torch.log(p_c.clamp(min=1e-12)) - log_q_top)).sum(dim=-1)
                kl_tail = (tail_c * (torch.log(tail_c) - log_q_tail)).sum(dim=-1)
                kl_sum = kl_sum + (kl_top + kl_tail).sum()
            return (kl_sum / float(max(1, n_tok))) * (float(temp_val) ** 2)

        self.eval()
        # Use immutable Gen-0 reference teachers when provided (zero cumulative telephone-game drift!),
        # else capture fresh teachers from current Gen-g Proton.
        if (
            ref_teachers is not None
            and int(ref_teachers.get("r_teacher", -1)) == r_t
            and abs(float(ref_teachers.get("temperature", -1.0)) - float(temperature)) < 1e-6
        ):
            teacher_base_probs = [(x.to(dev), p, idx, tl) for x, p, idx, tl in ref_teachers.get("base_rt", [])]
            teacher_base_probs_r1 = [(x.to(dev), p, idx, tl) for x, p, idx, tl in ref_teachers.get("base_r1", [])]
            teacher_chatml = [(x.to(dev), pl, p, idx, tl) for x, pl, p, idx, tl in ref_teachers.get("chatml_rt", [])]
            teacher_chatml_r1 = [(x.to(dev), pl, p, idx, tl) for x, pl, p, idx, tl in ref_teachers.get("chatml_r1", [])]
            base_chunks = [x[0] for x, _, _, _ in teacher_base_probs]
            chatml_seqs = [(x[0], pl) for x, pl, _, _, _ in teacher_chatml]
            base_ppl_pre = float(ref_teachers.get("base_ppl_pre", 0.0))
            base_ppl_pre_r1 = float(ref_teachers.get("base_ppl_pre_r1", base_ppl_pre)) if r_t > 1 else base_ppl_pre
            chatml_nll_pre = float(ref_teachers.get("chatml_nll_pre", 0.0))
            chatml_nll_pre_r1 = float(ref_teachers.get("chatml_nll_pre_r1", chatml_nll_pre)) if r_t > 1 else chatml_nll_pre
        else:
            snap_t = self.capture_anchor_teachers(
                base_anchor_chunks=base_anchor_chunks,
                chatml_anchor_seqs=chatml_anchor_seqs,
                r_teacher=r_t,
                temperature=temperature,
            )
            teacher_base_probs = [(x.to(dev), p, idx, tl) for x, p, idx, tl in snap_t["base_rt"]]
            teacher_base_probs_r1 = [(x.to(dev), p, idx, tl) for x, p, idx, tl in snap_t["base_r1"]]
            teacher_chatml = [(x.to(dev), pl, p, idx, tl) for x, pl, p, idx, tl in snap_t["chatml_rt"]]
            teacher_chatml_r1 = [(x.to(dev), pl, p, idx, tl) for x, pl, p, idx, tl in snap_t["chatml_r1"]]
            base_chunks = [x[0] for x, _, _, _ in teacher_base_probs]
            chatml_seqs = [(x[0], pl) for x, pl, _, _, _ in teacher_chatml]
            base_ppl_pre = float(snap_t["base_ppl_pre"])
            base_ppl_pre_r1 = float(snap_t["base_ppl_pre_r1"]) if r_t > 1 else base_ppl_pre
            chatml_nll_pre = float(snap_t["chatml_nll_pre"])
            chatml_nll_pre_r1 = float(snap_t["chatml_nll_pre_r1"]) if r_t > 1 else chatml_nll_pre

        teacher_coreset: List[Tuple[torch.Tensor, int, bool, str, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]] = []
        with torch.no_grad():
            for cs_item in coreset_eps:
                ids_c, pl_c = cs_item[0], int(cs_item[1])
                is_raw_c = bool(cs_item[2]) if len(cs_item) >= 3 else False
                gid_c = str(cs_item[3]) if len(cs_item) >= 4 else "legacy"
                xc = ids_c.unsqueeze(0)
                lg = self.forward(xc, recurrence_steps=r_t, adaptive_halt=False, use_shell=False, logit_start=pl_c - 1)
                p_c, idx_c, tail_c = _pack_teacher(lg[0, :-1, :])
                teacher_coreset.append((xc, pl_c, is_raw_c, gid_c, p_c, idx_c, tail_c))

        teacher_skills: List[Tuple[torch.Tensor, int, int, bool, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]] = []
        with torch.no_grad():
            for ids_s, pl_s, oid_s in promoted_eps:
                xs = ids_s.unsqueeze(0)
                use_r1 = bool(self.orbital_reflex_only[oid_s].item())
                is_raw_s = bool(self.orbital_is_raw_doc[oid_s].item())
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
                    logit_start=pl_s - 1,
                )
                y_gt = xs[0, pl_s:]
                n_gt = int(y_gt.numel())
                ans_lg_t = lg[0, :-1]
                if n_gt <= 16:
                    t_ok = bool((ans_lg_t.argmax(dim=-1) == y_gt).all().item())
                elif is_raw_s and n_gt >= 96:
                    k_t = min(5, int(ans_lg_t.size(-1)))
                    t_ok = float((ans_lg_t.topk(k_t, dim=-1).indices == y_gt.unsqueeze(-1)).any(dim=-1).float().mean().item()) >= 0.85
                else:
                    t_ok = float((ans_lg_t.argmax(dim=-1) == y_gt).float().mean().item()) >= 0.85
                if (not t_ok) and (not use_r1) and bool(self.orbital_reflex_valid[oid_s].item()):
                    lg_ref = self.forward(
                        xs,
                        recurrence_steps=1,
                        adaptive_halt=False,
                        prompt_end=pl_s,
                        forced_orbital=oid_s,
                        use_shell=True,
                        engram_dropout_override=0.0,
                        use_reflex_override=True,
                        logit_start=pl_s - 1,
                    )
                    ans_lg_r = lg_ref[0, :-1]
                    if n_gt <= 16:
                        ref_ok = bool((ans_lg_r.argmax(dim=-1) == y_gt).all().item())
                    elif is_raw_s and n_gt >= 96:
                        k_r = min(5, int(ans_lg_r.size(-1)))
                        ref_ok = float((ans_lg_r.topk(k_r, dim=-1).indices == y_gt.unsqueeze(-1)).any(dim=-1).float().mean().item()) >= 0.85
                    else:
                        ref_ok = float((ans_lg_r.argmax(dim=-1) == y_gt).float().mean().item()) >= 0.85
                    if ref_ok:
                        lg = lg_ref
                        t_ok = True
                if t_ok:
                    p_s, idx_s, tail_s = _pack_teacher(lg[0, :-1, :])
                else:
                    # Unconverged shell teacher on this episode -> skip contradictory KL, supervise via pure ground-truth CE!
                    p_s, idx_s, tail_s = None, None, None
                teacher_skills.append((xs, pl_s, oid_s, is_raw_s, p_s, idx_s, tail_s))

        # Helper to snapshot/restore Core + Coda + final_norm + core_in_norm + input_adapter ONLY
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
        def _eval_pure_proton(eval_cap: Optional[int] = None) -> Tuple[float, float, float, float, float, float]:
            self.eval()
            ppl_post = 0.0
            ppl_post_r1 = 0.0
            if base_chunks:
                nll_sum = 0.0
                nll_sum_r1 = 0.0
                for ch in base_chunks:
                    x = ch.unsqueeze(0)
                    lg = self.forward(x, recurrence_steps=r_t, adaptive_halt=False, use_shell=False)
                    nll_sum += float(F.cross_entropy(lg[:, :-1, :].reshape(-1, lg.size(-1)).float(), x[:, 1:].reshape(-1)).item())
                    if r_t > 1:
                        lg1 = self.forward(x, recurrence_steps=1, adaptive_halt=False, use_shell=False)
                        nll_sum_r1 += float(F.cross_entropy(lg1[:, :-1, :].reshape(-1, lg1.size(-1)).float(), x[:, 1:].reshape(-1)).item())
                ppl_post = math.exp(min(nll_sum / len(base_chunks), 15.0))
                ppl_post_r1 = math.exp(min(nll_sum_r1 / len(base_chunks), 15.0)) if r_t > 1 else ppl_post
            cm_nll_post = 0.0
            cm_nll_post_r1 = 0.0
            if chatml_seqs:
                cs_rt, cs_r1 = 0.0, 0.0
                for ids_a, pl_a in chatml_seqs:
                    xa = ids_a.unsqueeze(0)
                    lg = self.forward(xa, recurrence_steps=r_t, adaptive_halt=False, use_shell=False, logit_start=pl_a - 1)
                    cs_rt += float(F.cross_entropy(lg[0, :-1, :].float(), xa[0, pl_a:]).item())
                    if r_t > 1:
                        lg1 = self.forward(xa, recurrence_steps=1, adaptive_halt=False, use_shell=False, logit_start=pl_a - 1)
                        cs_r1 += float(F.cross_entropy(lg1[0, :-1, :].float(), xa[0, pl_a:]).item())
                cm_nll_post = cs_rt / float(len(chatml_seqs))
                cm_nll_post_r1 = (cs_r1 / float(len(chatml_seqs))) if r_t > 1 else cm_nll_post
            # Orbital-stratified evaluation: EVERY small orbital (e.g. LiveRevision, Wave-1, ToolDoc) is evaluated 100%
            # in full (including tail indices), and gating on min(micro, macro) prevents large >16-tok RLVR orbitals
            # from masking 0% accuracy on short exact-match orbitals!
            eval_orb_buckets: Dict[int, List[int]] = {}
            for idx_sk, sk_it in enumerate(teacher_skills):
                eval_orb_buckets.setdefault(int(sk_it[2]), []).append(idx_sk)
            n_e_orbs = max(1, len(eval_orb_buckets))
            per_orb_cap = max(4, int(eval_cap) // n_e_orbs) if eval_cap is not None else None
            total_s_hits, total_s_cnt = 0.0, 0
            orb_accs: List[float] = []
            for _oid_e, idxs_e in eval_orb_buckets.items():
                if per_orb_cap is not None and len(idxs_e) > per_orb_cap:
                    sel_e = [idxs_e[round(i * (len(idxs_e) - 1) / float(per_orb_cap - 1))] for i in range(per_orb_cap)]
                else:
                    sel_e = idxs_e
                o_hits = 0.0
                for idx_i in sel_e:
                    xs, pl_s, _oid, is_raw_s, _ps, _is, _ts = teacher_skills[idx_i]
                    lg = self.forward(xs, recurrence_steps=r_t, adaptive_halt=False, use_shell=False, logit_start=pl_s - 1)
                    ans_lg = lg[0, :-1]
                    y_s = xs[0, pl_s:]
                    n_y = int(y_s.numel())
                    if n_y <= 16:
                        # Strict exact match for short QA/DSL (<=16 tok)
                        o_hits += float((ans_lg.argmax(dim=-1) == y_s).all().item())
                    elif is_raw_s and n_y >= 96:
                        # Explicitly-tagged long raw textbooks: top-5 absorption (never weakens ChatML/Code/Math RLVR!)
                        k_top = min(5, int(ans_lg.size(-1)))
                        top_idx = ans_lg.topk(k_top, dim=-1).indices
                        o_hits += float((top_idx == y_s.unsqueeze(-1)).any(dim=-1).float().mean().item())
                    else:
                        # Verified RLVR/code/CoT/short docs: strict top-1 token accuracy
                        o_hits += float((ans_lg.argmax(dim=-1) == y_s).float().mean().item())
                orb_accs.append(o_hits / float(max(1, len(sel_e))))
                total_s_hits += o_hits
                total_s_cnt += len(sel_e)
            micro_skill_acc = total_s_hits / float(max(1, total_s_cnt))
            macro_skill_acc = (sum(orb_accs) / float(len(orb_accs))) if orb_accs else 1.0
            skill_acc = min(micro_skill_acc, macro_skill_acc)

            # Group-stratified coreset evaluation: every prior generation/orbital group is represented and gated on min(micro, macro)!
            if teacher_coreset:
                cs_eval_buckets: Dict[str, List[int]] = {}
                for _ci_e, _cs_it in enumerate(teacher_coreset):
                    cs_eval_buckets.setdefault(str(_cs_it[3]), []).append(_ci_e)
                n_cs_grps = max(1, len(cs_eval_buckets))
                min_per_grp = 3 if (eval_cap is not None and int(eval_cap) >= 128) else 2
                per_grp_cap = max(min_per_grp, int(eval_cap) // n_cs_grps) if eval_cap is not None else None
                tot_c_hits, tot_c_cnt = 0.0, 0
                cs_grp_accs: List[float] = []
                for _gid_e, _idxs_g in cs_eval_buckets.items():
                    if per_grp_cap is not None and len(_idxs_g) > per_grp_cap:
                        _sel_g = [_idxs_g[round(i * (len(_idxs_g) - 1) / float(per_grp_cap - 1))] for i in range(per_grp_cap)]
                    else:
                        _sel_g = _idxs_g
                    g_hits = 0.0
                    for _ci_s in _sel_g:
                        xc, pl_c, is_raw_c, _gc, _pc, _ic, _tc = teacher_coreset[_ci_s]
                        lg = self.forward(xc, recurrence_steps=r_t, adaptive_halt=False, use_shell=False, logit_start=pl_c - 1)
                        ans_lg_c = lg[0, :-1]
                        y_c = xc[0, pl_c:]
                        n_yc = int(y_c.numel())
                        if n_yc <= 16:
                            g_hits += float((ans_lg_c.argmax(dim=-1) == y_c).all().item())
                        elif is_raw_c and n_yc >= 96:
                            k_top_c = min(5, int(ans_lg_c.size(-1)))
                            top_idx_c = ans_lg_c.topk(k_top_c, dim=-1).indices
                            g_hits += float((top_idx_c == y_c.unsqueeze(-1)).any(dim=-1).float().mean().item())
                        else:
                            g_hits += float((ans_lg_c.argmax(dim=-1) == y_c).float().mean().item())
                    cs_grp_accs.append(g_hits / float(max(1, len(_sel_g))))
                    tot_c_hits += g_hits
                    tot_c_cnt += len(_sel_g)
                micro_cs_acc = tot_c_hits / float(max(1, tot_c_cnt))
                macro_cs_acc = (sum(cs_grp_accs) / float(len(cs_grp_accs))) if cs_grp_accs else 1.0
                coreset_acc = min(micro_cs_acc, macro_cs_acc)
            else:
                coreset_acc = 1.0
            return ppl_post, ppl_post_r1, cm_nll_post, cm_nll_post_r1, skill_acc, coreset_acc

        # Capture pre-promotion Core+Coda snapshot, base-FFN Frobenius norm, & out-of-sample unanchored KL probes
        # BEFORE defining/running _run_dual_kl_pass (strictly 0% overlap with trained anchors/skills/coreset!).
        snap_pre = _snapshot_core_coda()
        orig_dff_base = int(snap_pre["core_d_ff"])
        pre_mlp_norm = math.sqrt(
            sum(
                float(snap_pre["core"][f"{b_i}.mlp.{p_n}.weight"].float().pow(2).sum().item())
                for b_i in range(len(self.core))
                for p_n in ("gate_proj", "up_proj", "down_proj")
            )
        )

        @torch.no_grad()
        def _calc_base_mlp_rel_disp() -> float:
            """Scale-invariant relative Frobenius displacement of pre-existing Core FFN slice `[:orig_dff_base]`."""
            if pre_mlp_norm <= 1e-12:
                return 0.0
            diff_sq = 0.0
            for b_i, blk in enumerate(self.core):
                g_pre = snap_pre["core"][f"{b_i}.mlp.gate_proj.weight"].to(device=dev, dtype=torch.float32)
                u_pre = snap_pre["core"][f"{b_i}.mlp.up_proj.weight"].to(device=dev, dtype=torch.float32)
                d_pre = snap_pre["core"][f"{b_i}.mlp.down_proj.weight"].to(device=dev, dtype=torch.float32)
                diff_sq += float((blk.mlp.gate_proj.weight[:orig_dff_base].float() - g_pre).pow(2).sum().item())
                diff_sq += float((blk.mlp.up_proj.weight[:orig_dff_base].float() - u_pre).pow(2).sum().item())
                diff_sq += float((blk.mlp.down_proj.weight[:, :orig_dff_base].float() - d_pre).pow(2).sum().item())
            return math.sqrt(diff_sq) / pre_mlp_norm

        @torch.no_grad()
        def _calc_base_mlp_stable_rank(power_iters: int = 8) -> float:
            """Scale- & LR-invariant effective subspace rank `||dW||_F^2 / ||dW||_2^2` on `[:orig_dff_base]`.

            Filters out sub-0.25% relative Frobenius moves per matrix so sparse bf16 1-ULP quantization
            rounding dust on tiny/surgical updates can never masquerade as a full-rank overwrite (H-2).
            """
            r_vals: List[float] = []
            gen_dev = dev if dev.type in ("cpu", "cuda") else torch.device("cpu")
            gen_p = torch.Generator(device=gen_dev)
            for b_i, blk in enumerate(self.core):
                pre_cur_pairs = (
                    (
                        snap_pre["core"][f"{b_i}.mlp.gate_proj.weight"].to(device=dev, dtype=torch.float32),
                        blk.mlp.gate_proj.weight[:orig_dff_base].float(),
                    ),
                    (
                        snap_pre["core"][f"{b_i}.mlp.up_proj.weight"].to(device=dev, dtype=torch.float32),
                        blk.mlp.up_proj.weight[:orig_dff_base].float(),
                    ),
                    (
                        snap_pre["core"][f"{b_i}.mlp.down_proj.weight"].to(device=dev, dtype=torch.float32),
                        blk.mlp.down_proj.weight[:, :orig_dff_base].float(),
                    ),
                )
                for p_idx, (w_pre_t, w_cur_t) in enumerate(pre_cur_pairs):
                    dw = w_cur_t - w_pre_t
                    w_norm_sq = float(w_pre_t.pow(2).sum().item())
                    f_sq = float(dw.pow(2).sum().item())
                    if f_sq <= max(1e-20, (2.5e-3 ** 2) * w_norm_sq):
                        continue
                    gen_p.manual_seed(12345 + b_i * 7 + p_idx)
                    u_v = torch.randn(dw.size(1), dtype=torch.float32, device=gen_dev, generator=gen_p).to(dev)
                    u_v = u_v / u_v.norm().clamp(min=1e-12)
                    for _ in range(power_iters):
                        v_v = dw @ u_v
                        v_v = v_v / v_v.norm().clamp(min=1e-12)
                        u_v = dw.t() @ v_v
                        u_v = u_v / u_v.norm().clamp(min=1e-12)
                    spec_n = float((dw @ u_v).norm().item())
                    if spec_n > 1e-12:
                        r_vals.append(f_sq / (spec_n * spec_n))
            return (sum(r_vals) / float(len(r_vals))) if r_vals else 0.0

        teacher_unanchored_rt: List[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]] = []
        teacher_unanchored_r1: List[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]] = []
        if neutral_cal_ids:
            probe_cap_len = min(192, int(self.cfg.max_seq_len))
            def _probe_sig(seq_t: torch.Tensor) -> Tuple[int, Tuple[int, ...], Tuple[int, ...]]:
                s_c = seq_t[:probe_cap_len].detach().cpu()
                return (int(s_c.numel()), tuple(s_c[:24].tolist()), tuple(s_c[-24:].tolist()))
            trained_sigs = (
                {_probe_sig(ch) for ch in base_chunks}
                | {_probe_sig(ids_a) for ids_a, _ in chatml_seqs}
                | {_probe_sig(ids_s) for ids_s, _, _ in promoted_eps}
                | {_probe_sig(cs_it[0]) for cs_it in coreset_eps}
            )
            cand_probes: List[torch.Tensor] = []
            seen_sigs: set = set()
            for p_raw in neutral_cal_ids:
                if not isinstance(p_raw, torch.Tensor) or int(p_raw.numel()) < 4:
                    continue
                p_trim = p_raw[:probe_cap_len].detach().cpu()
                sig_p = _probe_sig(p_trim)
                if sig_p in trained_sigs or sig_p in seen_sigs:
                    continue
                seen_sigs.add(sig_p)
                cand_probes.append(p_trim)
            if len(cand_probes) > 24:
                cand_probes = [cand_probes[round(i * (len(cand_probes) - 1) / 23.0)] for i in range(24)]
            with torch.no_grad():
                self.eval()
                for p_seq in cand_probes:
                    xp = p_seq.to(dev).unsqueeze(0)
                    lg_p = self.forward(xp, recurrence_steps=r_t, adaptive_halt=False, use_shell=False)
                    teacher_unanchored_rt.append((xp, *_pack_teacher(lg_p[0, :-1, :], temp_val=1.0)))
                    if r_t > 1:
                        lg_p1 = self.forward(xp, recurrence_steps=1, adaptive_halt=False, use_shell=False)
                        teacher_unanchored_r1.append((xp, *_pack_teacher(lg_p1[0, :-1, :], temp_val=1.0)))
        has_unanchored_probes = bool(teacher_unanchored_rt)

        @torch.no_grad()
        def _calc_unanchored_probe_kl() -> float:
            """Out-of-sample token KL (T=1.0, nats/tok) against Gen-g Proton on untrained `neutral_cal_ids` probes."""
            if not teacher_unanchored_rt:
                return 0.0
            self.eval()
            kl_rt_sum = 0.0
            for xp, pp, idxp, tlp in teacher_unanchored_rt:
                lg_p = self.forward(xp, recurrence_steps=r_t, adaptive_halt=False, use_shell=False)
                kl_rt_sum += float(_kl_against_packed(lg_p[0, :-1, :], pp, idxp, tlp, temp_val=1.0).item())
            kl_rt_avg = kl_rt_sum / float(len(teacher_unanchored_rt))
            if r_t > 1 and teacher_unanchored_r1:
                kl_r1_sum = 0.0
                for xp1, pp1, idxp1, tlp1 in teacher_unanchored_r1:
                    lg_p1 = self.forward(xp1, recurrence_steps=1, adaptive_halt=False, use_shell=False)
                    kl_r1_sum += float(_kl_against_packed(lg_p1[0, :-1, :], pp1, idxp1, tlp1, temp_val=1.0).item())
                kl_r1_avg = kl_r1_sum / float(len(teacher_unanchored_r1))
                return max(kl_rt_avg, kl_r1_avg)
            return kl_rt_avg

        def _run_dual_kl_pass(
            run_steps: int,
            run_lr: float,
            run_seed: int,
            expanded_old_dff: Optional[int] = None,
            es_min_skill: Optional[float] = None,
            es_min_coreset: Optional[float] = None,
            track_best_out: Optional[Dict[str, Any]] = None,
            es_extra_ok_fn: Optional[Callable[..., bool]] = None,
            track_extra_ok_fn: Optional[Callable[..., bool]] = None,
        ) -> Tuple[float, float, float, float, float, float]:
            eff_es_skill = float(min_skill_acc if es_min_skill is None else es_min_skill)
            eff_es_coreset = float(min_coreset_acc if es_min_coreset is None else es_min_coreset)
            # Freeze EVERYTHING first, then unfreeze ONLY Core + Coda (Immutable Anchor Invariant FM-14!)
            # On upcycled LLMs, also freeze Core & Coda Attention (`attn` + `norm1`) so short-context Dual-KL
            # AdamW updates cause EXACT 0.000000 drift on 128K Dynamic YaRN retrieval heads!
            is_upcycled = bool(self.cfg.upcycled_identity_r1)
            for p in self.parameters():
                p.requires_grad_(False)
            core_mlp_params: List[nn.Parameter] = []
            recur_ctrl_params: List[nn.Parameter] = []
            core_attn_params: List[nn.Parameter] = []
            coda_params: List[nn.Parameter] = []
            for blk in self.core:
                for p in blk.mlp.parameters():
                    p.requires_grad_(True)
                    core_mlp_params.append(p)
                core_other_mods = (
                    (blk.norm2,)
                    if is_upcycled
                    else (blk.norm1, blk.attn, blk.norm2)
                )
                for mod_c in core_other_mods:
                    for p in mod_c.parameters():
                        p.requires_grad_(True)
                        core_attn_params.append(p)
            for blk in self.coda:
                coda_blk_mods = (
                    (blk.norm2, blk.mlp)
                    if is_upcycled
                    else (blk.norm1, blk.attn, blk.norm2, blk.mlp)
                )
                for mod_cd in coda_blk_mods:
                    for p in mod_cd.parameters():
                        p.requires_grad_(True)
                        coda_params.append(p)
            for p in self.final_norm.parameters():
                p.requires_grad_(True)
                coda_params.append(p)
            for mod in (self.core_in_norm, self.input_adapter):
                for p in mod.parameters():
                    p.requires_grad_(True)
                    recur_ctrl_params.append(p)
            train_params = core_mlp_params + core_attn_params + coda_params + recur_ctrl_params

            # Maintain fp32 master weights whenever model params are bf16/fp16 so low-LR AdamW (1e-5..4e-5)
            # NEVER underflows to 0 inside bf16's 7-bit mantissa!
            use_fp32_master = any(p.dtype in (torch.bfloat16, torch.float16) for p in train_params)
            param_to_master: Dict[int, nn.Parameter] = {}
            master_pairs: List[Tuple[nn.Parameter, nn.Parameter]] = []

            def _map_group(ps: List[nn.Parameter]) -> List[nn.Parameter]:
                if not use_fp32_master:
                    return ps
                out_m: List[nn.Parameter] = []
                for p_orig in ps:
                    m_p = nn.Parameter(p_orig.detach().float().clone(), requires_grad=True)
                    param_to_master[id(p_orig)] = m_p
                    master_pairs.append((p_orig, m_p))
                    out_m.append(m_p)
                return out_m

            opt_core_mlp = _map_group(core_mlp_params)
            opt_core_attn = _map_group(core_attn_params)
            opt_coda = _map_group(coda_params)
            opt_recur = _map_group(recur_ctrl_params)
            opt_all_params = opt_core_mlp + opt_core_attn + opt_coda + opt_recur

            # Freeze Core/Coda Attention & norm1 on upcycled LLMs (0.000000 drift on 128K YaRN Long-Context heads!),
            # shield Coda FFN/norm2/final_norm & Core norm2 at 0.025x-0.03x, and NEVER decay pretrained weights toward zero!
            coda_mult = 0.03 if is_upcycled else (0.30 if expanded_old_dff is not None else 1.0)
            if expanded_old_dff is not None:
                if is_upcycled:
                    # Fresh zero-init FFN slice starts at 0.000000 (needs 6x fine-tuning LR = 1.2e-4 on 1.7B to reach
                    # functional neuron scale in ~250 steps, capped safely for high-LR toy tests), while prior FFN
                    # slice is shielded at 0.25x run_lr (24x plasticity split!).
                    eff_new_lr = min(run_lr * 6.0, max(run_lr * 3.0, 4.5e-3))
                    exp_mlp = eff_new_lr / max(run_lr, 1e-12)
                else:
                    exp_mlp = 2.0
                exp_attn = 0.03 if is_upcycled else 0.30
                exp_coda = 0.03 if is_upcycled else min(0.30, coda_mult)
                exp_recur = 0.08 if is_upcycled else 0.15
                param_groups = [
                    {"params": opt_core_mlp, "lr": run_lr * exp_mlp, "lr_mult": exp_mlp},
                    {"params": opt_core_attn, "lr": run_lr * exp_attn, "lr_mult": exp_attn},
                    {"params": opt_coda, "lr": run_lr * exp_coda, "lr_mult": exp_coda},
                    {"params": opt_recur, "lr": run_lr * exp_recur, "lr_mult": exp_recur},
                ]
            else:
                fix_attn = 0.025 if is_upcycled else 1.0
                fix_recur = 0.15 if is_upcycled else 0.25
                param_groups = [
                    {"params": opt_core_mlp, "lr": run_lr, "lr_mult": 1.0},
                    {"params": opt_core_attn, "lr": run_lr * fix_attn, "lr_mult": fix_attn},
                    {"params": opt_coda, "lr": run_lr * coda_mult, "lr_mult": coda_mult},
                    {"params": opt_recur, "lr": run_lr * fix_recur, "lr_mult": fix_recur},
                ]
            base_wd = 0.0 if is_upcycled else 1e-3
            opt = torch.optim.AdamW(param_groups, weight_decay=base_wd)
            rng = random.Random(run_seed)
            # Group skill episodes by orbital for orbital-balanced sampling (small 4-fact orbitals NEVER starved
            # by 250-episode RLVR orbitals, while ALL 250 episodes are retained and visited!)
            orb_buckets: Dict[int, List[int]] = {}
            for sk_idx, sk_item in enumerate(teacher_skills):
                orb_buckets.setdefault(int(sk_item[2]), []).append(sk_idx)
            orb_keys = list(orb_buckets.keys())
            orb_cursors = {k: 0 for k in orb_keys}
            for k in orb_keys:
                rng.shuffle(orb_buckets[k])
            skill_mb_sz = min(12 if len(teacher_skills) > 256 else (8 if len(teacher_skills) > 32 else 4), len(teacher_skills))
            c_buckets: Dict[str, List[int]] = {}
            for _ci_b, _cs_it in enumerate(teacher_coreset):
                c_buckets.setdefault(str(_cs_it[3]), []).append(_ci_b)
            c_keys = list(c_buckets.keys())
            c_cursors = {k: 0 for k in c_keys}
            for k in c_keys:
                rng.shuffle(c_buckets[k])
            c_mb_sz = min(10 if len(teacher_coreset) > 128 else (6 if len(teacher_coreset) > 48 else 4), max(1, len(teacher_coreset)))
            self.train()
            for st_i in range(run_steps):
                # Smooth cosine LR annealing preserving per-group lr_mult!
                cos_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * float(st_i) / float(max(1, run_steps))))
                for pg in opt.param_groups:
                    pg["lr"] = run_lr * float(pg["lr_mult"]) * cos_mult
                opt.zero_grad(set_to_none=True)
                if use_fp32_master:
                    for p_orig in train_params:
                        p_orig.grad = None

                # Per-sample gradient accumulation (O(1) peak VRAM instead of holding 9 autograd graphs at 1.5B!)
                # (a) Mastered Shell skills -> Pure Proton (alpha=0), orbital-balanced!
                mb_s = []
                for j_s in range(skill_mb_sz):
                    ok_k = orb_keys[(st_i * skill_mb_sz + j_s) % len(orb_keys)]
                    bkt = orb_buckets[ok_k]
                    cur_i = orb_cursors[ok_k]
                    if cur_i >= len(bkt):
                        rng.shuffle(bkt)
                        cur_i = 0
                    mb_s.append(teacher_skills[bkt[cur_i]])
                    orb_cursors[ok_k] = cur_i + 1
                if expanded_old_dff is not None:
                    eff_skill_ce = skill_ce_weight * (1.35 if is_upcycled else 1.50)
                else:
                    eff_skill_ce = skill_ce_weight
                for xs, pl_s, _oid, _is_raw_s, p_t, idx_t, tail_t in mb_s:
                    lg = self.forward(xs, recurrence_steps=r_t, adaptive_halt=False, use_shell=False, logit_start=pl_s - 1)
                    ans_lg = lg[0, :-1, :].float()
                    y_ans = xs[0, pl_s:]
                    ce = F.cross_entropy(ans_lg, y_ans)
                    if p_t is not None:
                        kl = _kl_against_packed(ans_lg, p_t, idx_t, tail_t)
                        s_loss = eff_skill_ce * ce + skill_kl_weight * kl
                    else:
                        s_loss = (eff_skill_ce + skill_kl_weight) * ce
                    (s_loss / float(len(mb_s))).backward()

                # (b) Group-stratified prior-gen coreset anchor (round-robin across ALL prior generations/orbitals!)
                if teacher_coreset and c_keys:
                    mb_c = []
                    for j_c in range(c_mb_sz):
                        gk = c_keys[(st_i * c_mb_sz + j_c) % len(c_keys)]
                        cbkt = c_buckets[gk]
                        ccur = c_cursors[gk]
                        if ccur >= len(cbkt):
                            rng.shuffle(cbkt)
                            ccur = 0
                        mb_c.append(teacher_coreset[cbkt[ccur]])
                        c_cursors[gk] = ccur + 1
                    for xc, pl_c, _is_raw_c, _gid_c, p_c, idx_c, tail_c in mb_c:
                        lg = self.forward(xc, recurrence_steps=r_t, adaptive_halt=False, use_shell=False, logit_start=pl_c - 1)
                        ans_lg = lg[0, :-1, :].float()
                        y_ans = xc[0, pl_c:]
                        ce_c = F.cross_entropy(ans_lg, y_ans)
                        kl_c = _kl_against_packed(ans_lg, p_c, idx_c, tail_c)
                        ((skill_ce_weight * ce_c + skill_kl_weight * kl_c) / float(len(mb_c))).backward()

                # (c) Pure exact Residual-Tail KL base anchor on BOTH R=r_t and R=1 (when r_t > 1)
                if teacher_base_probs and base_kl_weight > 0.0:
                    if r_t > 1 and teacher_base_probs_r1:
                        w_r1 = 0.45 if is_upcycled else 0.25
                        w_rt = 1.0 - w_r1
                        xb, p_b, idx_b, tail_b = teacher_base_probs[st_i % len(teacher_base_probs)]
                        lg_b = self.forward(xb, recurrence_steps=r_t, adaptive_halt=False, use_shell=False)
                        kl_b = _kl_against_packed(lg_b[0, :-1, :], p_b, idx_b, tail_b)
                        (w_rt * base_kl_weight * kl_b).backward()

                        xb1, p_b1, idx_b1, tail_b1 = teacher_base_probs_r1[(st_i + 1) % len(teacher_base_probs_r1)]
                        lg_b1 = self.forward(xb1, recurrence_steps=1, adaptive_halt=False, use_shell=False)
                        kl_b1 = _kl_against_packed(lg_b1[0, :-1, :], p_b1, idx_b1, tail_b1)
                        (w_r1 * base_kl_weight * kl_b1).backward()
                    else:
                        n_b_acc = min(2, len(teacher_base_probs))
                        for b_off in range(n_b_acc):
                            xb, p_b, idx_b, tail_b = teacher_base_probs[(st_i * n_b_acc + b_off) % len(teacher_base_probs)]
                            lg_b = self.forward(xb, recurrence_steps=r_t, adaptive_halt=False, use_shell=False)
                            kl_b = _kl_against_packed(lg_b[0, :-1, :], p_b, idx_b, tail_b)
                            (base_kl_weight * kl_b / float(n_b_acc)).backward()

                # (d) Dedicated Assistant-Only ChatML CoT/Code/MCQ/Format KL anchor EVERY step (zero prompt dilution!)
                if teacher_chatml and chatml_kl_weight > 0.0:
                    w_cm_rt = 0.55 if (r_t > 1 and teacher_chatml_r1) else 1.0
                    xcm, pl_cm, p_cm, idx_cm, tail_cm = teacher_chatml[st_i % len(teacher_chatml)]
                    lg_cm = self.forward(xcm, recurrence_steps=r_t, adaptive_halt=False, use_shell=False, logit_start=pl_cm - 1)
                    kl_cm = _kl_against_packed(lg_cm[0, :-1, :], p_cm, idx_cm, tail_cm)
                    (w_cm_rt * chatml_kl_weight * kl_cm).backward()
                    if r_t > 1 and teacher_chatml_r1:
                        xcm1, pl_cm1, p_cm1, idx_cm1, tail_cm1 = teacher_chatml_r1[(st_i + 4) % len(teacher_chatml_r1)]
                        lg_cm1 = self.forward(xcm1, recurrence_steps=1, adaptive_halt=False, use_shell=False, logit_start=pl_cm1 - 1)
                        kl_cm1 = _kl_against_packed(lg_cm1[0, :-1, :], p_cm1, idx_cm1, tail_cm1)
                        (0.45 * chatml_kl_weight * kl_cm1).backward()

                # Snapshot existing FFN slices before AdamW step for true 24x post-step plasticity split when expanded!
                def _eff_w(p_ref: nn.Parameter) -> torch.Tensor:
                    return param_to_master[id(p_ref)].data if use_fp32_master else p_ref.data

                old_ffn_snaps = None
                if expanded_old_dff is not None:
                    old_ffn_snaps = [
                        (
                            _eff_w(blk.mlp.gate_proj.weight)[:expanded_old_dff].detach().clone(),
                            _eff_w(blk.mlp.up_proj.weight)[:expanded_old_dff].detach().clone(),
                            _eff_w(blk.mlp.down_proj.weight)[:, :expanded_old_dff].detach().clone(),
                        )
                        for blk in self.core
                    ]

                if use_fp32_master:
                    for p_orig, m_p in master_pairs:
                        if p_orig.grad is not None:
                            m_p.grad = p_orig.grad.detach().float()
                            p_orig.grad = None
                torch.nn.utils.clip_grad_norm_(opt_all_params, 1.0)
                opt.step()

                if expanded_old_dff is not None and old_ffn_snaps is not None:
                    lerp_keep = max(0.80, 1.0 - (0.25 / max(exp_mlp, 1e-6))) if is_upcycled else 0.80
                    with torch.no_grad():
                        for blk, (og, ou, od) in zip(self.core, old_ffn_snaps):
                            _eff_w(blk.mlp.gate_proj.weight)[:expanded_old_dff].lerp_(og, lerp_keep)
                            _eff_w(blk.mlp.up_proj.weight)[:expanded_old_dff].lerp_(ou, lerp_keep)
                            _eff_w(blk.mlp.down_proj.weight)[:, :expanded_old_dff].lerp_(od, lerp_keep)
                    del old_ffn_snaps
                    old_ffn_snaps = None

                if use_fp32_master:
                    with torch.no_grad():
                        for p_orig, m_p in master_pairs:
                            p_orig.data.copy_(m_p.data.to(p_orig.dtype))

                # Early-stop only after >=2 full skill passes on large waves AND strict 0.60x drift headroom!
                max_bkt = max((len(b) for b in orb_buckets.values()), default=1)
                full_pass_steps = (len(teacher_skills) + max(1, skill_mb_sz) - 1) // max(1, skill_mb_sz)
                steps_for_cov = max(20, 2 * full_pass_steps, (max_bkt * len(orb_keys)) // max(1, 2 * skill_mb_sz))
                min_es_step = min(max(20, run_steps // 2), steps_for_cov)
                if (st_i + 1) >= min_es_step and (st_i + 1) % 20 == 0 and (st_i + 1) < run_steps:
                    p_chk, p1_chk, cm_chk, cm1_chk, s_chk, c_chk = _eval_pure_proton(eval_cap=64)
                    d_chk = max(
                        (p_chk - base_ppl_pre) if base_chunks else 0.0,
                        (p1_chk - base_ppl_pre_r1) if (base_chunks and r_t > 1) else 0.0,
                    )
                    drel_chk = max(
                        (p_chk / max(base_ppl_pre, 1e-6) - 1.0) if base_chunks else 0.0,
                        (p1_chk / max(base_ppl_pre_r1, 1e-6) - 1.0) if (base_chunks and r_t > 1) else 0.0,
                    )
                    dcm_chk = max(
                        (cm_chk - chatml_nll_pre) if chatml_seqs else 0.0,
                        (cm1_chk - chatml_nll_pre_r1) if (chatml_seqs and r_t > 1) else 0.0,
                    )
                    ppl_ok_es = (
                        (max_ppl_drift is None or d_chk <= (0.60 * max_ppl_drift if max_ppl_drift > 0 else max_ppl_drift))
                        and (max_ppl_rel_drift is None or drel_chk <= (0.60 * max_ppl_rel_drift if max_ppl_rel_drift > 0 else max_ppl_rel_drift))
                    )
                    # Track best intermediate passing snapshot so later steps can NEVER erode the safety net!
                    res_96_cached: Optional[Tuple[float, float, float, float, float, float]] = None
                    disp_cached: Optional[float] = None
                    rank_cached: Optional[float] = None
                    ukl_cached: Optional[float] = None
                    if track_best_out is not None:
                        base_ok_chk = (
                            (max_ppl_drift is None or d_chk <= float(max_ppl_drift))
                            and (max_ppl_rel_drift is None or drel_chk <= float(max_ppl_rel_drift))
                            and (dcm_chk <= max_chatml_nll_drift)
                            and (s_chk >= min_skill_acc)
                            and (c_chk >= min_coreset_acc)
                        )
                        if base_ok_chk and min(s_chk, c_chk) > float(track_best_out.get("best_min_acc", -1.0)):
                            res_mid = _eval_pure_proton(eval_cap=96)
                            res_96_cached = res_mid
                            pm, pm1, cmm, cmm1, sm, cm_acc = res_mid
                            dm_rt = (pm - base_ppl_pre) if base_chunks else 0.0
                            dm_r1 = (pm1 - base_ppl_pre_r1) if (base_chunks and r_t > 1) else 0.0
                            dm = max(dm_rt, dm_r1)
                            dm_rel = max(
                                (pm / max(base_ppl_pre, 1e-6) - 1.0) if base_chunks else 0.0,
                                (pm1 / max(base_ppl_pre_r1, 1e-6) - 1.0) if (base_chunks and r_t > 1) else 0.0,
                            )
                            dcm_rt_m = (cmm - chatml_nll_pre) if chatml_seqs else 0.0
                            dcm_r1_m = (cmm1 - chatml_nll_pre_r1) if (chatml_seqs and r_t > 1) else 0.0
                            dcm_m = max(dcm_rt_m, dcm_r1_m)
                            mid_ok96 = (
                                (max_ppl_drift is None or dm <= float(max_ppl_drift))
                                and (max_ppl_rel_drift is None or dm_rel <= float(max_ppl_rel_drift))
                                and (dcm_m <= max_chatml_nll_drift)
                                and (sm >= min_skill_acc)
                                and (cm_acc >= min_coreset_acc)
                            )
                            cur_best_m = float(track_best_out.get("best_min_acc", -1.0))
                            min_acc_margin = 0.005 if (track_extra_ok_fn is not None and cur_best_m >= min_skill_acc + 0.05) else 0.0
                            if mid_ok96 and min(sm, cm_acc) > (cur_best_m + min_acc_margin):
                                disp_cached = _calc_base_mlp_rel_disp()
                                rank_cached = _calc_base_mlp_stable_rank()
                                ukl_cached = _calc_unanchored_probe_kl()
                                extra_track_ok = (
                                    True
                                    if track_extra_ok_fn is None
                                    else track_extra_ok_fn(dm, dm_rel, dcm_m, sm, cm_acc, disp_cached, ukl_cached, rank_cached)
                                )
                                if extra_track_ok:
                                    track_best_out["best_min_acc"] = min(sm, cm_acc)
                                    track_best_out["snap"] = _snapshot_core_coda()
                                    track_best_out["metrics"] = (
                                        pm, pm1, cmm, cmm1, sm, cm_acc,
                                        dm, dm_r1, dm_rel, dcm_rt_m, dcm_r1_m, dcm_m,
                                        disp_cached, ukl_cached, rank_cached,
                                    )
                    if (
                        ppl_ok_es
                        and dcm_chk <= (0.60 * max_chatml_nll_drift if max_chatml_nll_drift > 0 else max_chatml_nll_drift)
                        and s_chk >= eff_es_skill
                        and c_chk >= eff_es_coreset
                    ):
                        if es_extra_ok_fn is not None:
                            if disp_cached is None:
                                disp_cached = _calc_base_mlp_rel_disp()
                            if rank_cached is None:
                                rank_cached = _calc_base_mlp_stable_rank()
                            if ukl_cached is None:
                                ukl_cached = _calc_unanchored_probe_kl()
                        if es_extra_ok_fn is None or es_extra_ok_fn(d_chk, drel_chk, dcm_chk, s_chk, c_chk, disp_cached, ukl_cached, rank_cached):
                            # Reuse eval_cap=96 if track_best_out just computed it on identical weights (saves 320 fwds!)
                            res_96 = res_96_cached if res_96_cached is not None else _eval_pure_proton(eval_cap=96)
                            p96, p1_96, cm96, cm1_96, s96, c96 = res_96
                            d96 = max(
                                (p96 - base_ppl_pre) if base_chunks else 0.0,
                                (p1_96 - base_ppl_pre_r1) if (base_chunks and r_t > 1) else 0.0,
                            )
                            drel96 = max(
                                (p96 / max(base_ppl_pre, 1e-6) - 1.0) if base_chunks else 0.0,
                                (p1_96 / max(base_ppl_pre_r1, 1e-6) - 1.0) if (base_chunks and r_t > 1) else 0.0,
                            )
                            dcm96 = max(
                                (cm96 - chatml_nll_pre) if chatml_seqs else 0.0,
                                (cm1_96 - chatml_nll_pre_r1) if (chatml_seqs and r_t > 1) else 0.0,
                            )
                            ok96 = (
                                (max_ppl_drift is None or d96 <= float(max_ppl_drift))
                                and (max_ppl_rel_drift is None or drel96 <= float(max_ppl_rel_drift))
                                and (dcm96 <= max_chatml_nll_drift)
                                and (s96 >= eff_es_skill)
                                and (c96 >= eff_es_coreset)
                                and (es_extra_ok_fn is None or es_extra_ok_fn(d96, drel96, dcm96, s96, c96, disp_cached, ukl_cached, rank_cached))
                            )
                            if ok96:
                                return res_96
                    self.train()
            return _eval_pure_proton(eval_cap=128)

        # Data-driven adaptive promotion steps when steps="auto" (~5 epochs skills, >=2 epochs max orbital & coreset!)
        if isinstance(steps, str):
            assert steps.lower() == "auto", f"Unknown steps={steps!r}; expected int or 'auto'"
            n_sk_tot = len(teacher_skills)
            mb_est = min(12 if n_sk_tot > 256 else (8 if n_sk_tot > 32 else 4), max(1, n_sk_tot))
            orb_cnts_est: Dict[int, int] = {}
            for sk_it in teacher_skills:
                oid_k = int(sk_it[2])
                orb_cnts_est[oid_k] = orb_cnts_est.get(oid_k, 0) + 1
            max_bkt_est = max(orb_cnts_est.values()) if orb_cnts_est else 1
            n_orbs_est = max(1, len(orb_cnts_est))
            ep_tot = int(math.ceil(n_sk_tot / float(mb_est)))
            ep_max = int(math.ceil((max_bkt_est * n_orbs_est) / float(mb_est)))
            c_mb_est = min(10 if len(teacher_coreset) > 128 else (6 if len(teacher_coreset) > 48 else 4), max(1, len(teacher_coreset)))
            ep_cs = int(math.ceil(len(teacher_coreset) / float(c_mb_est))) if teacher_coreset else 0
            c_cnts_est: Dict[str, int] = {}
            for cs_it in teacher_coreset:
                gk_e = str(cs_it[3])
                c_cnts_est[gk_e] = c_cnts_est.get(gk_e, 0) + 1
            max_c_bkt = max(c_cnts_est.values()) if c_cnts_est else 0
            ep_cs_max = int(math.ceil((max_c_bkt * len(c_cnts_est)) / float(c_mb_est))) if c_cnts_est else 0
            eff_steps = max(60, min(420, max(5 * ep_tot, 2 * ep_max, 2 * ep_cs, ep_cs_max)))
        else:
            eff_steps = max(1, int(steps))
        expanded_info = None
        growth_attempts: List[Dict[str, Any]] = []
        eff_schedule = (
            [int(d) for d in growth_schedule if int(d) > 0]
            if growth_schedule is not None
            else ([int(growth_delta_d_ff)] if int(growth_delta_d_ff) > 0 else [])
        )

        can_expand = bool(
            allow_capacity_growth
            and eff_schedule
            and (max_core_d_ff is None or orig_dff_base < int(max_core_d_ff))
        )

        def _ppl_gate_ok(p_abs: float, p_rel: float) -> bool:
            ok_abs = True if max_ppl_drift is None else (p_abs <= float(max_ppl_drift))
            ok_rel = True if max_ppl_rel_drift is None else (p_rel <= float(max_ppl_rel_drift))
            return ok_abs and ok_rel

        if fixed_cap_min_acc is not None:
            assert 0.0 <= float(fixed_cap_min_acc) <= 1.0, (
                f"fixed_cap_min_acc must be in [0.0, 1.0], got {fixed_cap_min_acc}"
            )
        if max_fixed_mlp_stable_rank is not None:
            assert float(max_fixed_mlp_stable_rank) >= 1.0, (
                f"max_fixed_mlp_stable_rank must be >= 1.0, got {max_fixed_mlp_stable_rank}"
            )
        if max_fixed_mlp_rel_disp is not None:
            assert float(max_fixed_mlp_rel_disp) >= 0.0, (
                f"max_fixed_mlp_rel_disp must be >= 0.0, got {max_fixed_mlp_rel_disp}"
            )
        if max_fixed_unanchored_kl is not None:
            assert float(max_fixed_unanchored_kl) >= 0.0, (
                f"max_fixed_unanchored_kl must be >= 0.0, got {max_fixed_unanchored_kl}"
            )
        eff_fixed_min_skill = max(min_skill_acc, float(fixed_cap_min_acc)) if (fixed_cap_min_acc is not None and can_expand) else min_skill_acc
        eff_fixed_min_coreset = max(min_coreset_acc, float(fixed_cap_min_acc)) if (fixed_cap_min_acc is not None and can_expand) else min_coreset_acc
        best_fixed_snap: Optional[Dict[str, Any]] = None
        best_fixed_metrics: Optional[Tuple[float, ...]] = None
        fixed_cap_fallback = False
        fixed_mlp_rel_disp: Optional[float] = None
        fixed_mlp_stable_rank: Optional[float] = None
        fixed_unanchored_kl: Optional[float] = None
        base_mlp_rel_disp = 0.0
        base_mlp_stable_rank = 0.0
        unanchored_kl_drift = 0.0

        def _fixed_es_fuses_ok(
            _d_abs: float,
            _d_rel: float,
            _d_cm: float,
            _s_acc: float,
            _c_acc: float,
            cur_disp: Optional[float] = None,
            cur_ukl: Optional[float] = None,
            cur_rank: Optional[float] = None,
        ) -> bool:
            if not can_expand:
                return True
            if max_fixed_mlp_stable_rank is not None:
                r_v = _calc_base_mlp_stable_rank() if cur_rank is None else float(cur_rank)
                if r_v > float(max_fixed_mlp_stable_rank):
                    return False
            if max_fixed_mlp_rel_disp is not None:
                d_v = _calc_base_mlp_rel_disp() if cur_disp is None else float(cur_disp)
                if d_v > float(max_fixed_mlp_rel_disp):
                    return False
            if max_fixed_unanchored_kl is not None and has_unanchored_probes:
                u_v = _calc_unanchored_probe_kl() if cur_ukl is None else float(cur_ukl)
                if u_v > float(max_fixed_unanchored_kl):
                    return False
            return True

        has_fixed_es_fuse = bool(
            can_expand
            and (
                max_fixed_mlp_stable_rank is not None
                or max_fixed_mlp_rel_disp is not None
                or (max_fixed_unanchored_kl is not None and has_unanchored_probes)
            )
        )

        if always_expand_on_promote and can_expand:
            # Guaranteed generational capacity growth: skip fixed-capacity squeeze, allocate fresh zero-init FFN
            # neurons directly (6.0x plasticity on new slice vs 0.25x shielded step on prior generations = 24x split!).
            accepted = False
            ppl_post, ppl_post_r1, cm_post, cm_post_r1, skill_acc, coreset_acc = (
                base_ppl_pre, base_ppl_pre_r1, chatml_nll_pre, chatml_nll_pre_r1, 0.0, 0.0
            )
            ppl_drift, ppl_drift_r1, ppl_rel_drift, chatml_drift_rt, chatml_drift_r1, chatml_drift = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        else:
            # Always track best intermediate passing fixed-cap snapshot (protects both can_expand=True & VRAM-capped late gens!)
            mid_fixed_tracker: Dict[str, Any] = {}
            ppl_post, ppl_post_r1, cm_post, cm_post_r1, skill_acc, coreset_acc = _run_dual_kl_pass(
                eff_steps, lr, seed,
                es_min_skill=eff_fixed_min_skill,
                es_min_coreset=eff_fixed_min_coreset,
                track_best_out=mid_fixed_tracker,
                es_extra_ok_fn=_fixed_es_fuses_ok if has_fixed_es_fuse else None,
            )
            base_mlp_rel_disp = _calc_base_mlp_rel_disp()
            base_mlp_stable_rank = _calc_base_mlp_stable_rank()
            unanchored_kl_drift = _calc_unanchored_probe_kl()
            fixed_mlp_rel_disp = base_mlp_rel_disp
            fixed_mlp_stable_rank = base_mlp_stable_rank
            fixed_unanchored_kl = unanchored_kl_drift
            ppl_drift_rt = (ppl_post - base_ppl_pre) if base_chunks else 0.0
            ppl_drift_r1 = (ppl_post_r1 - base_ppl_pre_r1) if (base_chunks and r_t > 1) else 0.0
            ppl_drift = max(ppl_drift_rt, ppl_drift_r1)
            ppl_rel_drift = max(
                (ppl_post / max(base_ppl_pre, 1e-6) - 1.0) if base_chunks else 0.0,
                (ppl_post_r1 / max(base_ppl_pre_r1, 1e-6) - 1.0) if (base_chunks and r_t > 1) else 0.0,
            )
            chatml_drift_rt = (cm_post - chatml_nll_pre) if chatml_seqs else 0.0
            chatml_drift_r1 = (cm_post_r1 - chatml_nll_pre_r1) if (chatml_seqs and r_t > 1) else 0.0
            chatml_drift = max(chatml_drift_rt, chatml_drift_r1)
            fixed_base_ok = (
                _ppl_gate_ok(ppl_drift, ppl_rel_drift)
                and (chatml_drift <= max_chatml_nll_drift)
                and (skill_acc >= min_skill_acc)
                and (coreset_acc >= min_coreset_acc)
            )
            fixed_drift_ok = (
                (max_ppl_drift is None or ppl_drift <= (0.75 * max_ppl_drift if max_ppl_drift > 0 else max_ppl_drift))
                and (max_ppl_rel_drift is None or ppl_rel_drift <= (0.75 * max_ppl_rel_drift if max_ppl_rel_drift > 0 else max_ppl_rel_drift))
                and (chatml_drift <= (0.75 * max_chatml_nll_drift if max_chatml_nll_drift > 0 else max_chatml_nll_drift))
            )
            fixed_rank_ok = (
                True
                if (max_fixed_mlp_stable_rank is None or not can_expand)
                else (base_mlp_stable_rank <= float(max_fixed_mlp_stable_rank))
            )
            fixed_disp_ok = (
                True
                if (max_fixed_mlp_rel_disp is None or not can_expand)
                else (base_mlp_rel_disp <= float(max_fixed_mlp_rel_disp))
            )
            fixed_unanch_ok = (
                True
                if (max_fixed_unanchored_kl is None or not has_unanchored_probes or not can_expand)
                else (unanchored_kl_drift <= float(max_fixed_unanchored_kl))
            )
            has_squeeze_fuse = (
                fixed_cap_min_acc is not None
                or max_fixed_mlp_stable_rank is not None
                or max_fixed_mlp_rel_disp is not None
                or max_fixed_unanchored_kl is not None
            )
            fixed_squeeze_ok = (
                (skill_acc >= eff_fixed_min_skill)
                and (coreset_acc >= eff_fixed_min_coreset)
                and (fixed_drift_ok if (has_squeeze_fuse and can_expand) else True)
                and fixed_rank_ok
                and fixed_disp_ok
                and fixed_unanch_ok
            )
            if fixed_base_ok and fixed_squeeze_ok:
                accepted = True
            elif can_expand and (fixed_base_ok or ("snap" in mid_fixed_tracker)):
                # Multi-pillar squeeze trigger: passed base gate (at final step or intermediate sweet-spot),
                # but accuracy (< fixed_cap_min_acc), anchor drift (> 75% gate), subspace overwrite rank
                # (> max_fixed_mlp_stable_rank), Frobenius displacement (> max_fixed_mlp_rel_disp), or
                # out-of-sample unanchored KL (> max_fixed_unanchored_kl) signals circuit overwriting.
                # Snapshot best passing fixed-cap as 0%-rollback fallback, then escalate to shielded expansion!
                mid_snap = mid_fixed_tracker.get("snap")
                mid_metrics = mid_fixed_tracker.get("metrics")
                if fixed_base_ok and (mid_metrics is None or min(skill_acc, coreset_acc) >= min(mid_metrics[4], mid_metrics[5])):
                    best_fixed_snap = _snapshot_core_coda()
                    best_fixed_metrics = (
                        ppl_post, ppl_post_r1, cm_post, cm_post_r1, skill_acc, coreset_acc,
                        ppl_drift, ppl_drift_r1, ppl_rel_drift, chatml_drift_rt, chatml_drift_r1, chatml_drift,
                        base_mlp_rel_disp, unanchored_kl_drift, base_mlp_stable_rank,
                    )
                else:
                    best_fixed_snap = mid_snap
                    best_fixed_metrics = mid_metrics
                    if best_fixed_metrics is not None:
                        fixed_mlp_rel_disp = float(best_fixed_metrics[12])
                        fixed_unanchored_kl = float(best_fixed_metrics[13])
                        fixed_mlp_stable_rank = float(best_fixed_metrics[14])
                accepted = False
            elif (not can_expand) and ("snap" in mid_fixed_tracker):
                # Late-gen / VRAM-capped sweet-spot recovery: final step drifted past gate, restore best passing intermediate!
                best_fixed_snap = mid_fixed_tracker.get("snap")
                best_fixed_metrics = mid_fixed_tracker.get("metrics")
                if best_fixed_metrics is not None:
                    fixed_mlp_rel_disp = float(best_fixed_metrics[12])
                    fixed_unanchored_kl = float(best_fixed_metrics[13])
                    fixed_mlp_stable_rank = float(best_fixed_metrics[14])
                accepted = False
            else:
                accepted = False
            mid_fixed_tracker = None

        def _expansion_pareto_ok(
            cur_ppl_abs: float,
            cur_ppl_rel: float,
            cur_chatml: float,
            cur_skill: float,
            cur_coreset: float,
            cur_mlp_disp_opt: Optional[float] = None,
            cur_unanch_kl_opt: Optional[float] = None,
            _cur_rank_opt: Optional[float] = None,
        ) -> bool:
            """Three-pillar Pareto / preservation gate shared by expansion early-stop, sweet-spot tracker & final acceptance."""
            if best_fixed_metrics is None:
                return True
            bf_skill, bf_coreset = best_fixed_metrics[4], best_fixed_metrics[5]
            bf_ppl_abs, bf_ppl_rel, bf_chatml = best_fixed_metrics[6], best_fixed_metrics[8], best_fixed_metrics[11]
            bf_mlp_disp, bf_unanch_kl, bf_stable_rank = best_fixed_metrics[12], best_fixed_metrics[13], best_fixed_metrics[14]
            cur_mlp_disp = _calc_base_mlp_rel_disp() if cur_mlp_disp_opt is None else float(cur_mlp_disp_opt)
            cur_unanch_kl = _calc_unanchored_probe_kl() if cur_unanch_kl_opt is None else float(cur_unanch_kl_opt)
            bf_min_acc = min(bf_skill, bf_coreset)
            bf_mean_acc = 0.5 * (bf_skill + bf_coreset)
            cur_min_acc = min(cur_skill, cur_coreset)
            cur_mean_acc = 0.5 * (cur_skill + cur_coreset)
            ppl_abs_safe = (
                True if max_ppl_drift is None
                else (cur_ppl_abs <= max(bf_ppl_abs + 0.35, 0.60 * float(max_ppl_drift)))
            )
            ppl_rel_safe = (
                True if max_ppl_rel_drift is None
                else (cur_ppl_rel <= max(bf_ppl_rel + 0.02, 0.60 * float(max_ppl_rel_drift)))
            )
            cm_safe = (cur_chatml <= max(bf_chatml + 0.05, 0.60 * float(max_chatml_nll_drift)))
            ukl_safe_cap = max(
                bf_unanch_kl * 1.35 + 0.03,
                (float(max_fixed_unanchored_kl) * 2.0) if max_fixed_unanchored_kl is not None else 0.25,
                0.25,
            )
            ukl_non_degraded = (not has_unanchored_probes) or (cur_unanch_kl <= ukl_safe_cap)
            acc_improved = (
                (
                    (cur_min_acc >= bf_min_acc + 0.015)
                    or (
                        bf_min_acc < min(eff_fixed_min_skill, eff_fixed_min_coreset)
                        and cur_skill >= eff_fixed_min_skill
                        and cur_coreset >= eff_fixed_min_coreset
                    )
                )
                and (cur_mean_acc >= bf_mean_acc)
                and ppl_abs_safe
                and ppl_rel_safe
                and cm_safe
                and ukl_non_degraded
            )
            bf_ppl_stressed = (
                (max_ppl_rel_drift is not None and bf_ppl_rel > 0.60 * float(max_ppl_rel_drift))
                or (max_ppl_drift is not None and max_ppl_drift > 0 and bf_ppl_abs > 0.60 * float(max_ppl_drift))
            )
            bf_cm_stressed = (max_chatml_nll_drift > 0 and bf_chatml > 0.60 * float(max_chatml_nll_drift))
            ppl_cut_ok = (
                (max_ppl_rel_drift is not None and bf_ppl_rel > 0 and cur_ppl_rel <= 0.75 * bf_ppl_rel)
                or (max_ppl_drift is not None and bf_ppl_abs > 0 and cur_ppl_abs <= 0.75 * bf_ppl_abs)
            )
            cm_cut_ok = (bf_chatml > 0 and cur_chatml <= 0.75 * bf_chatml)
            drift_relieved = (
                (
                    (bf_ppl_stressed and ppl_cut_ok and cur_chatml <= max(bf_chatml + 0.03, 0.75 * max_chatml_nll_drift))
                    or (
                        bf_cm_stressed
                        and cm_cut_ok
                        and (max_ppl_rel_drift is None or cur_ppl_rel <= max(bf_ppl_rel + 0.015, 0.75 * float(max_ppl_rel_drift)))
                        and (max_ppl_drift is None or cur_ppl_abs <= max(bf_ppl_abs + 0.35, 0.75 * float(max_ppl_drift)))
                    )
                )
                and (cur_min_acc >= bf_min_acc - 0.01)
                and (cur_mean_acc >= bf_mean_acc - 0.01)
                and ukl_non_degraded
            )
            # 3rd Pillar — Base-Circuit & Unanchored-Knowledge Preservation Relief:
            # Accepts shielded zero-init expansion when fixed-cap tripped the subspace-rank fuse, displacement fuse,
            # out-of-sample KL fuse, or mastery squeeze, AND shielded expansion cut base-slice overwriting by >=45%!
            bf_rank_triggered = (
                max_fixed_mlp_stable_rank is not None and bf_stable_rank > float(max_fixed_mlp_stable_rank)
            )
            bf_disp_triggered = (
                max_fixed_mlp_rel_disp is not None and bf_mlp_disp > float(max_fixed_mlp_rel_disp)
            )
            bf_ukl_triggered = (
                has_unanchored_probes
                and max_fixed_unanchored_kl is not None
                and bf_unanch_kl > float(max_fixed_unanchored_kl)
            )
            bf_acc_squeezed = (bf_skill < eff_fixed_min_skill or bf_coreset < eff_fixed_min_coreset)
            disp_cut_ok = (bf_mlp_disp > 0.0 and cur_mlp_disp <= 0.55 * bf_mlp_disp)
            ukl_cut_ok = (bf_unanch_kl > 0.0 and cur_unanch_kl <= 0.85 * bf_unanch_kl)
            req_skill = max(min_skill_acc, min(eff_fixed_min_skill, bf_skill - 0.01), bf_skill - 0.04)
            req_coreset = max(min_coreset_acc, min(eff_fixed_min_coreset, bf_coreset - 0.01), bf_coreset - 0.04)
            eff_fixed_mean = 0.5 * (eff_fixed_min_skill + eff_fixed_min_coreset)
            req_mean_acc = max(min(eff_fixed_mean, bf_mean_acc - 0.01), bf_mean_acc - 0.035)
            preservation_relieved = (
                (
                    ((bf_rank_triggered or bf_disp_triggered) and disp_cut_ok and ukl_non_degraded)
                    or (bf_ukl_triggered and ukl_cut_ok and cur_mlp_disp <= bf_mlp_disp)
                    or (
                        bf_acc_squeezed
                        and disp_cut_ok
                        and ukl_non_degraded
                        and (cur_min_acc >= bf_min_acc)
                        and (cur_mean_acc >= bf_mean_acc)
                    )
                )
                and (cur_skill >= req_skill)
                and (cur_coreset >= req_coreset)
                and (cur_mean_acc >= req_mean_acc)
                and ppl_abs_safe
                and ppl_rel_safe
                and cm_safe
            )
            return bool(acc_improved or drift_relieved or preservation_relieved)

        if (not accepted) and can_expand:
            seen_deltas: set[int] = set()
            for g_stage, delta_dff in enumerate(eff_schedule):
                if max_core_d_ff is not None and (orig_dff_base + delta_dff) > int(max_core_d_ff):
                    eff_delta = max(0, int(max_core_d_ff) - orig_dff_base)
                    if eff_delta <= 0:
                        break
                    delta_dff = eff_delta
                if delta_dff in seen_deltas:
                    continue
                seen_deltas.add(delta_dff)
                _restore_core_coda(snap_pre)
                gc.collect()
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                expanded_info = self.expand_proton_ffn_width(delta_dff)
                if always_expand_on_promote:
                    stage_steps = int(eff_steps * (1.30 + 0.30 * g_stage))
                elif best_fixed_metrics is not None:
                    stage_steps = int(eff_steps * (1.35 + 0.25 * g_stage))
                else:
                    stage_steps = int(eff_steps * (1.50 + 0.25 * g_stage))
                mid_exp_tracker: Dict[str, Any] = {}
                pareto_fn = _expansion_pareto_ok if best_fixed_metrics is not None else None
                ppl_post, ppl_post_r1, cm_post, cm_post_r1, skill_acc, coreset_acc = _run_dual_kl_pass(
                    stage_steps, lr, seed + 77 + g_stage * 31,
                    expanded_old_dff=int(expanded_info["old_d_ff"]),
                    es_min_skill=min_skill_acc,
                    es_min_coreset=min_coreset_acc,
                    track_best_out=mid_exp_tracker,
                    es_extra_ok_fn=pareto_fn,
                    track_extra_ok_fn=pareto_fn,
                )
                base_mlp_rel_disp = _calc_base_mlp_rel_disp()
                base_mlp_stable_rank = _calc_base_mlp_stable_rank()
                unanchored_kl_drift = _calc_unanchored_probe_kl()
                ppl_drift_rt = (ppl_post - base_ppl_pre) if base_chunks else 0.0
                ppl_drift_r1 = (ppl_post_r1 - base_ppl_pre_r1) if (base_chunks and r_t > 1) else 0.0
                ppl_drift = max(ppl_drift_rt, ppl_drift_r1)
                ppl_rel_drift = max(
                    (ppl_post / max(base_ppl_pre, 1e-6) - 1.0) if base_chunks else 0.0,
                    (ppl_post_r1 / max(base_ppl_pre_r1, 1e-6) - 1.0) if (base_chunks and r_t > 1) else 0.0,
                )
                chatml_drift_rt = (cm_post - chatml_nll_pre) if chatml_seqs else 0.0
                chatml_drift_r1 = (cm_post_r1 - chatml_nll_pre_r1) if (chatml_seqs and r_t > 1) else 0.0
                chatml_drift = max(chatml_drift_rt, chatml_drift_r1)
                exp_base_ok = (
                    _ppl_gate_ok(ppl_drift, ppl_rel_drift)
                    and (chatml_drift <= max_chatml_nll_drift)
                    and (skill_acc >= min_skill_acc)
                    and (coreset_acc >= min_coreset_acc)
                )
                accepted = exp_base_ok and _expansion_pareto_ok(
                    ppl_drift, ppl_rel_drift, chatml_drift, skill_acc, coreset_acc,
                    base_mlp_rel_disp, unanchored_kl_drift, base_mlp_stable_rank,
                )
                if (not accepted) and ("snap" in mid_exp_tracker) and (mid_exp_tracker.get("metrics") is not None):
                    # Recover intermediate sweet-spot expanded snapshot that already cleared both exp_base_ok & Pareto gate!
                    _restore_core_coda(mid_exp_tracker["snap"])
                    (
                        ppl_post, ppl_post_r1, cm_post, cm_post_r1, skill_acc, coreset_acc,
                        ppl_drift, ppl_drift_r1, ppl_rel_drift, chatml_drift_rt, chatml_drift_r1, chatml_drift,
                        base_mlp_rel_disp, unanchored_kl_drift, base_mlp_stable_rank,
                    ) = mid_exp_tracker["metrics"]
                    accepted = True
                mid_exp_tracker = None
                growth_attempts.append(
                    {
                        "stage": g_stage + 1,
                        "delta_d_ff": delta_dff,
                        "added_params": expanded_info["added_proton_params"],
                        "accepted": accepted,
                        "ppl_drift": round(ppl_drift, 4),
                        "ppl_rel_drift": round(ppl_rel_drift, 4),
                        "chatml_nll_drift": round(chatml_drift, 4),
                        "chatml_nll_drift_r1": round(chatml_drift_r1, 4),
                        "chatml_nll_drift_r2": round(chatml_drift_rt, 4),
                        "skill_acc": round(skill_acc, 3),
                        "coreset_acc": round(coreset_acc, 3),
                        "base_mlp_rel_disp": round(base_mlp_rel_disp, 5),
                        "base_mlp_stable_rank": round(base_mlp_stable_rank, 3),
                        "unanchored_kl_drift": round(unanchored_kl_drift, 5),
                    }
                )
                if accepted:
                    break

        if (not accepted) and (best_fixed_snap is not None) and (best_fixed_metrics is not None):
            # Safe fallback: expansion didn't beat the passing fixed-capacity snapshot -> restore fixed-cap (0% added rollback risk!)
            _restore_core_coda(best_fixed_snap)
            expanded_info = None
            (
                ppl_post, ppl_post_r1, cm_post, cm_post_r1, skill_acc, coreset_acc,
                ppl_drift, ppl_drift_r1, ppl_rel_drift, chatml_drift_rt, chatml_drift_r1, chatml_drift,
                base_mlp_rel_disp, unanchored_kl_drift, base_mlp_stable_rank,
            ) = best_fixed_metrics
            accepted = True
            fixed_cap_fallback = True
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        best_fixed_snap = None

        if not accepted:
            _restore_core_coda(snap_pre)
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            self.freeze_proton()
            return {
                "promoted": False,
                "rolled_back": True,
                "shells_preserved_fallback": True,
                "generation": int(self.generation.item()),
                "base_ppl_pre": round(base_ppl_pre, 3),
                "base_ppl_post": round(ppl_post, 3),
                "base_ppl_r1_pre": round(base_ppl_pre_r1, 3),
                "base_ppl_r1_post": round(ppl_post_r1, 3),
                "ppl_drift": round(ppl_drift, 4),
                "ppl_drift_r1": round(ppl_drift_r1, 4),
                "ppl_rel_drift": round(ppl_rel_drift, 4),
                "chatml_nll_drift": round(chatml_drift, 4),
                "chatml_nll_drift_r1": round(chatml_drift_r1, 4),
                "chatml_nll_drift_r2": round(chatml_drift_rt, 4),
                "skill_acc": round(skill_acc, 3),
                "coreset_acc": round(coreset_acc, 3),
                "base_mlp_rel_disp": round(base_mlp_rel_disp, 5),
                "base_mlp_stable_rank": round(base_mlp_stable_rank, 3),
                "unanchored_kl_drift": round(unanchored_kl_drift, 5),
                "fixed_base_mlp_rel_disp": round(fixed_mlp_rel_disp, 5) if fixed_mlp_rel_disp is not None else None,
                "fixed_base_mlp_stable_rank": round(fixed_mlp_stable_rank, 3) if fixed_mlp_stable_rank is not None else None,
                "fixed_unanchored_kl_drift": round(fixed_unanchored_kl, 5) if fixed_unanchored_kl is not None else None,
                "effective_steps": eff_steps,
                "expanded": None,
                "growth_attempts": growth_attempts,
                "fixed_cap_squeeze_triggered": False,
                "fixed_cap_fallback": False,
            }

        # Promotion ACCEPTED -> freeze Gen-(g+1) Proton, save/replace coreset, recycle Shells, recalibrate immune_gate!
        self.freeze_proton()
        with torch.no_grad():
            self.generation.add_(1)
            new_gen_id = int(self.generation.item())
            # Save stratified compact coreset for future generations — REPLACE matching prompt prefix in-place on revisions!
            cs_prefix_to_idx = {
                tuple(item_cs[0][: int(item_cs[1])].tolist()): idx_cs for idx_cs, item_cs in enumerate(self.promoted_coreset)
            }
            for oid_t in targets:
                oid_is_raw = bool(self.orbital_is_raw_doc[oid_t].item())
                gid_new = f"g{new_gen_id}_o{int(oid_t)}"
                oid_eps_cpu = [(ids.detach().cpu(), pl) for ids, pl, bid in self.episodic_buffer if bid == oid_t]
                n_ep_o = len(oid_eps_cpu)
                if n_ep_o == 0:
                    continue
                # Always update any existing coreset entries explicitly revised by this orbital (even if skipped by strided sel_cs!)
                for ids_rev, pl_rev in oid_eps_cpu:
                    pk_rev = tuple(ids_rev[:pl_rev].tolist())
                    if pk_rev in cs_prefix_to_idx:
                        self.promoted_coreset[cs_prefix_to_idx[pk_rev]] = (ids_rev, pl_rev, gid_new)
                        if oid_is_raw:
                            self._coreset_raw_prefixes.add(pk_rev)
                        else:
                            self._coreset_raw_prefixes.discard(pk_rev)
                if isinstance(coreset_per_orbital, str):
                    assert coreset_per_orbital.lower() == "auto", f"Unknown coreset_per_orbital={coreset_per_orbital!r}"
                    k_cs = min(n_ep_o, max(4, min(16, int(round(math.sqrt(n_ep_o))))))
                else:
                    k_cs = min(n_ep_o, max(1, int(coreset_per_orbital)))
                # Evenly-strided sampling preserves all sub-families (rather than tail-biasing only last episodes!)
                if k_cs < n_ep_o and k_cs > 1:
                    sel_cs = [oid_eps_cpu[round(i * (n_ep_o - 1) / float(k_cs - 1))] for i in range(k_cs)]
                else:
                    sel_cs = oid_eps_cpu[-k_cs:]
                for ids_c, pl_c in sel_cs:
                    pk = tuple(ids_c[:pl_c].tolist())
                    if pk in cs_prefix_to_idx:
                        self.promoted_coreset[cs_prefix_to_idx[pk]] = (ids_c, pl_c, gid_new)
                    else:
                        cs_prefix_to_idx[pk] = len(self.promoted_coreset)
                        self.promoted_coreset.append((ids_c, pl_c, gid_new))
                    if oid_is_raw:
                        self._coreset_raw_prefixes.add(pk)
                    else:
                        self._coreset_raw_prefixes.discard(pk)

            recycled_count = 0
            if recycle_shells:
                for oid_t in targets:
                    self.active_mask[oid_t] = False
                    self.orbitals[oid_t].reset_zero_init()
                    self.orbital_myelin[oid_t] = 0.0
                    self.orbital_utility[oid_t] = 0.0
                    self.orbital_reflex_valid[oid_t] = False
                    self.orbital_reflex_only[oid_t] = False
                    self.orbital_is_raw_doc[oid_t] = False
                    self.orbital_last_used[oid_t] = 0
                    self.engram.clear_branch(oid_t)
                    self._orbital_subprotos.pop(oid_t, None)
                    self._orbital_samples.pop(oid_t, None)
                    self._orbital_tok_packs.pop(oid_t, None)
                    recycled_count += 1
                self.episodic_buffer = [ep for ep in self.episodic_buffer if ep[2] not in targets]
                self.router._invalidate_cache()

            # FM-14: Re-calibrate immune_gate on new Core/Coda (Prelude + vacuum_basis stay untouched!)
            immune_recalibrated = self.recalibrate_immune_gate_only(neutral_cal_ids)

        # Release FP32MasterAdamW reserved CUDA cache on happy path so subsequent parallel batching stays full-width!
        snap_pre = None
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        return {
            "promoted": True,
            "rolled_back": False,
            "generation": int(self.generation.item()),
            "promoted_orbitals": targets,
            "recycled_orbitals": recycled_count,
            "active_orbitals_after": int(self.active_mask.sum().item()),
            "base_ppl_pre": round(base_ppl_pre, 3),
            "base_ppl_post": round(ppl_post, 3),
            "base_ppl_r1_pre": round(base_ppl_pre_r1, 3),
            "base_ppl_r1_post": round(ppl_post_r1, 3),
            "ppl_drift": round(ppl_drift, 4),
            "ppl_drift_r1": round(ppl_drift_r1, 4),
            "ppl_rel_drift": round(ppl_rel_drift, 4),
            "chatml_nll_drift": round(chatml_drift, 4),
            "chatml_nll_drift_r1": round(chatml_drift_r1, 4),
            "chatml_nll_drift_r2": round(chatml_drift_rt, 4),
            "skill_acc": round(skill_acc, 3),
            "coreset_acc": round(coreset_acc, 3),
            "coreset_size": len(self.promoted_coreset),
            "base_mlp_rel_disp": round(base_mlp_rel_disp, 5),
            "base_mlp_stable_rank": round(base_mlp_stable_rank, 3),
            "unanchored_kl_drift": round(unanchored_kl_drift, 5),
            "fixed_base_mlp_rel_disp": round(fixed_mlp_rel_disp, 5) if fixed_mlp_rel_disp is not None else None,
            "fixed_base_mlp_stable_rank": round(fixed_mlp_stable_rank, 3) if fixed_mlp_stable_rank is not None else None,
            "fixed_unanchored_kl_drift": round(fixed_unanchored_kl, 5) if fixed_unanchored_kl is not None else None,
            "effective_steps": eff_steps,
            "expanded": expanded_info,
            "growth_attempts": growth_attempts,
            "fixed_cap_squeeze_triggered": bool(can_expand and best_fixed_metrics is not None),
            "fixed_cap_fallback": fixed_cap_fallback,
            "immune_recalibrated": immune_recalibrated,
        }

    @torch.no_grad()
    def recalibrate_immune_gate_only(self, neutral_cal_ids: Optional[Sequence[torch.Tensor]]) -> bool:
        """Re-calibrate immune_gate & anchors on current Core/Coda WITHOUT overwriting `vacuum_basis` (FM-14)."""
        if neutral_cal_ids is None or len(neutral_cal_ids) < 8:
            return False
        self.eval()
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
                "subject_vec": r["subject_vec"],
            }
            for r in raw_recs
        ]
        self.immune_gate.calibrate(imm_recs)
        self.immune_gate.reset_anchors_and_quarantine()
        for item_a in self.promoted_coreset:
            self.register_hygiene_anchor(item_a[0])
        for ids_e, _pl_e, _bid_e in self.episodic_buffer:
            self.register_hygiene_anchor(ids_e)
        return True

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
        eos_token_id: Optional[Union[int, Sequence[int]]] = None,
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
        max_val_tasks: int = 24,
        tasks_per_round: Union[int, str, None] = None,
        seed: int = 42,
        context_distill_fn: Optional[Callable[[int, torch.Tensor], Optional[torch.Tensor]]] = None,
        context_distill_rollouts: int = 4,
        context_distill_min_consensus: int = 1,
        context_distill_filter_fn: Optional[Callable[[torch.Tensor], bool]] = None,
        context_distill_weight: float = 0.35,
        context_distill_max_per_round: int = 16,
        prompt_batch_size: Union[int, str] = "auto",
        adaptive_zpd_rollouts: bool = True,
        zpd_probe_rollouts: int = 3,
        prefix_credit_assignment: bool = True,
        prefix_shared_weight: float = 0.25,
        contrastive_replay_capacity: int = 24,
        contrastive_replay_per_round: int = 4,
        contrastive_replay_max_age: int = 2,
        repair_prompt_fn: Optional[Callable[[int, torch.Tensor, torch.Tensor, str], Optional[torch.Tensor]]] = None,
        repair_rollouts: int = 2,
        repair_max_per_round: int = 16,
        repair_weight: float = 0.35,
        self_verify_prompt_fn: Optional[Callable[[torch.Tensor, torch.Tensor, bool], Optional[Tuple[torch.Tensor, int]]]] = None,
        self_verify_weight: float = 0.15,
        self_verify_max_per_round: int = 12,
        max_sv_label_tokens: int = 32,
    ) -> Dict[str, Any]:
        """Production GRPO Verifiable RLVR on Native ValenceShell Orbitals (FM-19, v2.1).

        - **Batched Parallel Rollouts (`B = P * G`):** generates left-padded multi-prompt rollouts
          in parallel with exact-`R` KV-cache and per-rollout EOS stopping.
        - **ZPD Adaptive Rollouts (`adaptive_zpd_rollouts`):** probes `G_probe` rollouts first,
          stopping early on mastered (`K/K`) or repeat dead-wall (`0/K`) tasks and expanding only
          informative/first-time tasks with pure stochastic Stage-2 rollouts (`include_greedy=False`).
        - **Cerebellar Error-Driven Self-Repair (`repair_prompt_fn`):** converts verifier diagnostic
          feedback on `0/K` failures into bounded self-correction attempts (filtered by
          `context_distill_filter_fn` when provided) whose passing outputs enter `scd_buffer` for
          closed-book KL-tethered distillation and final closed-book verification.
        - **Prefix-Divergence Credit Assignment (`prefix_credit_assignment`):** attenuates negative
          advantage weights on shared longest-common-prefix tokens matching a passing rollout while
          keeping premature EOS stops at full penalty weight.
        - **Hippocampal Contrastive Replay (`contrastive_replay_*`):** caches high-contrast GRPO
          groups with their Frozen-Proton `ref_lp` values for bounded off-policy reuse without
          triggering per-round `target_kl` early stops from stale entries.
        - **Free `PASS/FAIL` Self-Verification (`self_verify_prompt_fn`):** trains a strictly
          50/50-balanced, KL-tethered internal-critic signal from mixed pass/fail rollout pairs.
        - **Memory-Safe Schulman `k3` KL Tether & Held-Out Val Gate (FM-19):** caches `O(T)` token-level
          Frozen-Proton `ref_lp`, optimizes clipped surrogate + bounded `k3`, and gates myelination.
        """
        assert bool(self.proton_frozen.item()), "Call freeze_proton() before RLVR apprenticeship!"
        dev = self.embed_tokens.weight.device
        n_all = len(tasks)
        if n_all == 0:
            return {
                "tasks": 0, "train_tasks": 0, "val_tasks": 0, "effective_tasks_per_round": None,
                "effective_prompt_batch_size": 1,
                "solved_tasks": 0, "scd_attempted": 0, "scd_rescued": 0, "scd_promoted_closed": 0,
                "scd_rescue_rate": 0.0,
                "zpd_rollouts_saved": 0, "zpd_early_mastered": 0, "zpd_early_dead_routed": 0,
                "repair_attempted": 0, "repair_rescued": 0, "repair_rescue_rate": 0.0,
                "replay_groups_used": 0, "replay_buffer_size": 0, "self_verify_pairs_trained": 0,
                "orbital": None, "myelinated": False,
            }

        # Internal held-out validation split (when >= 5 tasks; capped at max_val_tasks so large datasets keep 90%+ for train!)
        if val_fraction > 0.0 and n_all >= 5:
            n_val = min(max(1, int(round(n_all * float(val_fraction)))), max(1, int(max_val_tasks)))
            train_tasks = list(tasks[:-n_val])
            val_tasks = list(tasks[-n_val:])
        else:
            train_tasks = list(tasks)
            val_tasks = []

        def _call_verifier(vfn, comp_ids: torch.Tensor) -> Tuple[bool, float, Optional[int], Optional[str]]:
            res = vfn(comp_ids)
            if len(res) >= 4:
                return bool(res[0]), float(res[1]), (None if res[2] is None else int(res[2])), (None if res[3] is None else str(res[3]))
            if len(res) >= 3:
                return bool(res[0]), float(res[1]), (None if res[2] is None else int(res[2])), None
            return bool(res[0]), float(res[1]), None, None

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
        scd_buffer: Dict[int, Tuple[torch.Tensor, int]] = {}
        total_rollouts = 0
        passed_rollouts = 0
        effective_groups = 0
        scd_attempted = 0
        scd_rescued = 0
        scd_promoted_closed = 0
        scd_task_attempts: Dict[int, int] = {}
        scd_train_counts: Dict[int, int] = {}
        scd_prompt_cache: Dict[int, Optional[torch.Tensor]] = {}
        zero_pass_streak: Dict[int, int] = {}
        zpd_rollouts_saved = 0
        zpd_early_mastered = 0
        zpd_early_dead_routed = 0
        repair_attempted = 0
        repair_rescued = 0
        repair_task_attempts: Dict[int, int] = {}
        contrastive_replay: Dict[int, Dict[str, Any]] = {}
        replay_groups_used = 0
        self_verify_pairs_trained = 0
        sv_saved_pairs: List[Tuple[Tuple[torch.Tensor, int], Tuple[torch.Tensor, int]]] = []
        has_scd_cfg = (context_distill_fn is not None and float(context_distill_weight) > 0.0)
        has_repair_cfg = (repair_prompt_fn is not None and float(repair_weight) > 0.0)
        eff_distill_w = max(
            float(context_distill_weight) if has_scd_cfg else 0.0,
            float(repair_weight) if has_repair_cfg else 0.0,
        )
        has_sv_cfg = (self_verify_prompt_fn is not None and float(self_verify_weight) > 0.0 and int(self_verify_max_per_round) >= 2)
        orb_id: Optional[int] = None
        grpo_opt: Optional[torch.optim.Optimizer] = None
        scd_opt: Optional[torch.optim.Optimizer] = None
        sv_opt: Optional[torch.optim.Optimizer] = None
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
        eos_list = (
            [int(e_id) for e_id in eos_token_id]
            if isinstance(eos_token_id, (list, tuple, set))
            else ([int(eos_token_id)] if eos_token_id is not None else [])
        )
        eos_primary = eos_list[0] if eos_list else -1
        eos_set = set(eos_list)

        def _sample_rollouts_batched(
            p_ids: torch.Tensor,
            g_cnt: int,
            temp: float,
            use_shell_override: Optional[bool] = None,
            include_greedy: bool = True,
        ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
            """FM-17: Prefill-once (B=1) + zero-copy expand_batch(G) KV-cached parallel rollouts (10x-30x faster!)."""
            p_1d = p_ids.reshape(-1).to(dev)
            p_l = int(p_1d.numel())
            eff_use_shell = (orb_id is not None) if use_shell_override is None else bool(use_shell_override)
            cur = p_1d.unsqueeze(0).expand(g_cnt, -1).clone()  # (G, p_l)
            finished = torch.zeros(g_cnt, dtype=torch.bool, device=dev)
            lps_steps: List[torch.Tensor] = []
            gen_lens = torch.zeros(g_cnt, dtype=torch.long, device=dev)

            roll_ctx_hint = min(int(self.cfg.max_seq_len), p_l + int(max_new_tokens))
            use_exact_roll_kv = (r_explore > 1 and roll_ctx_hint <= 8192)
            cache_1: Optional[RecurrentKVCache] = RecurrentKVCache.empty(self.cfg, exact_r_slots=(r_explore if use_exact_roll_kv else 1))
            cache_g: Optional[RecurrentKVCache] = None
            pre_rt_g: Optional[Dict[str, Any]] = None
            prev_nt: Optional[torch.Tensor] = None

            for t_step in range(max_new_tokens):
                if cur.size(1) >= self.cfg.max_seq_len or bool(finished.all().item()):
                    break
                if t_step == 0:
                    lg0, tel0 = self.forward(
                        p_1d.unsqueeze(0),
                        recurrence_steps=r_explore,
                        adaptive_halt=False,
                        prompt_start=0,
                        prompt_end=p_l,
                        forced_orbital=orb_id if (eff_use_shell and orb_id is not None) else None,
                        use_shell=eff_use_shell,
                        engram_dropout_override=eff_rlvr_edrop,
                        use_reflex_override=False,
                        return_telemetry=True,
                        kv_cache=cache_1,
                        last_token_only=True,
                        total_context_len=roll_ctx_hint,
                    )
                    nl0 = lg0[0, -1, :].float()  # (V,)
                    logp0 = F.log_softmax(nl0, dim=-1)
                    nt = torch.empty(g_cnt, dtype=torch.long, device=dev)
                    if include_greedy:
                        nt[0] = nl0.argmax(dim=-1)
                        if g_cnt > 1:
                            if temp > 0.0:
                                probs0 = F.softmax(nl0 / max(float(temp), 1e-4), dim=-1)
                                nt[1:] = torch.multinomial(probs0, num_samples=g_cnt - 1, replacement=True, generator=torch_gen)
                            else:
                                nt[1:] = nt[0]
                    else:
                        if temp > 0.0:
                            probs0 = F.softmax(nl0 / max(float(temp), 1e-4), dim=-1)
                            nt[:] = torch.multinomial(probs0, num_samples=g_cnt, replacement=True, generator=torch_gen)
                        else:
                            nt[:] = nl0.argmax(dim=-1)
                    step_lp = logp0[nt]
                    if max_new_tokens > 1 and cache_1 is not None:
                        cache_g = cache_1.expand_batch(g_cnt)
                        cache_1 = None
                        pre_rt_g = {
                            "route": {
                                "alpha": tel0["alpha"].expand(g_cnt, -1),
                                "alpha_0": tel0["alpha_0"].expand(g_cnt),
                                "ood_margin": tel0["ood_margin"].expand(g_cnt),
                                "state": tel0["state"],
                                "weighted_myelin": tel0["weighted_myelin"].expand(g_cnt),
                            },
                            "alpha": tel0["alpha"].expand(g_cnt, -1),
                            "engram_delta": (tel0["engram_delta"].expand(g_cnt, -1, -1) if tel0["engram_delta"] is not None else None),
                            "route_vec": tel0["route_vec"].expand(g_cnt, -1),
                        }
                else:
                    assert cache_g is not None and prev_nt is not None and pre_rt_g is not None
                    lg = self.forward(
                        prev_nt.unsqueeze(1),
                        recurrence_steps=r_explore,
                        adaptive_halt=False,
                        prompt_start=0,
                        prompt_end=p_l,
                        use_shell=eff_use_shell,
                        use_reflex_override=False,
                        kv_cache=cache_g,
                        last_token_only=True,
                        precomputed_route=pre_rt_g,
                        total_context_len=roll_ctx_hint,
                    )
                    nl = lg[:, -1, :].float()  # (G, V)
                    logp_all = F.log_softmax(nl, dim=-1)
                    nt = torch.empty(g_cnt, dtype=torch.long, device=dev)
                    if include_greedy:
                        nt[0] = nl[0].argmax(dim=-1)
                        if g_cnt > 1:
                            if temp > 0.0:
                                probs = F.softmax(nl[1:] / max(float(temp), 1e-4), dim=-1)
                                nt[1:] = torch.multinomial(probs, num_samples=1, generator=torch_gen).squeeze(-1)
                            else:
                                nt[1:] = nl[1:].argmax(dim=-1)
                    else:
                        if temp > 0.0:
                            probs = F.softmax(nl / max(float(temp), 1e-4), dim=-1)
                            nt[:] = torch.multinomial(probs, num_samples=1, generator=torch_gen).squeeze(-1)
                        else:
                            nt[:] = nl.argmax(dim=-1)
                    if eos_primary >= 0:
                        nt = torch.where(finished, torch.full_like(nt, eos_primary), nt)
                    step_lp = logp_all.gather(1, nt.unsqueeze(1)).squeeze(1)

                lps_steps.append(step_lp)
                gen_lens = gen_lens + (~finished).long()
                cur = torch.cat([cur, nt.unsqueeze(1)], dim=1)
                prev_nt = nt
                if eos_set:
                    is_eos = torch.zeros_like(finished)
                    for e_id in eos_set:
                        is_eos = is_eos | (nt == e_id)
                    finished = finished | is_eos

            seqs_out: List[torch.Tensor] = []
            lps_out: List[torch.Tensor] = []
            lp_mat = torch.stack(lps_steps, dim=1) if lps_steps else torch.zeros(g_cnt, 0, device=dev)
            for k_i in range(g_cnt):
                gl = int(gen_lens[k_i].item())
                seqs_out.append(cur[k_i, : p_l + gl].detach().cpu())
                lps_out.append(lp_mat[k_i, :gl].detach().cpu())
            return seqs_out, lps_out

        def _sample_rollouts_multi(
            p_ids_list: Sequence[torch.Tensor],
            g_cnt: int,
            temp: float,
            use_shell_override: Optional[bool] = None,
            rv_list: Optional[Sequence[torch.Tensor]] = None,
            include_greedy: bool = True,
        ) -> List[Tuple[List[torch.Tensor], List[torch.Tensor]]]:
            """Hardware-adaptive bit-exact left-padded parallel multi-prompt rollout decoder (`P` prompts x `G` rollouts!)."""
            n_p = len(p_ids_list)
            if n_p == 0:
                return []
            if n_p == 1:
                return [_sample_rollouts_batched(p_ids_list[0], g_cnt, temp, use_shell_override=use_shell_override, include_greedy=include_greedy)]

            p_cpus = [p.reshape(-1).detach().cpu().long() for p in p_ids_list]
            p_lens = [int(p.numel()) for p in p_cpus]
            l_max = max(p_lens)
            eff_new = min(int(max_new_tokens), max(0, int(self.cfg.max_seq_len) - l_max))
            if eff_new <= 0 or l_max > 4096 or min(p_lens) < 1:
                return [_sample_rollouts_batched(p, g_cnt, temp, use_shell_override=use_shell_override, include_greedy=include_greedy) for p in p_cpus]

            eff_use_shell = (orb_id is not None) if use_shell_override is None else bool(use_shell_override)
            pad_tok = eos_primary if (0 <= eos_primary < self.cfg.vocab_size) else 0

            def _run_multi_batch() -> List[Tuple[List[torch.Tensor], List[torch.Tensor]]]:
                pads = [l_max - pl for pl in p_lens]
                has_pad = any(pd > 0 for pd in pads)
                inp_p = torch.full((n_p, l_max), pad_tok, dtype=torch.long, device=dev)
                pos_p = torch.zeros((n_p, l_max), dtype=torch.long, device=dev)
                valid_k_p = torch.zeros((n_p, l_max), dtype=torch.bool, device=dev)
                for pi, (p_cpu, pl_i, pad_i) in enumerate(zip(p_cpus, p_lens, pads)):
                    inp_p[pi, pad_i:] = p_cpu.to(dev)
                    pos_p[pi, pad_i:] = torch.arange(pl_i, device=dev, dtype=torch.long)
                    valid_k_p[pi, pad_i:] = True

                m_dtype = self.embed_tokens.weight.dtype
                neg_inf = torch.finfo(m_dtype).min if m_dtype.is_floating_point else -1e9
                if has_pad:
                    # 8-aligned additive bias unlocks CUDA mem_efficient_sdp (O(L) VRAM vs O(L^2) bool math_sdp!)
                    pad_k_pre = ((l_max + 7) // 8) * 8
                    q_idx = torch.arange(l_max, device=dev).unsqueeze(1)
                    k_idx = torch.arange(l_max, device=dev).unsqueeze(0)
                    pm_bool = (((k_idx <= q_idx).unsqueeze(0) & valid_k_p.unsqueeze(1)) | (k_idx == q_idx).unsqueeze(0)).unsqueeze(1)
                    pm_full = torch.full((n_p, 1, l_max, pad_k_pre), neg_inf, dtype=m_dtype, device=dev)
                    pm_full[:, :, :, :l_max] = torch.where(pm_bool, torch.zeros(1, device=dev, dtype=m_dtype), torch.full((1,), neg_inf, device=dev, dtype=m_dtype))
                    prefill_mask: Optional[torch.Tensor] = pm_full[:, :, :, :l_max]
                else:
                    prefill_mask = None

                roll_ctx_hint = min(int(self.cfg.max_seq_len), l_max + eff_new)
                use_exact_roll_kv = (r_explore > 1 and roll_ctx_hint <= 8192)
                cache_p: Optional[RecurrentKVCache] = RecurrentKVCache.empty(self.cfg, exact_r_slots=(r_explore if use_exact_roll_kv else 1))

                if eff_use_shell and orb_id is not None and self.active_mask.any():
                    if rv_list is not None and len(rv_list) == n_p:
                        rv_b = torch.stack([r.to(dev) for r in rv_list], dim=0)
                    else:
                        rv_b = torch.stack(
                            [self._extract_prompt_route_and_tokens(p_cpu, prompt_end=int(p_cpu.numel()))[0] for p_cpu in p_cpus],
                            dim=0,
                        ).to(dev)
                    rt_p = self._route_native(rv_b, forced_orbital=orb_id, is_training=False)
                    eng_emb = self.engram.fetch_embedding(
                        rv_b,
                        rt_p["alpha"],
                        engram_dropout=eff_rlvr_edrop,
                        training=False,
                        require_seen_gate=True,
                        min_head_matches=max(2, self.cfg.engram_heads // 4),
                    )
                    eng_d = self.engram_to_model(eng_emb.to(self.engram_to_model.weight.dtype)).float().unsqueeze(1)
                    pre_rt_p: Dict[str, Any] = {
                        "route": rt_p,
                        "alpha": rt_p["alpha"],
                        "engram_delta": eng_d,
                        "route_vec": rv_b,
                    }
                else:
                    zero_rt = {
                        "alpha": torch.zeros(n_p, self.cfg.max_branches, device=dev, dtype=torch.float32),
                        "alpha_0": torch.ones(n_p, device=dev, dtype=torch.float32),
                        "ood_margin": torch.full((n_p,), -1.0, device=dev, dtype=torch.float32),
                        "state": "proton_fallback",
                        "weighted_myelin": torch.zeros(n_p, device=dev, dtype=torch.float32),
                    }
                    pre_rt_p = {
                        "route": zero_rt,
                        "alpha": zero_rt["alpha"],
                        "engram_delta": None,
                        "route_vec": torch.zeros(n_p, self.cfg.d_route, device=dev, dtype=torch.float32),
                    }

                b_pg = n_p * g_cnt
                finished = torch.zeros(b_pg, dtype=torch.bool, device=dev)
                gen_lens = torch.zeros(b_pg, dtype=torch.long, device=dev)
                gen_cols: List[torch.Tensor] = []
                lps_steps: List[torch.Tensor] = []

                sample_mask = torch.ones(b_pg, dtype=torch.bool, device=dev)
                if include_greedy:
                    sample_mask[::g_cnt] = False

                cache_pg: Optional[RecurrentKVCache] = None
                pre_rt_pg: Optional[Dict[str, Any]] = None
                full_dec_mask: Optional[torch.Tensor] = None
                base_pos_pg: Optional[torch.Tensor] = None
                prev_nt: Optional[torch.Tensor] = None

                for t_step in range(eff_new):
                    if bool(finished.all().item()):
                        break
                    if t_step == 0:
                        lg0 = self.forward(
                            inp_p,
                            recurrence_steps=r_explore,
                            adaptive_halt=False,
                            use_shell=eff_use_shell,
                            use_reflex_override=False,
                            kv_cache=cache_p,
                            last_token_only=True,
                            precomputed_route=pre_rt_p,
                            total_context_len=roll_ctx_hint,
                            position_ids=(pos_p if has_pad else None),
                            attn_mask=prefill_mask,
                        )
                        nl0 = lg0[:, -1, :].float()  # (P, V)
                        logp0 = F.log_softmax(nl0, dim=-1)
                        nt_greedy = nl0.argmax(dim=-1)  # (P,)
                        nt_2d = nt_greedy.unsqueeze(1).expand(n_p, g_cnt).clone()
                        if temp > 0.0:
                            probs0 = F.softmax(nl0 / max(float(temp), 1e-4), dim=-1)
                            if include_greedy:
                                if g_cnt > 1:
                                    nt_2d[:, 1:] = torch.multinomial(probs0, num_samples=g_cnt - 1, replacement=True, generator=torch_gen)
                            else:
                                nt_2d = torch.multinomial(probs0, num_samples=g_cnt, replacement=True, generator=torch_gen)
                        nt = nt_2d.reshape(b_pg)
                        step_lp = logp0.repeat_interleave(g_cnt, dim=0).gather(1, nt.unsqueeze(1)).squeeze(1)

                        if eff_new > 1 and cache_p is not None:
                            cache_pg = cache_p.repeat_interleave_batch(g_cnt)
                            cache_p = None
                            rt_base = pre_rt_p["route"]
                            pre_rt_pg = {
                                "route": {
                                    "alpha": rt_base["alpha"].repeat_interleave(g_cnt, dim=0),
                                    "alpha_0": rt_base["alpha_0"].repeat_interleave(g_cnt, dim=0),
                                    "ood_margin": rt_base["ood_margin"].repeat_interleave(g_cnt, dim=0),
                                    "state": rt_base["state"],
                                    "weighted_myelin": rt_base["weighted_myelin"].repeat_interleave(g_cnt, dim=0),
                                },
                                "alpha": pre_rt_p["alpha"].repeat_interleave(g_cnt, dim=0),
                                "engram_delta": (
                                    pre_rt_p["engram_delta"].repeat_interleave(g_cnt, dim=0)
                                    if pre_rt_p["engram_delta"] is not None
                                    else None
                                ),
                                "route_vec": pre_rt_p["route_vec"].repeat_interleave(g_cnt, dim=0),
                            }
                            if has_pad:
                                pad_k_dec = ((l_max + eff_new + 7) // 8) * 8
                                full_dec_mask = torch.zeros((b_pg, 1, 1, pad_k_dec), dtype=m_dtype, device=dev)
                                for pi, pad_i in enumerate(pads):
                                    if pad_i > 0:
                                        full_dec_mask[pi * g_cnt : (pi + 1) * g_cnt, 0, 0, :pad_i] = neg_inf
                                base_pos_pg = torch.tensor(p_lens, dtype=torch.long, device=dev).repeat_interleave(g_cnt).unsqueeze(1)
                    else:
                        assert cache_pg is not None and prev_nt is not None and pre_rt_pg is not None
                        dec_m = None if full_dec_mask is None else full_dec_mask[:, :, :, : l_max + t_step]
                        pos_s = None if base_pos_pg is None else (base_pos_pg + (t_step - 1))
                        lg = self.forward(
                            prev_nt.unsqueeze(1),
                            recurrence_steps=r_explore,
                            adaptive_halt=False,
                            use_shell=eff_use_shell,
                            use_reflex_override=False,
                            kv_cache=cache_pg,
                            last_token_only=True,
                            precomputed_route=pre_rt_pg,
                            total_context_len=roll_ctx_hint,
                            position_ids=pos_s,
                            attn_mask=dec_m,
                        )
                        nl = lg[:, -1, :].float()  # (P*G, V)
                        logp_all = F.log_softmax(nl, dim=-1)
                        nt = nl.argmax(dim=-1)
                        if ((g_cnt > 1) or (not include_greedy)) and temp > 0.0:
                            probs_s = F.softmax(nl[sample_mask] / max(float(temp), 1e-4), dim=-1)
                            nt[sample_mask] = torch.multinomial(probs_s, num_samples=1, generator=torch_gen).squeeze(-1)
                        if eos_primary >= 0:
                            nt = torch.where(finished, torch.full_like(nt, eos_primary), nt)
                        step_lp = logp_all.gather(1, nt.unsqueeze(1)).squeeze(1)

                    lps_steps.append(step_lp)
                    gen_lens = gen_lens + (~finished).long()
                    gen_cols.append(nt)
                    prev_nt = nt
                    if eos_set:
                        is_eos = torch.zeros_like(finished)
                        for e_id in eos_set:
                            is_eos = is_eos | (nt == e_id)
                        finished = finished | is_eos

                gen_mat = torch.stack(gen_cols, dim=1).detach().cpu() if gen_cols else torch.zeros((b_pg, 0), dtype=torch.long)
                lp_mat = torch.stack(lps_steps, dim=1).detach().cpu() if lps_steps else torch.zeros((b_pg, 0), dtype=torch.float32)
                gl_cpu = gen_lens.detach().cpu().tolist()
                out_all: List[Tuple[List[torch.Tensor], List[torch.Tensor]]] = []
                for pi, p_cpu in enumerate(p_cpus):
                    seqs_i: List[torch.Tensor] = []
                    lps_i: List[torch.Tensor] = []
                    for k_i in range(g_cnt):
                        idx_b = pi * g_cnt + k_i
                        gl = int(gl_cpu[idx_b])
                        seqs_i.append(torch.cat([p_cpu, gen_mat[idx_b, :gl]], dim=0))
                        lps_i.append(lp_mat[idx_b, :gl])
                    out_all.append((seqs_i, lps_i))
                return out_all

            oom_hit = False
            res_multi: Optional[List[Tuple[List[torch.Tensor], List[torch.Tensor]]]] = None
            try:
                res_multi = _run_multi_batch()
            except torch.cuda.OutOfMemoryError:
                oom_hit = True
            if oom_hit or res_multi is None:
                # Runs strictly OUTSIDE except so inner helper frame + batched KV-cache are 100% freed first!
                gc.collect()
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                return [_sample_rollouts_batched(p, g_cnt, temp, use_shell_override=use_shell_override, include_greedy=include_greedy) for p in p_cpus]
            return res_multi

        eff_prompt_bs_max = 1

        g_size = max(2, int(n_rollouts))
        r_total = max(1, int(n_rounds))
        if isinstance(tasks_per_round, str):
            assert tasks_per_round.lower() == "auto", f"Unknown tasks_per_round={tasks_per_round!r}; expected int, 'auto', or None"
            if len(train_tasks) <= 32 or r_total == 1:
                eff_tasks_per_round: Optional[int] = None
            else:
                # 75% of each round after round 0 visits unsolved tasks -> guarantees ~100% pass coverage across n_rounds!
                cov_denom = 1.0 + 0.75 * float(r_total - 1)
                eff_tasks_per_round = max(24, min(96, int(math.ceil(len(train_tasks) / cov_denom))))
        else:
            eff_tasks_per_round = int(tasks_per_round) if tasks_per_round is not None else None

        def _cap_closed_seq(p_ids_cpu: torch.Tensor, comp_ids_raw: torch.Tensor, span_cap: Optional[int]) -> torch.Tensor:
            """Guarantee closed-book (prompt + completion) never exceeds self.cfg.max_seq_len even with EOS appended."""
            p_flat = p_ids_cpu.reshape(-1)
            p_l_loc = int(p_flat.numel())
            max_comp = max(1, int(self.cfg.max_seq_len) - p_l_loc)
            if span_cap is not None:
                kept = comp_ids_raw[: min(max_comp, max(1, int(span_cap)))].detach().cpu()
                if eos_primary >= 0 and (kept.numel() == 0 or int(kept[-1].item()) not in eos_set):
                    if kept.numel() >= max_comp and max_comp > 1:
                        kept = kept[: max_comp - 1]
                    if kept.numel() < max_comp:
                        kept = torch.cat([kept, torch.tensor([eos_primary], dtype=torch.long)])
            else:
                kept = comp_ids_raw[:max_comp].detach().cpu()
            return torch.cat([p_flat, kept], dim=0)

        visit_counts = [0] * len(train_tasks)
        for rd in range(r_total):
            self.eval()
            # Keep records grouped by prompt so every minibatch preserves exact zero-mean group advantage cancellation!
            # Tuple: (t_idx, priority, [(g_k, pl_k, lp_k, adv_k, tok_w_k), ...])
            prompt_group_entries: List[Tuple[int, float, List[Tuple[torch.Tensor, int, torch.Tensor, float, Optional[torch.Tensor]]]]] = []
            sv_round_pairs: List[Tuple[Tuple[torch.Tensor, int], Tuple[torch.Tensor, int]]] = []
            scd_round_used = 0
            repair_round_used = 0
            rd_rews: List[float] = []
            rd_passes = 0

            # Optional mini-epoch sampling when train_tasks is large (200..400 real HF tasks!):
            # prioritizes least-visited unsolved tasks (75%) + review of solved tasks (25%) for guaranteed 100% pass coverage!
            if eff_tasks_per_round is not None and eff_tasks_per_round < len(train_tasks):
                k_rd = max(2, eff_tasks_per_round)
                unsolved_idxs = [i for i in range(len(train_tasks)) if i not in solved_map]
                solved_idxs = [i for i in range(len(train_tasks)) if i in solved_map]
                unsolved_idxs.sort(key=lambda idx_u: (visit_counts[idx_u], rng_py.random()))
                rng_py.shuffle(solved_idxs)
                n_sol_rev = min(len(solved_idxs), max(0, k_rd // 4))
                n_unsol = min(len(unsolved_idxs), k_rd - n_sol_rev)
                rd_task_indices = unsolved_idxs[:n_unsol] + solved_idxs[:n_sol_rev]
                if len(rd_task_indices) < k_rd:
                    rem = [i for i in range(len(train_tasks)) if i not in set(rd_task_indices)]
                    rem.sort(key=lambda idx_r: (visit_counts[idx_r], rng_py.random()))
                    rd_task_indices.extend(rem[: k_rd - len(rd_task_indices)])
                rng_py.shuffle(rd_task_indices)
            else:
                rd_task_indices = list(range(len(train_tasks)))
                rng_py.shuffle(rd_task_indices)

            with torch.no_grad():
                # Filter valid prompts and sort by prompt length so parallel chunks have <3% left-padding overhead!
                valid_rd = [
                    t_idx for t_idx in rd_task_indices
                    if 1 <= int(train_tasks[t_idx][0].numel()) < self.cfg.max_seq_len
                ]
                valid_rd.sort(key=lambda ti: int(train_tasks[ti][0].numel()))
                # Collect ALL eligible dead 0/K tasks uniformly before enforcing per-round Repair / SCD budgets
                # (prevents length-sorting from starving longer/harder prompts!)
                repair_candidates: List[Tuple[int, torch.Tensor, Any, List[torch.Tensor], List[torch.Tensor], List[float], List[bool], List[Optional[int]], List[Optional[str]], torch.Tensor, str]] = []
                scd_candidates: List[Tuple[int, torch.Tensor, Any, List[torch.Tensor], List[torch.Tensor], List[float], List[bool], List[Optional[int]]]] = []

                def _is_scd_eligible(ti_check: int) -> bool:
                    return (
                        has_scd_cfg
                        and int(context_distill_max_per_round) > 0
                        and (ti_check not in solved_map)
                        and (ti_check not in scd_buffer)
                        and (scd_task_attempts.get(ti_check, 0) < 2)
                    )

                def _emit_grpo_group(
                    t_idx_g: int,
                    p_len_g: int,
                    r_seqs: List[torch.Tensor],
                    r_lps: List[torch.Tensor],
                    r_rews: List[float],
                    r_passed: List[bool],
                    r_ends: List[Optional[int]],
                ) -> None:
                    nonlocal effective_groups
                    r_t = torch.tensor(r_rews, dtype=torch.float32)
                    r_std = float(r_t.std(unbiased=False).item())
                    if r_std > 1e-5:
                        effective_groups += 1
                        advs = (r_t - r_t.mean()) / (r_std + 1e-4)
                        any_p = any(r_passed)
                        all_p = all(r_passed)
                        if not any_p:
                            advs = advs * 0.25
                        use_prefix_w = (
                            bool(prefix_credit_assignment)
                            and any_p
                            and (not all_p)
                            and float(prefix_shared_weight) < 1.0
                        )
                        pass_tok_lists: List[List[int]] = []
                        if use_prefix_w:
                            for g_p, lp_p, ps_p, e_p in zip(r_seqs, r_lps, r_passed, r_ends):
                                if not ps_p:
                                    continue
                                sp_p = e_p if e_p is not None else verified_span_tokens
                                kn_p = min(int(lp_p.numel()), max(1, int(sp_p))) if sp_p is not None else int(lp_p.numel())
                                if kn_p > 0:
                                    pass_tok_lists.append(g_p[p_len_g : p_len_g + kn_p].tolist())
                        shared_w_val = max(0.0, min(1.0, float(prefix_shared_weight)))
                        grp_recs: List[Tuple[torch.Tensor, int, torch.Tensor, float, Optional[torch.Tensor]]] = []
                        for g_k, lp_k, a_k, ps_k, e_k in zip(r_seqs, r_lps, advs.tolist(), r_passed, r_ends):
                            span_k = e_k if e_k is not None else verified_span_tokens
                            if span_k is not None:
                                keep_n = min(int(lp_k.numel()), max(1, int(span_k)))
                                g_k = g_k[: p_len_g + keep_n]
                                lp_k = lp_k[:keep_n]
                            n_lp_k = int(lp_k.numel())
                            if n_lp_k > 0:
                                tok_w_k: Optional[torch.Tensor] = None
                                if use_prefix_w and (not ps_k) and float(a_k) < 0.0 and n_lp_k >= 8 and pass_tok_lists:
                                    comp_toks = g_k[p_len_g : p_len_g + n_lp_k].tolist()
                                    best_lcp = 0
                                    for pt_l in pass_tok_lists:
                                        lim_l = min(n_lp_k, len(pt_l))
                                        lcp_i = 0
                                        while lcp_i < lim_l and comp_toks[lcp_i] == pt_l[lcp_i]:
                                            lcp_i += 1
                                        if lcp_i > best_lcp:
                                            best_lcp = lcp_i
                                    if best_lcp >= 2:
                                        w_t = torch.ones(n_lp_k, dtype=torch.float32)
                                        w_t[: min(best_lcp, n_lp_k)] = shared_w_val
                                        # Guard premature EOS stop from escaping negative penalty!
                                        if best_lcp >= n_lp_k and eos_set and int(comp_toks[-1]) in eos_set:
                                            w_t[-1] = 1.0
                                        tok_w_k = w_t
                                grp_recs.append((g_k, p_len_g, lp_k, float(a_k), tok_w_k))
                        if grp_recs:
                            prio = r_std * (1.5 if (any_p and not all_p) else 0.75)
                            prompt_group_entries.append((t_idx_g, prio, grp_recs))

                def _finalize_task_rollouts(
                    t_idx: int,
                    roll_seqs: List[torch.Tensor],
                    roll_lps: List[torch.Tensor],
                    roll_rews: List[float],
                    roll_passed: List[bool],
                    roll_ends: List[Optional[int]],
                    roll_fbs: List[Optional[str]],
                ) -> None:
                    nonlocal scd_promoted_closed
                    if not roll_rews:
                        return
                    prompt_ids, verify_fn = train_tasks[t_idx]
                    p_len = int(prompt_ids.numel())
                    any_pass = any(roll_passed)
                    r_std_all = float(torch.tensor(roll_rews, dtype=torch.float32).std(unbiased=False).item())
                    if (not any_pass) and r_std_all <= 1e-5:
                        zero_pass_streak[t_idx] = zero_pass_streak.get(t_idx, 0) + 1
                    else:
                        zero_pass_streak[t_idx] = 0

                    best_k, best_r = -1, -1e9
                    for k_i, (ps_k, rw_k) in enumerate(zip(roll_passed, roll_rews)):
                        if ps_k and rw_k > best_r:
                            best_r, best_k = rw_k, k_i
                    best_fail_k, best_fail_score = -1, (-1e9, -1)
                    for k_i, (ps_k, rw_k, fb_k) in enumerate(zip(roll_passed, roll_rews, roll_fbs)):
                        if not ps_k:
                            sc_f = (rw_k, 1 if (fb_k and fb_k.strip()) else 0)
                            if sc_f > best_fail_score:
                                best_fail_score, best_fail_k = sc_f, k_i

                    if best_k >= 0:
                        g_best = roll_seqs[best_k]
                        span_cap = roll_ends[best_k] if roll_ends[best_k] is not None else verified_span_tokens
                        trimmed = _cap_closed_seq(prompt_ids.detach().cpu(), g_best[p_len:], span_cap)
                        solved_map[t_idx] = (trimmed, p_len)
                        if t_idx in scd_buffer:
                            scd_buffer.pop(t_idx, None)
                            scd_promoted_closed += 1
                        if has_sv_cfg and best_fail_k >= 0:
                            pass_comp = g_best[p_len:].detach().cpu()
                            fail_comp = roll_seqs[best_fail_k][p_len:].detach().cpu()
                            pos_sv = self_verify_prompt_fn(prompt_ids.detach().cpu(), pass_comp, True)
                            neg_sv = self_verify_prompt_fn(prompt_ids.detach().cpu(), fail_comp, False)
                            if pos_sv is not None and neg_sv is not None:
                                ps_seq, ps_pl = pos_sv
                                ng_seq, ng_pl = neg_sv
                                ps_seq = ps_seq.reshape(-1).detach().cpu().long()
                                ng_seq = ng_seq.reshape(-1).detach().cpu().long()
                                if (
                                    1 <= int(ps_pl) < int(ps_seq.numel()) <= self.cfg.max_seq_len
                                    and 1 <= int(ng_pl) < int(ng_seq.numel()) <= self.cfg.max_seq_len
                                    and (int(ps_seq.numel()) - int(ps_pl)) <= int(max_sv_label_tokens)
                                    and (int(ng_seq.numel()) - int(ng_pl)) <= int(max_sv_label_tokens)
                                    and (int(ps_pl) != int(ng_pl) or not torch.equal(ps_seq[: int(ps_pl)], ng_seq[: int(ng_pl)]))
                                ):
                                    sv_round_pairs.append(((ps_seq, int(ps_pl)), (ng_seq, int(ng_pl))))
                        _emit_grpo_group(t_idx, p_len, roll_seqs, roll_lps, roll_rews, roll_passed, roll_ends)
                    elif (
                        has_repair_cfg
                        and int(repair_max_per_round) > 0
                        and (t_idx not in solved_map)
                        and (t_idx not in scd_buffer)
                        and (repair_task_attempts.get(t_idx, 0) < 2)
                        and best_fail_k >= 0
                    ):
                        fail_comp = roll_seqs[best_fail_k][p_len:].detach().cpu()
                        fail_fb = roll_fbs[best_fail_k] or ""
                        repair_candidates.append((t_idx, prompt_ids, verify_fn, roll_seqs, roll_lps, roll_rews, roll_passed, roll_ends, roll_fbs, fail_comp, fail_fb))
                    elif _is_scd_eligible(t_idx):
                        scd_candidates.append((t_idx, prompt_ids, verify_fn, roll_seqs, roll_lps, roll_rews, roll_passed, roll_ends))
                    else:
                        _emit_grpo_group(t_idx, p_len, roll_seqs, roll_lps, roll_rews, roll_passed, roll_ends)

                def _collect_rollout_evals(
                    t_idx: int,
                    b_seqs: List[torch.Tensor],
                    b_lps: List[torch.Tensor],
                ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[float], List[bool], List[Optional[int]], List[Optional[str]]]:
                    nonlocal total_rollouts, passed_rollouts, rd_passes
                    prompt_ids, verify_fn = train_tasks[t_idx]
                    p_len = int(prompt_ids.numel())
                    r_seqs: List[torch.Tensor] = []
                    r_lps: List[torch.Tensor] = []
                    r_rews: List[float] = []
                    r_passed: List[bool] = []
                    r_ends: List[Optional[int]] = []
                    r_fbs: List[Optional[str]] = []
                    for gen_ids, old_lps in zip(b_seqs, b_lps):
                        total_rollouts += 1
                        comp_ids = gen_ids[p_len:]
                        if comp_ids.numel() < 1:
                            continue
                        passed, rew, end_idx, fb_str = _call_verifier(verify_fn, comp_ids)
                        rd_rews.append(rew)
                        if passed:
                            passed_rollouts += 1
                            rd_passes += 1
                        r_seqs.append(gen_ids)
                        r_lps.append(old_lps)
                        r_rews.append(rew)
                        r_passed.append(passed)
                        r_ends.append(end_idx)
                        r_fbs.append(fb_str)
                    return r_seqs, r_lps, r_rews, r_passed, r_ends, r_fbs

                use_zpd = bool(adaptive_zpd_rollouts) and g_size >= 4
                if use_zpd:
                    g_probe = min(max(2, int(zpd_probe_rollouts)), g_size - 2) if g_size >= 5 else 2
                    g_rem = g_size - g_probe
                else:
                    g_probe = g_size
                    g_rem = 0

                zpd_expand_queue: List[Tuple[int, List[torch.Tensor], List[torch.Tensor], List[float], List[bool], List[Optional[int]], List[Optional[str]]]] = []
                rd_pos = 0
                while rd_pos < len(valid_rd):
                    if isinstance(prompt_batch_size, str):
                        assert prompt_batch_size.lower() == "auto", f"Unknown prompt_batch_size={prompt_batch_size!r}"
                        max_p_win = max(1, 48 // g_probe)
                        probe_end = min(len(valid_rd), rd_pos + max_p_win)
                        l_probe = int(train_tasks[valid_rd[probe_end - 1]][0].numel())
                        ctx_probe = min(int(self.cfg.max_seq_len), l_probe + int(max_new_tokens))
                        use_ex_p = (r_explore > 1 and ctx_probe <= 8192)
                        p_bs = self._auto_parallel_prompt_batch(
                            group_size=g_probe, max_total_len=ctx_probe, r_steps=r_explore, use_exact_kv=use_ex_p, max_total_seqs=48,
                        )
                    else:
                        p_bs = max(1, int(prompt_batch_size))
                    eff_prompt_bs_max = max(eff_prompt_bs_max, p_bs)

                    chunk_idxs = valid_rd[rd_pos : rd_pos + p_bs]
                    rd_pos += len(chunk_idxs)
                    chunk_prompts = [train_tasks[ti][0] for ti in chunk_idxs]
                    chunk_rvs = [train_prompt_rv_map[ti] for ti in chunk_idxs] if all(ti in train_prompt_rv_map for ti in chunk_idxs) else None

                    batch_out = _sample_rollouts_multi(
                        chunk_prompts, g_probe, temperature, use_shell_override=None, rv_list=chunk_rvs, include_greedy=True
                    )
                    for t_idx, (b_seqs, b_lps) in zip(chunk_idxs, batch_out):
                        visit_counts[t_idx] += 1
                        r_seqs, r_lps, r_rews, r_passed, r_ends, r_fbs = _collect_rollout_evals(t_idx, b_seqs, b_lps)
                        if not r_rews:
                            continue
                        if use_zpd and g_rem > 0:
                            r_std_p = float(torch.tensor(r_rews, dtype=torch.float32).std(unbiased=False).item())
                            all_pass_p = all(r_passed)
                            no_pass_p = not any(r_passed)
                            if all_pass_p and r_std_p <= 1e-5:
                                # Early mastered: save g_rem rollouts!
                                zpd_early_mastered += 1
                                zpd_rollouts_saved += g_rem
                                _finalize_task_rollouts(t_idx, r_seqs, r_lps, r_rews, r_passed, r_ends, r_fbs)
                            elif (
                                no_pass_p
                                and r_std_p <= 1e-5
                                and zero_pass_streak.get(t_idx, 0) >= (1 if (has_repair_cfg or has_scd_cfg) else 2)
                            ):
                                # Confirmed repeat dead wall: save g_rem rollouts & route straight to Repair / SCD!
                                zpd_early_dead_routed += 1
                                zpd_rollouts_saved += g_rem
                                _finalize_task_rollouts(t_idx, r_seqs, r_lps, r_rews, r_passed, r_ends, r_fbs)
                            else:
                                zpd_expand_queue.append((t_idx, r_seqs, r_lps, r_rews, r_passed, r_ends, r_fbs))
                        else:
                            _finalize_task_rollouts(t_idx, r_seqs, r_lps, r_rews, r_passed, r_ends, r_fbs)

                # ZPD Stage 2: expand ONLY borderline / first-time tasks with pure stochastic rollouts (include_greedy=False!)
                if zpd_expand_queue:
                    zpd_expand_queue.sort(key=lambda item: int(train_tasks[item[0]][0].numel()))
                    z_pos = 0
                    while z_pos < len(zpd_expand_queue):
                        if isinstance(prompt_batch_size, str):
                            max_z_win = max(1, 48 // g_rem)
                            probe_z = min(len(zpd_expand_queue), z_pos + max_z_win)
                            l_zp = int(train_tasks[zpd_expand_queue[probe_z - 1][0]][0].numel())
                            ctx_zp = min(int(self.cfg.max_seq_len), l_zp + int(max_new_tokens))
                            use_ex_z = (r_explore > 1 and ctx_zp <= 8192)
                            z_bs = self._auto_parallel_prompt_batch(
                                group_size=g_rem, max_total_len=ctx_zp, r_steps=r_explore, use_exact_kv=use_ex_z, max_total_seqs=48,
                            )
                        else:
                            z_bs = max(1, int(prompt_batch_size))
                        z_chunk = zpd_expand_queue[z_pos : z_pos + z_bs]
                        z_pos += len(z_chunk)
                        z_idxs = [it[0] for it in z_chunk]
                        z_prompts = [train_tasks[ti][0] for ti in z_idxs]
                        z_rvs = [train_prompt_rv_map[ti] for ti in z_idxs] if all(ti in train_prompt_rv_map for ti in z_idxs) else None
                        z_out = _sample_rollouts_multi(
                            z_prompts, g_rem, temperature, use_shell_override=None, rv_list=z_rvs, include_greedy=False
                        )
                        for (t_idx, r_seqs, r_lps, r_rews, r_passed, r_ends, r_fbs), (b_seqs2, b_lps2) in zip(z_chunk, z_out):
                            r_seqs2, r_lps2, r_rews2, r_passed2, r_ends2, r_fbs2 = _collect_rollout_evals(t_idx, b_seqs2, b_lps2)
                            _finalize_task_rollouts(
                                t_idx,
                                r_seqs + r_seqs2,
                                r_lps + r_lps2,
                                r_rews + r_rews2,
                                r_passed + r_passed2,
                                r_ends + r_ends2,
                                r_fbs + r_fbs2,
                            )

                # Cerebellar Error-Driven Self-Repair: uniform selection (zero length bias!),
                # repaired wins enter scd_buffer for closed-book reverse-KL distillation + final closed-book verification!
                min_gen_room = min(int(max_new_tokens), 64)
                repair_pending: List[Tuple[int, torch.Tensor, Any, torch.Tensor, List[torch.Tensor], List[torch.Tensor], List[float], List[bool], List[Optional[int]]]] = []
                if repair_candidates:
                    rng_py.shuffle(repair_candidates)
                    for t_idx, prompt_ids, verify_fn, r_seqs, r_lps, r_rews, r_passed, r_ends, _r_fbs, fail_comp, fail_fb in repair_candidates:
                        p_len = int(prompt_ids.numel())
                        if repair_round_used < int(repair_max_per_round) and repair_prompt_fn is not None:
                            raw_rp = repair_prompt_fn(t_idx, prompt_ids, fail_comp, fail_fb)
                            if raw_rp is not None:
                                rep_p = raw_rp.reshape(-1).detach().cpu().long()
                                if 1 <= int(rep_p.numel()) and (int(rep_p.numel()) + min_gen_room <= self.cfg.max_seq_len):
                                    repair_round_used += 1
                                    repair_attempted += 1
                                    repair_task_attempts[t_idx] = repair_task_attempts.get(t_idx, 0) + 1
                                    repair_pending.append((t_idx, prompt_ids, verify_fn, rep_p, r_seqs, r_lps, r_rews, r_passed, r_ends))
                                    continue
                        if _is_scd_eligible(t_idx):
                            scd_candidates.append((t_idx, prompt_ids, verify_fn, r_seqs, r_lps, r_rews, r_passed, r_ends))
                        else:
                            _emit_grpo_group(t_idx, p_len, r_seqs, r_lps, r_rews, r_passed, r_ends)

                if repair_pending:
                    repair_pending.sort(key=lambda item: int(item[3].numel()))
                    g_rep = max(1, int(repair_rollouts))
                    rep_temp = max(float(temperature), 0.45) if g_rep > 1 else 0.0
                    rp_pos = 0
                    while rp_pos < len(repair_pending):
                        if isinstance(prompt_batch_size, str):
                            max_rp_win = max(1, 48 // g_rep)
                            probe_rp = min(len(repair_pending), rp_pos + max_rp_win)
                            l_rp = int(repair_pending[probe_rp - 1][3].numel())
                            ctx_rp = min(int(self.cfg.max_seq_len), l_rp + int(max_new_tokens))
                            use_ex_rp = (r_explore > 1 and ctx_rp <= 8192)
                            rp_bs = self._auto_parallel_prompt_batch(
                                group_size=g_rep, max_total_len=ctx_rp, r_steps=r_explore, use_exact_kv=use_ex_rp, max_total_seqs=48,
                            )
                        else:
                            rp_bs = max(1, int(prompt_batch_size))
                        rp_chunk = repair_pending[rp_pos : rp_pos + rp_bs]
                        rp_pos += len(rp_chunk)
                        rp_out = _sample_rollouts_multi([it[3] for it in rp_chunk], g_rep, rep_temp, use_shell_override=None, include_greedy=True)
                        for (t_idx, prompt_ids, verify_fn, rep_p, r_seqs, r_lps, r_rews, r_passed, r_ends), (rp_seqs, _) in zip(rp_chunk, rp_out):
                            p_len = int(prompt_ids.numel())
                            rep_pl = int(rep_p.numel())
                            best_rp_rw = -1e9
                            best_rp_comp: Optional[torch.Tensor] = None
                            best_rp_end: Optional[int] = None
                            for g_rp_seq in rp_seqs:
                                comp_rp = g_rp_seq[rep_pl:]
                                if comp_rp.numel() < 1:
                                    continue
                                ok_rp, rw_rp, end_rp, _ = _call_verifier(verify_fn, comp_rp)
                                if not ok_rp:
                                    continue
                                if context_distill_filter_fn is not None and (not bool(context_distill_filter_fn(comp_rp))):
                                    continue
                                if rw_rp > best_rp_rw:
                                    best_rp_rw = rw_rp
                                    best_rp_comp = comp_rp
                                    best_rp_end = end_rp
                            if best_rp_comp is not None:
                                span_rp = best_rp_end if best_rp_end is not None else verified_span_tokens
                                closed_rp = _cap_closed_seq(prompt_ids.detach().cpu(), best_rp_comp, span_rp)
                                scd_buffer[t_idx] = (closed_rp, p_len)
                                repair_rescued += 1
                            elif _is_scd_eligible(t_idx):
                                scd_candidates.append((t_idx, prompt_ids, verify_fn, r_seqs, r_lps, r_rews, r_passed, r_ends))
                            else:
                                _emit_grpo_group(t_idx, p_len, r_seqs, r_lps, r_rews, r_passed, r_ends)

                # Uniformly sample up to context_distill_max_per_round dead 0/K tasks (zero length bias!),
                # then sort admitted open-book prompts by length for batched parallel SCD rollouts!
                scd_pending: List[Tuple[int, torch.Tensor, Any, torch.Tensor, List[torch.Tensor], List[torch.Tensor], List[float], List[bool], List[Optional[int]]]] = []
                if scd_candidates:
                    rng_py.shuffle(scd_candidates)
                    for t_idx, prompt_ids, verify_fn, r_seqs, r_lps, r_rews, r_passed, r_ends in scd_candidates:
                        p_len = int(prompt_ids.numel())
                        if scd_round_used < int(context_distill_max_per_round) and context_distill_fn is not None:
                            if t_idx not in scd_prompt_cache:
                                raw_op = context_distill_fn(t_idx, prompt_ids)
                                scd_prompt_cache[t_idx] = (
                                    None if raw_op is None else raw_op.reshape(-1).detach().cpu().long()
                                )
                            open_p = scd_prompt_cache[t_idx]
                            if open_p is not None and 1 <= int(open_p.numel()) and (int(open_p.numel()) + min_gen_room <= self.cfg.max_seq_len):
                                scd_round_used += 1
                                scd_attempted += 1
                                scd_task_attempts[t_idx] = scd_task_attempts.get(t_idx, 0) + 1
                                scd_pending.append((t_idx, prompt_ids, verify_fn, open_p, r_seqs, r_lps, r_rews, r_passed, r_ends))
                                continue
                        _emit_grpo_group(t_idx, p_len, r_seqs, r_lps, r_rews, r_passed, r_ends)

                if scd_pending:
                    scd_pending.sort(key=lambda item: int(item[3].numel()))
                    g_cd = max(2, int(context_distill_rollouts))
                    eff_min_cons = min(max(1, int(context_distill_min_consensus)), g_cd)
                    cd_temp = max(float(temperature), 0.45) if eff_min_cons > 1 else float(temperature)
                    s_pos = 0
                    while s_pos < len(scd_pending):
                        if isinstance(prompt_batch_size, str):
                            max_s_win = max(1, 48 // g_cd)
                            probe_s = min(len(scd_pending), s_pos + max_s_win)
                            l_sp = int(scd_pending[probe_s - 1][3].numel())
                            ctx_sp = min(int(self.cfg.max_seq_len), l_sp + int(max_new_tokens))
                            use_ex_s = (r_explore > 1 and ctx_sp <= 8192)
                            s_bs = self._auto_parallel_prompt_batch(
                                group_size=g_cd, max_total_len=ctx_sp, r_steps=r_explore, use_exact_kv=use_ex_s, max_total_seqs=48,
                            )
                        else:
                            s_bs = max(1, int(prompt_batch_size))
                        s_chunk = scd_pending[s_pos : s_pos + s_bs]
                        s_pos += len(s_chunk)
                        cd_out = _sample_rollouts_multi([it[3] for it in s_chunk], g_cd, cd_temp, use_shell_override=False)
                        for (t_idx, prompt_ids, verify_fn, open_p, r_seqs, r_lps, r_rews, r_passed, r_ends), (cd_seqs, _) in zip(s_chunk, cd_out):
                            p_len = int(prompt_ids.numel())
                            open_pl = int(open_p.numel())
                            cd_pass_cnt = 0
                            best_cd_rw = -1e9
                            best_cd_comp: Optional[torch.Tensor] = None
                            best_cd_end: Optional[int] = None
                            for g_cd_seq in cd_seqs:
                                comp_cd = g_cd_seq[open_pl:]
                                if comp_cd.numel() < 1:
                                    continue
                                ok_cd, rw_cd, end_cd, _ = _call_verifier(verify_fn, comp_cd)
                                if not ok_cd:
                                    continue
                                if context_distill_filter_fn is not None and (not bool(context_distill_filter_fn(comp_cd))):
                                    continue
                                cd_pass_cnt += 1
                                if rw_cd > best_cd_rw:
                                    best_cd_rw = rw_cd
                                    best_cd_comp = comp_cd
                                    best_cd_end = end_cd
                            if cd_pass_cnt >= eff_min_cons and best_cd_comp is not None:
                                span_cd = best_cd_end if best_cd_end is not None else verified_span_tokens
                                closed_rescued = _cap_closed_seq(prompt_ids.detach().cpu(), best_cd_comp, span_cd)
                                scd_buffer[t_idx] = (closed_rescued, p_len)
                                scd_rescued += 1
                            else:
                                _emit_grpo_group(t_idx, p_len, r_seqs, r_lps, r_rews, r_passed, r_ends)

            if rd_rews:
                mean_reward_by_round.append(round(sum(rd_rews) / float(len(rd_rews)), 4))
                pass_rate_by_round.append(round(rd_passes / float(len(rd_rews)), 4))

            # Evict stale replay entries & enforce ring capacity even on empty rounds so telemetry stays accurate
            if int(contrastive_replay_capacity) > 0 and contrastive_replay:
                stale_keys_pre = [
                    k_r for k_r, ent_r in contrastive_replay.items()
                    if (rd - int(ent_r["birth_round"])) > int(contrastive_replay_max_age)
                ]
                for k_r in stale_keys_pre:
                    contrastive_replay.pop(k_r, None)

            if not solved_map and not prompt_group_entries and not scd_buffer:
                continue

            # Spawn orbital & dedicated GRPO/SCD/SelfVerify optimizers ONCE
            if orb_id is None:
                init_keys = sorted(solved_map.keys()) or sorted(scd_buffer.keys())
                init_rvs = [train_prompt_rv_map[i] for i in init_keys if i in train_prompt_rv_map] or train_prompt_rvs
                orb_id = self.spawn_orbital(init_rvs, skill_mode=skill_mode, resonant_proto=skill_res_proto)
                orb_params = list(self.orbitals[orb_id].down.parameters()) + list(self.orbitals[orb_id].up.parameters())
                grpo_opt = torch.optim.AdamW(orb_params, lr=lr, weight_decay=1e-3 if skill_mode else 1e-4)
                scd_lr = max(1e-6, float(lr) * max(0.05, eff_distill_w))
                scd_opt = torch.optim.AdamW(orb_params, lr=scd_lr, weight_decay=1e-3 if skill_mode else 1e-4)
                if has_sv_cfg:
                    sv_lr = max(1e-6, float(lr) * max(0.05, float(self_verify_weight)))
                    sv_opt = torch.optim.AdamW(orb_params, lr=sv_lr, weight_decay=1e-3 if skill_mode else 1e-4)

            kl_stopped = False
            # 1) Production GRPO Clipped Policy Gradient + Bounded Schulman k3 KL Tether + Hippocampal Contrastive Replay
            fresh_tidxs = {ti_e for ti_e, _, _ in prompt_group_entries}
            # Active groups: (grp_recs, ref_grp, is_replay)
            active_grpo_groups: List[Tuple[List[Tuple[torch.Tensor, int, torch.Tensor, float, Optional[torch.Tensor]]], List[torch.Tensor], bool]] = []
            if prompt_group_entries and grpo_opt is not None:
                self.eval()
                with torch.no_grad():
                    for t_idx_e, prio_e, grp in prompt_group_entries:
                        r_g: List[torch.Tensor] = []
                        new_grp: List[Tuple[torch.Tensor, int, torch.Tensor, float, Optional[torch.Tensor]]] = []
                        for g_k, pl_k, lp_k, a_k, tw_k in grp:
                            xg = g_k.unsqueeze(0).to(dev)
                            y_c = xg[0, pl_k:]
                            lg_ref = self.forward(
                                xg, recurrence_steps=r_explore, adaptive_halt=False, use_shell=False, logit_start=pl_k - 1
                            )
                            rlp = F.log_softmax(lg_ref[0, :-1, :].float(), dim=-1).gather(1, y_c.unsqueeze(1)).squeeze(1)
                            r_g.append(rlp.detach().cpu())
                            need_old_recomp = (r_explore > 1 and int(y_c.numel()) > 1 and (int(pl_k) + int(max_new_tokens)) > 8192)
                            if need_old_recomp:
                                lg_old = self.forward(
                                    xg, recurrence_steps=r_explore, adaptive_halt=False, prompt_end=pl_k,
                                    forced_orbital=orb_id, use_shell=True, engram_dropout_override=eff_rlvr_edrop,
                                    use_reflex_override=False, logit_start=pl_k - 1,
                                )
                                olp = F.log_softmax(lg_old[0, :-1, :].float(), dim=-1).gather(1, y_c.unsqueeze(1)).squeeze(1)
                                new_grp.append((g_k, pl_k, olp.detach().cpu(), a_k, tw_k))
                            else:
                                new_grp.append((g_k, pl_k, lp_k, a_k, tw_k))
                        active_grpo_groups.append((new_grp, r_g, False))
                        if int(contrastive_replay_capacity) > 0:
                            contrastive_replay[t_idx_e] = {
                                "grp": new_grp,
                                "ref": r_g,
                                "priority": float(prio_e),
                                "birth_round": rd,
                                "replays_used": 0,
                            }

            # Evict stale replay entries & enforce ring capacity, then inject bounded off-policy high-contrast groups
            if int(contrastive_replay_capacity) > 0 and contrastive_replay:
                stale_keys = [
                    k_r for k_r, ent_r in contrastive_replay.items()
                    if (rd - int(ent_r["birth_round"])) > int(contrastive_replay_max_age)
                ]
                for k_r in stale_keys:
                    contrastive_replay.pop(k_r, None)
                if len(contrastive_replay) > int(contrastive_replay_capacity):
                    drop_order = sorted(
                        contrastive_replay.keys(),
                        key=lambda k_r: (int(contrastive_replay[k_r]["birth_round"]), float(contrastive_replay[k_r]["priority"])),
                    )
                    for k_r in drop_order[: len(contrastive_replay) - int(contrastive_replay_capacity)]:
                        contrastive_replay.pop(k_r, None)
                if rd >= 1 and int(contrastive_replay_per_round) > 0 and grpo_opt is not None:
                    rep_cands = [
                        k_r for k_r in contrastive_replay
                        if k_r not in fresh_tidxs
                    ]
                    rep_cands.sort(
                        key=lambda k_r: (int(contrastive_replay[k_r]["replays_used"]), -float(contrastive_replay[k_r]["priority"]))
                    )
                    for k_r in rep_cands[: int(contrastive_replay_per_round)]:
                        ent_r = contrastive_replay[k_r]
                        rep_grp_scaled = [
                            (g_k, pl_k, lp_k, 0.75 * float(a_k), tw_k)
                            for g_k, pl_k, lp_k, a_k, tw_k in ent_r["grp"]
                        ]
                        active_grpo_groups.append((rep_grp_scaled, ent_r["ref"], True))
                        ent_r["replays_used"] = int(ent_r["replays_used"]) + 1
                        replay_groups_used += 1

            if active_grpo_groups and grpo_opt is not None:
                for i in range(self.cfg.max_branches):
                    for p in self.orbitals[i].parameters():
                        p.requires_grad_(False)
                for p in orb_params:
                    p.requires_grad_(True)
                self.engram.tables.requires_grad_(False)

                self.train()
                g_idxs = list(range(len(active_grpo_groups)))
                mb_groups = min(4, len(g_idxs))
                kl_stopped = False
                rd_ppo_kl_sum, rd_ref_kl_sum, rd_clip_sum, rd_tok_total, rd_fresh_tok_total = 0.0, 0.0, 0.0, 0, 0
                for _ep in range(max(1, int(ppo_epochs))):
                    rng_py.shuffle(g_idxs)
                    for start_i in range(0, len(g_idxs), mb_groups):
                        mb_g = g_idxs[start_i : start_i + mb_groups]
                        grpo_opt.zero_grad(set_to_none=True)
                        # Pre-count tokens & call .backward() PER ROLLOUT (fixes >80 GiB OOM at V=151,936!)
                        total_mb_toks = sum(int(g_k.numel()) - int(pl_k) for g_i in mb_g for g_k, pl_k, _, _, _ in active_grpo_groups[g_i][0])
                        if total_mb_toks <= 0:
                            continue
                        loss_val_acc = 0.0
                        tok_count = 0
                        fresh_tok_count = 0
                        fresh_ppo_kl_acc = 0.0
                        ref_kl_acc = 0.0
                        clip_acc = 0.0
                        for g_i in mb_g:
                            grp, r_grp, is_replay_g = active_grpo_groups[g_i]
                            for (g_k, pl_k, old_lp_k, adv_k, tok_w_k), r_lp_k in zip(grp, r_grp):
                                xg = g_k.unsqueeze(0).to(dev)
                                y_c = xg[0, pl_k:]
                                n_t = int(y_c.numel())
                                if n_t <= 0:
                                    continue
                                lg_new = self.forward(
                                    xg, recurrence_steps=r_explore, adaptive_halt=False, prompt_end=pl_k,
                                    forced_orbital=orb_id, use_shell=True, engram_dropout_override=eff_rlvr_edrop,
                                    use_reflex_override=False, logit_start=pl_k - 1,
                                )
                                new_logp_all = F.log_softmax(lg_new[0, :-1, :].float(), dim=-1)
                                new_lp = new_logp_all.gather(1, y_c.unsqueeze(1)).squeeze(1)
                                old_lp = old_lp_k.to(dev).float()[:n_t]
                                ref_lp = r_lp_k.to(dev).float()[:n_t]

                                log_ratio = torch.clamp(new_lp - old_lp, min=-4.0, max=4.0)
                                ratio = torch.exp(log_ratio)
                                adv_t = torch.tensor(adv_k, device=dev, dtype=torch.float32)
                                if tok_w_k is not None:
                                    eff_adv_t = adv_t * tok_w_k.to(dev).float()[:n_t]
                                else:
                                    eff_adv_t = adv_t
                                surr1 = ratio * eff_adv_t
                                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * eff_adv_t
                                pg_tok = -torch.minimum(surr1, surr2)

                                # Per-round PPO trust-region KL (measured strictly on fresh on-policy groups!)
                                log_r_old = torch.clamp(old_lp - new_lp, min=-4.0, max=4.0)
                                ppo_kl_tok = torch.exp(log_r_old) - log_r_old - 1.0

                                # Off-policy bounded Schulman k3 ref KL: clamped importance weight eliminates 54.6x replay spikes!
                                log_r_ref = torch.clamp(ref_lp - new_lp, min=-4.0, max=4.0)
                                kl_iw = (
                                    ratio.detach().clamp(1.0 - clip_eps, 1.0 + clip_eps)
                                    if is_replay_g
                                    else ratio.detach().clamp(max=2.0)
                                )
                                ref_kl_k3 = kl_iw * (torch.exp(log_r_ref) - log_r_ref - 1.0)

                                if entropy_coef > 0.0:
                                    probs_new = new_logp_all.exp()
                                    ent_tok = -(probs_new * new_logp_all).sum(dim=-1)
                                    tok_obj = pg_tok + float(beta_kl) * ref_kl_k3 - float(entropy_coef) * ent_tok
                                else:
                                    tok_obj = pg_tok + float(beta_kl) * ref_kl_k3

                                micro_loss = tok_obj.sum() / float(total_mb_toks)
                                micro_loss.backward()
                                loss_val_acc += float(micro_loss.detach().item())
                                tok_count += n_t
                                if not is_replay_g:
                                    fresh_tok_count += n_t
                                    fresh_ppo_kl_acc += float(ppo_kl_tok.detach().sum().item())
                                ref_kl_acc += float(ref_kl_k3.detach().sum().item())
                                clip_acc += float(((ratio - 1.0).abs() > clip_eps).float().sum().item())

                        if tok_count > 0:
                            torch.nn.utils.clip_grad_norm_(orb_params, 1.0)
                            grpo_opt.step()
                            last_grpo_loss = loss_val_acc
                            rd_ref_kl_sum += ref_kl_acc
                            rd_clip_sum += clip_acc
                            rd_tok_total += tok_count
                            mean_ref_kl_last = rd_ref_kl_sum / float(rd_tok_total)
                            clip_frac_last = rd_clip_sum / float(rd_tok_total)
                            if fresh_tok_count > 0:
                                mb_ppo_kl = fresh_ppo_kl_acc / float(fresh_tok_count)
                                rd_ppo_kl_sum += fresh_ppo_kl_acc
                                rd_fresh_tok_total += fresh_tok_count
                                mean_kl_last = rd_ppo_kl_sum / float(rd_fresh_tok_total)
                                if target_kl > 0.0 and mb_ppo_kl > float(target_kl):
                                    kl_stopped = True
                                    break
                    if kl_stopped:
                        break

            # 1b) Closed-Book Full-Vocab KL-Tethered Self-Context / Self-Repair Distillation
            if scd_buffer and scd_opt is not None and eff_distill_w > 0.0:
                for i in range(self.cfg.max_branches):
                    for p in self.orbitals[i].parameters():
                        p.requires_grad_(False)
                for p in orb_params:
                    p.requires_grad_(True)
                self.engram.tables.requires_grad_(False)

                scd_keys = sorted(scd_buffer.keys(), key=lambda k_s: (scd_train_counts.get(k_s, 0), rng_py.random()))[:16]
                scd_items = [scd_buffer[k_s] for k_s in scd_keys]
                for k_s in scd_keys:
                    scd_train_counts[k_s] = scd_train_counts.get(k_s, 0) + 1
                beta_scd_kl = max(0.05, 5.0 * float(beta_kl))
                total_scd_toks = sum(max(0, int(c_seq.numel()) - int(c_pl)) for c_seq, c_pl in scd_items)
                if total_scd_toks > 0:
                    # Pre-compute frozen Proton ref log-probs ONCE (cached compactly as bf16 on CPU -> 50% fewer 44L fwds!)
                    scd_ref_cache: List[Tuple[torch.Tensor, int, torch.Tensor]] = []
                    self.eval()
                    with torch.no_grad():
                        for c_seq, c_pl in scd_items:
                            xg_c = c_seq.unsqueeze(0).to(dev)
                            if int(xg_c.size(1)) - int(c_pl) <= 0:
                                continue
                            lg_ref_c = self.forward(
                                xg_c, recurrence_steps=r_explore, adaptive_halt=False, use_shell=False, logit_start=c_pl - 1
                            )
                            ref_lp_cpu = F.log_softmax(lg_ref_c[0, :-1, :].float(), dim=-1).to(dtype=torch.bfloat16, device="cpu")
                            del lg_ref_c
                            scd_ref_cache.append((c_seq, int(c_pl), ref_lp_cpu))
                    for _scd_ep in range(2):
                        scd_opt.zero_grad(set_to_none=True)
                        self.train()
                        for c_seq, c_pl, ref_lp_cpu in scd_ref_cache:
                            xg_c = c_seq.unsqueeze(0).to(dev)
                            yc_c = xg_c[0, c_pl:]
                            n_tc = int(yc_c.numel())
                            if n_tc <= 0:
                                continue
                            ref_logp_all = ref_lp_cpu.to(device=dev, dtype=torch.float32)
                            lg_new_c = self.forward(
                                xg_c, recurrence_steps=r_explore, adaptive_halt=False, prompt_end=c_pl,
                                forced_orbital=orb_id, use_shell=True, engram_dropout_override=eff_rlvr_edrop,
                                use_reflex_override=False, logit_start=c_pl - 1,
                            )
                            new_logp_all = F.log_softmax(lg_new_c[0, :-1, :].float(), dim=-1)
                            del lg_new_c
                            new_lp_c = new_logp_all.gather(1, yc_c.unsqueeze(1)).squeeze(1)
                            # Exact full-vocab reverse KL D_KL(pi_shell || pi_ref), chunked to bound peak VRAM!
                            kl_slices = []
                            for st_k in range(0, n_tc, 128):
                                nl_sl = new_logp_all[st_k : st_k + 128]
                                rl_sl = ref_logp_all[st_k : st_k + 128]
                                kl_slices.append((nl_sl.exp() * (nl_sl - rl_sl)).sum(dim=-1))
                            kl_full_c = torch.cat(kl_slices, dim=0)
                            tok_loss_c = (-new_lp_c) + beta_scd_kl * kl_full_c
                            (tok_loss_c.sum() / float(total_scd_toks)).backward()
                            del new_logp_all, ref_logp_all, kl_full_c
                        torch.nn.utils.clip_grad_norm_(orb_params, 1.0)
                        scd_opt.step()
                    del scd_ref_cache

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
                        max_per_orbital=max(512, len(train_tasks)),
                    )
                    orb_id = int(learn_res["orbital"])
                    last_sft_loss = learn_res["loss"]
                else:
                    self._record_episodes_dedup(verified_seqs, orb_id, max_per_orbital=max(512, len(train_tasks)))
                    self.orbital_utility[orb_id] = max(float(self.orbital_utility[orb_id].item()), 0.35)

            # 1c) Strictly 50/50-Balanced KL-Tethered Free PASS/FAIL Self-Verification Update
            # Runs AFTER solver SFT anchor so full-LR solver updates do not overwrite the critic signal!
            if sv_round_pairs and sv_opt is not None and has_sv_cfg:
                rng_py.shuffle(sv_round_pairs)
                max_pairs_rd = max(1, int(self_verify_max_per_round) // 2)
                sel_pairs = sv_round_pairs[:max_pairs_rd]
                sv_saved_pairs.extend(sel_pairs)
                sv_items = [it for pair in sel_pairs for it in pair]
                total_sv_toks = sum(max(0, int(c_seq.numel()) - int(c_pl)) for c_seq, c_pl in sv_items)
                if total_sv_toks > 0:
                    for i in range(self.cfg.max_branches):
                        for p in self.orbitals[i].parameters():
                            p.requires_grad_(False)
                    for p in orb_params:
                        p.requires_grad_(True)
                    self.engram.tables.requires_grad_(False)
                    beta_sv_kl = max(0.05, 5.0 * float(beta_kl))
                    sv_ref_cache: List[Tuple[torch.Tensor, int, torch.Tensor]] = []
                    self.eval()
                    with torch.no_grad():
                        for c_seq, c_pl in sv_items:
                            xg_sv = c_seq.unsqueeze(0).to(dev)
                            if int(xg_sv.size(1)) - int(c_pl) <= 0:
                                continue
                            lg_ref_sv = self.forward(
                                xg_sv, recurrence_steps=r_explore, adaptive_halt=False, use_shell=False, logit_start=c_pl - 1
                            )
                            ref_lp_sv_cpu = F.log_softmax(lg_ref_sv[0, :-1, :].float(), dim=-1).to(dtype=torch.bfloat16, device="cpu")
                            del lg_ref_sv
                            sv_ref_cache.append((c_seq, int(c_pl), ref_lp_sv_cpu))
                    if sv_ref_cache:
                        sv_opt.zero_grad(set_to_none=True)
                        self.train()
                        for c_seq, c_pl, ref_lp_sv_cpu in sv_ref_cache:
                            xg_sv = c_seq.unsqueeze(0).to(dev)
                            yc_sv = xg_sv[0, c_pl:]
                            n_tsv = int(yc_sv.numel())
                            if n_tsv <= 0:
                                continue
                            ref_logp_sv = ref_lp_sv_cpu.to(device=dev, dtype=torch.float32)
                            lg_new_sv = self.forward(
                                xg_sv, recurrence_steps=r_explore, adaptive_halt=False, prompt_end=c_pl,
                                forced_orbital=orb_id, use_shell=True, engram_dropout_override=eff_rlvr_edrop,
                                use_reflex_override=False, logit_start=c_pl - 1,
                            )
                            new_logp_sv = F.log_softmax(lg_new_sv[0, :-1, :].float(), dim=-1)
                            del lg_new_sv
                            new_lp_sv = new_logp_sv.gather(1, yc_sv.unsqueeze(1)).squeeze(1)
                            kl_sv_slices = []
                            for st_k in range(0, n_tsv, 128):
                                nl_sl = new_logp_sv[st_k : st_k + 128]
                                rl_sl = ref_logp_sv[st_k : st_k + 128]
                                kl_sv_slices.append((nl_sl.exp() * (nl_sl - rl_sl)).sum(dim=-1))
                            kl_full_sv = torch.cat(kl_sv_slices, dim=0)
                            tok_loss_sv = (-new_lp_sv) + beta_sv_kl * kl_full_sv
                            (tok_loss_sv.sum() / float(total_sv_toks)).backward()
                            del new_logp_sv, ref_logp_sv, kl_full_sv
                        torch.nn.utils.clip_grad_norm_(orb_params, 1.0)
                        sv_opt.step()
                        self_verify_pairs_trained += len(sel_pairs)
                    del sv_ref_cache

            # Update skill prototype across rounds so subsequent dynamic evaluations route cleanly
            if skill_mode and train_prompt_rvs and len(solved_map) >= max(2, min(16, len(train_tasks) // 2)):
                self._add_multi_prototypes(orb_id, train_prompt_rvs, skill_mode=True, resonant_proto=skill_res_proto)
            elif skill_mode and solved_map:
                sol_rvs = [train_prompt_rv_map[i] for i in solved_map if i in train_prompt_rv_map]
                if sol_rvs:
                    self._add_multi_prototypes(orb_id, sol_rvs, skill_mode=True, resonant_proto=skill_res_proto)

            if len(solved_map) >= len(train_tasks) and len(mean_reward_by_round) >= 2 and mean_reward_by_round[-1] >= 0.90:
                break

        # Final closed-book greedy verification of remaining scd_buffer rescues (batched via _sample_rollouts_multi -> 10-15x faster!):
        # ONLY rescues that now pass STRICTLY CLOSED-BOOK promote into solved_map & episodic_buffer!
        if orb_id is not None and scd_buffer:
            self.eval()
            newly_promoted: List[Tuple[torch.Tensor, int]] = []
            scd_verify_keys = sorted(scd_buffer.keys(), key=lambda ti: int(train_tasks[ti][0].numel()))
            with torch.no_grad():
                v_cur = 0
                while v_cur < len(scd_verify_keys):
                    # Adaptively batch up to 32 greedy (G=1) closed-book verifications at once!
                    p_rem = [train_tasks[ti][0] for ti in scd_verify_keys[v_cur : v_cur + 32]]
                    ctx_v = min(int(self.cfg.max_seq_len), max(int(pt.numel()) for pt in p_rem) + int(max_new_tokens))
                    use_ex_v = (r_explore > 1 and ctx_v <= 8192)
                    p_bs_v = (
                        self._auto_parallel_prompt_batch(1, ctx_v, r_explore, use_ex_v, max_total_seqs=32)
                        if isinstance(prompt_batch_size, str)
                        else max(1, int(prompt_batch_size))
                    )
                    chunk_keys = scd_verify_keys[v_cur : v_cur + max(1, p_bs_v)]
                    chunk_prompts = [train_tasks[ti][0] for ti in chunk_keys]
                    v_cur += len(chunk_keys)
                    rv_chunk_v = (
                        [train_prompt_rv_map[ti] for ti in chunk_keys]
                        if all(ti in train_prompt_rv_map for ti in chunk_keys)
                        else None
                    )
                    v_outs = _sample_rollouts_multi(chunk_prompts, 1, 0.0, rv_list=rv_chunk_v)
                    for t_idx_s, (g_s_list, _) in zip(chunk_keys, v_outs):
                        p_s, vfn_s = train_tasks[t_idx_s]
                        p_ls = int(p_s.numel())
                        comp_s = g_s_list[0][p_ls:]
                        if comp_s.numel() >= 1:
                            ok_s, _, end_s, _ = _call_verifier(vfn_s, comp_s)
                            if ok_s:
                                span_s = end_s if end_s is not None else verified_span_tokens
                                cl_s = _cap_closed_seq(p_s.detach().cpu(), comp_s, span_s)
                                solved_map[t_idx_s] = (cl_s, p_ls)
                                newly_promoted.append((cl_s, p_ls))
                                scd_buffer.pop(t_idx_s, None)
                                scd_promoted_closed += 1
            if newly_promoted:
                self._record_episodes_dedup(newly_promoted, orb_id, max_per_orbital=max(512, len(train_tasks)))
                self.orbital_utility[orb_id] = max(float(self.orbital_utility[orb_id].item()), 0.35)

        if orb_id is None or (not solved_map):
            self.eval()
            # Release empty/unsolved temporary orbital cleanly so ZERO zombie orbitals ever leak across generations!
            if orb_id is not None:
                self.active_mask[orb_id] = False
                self.orbitals[orb_id].reset_zero_init()
                self.orbital_myelin[orb_id] = 0.0
                self.orbital_utility[orb_id] = 0.0
                self.orbital_reflex_valid[orb_id] = False
                self.orbital_reflex_only[orb_id] = False
                self.orbital_is_raw_doc[orb_id] = False
                self.orbital_last_used[orb_id] = 0
                for p_rel in self.orbitals[orb_id].parameters():
                    p_rel.requires_grad_(False)
                self.engram.clear_branch(orb_id)
                self._orbital_subprotos.pop(orb_id, None)
                self._orbital_samples.pop(orb_id, None)
                self._orbital_tok_packs.pop(orb_id, None)
                self.episodic_buffer = [ep for ep in self.episodic_buffer if ep[2] != orb_id]
                self.router._invalidate_cache()
            return {
                "tasks": len(tasks),
                "train_tasks": len(train_tasks),
                "val_tasks": len(val_tasks),
                "effective_tasks_per_round": eff_tasks_per_round,
                "effective_prompt_batch_size": eff_prompt_bs_max,
                "solved_tasks": 0,
                "solved_ratio": 0.0,
                "val_ratio": 0.0,
                "total_rollouts": total_rollouts,
                "passed_rollouts": passed_rollouts,
                "effective_groups": effective_groups,
                "scd_attempted": scd_attempted,
                "scd_rescued": scd_rescued,
                "scd_promoted_closed": scd_promoted_closed,
                "scd_rescue_rate": round(scd_rescued / max(1, scd_attempted), 3),
                "zpd_rollouts_saved": zpd_rollouts_saved,
                "zpd_early_mastered": zpd_early_mastered,
                "zpd_early_dead_routed": zpd_early_dead_routed,
                "repair_attempted": repair_attempted,
                "repair_rescued": repair_rescued,
                "repair_rescue_rate": round(repair_rescued / max(1, repair_attempted), 3),
                "replay_groups_used": replay_groups_used,
                "replay_buffer_size": len(contrastive_replay),
                "self_verify_pairs_trained": self_verify_pairs_trained,
                "mean_reward_by_round": mean_reward_by_round,
                "pass_rate_by_round": pass_rate_by_round,
                "orbital": None,
                "myelinated": False,
            }

        # Persist a bounded, deduplicated, strictly 50/50 balanced self-verification slice (<= 12.5% of solver episodes; skipped if solved < 16)!
        if sv_saved_pairs and orb_id is not None:
            max_sv_pairs = min(4, len(solved_map) // 16)
            if max_sv_pairs > 0:
                dedup_sv: List[Tuple[Tuple[torch.Tensor, int], Tuple[torch.Tensor, int]]] = []
                seen_sv_keys = set()
                rng_py.shuffle(sv_saved_pairs)
                for pair in sv_saved_pairs:
                    (ps_s, ps_p), (ng_s, ng_p) = pair
                    pk_pos = tuple(ps_s[:ps_p].tolist())
                    pk_neg = tuple(ng_s[:ng_p].tolist())
                    if pk_pos == pk_neg or pk_pos in seen_sv_keys or pk_neg in seen_sv_keys:
                        continue
                    seen_sv_keys.add(pk_pos)
                    seen_sv_keys.add(pk_neg)
                    dedup_sv.append(pair)
                    if len(dedup_sv) >= max_sv_pairs:
                        break
                if dedup_sv:
                    kept_sv_eps = [it for pair in dedup_sv for it in pair]
                    self._record_episodes_dedup(kept_sv_eps, orb_id, max_per_orbital=max(512, len(train_tasks) + len(kept_sv_eps)))

        # Ensure full skill prototype is active before held-out val evaluation if competence met
        if skill_mode and train_prompt_rvs and len(solved_map) >= max(1, min(8, len(train_tasks) // 3)):
            self._add_multi_prototypes(orb_id, train_prompt_rvs, skill_mode=True, resonant_proto=skill_res_proto)

        # Evaluate internal held-out val split (FM-19: strictly gates R_explore -> R=1 myelination!)
        self.eval()
        val_hits = 0
        if val_tasks:
            with torch.no_grad():
                val_gens = self.generate_batch_greedy(
                    [p_v for p_v, _ in val_tasks],
                    max_new_tokens=max_new_tokens,
                    recurrence_steps=r_explore,
                    eos_token_id=eos_token_id,
                    use_shell=True,
                    batch_size=prompt_batch_size,
                )
                for (p_v, vfn_v), g_v in zip(val_tasks, val_gens):
                    ok_v, _, _, _ = _call_verifier(vfn_v, g_v[int(p_v.numel()):])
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
            "effective_tasks_per_round": eff_tasks_per_round,
            "effective_prompt_batch_size": eff_prompt_bs_max,
            "solved_tasks": len(solved_map),
            "solved_ratio": round(solved_ratio, 3),
            "val_ratio": round(val_ratio, 3),
            "total_rollouts": total_rollouts,
            "passed_rollouts": passed_rollouts,
            "effective_groups": effective_groups,
            "scd_attempted": scd_attempted,
            "scd_rescued": scd_rescued,
            "scd_promoted_closed": scd_promoted_closed,
            "scd_rescue_rate": round(scd_rescued / max(1, scd_attempted), 3),
            "zpd_rollouts_saved": zpd_rollouts_saved,
            "zpd_early_mastered": zpd_early_mastered,
            "zpd_early_dead_routed": zpd_early_dead_routed,
            "repair_attempted": repair_attempted,
            "repair_rescued": repair_rescued,
            "repair_rescue_rate": round(repair_rescued / max(1, repair_attempted), 3),
            "replay_groups_used": replay_groups_used,
            "replay_buffer_size": len(contrastive_replay),
            "self_verify_pairs_trained": self_verify_pairs_trained,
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
