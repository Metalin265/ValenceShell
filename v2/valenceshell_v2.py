"""ValenceShell v2 — Unified, Simplified 4-Organ Continual-Learning Core.

Eliminates the major structural complexity of ValenceShell v1 while closing all
documented v1 limitations:
  - REMOVED: Separate `sub_cores` (Neutron) ModuleList, `subcore_keys`,
    `Electron Capture` weight copying (and its gating discontinuity),
    character/alnum regex hygiene filters, discrete 3-shot counters,
    global surface-bigram Bloom saturation, and ~20 fragmented static thresholds.
  - UNIFIED INTO 4 CLEAN ORGANS:
      1. Photoelectric Compass (`WorkFunctionRouter` + single `alpha_0` scale):
         One physical vacuum fraction `alpha_0(x) in [0, 1]` governs routing,
         exact `0.0000` Frozen-Proton fallback (`alpha_0 == 1.0`), epistemic
         abstention / System 2 wake (`0.35 < alpha_0 < 1.0`), and ART mitosis.
      2. Single-Pool Myelinated Orbitals (`MyelinatedOrbitalBank`):
         One unified pool of zero-initialized low-rank circuits with continuous
         myelin / hardness `h_i in [0, 1]` (plastic -> hardened -> myelinated
         exclusive fast-path with lateral insulation) and in-place
         activity-dependent demyelination (JIT bailout on sustained paradigm shock).
      3. Context-Bound Cross-Lingual SimHash Engram (`SimHashEngramMemory`):
         Whitened mid-layer SimHash LSH lookup bound strictly to active orbital
         weights (`0.0000` Proton/OOD leak even at 1,000+ domains) with
         whole-sequence Engram Dropout `(B, 1, 1)`.
      4. Zero-Regex `TwoSignalCytokineGate` + Offline `ZoneRefiningConsolidator`:
         Multi-layer DAMP co-stimulation + continuous cytokine quarantine at
         admission, paired with spectral melt-zone purification & rank cleavage
         during offline sleep consolidation.
"""

from __future__ import annotations

from contextlib import contextmanager
import copy
import gc
import math
import random
import weakref
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from primitives.simhash_engram import SimHashEngramMemory
from primitives.thymic_gate import GateDecision, TwoSignalCytokineGate
from primitives.work_function_router import ProtonWhitener, WorkFunctionRouter
from primitives.zone_refining import LowRankBranch, ZoneRefiningConsolidator


# ==============================================================================
# Neutral Reference Calibration Corpus (Bilingual EN + TR General Knowledge)
# ==============================================================================
DEFAULT_NEUTRAL_CORPUS: List[str] = [
    "What is the capital of France?",
    "How does photosynthesis convert sunlight into chemical energy?",
    "Water freezes at zero degrees Celsius at standard atmospheric pressure.",
    "The Pacific Ocean is the largest and deepest ocean on Earth.",
    "Gravity keeps planets in stable orbits around their host stars.",
    "Sound travels faster through solid metal than through dry air.",
    "Python is a widely used programming language for scientific computing.",
    "The human heart pumps oxygenated blood throughout the circulatory system.",
    "What is the capital of Germany? Berlin.",
    "What is the chemical symbol for water? H2O.",
    "How many continents are on Earth? Seven.",
    "Who wrote Hamlet? William Shakespeare.",
    "Fransa'nin baskenti Paris'tir ve Avrupa'da yer alir.",
    "Su deniz seviyesinde yuz santigrat derecede kaynar.",
    "Dunya gunesin etrafinda yaklasik uc yuz altmis bes gunde doner.",
    "Fotosentez bitkilerin gunes isigi kullanarak besin uretmesidir.",
    "Yer cekimi gezegenlerin yorungede kalmasini saglar.",
    "Elektrik akimi iletken tellerde elektron hareketiyle olusur.",
    "Tarih boyunca ticaret yollari farkli medeniyetleri birbirine bagladi.",
    "Biyoloji canli organizmalarin yapisini ve evrimini inceler.",
]


# ==============================================================================
# Single-Pool Myelinated Orbital Circuit (Zero-Init Residual Safety)
# ==============================================================================
class MyelinatedOrbital(nn.Module):
    """Multi-layer low-rank residual circuit (one unified orbital across S slots).

    Uses `LowRankBranch` per injection slot so `ZoneRefiningConsolidator` can
    directly purify and rank-cleave each slot in-place during offline sleep!
    Zero-initialized `up` projection preserves Invariant #1 (zero baseline disruption).
    """

    def __init__(self, d_core: int, num_slots: int, rank: int = 64):
        super().__init__()
        self.d_core = int(d_core)
        self.num_slots = int(num_slots)
        self.rank = int(rank)
        self.slots = nn.ModuleList(
            [LowRankBranch(d_core, d_core, rank=rank, activation="silu", use_down_bias=True) for _ in range(num_slots)]
        )
        self.reset_zero_init()

    @torch.no_grad()
    def reset_zero_init(self) -> None:
        for slot in self.slots:
            nn.init.normal_(slot.down.weight, std=0.02 / math.sqrt(max(1, self.d_core / 64.0)))
            if slot.down.bias is not None:
                nn.init.zeros_(slot.down.bias)
            nn.init.zeros_(slot.up.weight)

    def forward_slot(self, slot_idx: int, h: torch.Tensor) -> torch.Tensor:
        return self.slots[slot_idx](h)


# ==============================================================================
# ValenceShell v2 Unified Continual-Learning Core
# ==============================================================================
class ValenceShellV2(nn.Module):
    """Unified 4-organ hook-attached continual-learning shell for any frozen causal LLM."""

    def __init__(
        self,
        model_path: str = "./gemma-3-1b-it",
        max_branches: int = 8,
        branch_rank: Optional[int] = None,
        top_k: int = 2,
        route_layer: Optional[int] = None,
        inject_layers: Optional[Sequence[int]] = None,
        calibrate_on_init: bool = True,
        device: Optional[str] = None,
        load_in_4bit: bool = False,
        hf_token: Optional[str] = None,
    ):
        super().__init__()
        self.model_path = model_path
        self.device = str(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        is_cuda = self.device.startswith("cuda")
        self.load_in_4bit = bool(load_in_4bit and is_cuda)
        self.backbone_dtype = (
            torch.bfloat16
            if (is_cuda and torch.cuda.is_bf16_supported())
            else (torch.float16 if is_cuda else torch.float32)
        )

        # --- 0. FROZEN PROTON (Immutable Pretrained LLM) ---
        tok_kw: Dict[str, Any] = {}
        if hf_token:
            tok_kw["token"] = hf_token
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, **tok_kw)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        import transformers as _tf
        _tf_major = int(str(getattr(_tf, "__version__", "4")).split(".")[0])
        _dt_key = "dtype" if _tf_major >= 5 else "torch_dtype"
        load_kw: Dict[str, Any] = {"low_cpu_mem_usage": True}
        if hf_token:
            load_kw["token"] = hf_token
        if self.load_in_4bit:
            from transformers import BitsAndBytesConfig
            load_kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=self.backbone_dtype,
            )
            load_kw["device_map"] = {"": self.device}
            base_model = AutoModelForCausalLM.from_pretrained(model_path, **load_kw)
        else:
            load_kw[_dt_key] = self.backbone_dtype
            base_model = AutoModelForCausalLM.from_pretrained(model_path, **load_kw).to(self.device)
        base_model.eval()
        for p in base_model.parameters():
            p.requires_grad_(False)

        # Capture ALL EOS / turn-end stop token IDs before deleting base_model (e.g. Gemma-3 [1, 106])
        stop_ids: Set[int] = set()
        if self.tokenizer.eos_token_id is not None:
            stop_ids.add(int(self.tokenizer.eos_token_id))
        gen_cfg = getattr(base_model, "generation_config", None)
        gen_eos = getattr(gen_cfg, "eos_token_id", None) if gen_cfg is not None else None
        if isinstance(gen_eos, int):
            stop_ids.add(int(gen_eos))
        elif isinstance(gen_eos, (list, tuple, set)):
            for eid in gen_eos:
                if eid is not None:
                    stop_ids.add(int(eid))
        self._stop_token_ids: Set[int] = stop_ids

        inner = getattr(base_model, "model", base_model)
        _backbone = inner.language_model if hasattr(inner, "language_model") else inner
        _lm_head = base_model.get_output_embeddings() or getattr(base_model, "lm_head")
        _layers = getattr(_backbone, "layers", getattr(_backbone, "h", None))
        if _layers is None:
            raise RuntimeError("Could not locate transformer layer list on backbone.")
        self._proton: Dict[str, Any] = {
            "backbone": _backbone,
            "lm_head": _lm_head,
            "layers": _layers,
        }

        text_cfg = getattr(self.backbone, "config", base_model.config)
        self.d_core = int(getattr(text_cfg, "hidden_size", None) or getattr(text_cfg, "n_embd"))
        self.num_layers = int(getattr(text_cfg, "num_hidden_layers", None) or len(self._layers))
        del base_model
        gc.collect()

        # Depth-proportional layer taps (zero backbone-specific hardcoding!)
        self.branch_rank = int(branch_rank if branch_rank is not None else (128 if self.d_core >= 2048 else 64))
        self.max_branches = int(max_branches)
        self.top_k = max(1, int(top_k))

        if inject_layers is None:
            ratios = (0.48, 0.64, 0.80, 0.93) if self.num_layers >= 34 else (0.46, 0.69, 0.92)
            self.inject_layers = tuple(sorted({min(self.num_layers - 1, max(2, int(round(self.num_layers * r)))) for r in ratios}))
        else:
            self.inject_layers = tuple(sorted({int(l) for l in inject_layers}))
        if not self.inject_layers or min(self.inject_layers) < 1 or max(self.inject_layers) >= self.num_layers:
            raise ValueError(f"Invalid inject_layers={self.inject_layers} for num_layers={self.num_layers}")
        self.inject_layer_to_slot = {l: idx for idx, l in enumerate(self.inject_layers)}

        if route_layer is None:
            self.route_layer = min(max(1, int(round(self.num_layers * 0.31))), self.inject_layers[0] - 1)
        else:
            self.route_layer = int(route_layer)
        if not (0 <= self.route_layer < self.inject_layers[0]):
            raise ValueError(f"route_layer ({self.route_layer}) must satisfy 0 <= route_layer < inject_layers[0] ({self.inject_layers[0]})")

        # 5 proportional depth layers for TwoSignalCytokineGate (4, 8, 12, 18, 24 on 26L Gemma-3)
        self.immune_layers = tuple(
            sorted({
                max(0, min(self.num_layers - 1, int(round(self.num_layers * r))))
                for r in (0.15, 0.31, 0.46, 0.69, 0.92)
            })
        )
        if len(self.immune_layers) < 5:
            self.immune_layers = tuple(
                sorted({int(round(i * (self.num_layers - 1) / 4)) for i in range(5)})
            )

        self._lr_dim_scale = min(
            1.0,
            math.sqrt((1152.0 / self.d_core) * (64.0 / self.branch_rank) * (3.0 / max(1, len(self.inject_layers)))),
        )
        self._tmpl_prefix_len, self._tmpl_suffix_len = self._detect_template_margins()

        # --- ORGAN 1: PHOTOELECTRIC COMPASS (Whitener + WorkFunctionRouter) ---
        self.whitener = ProtonWhitener(self.d_core, num_pcs=8 if self.d_core >= 2048 else 5).to(self.device)
        self.router = WorkFunctionRouter(
            d_model=self.d_core,
            num_experts=self.max_branches,
            top_k=self.top_k,
            init_lambda=0.65,
            init_phi=0.35,
            kappa_pauli=0.55,
            tau_emit=0.04,
            gamma_0=0.25,
            use_whitener=False,
            use_wkb=True,
        ).to(self.device)
        for p in self.router.parameters():
            p.requires_grad_(False)
        self.router.eval()
        self.register_buffer("active_mask", torch.zeros(self.max_branches, dtype=torch.bool, device=self.device))
        self._mask_inactive_router_slots()
        # Per-orbital prototype observation buffer for Blom auto-calibration of (lambda_i, Phi_i)
        self._orbital_samples: Dict[int, List[torch.Tensor]] = {}
        # Sub-prototypes preserved when an orbital absorbs another during capacity merge:
        # orbital_id -> list of (unit_key_tensor, lam_float, phi_float)
        self._orbital_subkeys: Dict[int, List[Tuple[torch.Tensor, float, float]]] = {}
        self._vacuum_vectors: Optional[torch.Tensor] = None

        # --- ORGAN 2: SINGLE-POOL MYELINATED ORBITALS (No separate sub_cores!) ---
        self.orbitals = nn.ModuleList(
            [MyelinatedOrbital(self.d_core, len(self.inject_layers), rank=self.branch_rank) for _ in range(self.max_branches)]
        ).to(self.device)
        # Continuous myelin / hardness h_i in [0, 1] (0=plastic, >=0.75=hardened, 1.0=myelinated reflex)
        self.register_buffer("orbital_utility", torch.zeros(self.max_branches, device=self.device))
        self.register_buffer("orbital_myelin", torch.zeros(self.max_branches, device=self.device))
        self.register_buffer("orbital_shocks", torch.zeros(self.max_branches, dtype=torch.long, device=self.device))
        self.register_buffer("orbital_idle", torch.zeros(self.max_branches, dtype=torch.long, device=self.device))
        self.register_buffer("orbital_merges", torch.zeros(self.max_branches, dtype=torch.long, device=self.device))

        # Isolated Adam-Fuse state (name-keyed for device/serialization safety)
        self._mom_state: Dict[str, torch.Tensor] = {}
        self._rms_state: Dict[str, torch.Tensor] = {}
        self._step_state: Dict[str, int] = {}

        # --- ORGAN 3: CONTEXT-BOUND CROSS-LINGUAL SIMHASH ENGRAM ---
        self.engram = SimHashEngramMemory(
            d_core=self.d_core,
            num_inject_layers=len(self.inject_layers),
            max_branches=self.max_branches,
            num_heads=16,
            hash_bits=6,
            d_val=64,
        ).to(self.device)

        # --- ORGAN 4: ZERO-REGEX TWO-SIGNAL CYTOKINE GATE + ZONE-REFINING SLEEP ---
        self.immune_gate = TwoSignalCytokineGate(
            d_model=self.d_core,
            layers=self.immune_layers,
            z_crit=3.0,
            conflict_alpha_fpr=0.05,
            cytokine_decay=0.60,
            claim_coherence_floor=0.74,
        ).to(self.device)
        self.zone_refiner = ZoneRefiningConsolidator(
            num_passes=2,
            anneal_steps=25,
            anneal_lr=6e-3,
        )

        # Episodic memory & lifecycle telemetry
        self.episodic_buffer: List[Tuple[str, str, int]] = []  # (prompt, answer, branch_id)
        self._episode_vecs: List[torch.Tensor] = []             # parallel whitened prompt vecs
        self.max_episodes = 256
        self.events: List[Dict[str, Any]] = []
        self._ctx: Optional[Dict[str, Any]] = None
        self._hooks: List[Any] = []
        self._register_proton_hooks()

        if calibrate_on_init:
            self.calibrate_neutral_systems(DEFAULT_NEUTRAL_CORPUS)

    @property
    def backbone(self) -> nn.Module:
        return self._proton["backbone"]

    @property
    def lm_head(self) -> nn.Module:
        return self._proton["lm_head"]

    @property
    def _layers(self):
        return self._proton["layers"]

    def _apply(self, fn):
        # Lossless device-only movement: never quantize fp32 shell organs/optimizer states under .half()/.bfloat16()!
        cur_dev = self.active_mask.device if hasattr(self, "active_mask") else torch.device(self.device)
        probe = fn(torch.zeros(1, device=cur_dev, dtype=torch.float32))
        target_dev = probe.device
        if target_dev == cur_dev:
            return self

        def _move_fp32(t: torch.Tensor) -> torch.Tensor:
            if not isinstance(t, torch.Tensor):
                return t
            return t.to(device=target_dev, dtype=torch.float32 if t.is_floating_point() else t.dtype)

        super()._apply(_move_fp32)
        if hasattr(self, "_proton"):
            if getattr(self, "load_in_4bit", False):
                raise RuntimeError("Cannot move a 4-bit bitsandbytes-quantized Frozen Proton across devices after loading.")
            proton_dt = (
                torch.float32
                if target_dev.type == "cpu"
                else (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
            )
            self.backbone_dtype = proton_dt
            self._proton["backbone"].to(device=target_dev, dtype=proton_dt)
            self._proton["lm_head"].to(device=target_dev, dtype=proton_dt)
        if hasattr(self, "_mom_state"):
            self._mom_state = {k: _move_fp32(v) for k, v in self._mom_state.items()}
            self._rms_state = {k: _move_fp32(v) for k, v in self._rms_state.items()}
        if hasattr(self, "_episode_vecs"):
            self._episode_vecs = [_move_fp32(v) for v in self._episode_vecs]
        if hasattr(self, "_orbital_samples"):
            self._orbital_samples = {k: [_move_fp32(t) for t in vs] for k, vs in self._orbital_samples.items()}
        if hasattr(self, "_orbital_subkeys"):
            self._orbital_subkeys = {
                k: [(_move_fp32(kt), lam_f, phi_f) for (kt, lam_f, phi_f) in vs]
                for k, vs in self._orbital_subkeys.items()
            }
        if getattr(self, "_vacuum_vectors", None) is not None:
            self._vacuum_vectors = _move_fp32(self._vacuum_vectors)
        self.device = str(target_dev)
        return self

    def _purge_orbital_episodes(self, orbital_ids: Set[int]) -> None:
        """Remove all episodes belonging to `orbital_ids` while keeping `_episode_vecs` 1:1 synced."""
        if not orbital_ids or not self.episodic_buffer:
            return
        kept_b, kept_v = [], []
        for (eq, ea, eb), ev in zip(self.episodic_buffer, self._episode_vecs):
            if eb not in orbital_ids:
                kept_b.append((eq, ea, eb))
                kept_v.append(ev)
        self.episodic_buffer, self._episode_vecs = kept_b, kept_v

    @contextmanager
    def _scoped_ctx(self, ctx: Dict[str, Any]):
        """Ensure hook context is ALWAYS cleared on exit or exception (zero stale ctx / VRAM leaks)."""
        prev = self._ctx
        self._ctx = ctx
        try:
            yield ctx
        finally:
            self._ctx = prev

    def remove_hooks(self) -> None:
        """Detach all forward/pre-forward hooks from the frozen Proton cleanly."""
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def _clear_orbital_opt_state(self, orbital_idx: int) -> None:
        prefix = f"orbitals.{orbital_idx}."
        eng_key = f"engram.tables.{orbital_idx}"
        for k in [k for k in self._mom_state if k.startswith(prefix) or k == eng_key]:
            self._mom_state.pop(k, None)
        for k in [k for k in self._rms_state if k.startswith(prefix) or k == eng_key]:
            self._rms_state.pop(k, None)
        for k in [k for k in self._step_state if k.startswith(prefix) or k == eng_key]:
            self._step_state.pop(k, None)

    # --------------------------------------------------------------------------
    # Chat Template Detection & Uniform Single-BOS Encoding
    # --------------------------------------------------------------------------
    def _format_prompt_with_flag(self, user_text: str) -> Tuple[str, bool]:
        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            try:
                formatted = self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": user_text}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                return formatted, True
            except Exception:
                pass
        return f"User: {user_text}\nAssistant:", False

    def _format_prompt(self, user_text: str) -> str:
        return self._format_prompt_with_flag(user_text)[0]

    def _encode_prompt(self, user_text: str) -> torch.Tensor:
        """Uniform prompt tokenization: prevents double-<bos> and guarantees exact template margin parity."""
        formatted, used_template = self._format_prompt_with_flag(user_text)
        # apply_chat_template(tokenize=False) already inserts <bos> when required by the tokenizer!
        ids = self.tokenizer(
            formatted,
            add_special_tokens=(not used_template),
            return_tensors="pt",
        ).input_ids
        return ids.to(self.device)

    def _tokenize_qa(self, q: str, a: str) -> Tuple[torch.Tensor, int]:
        """BPE-safe concatenation of single-BOS formatted prompt and answer (+ EOS)."""
        p_ids = self._encode_prompt(q)
        a_str = a + (self.tokenizer.eos_token or "")
        a_ids = self.tokenizer(a_str, add_special_tokens=False, return_tensors="pt").input_ids.to(self.device)
        f_ids = torch.cat([p_ids, a_ids], dim=1)
        return f_ids, int(p_ids.size(1))

    def _detect_template_margins(self) -> Tuple[int, int]:
        a = self._encode_prompt("Alpha test")[0].tolist()
        b = self._encode_prompt("Beta query")[0].tolist()
        pre = 0
        while pre < min(len(a), len(b)) and a[pre] == b[pre]:
            pre += 1
        suf = 0
        while suf < min(len(a) - pre, len(b) - pre) and a[-(suf + 1)] == b[-(suf + 1)]:
            suf += 1
        return pre, suf

    def _content_slice(self, seq_len: int) -> Tuple[int, int]:
        c_start = min(self._tmpl_prefix_len, max(0, seq_len - 1))
        c_end = max(c_start + 1, seq_len - self._tmpl_suffix_len)
        return c_start, c_end

    # --------------------------------------------------------------------------
    # Universal Forward Hooks on Frozen Proton
    # --------------------------------------------------------------------------
    def _register_proton_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self_ref = weakref.ref(self)

        def _make_tap_hook(layer_idx: int):
            def _hook(_mod, _inp, out):
                shell = self_ref()
                if shell is None:
                    return out
                ctx = shell._ctx
                if ctx is None:
                    return out
                h = out[0] if isinstance(out, tuple) else out
                if ctx.get("capture_immune") and layer_idx in shell.immune_layers:
                    assert h.size(0) == 1, "ValenceShellV2 hooks require batch_size == 1 during capture."
                    c_lim = min(int(ctx.get("prompt_end", h.size(1))), h.size(1))
                    c_start, c_end = shell._content_slice(c_lim)
                    ctx["immune_means"][layer_idx] = h[0, c_start:c_end, :].detach().float().mean(dim=0)
                    ctx["immune_lasts"][layer_idx] = h[0, c_end - 1, :].detach().float()
                if layer_idx == shell.route_layer:
                    shell._on_route_layer(h, ctx)
                return out
            return _hook

        def _make_inject_hook(layer_idx: int):
            slot = self.inject_layer_to_slot[layer_idx]

            def _pre_hook(_mod, args, kwargs):
                shell = self_ref()
                if shell is None:
                    return args, kwargs
                ctx = shell._ctx
                if ctx is None or ctx.get("proton_only") or ctx.get("route") is None:
                    return args, kwargs
                if len(args) > 0 and isinstance(args[0], torch.Tensor):
                    h = args[0]
                    use_kwargs = False
                elif "hidden_states" in kwargs:
                    h = kwargs["hidden_states"]
                    use_kwargs = True
                else:
                    return args, kwargs

                route = ctx["route"]
                alpha = route["alpha"]  # (B, T, M) or (B, 1, M) during decode
                if alpha.size(1) != h.size(1):
                    alpha = alpha[:, -1:, :].expand(-1, h.size(1), -1)

                # Exact photoelectric vacuum silence: if alpha == 0 everywhere, skip all shell ops!
                if float(alpha.abs().max().item()) == 0.0:
                    return args, kwargs

                h_f = h.float()
                shell_delta = torch.zeros_like(h_f)
                selected = torch.where((alpha > 0.0).any(dim=(0, 1)) & shell.active_mask)[0]
                sample_alpha = alpha.mean(dim=(0, 1))
                dom_idx = int(sample_alpha.argmax().item()) if len(selected) > 0 else -1
                grad_on = torch.is_grad_enabled()

                for idx_t in selected:
                    i = int(idx_t.item())
                    br_share = float(sample_alpha[i].item())
                    orb_dtype = shell.orbitals[i].slots[slot].down.weight.dtype
                    h_orb = h_f if h_f.dtype == orb_dtype else h_f.to(orb_dtype)
                    if grad_on and i != dom_idx and br_share < 0.25:
                        with torch.no_grad():
                            br_out = shell.orbitals[i].forward_slot(slot, h_orb).float()
                    else:
                        br_out = shell.orbitals[i].forward_slot(slot, h_orb).float()
                    if ctx.get("capture_sleep_io") and i == ctx.get("sleep_branch_id"):
                        assert h_f.size(0) == 1, "ValenceShellV2 sleep IO capture requires batch_size == 1."
                        p_end = min(int(ctx.get("prompt_end", h_f.size(1))), h_f.size(1))
                        t_start = max(0, p_end - 1)
                        t_end = max(t_start + 1, h_f.size(1) - 1)
                        ctx["sleep_slot_x"][slot].append(h_f[0, t_start:t_end, :].detach().clone())
                        ctx["sleep_slot_y"][slot].append(br_out[0, t_start:t_end, :].detach().clone())
                    shell_delta = shell_delta + alpha[..., i : i + 1] * br_out

                # Context-bound Cross-Lingual SimHash Engram (already gated by active alpha mass!)
                engram_emb = route.get("engram_emb")
                if engram_emb is not None:
                    if engram_emb.size(1) != h_f.size(1):
                        engram_emb = engram_emb[:, -1:, :].expand(-1, h_f.size(1), -1)
                    mem_delta = shell.engram.read_slot(engram_emb, h_f, slot)
                else:
                    mem_delta = torch.zeros_like(h_f)

                # Unified depth-aware norm-bounded residual envelope (Invariant: ||h' - h|| <= rho_s ||h||)
                delta = shell_delta + mem_delta
                h_mag = h_f.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                d_mag = delta.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                rho_s = 0.30 + 0.15 * (slot / max(1, len(shell.inject_layers) - 1))
                delta = delta * torch.clamp((rho_s * h_mag) / d_mag, max=1.0)
                ctx["deltas"].append(delta)

                h_new = (h_f + delta).to(h.dtype)
                if use_kwargs:
                    new_kw = dict(kwargs)
                    new_kw["hidden_states"] = h_new
                    return args, new_kw
                return (h_new, *args[1:]), kwargs

            return _pre_hook

        tapped = set(self.immune_layers) | {self.route_layer}
        for l_idx in sorted(tapped):
            self._hooks.append(self._layers[l_idx].register_forward_hook(_make_tap_hook(l_idx)))
        for l_idx in self.inject_layers:
            self._hooks.append(self._layers[l_idx].register_forward_pre_hook(_make_inject_hook(l_idx), with_kwargs=True))

    def _on_route_layer(self, h_route: torch.Tensor, ctx: Dict[str, Any]) -> None:
        if ctx.get("proton_only"):
            if ctx.get("capture_prompt_vec"):
                c_lim_p = min(int(ctx.get("prompt_end", h_route.size(1))), h_route.size(1))
                c_start, c_end = self._content_slice(c_lim_p)
                ctx["raw_prompt_vec"] = h_route[:, c_start:c_end, :].detach().float().mean(dim=1)
                if ctx.get("prompt_only_slice") is not None:
                    ps, pe = ctx["prompt_only_slice"]
                    ctx["raw_q_only_vec"] = h_route[:, ps:pe, :].detach().float().mean(dim=1)
            return

        if ctx.get("cached_route") is not None:
            ctx["route"] = ctx["cached_route"]
            return

        bsz, seq_len, _ = h_route.shape
        if ctx.get("cached_prompt_vec") is not None:
            p_vec = ctx["cached_prompt_vec"]
        else:
            c_lim = min(int(ctx.get("prompt_end", seq_len)), seq_len)
            c_start, c_end = self._content_slice(c_lim)
            raw_p = h_route[:, c_start:c_end, :].detach().float().mean(dim=1)
            p_vec = self.whitener(raw_p)
            ctx["prompt_vec"] = p_vec

        if not self.active_mask.any():
            zero_a = h_route.new_zeros((bsz, seq_len, self.max_branches), dtype=torch.float32)
            one_a0 = h_route.new_ones((bsz, seq_len), dtype=torch.float32)
            ctx["route"] = {
                "alpha": zero_a,
                "alpha_0": one_a0,
                "ood_margin": h_route.new_full((bsz,), -1.0, dtype=torch.float32),
                "aux_loss": h_route.new_tensor(0.0, dtype=torch.float32),
                "engram_emb": None,
                "state": "proton_fallback",
                "prompt_vec": p_vec,
            }
            return

        # Evaluate WorkFunctionRouter over single content-anchored prompt vector (1x instead of Tx!)
        rout = self.router(p_vec.unsqueeze(1))  # (B, 1, M)
        _, _lam_e, phi_e = self.router._get_eval_tensors()
        margins_1 = (rout.energies.float() - phi_e.view(1, 1, -1)).clone()  # (B, 1, M)

        # Multi-modal sub-key routing for merged orbitals: evaluate strictly over tight preserved
        # Yukawa balls (avoiding bloated midpoint OOD volume between merged orthogonal domains!)
        if self._orbital_subkeys:
            qn = F.normalize(p_vec.float(), dim=-1, eps=1e-6)  # (B, d)
            for m_id, sub_list in self._orbital_subkeys.items():
                if not self.active_mask[m_id] or not sub_list:
                    continue
                best_m = qn.new_full((bsz,), -1e9, dtype=torch.float32)
                for sk_vec, sk_lam, sk_phi in sub_list:
                    cos_s = torch.matmul(qn, sk_vec.float()).clamp(-1.0, 1.0)
                    r_s = torch.sqrt(torch.clamp(2.0 * (1.0 - cos_s), min=0.0) + 1e-12) - 1e-6
                    e_s = self.router.yukawa_energy(r_s, torch.tensor(sk_lam, device=qn.device, dtype=torch.float32))
                    best_m = torch.maximum(best_m, e_s - sk_phi)
                margins_1[:, 0, m_id] = best_m

        margins_act = margins_1.masked_fill(~self.active_mask.view(1, 1, -1), -1e9)
        K_1 = F.relu(margins_act)
        g_1 = torch.expm1(torch.clamp(K_1 / max(self.router.tau_emit, 1e-4), max=20.0))
        if self.top_k < self.max_branches:
            tk_idx = torch.topk(margins_act, k=self.top_k, dim=-1).indices
            tk_mask = torch.zeros_like(margins_act, dtype=torch.bool).scatter(-1, tk_idx, True)
            g_1 = g_1 * tk_mask.float()
        gamma_0 = float(self.router.gamma_0.item())
        Z_1 = gamma_0 + g_1.sum(dim=-1, keepdim=True)
        alpha_1 = g_1 / Z_1
        alpha_0_1 = (gamma_0 / Z_1).squeeze(-1)

        forced_branch = ctx.get("forced_branch")
        train_target = ctx.get("train_target_orbital")
        is_train = bool(ctx.get("is_training", False))
        if forced_branch is not None:
            alpha_1 = torch.zeros_like(alpha_1)
            alpha_1[..., forced_branch] = 1.0
            alpha_0_1 = torch.zeros((bsz, 1), device=alpha_1.device, dtype=torch.float32)
        elif is_train and train_target is not None and float(alpha_1[..., train_target].mean().item()) < 0.25:
            # Align cold-sample floor (0.25) with inject/Fusi update gate so assigned orbital never hits a dead zone!
            alpha_1 = torch.zeros_like(alpha_1)
            alpha_1[..., train_target] = 1.0
            alpha_0_1 = torch.zeros((bsz, 1), device=alpha_1.device, dtype=torch.float32)

        # Myelin Lateral Insulation (inference-only when training an assigned orbital so myelin never crushes train_target!)
        if self.active_mask.sum().item() > 1 and forced_branch is None and not (is_train and train_target is not None):
            mean_a = alpha_1.mean(dim=(0, 1))
            dom = int(mean_a.argmax().item())
            h_dom = float(self.orbital_myelin[dom].item())
            if h_dom >= 0.75 and float(mean_a[dom].item()) >= 0.55:
                insul = torch.full_like(mean_a, 1.0 - 0.85 * h_dom)
                insul[dom] = 1.0
                alpha_ins = alpha_1 * insul.view(1, 1, -1)
                active_mass = (1.0 - alpha_0_1).clamp(min=0.0).unsqueeze(-1)
                alpha_1 = alpha_ins * (active_mass / alpha_ins.sum(dim=-1, keepdim=True).clamp(min=1e-6))

        # Single-scale alpha_0 epistemic state classification (preserve raw pre-clamp alpha_0 for telemetry/AUROC!)
        alpha_0_raw = alpha_0_1.clone()
        mean_a0 = float(alpha_0_raw.mean().item())
        engram_fam = float(self.engram.familiarity(p_vec, alpha_1[:, 0, :], min_head_matches=1).mean().item())
        if mean_a0 >= 0.999:
            ep_state = "proton_fallback"
        elif mean_a0 > 0.35:
            ep_state = "domain_ood_unknown"
        else:
            ep_state = "shell_known"

        # Guarantee exact 0.0000 shell + Engram delta on proton_fallback (prefill/decode parity!) and abstained OOD,
        # while retaining raw continuous alpha_0_raw in ctx["route"]["alpha_0"]!
        if not torch.is_grad_enabled() and (
            ep_state == "proton_fallback" or (ep_state == "domain_ood_unknown" and ctx.get("abstain_on_ood", False))
        ):
            alpha_1 = torch.zeros_like(alpha_1)

        # Fetch SimHash Engram ONCE per prompt (B, 1, d_val) instead of T redundant hashes!
        engram_emb = self.engram.fetch_embedding(
            p_vec.unsqueeze(1),
            alpha_1,
            engram_dropout=float(ctx.get("engram_dropout", 0.0)),
            training=bool(ctx.get("is_training", False)),
            require_seen_gate=not bool(ctx.get("is_training", False)),
        )

        # Active-only ood_margin (never polluted by inactive zero slots)
        ood_margin = margins_act.max(dim=-1).values.mean(dim=-1)
        alpha = alpha_1.expand(bsz, seq_len, -1)
        alpha_0 = alpha_0_raw.expand(bsz, seq_len)

        ctx["route"] = {
            "alpha": alpha,
            "alpha_0": alpha_0,
            "ood_margin": ood_margin,
            "engram_fam": engram_fam,
            "aux_loss": rout.aux_loss,
            "engram_emb": engram_emb,
            "state": ep_state,
            "prompt_vec": p_vec,
        }

    # --------------------------------------------------------------------------
    # Calibration (Whitener + Neutral SimHash + TwoSignalCytokineGate)
    # --------------------------------------------------------------------------
    @torch.no_grad()
    def _extract_immune_record(
        self, text: str, q_only_ids: Optional[torch.Tensor] = None
    ) -> Dict[str, Any]:
        """Run one pure Frozen-Proton pass to extract multi-layer representations & pred_stats.

        When `q_only_ids` is supplied and matches the prefix of `text`'s formatted token IDs
        up to the question's content end, extracts `raw_q_only_vec` in the same forward pass.
        """
        input_ids = self._encode_prompt(text)

        q_slice: Optional[Tuple[int, int]] = None
        if q_only_ids is not None:
            q_ids = q_only_ids.to(self.device)
            q_cs, q_ce = self._content_slice(int(q_ids.size(1)))
            if q_ce <= input_ids.size(1) and torch.equal(input_ids[0, :q_ce], q_ids[0, :q_ce]):
                q_slice = (q_cs, q_ce)

        ctx_dict: Dict[str, Any] = {
            "proton_only": True,
            "capture_prompt_vec": True,
            "capture_immune": True,
            "prompt_end": int(input_ids.size(1)),
            "prompt_only_slice": q_slice,
            "immune_means": {},
            "immune_lasts": {},
        }
        with self._scoped_ctx(ctx_dict):
            out = self.backbone(input_ids=input_ids, use_cache=False)
            logits = self.lm_head(out.last_hidden_state).float()

        # Token-level predictive stats matching ThymicImmuneGate's 6-channel format:
        # [mean_nll, std_nll, max_nll, mean_ent, std_ent, adj_token_repeat]
        c_start, c_end = self._content_slice(int(input_ids.size(1)))
        c_ids = input_ids[0, c_start:c_end]
        if c_ids.numel() >= 2:
            sh_logits = logits[0, c_start : c_end - 1, :]
            sh_tgt = input_ids[0, c_start + 1 : c_end]
            nlls = F.cross_entropy(sh_logits, sh_tgt, reduction="none")
            probs = F.softmax(sh_logits, dim=-1)
            ents = -(probs * (probs + 1e-12).log()).sum(dim=-1)
            adj_rep = (c_ids[1:] == c_ids[:-1]).float().mean()
            pred_stats = torch.tensor(
                [
                    float(nlls.mean().item()),
                    float(nlls.std(unbiased=False).item()),
                    float(nlls.max().item()),
                    float(ents.mean().item()),
                    float(ents.std(unbiased=False).item()),
                    float(adj_rep.item()),
                ],
                device=self.device,
                dtype=torch.float32,
            )
        else:
            pred_stats = torch.zeros(6, device=self.device, dtype=torch.float32)

        return {
            "layer_means": dict(ctx_dict["immune_means"]),
            "layer_lasts": dict(ctx_dict["immune_lasts"]),
            "pred_stats": pred_stats,
            "raw_prompt_vec": ctx_dict["raw_prompt_vec"][0],
            "raw_q_only_vec": ctx_dict["raw_q_only_vec"][0] if "raw_q_only_vec" in ctx_dict else None,
        }

    @torch.no_grad()
    def calibrate_neutral_systems(self, neutral_prompts: Sequence[str]) -> None:
        """Calibrate Whitener, Neutral SimHash mask, and TwoSignalCytokineGate strictly on unlabeled Self."""
        records = [self._extract_immune_record(p) for p in neutral_prompts]
        raw_vecs = torch.stack([r["raw_prompt_vec"] for r in records], dim=0)
        self.whitener.fit(raw_vecs)
        white_vecs = self.whitener(raw_vecs)
        self._vacuum_vectors = white_vecs.detach().clone()
        self.engram.calibrate_neutral(white_vecs)
        self.immune_gate.reset_memory()
        self.immune_gate.calibrate(records)
        for r in records:
            self.immune_gate.register_anchor(r)

    # --------------------------------------------------------------------------
    # Orbital Spawning (alpha_0-Driven Mitosis) & Blom Calibration
    # --------------------------------------------------------------------------
    @torch.no_grad()
    def _mask_inactive_router_slots(self) -> None:
        """Silence unallocated router slots so they never enter top-k or compress Pauli d_nn."""
        inactive = ~self.active_mask
        if inactive.any():
            self.router.keys.data[inactive].zero_()
            self.router.raw_phi.data[inactive].fill_(8.0)
            self.router._invalidate_cache()

    @torch.no_grad()
    def _recalibrate_router_orbitals(self) -> None:
        """Closed-form Blom calibration of WorkFunctionRouter (lambda_i, Phi_i) over active orbitals."""
        # CRITICAL: zero inactive ghost keys BEFORE calibrating so dead slots never compress Pauli d_nn!
        self._mask_inactive_router_slots()
        active_ids = torch.where(self.active_mask)[0].tolist()
        if not active_ids:
            return
        xs, ys = [], []
        for idx in active_ids:
            pts = self._orbital_samples.get(idx, [])
            if pts:
                stacked = torch.stack(pts, dim=0).to(self.device)
                xs.append(stacked)
                ys.append(torch.full((stacked.size(0),), idx, dtype=torch.long, device=self.device))
        if not xs:
            self._mask_inactive_router_slots()
            return
        X_all = torch.cat(xs, dim=0)
        y_all = torch.cat(ys, dim=0)
        self.router.calibrate_from_clusters(
            X_all,
            y_all,
            X_vacuum=self._vacuum_vectors,
            z_id=None,  # Unified sample-size-aware Blom rule!
            vac_quantile=0.98,
            vac_margin=0.015,
            use_loo_correction=True,
            loo_power=0.25,
        )
        # Prevent newborn 1-2 shot OR repeated single-fact point orbitals from collapsing lambda_i -> lambda_min
        lam_cur = self.router.effective_lambda().clone()
        phi_cur = self.router.effective_phi(lam_cur).clone()
        adjusted_ids: List[int] = []
        for idx in active_ids:
            pts = self._orbital_samples.get(idx, [])
            low_spread = len(pts) < 3
            if not low_spread and pts:
                st_pts = F.normalize(torch.stack(pts, dim=0).float(), dim=-1)
                c_pt = F.normalize(st_pts.mean(dim=0, keepdim=True), dim=-1)
                mean_r = float(torch.sqrt(torch.clamp(2.0 * (1.0 - (st_pts * c_pt).sum(dim=-1)), min=0.0) + 1e-12).mean().item())
                low_spread = mean_r < 0.12
            if low_spread and float(lam_cur[idx].item()) < 0.45:
                lam_cur[idx] = 0.50
                adjusted_ids.append(idx)
        if adjusted_ids:
            self.router.set_lambda_target(lam_cur)
            lam_eff_new = self.router.effective_lambda()
            k_norm_new = F.normalize(self.router.keys.float(), dim=-1, eps=1e-6)
            q_vac = F.normalize(self._vacuum_vectors.float(), dim=-1, eps=1e-6) if (self._vacuum_vectors is not None and self._vacuum_vectors.numel() > 0) else None
            for idx in adjusted_ids:
                # Recompute base_phi AT lam_eff_new[idx] for r_cut = 0.52 (cos >= 0.865) to preserve Yukawa r/lam scaling!
                r_tgt = torch.tensor(0.52, device=lam_eff_new.device, dtype=torch.float32)
                base_phi = float(self.router.yukawa_energy(r_tgt, lam_eff_new[idx]).item())
                if q_vac is not None:
                    cos_v = torch.matmul(q_vac, k_norm_new[idx]).clamp(-1.0, 1.0)
                    r_v = torch.sqrt(torch.clamp(2.0 * (1.0 - cos_v), min=0.0) + 1e-12)
                    e_v = self.router.yukawa_energy(r_v, lam_eff_new[idx])
                    vac_hi = float(torch.quantile(e_v, q=0.98).item()) + 0.015
                    base_phi = max(base_phi, min(vac_hi, 0.48))
                phi_cur[idx] = min(0.48, max(0.05, base_phi))
            self.router.set_phi_target(phi_cur)
        self._mask_inactive_router_slots()

    def _yukawa_cutoff_radius(self, phi: float, lam: float) -> float:
        """Exact monotonic bisection inverse r_cut in [0, 2.0] such that E(r_cut; lam) == phi."""
        phi_c = min(0.999, max(1e-4, float(phi)))
        lam_c = max(1e-3, float(lam))
        beta = float(self.router.beta_yuk)
        lo, hi = 0.0, 2.0
        for _ in range(24):
            mid = 0.5 * (lo + hi)
            u = mid / lam_c
            e_mid = math.exp(-min(u, 40.0)) / (1.0 + beta * u)
            if e_mid > phi_c:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def _calibrate_subkey_ball(self, vecs: List[torch.Tensor]) -> Tuple[torch.Tensor, float, float]:
        """Compute Blom-calibrated (proto, sk_lam, sk_phi) for a sub-cluster on a merged orbital."""
        pts = F.normalize(torch.stack([v.detach().float() for v in vecs], dim=0), dim=-1, eps=1e-6)
        proto = F.normalize(pts.mean(dim=0), dim=-1, eps=1e-6)
        n_i = pts.size(0)
        r_vals = torch.sqrt(torch.clamp(2.0 * (1.0 - torch.matmul(pts, proto)), min=0.0) + 1e-12)
        m_i = float(r_vals.mean().item())
        s_i = float(r_vals.std(unbiased=(n_i > 1)).item()) if n_i > 1 else 0.08
        if n_i <= 2 or (m_i < 0.08 and s_i < 0.03):
            s_i = max(s_i, max(0.15 * m_i, 0.08))
            m_i = max(m_i, 0.22)
        sk_lam = min(1.50, max(0.50, 1.25 * m_i))
        z_i = float(self.router._auto_sample_z(n_i))
        r_cut = min(1.20, max(0.45, m_i + z_i * s_i))
        lam_t = torch.tensor(sk_lam, device=proto.device, dtype=torch.float32)
        sk_phi = float(self.router.yukawa_energy(torch.tensor(r_cut, device=proto.device, dtype=torch.float32), lam_t).item())
        if self._vacuum_vectors is not None and self._vacuum_vectors.numel() > 0:
            q_vac = F.normalize(self._vacuum_vectors.float(), dim=-1, eps=1e-6)
            r_v = torch.sqrt(torch.clamp(2.0 * (1.0 - torch.matmul(q_vac, proto)), min=0.0) + 1e-12)
            vac_hi = float(torch.quantile(self.router.yukawa_energy(r_v, lam_t), q=0.98).item()) + 0.015
            e_core = float(self.router.yukawa_energy(torch.tensor(m_i, device=proto.device, dtype=torch.float32), lam_t).item())
            sk_phi = max(sk_phi, min(vac_hi, 0.85 * e_core))
        sk_phi = min(0.48, max(0.05, sk_phi))
        return proto, sk_lam, sk_phi

    def _snapshot_mutable_shell(self) -> Dict[str, Any]:
        """Lightweight atomic snapshot of all mutable shell state (~4-15 MB) for transactional learn_batch rollback."""
        return {
            "active_mask": self.active_mask.clone(),
            "orbital_utility": self.orbital_utility.clone(),
            "orbital_myelin": self.orbital_myelin.clone(),
            "orbital_shocks": self.orbital_shocks.clone(),
            "orbital_idle": self.orbital_idle.clone(),
            "orbital_merges": self.orbital_merges.clone(),
            "router_keys": self.router.keys.data.clone(),
            "router_lam": self.router.raw_lambda.data.clone(),
            "router_phi": self.router.raw_phi.data.clone(),
            "orbital_params": [[p.data.clone() for p in orb.parameters()] for orb in self.orbitals],
            "engram_tables": self.engram.tables.data.clone(),
            "engram_seen": self.engram.branch_seen.clone(),
            "mom_state": {k: v.clone() for k, v in self._mom_state.items()},
            "rms_state": {k: v.clone() for k, v in self._rms_state.items()},
            "step_state": dict(self._step_state),
            "orbital_samples": {k: [t.clone() for t in v] for k, v in self._orbital_samples.items()},
            "orbital_subkeys": {k: [(kt.clone(), lf, pf) for (kt, lf, pf) in v] for k, v in self._orbital_subkeys.items()},
            "episodic_buffer": list(self.episodic_buffer),
            "episode_vecs": [v.clone() for v in self._episode_vecs],
            "events_len": len(self.events),
        }

    @torch.no_grad()
    def _restore_mutable_shell(self, snap: Dict[str, Any]) -> None:
        """Atomically restore all mutable shell state after an unlearnable batch (safe across merge/demyelination)."""
        self.active_mask.copy_(snap["active_mask"])
        self.orbital_utility.copy_(snap["orbital_utility"])
        self.orbital_myelin.copy_(snap["orbital_myelin"])
        self.orbital_shocks.copy_(snap["orbital_shocks"])
        self.orbital_idle.copy_(snap["orbital_idle"])
        self.orbital_merges.copy_(snap["orbital_merges"])
        self.router.keys.data.copy_(snap["router_keys"])
        self.router.raw_lambda.data.copy_(snap["router_lam"])
        self.router.raw_phi.data.copy_(snap["router_phi"])
        self.router._invalidate_cache()
        for orb, saved_ps in zip(self.orbitals, snap["orbital_params"]):
            for p, sp in zip(orb.parameters(), saved_ps):
                p.data.copy_(sp)
        self.engram.tables.data.copy_(snap["engram_tables"])
        self.engram.branch_seen.copy_(snap["engram_seen"])
        self._mom_state = snap["mom_state"]
        self._rms_state = snap["rms_state"]
        self._step_state = snap["step_state"]
        self._orbital_samples = snap["orbital_samples"]
        self._orbital_subkeys = snap["orbital_subkeys"]
        self.episodic_buffer = snap["episodic_buffer"]
        self.episode_vecs_restore(snap["episode_vecs"])
        del self.events[snap["events_len"]:]

    def episode_vecs_restore(self, vecs: List[torch.Tensor]) -> None:
        self._episode_vecs = vecs

    @torch.no_grad()
    def _spawn_orbital(self, anchor_vec: torch.Tensor) -> int:
        free = torch.where(~self.active_mask)[0]
        if len(free) == 0:
            # Simplified 2-step eviction when full: prune weakest unmyelinated -> ZoneRefining merge
            with torch.enable_grad():
                self.sleep_consolidate(make_room=True)
            free = torch.where(~self.active_mask)[0]
        if len(free) == 0:
            # Edge-case fallback (e.g. max_branches == 1 with hardened slot 0): recycle lowest-utility slot cleanly
            new_idx = int(self.orbital_utility.argmin().item())
            self._purge_orbital_episodes({new_idx})
        else:
            new_idx = int(free[0].item())
        self.active_mask[new_idx] = True
        self.orbitals[new_idx].reset_zero_init()
        self._clear_orbital_opt_state(new_idx)
        proto = F.normalize(anchor_vec.detach().float().reshape(-1), dim=-1, eps=1e-6)
        self.router.keys.data[new_idx].copy_(proto)
        self.router._invalidate_cache()
        self.orbital_utility[new_idx] = 0.0
        self.orbital_myelin[new_idx] = 0.0
        self.orbital_shocks[new_idx] = 0
        self.orbital_idle[new_idx] = 0
        self.orbital_merges[new_idx] = 0
        self._orbital_samples[new_idx] = [proto.clone()]
        self._orbital_subkeys.pop(new_idx, None)
        self.engram.clear_branch(new_idx)
        self._recalibrate_router_orbitals()
        self.events.append({"event": "mitosis", "orbital": new_idx})
        return new_idx

    # --------------------------------------------------------------------------
    # Isolated Fusi Adam-Fuse + Activity-Dependent Demyelination
    # --------------------------------------------------------------------------
    def _normalize_grad(self, name: str, p: nn.Parameter, beta1: float = 0.85, beta2: float = 0.95) -> torch.Tensor:
        g = p.grad.float().clamp(-2.0, 2.0)
        if beta1 > 0.0:
            m = self._mom_state.get(name)
            v = self._rms_state.get(name)
            t = self._step_state.get(name, 0) + 1
            if m is None or m.shape != g.shape:
                m = torch.zeros_like(g)
                v = torch.zeros_like(g)
                t = 1
            m.mul_(beta1).add_(g, alpha=1.0 - beta1)
            v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
            self._mom_state[name] = m
            self._rms_state[name] = v
            self._step_state[name] = t
            return (m / (1.0 - beta1 ** t)) / ((v / (1.0 - beta2 ** t)).sqrt() + 1e-5)
        v = self._rms_state.get(name)
        v = g.pow(2).clone() if (v is None or v.shape != g.shape) else v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
        self._rms_state[name] = v
        return g / (v.sqrt() + 1e-5)

    @torch.no_grad()
    def _apply_fusi_and_myelin(
        self,
        mean_loss: float,
        max_tok_loss: float,
        mean_alpha: torch.Tensor,
        lr_orbital: float = 2.0e-3,
        lr_engram: float = 1.2e-2,
        lr_scale: float = 1.0,
        train_target_orbital: Optional[int] = None,
    ) -> List[int]:
        """Update responsible orbitals with continuous Fusi myelin threshold + in-place demyelination."""
        demyelinated: List[int] = []

        # Decision-token mastery-gated myelination AND shock decay run BEFORE habituation early return
        # so zero-drift mastered steps continue to myelinate and clear old transient shocks!
        if mean_loss < 0.35 and max_tok_loss < 0.45:
            m_mean = (0.35 - mean_loss) / 0.35
            m_tok = (0.45 - max_tok_loss) / 0.45
            gain = 0.10 * (0.25 + 0.75 * min(m_mean, m_tok))
            self.orbital_utility = torch.clamp(self.orbital_utility + gain * mean_alpha * self.active_mask.float(), max=2.0)
            self.orbital_myelin = torch.clamp(self.orbital_utility, max=1.0)
            for i in torch.where(self.active_mask)[0].tolist():
                if float(mean_alpha[i].item()) >= 0.60 and int(self.orbital_shocks[i].item()) > 0:
                    self.orbital_shocks[i] = max(0, int(self.orbital_shocks[i].item()) - 1)

        # Biological Habituation Gate: exact 0.000000 drift when mastered!
        if mean_loss <= 0.05 and max_tok_loss <= 0.15:
            self.zero_grad(set_to_none=True)
            return demyelinated

        eff_loss = max(mean_loss, 0.35 * max_tok_loss)
        surprise = min(1.0, 0.25 + 0.75 * max(0.0, eff_loss - 0.05) / 0.15)
        dim_s = self._lr_dim_scale

        # Update active responsible orbitals
        for i in torch.where(self.active_mask)[0].tolist():
            resp = float(mean_alpha[i].item())
            if resp < 0.25:
                self.orbital_idle[i] += 1
                continue
            self.orbital_idle[i] = 0
            h_i = float(self.orbital_myelin[i].item())

            # Activity-Dependent Demyelination (in-place JIT bailout — zero separate sub_cores!)
            if (
                h_i >= 0.75
                and resp >= 0.60
                and mean_loss > 1.5
                and (train_target_orbital is None or i == train_target_orbital)
            ):
                inc = 2 if mean_loss > 3.0 else 1
                self.orbital_shocks[i] += inc
                if int(self.orbital_shocks[i].item()) >= 3:
                    self.active_mask[i] = False
                    self.orbitals[i].reset_zero_init()
                    self.orbital_myelin[i] = 0.0
                    self.orbital_utility[i] = 0.0
                    self.orbital_shocks[i] = 0
                    self.orbital_idle[i] = 0
                    self.orbital_merges[i] = 0
                    self._clear_orbital_opt_state(i)
                    self.engram.clear_branch(i)
                    demyelinated.append(i)
                    self.events.append({"event": "demyelination_bailout", "orbital": i, "loss": round(mean_loss, 3)})
                    continue
            elif h_i >= 0.75 and resp >= 0.60 and mean_loss < 0.6 and not (mean_loss < 0.35 and max_tok_loss < 0.45):
                self.orbital_shocks[i] = max(0, int(self.orbital_shocks[i].item()) - 1)

            # Continuous myelin Fusi fuse threshold tau_i = 0.65 * h_i^1.5 (smooth plastic -> hardened!)
            tau_i = 0.65 * (h_i ** 1.5)
            for p_name, p in self.orbitals[i].named_parameters():
                if p.grad is None:
                    continue
                full_name = f"orbitals.{i}.{p_name}"
                g_hat = self._normalize_grad(full_name, p, beta1=0.85, beta2=0.95)
                g_eff = torch.sign(g_hat) * F.relu(g_hat.abs() - tau_i)
                p.data.sub_((lr_orbital * lr_scale * dim_s * surprise) * g_eff.to(p.dtype))

        if demyelinated:
            self._mask_inactive_router_slots()

        # Branch-isolated Sparse Engram table update (responsibility-gated: resp >= 0.25!)
        if self.engram.tables.grad is not None:
            grad_all = self.engram.tables.grad.float().clamp(-2.0, 2.0)
            for b in torch.where(self.active_mask)[0].tolist():
                if float(mean_alpha[b].item()) < 0.25:
                    continue
                gb = grad_all[b]
                if float(gb.abs().max().item()) == 0.0:
                    continue
                key = f"engram.tables.{b}"
                v = self._rms_state.get(key)
                v = gb.pow(2).clone() if (v is None or v.shape != gb.shape) else v.mul_(0.90).addcmul_(gb, gb, value=0.10)
                self._rms_state[key] = v
                g_hat = gb / (v.sqrt() + 1e-5)
                self.engram.tables.data[b].sub_(
                    (lr_engram * lr_scale * math.sqrt(dim_s) * surprise) * g_hat.to(self.engram.tables.dtype)
                )
                self.engram.tables.data[b].clamp_(-4.0, 4.0)

        self.zero_grad(set_to_none=True)
        return demyelinated

    # --------------------------------------------------------------------------
    # Online Learning (`learn_batch`) with Zero-Regex Immune Screening
    # --------------------------------------------------------------------------
    def learn_batch(
        self,
        pairs: Sequence[Tuple[str, str]],
        steps: int = 8,
        batch_size: int = 4,
        engram_dropout: float = 0.25,
        hygiene_gate: bool = True,
        allow_spawn: bool = True,
        record_episode: bool = True,
        forced_orbital: Optional[int] = None,
        lr_scale: float = 1.0,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Online continual-learning step using all 4 unified v2 organs."""
        accepted_pairs: List[Tuple[str, str, torch.Tensor, Dict[str, Any]]] = []
        rejected_count = 0
        adopted_shifts = 0

        if not pairs or steps <= 0:
            return {"accepted": 0, "rejected": 0, "adopted_shifts": 0, "orbital": None, "loss": 0.0, "learnable": False}

        # 1. Zero-Regex Two-Signal Cytokine Hygiene Screening (single-pass when BPE prefix aligns)
        anchors_before = len(self.immune_gate._anchors_18)
        overwritten_anchors: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        overwritten_quarantine: Dict[int, Optional[Dict[str, Any]]] = {}

        def _rollback_accepted_immune() -> None:
            if not hygiene_gate:
                return
            if len(self.immune_gate._anchors_18) > anchors_before:
                del self.immune_gate._anchors_18[anchors_before:]
                del self.immune_gate._anchors_24[anchors_before:]
                del self.immune_gate._anchors_24l[anchors_before:]
                for qk in [k for k in self.immune_gate._quarantine if k >= anchors_before]:
                    self.immune_gate._quarantine.pop(qk, None)
            for idx_ow, (a18, a24, a24l) in overwritten_anchors.items():
                if idx_ow < len(self.immune_gate._anchors_18):
                    self.immune_gate._anchors_18[idx_ow] = a18
                    self.immune_gate._anchors_24[idx_ow] = a24
                    self.immune_gate._anchors_24l[idx_ow] = a24l
            for idx_q, q_entry in overwritten_quarantine.items():
                if q_entry is None:
                    self.immune_gate._quarantine.pop(idx_q, None)
                else:
                    self.immune_gate._quarantine[idx_q] = q_entry
            self.immune_gate._eff_conflict_thresh = None

        for q, a in pairs:
            q_ids = self._encode_prompt(q)
            rec = self._extract_immune_record(f"{q} {a}", q_only_ids=q_ids)
            raw_qv = rec.get("raw_q_only_vec")
            if raw_qv is None:
                q_rec = self._extract_immune_record(q)
                raw_qv = q_rec["raw_prompt_vec"]
            p_vec = self.whitener(raw_qv.unsqueeze(0))[0]
            if hygiene_gate:
                # Snapshot existing subject-matched anchor & quarantine BEFORE evaluate() in case accepted item mutates them
                pre_snap = None
                pre_q_entry = None
                cand_i = -1
                if self.immune_gate._anchors_18:
                    v18_p, v24_p, _ = self.immune_gate._anchor_vectors(rec)
                    A18_p = torch.stack(self.immune_gate._anchors_18, dim=0)
                    A24_p = torch.stack(self.immune_gate._anchors_24, dim=0)
                    s18_p = A18_p @ v18_p
                    sims_p = 0.5 * (s18_p + A24_p @ v24_p)
                    if hasattr(self.immune_gate, "subject_match_floor"):
                        subj_m = s18_p >= self.immune_gate.subject_match_floor
                        if bool(subj_m.any().item()):
                            cand_i = int(sims_p.masked_fill(~subj_m, -10.0).argmax().item())
                    else:
                        cand_i = int(sims_p.argmax().item())
                    if 0 <= cand_i < anchors_before:
                        if cand_i not in overwritten_anchors:
                            pre_snap = (
                                cand_i,
                                (
                                    self.immune_gate._anchors_18[cand_i].clone(),
                                    self.immune_gate._anchors_24[cand_i].clone(),
                                    self.immune_gate._anchors_24l[cand_i].clone(),
                                ),
                            )
                        if cand_i not in overwritten_quarantine:
                            q_cur = self.immune_gate._quarantine.get(cand_i)
                            pre_q_entry = copy.deepcopy(q_cur) if q_cur is not None else None
                dec: GateDecision = self.immune_gate.evaluate(rec, update_memory=True)
                if not dec.accepted:
                    rejected_count += 1
                    continue
                if 0 <= dec.matched_anchor < anchors_before and dec.matched_anchor == cand_i:
                    if cand_i not in overwritten_quarantine:
                        overwritten_quarantine[cand_i] = pre_q_entry
                if dec.adopted_shift:
                    adopted_shifts += 1
                    if pre_snap is not None and dec.matched_anchor == pre_snap[0]:
                        overwritten_anchors[pre_snap[0]] = pre_snap[1]
            accepted_pairs.append((q, a, p_vec, rec))

        if not accepted_pairs:
            return {"accepted": 0, "rejected": rejected_count, "adopted_shifts": adopted_shifts, "orbital": None, "loss": 0.0, "learnable": False}

        # Validate forced_orbital bounds ONCE so negative/out-of-range values can never leak to Step 3!
        valid_forced: Optional[int] = (
            int(forced_orbital)
            if (forced_orbital is not None and 0 <= int(forced_orbital) < self.max_branches and bool(self.active_mask[int(forced_orbital)].item()))
            else None
        )

        if valid_forced is None and not self.active_mask.any() and not allow_spawn:
            _rollback_accepted_immune()
            return {
                "accepted": len(accepted_pairs),
                "rejected": rejected_count,
                "adopted_shifts": adopted_shifts,
                "orbital": None,
                "loss": 0.0,
                "learnable": False,
            }

        # Atomic mutable-shell snapshot BEFORE Step 2 (safe across make_room merge, demyelination, and weight steps!)
        shell_snap = self._snapshot_mutable_shell()

        # 2. Single-Scale alpha_0 Mitosis Check on batch centroid (respects valid_forced, allow_spawn & sub-keys!)
        batch_proto = F.normalize(torch.stack([p for _, _, p, _ in accepted_pairs], dim=0).mean(dim=0), dim=-1)
        target_orbital: Optional[int] = None
        if valid_forced is not None:
            target_orbital = valid_forced
        elif not self.active_mask.any():
            target_orbital = self._spawn_orbital(batch_proto)
        else:
            self.router.eval()
            with torch.no_grad():
                r_chk = self.router(batch_proto.unsqueeze(0))
                _, _lam_c, phi_c = self.router._get_eval_tensors()
                m_chk = (r_chk.energies[0].float() - phi_c).clone()
                for m_id, sub_list in self._orbital_subkeys.items():
                    if not self.active_mask[m_id] or not sub_list:
                        continue
                    best_sub = -1e9
                    for sk_vec, sk_lam, sk_phi in sub_list:
                        cs = float(torch.dot(batch_proto.float(), sk_vec.float()).clamp(-1.0, 1.0).item())
                        rs = max(0.0, math.sqrt(max(0.0, 2.0 * (1.0 - cs)) + 1e-12) - 1e-6)
                        es = float(
                            self.router.yukawa_energy(
                                torch.tensor(rs, device=batch_proto.device),
                                torch.tensor(sk_lam, device=batch_proto.device),
                            ).item()
                        )
                        best_sub = max(best_sub, es - sk_phi)
                    m_chk[m_id] = best_sub
                m_chk = m_chk.masked_fill(~self.active_mask, -1e9)
                g_chk = torch.expm1(torch.clamp(F.relu(m_chk) / max(self.router.tau_emit, 1e-4), max=20.0))
                if self.top_k < self.max_branches:
                    tk_i = torch.topk(m_chk, k=self.top_k).indices
                    tk_m = torch.zeros_like(g_chk)
                    tk_m[tk_i] = 1.0
                    g_chk = g_chk * tk_m
                gamma_0 = float(self.router.gamma_0.item())
                a0_chk = float((gamma_0 / (gamma_0 + g_chk.sum())).item())
            if allow_spawn and a0_chk >= 0.65:
                target_orbital = self._spawn_orbital(batch_proto)
            else:
                target_orbital = int(m_chk.argmax().item())

        # Record clean samples into the orbital's cluster buffer & recalibrate WorkFunctionRouter
        # (Skip cluster mutation during offline sleep replay where record_episode=False!)
        if record_episode:
            orb_pts = self._orbital_samples.setdefault(target_orbital, [])
            for _, _, pv, _ in accepted_pairs:
                orb_pts.append(pv.detach().clone())
            if len(orb_pts) > 48:
                self._orbital_samples[target_orbital] = orb_pts[-48:]
            # Keep prototype key centered on orbital cluster mean
            with torch.no_grad():
                cent = F.normalize(torch.stack(self._orbital_samples[target_orbital], dim=0).mean(dim=0), dim=-1)
                self.router.keys.data[target_orbital].copy_(cent)
                self.router._invalidate_cache()
            # Keep Blom-calibrated sub-key balls accurate when training onto an already-merged orbital!
            if target_orbital in self._orbital_subkeys and self._orbital_subkeys[target_orbital]:
                sub_list = list(self._orbital_subkeys[target_orbital])
                sims_sk = [float(torch.dot(batch_proto.float(), sk_v.float()).item()) for sk_v, _, _ in sub_list]
                best_sk_i = int(max(range(len(sims_sk)), key=lambda i: sims_sk[i]))
                sk_proto, sk_lam, sk_phi = self._calibrate_subkey_ball([pv for _, _, pv, _ in accepted_pairs])
                if sims_sk[best_sk_i] < 0.75:
                    self._orbital_subkeys[target_orbital] = (sub_list + [(sk_proto, sk_lam, sk_phi)])[-4:]
                else:
                    old_v, old_lam, old_phi = sub_list[best_sk_i]
                    new_lam = max(old_lam, sk_lam)
                    r_old = self._yukawa_cutoff_radius(old_phi, old_lam)
                    r_sk = self._yukawa_cutoff_radius(sk_phi, sk_lam)
                    pts_b = F.normalize(torch.stack([pv.detach().float() for _, _, pv, _ in accepted_pairs], dim=0), dim=-1, eps=1e-6)
                    r_pts = torch.sqrt(torch.clamp(2.0 * (1.0 - torch.matmul(pts_b, old_v.float())), min=0.0) + 1e-12)
                    r_new = min(1.15, max(r_old, r_sk, float(r_pts.max().item()) + 0.06))
                    lam_nt = torch.tensor(new_lam, device=old_v.device, dtype=torch.float32)
                    new_phi = float(self.router.yukawa_energy(torch.tensor(r_new, device=old_v.device, dtype=torch.float32), lam_nt).item())
                    if self._vacuum_vectors is not None and self._vacuum_vectors.numel() > 0:
                        q_vac = F.normalize(self._vacuum_vectors.float(), dim=-1, eps=1e-6)
                        r_v = torch.sqrt(torch.clamp(2.0 * (1.0 - torch.matmul(q_vac, old_v.float())), min=0.0) + 1e-12)
                        vac_hi = float(torch.quantile(self.router.yukawa_energy(r_v, lam_nt), q=0.98).item()) + 0.015
                        e_core = float(self.router.yukawa_energy(torch.tensor(0.25, device=old_v.device, dtype=torch.float32), lam_nt).item())
                        new_phi = max(new_phi, min(vac_hi, 0.85 * e_core))
                    new_phi = min(0.48, max(0.05, new_phi))
                    sub_list[best_sk_i] = (old_v, new_lam, new_phi)
                    self._orbital_subkeys[target_orbital] = sub_list
            self._recalibrate_router_orbitals()

        # 3. Mini-batch Fusi Adam-Fuse optimization (supports dynamic sibling rescue on demyelination!)
        rng = random.Random(seed)
        train_pool: List[Tuple[str, str, torch.Tensor, Optional[Dict[str, Any]]]] = list(accepted_pairs)
        last_loss = 0.0
        first_loss: Optional[float] = None
        total_steps = int(steps)
        demyel_count = 0
        st = 0
        while st < total_steps:
            eff_bs = min(batch_size, len(train_pool))
            mb = [train_pool[i % len(train_pool)] for i in range(st * eff_bs, st * eff_bs + eff_bs)]
            if st > 0:
                rng.shuffle(mb)

            self.zero_grad(set_to_none=True)
            step_losses, step_max_toks, alphas_acc = [], [], []

            for q, a, _, _ in mb:
                f_ids, prompt_len = self._tokenize_qa(q, a)
                if f_ids.size(1) <= prompt_len:
                    continue

                labels = f_ids.clone()
                labels[:, :prompt_len] = -100

                ctx_step: Dict[str, Any] = {
                    "proton_only": False,
                    "prompt_end": prompt_len,
                    "is_training": True,
                    "engram_dropout": engram_dropout,
                    "forced_branch": valid_forced if (valid_forced is not None and bool(self.active_mask[valid_forced].item())) else None,
                    "train_target_orbital": target_orbital if (target_orbital is not None and bool(self.active_mask[target_orbital].item())) else None,
                    "deltas": [],
                }
                with self._scoped_ctx(ctx_step):
                    out = self.backbone(input_ids=f_ids, use_cache=False)
                    logits = self.lm_head(out.last_hidden_state).float()

                    shift_logits = logits[:, :-1, :].contiguous()
                    shift_labels = labels[:, 1:].contiguous()
                    tok_losses = F.cross_entropy(
                        shift_logits.view(-1, shift_logits.size(-1)),
                        shift_labels.view(-1),
                        ignore_index=-100,
                        reduction="none",
                    )
                    valid_toks = tok_losses[shift_labels.view(-1) != -100]
                    ce_loss = valid_toks.mean()
                    max_t = float(valid_toks.max().item())

                    delta_reg = sum(d.pow(2).mean() for d in ctx_step["deltas"]) / max(1, len(ctx_step["deltas"]))
                    loss = (ce_loss + 1e-3 * delta_reg) / float(len(mb))
                    if not loss.requires_grad:
                        continue
                    loss.backward()

                    step_losses.append(float(ce_loss.item()))
                    step_max_toks.append(max_t)
                    alphas_acc.append(ctx_step["route"]["alpha"].detach().mean(dim=(0, 1)))

            if not step_losses:
                st += 1
                continue
            mean_l = sum(step_losses) / len(step_losses)
            max_tl = max(step_max_toks)
            mean_a = torch.stack(alphas_acc, dim=0).mean(dim=0)
            if first_loss is None:
                first_loss = mean_l
            last_loss = mean_l

            demyel = self._apply_fusi_and_myelin(
                mean_l,
                max_tl,
                mean_a,
                lr_scale=lr_scale,
                train_target_orbital=target_orbital if (target_orbital is not None and bool(self.active_mask[target_orbital].item())) else None,
            )
            if demyel and (not allow_spawn or demyel_count >= 1):
                # Cleanly purge orphaned episodes/samples/subkeys and recalibrate surviving neighbors
                old_set = set(demyel)
                self._purge_orbital_episodes(old_set)
                for old_id in demyel:
                    self._orbital_samples.pop(old_id, None)
                    self._orbital_subkeys.pop(old_id, None)
                self._recalibrate_router_orbitals()
                break
            if demyel and allow_spawn:
                demyel_count += 1
                # 1. Retire conflicting old episodes & rescue non-conflicting sibling facts!
                old_set = set(demyel)
                saved_subkeys: List[Tuple[torch.Tensor, float, float]] = []
                for old_id in demyel:
                    saved_subkeys.extend(self._orbital_subkeys.pop(old_id, []))
                    self._orbital_samples.pop(old_id, None)
                new_qs = {q for q, _, _, _ in accepted_pairs}
                new_pvs = [pv.detach() for _, _, pv, _ in accepted_pairs]
                kept_buf: List[Tuple[str, str, int]] = []
                kept_vecs: List[torch.Tensor] = []
                siblings: List[Tuple[str, str, torch.Tensor, Optional[Dict[str, Any]]]] = []
                for (eq, ea, eb), ev in zip(self.episodic_buffer, self._episode_vecs):
                    if eb in old_set:
                        is_conflict = (eq in new_qs) or any(float(torch.dot(ev, npv).item()) >= 0.80 for npv in new_pvs)
                        if is_conflict:
                            continue  # retire stale superseded answer
                        siblings.append((eq, ea, ev.clone(), None))
                    kept_buf.append((eq, ea, eb))
                    kept_vecs.append(ev)

                # 2. Respawn fresh plastic orbital reusing freed slot (preserving merged sub-keys & merge flag!)
                target_orbital = self._spawn_orbital(batch_proto)
                if saved_subkeys:
                    self._orbital_subkeys[target_orbital] = saved_subkeys[-4:]
                    if len(saved_subkeys) >= 2:
                        self.orbital_merges[target_orbital] = max(1, len(saved_subkeys) - 1)

                # 3. Re-tag surviving sibling episodes & fold them into active training pool
                self.episodic_buffer = [
                    (eq, ea, target_orbital if eb in old_set else eb) for eq, ea, eb in kept_buf
                ]
                self._episode_vecs = kept_vecs
                rescued_vecs = [pv.detach().clone() for _, _, pv, _ in accepted_pairs] + [
                    sv.detach().clone() for _, _, sv, _ in siblings
                ]
                self._orbital_samples[target_orbital] = rescued_vecs[-48:]
                with torch.no_grad():
                    cent = F.normalize(torch.stack(self._orbital_samples[target_orbital], dim=0).mean(dim=0), dim=-1)
                    self.router.keys.data[target_orbital].copy_(cent)
                    self.router._invalidate_cache()
                self._recalibrate_router_orbitals()
                # Mark only verified surviving siblings immediately; accepted_pairs wait for learnable commit
                for _, _, sv, _ in siblings:
                    self.engram.mark_seen(sv.unsqueeze(0), branch_idx=target_orbital)

                if siblings:
                    seen_pool_q = {q for q, _, _, _ in train_pool}
                    for sq, sa, spv, srec in siblings:
                        if sq not in seen_pool_q:
                            train_pool.append((sq, sa, spv, srec))
                            seen_pool_q.add(sq)
                    batch_size = max(batch_size, min(4, len(train_pool)))
                total_steps = max(total_steps, st + 1 + 14)
            if not self.active_mask.any():
                break
            st += 1

        # 4. Deferred Engram & Episodic Commit (100% atomic rollback of immune + full shell state if unlearnable!)
        learnable = (first_loss is not None) and ((last_loss < 0.95) or ((first_loss - last_loss) >= 0.15))
        if not learnable:
            _rollback_accepted_immune()
            self._restore_mutable_shell(shell_snap)
        if learnable and target_orbital is not None and self.active_mask[target_orbital]:
            for q, a, pv, _ in accepted_pairs:
                self.engram.mark_seen(pv.unsqueeze(0), branch_idx=target_orbital)
                if record_episode:
                    self._record_episode(q, a, target_orbital, pv)

        return {
            "accepted": len(accepted_pairs),
            "rejected": rejected_count,
            "adopted_shifts": adopted_shifts,
            "orbital": target_orbital,
            "loss": round(last_loss, 4),
            "learnable": learnable,
        }

    def _record_episode(self, q: str, a: str, branch_id: int, p_vec: torch.Tensor) -> None:
        """Store episode with paraphrase-aware replacement of stale superseded answers."""
        pv_n = F.normalize(p_vec.detach().float().reshape(-1), dim=-1, eps=1e-6)
        # First check exact prompt match or high whitened paraphrase cosine on the same orbital
        for idx, ((eq, _ea, eb), ev) in enumerate(zip(self.episodic_buffer, self._episode_vecs)):
            if eq == q or (eb == branch_id and float(torch.dot(ev, pv_n).item()) >= 0.80):
                self.episodic_buffer[idx] = (q, a, branch_id)
                self._episode_vecs[idx] = pv_n
                return
        if len(self.episodic_buffer) >= self.max_episodes:
            counts: Dict[int, int] = {}
            for _, _, bid in self.episodic_buffer:
                counts[bid] = counts.get(bid, 0) + 1
            over = max(counts, key=counts.get)
            for idx, (_, _, bid) in enumerate(self.episodic_buffer):
                if bid == over:
                    self.episodic_buffer.pop(idx)
                    self._episode_vecs.pop(idx)
                    break
        self.episodic_buffer.append((q, a, branch_id))
        self._episode_vecs.append(pv_n)

    # --------------------------------------------------------------------------
    # Offline Sleep Consolidation (Merge First -> CE Replay -> ZoneRefining)
    # --------------------------------------------------------------------------
    @torch.no_grad()
    def _collect_orbital_io(
        self, b_id: int, pairs: Sequence[Tuple[str, str]]
    ) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
        """Collect exact decision-token + answer-token (h_in, h_out) pairs per injection slot."""
        num_slots = len(self.inject_layers)
        slot_x: Dict[int, List[torch.Tensor]] = {s: [] for s in range(num_slots)}
        slot_y: Dict[int, List[torch.Tensor]] = {s: [] for s in range(num_slots)}
        for q, a in pairs:
            f_ids, prompt_len = self._tokenize_qa(q, a)
            if f_ids.size(1) <= prompt_len:
                continue
            ctx_io: Dict[str, Any] = {
                "proton_only": False,
                "prompt_end": prompt_len,
                "forced_branch": b_id,
                "capture_sleep_io": True,
                "sleep_branch_id": b_id,
                "sleep_slot_x": slot_x,
                "sleep_slot_y": slot_y,
                "deltas": [],
            }
            with self._scoped_ctx(ctx_io):
                _ = self.backbone(input_ids=f_ids, use_cache=False)
        out: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        for s in range(num_slots):
            if slot_x[s]:
                out[s] = (torch.cat(slot_x[s], dim=0), torch.cat(slot_y[s], dim=0))
        return out

    def sleep_consolidate(
        self,
        replay_rounds: int = 1,
        zone_refine: bool = True,
        make_room: bool = False,
    ) -> Dict[str, Any]:
        """Simplified v2 Sleep: Merge/Evict First -> Per-Orbital CE Replay -> ZoneRefining."""
        stats: Dict[str, Any] = {
            "replayed": 0,
            "refined_slots": 0,
            "merged_slots": 0,
            "evicted": None,
            "merged": None,
        }
        just_merged_id: Optional[int] = None

        # Phase 1: Capacity Eviction / ZoneRefining Orbital Merge BEFORE Replay
        if make_room and int(self.active_mask.sum().item()) >= self.max_branches:
            active_ids = torch.where(self.active_mask)[0].tolist()
            # Step 1a: Prune weakest unproven/idle unmyelinated orbital (Apoptosis)
            weak = [i for i in active_ids if float(self.orbital_myelin[i].item()) < 0.20]
            if weak:
                victim = max(weak, key=lambda i: int(self.orbital_idle[i].item()))
                self.active_mask[victim] = False
                self.orbitals[victim].reset_zero_init()
                self.orbital_utility[victim] = 0.0
                self.orbital_myelin[victim] = 0.0
                self.orbital_shocks[victim] = 0
                self.orbital_idle[victim] = 0
                self.orbital_merges[victim] = 0
                self._clear_orbital_opt_state(victim)
                self.engram.clear_branch(victim)
                self._orbital_samples.pop(victim, None)
                self._orbital_subkeys.pop(victim, None)
                kept_b, kept_v = [], []
                for (eq, ea, eb), ev in zip(self.episodic_buffer, self._episode_vecs):
                    if eb != victim:
                        kept_b.append((eq, ea, eb))
                        kept_v.append(ev)
                self.episodic_buffer, self._episode_vecs = kept_b, kept_v
                self._recalibrate_router_orbitals()
                stats["evicted"] = victim
                self.events.append({"event": "apoptosis", "orbital": victim})
            elif len(active_ids) >= 2:
                # Step 1b: Anti-centroid pair selection + ZoneRefining direct-sum merge!
                keys = F.normalize(self.router.keys.detach().float(), dim=-1)
                best_pair = (active_ids[0], active_ids[1])
                best_score = -1e9
                for idx_a in range(len(active_ids)):
                    for idx_b in range(idx_a + 1, len(active_ids)):
                        ia, ib = active_ids[idx_a], active_ids[idx_b]
                        sc = float(torch.dot(keys[ia], keys[ib]).item()) - 0.14 * float(
                            self.orbital_merges[ia].item() + self.orbital_merges[ib].item()
                        )
                        if sc > best_score:
                            best_score = sc
                            best_pair = (ia, ib)
                keep_id, drop_id = best_pair
                pair_cos = float(torch.dot(keys[keep_id], keys[drop_id]).item())
                eps_keep = [(q, a) for q, a, bid in self.episodic_buffer if bid == keep_id]
                eps_drop = [(q, a) for q, a, bid in self.episodic_buffer if bid == drop_id]
                io_keep = self._collect_orbital_io(keep_id, eps_keep)
                io_drop = self._collect_orbital_io(drop_id, eps_drop)

                # Snapshot original calibrated (key, lam, phi) balls BEFORE merging so neither domain
                # loses routing coverage when two distant domains share one physical orbital!
                _, lam_pre, phi_pre = self.router._get_eval_tensors()
                sub_keep = list(self._orbital_subkeys.get(keep_id, [])) or [
                    (keys[keep_id].detach().clone(), float(lam_pre[keep_id].item()), float(phi_pre[keep_id].item()))
                ]
                sub_drop = list(self._orbital_subkeys.get(drop_id, [])) or [
                    (keys[drop_id].detach().clone(), float(lam_pre[drop_id].item()), float(phi_pre[drop_id].item()))
                ]

                for s_idx in range(len(self.inject_layers)):
                    br_k = self.orbitals[keep_id].slots[s_idx]
                    br_d = self.orbitals[drop_id].slots[s_idx]
                    xs_cat, ys_cat = [], []
                    if s_idx in io_keep:
                        xs_cat.append(io_keep[s_idx][0])
                        ys_cat.append(io_keep[s_idx][1])
                    if s_idx in io_drop:
                        xs_cat.append(io_drop[s_idx][0])
                        ys_cat.append(io_drop[s_idx][1])
                    cat_x = torch.cat(xs_cat, dim=0) if xs_cat else None
                    cat_y = torch.cat(ys_cat, dim=0) if ys_cat else None
                    can_zone_merge = (
                        pair_cos >= 0.65
                        and (s_idx in io_keep)
                        and (s_idx in io_drop)
                        and cat_x is not None
                        and cat_x.size(0) >= 4
                        and int(self.orbital_merges[keep_id].item()) == 0
                        and int(self.orbital_merges[drop_id].item()) == 0
                        and len(sub_keep) < 2
                        and len(sub_drop) < 2
                    )
                    if can_zone_merge:
                        # Cohesive unmerged sibling domains with IO on both sides -> ZoneRefining melt-zone merge
                        with torch.enable_grad():
                            res = self.zone_refiner.merge_branches(br_k, br_d, cat_x, cat_y, loss_type="mse")
                        br_k.load_state_dict(res.branch.state_dict())
                        stats["merged_slots"] += 1
                    else:
                        # Orthogonal domains (or sparse IO fallback) -> lossless half-rank top-energy packing
                        with torch.no_grad():
                            r_tot = br_k.rank
                            r_half = r_tot // 2
                            r_other = r_tot - r_half

                            def _top_neurons(br: LowRankBranch, bx_opt: Optional[torch.Tensor], k_keep: int) -> torch.Tensor:
                                w_norm = br.up.weight.float().norm(dim=0)
                                if bx_opt is not None and bx_opt.numel() > 0:
                                    act_rms = br.hidden_activations(bx_opt.float()).pow(2).mean(dim=0).sqrt() + 1e-6
                                    score = w_norm * act_rms
                                else:
                                    score = w_norm
                                return torch.topk(score, k=min(k_keep, br.rank), largest=True).indices

                            idx_k = _top_neurons(br_k, io_keep[s_idx][0] if s_idx in io_keep else None, r_half)
                            idx_d = _top_neurons(br_d, io_drop[s_idx][0] if s_idx in io_drop else None, r_other)
                            new_dw = torch.cat([br_k.down.weight.data[idx_k], br_d.down.weight.data[idx_d]], dim=0)
                            new_uw = torch.cat([br_k.up.weight.data[:, idx_k], br_d.up.weight.data[:, idx_d]], dim=1)
                            br_k.down.weight.data.copy_(new_dw)
                            br_k.up.weight.data.copy_(new_uw)
                            if br_k.down.bias is not None and br_d.down.bias is not None:
                                new_db = torch.cat([br_k.down.bias.data[idx_k], br_d.down.bias.data[idx_d]], dim=0)
                                br_k.down.bias.data.copy_(new_db)
                            stats["merged_slots"] += 1

                self.engram.merge_branch(keep_id, drop_id)
                self._clear_orbital_opt_state(keep_id)
                self._clear_orbital_opt_state(drop_id)
                with torch.no_grad():
                    new_k = F.normalize(0.50 * keys[keep_id] + 0.50 * keys[drop_id], dim=-1)
                    self.router.keys.data[keep_id].copy_(new_k)
                    self.active_mask[drop_id] = False
                    self.orbitals[drop_id].reset_zero_init()
                    self.orbital_merges[keep_id] = self.orbital_merges[keep_id] + self.orbital_merges[drop_id] + 1
                    self.orbital_shocks[keep_id] = 0
                    self.orbital_idle[keep_id] = 0
                    self.orbital_myelin[keep_id] *= 0.45
                    self.orbital_utility[keep_id] = self.orbital_myelin[keep_id].clone()
                    self.orbital_utility[drop_id] = 0.0
                    self.orbital_myelin[drop_id] = 0.0
                    self.orbital_shocks[drop_id] = 0
                    self.orbital_idle[drop_id] = 0
                    self.orbital_merges[drop_id] = 0
                    self._orbital_samples[keep_id] = (
                        self._orbital_samples.get(keep_id, []) + self._orbital_samples.get(drop_id, [])
                    )[-48:]
                    self._orbital_samples.pop(drop_id, None)
                    self._orbital_subkeys[keep_id] = (sub_keep + sub_drop)[-4:]
                    self._orbital_subkeys.pop(drop_id, None)
                    self.episodic_buffer = [
                        (q, a, keep_id if bid == drop_id else bid) for q, a, bid in self.episodic_buffer
                    ]
                self._recalibrate_router_orbitals()
                just_merged_id = keep_id
                stats["merged"] = (keep_id, drop_id)
                self.events.append({"event": "merge", "keep": keep_id, "drop": drop_id})

        # Phase 2: Per-Orbital Cluster-Balanced Hippocampal Causal-LM CE Replay (locked to owner b_id!)
        if replay_rounds > 0 and self.episodic_buffer:
            with torch.enable_grad():
                for r in range(replay_rounds):
                    for b_id in torch.where(self.active_mask)[0].tolist():
                        b_pairs = [(q, a) for q, a, bid in self.episodic_buffer if bid == b_id]
                        if not b_pairs:
                            continue
                        is_merged = (b_id == just_merged_id)
                        self.learn_batch(
                            b_pairs,
                            steps=20 if is_merged else 3,
                            batch_size=min(8 if is_merged else 4, len(b_pairs)),
                            engram_dropout=0.15,
                            hygiene_gate=False,
                            allow_spawn=False,
                            record_episode=False,
                            forced_orbital=b_id,
                            lr_scale=0.85 if is_merged else 0.35,
                            seed=100 + r * 17 + b_id,
                        )
                        stats["replayed"] += len(b_pairs)

        # Phase 3: Decision/Answer-Token ZoneRefining Spectral Purification + Brief CE Polish
        # (Skip on multi-domain merged orbitals so kNN slag cleavage never prunes a minority domain!)
        if zone_refine and self.episodic_buffer:
            for b_id in torch.where(self.active_mask)[0].tolist():
                if int(self.orbital_merges[b_id].item()) > 0 or len(self._orbital_subkeys.get(b_id, [])) >= 2:
                    continue
                b_eps = [(q, a) for q, a, bid in self.episodic_buffer if bid == b_id]
                if not b_eps:
                    continue
                io_b = self._collect_orbital_io(b_id, b_eps)
                refined_any = False
                for s_idx, (bx, by) in io_b.items():
                    if bx.size(0) >= 8:
                        res = self.zone_refiner.consolidate(
                            self.orbitals[b_id].slots[s_idx], bx, by, loss_type="mse"
                        )
                        self.orbitals[b_id].slots[s_idx].load_state_dict(res.branch.state_dict())
                        stats["refined_slots"] += 1
                        refined_any = True
                if refined_any:
                    self._clear_orbital_opt_state(b_id)
                    with torch.enable_grad():
                        self.learn_batch(
                            b_eps,
                            steps=2,
                            batch_size=min(4, len(b_eps)),
                            engram_dropout=0.15,
                            hygiene_gate=False,
                            allow_spawn=False,
                            record_episode=False,
                            forced_orbital=b_id,
                            lr_scale=0.25,
                            seed=900 + b_id,
                        )
        return stats

    # --------------------------------------------------------------------------
    # Inference (`chat`) with Exact Photoelectric Vacuum Fallback & Abstention
    # --------------------------------------------------------------------------
    @torch.no_grad()
    def chat(
        self,
        user_prompt: str,
        max_new_tokens: int = 24,
        abstain_on_ood: bool = True,
    ) -> Tuple[str, Dict[str, Any]]:
        input_ids = self._encode_prompt(user_prompt)
        prompt_len = int(input_ids.size(1))

        # Prefill pass through Frozen Proton + Photoelectric Compass
        ctx_pre: Dict[str, Any] = {
            "proton_only": False,
            "prompt_end": prompt_len,
            "abstain_on_ood": abstain_on_ood,
            "deltas": [],
        }
        with self._scoped_ctx(ctx_pre):
            out = self.backbone(input_ids=input_ids, use_cache=True)
            route = ctx_pre["route"]

        state = route["state"]
        alpha_0 = float(route["alpha_0"].mean().item())
        ood_margin = float(route["ood_margin"].mean().item())
        dom_orb = int(route["alpha"].mean(dim=(0, 1)).argmax().item()) if self.active_mask.any() else -1

        info = {
            "state": state,
            "alpha_0": round(alpha_0, 4),
            "ood_margin": round(ood_margin, 4),
            "engram_fam": round(float(route.get("engram_fam", 0.0)), 4),
            "dominant_orbital": dom_orb if (alpha_0 < 0.999 and state == "shell_known") else -1,
            "abstained": False,
        }

        if abstain_on_ood and state == "domain_ood_unknown":
            info["abstained"] = True
            return "I do not have verified knowledge on this specific query.", info

        if max_new_tokens <= 0:
            return "", info

        # Greedy autoregressive decode (O(1) cached route reuse + multi-EOS turn-end stopping!)
        past_kv = out.past_key_values
        logits = self.lm_head(out.last_hidden_state[:, -1:, :])
        next_tok = logits.argmax(dim=-1)
        first_id = int(next_tok.item())
        if first_id in self._stop_token_ids:
            return "", info
        gen_ids = [first_id]

        decode_route = {
            "alpha": route["alpha"][:, :1, :],
            "alpha_0": route["alpha_0"][:, :1],
            "engram_emb": route["engram_emb"],
            "state": state,
            "prompt_vec": route["prompt_vec"],
            "ood_margin": route["ood_margin"],
            "engram_fam": route.get("engram_fam", 0.0),
            "aux_loss": route["aux_loss"],
        }

        for _ in range(max_new_tokens - 1):
            ctx_dec: Dict[str, Any] = {
                "proton_only": (state == "proton_fallback"),
                "cached_route": decode_route,
                "prompt_end": prompt_len,
                "abstain_on_ood": abstain_on_ood,
                "deltas": [],
            }
            with self._scoped_ctx(ctx_dec):
                step_out = self.backbone(input_ids=next_tok, past_key_values=past_kv, use_cache=True)
            past_kv = step_out.past_key_values
            next_tok = self.lm_head(step_out.last_hidden_state[:, -1:, :]).argmax(dim=-1)
            tok_id = int(next_tok.item())
            if tok_id in self._stop_token_ids:
                break
            gen_ids.append(tok_id)

        ans = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        return ans, info

    # --------------------------------------------------------------------------
    # Persistence (`save_shell` / `load_shell`)
    # --------------------------------------------------------------------------
    @staticmethod
    def _cpu_tree(obj: Any) -> Any:
        if isinstance(obj, torch.Tensor):
            return obj.detach().cpu()
        if isinstance(obj, dict):
            return {k: ValenceShellV2._cpu_tree(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [ValenceShellV2._cpu_tree(v) for v in obj]
        if isinstance(obj, tuple):
            return tuple(ValenceShellV2._cpu_tree(v) for v in obj)
        return obj

    def save_shell(self, path: str) -> None:
        payload = {
            "meta": {
                "d_core": self.d_core,
                "max_branches": self.max_branches,
                "branch_rank": self.branch_rank,
                "inject_layers": tuple(self.inject_layers),
                "immune_layers": tuple(self.immune_layers),
                "route_layer": self.route_layer,
            },
            "whitener": self._cpu_tree(self.whitener.state_dict()),
            "router": self._cpu_tree(self.router.state_dict()),
            "orbitals": self._cpu_tree(self.orbitals.state_dict()),
            "engram": self._cpu_tree(self.engram.state_dict()),
            "immune_gate": self._cpu_tree(self.immune_gate.state_dict()),
            "active_mask": self.active_mask.cpu(),
            "orbital_utility": self.orbital_utility.cpu(),
            "orbital_myelin": self.orbital_myelin.cpu(),
            "orbital_shocks": self.orbital_shocks.cpu(),
            "orbital_idle": self.orbital_idle.cpu(),
            "orbital_merges": self.orbital_merges.cpu(),
            "orbital_samples": {k: [t.cpu() for t in v] for k, v in self._orbital_samples.items()},
            "orbital_subkeys": {
                k: [(kt.cpu(), float(lam_f), float(phi_f)) for (kt, lam_f, phi_f) in vs]
                for k, vs in self._orbital_subkeys.items()
            },
            "vacuum_vectors": self._vacuum_vectors.cpu() if self._vacuum_vectors is not None else None,
            "episodic_buffer": list(self.episodic_buffer),
            "episode_vecs": [v.cpu() for v in self._episode_vecs],
            "events": list(self.events),
            "mom_state": {k: v.cpu() for k, v in self._mom_state.items()},
            "rms_state": {k: v.cpu() for k, v in self._rms_state.items()},
            "step_state": dict(self._step_state),
        }
        torch.save(payload, path)

    def load_shell(self, path: str) -> None:
        payload = torch.load(path, map_location=self.device, weights_only=False)
        meta = payload.get("meta")
        if isinstance(meta, dict):
            expected = {
                "d_core": self.d_core,
                "max_branches": self.max_branches,
                "branch_rank": self.branch_rank,
                "inject_layers": tuple(self.inject_layers),
                "immune_layers": tuple(self.immune_layers),
                "route_layer": self.route_layer,
            }
            for mk, mv in expected.items():
                got = tuple(meta[mk]) if isinstance(meta.get(mk), (list, tuple)) else meta.get(mk)
                if mk in meta and got != mv:
                    raise ValueError(
                        f"Incompatible shell checkpoint '{mk}': checkpoint has {got}, target shell has {mv}."
                    )
        elif "active_mask" in payload and int(payload["active_mask"].numel()) != self.max_branches:
            raise ValueError(
                f"Incompatible shell checkpoint max_branches={int(payload['active_mask'].numel())} vs {self.max_branches}."
            )
        self.whitener.load_state_dict(payload["whitener"])
        self.router.load_state_dict(payload["router"])
        self.orbitals.load_state_dict(payload["orbitals"])
        self.engram.load_state_dict(payload["engram"])
        self.immune_gate.load_state_dict(payload["immune_gate"])
        self.active_mask.copy_(payload["active_mask"].to(self.device))
        self.orbital_utility.copy_(payload["orbital_utility"].to(self.device))
        self.orbital_myelin.copy_(payload["orbital_myelin"].to(self.device))
        self.orbital_shocks.copy_(payload["orbital_shocks"].to(self.device))
        self.orbital_idle.copy_(payload["orbital_idle"].to(self.device))
        self.orbital_merges.copy_(payload["orbital_merges"].to(self.device))
        self._orbital_samples = {int(k): [t.to(self.device) for t in v] for k, v in payload["orbital_samples"].items()}
        self._orbital_subkeys = {
            int(k): [(kt.to(self.device), float(lam_f), float(phi_f)) for (kt, lam_f, phi_f) in vs]
            for k, vs in payload.get("orbital_subkeys", {}).items()
        }
        vv = payload.get("vacuum_vectors")
        self._vacuum_vectors = vv.to(self.device) if vv is not None else None
        self.episodic_buffer = list(payload["episodic_buffer"])
        epv = payload.get("episode_vecs")
        if epv is not None and len(epv) == len(self.episodic_buffer):
            self._episode_vecs = [v.to(self.device) for v in epv]
        else:
            # Backward-compatibility fallback for older checkpoints without episode_vecs
            self._episode_vecs = []
            for eq, _ea, _eb in self.episodic_buffer:
                qr = self._extract_immune_record(eq)
                self._episode_vecs.append(self.whitener(qr["raw_prompt_vec"].unsqueeze(0))[0])
        self.events = list(payload.get("events", []))
        self._mom_state = {str(k): v.to(self.device) for k, v in payload.get("mom_state", {}).items()}
        self._rms_state = {str(k): v.to(self.device) for k, v in payload.get("rms_state", {}).items()}
        self._step_state = {str(k): int(v) for k, v in payload.get("step_state", {}).items()}
        self.router._invalidate_cache()
