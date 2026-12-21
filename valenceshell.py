import gc
import inspect
import math
import os
import random
import re
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from transformers import AutoModelForImageTextToText
except ImportError:
    AutoModelForImageTextToText = None

try:
    from transformers import BitsAndBytesConfig
except ImportError:
    BitsAndBytesConfig = None


# ==============================================================================
# CAPACITY PROFILES (1B/CPU vs. Gemma-4-E4B/GPU Auto-Scaling)
# ==============================================================================
CAPACITY_PROFILES = {
    "small": {
        "branch_rank": 64,
        "max_branches": 8,
        "max_subcores": 4,
        "mem_slots": 1024,
        "max_episodes": 256,
        "inject_ratios": (0.46, 0.69, 0.92),
        "route_ratio": 0.31,
    },
    "e4b": {
        "branch_rank": 128,
        "max_branches": 16,
        "max_subcores": 6,
        "mem_slots": 4096,
        "max_episodes": 512,
        "inject_ratios": (0.48, 0.64, 0.80, 0.93),
        "route_ratio": 0.36,
    },
}


# ==============================================================================
# 0. NEUTRAL CALIBRATION POOL (Anisotropy Removal / All-but-the-Top Whitening)
# Bilingual calibration pool (26 Turkish + 14 English neutral sentences), kept verbatim for paper reproducibility.
# ==============================================================================
DEFAULT_CALIBRATION_TEXTS = [
    "Bugün hava nasıl olacak?",
    "Türkiye'nin başkenti neresidir?",
    "Su kaç derecede kaynar ve buharlaşır?",
    "Fotosentez hangi organelde gerçekleşir?",
    "Bir cisim yüksekten bırakıldığında ne olur?",
    "Mıknatıs demiri nasıl çeker?",
    "Elektrik akımı iletken telden nasıl geçer?",
    "Işık boşlukta hangi hızla yayılır?",
    "Osmanlı İmparatorluğu ne zaman kurulmuştur?",
    "Asal sayılar matematikte nasıl tanımlanır?",
    "Kalp insan vücudunda ne işe yarar?",
    "Ses dalgaları havada nasıl ilerler?",
    "Depremler yer kabuğunda neden oluşur?",
    "Kimyasal tepkimelerde enerji nasıl korunur?",
    "Kışın hava sıcaklığı neden düşer?",
    "Bir atomun çekirdeğinde hangi parçacıklar vardır?",
    "Güneş sistemindeki en büyük gezegen hangisidir?",
    "Bitkiler büyümek için nelere ihtiyaç duyar?",
    "Basınç arttıkça gazların hacmi nasıl değişir?",
    "Sıcaklık düşünce maddelerin yoğunluğu nasıl değişir?",
    "İnsan gözü renkleri nasıl algılar?",
    "Mevsimler dünyanın hareketiyle nasıl oluşur?",
    "Rüzgar enerjisi elektrik üretmek için nasıl kullanılır?",
    "Demir neden nemli ortamda paslanır?",
    "Bilgisayar işlemcileri verileri hangi sistemle işler?",
    "Denizlerdeki gelgit olayı neyin etkisiyle gerçekleşir?",
    "What is the weather like today?",
    "What is the capital of a country?",
    "At what temperature does water boil at sea level?",
    "How does photosynthesis work in green plants?",
    "Why do objects fall toward the ground under gravity?",
    "How does a magnet attract iron and steel?",
    "What is the chemical symbol for common elements?",
    "How fast does light travel through empty space?",
    "How many days are there in a standard calendar year?",
    "Which planet is the largest in the solar system?",
    "How do sound waves travel through the air?",
    "What is the main function of the human heart?",
    "Why do seasons change throughout the year?",
    "How are prime numbers defined in mathematics?",
]


class _EarlyStopRoute(Exception):
    """Internal signal to skip layers after route_layer during calibration."""


class _AbstainEarly(Exception):
    """Internal signal to skip upper layers when an epistemic OOD abstention decision is made."""


# ==============================================================================
# 1. PROTON ANISOTROPY REMOVER (All-but-the-Top Whitening)
# ==============================================================================
class ProtonWhitener(nn.Module):
    def __init__(self, d_core: int, num_pcs: int = 5):
        super().__init__()
        self.d_core = d_core
        self.num_pcs = num_pcs
        self.register_buffer("mean", torch.zeros(d_core))
        self.register_buffer("top_pcs", torch.zeros(num_pcs, d_core))
        self.register_buffer("calibrated", torch.tensor(False))

    @torch.no_grad()
    def fit(self, vectors: torch.Tensor):
        """vectors: (N, H) hidden representations from the neutral reference pool."""
        x = vectors.float()
        mu = x.mean(dim=0)
        xc = x - mu
        _, _, vh = torch.linalg.svd(xc, full_matrices=False)
        k = min(self.num_pcs, vh.size(0))
        self.mean.copy_(mu)
        self.top_pcs.zero_()
        self.top_pcs[:k].copy_(vh[:k])
        self.calibrated.fill_(True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        if self.calibrated:
            xc = xf - self.mean
            proj = torch.matmul(xc, self.top_pcs.T)
            xc = xc - torch.matmul(proj, self.top_pcs)
        else:
            xc = xf
        return F.normalize(xc, dim=-1, eps=1e-6)


# ==============================================================================
# 2. SHARED BUILDING BLOCK: MULTI-LAYER ZERO-INIT LOW-RANK RESIDUAL CIRCUIT
# ==============================================================================
class ResidualBottleneck(nn.Module):
    def __init__(self, d_core: int, rank: int = 64):
        super().__init__()
        self.down = nn.Linear(d_core, rank)
        self.act = nn.GELU()
        # bias=False on the up projection prevents input-independent constant-label shortcuts
        # (e.g., collapsing to the last seen word) and forces x-conditioned rule learning.
        self.up = nn.Linear(rank, d_core, bias=False)
        self.reset_zero_init()

    def reset_zero_init(self):
        nn.init.kaiming_uniform_(self.down.weight, a=0.0)
        nn.init.zeros_(self.down.bias)
        # Zero-initialized output projection -> newly spawned branches/neutrons do not perturb the Proton.
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.act(self.down(x)))


class MultiLayerCircuit(nn.Module):
    """Low-rank circuit attached in parallel to designated injection layers."""

    def __init__(self, d_core: int, num_slots: int, rank: int = 64):
        super().__init__()
        self.blocks = nn.ModuleList(
            [ResidualBottleneck(d_core, rank=rank) for _ in range(num_slots)]
        )

    def reset_zero_init(self):
        for blk in self.blocks:
            blk.reset_zero_init()

    def forward_slot(self, slot_idx: int, x: torch.Tensor) -> torch.Tensor:
        return self.blocks[slot_idx](x)


# ==============================================================================
# 3. PROTON-ANCHORED ENGRAM MEMORY (Inspired by DeepSeek Engram)
#    Multi-head token + bigram hash addressing with in-layer context gating.
#    Zero-initialized tables: unseen n-grams produce strictly 0.0 output.
# ==============================================================================
class AnchorLookupMemory(nn.Module):
    """
    Deterministic token/bigram hash-addressed, context-gated episodic memory
    inspired by DeepSeek Engram. Operates without a fuse threshold (tau = 0).
    """

    def __init__(
        self,
        d_core: int,
        num_inject_layers: int,
        num_slots: int = 1024,
        engram_dim: int = 64,
        num_heads: int = 4,
        gate_dim: int = 64,
    ):
        super().__init__()
        self.d_core = d_core
        self.num_inject_layers = num_inject_layers
        self.num_slots = num_slots
        self.engram_dim = engram_dim
        self.num_heads = num_heads
        self.total_dim = engram_dim * num_heads

        # Zero-initialized Engram tables -> unseen n-grams output 0.0
        self.tables = nn.ModuleList(
            [nn.Embedding(num_slots, engram_dim) for _ in range(num_heads)]
        )
        for tbl in self.tables:
            nn.init.zeros_(tbl.weight)

        self.key_projs = nn.ModuleList(
            [nn.Linear(self.total_dim, gate_dim, bias=False) for _ in range(num_inject_layers)]
        )
        self.q_projs = nn.ModuleList(
            [nn.Linear(d_core, gate_dim, bias=False) for _ in range(num_inject_layers)]
        )
        self.val_projs = nn.ModuleList(
            [nn.Linear(self.total_dim, d_core, bias=False) for _ in range(num_inject_layers)]
        )
        for i in range(num_inject_layers):
            nn.init.orthogonal_(self.key_projs[i].weight)
            nn.init.orthogonal_(self.q_projs[i].weight)
            nn.init.orthogonal_(self.val_projs[i].weight, gain=0.8)
            # Freeze shared read projections so only sparse token/bigram tables are updated,
            # preventing cross-task interference/forgetting in shared projection weights.
            self.key_projs[i].weight.requires_grad = False
            self.q_projs[i].weight.requires_grad = False
            self.val_projs[i].weight.requires_grad = False

        self.register_buffer("primes", torch.tensor([1315423911, 2654435761, 97531, 40503], dtype=torch.long))
        self.register_buffer("seen_mask", torch.zeros(num_slots, dtype=torch.bool))
        self.register_buffer("seen_bigram_mask", torch.zeros(num_slots, dtype=torch.bool))
        self.register_buffer("seen_bigram_mask_2", torch.zeros(num_slots, dtype=torch.bool))
        self.register_buffer("common_bigram_mask", torch.zeros(num_slots, dtype=torch.bool))
        self.register_buffer("common_bigram_mask_2", torch.zeros(num_slots, dtype=torch.bool))
        self.register_buffer("special_ids", torch.zeros(0, dtype=torch.long))

    def set_special_ids(self, token_ids: list[int]):
        uniq = sorted({int(x) for x in token_ids if x is not None})
        self.special_ids = torch.tensor(uniq, dtype=torch.long, device=self.primes.device)

    def _content_mask(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.special_ids.numel() == 0:
            return torch.ones_like(input_ids, dtype=torch.float32)
        is_special = torch.isin(input_ids.long(), self.special_ids)
        return (~is_special).float()

    def _hash_ngrams(self, input_ids: torch.Tensor, prev_token_ids: torch.Tensor | None = None) -> torch.Tensor:
        """input_ids: (B, T) -> (B, T, num_heads) deterministic hash indices."""
        b, t = input_ids.shape
        ids = input_ids.long()
        if prev_token_ids is None:
            prev = torch.zeros_like(ids)
            if t > 1:
                prev[:, 1:] = ids[:, :-1]
        else:
            prev = torch.zeros_like(ids)
            prev[:, 0] = prev_token_ids.long().view(-1)
            if t > 1:
                prev[:, 1:] = ids[:, :-1]

        hashes = []
        for h in range(self.num_heads):
            p1 = self.primes[h % len(self.primes)]
            p2 = self.primes[(h + 1) % len(self.primes)]
            if h < self.num_heads // 2:
                idx = (ids * p1 + h * 7919) % self.num_slots
            else:
                idx = (ids * p1 + prev * p2 + h * 7919) % self.num_slots
            hashes.append(idx)
        return torch.stack(hashes, dim=-1)

    @torch.no_grad()
    def mark_seen(self, input_ids: torch.Tensor):
        idx = self._hash_ngrams(input_ids)
        mask = self._content_mask(input_ids) > 0
        self.seen_mask[idx[..., 0][mask]] = True
        if self.num_heads > 2:
            prev_mask = torch.zeros_like(mask)
            if mask.size(1) > 1:
                prev_mask[:, 1:] = mask[:, :-1]
            bi_mask = mask & prev_mask
            if bi_mask.any():
                self.seen_bigram_mask[idx[..., 2][bi_mask]] = True
                if self.num_heads > 3:
                    self.seen_bigram_mask_2[idx[..., 3][bi_mask]] = True

    @torch.no_grad()
    def mark_common_bigrams(self, input_ids: torch.Tensor):
        """Marks general-language bigrams observed in the neutral calibration texts."""
        if self.num_heads <= 2:
            return
        idx = self._hash_ngrams(input_ids)
        mask = self._content_mask(input_ids) > 0
        prev_mask = torch.zeros_like(mask)
        if mask.size(1) > 1:
            prev_mask[:, 1:] = mask[:, :-1]
        bi_mask = mask & prev_mask
        if bi_mask.any():
            self.common_bigram_mask[idx[..., 2][bi_mask]] = True
            if self.num_heads > 3:
                self.common_bigram_mask_2[idx[..., 3][bi_mask]] = True

    @torch.no_grad()
    def bigram_hit_ratio(self, input_ids: torch.Tensor) -> float:
        """
        Measures the fraction of domain-specific (non-common) learned bigrams in a query
        using a 2-head Bloom filter to reduce false domain_ood triggers from hash collisions (p -> p^2).
        """
        if self.num_heads <= 2 or not self.seen_bigram_mask.any():
            return 0.0
        idx = self._hash_ngrams(input_ids)
        mask = self._content_mask(input_ids) > 0
        prev_mask = torch.zeros_like(mask)
        if mask.size(1) > 1:
            prev_mask[:, 1:] = mask[:, :-1]
        bi_mask = mask & prev_mask
        if not bi_mask.any():
            return 0.0
        h2 = idx[..., 2][bi_mask]
        if self.num_heads > 3 and self.seen_bigram_mask_2.any():
            h3 = idx[..., 3][bi_mask]
            is_common = self.common_bigram_mask[h2] & self.common_bigram_mask_2[h3]
            is_seen = self.seen_bigram_mask[h2] & self.seen_bigram_mask_2[h3]
        else:
            is_common = self.common_bigram_mask[h2]
            is_seen = self.seen_bigram_mask[h2]
        novel_mask = ~is_common
        total = int(novel_mask.sum().item())
        if total == 0:
            return 0.0
        hits = int((is_seen & novel_mask).sum().item())
        return hits / total

    def lookup_embed(
        self,
        input_ids: torch.Tensor,
        prev_token_ids: torch.Tensor | None = None,
        dropout_p: float = 0.0,
    ) -> torch.Tensor:
        idx = self._hash_ngrams(input_ids, prev_token_ids=prev_token_ids)
        parts = [self.tables[h](idx[..., h]) for h in range(self.num_heads)]
        emb = torch.cat(parts, dim=-1)  # (B, T, total_dim)
        emb = emb * self._content_mask(input_ids).unsqueeze(-1)
        if dropout_p > 0.0:
            # Full-sample Engram Dropout: completely zeros Engram on dropped samples so
            # plastic branches learn abstract/XOR rules rather than relying on n-gram shortcuts.
            keep = (torch.rand(emb.shape[0], 1, 1, device=emb.device) >= dropout_p).float()
            emb = emb * keep
        return emb

    def read(self, engram_emb: torch.Tensor, h_layer: torch.Tensor, layer_slot: int) -> torch.Tensor:
        """DeepSeek Engram-style in-layer context-gated memory read."""
        q = F.normalize(self.q_projs[layer_slot](h_layer), dim=-1, eps=1e-6)
        k = F.normalize(self.key_projs[layer_slot](engram_emb), dim=-1, eps=1e-6)
        gate = torch.sigmoid((q * k).sum(dim=-1, keepdim=True) * 4.0)
        val = self.val_projs[layer_slot](engram_emb)
        return gate * val


# ==============================================================================
# 4. VALENCESHELL (Universal Hook Architecture — Gemma-3, Gemma-4 & Qwen2.5)
#    - Model-agnostic multi-layer injection via PyTorch forward_hook / pre_hook
#    - Native compatibility with Gemma-4 PLE (per_layer_inputs), KV-sharing, and multimodal wrappers
#    - Engram Dropout (prevents gradient starvation for abstract rule generalization)
#    - Structured neural activity telemetry logging
# ==============================================================================
class ValenceShell(nn.Module):
    def __init__(
        self,
        model_path: str = "./gemma-3-1b-it",
        branch_rank: int | None = None,
        max_branches: int | None = None,
        max_subcores: int | None = None,
        mem_slots: int | None = None,
        max_episodes: int | None = None,
        top_k_branches: int = 2,
        temp: float = 0.12,
        route_layer: int | None = None,
        inject_layers: tuple[int, ...] | None = None,
        calibrate_whitener: bool = True,
        profile: str = "auto",
        load_in_4bit: bool | str = False,
        device: str = None,
    ):
        super().__init__()
        self.model_path = model_path
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.backbone_dtype = (
            torch.bfloat16
            if (self.device == "cuda" and torch.cuda.is_bf16_supported())
            else (torch.float16 if self.device == "cuda" else torch.float32)
        )
        self.is_4bit = self._resolve_4bit(load_in_4bit, model_path)

        quant_tag = "4bit-nf4" if self.is_4bit else str(self.backbone_dtype)
        print(f"[ValenceShell] Loading: {model_path} ({self.device}, {quant_tag})")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        base_model = self._load_base_model(model_path)

        # --- PROTON (Core_0): Compatible resolution for Gemma-3 CausalLM and Gemma-4 Multimodal/E4B ---
        # Keep only the text backbone (language_model) in multimodal Gemma-4 to save VRAM.
        inner_model = getattr(base_model, "model", base_model)
        if hasattr(inner_model, "language_model"):
            self.backbone = inner_model.language_model
        else:
            self.backbone = inner_model

        self.lm_head = base_model.get_output_embeddings()
        if self.lm_head is None:
            self.lm_head = getattr(base_model, "lm_head", None)
        if self.lm_head is None:
            raise RuntimeError("Could not find lm_head / output embeddings in the model.")

        text_cfg = getattr(self.backbone, "config", getattr(base_model.config, "text_config", base_model.config))
        # Release VRAM held by unused multimodal (vision/audio) towers
        del base_model
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()

        if not self.is_4bit:
            self.backbone.to(self.device)
            self.lm_head.to(self.device)
        for p in self.backbone.parameters():
            p.requires_grad = False
        for p in self.lm_head.parameters():
            p.requires_grad = False
        self.backbone.eval()

        # Transformers version compatibility (cache vs. past_key_values)
        fwd_params = inspect.signature(self.backbone.forward).parameters
        self._cache_kwarg = "cache" if "cache" in fwd_params else "past_key_values"

        self.d_core = int(text_cfg.hidden_size)
        self._layers = getattr(self.backbone, "layers", getattr(self.backbone, "h", None))
        if self._layers is None:
            raise RuntimeError("Could not find transformer layer list (.layers / .h) on backbone.")
        self.num_layers = int(getattr(text_cfg, "num_hidden_layers", len(self._layers)))

        # Resolve capacity profile (auto selects 'e4b' for deeper/wider models)
        if profile == "auto":
            self.profile_name = "e4b" if (self.num_layers >= 34 or self.d_core >= 2048) else "small"
        elif profile in CAPACITY_PROFILES:
            self.profile_name = profile
        else:
            raise ValueError(f"Unknown profile: {profile}. Options: auto, small, e4b")

        p_cfg = CAPACITY_PROFILES[self.profile_name]
        branch_rank = int(branch_rank if branch_rank is not None else p_cfg["branch_rank"])
        max_branches = int(max_branches if max_branches is not None else p_cfg["max_branches"])
        max_subcores = int(max_subcores if max_subcores is not None else p_cfg["max_subcores"])
        mem_slots = int(mem_slots if mem_slots is not None else p_cfg["mem_slots"])
        max_episodes = int(max_episodes if max_episodes is not None else p_cfg["max_episodes"])

        self.branch_rank = branch_rank
        self.max_branches = max_branches
        self.max_subcores = max_subcores
        self.top_k_branches = max(1, int(top_k_branches))
        self.temp = temp

        # Proportional route_layer and inject_layers based on backbone depth and profile
        if inject_layers is None:
            ratios = p_cfg["inject_ratios"]
            raw_layers = [
                min(self.num_layers - 1, max(2, int(round(self.num_layers * r))))
                for r in ratios
            ]
            # Deduplicate overlapping layers and guarantee at least 1 injection layer
            self.inject_layers = tuple(sorted(set(raw_layers)))
        else:
            self.inject_layers = tuple(sorted(l for l in inject_layers if 0 <= l < self.num_layers))
            if not self.inject_layers:
                self.inject_layers = (self.num_layers - 1,)

        self.start_inject_layer = self.inject_layers[0]
        if route_layer is None:
            default_r = max(1, int(round(self.num_layers * p_cfg["route_ratio"])))
            self.route_layer = min(default_r, max(0, self.start_inject_layer - 1))
        else:
            self.route_layer = min(route_layer, max(0, self.start_inject_layer - 1))

        self.inject_layer_to_slot = {l: idx for idx, l in enumerate(self.inject_layers)}
        num_slots = len(self.inject_layers)
        # Width/depth-normalized learning-rate scale (1B=1.0, E4B≈0.41 to prevent overshooting)
        self._lr_dim_scale = min(
            1.0,
            math.sqrt((1152.0 / self.d_core) * (64.0 / branch_rank) * (3.0 / max(1, num_slots))),
        )
        self._tmpl_prefix_len, self._tmpl_suffix_len, tmpl_token_ids = self._detect_template_margins()
        print(
            f"[ValenceShell] Proton: {self.num_layers} layers, d={self.d_core} | "
            f"profile={self.profile_name} (rank={branch_rank}, branches={max_branches}, top_k={self.top_k_branches}, engram={mem_slots}, lr_x={self._lr_dim_scale:.2f}) | "
            f"route=L{self.route_layer}, inject={self.inject_layers} | tmpl=({self._tmpl_prefix_len}, {self._tmpl_suffix_len})"
        )

        # --- ANISOTROPY REMOVER (Proton Whitener) ---
        self.whitener = ProtonWhitener(self.d_core, num_pcs=8 if self.d_core >= 2048 else 5)

        # --- NEUTRONS (CoreHub Sub-Core Slots) ---
        self.sub_cores = nn.ModuleList(
            [MultiLayerCircuit(self.d_core, num_slots=num_slots, rank=branch_rank) for _ in range(max_subcores)]
        )

        # --- PLASTIC BRANCHES (Valence = 0, Inner Shell = 1) ---
        self.branch_keys = nn.Parameter(torch.randn(max_branches, self.d_core) * 0.15)
        self.branches = nn.ModuleList(
            [MultiLayerCircuit(self.d_core, num_slots=num_slots, rank=branch_rank) for _ in range(max_branches)]
        )

        # --- EXTERNAL ENGRAM LOOKUP MEMORY ---
        self.lookup = AnchorLookupMemory(
            self.d_core, num_inject_layers=num_slots, num_slots=max(mem_slots, 1024)
        )
        # Auto-mask template prefix/suffix tokens and punctuation so shared
        # formatting tokens (?, :, |) do not leak labels across tasks.
        special_tokens = list(getattr(self.tokenizer, "all_special_ids", [])) + list(tmpl_token_ids)
        for t in [
            "\n", "user", "model", "assistant", "system",
            "<end_of_turn>", "<|turn>", "<turn|>", "<|thought|>", "<|/thought|>",
            "<|im_start|>", "<|im_end|>", "<|start_header_id|>", "<|end_header_id|>",
            "<|eot_id|>", "<|end|>", "<think>", "</think>",
            "?", ":", ".", ",", "|", "(", ")", "[", "]", "=", "-",
        ]:
            tid = self.tokenizer.convert_tokens_to_ids(t)
            if isinstance(tid, int) and tid >= 0:
                special_tokens.append(tid)
        self.lookup.set_special_ids(special_tokens)

        # Universal stop-token set (compatible with Gemma-3/4, Qwen2.5/3, Llama-3, Mistral, Phi)
        self._stop_token_ids: set[int] = set()
        eos_id = self.tokenizer.eos_token_id
        if isinstance(eos_id, (list, tuple, set)):
            self._stop_token_ids.update(int(x) for x in eos_id if x is not None)
        elif isinstance(eos_id, int):
            self._stop_token_ids.add(eos_id)
        for st_tok in ["<end_of_turn>", "<turn|>", "<|eot_id|>", "<|eom_id|>", "<|im_end|>", "<|endoftext|>", "<|end|>"]:
            tid = self.tokenizer.convert_tokens_to_ids(st_tok)
            if isinstance(tid, int) and tid >= 0 and tid != getattr(self.tokenizer, "unk_token_id", -1):
                self._stop_token_ids.add(tid)

        # --- LIFECYCLE, HARDENING, AND TRACKING BUFFERS ---
        self.register_buffer("branch0_ready", torch.tensor(False))
        self.register_buffer("res_ema", torch.tensor(0.0))
        self.register_buffer("spawn_cooldown", torch.tensor(0))

        self.register_buffer("active_mask", torch.zeros(max_branches, dtype=torch.bool))
        self.active_mask[0] = True
        self.register_buffer("branch_utility", torch.zeros(max_branches))
        self.register_buffer("branch_hardness", torch.zeros(max_branches))
        self.register_buffer("branch_idle_steps", torch.zeros(max_branches, dtype=torch.long))
        self.register_buffer("branch_shell", torch.zeros(max_branches, dtype=torch.long))  # 0: valence, 1: inner
        self.register_buffer("branch_merge_count", torch.zeros(max_branches, dtype=torch.long))

        self.register_buffer("branch_ctx_ema", torch.zeros(max_branches, self.d_core))
        self.register_buffer("branch_diversity", torch.zeros(max_branches))

        self.register_buffer("subcore_active", torch.zeros(max_subcores, dtype=torch.bool))
        self.register_buffer("subcore_keys", torch.zeros(max_subcores, self.d_core))
        self.register_buffer("subcore_hardness", torch.ones(max_subcores))
        self.register_buffer("subcore_shock_strikes", torch.zeros(max_subcores, dtype=torch.long))
        self.register_buffer("subcore_idle_steps", torch.zeros(max_subcores, dtype=torch.long))

        self.register_buffer("novel_streak", torch.tensor(0))

        # Per-parameter Adam/RMS state for scale-normalized fuse updates
        self._mom_state: dict[int, torch.Tensor] = {}
        self._rms_state: dict[int, torch.Tensor] = {}
        self._step_state: dict[int, int] = {}

        # Sleep-Phase Hippocampal Replay Buffer (+ fast routing vector cache)
        self.max_episodes = max_episodes
        self.episodic_buffer: list[list[str]] = []
        self._episode_vecs: dict[str, torch.Tensor] = {}

        # Axis 4: Autonomous Reward-Based Experience Buffer (Best-of-N self-verified trajectories)
        self.reward_buffer: dict[str, dict] = {}

        # Axes 5-6: Epistemic Hygiene, Hippocampal Quarantine & Anti-Exploit State
        self._conflict_quarantine: dict[str, dict] = {}
        self._hygiene_stats: dict[str, int] = {
            "rejected_junk": 0,
            "quarantined_conflict": 0,
            "blocked_aleatoric": 0,
            "blocked_exploit": 0,
            "deferred_skipped": 0,
            "accepted": 0,
        }

        # Neural Activity Telemetry Log & Ablation Switches (default = full architecture)
        self.event_log: list[dict] = []
        self.step_counter: int = 0
        self.pauli_weight: float = 0.02
        self.hardening_enabled: bool = True

        # Universal hook execution context and persistent hook handles
        self._hook_ctx: dict | None = None
        self._hook_handles: list = []
        self._register_proton_hooks()

        # Keep ValenceShell components in float32 for numerical stability
        self.whitener.to(self.device, dtype=torch.float32)
        self.sub_cores.to(self.device, dtype=torch.float32)
        self.branches.to(self.device, dtype=torch.float32)
        self.lookup.to(self.device, dtype=torch.float32)
        self.branch_keys.data = self.branch_keys.data.to(self.device, dtype=torch.float32)
        for name, buf in self.named_buffers():
            if not name.startswith(("backbone.", "lm_head.")):
                buf.data = buf.data.to(self.device)

        if calibrate_whitener:
            self.calibrate_whitener(DEFAULT_CALIBRATION_TEXTS)

    def _resolve_4bit(self, load_in_4bit: bool | str, model_path: str) -> bool:
        if self.device != "cuda":
            return False
        if isinstance(load_in_4bit, bool):
            return load_in_4bit
        if str(load_in_4bit).lower() == "auto":
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            lower = model_path.lower()
            is_large = any(tok in lower for tok in ("e4b", "4b", "7b", "8b", "9b", "12b", "27b"))
            return is_large and vram_gb < 22.0
        return str(load_in_4bit).lower() in ("1", "true", "yes")

    def _load_base_model(self, model_path: str):
        load_kwargs: dict = {"low_cpu_mem_usage": True}
        if self.is_4bit:
            if BitsAndBytesConfig is None:
                raise RuntimeError("4-bit loading requires `bitsandbytes` to be installed (pip install bitsandbytes).")
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=self.backbone_dtype,
            )
            load_kwargs["device_map"] = {"": self.device}
        else:
            load_kwargs["dtype"] = self.backbone_dtype

        try:
            return AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
        except TypeError:
            if "dtype" in load_kwargs:
                load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
            try:
                return AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
            except ValueError:
                if AutoModelForImageTextToText is not None:
                    return AutoModelForImageTextToText.from_pretrained(model_path, **load_kwargs)
                raise
        except ValueError:
            if AutoModelForImageTextToText is not None:
                return AutoModelForImageTextToText.from_pretrained(model_path, **load_kwargs)
            raise

    # --------------------------------------------------------------------------
    # UNIVERSAL PROTON HOOKS (Gemma-3, Gemma-4 E4B, Llama, Qwen compatible)
    # --------------------------------------------------------------------------
    def _register_proton_hooks(self):
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()

        # 1) Capture whitened Proton coordinates from route_layer output
        h_route = self._layers[self.route_layer].register_forward_hook(self._on_route_layer_out)
        self._hook_handles.append(h_route)

        # 2) Inject ValenceShell circuits in parallel into inject_layers inputs
        for layer_idx, slot in self.inject_layer_to_slot.items():
            h_inj = self._layers[layer_idx].register_forward_pre_hook(
                self._make_inject_pre_hook(slot), with_kwargs=True
            )
            self._hook_handles.append(h_inj)

    def _on_route_layer_out(self, module, inputs, output):
        ctx = self._hook_ctx
        if ctx is None:
            return

        h_out = output[0] if isinstance(output, tuple) else output
        h_route = h_out.float().detach()
        ctx["h_route"] = h_route

        if ctx.get("stop_after_route"):
            raise _EarlyStopRoute()

        route = self._compute_routing(
            h_route,
            prompt_end=ctx.get("prompt_end"),
            cached_prompt_vec=ctx.get("cached_prompt_vec"),
            forced_unit=ctx.get("forced_unit"),
        )
        ctx["route"] = route

        # Make OOD + epistemic decision in a single pass on chat step 0 (prefill).
        if ctx.get("eval_epistemic"):
            p_res = route["prompt_res"]
            eff_res = route.get("subspace_res", p_res)
            in_ids = ctx["input_ids"]
            c_start, c_end = self._content_slice(in_ids.shape[1])
            engram_ratio = self.lookup.bigram_hit_ratio(in_ids[:, c_start:c_end])

            if self.res_ema > 0.0:
                gate_thresh = max(0.55, self.res_ema.item() - 0.22)
                ood_scale = float(torch.sigmoid(torch.tensor((eff_res - gate_thresh) * 16.0)))
                if engram_ratio >= 0.75:
                    ood_scale = max(ood_scale, engram_ratio)
                if ood_scale < 0.25:
                    ood_scale = 0.0
            else:
                ood_scale = 0.0

            if ctx.get("ood_override") is not None:
                ov = float(ctx["ood_override"])
                ood_scale = 0.0 if ov <= 0.0 else max(ood_scale, ov)

            if self.res_ema == 0.0:
                epistemic_state = "proton_only"
            elif ood_scale >= 0.45:
                epistemic_state = "shell_known"
            elif engram_ratio >= 0.12 and eff_res >= 0.40:
                epistemic_state = "domain_ood_unknown"
            else:
                epistemic_state = "proton_fallback"

            dom_branch = route["alpha"][:, -1, :].mean(dim=0).argmax().item()
            sc_gate = route["sc_gate"]
            dom_subcore = int(sc_gate.argmax().item()) if float(sc_gate.max().item()) > 0.0 else -1
            stats = {
                "resonance": round(eff_res, 3),
                "prompt_res_single": round(p_res, 3),
                "ood_gate": round(ood_scale, 3),
                "engram_ratio": round(engram_ratio, 3),
                "epistemic_state": epistemic_state,
                "abstained": False,
                "composed": False,
                "dominant_branch": dom_branch,
                "dominant_subcore": dom_subcore,
                "branch_gate": round(float(route["branch_gate"]), 3),
                "active_branches": int(self.active_mask.sum().item()),
                "active_subcores": int(self.subcore_active.sum().item()),
                "engram_hits": int(self.lookup.seen_mask.sum().item()),
            }
            ctx["ood_scale"] = ood_scale
            ctx["prompt_stats"] = stats

            abstain_on_ood = ctx.get("abstain_on_ood", False)
            if ctx.get("allow_abstain", True) and (
                epistemic_state == "domain_ood_unknown"
                or (abstain_on_ood and epistemic_state != "shell_known")
            ):
                stats["abstained"] = True
                raise _AbstainEarly()

        # Compute Engram embeddings once only when ood_scale > 0
        if ctx.get("ood_scale", 1.0) > 0.0:
            ctx["engram_emb"] = self.lookup.lookup_embed(
                ctx["input_ids"],
                prev_token_ids=ctx.get("prev_token_ids"),
                dropout_p=ctx.get("engram_dropout", 0.0),
            )

    def _make_inject_pre_hook(self, slot: int):
        def _pre_hook(module, args, kwargs):
            ctx = self._hook_ctx
            if ctx is None:
                return args, kwargs
            ood_scale = ctx.get("ood_scale", 1.0)
            if ood_scale <= 0.0 or ctx.get("route") is None:
                return args, kwargs

            use_kwargs = len(args) == 0 and "hidden_states" in kwargs
            h = kwargs["hidden_states"] if use_kwargs else args[0]
            h_f = h.float()

            route = ctx["route"]
            alpha = route["alpha"]
            sc_gate = route["sc_gate"]
            branch_gate = route["branch_gate"]
            engram_emb = ctx.get("engram_emb")

            # 1. CoreHub (Resonance-Gated Active Neutrons — under the same norm cap as the Proton stream)
            sc_delta = torch.zeros_like(h_f)
            active_sc = torch.where((sc_gate > 0.0) & self.subcore_active)[0]
            if len(active_sc) > 0:
                for idx in active_sc:
                    s_i = idx.item()
                    sc_delta = sc_delta + sc_gate[s_i] * self.sub_cores[s_i].forward_slot(slot, h_f)

            # 2. Active Plastic Branches (Top-k Sparse MoE; outer branches silence when a Neutron owns the domain)
            # Responsibility-gated gradient isolation: non-dominant (< 0.25) branches still contribute
            # to the forward pass, but are detached so RMSProp scale-invariance cannot overwrite them with foreign gradients.
            shell_delta = torch.zeros_like(h_f)
            if branch_gate > 0.0:
                selected_br_mask = (alpha > 0.0).any(dim=(0, 1)) & self.active_mask
                active_br = torch.where(selected_br_mask)[0]
                sample_alpha = alpha.mean(dim=(0, 1))
                dom_br = int(sample_alpha.argmax().item()) if len(active_br) > 0 else -1
                grad_on = torch.is_grad_enabled()
                for idx in active_br:
                    i = idx.item()
                    br_share = float(sample_alpha[i].item())
                    if grad_on and i != dom_br and br_share < 0.25:
                        with torch.no_grad():
                            br_out = self.branches[i].forward_slot(slot, h_f)
                    else:
                        br_out = self.branches[i].forward_slot(slot, h_f)
                    shell_delta = shell_delta + alpha[..., i : i + 1] * br_out
                if branch_gate < 1.0:
                    shell_delta = shell_delta * branch_gate

            # 3. Proton-Anchored Context-Gated DeepSeek Engram Memory (anchored to frozen Proton h_f)
            mem_delta = (
                self.lookup.read(engram_emb, h_f, slot)
                if engram_emb is not None
                else torch.zeros_like(h_f)
            )

            # 4. OOD brake + depth-aware unified norm cap
            #    (Branch -> Neutron Electron Capture transition is mathematically lossless/equivalent.)
            delta = ood_scale * (sc_delta + shell_delta + mem_delta)
            h_mag = h_f.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            d_mag = delta.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            cap_ratio = 0.30 + 0.15 * (slot / max(1, len(self.inject_layers) - 1))
            delta = delta * torch.clamp((cap_ratio * h_mag) / d_mag, max=1.0)
            ctx["deltas"].append(delta)

            h_new = (h_f + delta).to(h.dtype)
            if use_kwargs:
                new_kwargs = dict(kwargs)
                new_kwargs["hidden_states"] = h_new
                return args, new_kwargs
            return (h_new, *args[1:]), kwargs

        return _pre_hook

    # --------------------------------------------------------------------------
    # SAVE / LOAD AND NEURAL TELEMETRY SNAPSHOT
    # --------------------------------------------------------------------------
    def save_shell(self, path: str = "atom_hafiza.pt"):
        """Saves only the ValenceShell shell, whitener, Engram, and episodic buffer (excluding the Proton)."""
        shell_state = {
            k: v.cpu()
            for k, v in self.state_dict().items()
            if not k.startswith(("backbone.", "lm_head."))
        }
        payload = {
            "state_dict": shell_state,
            "episodic_buffer": self.episodic_buffer,
            "reward_buffer": self.reward_buffer,
        }
        torch.save(payload, path)
        print(f"[ValenceShell] Memory saved -> {path} ({len(self.episodic_buffer)} episodes)")

    def load_shell(self, path: str = "atom_hafiza.pt"):
        """Loads a saved shell, whitener, Engram, and episodic buffer onto the current Proton."""
        payload = torch.load(path, map_location=self.device, weights_only=True)
        if isinstance(payload, dict) and "state_dict" in payload:
            self.load_state_dict(payload["state_dict"], strict=False)
            self.episodic_buffer = [list(x) for x in payload.get("episodic_buffer", [])]
            self.reward_buffer = dict(payload.get("reward_buffer", {}))
        else:
            self.load_state_dict(payload, strict=False)
        self._episode_vecs.clear()
        print(f"[ValenceShell] Memory loaded <- {path} ({len(self.episodic_buffer)} episodes)")

    @torch.no_grad()
    def reset_shell(self, seed: int | None = None, keep_whitener: bool = True):
        """
        Cleanly resets all ValenceShell shell weights, Engram, keys, optimizer states,
        and episodic/reward buffers without reloading the frozen Proton.
        Provides a deterministic clean slate for multi-seed and ablation experiments.
        """
        if seed is not None:
            random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        for br in self.branches:
            br.reset_zero_init()
        for sc in self.sub_cores:
            sc.reset_zero_init()
        self.branch_keys.data.copy_(
            F.normalize(
                torch.randn(self.max_branches, self.d_core, device=self.device, dtype=torch.float32),
                dim=-1,
                eps=1e-6,
            )
        )
        for tbl in self.lookup.tables:
            nn.init.zeros_(tbl.weight)
        self.lookup.seen_mask.zero_()
        self.lookup.seen_bigram_mask.zero_()
        self.lookup.seen_bigram_mask_2.zero_()
        if not keep_whitener:
            self.whitener.calibrated.fill_(False)

        self.branch0_ready.fill_(False)
        self.res_ema.fill_(0.0)
        self.spawn_cooldown.fill_(0)
        self.active_mask.zero_()
        self.active_mask[0] = True
        self.branch_utility.zero_()
        self.branch_hardness.zero_()
        self.branch_idle_steps.zero_()
        self.branch_shell.zero_()
        self.branch_merge_count.zero_()
        self.branch_ctx_ema.zero_()
        self.branch_diversity.zero_()

        self.subcore_active.zero_()
        self.subcore_keys.zero_()
        self.subcore_hardness.fill_(1.0)
        self.subcore_shock_strikes.zero_()
        self.subcore_idle_steps.zero_()
        self.novel_streak.fill_(0)

        self._mom_state.clear()
        self._rms_state.clear()
        self._step_state.clear()
        self.episodic_buffer.clear()
        self._episode_vecs.clear()
        self.reward_buffer.clear()
        self._conflict_quarantine.clear()
        for k in self._hygiene_stats:
            self._hygiene_stats[k] = 0
        self.event_log.clear()
        self.step_counter = 0
        self.pauli_weight = 0.02
        self.hardening_enabled = True
        self.zero_grad(set_to_none=True)

    def _record_episode(self, user_prompt: str, target_answer: str):
        for item in self.episodic_buffer:
            if item[0] == user_prompt:
                item[1] = target_answer
                return
        self.episodic_buffer.append([user_prompt, target_answer])
        if len(self.episodic_buffer) > self.max_episodes:
            evict_idx = 0
            # Cluster-Balanced Episodic Buffer: evicts the oldest episode from the most crowded
            # active branch/neutron cluster so a single dominant domain cannot FIFO-evict other
            # domains' memories (falls back to FIFO if routing vectors are not cached).
            with torch.no_grad():
                key_parts = []
                if self.active_mask.any():
                    key_parts.append(F.normalize(self.branch_keys[self.active_mask], dim=-1, eps=1e-6))
                if self.subcore_active.any():
                    key_parts.append(F.normalize(self.subcore_keys[self.subcore_active], dim=-1, eps=1e-6))
                if key_parts:
                    all_keys = torch.cat(key_parts, dim=0)
                    if all_keys.size(0) >= 2 and self._episode_vecs:
                        cluster_items: dict[int, list[int]] = {}
                        for idx, (q_ep, _) in enumerate(self.episodic_buffer[:-1]):
                            ev = self._episode_vecs.get(q_ep)
                            if ev is None:
                                continue
                            cid = int(torch.matmul(ev.to(all_keys.device), all_keys.T).argmax().item())
                            cluster_items.setdefault(cid, []).append(idx)
                        if cluster_items:
                            max_cid = max(cluster_items, key=lambda c: len(cluster_items[c]))
                            if len(cluster_items[max_cid]) > 1:
                                evict_idx = cluster_items[max_cid][0]
            evicted = self.episodic_buffer.pop(evict_idx)
            self._episode_vecs.pop(evicted[0], None)

    def _log_event(self, event_type: str, **details):
        self.event_log.append({"step": self.step_counter, "event": event_type, **details})

    @torch.no_grad()
    def snapshot_neural_state(self, tag: str = "") -> dict:
        """Returns a JSON-serializable summary of the full neural state for visualization and analysis."""
        branches = []
        for i in range(self.max_branches):
            branches.append(
                {
                    "id": i,
                    "active": bool(self.active_mask[i].item()),
                    "shell": int(self.branch_shell[i].item()),
                    "utility": round(float(self.branch_utility[i].item()), 4),
                    "hardness": round(float(self.branch_hardness[i].item()), 4),
                    "diversity": round(float(self.branch_diversity[i].item()), 4),
                    "idle_steps": int(self.branch_idle_steps[i].item()),
                }
            )
        subcores = []
        for s in range(self.max_subcores):
            subcores.append(
                {
                    "id": s,
                    "active": bool(self.subcore_active[s].item()),
                    "hardness": round(float(self.subcore_hardness[s].item()), 4),
                    "shock_strikes": int(self.subcore_shock_strikes[s].item()),
                    "idle_steps": int(self.subcore_idle_steps[s].item()),
                }
            )
        return {
            "step": self.step_counter,
            "tag": tag,
            "res_ema": round(float(self.res_ema.item()), 4),
            "active_branches": int(self.active_mask.sum().item()),
            "inner_branches": int(((self.branch_shell == 1) & self.active_mask).sum().item()),
            "active_subcores": int(self.subcore_active.sum().item()),
            "engram_hits": int(self.lookup.seen_mask.sum().item()),
            "episodes": len(self.episodic_buffer),
            "hygiene_stats": dict(self._hygiene_stats),
            "branches": branches,
            "subcores": subcores,
        }

    # --------------------------------------------------------------------------
    # ANISOTROPY CALIBRATION (Runs only layers 0..route_layer -> very fast)
    # --------------------------------------------------------------------------
    @torch.no_grad()
    def _extract_route_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        self._hook_ctx = {"stop_after_route": True}
        try:
            self.backbone(input_ids=input_ids, use_cache=False, return_dict=True)
        except _EarlyStopRoute:
            pass
        finally:
            h_route = self._hook_ctx.get("h_route")
            self._hook_ctx = None
        return h_route

    @torch.no_grad()
    def calibrate_whitener(self, texts: list[str]):
        """Measures the anisotropy cone from the frozen Proton's route_layer outputs."""
        vecs = []
        for txt in texts:
            prompt_str = self._format_prompt(txt)
            ids = self.tokenizer(prompt_str, return_tensors="pt").input_ids.to(self.device)
            self.lookup.mark_common_bigrams(ids)
            h_route = self._extract_route_hidden(ids)
            h_f = h_route[0].float()
            c_start, c_end = self._content_slice(h_f.size(0))
            vecs.append(h_f[c_start:c_end].mean(dim=0))
        self.whitener.fit(torch.stack(vecs, dim=0))

    # --------------------------------------------------------------------------
    # RESONANCE ROUTING AND HOOK-BASED FORWARD PASS
    # --------------------------------------------------------------------------
    def _compute_routing(
        self,
        h_route: torch.Tensor,
        prompt_end: int | None = None,
        cached_prompt_vec: torch.Tensor | None = None,
        forced_unit: tuple[str, int] | None = None,
    ):
        tok_white = self.whitener(h_route)

        if cached_prompt_vec is not None:
            prompt_vec = cached_prompt_vec
        else:
            c_lim = prompt_end if (prompt_end is not None and prompt_end > 0) else h_route.size(1)
            c_start, c_end = self._content_slice(c_lim)
            raw_prompt = h_route[:, c_start:c_end, :].mean(dim=1)
            prompt_vec = self.whitener(raw_prompt)

        # Clause-aware local window routing (preserves multi-branch composition within the
        # content slice; locks template prefix/suffix and generation positions to content-anchored
        # prompt_vec so template tokens cannot hijack routing).
        if h_route.size(1) > 1:
            local_w = F.avg_pool1d(
                tok_white.transpose(1, 2), kernel_size=5, stride=1, padding=2
            ).transpose(1, 2)
            local_w = F.normalize(local_w, dim=-1, eps=1e-6)
            q_route = F.normalize(
                0.45 * prompt_vec.unsqueeze(1) + 0.35 * local_w + 0.20 * tok_white,
                dim=-1,
                eps=1e-6,
            )
            if cached_prompt_vec is None:
                p_exp = prompt_vec.unsqueeze(1)
                if c_start > 0:
                    q_route = torch.cat(
                        [p_exp.expand(-1, c_start, -1), q_route[:, c_start:, :]], dim=1
                    )
                if c_end < h_route.size(1):
                    q_route = torch.cat(
                        [q_route[:, :c_end, :], p_exp.expand(-1, h_route.size(1) - c_end, -1)],
                        dim=1,
                    )
        else:
            q_route = prompt_vec.unsqueeze(1)

        k_norm = F.normalize(self.branch_keys, dim=-1, eps=1e-6)

        raw_sim = torch.matmul(q_route, k_norm.T)
        mask_3d = ~self.active_mask.view(1, 1, -1)
        masked_logits = (raw_sim / self.temp).masked_fill(mask_3d, -1e9)
        n_active = int(self.active_mask.sum().item())
        k_moe = min(self.top_k_branches, max(1, n_active))
        if k_moe < n_active:
            topk_vals, topk_idx = torch.topk(masked_logits, k=k_moe, dim=-1)
            topk_weights = F.softmax(topk_vals, dim=-1)
            alpha = torch.zeros_like(masked_logits).scatter(-1, topk_idx, topk_weights)
        else:
            alpha = F.softmax(masked_logits, dim=-1)
        max_res = raw_sim.masked_fill(mask_3d, -1.0).max(dim=-1).values

        p_sim = torch.matmul(prompt_vec, k_norm.T).masked_fill(~self.active_mask.unsqueeze(0), -1.0)
        branch_res = p_sim.max(dim=-1).values

        sc_res_vec = torch.full((self.max_subcores,), -1.0, device=prompt_vec.device)
        sc_gate_vec = torch.zeros((self.max_subcores,), device=prompt_vec.device)
        branch_gate = 1.0
        b_res_val = float(branch_res.mean().item())
        if self.subcore_active.any():
            sc_k = F.normalize(self.subcore_keys, dim=-1, eps=1e-6)
            sc_sim = torch.matmul(prompt_vec, sc_k.T).masked_fill(~self.subcore_active.unsqueeze(0), -1.0)
            sc_res_vec = sc_sim.mean(dim=0).detach()
            # Resonance-gated Neutron: each Sub-Core fires only in its own resonant domains
            raw_sc_gate = torch.sigmoid((sc_res_vec - 0.72) * 16.0)
            sc_gate_vec = torch.where(
                (raw_sc_gate >= 0.25) & self.subcore_active,
                raw_sc_gate,
                torch.zeros_like(raw_sc_gate),
            )
            sc_res = sc_sim.max(dim=-1).values
            sc_res_val = float(sc_res.mean().item())
            prompt_res = torch.maximum(branch_res, sc_res).mean().item()
            # Silence outer branches when a Neutron clearly owns the domain better than outer branches
            if sc_res_val >= 0.78 and sc_res_val > b_res_val + 0.10:
                branch_gate = 0.0
        else:
            prompt_res = b_res_val

        # Positive-Cone Top-2 Subspace Resonance (for epistemic OOD evaluation only):
        # A compositional query spanning two specialist branches (q ≈ (k1+k2)/√2) has <=0.70 cosine
        # similarity to either branch alone; positive-cone 2D subspace projection keeps the OOD gate
        # open for compositional queries while having zero effect on true OOD queries (s1, s2 <= 0.45).
        subspace_res = prompt_res
        if cached_prompt_vec is None:
            with torch.no_grad():
                k_parts = []
                if self.active_mask.any():
                    k_parts.append(k_norm[self.active_mask])
                if self.subcore_active.any():
                    k_parts.append(F.normalize(self.subcore_keys[self.subcore_active], dim=-1, eps=1e-6))
                if k_parts:
                    all_k = torch.cat(k_parts, dim=0)
                    if all_k.size(0) >= 2:
                        all_sim = torch.matmul(prompt_vec, all_k.T).mean(dim=0)
                        t2_v, t2_i = torch.topk(all_sim, k=2)
                        s1, s2 = float(t2_v[0].item()), float(t2_v[1].item())
                        c = float((all_k[t2_i[0]] * all_k[t2_i[1]]).sum().item())
                        if (
                            s1 > 0.58
                            and s2 > 0.55
                            and abs(c) < 0.92
                            and (s1 - c * s2) > 0.0
                            and (s2 - c * s1) > 0.0
                        ):
                            proj_sq = (s1 * s1 + s2 * s2 - 2.0 * c * s1 * s2) / max(1e-4, 1.0 - c * c)
                            subspace_res = max(prompt_res, min(0.99, math.sqrt(max(s1 * s1, proj_sq))))

        # Global Workspace isolated single-expert pass
        if forced_unit is not None:
            u_kind, u_id = forced_unit
            if u_kind == "branch":
                alpha = torch.zeros_like(masked_logits)
                alpha[..., u_id] = 1.0
                branch_gate = 1.0
                sc_gate_vec = torch.zeros_like(sc_gate_vec)
            elif u_kind == "subcore":
                alpha = torch.zeros_like(masked_logits)
                branch_gate = 0.0
                sc_gate_vec = torch.zeros_like(sc_gate_vec)
                sc_gate_vec[u_id] = 1.0

        return {
            "alpha": alpha,
            "max_resonance": max_res,
            "prompt_res": prompt_res,
            "subspace_res": subspace_res,
            "branch_res": b_res_val,
            "sc_res": sc_res_vec,
            "sc_gate": sc_gate_vec,
            "branch_gate": branch_gate,
            "prompt_vec": prompt_vec,
            "q_route": q_route,
        }

    def _forward_backbone_with_hooks(
        self,
        input_ids: torch.Tensor,
        prev_token_ids: torch.Tensor | None = None,
        lm_start_idx: int = 0,
        last_token_only: bool = False,
        ood_scale: float = 1.0,
        prompt_end: int | None = None,
        cached_prompt_vec: torch.Tensor | None = None,
        engram_dropout: float = 0.0,
        eval_epistemic: bool = False,
        abstain_on_ood: bool = False,
        allow_abstain: bool = True,
        forced_unit: tuple[str, int] | None = None,
        ood_override: float | None = None,
        cache=None,
        use_cache: bool = False,
    ):
        ctx = {
            "input_ids": input_ids,
            "prev_token_ids": prev_token_ids,
            "ood_scale": ood_scale,
            "prompt_end": prompt_end,
            "cached_prompt_vec": cached_prompt_vec,
            "engram_dropout": engram_dropout,
            "eval_epistemic": eval_epistemic,
            "abstain_on_ood": abstain_on_ood,
            "allow_abstain": allow_abstain,
            "forced_unit": forced_unit,
            "ood_override": ood_override,
            "deltas": [],
            "route": None,
        }
        self._hook_ctx = ctx
        try:
            call_kwargs = {"input_ids": input_ids, "use_cache": use_cache, "return_dict": True}
            if use_cache and cache is not None:
                call_kwargs[self._cache_kwarg] = cache
            out = self.backbone(**call_kwargs)
        except _AbstainEarly:
            self._hook_ctx = None
            return None, {
                "abstained_early": True,
                "prompt_stats": ctx.get("prompt_stats"),
            }, cache
        finally:
            self._hook_ctx = None

        h_final = out.last_hidden_state
        new_cache = getattr(out, "cache", getattr(out, "past_key_values", cache))

        if last_token_only:
            h_lm = h_final[:, -1:, :]
        elif lm_start_idx > 0:
            h_lm = h_final[:, lm_start_idx:, :]
        else:
            h_lm = h_final

        lm_w = getattr(self.lm_head, "weight", None)
        lm_dtype = lm_w.dtype if (lm_w is not None and lm_w.dtype.is_floating_point) else self.backbone_dtype
        logits = self.lm_head(h_lm.to(lm_dtype)).float()
        deltas = ctx["deltas"]
        delta_norm_sq = (
            torch.stack([d.pow(2).mean() for d in deltas]).mean()
            if deltas
            else torch.tensor(0.0, device=logits.device)
        )
        route = ctx["route"]
        info = {
            "alpha": route["alpha"],
            "max_resonance": route["max_resonance"],
            "prompt_res": route["prompt_res"],
            "branch_res": route["branch_res"],
            "sc_res": route["sc_res"],
            "branch_gate": route["branch_gate"],
            "prompt_vec": route["prompt_vec"].mean(dim=0).detach(),
            "prompt_vec_batch": route["prompt_vec"].detach(),
            "delta_reg": delta_norm_sq,
            "ood_scale": ctx["ood_scale"],
            "prompt_stats": ctx.get("prompt_stats"),
            "abstained_early": False,
        }
        return logits, info, new_cache

    def forward(self, input_ids: torch.Tensor, ood_scale: float = 1.0):
        logits, info, _ = self._forward_backbone_with_hooks(
            input_ids, ood_scale=ood_scale, use_cache=False
        )
        return logits, info

    # --------------------------------------------------------------------------
    # LOSS FUNCTION (Task + Hinge Pauli + Sparsity + Delta Regularization)
    # --------------------------------------------------------------------------
    def compute_loss(self, logits, labels, info, lambda_pauli=None, lambda_sparse=0.01):
        lp = self.pauli_weight if lambda_pauli is None else lambda_pauli
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        flat_labels = shift_labels.view(-1)
        per_tok_ce = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            flat_labels,
            ignore_index=-100,
            reduction="none",
        )
        valid_ce = per_tok_ce[flat_labels != -100]
        if valid_ce.numel() > 0:
            task_loss = valid_ce.mean()
            info["max_tok_loss"] = float(valid_ce.max().item())
        else:
            task_loss = per_tok_ce.sum() * 0.0
            info["max_tok_loss"] = 0.0

        active_idx = torch.where(self.active_mask)[0]
        if len(active_idx) > 1:
            k_act = F.normalize(self.branch_keys[active_idx], dim=-1, eps=1e-6)
            gram = k_act @ k_act.T
            eye = torch.eye(len(active_idx), device=gram.device)
            off_diag = gram * (1.0 - eye)
            pauli_loss = (F.relu(off_diag - 0.78) ** 2).mean()
        else:
            pauli_loss = torch.tensor(0.0, device=logits.device)

        alpha = info["alpha"]
        sparse_loss = -(alpha * (alpha + 1e-8).log()).sum(dim=-1).mean()

        delta_reg = info["delta_reg"]
        total_loss = (
            task_loss
            + lp * pauli_loss
            + lambda_sparse * sparse_loss
            + 0.001 * delta_reg
        )
        return total_loss, task_loss, pauli_loss

    # --------------------------------------------------------------------------
    # LAYERED ENERGY THRESHOLD FUSE + GUARD-MATCHED JIT DE-OPTIMIZATION
    # --------------------------------------------------------------------------
    def _normalize_grad(
        self, p: nn.Parameter, beta1: float = 0.0, beta2: float = 0.90
    ) -> torch.Tensor:
        g = p.grad.clamp(-2.0, 2.0)
        pid = id(p)
        if beta1 > 0.0:
            m = self._mom_state.get(pid)
            v = self._rms_state.get(pid)
            t = self._step_state.get(pid, 0) + 1
            if m is None or m.shape != g.shape or v is None or v.shape != g.shape:
                m = torch.zeros_like(g)
                v = torch.zeros_like(g)
                t = 1
            m.mul_(beta1).add_(g, alpha=1.0 - beta1)
            v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
            self._mom_state[pid] = m
            self._rms_state[pid] = v
            self._step_state[pid] = t
            m_hat = m / (1.0 - beta1 ** t)
            v_hat = v / (1.0 - beta2 ** t)
            return m_hat / (v_hat.sqrt() + 1e-5)
        v = self._rms_state.get(pid)
        if v is None or v.shape != g.shape:
            v = g.pow(2).clone()
        else:
            v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
        self._rms_state[pid] = v
        return g / (v.sqrt() + 1e-5)

    @torch.no_grad()
    def apply_fuse_step(
        self,
        task_loss_val: float,
        info: dict | None = None,
        lr_subcore: float = 0.0005,
        lr_branch: float = 0.002,
        lr_key: float = 0.002,
        lr_mem: float = 0.012,
        lr_scale: float = 1.0,
    ):
        deoptimized = []
        sc_res = info.get("sc_res") if info is not None else None
        dim_scale = self._lr_dim_scale
        mem_scale = math.sqrt(dim_scale)

        # Biological Habituation / Surprise Gate (Predictive Coding + Decision-Token Deadband):
        # Weight/key/Engram updates lock strictly to 0.0 only when both the mean loss AND the
        # hardest decision token are mastered (mean <= 0.05 AND max_tok <= 0.15).
        # Prevents teacher-forced boilerplate tokens from diluting the mean loss.
        max_tok_loss = (
            float(info.get("max_tok_loss", task_loss_val))
            if info is not None
            else task_loss_val
        )
        if task_loss_val <= 0.05 and max_tok_loss <= 0.15:
            surprise_gate = 0.0
        else:
            eff_loss = max(task_loss_val, 0.35 * max_tok_loss)
            surprise_gate = min(1.0, 0.25 + 0.75 * max(0.0, eff_loss - 0.05) / 0.15)
        if surprise_gate <= 0.0:
            for s in range(self.max_subcores):
                if not self.subcore_active[s]:
                    continue
                in_guard = True if sc_res is None else (float(sc_res[s].item()) >= 0.85)
                if in_guard:
                    self.subcore_shock_strikes[s] = max(0, int(self.subcore_shock_strikes[s]) - 1)
            self.zero_grad(set_to_none=True)
            return deoptimized

        # --- 1. Neutron Sub-Cores (Nuclear threshold + Guard-Matched JIT Bailout) ---
        for s in range(self.max_subcores):
            if not self.subcore_active[s]:
                continue
            tau_s = float(self.subcore_hardness[s].item()) * 1.10
            tripped = False
            max_g_hat = 0.0
            for p in self.sub_cores[s].parameters():
                if p.grad is None:
                    continue
                g_hat = self._normalize_grad(p)
                cur_max = float(g_hat.abs().max().item())
                if cur_max > max_g_hat:
                    max_g_hat = cur_max
                g_eff = torch.sign(g_hat) * torch.clamp(g_hat.abs() - tau_s, min=0.0)
                if g_eff.abs().max() > 0:
                    tripped = True
                    p.sub_((lr_subcore * lr_scale * dim_scale * surprise_gate) * g_eff)

            # Trigger JIT Bailout only if the Neutron encounters sustained contradiction in its own core domain (res >= 0.85).
            # (>= 3 threshold: a single noisy/corrupt label cannot kill a Neutron; a genuine 2+ step paradigm shift triggers it.)
            in_guard = True if sc_res is None else (float(sc_res[s].item()) >= 0.85)
            if in_guard and (tripped or max_g_hat >= 0.85) and task_loss_val > 1.5:
                inc = 2 if task_loss_val > 3.0 else 1
                self.subcore_shock_strikes[s] += inc
                if self.subcore_shock_strikes[s] >= 3:
                    self.subcore_active[s] = False
                    self.subcore_shock_strikes[s] = 0
                    deoptimized.append(s)
                    self._log_event("jit_bailout", subcore=s, loss=round(task_loss_val, 3))
            elif in_guard:
                self.subcore_shock_strikes[s] = max(0, int(self.subcore_shock_strikes[s]) - 1)

        # --- 2. Active Plastic Branches (Responsibility-Gated + Habituation-Gated Valence vs. Inner Shell) ---
        # Update only branches actually responsible for the sample (resp >= 0.25) so RMSProp
        # scale-invariance does not let foreign data overwrite passive/low-responsibility branches.
        branch_resp = None
        if info is not None:
            if "branch_resp_max" in info and info["branch_resp_max"] is not None:
                branch_resp = info["branch_resp_max"]
            elif "alpha" in info and info["alpha"] is not None:
                branch_resp = info["alpha"].mean(dim=(0, 1)) * float(info.get("branch_gate", 1.0))

        for i in range(self.max_branches):
            if not self.active_mask[i]:
                continue
            resp_i = float(branch_resp[i].item()) if branch_resp is not None else 1.0
            if resp_i < 0.25:
                continue
            resp_scale = min(1.0, resp_i / 0.50)
            shell_mult = 0.65 if self.branch_shell[i] == 1 else 0.15
            tau_i = float(self.branch_hardness[i].item()) * shell_mult
            for p in self.branches[i].parameters():
                if p.grad is None:
                    continue
                g_hat = self._normalize_grad(p, beta1=0.85, beta2=0.95)
                g_eff = torch.sign(g_hat) * torch.clamp(g_hat.abs() - tau_i, min=0.0)
                p.sub_((lr_branch * lr_scale * dim_scale * resp_scale * surprise_gate) * g_eff)

        if self.branch_keys.grad is not None:
            for i in range(self.max_branches):
                if not self.active_mask[i]:
                    continue
                resp_i = float(branch_resp[i].item()) if branch_resp is not None else 1.0
                if resp_i < 0.25:
                    continue
                resp_scale = min(1.0, resp_i / 0.50)
                shell_mult = 0.65 if self.branch_shell[i] == 1 else 0.15
                tau_i = float(self.branch_hardness[i].item()) * shell_mult
                gk = self.branch_keys.grad[i].clamp(-2.0, 2.0)
                gk_norm = gk / (gk.norm() + 1e-5)
                gk_eff = torch.sign(gk_norm) * torch.clamp(gk_norm.abs() - tau_i * 0.05, min=0.0)
                self.branch_keys[i].sub_(
                    (0.25 * lr_key * lr_scale * resp_scale * surprise_gate) * gk_eff
                )
                # Keep on unit hypersphere -> prevent key norm drift over long horizons
                self.branch_keys[i].copy_(F.normalize(self.branch_keys[i], dim=-1, eps=1e-6))

        # --- 3. External Engram Memory (Sparse hash tables only, surprise-gated + safety clamp) ---
        for p in self.lookup.tables.parameters():
            if p.grad is not None:
                g_hat = self._normalize_grad(p)
                p.sub_((lr_mem * lr_scale * mem_scale * surprise_gate) * g_hat)
                p.clamp_(-4.0, 4.0)

        self.zero_grad(set_to_none=True)
        return deoptimized

    # --------------------------------------------------------------------------
    # FUSI CASCADE HARDENING, ART MITOSIS, APOPTOSIS, AND SLEEP PHASE
    # --------------------------------------------------------------------------
    @torch.no_grad()
    def update_hardening(
        self,
        info,
        task_loss_val: float,
        success_thresh: float = 0.35,
        step_weight: float = 1.0,
        per_item_ctx: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ):
        if (not self.hardening_enabled) or info.get("branch_gate", 1.0) <= 0.0:
            return
        mean_alpha = info["alpha"].mean(dim=(0, 1))
        ctx_items = (
            per_item_ctx
            if per_item_ctx is not None
            else [(mean_alpha, info["prompt_vec"])]
        )

        for item_alpha, raw_vec in ctx_items:
            ctx_vec = F.normalize(raw_vec, dim=-1, eps=1e-6)
            for i in range(self.max_branches):
                if self.active_mask[i] and item_alpha[i] > 0.20:
                    prev = self.branch_ctx_ema[i]
                    if prev.norm() < 1e-6:
                        self.branch_ctx_ema[i].copy_(ctx_vec)
                    else:
                        sim = F.cosine_similarity(ctx_vec.unsqueeze(0), prev.unsqueeze(0)).item()
                        self.branch_diversity[i] = 0.85 * self.branch_diversity[i] + 0.15 * (1.0 - sim)
                        self.branch_ctx_ema[i].copy_(
                            F.normalize(0.88 * prev + 0.12 * ctx_vec, dim=-1, eps=1e-6)
                        )

        # Decision-Token Mastery-Gated Hardening: prevents premature fossilization (mode collapse)
        # when boilerplate continuation tokens dilute mean loss; a branch sinks into the inner shell
        # only after mastering both mean loss (< 0.35) and its hardest decision token (< 0.45, >64% prob).
        max_tok_loss = float(info.get("max_tok_loss", task_loss_val))
        max_tok_thresh = 0.45
        if task_loss_val < success_thresh and max_tok_loss < max_tok_thresh:
            mastery_mean = (success_thresh - task_loss_val) / max(1e-6, success_thresh)
            mastery_tok = (max_tok_thresh - max_tok_loss) / max_tok_thresh
            mastery = min(mastery_mean, mastery_tok)
            gain = 0.022 * step_weight * (0.25 + 0.75 * mastery)
            prev_shell = self.branch_shell.clone()
            self.branch_utility = torch.clamp(
                self.branch_utility + gain * mean_alpha * self.active_mask.float(),
                max=2.0,
            )
            self.branch_hardness = torch.clamp(self.branch_utility, max=1.0)
            promoted = (self.branch_hardness >= 0.75) & self.active_mask
            self.branch_shell[promoted] = 1
            newly_inner = torch.where((self.branch_shell == 1) & (prev_shell == 0))[0]
            for idx in newly_inner:
                self._log_event("inner_shell_promotion", branch=int(idx.item()))
        elif task_loss_val > 2.5 and info.get("branch_res", info.get("prompt_res", 0.0)) >= 0.92:
            # Thermal Annealing: an inner-shell branch loosens its binding energy ONLY if it
            # encounters high contradiction (paradigm shift) within its own core domain (res >= 0.92).
            decay = 0.85 ** max(1.0, step_weight * 0.5)
            for i in range(self.max_branches):
                if self.active_mask[i] and self.branch_shell[i] == 1 and mean_alpha[i] > 0.50:
                    self.branch_hardness[i] = max(0.30, float(self.branch_hardness[i].item()) * decay)
                    if self.branch_hardness[i] < 0.45:
                        self.branch_shell[i] = 0
                        self.branch_utility[i] = float(self.branch_hardness[i].item())
                        self._log_event("inner_shell_anneal", branch=i, loss=round(task_loss_val, 3))

    def maybe_spawn_branch(
        self,
        info,
        task_loss_val: float,
        res_thresh: float = 0.54,
        loss_thresh: float = 0.85,
        patience: int = 2,
    ):
        with torch.no_grad():
            if self.spawn_cooldown > 0:
                self.spawn_cooldown -= 1
                return None

            cur_res = info["prompt_res"]
            # Adaptive ART Vigilance: tightens threshold (0.85) under high-loss novel-domain shock,
            # while near-transfer tasks (res >= 0.88) remain on the same branch.
            eff_thresh = res_thresh
            if self.res_ema > 0.0:
                cap = 0.85 if task_loss_val > 1.2 else 0.78
                margin = 0.14 if task_loss_val > 1.2 else 0.20
                eff_thresh = max(res_thresh, min(cap, float(self.res_ema.item()) - margin))

            if cur_res < eff_thresh and task_loss_val > loss_thresh:
                inc = patience if cur_res < (eff_thresh - 0.12) else 1
                self.novel_streak += inc
            else:
                self.novel_streak = torch.clamp(self.novel_streak - 1, min=0)

            should_spawn = bool(self.novel_streak >= patience)

        if should_spawn:
            free_slots = torch.where(~self.active_mask)[0]
            if len(free_slots) == 0:
                # Hierarchical Capacity Compression:
                # 1) Mature inner shell -> Neutron (Electron Capture)
                # 2) Weak unproven branch -> Apoptosis
                # 3) Anti-centroid + Functional Replay Merge
                self.sleep_consolidate(merge_one=True, promote=True, emergency_promote=True)
                free_slots = torch.where(~self.active_mask)[0]

            with torch.no_grad():
                new_idx = free_slots[0].item()
                self.active_mask[new_idx] = True

                proto_key = F.normalize(info["prompt_vec"], dim=-1, eps=1e-6)
                self.branch_keys[new_idx].copy_(proto_key)
                self.branches[new_idx].reset_zero_init()
                for p in self.branches[new_idx].parameters():
                    self._mom_state.pop(id(p), None)
                    self._rms_state.pop(id(p), None)
                    self._step_state.pop(id(p), None)

                self.branch_utility[new_idx] = 0.0
                self.branch_hardness[new_idx] = 0.0
                self.branch_idle_steps[new_idx] = 0
                self.branch_shell[new_idx] = 0
                self.branch_merge_count[new_idx] = 0
                self.branch_diversity[new_idx] = 0.0
                self.branch_ctx_ema[new_idx].zero_()
                self.novel_streak.zero_()
                self.spawn_cooldown.fill_(2)
                self._log_event("mitosis", branch=new_idx, resonance=round(cur_res, 3))
                return new_idx
        return None

    @torch.no_grad()
    def prune_idle_branches(
        self,
        info,
        usage_thresh: float = 0.22,
        idle_limit: int = 45,
        max_prune_utility: float = 0.15,
        idle_inc: int = 1,
    ):
        """
        Apoptosis: prunes only unproven (utility < max_prune_utility), non-inner-shell
        transient/noisy valence branches that fail to take a dominant role for an extended
        period. NEVER deletes branches holding established knowledge.
        """
        mean_alpha = info["alpha"].mean(dim=(0, 1)) * float(info.get("branch_gate", 1.0))
        dom_idx = int(mean_alpha.argmax().item()) if mean_alpha.max().item() > 0.0 else -1
        pruned = []
        for i in range(self.max_branches):
            if (
                not self.active_mask[i]
                or self.branch_shell[i] == 1
                or float(self.branch_utility[i].item()) >= max_prune_utility
            ):
                continue
            if i != dom_idx and mean_alpha[i] < usage_thresh:
                self.branch_idle_steps[i] += max(1, int(idle_inc))
            else:
                self.branch_idle_steps[i] = 0

            if self.branch_idle_steps[i] >= idle_limit and self.active_mask.sum() > 1:
                self.active_mask[i] = False
                self.branch_utility[i] = 0.0
                self.branch_hardness[i] = 0.0
                self.branch_idle_steps[i] = 0
                self.branch_merge_count[i] = 0
                pruned.append(i)
                self._log_event("apoptosis", branch=i)

        # Neutron Aging Tracker (monitors unused Sub-Core slots over long horizons)
        sc_res = info.get("sc_res") if info is not None else None
        for s in range(self.max_subcores):
            if not self.subcore_active[s]:
                continue
            used_s = (sc_res is not None) and (float(sc_res[s].item()) >= 0.72)
            if used_s:
                self.subcore_idle_steps[s] = 0
            else:
                self.subcore_idle_steps[s] += max(1, int(idle_inc))
        return pruned

    def sleep_consolidate(
        self,
        merge_one: bool = False,
        promote: bool = True,
        replay_rounds: int = 0,
        replay_steps: int = 2,
        engram_dropout: float = 0.0,
        emergency_promote: bool = False,
        neutron_evict_idle: int = 200,
    ):
        """
        Sleep Phase & 3-Tier Hierarchical Capacity Compression:
        1) Hippocampal Replay: replays episodic buffer memories at low LR with early stopping.
        2) Electron Capture (Hot-Path): promotes a mature inner-shell branch to a free Neutron slot.
        3) If capacity is still full:
           3a) Prunes an unproven weak valence branch via Apoptosis if one exists.
           3b) Otherwise performs upper-triangular pair selection (preventing black-hole centroid
               collapse) followed by Functional Replay Merge without destructive weight averaging.
        """
        if replay_rounds > 0 and self.episodic_buffer:
            episodes = [(q, a) for q, a in self.episodic_buffer]
            for _ in range(replay_rounds):
                self.learn_batch(
                    episodes,
                    steps=replay_steps,
                    batch_size=min(4, len(episodes)),
                    record_episode=False,
                    allow_spawn=False,
                    lr_scale=0.35,
                    early_stop_loss=0.05,
                    engram_dropout=engram_dropout,
                    idle_limit=10**9,
                    shuffle=True,
                )

        captured = []
        merge_replay_eps: list[tuple[str, str]] = []
        with torch.no_grad():
            if promote:
                free_sc = torch.where(~self.subcore_active)[0]
                # Check mature inner-shell branches in descending order of utility
                cand_order = torch.argsort(self.branch_utility, descending=True).tolist()
                for i in cand_order:
                    if not self.active_mask[i] or self.active_mask.sum() <= 1:
                        continue
                    if emergency_promote:
                        # Under capacity pressure, losslessly promote a mature inner-shell branch to a Neutron
                        is_ready = bool(
                            self.branch_shell[i] == 1 and float(self.branch_utility[i].item()) >= 0.65
                        )
                    else:
                        is_ready = bool(
                            self.branch_shell[i] == 1
                            and float(self.branch_utility[i].item()) >= 0.85
                            and float(self.branch_diversity[i].item()) >= 0.045
                        )
                    if not is_ready:
                        continue

                    # If all Neutron slots are full, evict the stalest unused Neutron (Neutron Aging).
                    if len(free_sc) == 0 and self.max_subcores > 0:
                        active_scs = torch.where(self.subcore_active)[0].tolist()
                        if active_scs:
                            stalest = max(active_scs, key=lambda sid: int(self.subcore_idle_steps[sid].item()))
                            if int(self.subcore_idle_steps[stalest].item()) >= int(neutron_evict_idle):
                                self.subcore_active[stalest] = False
                                self.subcore_shock_strikes[stalest] = 0
                                self.subcore_idle_steps[stalest] = 0
                                self._log_event("neutron_eviction", subcore=stalest)
                                print(
                                    f"  [Neutron Aging] Evicted unused Neutron #{stalest} (freed slot for new hot domain)"
                                )
                                free_sc = torch.where(~self.subcore_active)[0]

                    if len(free_sc) == 0:
                        break

                    sc_idx = free_sc[0].item()
                    self.sub_cores[sc_idx].load_state_dict(self.branches[i].state_dict())
                    self.subcore_keys[sc_idx].copy_(
                        F.normalize(self.branch_keys[i], dim=-1, eps=1e-6)
                    )
                    self.subcore_active[sc_idx] = True
                    self.subcore_hardness[sc_idx] = 1.0
                    self.subcore_shock_strikes[sc_idx] = 0
                    self.subcore_idle_steps[sc_idx] = 0

                    self.active_mask[i] = False
                    self.branch_utility[i] = 0.0
                    self.branch_hardness[i] = 0.0
                    self.branch_shell[i] = 0
                    self.branch_merge_count[i] = 0
                    self.branch_idle_steps[i] = 0
                    captured.append((i, sc_idx))
                    self._log_event("electron_capture", branch=i, subcore=sc_idx)
                    print(f"  [Capacity Limit] Electron Capture: Branch #{i} -> Neutron #{sc_idx} (slot freed)")
                    free_sc = torch.where(~self.subcore_active)[0]
                    if emergency_promote and merge_one:
                        # Freeing one slot is enough; no need for a destructive merge.
                        break

            # Tier 2: If still full and merge_one was requested, prune a weak/unproven branch first
            if merge_one and not (~self.active_mask).any():
                weak_cands = [
                    i
                    for i in range(self.max_branches)
                    if self.active_mask[i]
                    and self.branch_shell[i] == 0
                    and float(self.branch_utility[i].item()) < 0.10
                    and int(self.branch_idle_steps[i].item()) > 0
                ]
                if weak_cands and self.active_mask.sum() > 1:
                    victim = min(weak_cands, key=lambda idx: float(self.branch_utility[idx].item()))
                    self.active_mask[victim] = False
                    self.branch_utility[victim] = 0.0
                    self.branch_hardness[victim] = 0.0
                    self.branch_idle_steps[victim] = 0
                    self.branch_merge_count[victim] = 0
                    self._log_event("apoptosis", branch=victim)
                    print(f"  [Capacity Limit] Weak branch apoptosis: Branch #{victim} (slot freed)")

            # Tier 3: All slots hold real knowledge -> Anti-Centroid Functional Merge
            active_idx = torch.where(self.active_mask)[0]
            if merge_one and not (~self.active_mask).any() and len(active_idx) >= 2:
                k_act = F.normalize(self.branch_keys[active_idx], dim=-1, eps=1e-6)
                sim = k_act @ k_act.T
                n_act = len(active_idx)

                # Scan strictly upper-triangular pairs (eliminates row-0 bias) and penalize
                # heavily merged branches to prevent Black-Hole (Branch #0) pile-up.
                best_score = -1e9
                best_pair = (active_idx[0].item(), active_idx[1].item())
                for r in range(n_act):
                    for c in range(r + 1, n_act):
                        bi = active_idx[r].item()
                        bj = active_idx[c].item()
                        mc_pen = 0.14 * (
                            int(self.branch_merge_count[bi].item())
                            + int(self.branch_merge_count[bj].item())
                        )
                        sc = float(sim[r, c].item()) - mc_pen
                        if sc > best_score:
                            best_score = sc
                            best_pair = (bi, bj)

                bi, bj = best_pair
                # Choose the more mature / higher-utility (tie-breaker: fewer merges) branch to keep
                rank_i = (
                    int(self.branch_shell[bi].item()),
                    round(float(self.branch_utility[bi].item()), 4),
                    -int(self.branch_merge_count[bi].item()),
                )
                rank_j = (
                    int(self.branch_shell[bj].item()),
                    round(float(self.branch_utility[bj].item()), 4),
                    -int(self.branch_merge_count[bj].item()),
                )
                keep_i, drop_j = (bi, bj) if rank_i >= rank_j else (bj, bi)

                # Select victim + target branch episodes from the routing cache for functional replay
                drop_eps: list[tuple[str, str]] = []
                keep_eps: list[tuple[str, str]] = []
                if self.episodic_buffer and self._episode_vecs:
                    act_list = active_idx.tolist()
                    for q_ep, a_ep in self.episodic_buffer:
                        ev = self._episode_vecs.get(q_ep)
                        if ev is None:
                            continue
                        sims_ep = torch.matmul(ev.to(k_act.device), k_act.T)
                        owner = act_list[int(sims_ep.argmax().item())]
                        if owner == drop_j:
                            drop_eps.append((q_ep, a_ep))
                        elif owner == keep_i:
                            keep_eps.append((q_ep, a_ep))
                    merge_replay_eps = drop_eps[-12:] + keep_eps[-12:]

                # Anti-Centroid key anchor: gently broaden the target key without dragging it to the global centroid
                self.branch_keys[keep_i].copy_(
                    F.normalize(
                        0.80 * self.branch_keys[keep_i] + 0.20 * self.branch_keys[drop_j],
                        dim=-1,
                        eps=1e-6,
                    )
                )
                # NO destructive linear weight averaging (breaks permutation symmetry).
                # Instead, keep_i weights are preserved, its hardness is softened, and drop_j episodes
                # are transferred into keep_i's own neuron basis via functional replay.
                self.branch_hardness[keep_i] *= 0.65
                self.branch_merge_count[keep_i] += 1
                self.active_mask[drop_j] = False
                self.branch_utility[drop_j] = 0.0
                self.branch_hardness[drop_j] = 0.0
                self.branch_shell[drop_j] = 0
                self.branch_idle_steps[drop_j] = 0
                self.branch_merge_count[drop_j] = 0
                self._log_event(
                    "branch_merge",
                    keep=keep_i,
                    drop=drop_j,
                    mode="functional_replay",
                    replay_eps=len(merge_replay_eps),
                )
                print(
                    f"  [Capacity Limit] Functional merge: Branch #{drop_j} -> Branch #{keep_i} "
                    f"(replay={len(merge_replay_eps)} episodes, merge_cnt={int(self.branch_merge_count[keep_i].item())})"
                )

        if merge_replay_eps:
            self.zero_grad(set_to_none=True)
            with torch.enable_grad():
                self.learn_batch(
                    merge_replay_eps,
                    steps=2,
                    batch_size=min(4, len(merge_replay_eps)),
                    record_episode=False,
                    allow_spawn=False,
                    lr_scale=0.55,
                    early_stop_loss=0.08,
                    engram_dropout=0.25,
                    idle_limit=10**9,
                    shuffle=True,
                )

        return captured

    # --------------------------------------------------------------------------
    # HIGH-LEVEL INTERFACE: LIVE LEARNING & CHAT
    # --------------------------------------------------------------------------
    def _format_prompt(self, user_text: str, enable_thinking: bool = False) -> str:
        messages = [{"role": "user", "content": user_text}]
        try:
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

    def _detect_template_margins(self) -> tuple[int, int, list[int]]:
        """Measures the exact prefix/suffix lengths and token IDs of the chat template."""
        try:
            ids1 = self.tokenizer(self._format_prompt("Kedi"), return_tensors="pt").input_ids[0].tolist()
            ids2 = self.tokenizer(self._format_prompt("Sun"), return_tensors="pt").input_ids[0].tolist()
            prefix = 0
            while prefix < len(ids1) and prefix < len(ids2) and ids1[prefix] == ids2[prefix]:
                prefix += 1
            suffix = 0
            r1, r2 = ids1[prefix:], ids2[prefix:]
            while suffix < len(r1) and suffix < len(r2) and r1[-(suffix + 1)] == r2[-(suffix + 1)]:
                suffix += 1
            tmpl_ids = list(set(ids1[:prefix] + (ids1[len(ids1) - suffix :] if suffix > 0 else [])))
            return prefix, suffix, tmpl_ids
        except Exception:
            return 4, 3, []

    def _content_slice(self, total_len: int) -> tuple[int, int]:
        c_start = min(self._tmpl_prefix_len, max(0, total_len - 1))
        c_end = max(c_start + 1, total_len - self._tmpl_suffix_len)
        return c_start, c_end

    # --------------------------------------------------------------------------
    # AXIS 5: EPISTEMIC HYGIENE, HIPPOCAMPAL QUARANTINE & SURGICAL BELIEF REVISION
    # --------------------------------------------------------------------------
    @staticmethod
    def _is_symbolic_grid(text: str) -> bool:
        lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
        if len(lines) < 2:
            return False
        grid_syms = {".", "#", "@", "*", "|", "-", "+", "0", "1", "2"}
        return all(
            all(tok in grid_syms for tok in ln.split()) or all(ch in grid_syms for ch in ln)
            for ln in lines
        )

    def check_data_hygiene(self, user_prompt: str, target_answer: str) -> tuple[bool, str]:
        """
        Domain-agnostic structural junk / spam / keyboard-mash filter.
        Preserves valid short codes (LUMINA, KALKAN-A, 42) and symbolic ARC grids.
        """
        if not isinstance(user_prompt, str) or not isinstance(target_answer, str):
            return False, "invalid_type"
        p = user_prompt.strip()
        a = target_answer.strip()
        if len(p) < 4 or len(a) == 0:
            return False, "empty"

        is_grid_a = self._is_symbolic_grid(a)
        is_grid_p = self._is_symbolic_grid(p)

        # 5+ consecutive repeated characters (e.g., 'aaaaaaa', '!!!!!!!')
        if (not is_grid_p and re.search(r"(.)\1{4,}", p)) or (
            not is_grid_a and re.search(r"(.)\1{4,}", a)
        ):
            return False, "char_repeat_spam"

        # Excessive symbol flood (very low alphanumeric ratio)
        p_ns = re.sub(r"\s+", "", p)
        if not is_grid_p and p_ns:
            if sum(ch.isalnum() for ch in p_ns) / len(p_ns) < 0.45:
                return False, "symbol_flood"
        a_ns = re.sub(r"\s+", "", a)
        if not is_grid_a and a_ns:
            if sum(ch.isalnum() for ch in a_ns) / len(a_ns) < 0.35:
                return False, "symbol_flood"

        # Excessive word repetition ('spam spam spam spam')
        p_words = re.findall(r"[A-Za-zÇĞİÖŞÜçğıöşü0-9]+", p.lower())
        if len(p_words) >= 5 and (len(set(p_words)) / len(p_words)) < 0.35:
            return False, "word_repeat_spam"
        if not is_grid_a:
            a_words = re.findall(r"[A-Za-zÇĞİÖŞÜçğıöşü0-9]+", a.lower())
            if len(a_words) >= 4 and (len(set(a_words)) / len(a_words)) < 0.35:
                return False, "word_repeat_spam"

        # Long vowel-less or single-run random keyboard mash ('xkqzwvtpbmn')
        vowels_re = re.compile(r"[aeıioöuüAEIİOÖUÜyY]")
        for txt, is_g in ((p, is_grid_p), (a, is_grid_a)):
            if is_g:
                continue
            for w in re.findall(r"[A-Za-zÇĞİÖŞÜçğıöşü]+", txt):
                if len(w) >= 26:
                    return False, "gibberish_run"
                if len(w) >= 10 and not vowels_re.search(w):
                    return False, "gibberish_consonants"

        if len(a) >= 20 and a.lower() == p.lower():
            return False, "prompt_echo"

        return True, "ok"

    def _find_verified_episode(self, user_prompt: str) -> str | None:
        for q_ep, a_ep in self.episodic_buffer:
            if q_ep == user_prompt:
                return a_ep
        return None

    def _screen_conflict_quarantine(
        self,
        user_prompt: str,
        target_answer: str,
        steps: int,
        confirm_thresh: int = 3,
    ) -> tuple[bool, str]:
        """
        Hippocampal Quarantine & Aleatoric Noise Shield:
          - When an already-verified prompt receives a conflicting answer:
            * Quarantines single-shot poisoned/corrupt injections (steps < 6, repeats < 3).
            * Permanently blocks self-contradictory random label streams (distinct new answers)
              as aleatoric noise.
            * Approves and passes through consistently repeated (>= 3 identical new claims) or
              sustained (steps >= 6, internally consistent) paradigm shifts.
        """
        old_ans = self._find_verified_episode(user_prompt)
        if old_ans is None:
            return True, "novel"
        if old_ans.strip() == target_answer.strip():
            self._conflict_quarantine.pop(user_prompt, None)
            return True, "consistent"

        qrec = self._conflict_quarantine.setdefault(user_prompt, {"counts": {}, "total": 0})
        ans_k = target_answer.strip()
        qrec["counts"][ans_k] = qrec["counts"].get(ans_k, 0) + 1
        qrec["total"] += 1

        n_distinct = len(qrec["counts"])
        cnt_cur = qrec["counts"][ans_k]
        ratio = cnt_cur / max(1, qrec["total"])

        # Self-contradictory random labels -> block as aleatoric noise.
        if n_distinct >= 2 and (cnt_cur < confirm_thresh or ratio < 0.70):
            self._hygiene_stats["blocked_aleatoric"] += 1
            self._log_event("hygiene_aleatoric_block", distinct_claims=n_distinct, total=qrec["total"])
            return False, "blocked_aleatoric"

        # Sustained consistent paradigm shift (e.g., JIT Bailout test, steps >= 6, single consistent claim)
        if steps >= 6 and n_distinct == 1:
            self._conflict_quarantine.pop(user_prompt, None)
            return True, "paradigm_shift_sustained"

        # Online stream requires at least `confirm_thresh` (3) consistent confirmations
        if cnt_cur >= confirm_thresh and ratio >= 0.75:
            self._conflict_quarantine.pop(user_prompt, None)
            self._log_event("hygiene_paradigm_confirmed", confirmations=cnt_cur)
            return True, "paradigm_shift_confirmed"

        self._hygiene_stats["quarantined_conflict"] += 1
        self._log_event("hygiene_quarantine", count=cnt_cur, needed=confirm_thresh)
        return False, "quarantined_conflict"

    def learn_text(
        self,
        user_prompt: str,
        target_answer: str,
        steps: int = 4,
        record_episode: bool = True,
        allow_spawn: bool = True,
        lr_scale: float = 1.0,
        early_stop_loss: float = 0.0,
        engram_dropout: float = 0.0,
        idle_limit: int = 45,
        hygiene_gate: bool = True,
    ):
        if hygiene_gate:
            ok_h, reason_h = self.check_data_hygiene(user_prompt, target_answer)
            if not ok_h:
                self._hygiene_stats["rejected_junk"] += 1
                self._log_event("hygiene_reject", reason=reason_h)
                return 0.0
            ok_q, _ = self._screen_conflict_quarantine(user_prompt, target_answer, steps=steps)
            if not ok_q:
                return 0.0

        prompt_str = self._format_prompt(user_prompt)
        full_str = prompt_str + target_answer + self.tokenizer.eos_token

        prompt_ids = self.tokenizer(prompt_str, return_tensors="pt").input_ids.to(self.device)
        full_ids = self.tokenizer(full_str, return_tensors="pt").input_ids.to(self.device)

        labels = full_ids.clone()
        labels[:, : prompt_ids.shape[1]] = -100

        prompt_len = prompt_ids.shape[1]
        lm_start = max(0, prompt_len - 1)
        labels_slice = labels[:, lm_start:]

        # Align Branch #0's key on the first taught sample (Engram mark_seen is deferred until learnability is verified)
        with torch.no_grad():
            if not self.branch0_ready:
                h_route0 = self._extract_route_hidden(full_ids)
                c_start, c_end = self._content_slice(prompt_len)
                init_key = self.whitener(h_route0[:, c_start:c_end, :].mean(dim=(0, 1)))
                self.branch_keys[0].copy_(init_key)
                self.branch0_ready.fill_(True)
            if not hygiene_gate:
                self.lookup.mark_seen(full_ids)
                if record_episode:
                    self._record_episode(user_prompt, target_answer)

        first_loss = None
        last_loss = 0.0
        info = None
        for step in range(steps):
            self.step_counter += 1
            logits, info, _ = self._forward_backbone_with_hooks(
                full_ids,
                lm_start_idx=lm_start,
                ood_scale=1.0,
                prompt_end=prompt_len,
                engram_dropout=engram_dropout,
                use_cache=False,
            )
            tot_loss, task_loss, _ = self.compute_loss(logits, labels_slice, info)
            last_loss = task_loss.item()
            if first_loss is None:
                first_loss = last_loss

            if (
                early_stop_loss > 0.0
                and last_loss <= early_stop_loss
                and float(info.get("max_tok_loss", last_loss)) <= max(0.15, early_stop_loss * 3.0)
            ):
                break

            # ART principle: a novel domain spawns its own branch via mitosis before overwriting an existing branch
            if allow_spawn and step == 0:
                spawned = self.maybe_spawn_branch(info, last_loss)
                if spawned is not None:
                    print(f"  [Step {step}] Spawned new plastic branch -> Branch #{spawned} (res={info['prompt_res']:.2f})")
                    logits, info, _ = self._forward_backbone_with_hooks(
                        full_ids,
                        lm_start_idx=lm_start,
                        ood_scale=1.0,
                        prompt_end=prompt_len,
                        engram_dropout=engram_dropout,
                        use_cache=False,
                    )
                    tot_loss, task_loss, _ = self.compute_loss(logits, labels_slice, info)
                    last_loss = task_loss.item()

            tot_loss.backward()

            deopt = self.apply_fuse_step(last_loss, info=info, lr_scale=lr_scale)
            if deopt:
                print(f"  [JIT Bailout] Deactivated conflicting Neutron Sub-Core -> {deopt}")

            self.update_hardening(info, last_loss)
            if allow_spawn and step > 0:
                spawned = self.maybe_spawn_branch(info, last_loss)
                if spawned is not None:
                    print(f"  [Step {step}] Spawned new plastic branch -> Branch #{spawned} (res={info['prompt_res']:.2f})")

            pruned = self.prune_idle_branches(info, idle_limit=idle_limit)
            if pruned:
                print(f"  [Step {step}] Apoptosis -> {pruned}")

        with torch.no_grad():
            # Deferred (Verified) Engram & Episodic Recording: commit only genuinely learnable data
            learnable = (not hygiene_gate) or (
                last_loss < 0.90 or (first_loss is not None and (first_loss - last_loss) >= 0.15)
            )
            if hygiene_gate:
                if learnable:
                    self.lookup.mark_seen(full_ids)
                    if record_episode:
                        self._record_episode(user_prompt, target_answer)
                    self._hygiene_stats["accepted"] += 1
                else:
                    self._hygiene_stats["deferred_skipped"] += 1
                    self._log_event("hygiene_deferred_skip", loss=round(last_loss, 3))

            if record_episode and learnable and info is not None:
                self._episode_vecs[user_prompt] = info["prompt_vec"].detach().clone()
            if info is not None and learnable:
                cur_r = info["prompt_res"]
                if self.res_ema == 0.0:
                    self.res_ema.fill_(max(0.65, min(0.995, cur_r)))
                elif allow_spawn or cur_r >= float(self.res_ema.item()) - 0.15:
                    self.res_ema.mul_(0.85).add_(0.15 * cur_r).clamp_(0.65, 0.995)

        return last_loss

    def learn_batch(
        self,
        pairs: list[tuple[str, str]],
        steps: int = 3,
        batch_size: int = 4,
        record_episode: bool = True,
        allow_spawn: bool = True,
        lr_scale: float = 1.0,
        early_stop_loss: float = 0.0,
        engram_dropout: float = 0.0,
        idle_limit: int = 45,
        shuffle: bool = True,
        seed: int | None = None,
        hygiene_gate: bool = True,
    ) -> float:
        """
        Mini-batch continual learning with gradient accumulation (zero extra VRAM cost).
        Prevents last-sample overwrite / label oscillation from batch=1 updates and
        learns multi-class decision boundaries with clean averaged gradients.
        """
        if not pairs:
            return 0.0

        # Axis 5: Intra-batch junk/spam, self-contradiction (aleatoric noise), and hippocampal quarantine filter
        clean_pairs = pairs
        if hygiene_gate:
            ans_by_q: dict[str, set[str]] = {}
            for q_raw, a_raw in pairs:
                if isinstance(q_raw, str) and isinstance(a_raw, str):
                    ans_by_q.setdefault(q_raw.strip(), set()).add(a_raw.strip())
            intra_conflict_qs = {q_k for q_k, a_set in ans_by_q.items() if len(a_set) >= 2}

            filtered = []
            for q_raw, a_raw in pairs:
                ok_h, reason_h = self.check_data_hygiene(q_raw, a_raw)
                if not ok_h:
                    self._hygiene_stats["rejected_junk"] += 1
                    self._log_event("hygiene_reject", reason=reason_h)
                    continue
                if q_raw.strip() in intra_conflict_qs:
                    self._hygiene_stats["blocked_aleatoric"] += 1
                    self._log_event("hygiene_aleatoric_block", source="intra_batch")
                    continue
                ok_q, _ = self._screen_conflict_quarantine(q_raw, a_raw, steps=steps)
                if not ok_q:
                    continue
                filtered.append((q_raw, a_raw))
            clean_pairs = filtered
            if not clean_pairs:
                return 0.0

        prepared = []
        for user_prompt, target_answer in clean_pairs:
            prompt_str = self._format_prompt(user_prompt)
            full_str = prompt_str + target_answer + self.tokenizer.eos_token

            prompt_ids = self.tokenizer(prompt_str, return_tensors="pt").input_ids.to(self.device)
            full_ids = self.tokenizer(full_str, return_tensors="pt").input_ids.to(self.device)
            labels = full_ids.clone()
            labels[:, : prompt_ids.shape[1]] = -100

            prompt_len = prompt_ids.shape[1]
            lm_start = max(0, prompt_len - 1)
            labels_slice = labels[:, lm_start:]

            with torch.no_grad():
                if not self.branch0_ready:
                    h_route0 = self._extract_route_hidden(full_ids)
                    c_start, c_end = self._content_slice(prompt_len)
                    init_key = self.whitener(h_route0[:, c_start:c_end, :].mean(dim=(0, 1)))
                    self.branch_keys[0].copy_(init_key)
                    self.branch0_ready.fill_(True)
                if not hygiene_gate:
                    self.lookup.mark_seen(full_ids)
                    if record_episode:
                        self._record_episode(user_prompt, target_answer)

            prepared.append((user_prompt, target_answer, full_ids, prompt_len, lm_start, labels_slice))

        rng = random.Random(seed) if seed is not None else random
        bs = max(1, int(batch_size))
        last_epoch_loss = 0.0
        just_bailed_out = False
        first_item_losses: dict[int, float] = {}
        last_item_losses: dict[int, float] = {}
        last_item_vecs: dict[int, torch.Tensor] = {}

        for ep in range(steps):
            order = list(range(len(prepared)))
            if shuffle and len(order) > 1:
                rng.shuffle(order)

            epoch_losses = []
            epoch_max_toks = []
            for start in range(0, len(order), bs):
                chunk_idx = order[start : start + bs]
                chunk_n = len(chunk_idx)
                self.zero_grad(set_to_none=True)

                chunk_losses = []
                chunk_max_toks = []
                alpha_means = []
                prompt_vecs = []
                prompt_ress = []
                branch_ress = []
                branch_gates = []
                sc_res_max = None
                did_backward = False

                for k_idx in chunk_idx:
                    user_prompt_k, _, full_ids, prompt_len, lm_start, labels_slice = prepared[k_idx]
                    logits, info, _ = self._forward_backbone_with_hooks(
                        full_ids,
                        lm_start_idx=lm_start,
                        ood_scale=1.0,
                        prompt_end=prompt_len,
                        engram_dropout=engram_dropout,
                        use_cache=False,
                    )
                    last_item_vecs[k_idx] = info["prompt_vec"].detach().clone()
                    tot_loss, task_loss, _ = self.compute_loss(logits, labels_slice, info)
                    item_loss = task_loss.item()

                    # ART principle: a novel domain spawns its own branch on the first pass (or after JIT bailout)
                    if allow_spawn and (ep == 0 or just_bailed_out):
                        spawned = self.maybe_spawn_branch(info, item_loss)
                        if spawned is not None:
                            just_bailed_out = False
                            # Clear foreign gradients accumulated earlier in this chunk from existing branches before mitosis
                            for old_i in range(self.max_branches):
                                if old_i != spawned:
                                    for p_old in self.branches[old_i].parameters():
                                        p_old.grad = None
                            if self.branch_keys.grad is not None:
                                self.branch_keys.grad.zero_()
                            print(
                                f"  [Batch ep={ep}] Spawned new plastic branch -> Branch #{spawned} (res={info['prompt_res']:.2f})"
                            )
                            logits, info, _ = self._forward_backbone_with_hooks(
                                full_ids,
                                lm_start_idx=lm_start,
                                ood_scale=1.0,
                                prompt_end=prompt_len,
                                engram_dropout=engram_dropout,
                                use_cache=False,
                            )
                            last_item_vecs[k_idx] = info["prompt_vec"].detach().clone()
                            tot_loss, task_loss, _ = self.compute_loss(logits, labels_slice, info)
                            item_loss = task_loss.item()

                    if k_idx not in first_item_losses:
                        first_item_losses[k_idx] = item_loss
                    last_item_losses[k_idx] = item_loss

                    item_max_tok = float(info.get("max_tok_loss", item_loss))
                    chunk_losses.append(item_loss)
                    chunk_max_toks.append(item_max_tok)
                    alpha_means.append(info["alpha"].mean(dim=(0, 1)).detach())
                    prompt_vecs.append(info["prompt_vec"])
                    prompt_ress.append(info["prompt_res"])
                    branch_ress.append(info["branch_res"])
                    branch_gates.append(info["branch_gate"])
                    sc_r = info["sc_res"]
                    sc_res_max = sc_r if sc_res_max is None else torch.maximum(sc_res_max, sc_r)

                    if (
                        early_stop_loss > 0.0
                        and item_loss <= early_stop_loss
                        and item_max_tok <= max(0.15, early_stop_loss * 3.0)
                    ):
                        continue
                    (tot_loss / chunk_n).backward()
                    did_backward = True

                mean_loss = sum(chunk_losses) / chunk_n
                batch_max_tok = max(chunk_max_toks)
                epoch_losses.extend(chunk_losses)
                epoch_max_toks.extend(chunk_max_toks)

                mean_alpha_vec = torch.stack(alpha_means, dim=0).mean(dim=0)
                resp_per_item = [a * float(g) for a, g in zip(alpha_means, branch_gates)]
                branch_resp_max = torch.stack(resp_per_item, dim=0).max(dim=0).values
                batch_info = {
                    "alpha": mean_alpha_vec.view(1, 1, -1),
                    "branch_resp_max": branch_resp_max,
                    "prompt_vec": F.normalize(
                        torch.stack(prompt_vecs, dim=0).mean(dim=0), dim=-1, eps=1e-6
                    ),
                    "prompt_res": sum(prompt_ress) / chunk_n,
                    "branch_res": sum(branch_ress) / chunk_n,
                    "branch_gate": sum(branch_gates) / chunk_n,
                    "sc_res": sc_res_max,
                    "max_tok_loss": batch_max_tok,
                }

                self.step_counter += 1
                if did_backward:
                    batch_lr_mult = 1.0 if chunk_n == 1 else min(1.6, math.sqrt(chunk_n))
                    deopt = self.apply_fuse_step(
                        mean_loss, info=batch_info, lr_scale=lr_scale * batch_lr_mult
                    )
                    if deopt:
                        just_bailed_out = True
                        print(f"  [JIT Bailout] Deactivated conflicting Neutron Sub-Core -> {deopt}")

                step_weight = 1.0 if chunk_n == 1 else 0.65 * chunk_n
                self.update_hardening(
                    batch_info,
                    mean_loss,
                    step_weight=step_weight,
                    per_item_ctx=list(zip(alpha_means, prompt_vecs)),
                )

                pruned = self.prune_idle_branches(
                    batch_info, idle_limit=idle_limit, idle_inc=chunk_n
                )
                if pruned:
                    print(f"  [Batch ep={ep}] Apoptosis -> {pruned}")

                with torch.no_grad():
                    cur_r = batch_info["prompt_res"]
                    if self.res_ema == 0.0:
                        self.res_ema.fill_(max(0.65, min(0.995, cur_r)))
                    elif allow_spawn or cur_r >= float(self.res_ema.item()) - 0.15:
                        self.res_ema.mul_(0.85).add_(0.15 * cur_r).clamp_(0.65, 0.995)

            last_epoch_loss = sum(epoch_losses) / len(epoch_losses)
            if ep >= 1 and self.spawn_cooldown > 0:
                self.spawn_cooldown -= 1
            if (
                early_stop_loss > 0.0
                and last_epoch_loss <= early_stop_loss
                and max(epoch_max_toks) <= max(0.15, early_stop_loss * 3.0)
            ):
                break

        # Deferred (Verified) Engram & Episodic Recording: commit only learnable samples permanently
        with torch.no_grad():
            for k_idx, (q_k, a_k, full_ids_k, _, _, _) in enumerate(prepared):
                l_end = last_item_losses.get(k_idx, last_epoch_loss)
                l_start = first_item_losses.get(k_idx, l_end)
                learnable_k = (not hygiene_gate) or (l_end < 0.90 or (l_start - l_end) >= 0.15)
                if hygiene_gate:
                    if learnable_k:
                        self.lookup.mark_seen(full_ids_k)
                        if record_episode:
                            self._record_episode(q_k, a_k)
                        self._hygiene_stats["accepted"] += 1
                    else:
                        self._hygiene_stats["deferred_skipped"] += 1
                if record_episode and learnable_k and k_idx in last_item_vecs:
                    self._episode_vecs[q_k] = last_item_vecs[k_idx]

        return last_epoch_loss

    def surgical_revise(
        self,
        user_prompt: str,
        new_answer: str,
        steps: int = 10,
        max_siblings: int = 4,
        lr_scale: float = 1.0,
        engram_dropout: float = 0.25,
    ) -> dict:
        """
        Neighbor-Anchored Surgical Belief Revision:
        Updates ONLY the targeted fact with new knowledge while preserving sibling facts
        (nearest episodes) about the same entity/branch.
        """
        ok_h, reason_h = self.check_data_hygiene(user_prompt, new_answer)
        if not ok_h:
            self._hygiene_stats["rejected_junk"] += 1
            self._log_event("hygiene_reject", reason=reason_h, source="surgical_revise")
            return {"revised": False, "reason": reason_h, "siblings_anchored": 0, "loss": 0.0}

        prompt_str = self._format_prompt(user_prompt)
        prompt_ids = self.tokenizer(prompt_str, return_tensors="pt").input_ids.to(self.device)
        with torch.no_grad():
            h_r = self._extract_route_hidden(prompt_ids)
            c0, c1 = self._content_slice(prompt_ids.shape[1])
            q_vec = self.whitener(h_r[:, c0:c1, :].mean(dim=(0, 1)))

            # If the target branch is in the inner shell, surgically soften only its hardness temporarily
            if self.active_mask.any():
                k_norm = F.normalize(self.branch_keys, dim=-1, eps=1e-6)
                sims_b = torch.matmul(q_vec, k_norm.T).masked_fill(~self.active_mask, -1.0)
                dom_b = int(sims_b.argmax().item())
                if self.branch_shell[dom_b] == 1:
                    self.branch_hardness[dom_b] = max(0.35, float(self.branch_hardness[dom_b].item()) * 0.55)
                    self.branch_shell[dom_b] = 0

            # Gather sibling facts (nearest episodes) in the same entity/domain as anchors
            sib_scored = []
            for q_ep, a_ep in self.episodic_buffer:
                if q_ep == user_prompt:
                    continue
                ev = self._episode_vecs.get(q_ep)
                if ev is None:
                    ids_ep = self.tokenizer(self._format_prompt(q_ep), return_tensors="pt").input_ids.to(self.device)
                    hr_ep = self._extract_route_hidden(ids_ep)
                    ce0, ce1 = self._content_slice(ids_ep.shape[1])
                    ev = self.whitener(hr_ep[:, ce0:ce1, :].mean(dim=(0, 1)))
                    self._episode_vecs[q_ep] = ev.detach().clone()
                sim_val = float((q_vec * ev.to(q_vec.device)).sum().item())
                if sim_val >= 0.45:
                    sib_scored.append((sim_val, q_ep, a_ep))
            sib_scored.sort(key=lambda x: x[0], reverse=True)
            siblings = [(q_ep, a_ep) for _, q_ep, a_ep in sib_scored[:max_siblings]]

        # Update the old record with the new fact and clear quarantine
        self._conflict_quarantine.pop(user_prompt, None)
        self._record_episode(user_prompt, new_answer)
        self._episode_vecs[user_prompt] = q_vec.detach().clone()

        # Train target revision + sibling anchors together in a balanced mini-batch (zero collateral damage)
        surgical_pairs = [(user_prompt, new_answer), (user_prompt, new_answer)] + siblings
        loss_val = self.learn_batch(
            surgical_pairs,
            steps=steps,
            batch_size=min(4, len(surgical_pairs)),
            record_episode=False,
            allow_spawn=False,
            lr_scale=lr_scale,
            engram_dropout=engram_dropout,
            idle_limit=1000,
            shuffle=True,
            hygiene_gate=False,
        )
        with torch.no_grad():
            full_ids = self.tokenizer(
                prompt_str + new_answer + self.tokenizer.eos_token, return_tensors="pt"
            ).input_ids.to(self.device)
            self.lookup.mark_seen(full_ids)
        self._log_event(
            "surgical_revise",
            siblings=len(siblings),
            loss=round(loss_val, 4),
        )
        return {
            "revised": True,
            "reason": "ok",
            "siblings_anchored": len(siblings),
            "loss": round(loss_val, 4),
        }

    @torch.no_grad()
    def detect_compositional_units(
        self,
        h_route: torch.Tensor,
        prompt_end: int,
        input_ids: torch.Tensor | None = None,
    ) -> dict:
        """
        Clause-Window Compositional Detection (Global Workspace Detector):
        If different sliding windows (clauses) of a query are predominantly owned by two
        distinct specialist branches/neutrons, identifies that pair with zero domain hardcoding.
        Returns None for single-domain and OOD queries.
        """
        units: list[tuple[str, int]] = []
        k_list = []
        for i in range(self.max_branches):
            if bool(self.active_mask[i].item()):
                units.append(("branch", i))
                k_list.append(F.normalize(self.branch_keys[i], dim=-1, eps=1e-6))
        for s in range(self.max_subcores):
            if bool(self.subcore_active[s].item()):
                units.append(("subcore", s))
                k_list.append(F.normalize(self.subcore_keys[s], dim=-1, eps=1e-6))

        empty = {
            "pair": None,
            "units": {},
            "n_windows": 0,
            "pair_peak_res": 0.0,
            "mean_pos": {},
            "tail_target": None,
            "tail_margin": 0.0,
        }
        if len(units) < 2:
            return empty

        c_start, c_end = self._content_slice(prompt_end)
        hc = h_route[0, c_start:c_end, :]
        T = int(hc.size(0))
        if T < 10:
            return empty

        K_all = torch.stack(k_list, dim=0)  # [M, d]
        W = max(5, min(10, T // 3))
        stride = max(1, W // 3)
        win_starts = list(range(0, max(1, T - W + 1), stride))
        if (T - W) > 0 and win_starts[-1] != (T - W):
            win_starts.append(T - W)

        win_vecs = torch.stack(
            [self.whitener(hc[s : s + W].mean(dim=0)) for s in win_starts], dim=0
        )
        S = torch.matmul(win_vecs, K_all.T)  # [N_w, M]
        win_best = S.argmax(dim=-1).tolist()
        win_score = S.max(dim=-1).values.tolist()

        counts: dict[int, int] = {}
        sum_scores: dict[int, float] = {}
        peaks: dict[int, float] = {}
        pos_sum: dict[int, float] = {}
        for w_i, (u_idx, sc) in enumerate(zip(win_best, win_score)):
            if sc >= 0.45:
                counts[u_idx] = counts.get(u_idx, 0) + 1
                sum_scores[u_idx] = sum_scores.get(u_idx, 0.0) + sc
                peaks[u_idx] = max(peaks.get(u_idx, -1.0), sc)
                pos_sum[u_idx] = pos_sum.get(u_idx, 0.0) + float(w_i)

        n_w = len(win_starts)
        ranked = sorted(counts.keys(), key=lambda u: (sum_scores[u], peaks[u]), reverse=True)
        pair = None
        pair_peak = 0.0
        if len(ranked) >= 2:
            u1, u2 = ranked[0], ranked[1]
            min_w = max(2, int(0.15 * n_w))
            if counts[u1] >= min_w and counts[u2] >= min_w and peaks[u2] >= 0.48:
                pair = (units[u1], units[u2])
                pair_peak = 0.5 * (peaks[u1] + peaks[u2])

        mean_pos = {units[u]: pos_sum[u] / max(1, counts[u]) for u in ranked}
        clauses: dict[tuple[str, int], list[int]] = {}
        tail_target = None
        tail_margin = 0.0
        if pair is not None:
            # Extract clean clauses between the two experts via local-window token assignment
            # (zero domain hardcoding; cleanly separates both sequential and interleaved clauses)
            tok_w = self.whitener(hc.unsqueeze(0))  # [1, T, d]
            loc_w = F.avg_pool1d(
                tok_w.transpose(1, 2), kernel_size=5, stride=1, padding=2
            ).transpose(1, 2)[0]
            loc_w = F.normalize(loc_w, dim=-1, eps=1e-6)
            idx1, idx2 = ranked[0], ranked[1]
            s_pair = torch.matmul(loc_w, torch.stack([K_all[idx1], K_all[idx2]], dim=0).T)  # [T, 2]
            owner = (s_pair[:, 1] > s_pair[:, 0]).long().tolist()
            # 3-token majority smoothing (removes single conjunction/punctuation glitches)
            if T >= 3:
                sm = list(owner)
                for ti in range(1, T - 1):
                    if owner[ti - 1] == owner[ti + 1]:
                        sm[ti] = owner[ti - 1]
                owner = sm
            clauses[units[idx1]] = [c_start + ti for ti, o in enumerate(owner) if o == 0]
            clauses[units[idx2]] = [c_start + ti for ti, o in enumerate(owner) if o == 1]

            # Question-Anchored Target Window Detection: whichever expert is closer to the narrow
            # window immediately preceding the last '?' (or trailing window if absent) becomes
            # Hop 2 (target synthesis) and the other becomes Hop 1 (prerequisite), immune to post-'?' formatting instructions.
            q_end = T
            if input_ids is not None:
                ids_slice = input_ids[0, c_start:c_end].tolist()
                q_pos = -1
                for ti in range(len(ids_slice) - 1, -1, -1):
                    if "?" in self.tokenizer.decode([ids_slice[ti]]):
                        q_pos = ti
                        break
                if q_pos >= 3:
                    q_end = q_pos + 1
            q_w = min(q_end, max(5, min(7, W)))
            q_start = max(0, q_end - q_w)
            tail_vec = self.whitener(hc[q_start:q_end].mean(dim=0))
            ts1 = float((tail_vec * K_all[idx1]).sum().item())
            ts2 = float((tail_vec * K_all[idx2]).sum().item())
            tail_target = units[idx1] if ts1 >= ts2 else units[idx2]
            tail_margin = abs(ts1 - ts2)

        return {
            "pair": pair,
            "units": {
                f"{units[u][0]}:{units[u][1]}": {
                    "wins": counts[u],
                    "peak": round(peaks[u], 3),
                    "support": round(sum_scores[u], 3),
                }
                for u in ranked
            },
            "n_windows": n_w,
            "pair_peak_res": round(pair_peak, 3),
            "mean_pos": mean_pos,
            "clause_token_pos": clauses,
            "tail_target": tail_target,
            "tail_margin": round(tail_margin, 4),
        }

    @torch.no_grad()
    def _eval_unit_first_token_entropy(
        self,
        input_ids: torch.Tensor,
        forced_unit: tuple[str, int],
        ood_override: float = 0.95,
    ) -> float:
        """Information-theoretic ordering: the first step (Hop 1) is the lower-entropy expert whose inputs are ready in the query."""
        logits, _, _ = self._forward_backbone_with_hooks(
            input_ids,
            last_token_only=True,
            ood_scale=ood_override,
            prompt_end=input_ids.shape[1],
            eval_epistemic=False,
            forced_unit=forced_unit,
            ood_override=ood_override,
            use_cache=False,
        )
        probs = F.softmax(logits[:, -1, :], dim=-1)
        ent = -(probs * (probs + 1e-12).log()).sum(dim=-1).item()
        return float(ent)

    @torch.no_grad()
    def _chat_single(
        self,
        user_prompt: str,
        max_new_tokens: int = 200,
        abstain_on_ood: bool = False,
        forced_unit: tuple[str, int] | None = None,
        ood_override: float | None = None,
        temperature: float = 0.0,
        top_p: float = 0.9,
        enable_thinking: bool = False,
    ) -> tuple[str, dict]:
        prompt_str = self._format_prompt(user_prompt, enable_thinking=enable_thinking)
        input_ids = self.tokenizer(prompt_str, return_tensors="pt").input_ids.to(self.device)

        generated = []
        prompt_stats = None
        kv_cache = None
        cur_input = input_ids
        prev_tok = None
        ood_scale = 1.0 if ood_override is None else float(ood_override)
        cached_prompt_vec = None

        for step in range(max_new_tokens):
            logits, info, kv_cache = self._forward_backbone_with_hooks(
                cur_input,
                prev_token_ids=prev_tok,
                last_token_only=True,
                ood_scale=ood_scale,
                prompt_end=input_ids.shape[1] if step == 0 else None,
                cached_prompt_vec=cached_prompt_vec,
                eval_epistemic=(step == 0),
                abstain_on_ood=abstain_on_ood if forced_unit is None else False,
                forced_unit=forced_unit,
                ood_override=ood_override,
                cache=kv_cache,
                use_cache=True,
            )

            if step == 0:
                prompt_stats = info["prompt_stats"]
                if info.get("abstained_early"):
                    # Default OOD abstention reply (matched by both abstained=True and REFUSAL_KWS)
                    return (
                        "I cannot verify this: no verified facts or rules for this topic exist in memory.",
                        prompt_stats,
                    )
                ood_scale = info["ood_scale"]
                cached_prompt_vec = info["prompt_vec_batch"]

            next_logits = logits[:, -1, :].clone()
            if generated:
                for prev_id in set(generated[-24:]):
                    val = next_logits[0, prev_id]
                    next_logits[0, prev_id] = val / 1.20 if val > 0 else val * 1.20

            if temperature > 0.0:
                scaled = next_logits[0] / max(1e-4, float(temperature))
                probs = F.softmax(scaled, dim=-1)
                if 0.0 < top_p < 1.0:
                    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                    cum_probs = torch.cumsum(sorted_probs, dim=-1)
                    keep = cum_probs <= top_p
                    keep[0] = True
                    filtered = torch.where(keep, sorted_probs, torch.zeros_like(sorted_probs))
                    filtered = filtered / filtered.sum().clamp_min(1e-8)
                    sampled_local = torch.multinomial(filtered, num_samples=1)
                    next_token = sorted_idx[sampled_local].view(1, 1)
                else:
                    next_token = torch.multinomial(probs, num_samples=1).view(1, 1)
            else:
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            tok_id = next_token.item()
            if tok_id in self._stop_token_ids:
                break
            generated.append(tok_id)
            prev_tok = cur_input[:, -1:]
            cur_input = next_token

        raw_reply = self.tokenizer.decode(generated, skip_special_tokens=True)
        thought_match = re.search(
            r"(?:<\|?thought\|?>|<think>)(.*?)(?:<\|?/thought\|?>|<thought\|>|</think>)",
            raw_reply,
            flags=re.DOTALL,
        )
        # Strip leaked thinking tags from Gemma-4 (<|thought|>...) and Qwen3/DeepSeek (<think>...)
        reply = re.sub(
            r"(?:<\|?thought\|?>|<think>).*?(?:<\|?/thought\|?>|<thought\|>|</think>)",
            "",
            raw_reply,
            flags=re.DOTALL,
        ).strip()
        if prompt_stats is not None:
            prompt_stats["tokens_generated"] = len(generated)
            if thought_match:
                prompt_stats["thought_trace"] = thought_match.group(1).strip()[:240]
        return reply, prompt_stats

    @torch.no_grad()
    def chat(
        self,
        user_prompt: str,
        max_new_tokens: int = 200,
        abstain_on_ood: bool = False,
        auto_compose: bool = False,
        temperature: float = 0.0,
        top_p: float = 0.9,
        enable_thinking: bool = False,
    ) -> tuple[str, dict]:
        if not auto_compose or (
            int(self.active_mask.sum().item()) + int(self.subcore_active.sum().item()) < 2
        ):
            return self._chat_single(
                user_prompt,
                max_new_tokens=max_new_tokens,
                abstain_on_ood=abstain_on_ood,
                temperature=temperature,
                top_p=top_p,
                enable_thinking=enable_thinking,
            )

        # Global Workspace: if query clauses activate 2 distinct experts, synthesize in
        # 2 isolated steps ordered by target-window/entropy without logit interference.
        prompt_str = self._format_prompt(user_prompt)
        input_ids = self.tokenizer(prompt_str, return_tensors="pt").input_ids.to(self.device)
        h_route = self._extract_route_hidden(input_ids)
        comp = self.detect_compositional_units(h_route, input_ids.shape[1], input_ids=input_ids)
        if comp["pair"] is None:
            return self._chat_single(
                user_prompt,
                max_new_tokens=max_new_tokens,
                abstain_on_ood=abstain_on_ood,
            )

        u1, u2 = comp["pair"]
        tok_pos = comp.get("clause_token_pos", {})
        id_list = input_ids[0].tolist()

        def _decode_clause(unit_key) -> str:
            pos = tok_pos.get(unit_key, [])
            if len(pos) < 3:
                return user_prompt
            txt = self.tokenizer.decode([id_list[p] for p in pos], skip_special_tokens=True).strip(" ,;:-")
            return txt if len(txt) >= 6 else user_prompt

        cl1 = _decode_clause(u1)
        cl2 = _decode_clause(u2)

        def _trim_to_question(txt: str) -> str:
            qi = txt.rfind("?")
            return txt[: qi + 1].strip() if qi >= 6 else txt.strip()

        q1_probe = _trim_to_question(cl1) if "?" in cl1 else f"{cl1} nedir?"
        q2_probe = _trim_to_question(cl2) if "?" in cl2 else f"{cl2} nedir?"

        # Domain-agnostic Hop-1 / Hop-2 ordering:
        # 1) Tail-window target detection: the expert matching the final question/request window
        #    (tail_margin >= 0.03) is the target synthesis (Hop 2); the other is the prerequisite (Hop 1).
        # 2) If tail margin is narrow, the question clause (containing '?') is taken as Hop 2.
        # 3) If still ambiguous, information-theoretic first-token entropy (lower entropy = Hop 1) breaks the tie.
        tail_target = comp.get("tail_target")
        tail_margin = float(comp.get("tail_margin", 0.0))
        q1_has_q = "?" in cl1
        q2_has_q = "?" in cl2
        if tail_target is not None and tail_margin >= 0.03:
            if u1 == tail_target:
                u1, u2 = u2, u1
                cl1, cl2 = cl2, cl1
                q1_probe, q2_probe = q2_probe, q1_probe
            h1, h2 = -1.0, -1.0
        elif q1_has_q and not q2_has_q:
            u1, u2 = u2, u1
            cl1, cl2 = cl2, cl1
            q1_probe, q2_probe = q2_probe, q1_probe
            h1, h2 = -1.0, -1.0
        elif q2_has_q and not q1_has_q:
            h1, h2 = -1.0, -1.0
        else:
            ids1 = self.tokenizer(self._format_prompt(q1_probe), return_tensors="pt").input_ids.to(self.device)
            ids2 = self.tokenizer(self._format_prompt(q2_probe), return_tensors="pt").input_ids.to(self.device)
            h1 = self._eval_unit_first_token_entropy(ids1, u1, ood_override=0.95)
            h2 = self._eval_unit_first_token_entropy(ids2, u2, ood_override=0.95)
            if abs(h1 - h2) < 0.08:
                p1 = comp["mean_pos"].get(u1, 0.0)
                p2 = comp["mean_pos"].get(u2, 0.0)
                if p2 < p1:
                    u1, u2 = u2, u1
                    cl1, cl2 = cl2, cl1
                    q1_probe, q2_probe = q2_probe, q1_probe
                    h1, h2 = h2, h1
            elif h2 < h1:
                u1, u2 = u2, u1
                cl1, cl2 = cl2, cl1
                q1_probe, q2_probe = q2_probe, q1_probe
                h1, h2 = h2, h1

        # Hop 1: only u1 answers its isolated clause and writes to the workspace
        hop1_ans, _ = self._chat_single(
            q1_probe,
            max_new_tokens=min(32, max(24, max_new_tokens)),
            abstain_on_ood=False,
            forced_unit=u1,
            ood_override=0.95,
        )
        # Hop 2: intermediate result written to the workspace is combined with u2's clean question clause
        # for isolated synthesis (post-'?' formatting instructions are trimmed to prevent generation boundary drift).
        cl2_clean = _trim_to_question(cl2)
        ws_prompt = f"Ara bilgi: {hop1_ans}. {cl2_clean}"
        final_ans, st_final = self._chat_single(
            ws_prompt,
            max_new_tokens=max_new_tokens,
            abstain_on_ood=False,
            forced_unit=u2,
            ood_override=0.95,
        )
        st_final["composed"] = True
        st_final["workspace_units"] = [f"{u1[0]}:{u1[1]}", f"{u2[0]}:{u2[1]}"]
        st_final["workspace_entropies"] = [round(h1, 3), round(h2, 3)]
        st_final["workspace_intermediate"] = hop1_ans
        st_final["workspace_clauses"] = [cl1[:80], cl2[:80]]
        st_final["clause_units"] = comp["units"]
        return final_ans, st_final

    # --------------------------------------------------------------------------
    # AXIS 4: AUTONOMOUS / REWARD-BASED LEARNING (Experience Without a Gold Teacher)
    # --------------------------------------------------------------------------
    @torch.no_grad()
    def score_options(
        self,
        user_prompt: str,
        options: list[str],
        ood_override: float | None = None,
    ) -> tuple[list[float], dict]:
        """
        Scores discrete action options using ValenceShell's exact conditional log-probabilities.
        Computes scores in a single O(1) forward pass when options have distinct first tokens.
        """
        prompt_str = self._format_prompt(user_prompt)
        prompt_ids = self.tokenizer(prompt_str, return_tensors="pt").input_ids.to(self.device)
        opt_tok_lists = [
            self.tokenizer(opt, add_special_tokens=False).input_ids for opt in options
        ]
        first_toks = [toks[0] for toks in opt_tok_lists if toks]
        ood_scale = 1.0 if ood_override is None else float(ood_override)

        logits0, info0, _ = self._forward_backbone_with_hooks(
            prompt_ids,
            last_token_only=True,
            ood_scale=ood_scale,
            prompt_end=prompt_ids.shape[1],
            eval_epistemic=True,
            allow_abstain=False,
            ood_override=ood_override,
            use_cache=False,
        )
        prompt_stats = info0["prompt_stats"]

        if len(first_toks) == len(options) and len(set(first_toks)) == len(options):
            lp0 = F.log_softmax(logits0[0, -1, :], dim=-1)
            scores = [float(lp0[tid].item()) for tid in first_toks]
            return scores, prompt_stats

        # For options sharing a prefix, compute full-sequence mean conditional log-probability
        scores = []
        p_len = prompt_ids.shape[1]
        lm_start = max(0, p_len - 1)
        eff_ood = float(info0["ood_scale"])
        for opt in options:
            full_ids = self.tokenizer(prompt_str + opt, return_tensors="pt").input_ids.to(self.device)
            logits_f, _, _ = self._forward_backbone_with_hooks(
                full_ids,
                lm_start_idx=lm_start,
                ood_scale=eff_ood,
                prompt_end=p_len,
                ood_override=eff_ood,
                use_cache=False,
            )
            target_ids = full_ids[0, p_len:]
            if target_ids.numel() == 0:
                scores.append(-100.0)
                continue
            step_lp = F.log_softmax(logits_f[0, : target_ids.numel(), :], dim=-1)
            tok_lp = step_lp.gather(1, target_ids.unsqueeze(1)).squeeze(1)
            scores.append(float(tok_lp.mean().item()))
        return scores, prompt_stats

    @torch.no_grad()
    def act_from_options(
        self,
        user_prompt: str,
        options: list[str],
        temperature: float = 0.0,
        epsilon: float = 0.0,
        ood_override: float | None = None,
        exclude: set[str] | list[str] | None = None,
        rng: random.Random | None = None,
    ) -> tuple[str, list[float], dict]:
        """Selects a discrete action via exploration-exploitation (epsilon-greedy / scale-normalized Boltzmann)."""
        scores, st = self.score_options(user_prompt, options, ood_override=ood_override)
        excl = set(exclude) if exclude else set()
        valid_idx = [i for i, opt in enumerate(options) if opt not in excl]
        if not valid_idx:
            valid_idx = list(range(len(options)))

        sc_valid = torch.tensor([scores[i] for i in valid_idx], dtype=torch.float32)
        if temperature > 0.0:
            # Apply scale-normalized Boltzmann sampling only during exploration (temperature > 0)
            # so the frozen Proton's subword frequency prior (8-12 logit gap) does not lock out exploration.
            sc_std = float(sc_valid.std().item()) if sc_valid.numel() > 1 else 1.0
            norm_sc = (sc_valid - sc_valid.mean()) / max(1.0, sc_std)
            probs_v = F.softmax(norm_sc / max(1e-4, float(temperature)), dim=0)
        else:
            probs_v = F.softmax(sc_valid, dim=0)

        probs = [0.0] * len(options)
        for j, orig_i in enumerate(valid_idx):
            probs[orig_i] = round(float(probs_v[j].item()), 4)

        rr = rng if rng is not None else random
        if epsilon > 0.0 and rr.random() < epsilon:
            chosen_local = rr.randrange(len(valid_idx))
        elif temperature > 0.0:
            u = rr.random()
            acc = 0.0
            chosen_local = len(valid_idx) - 1
            for j, p in enumerate(probs_v.tolist()):
                acc += p
                if u <= acc:
                    chosen_local = j
                    break
        else:
            chosen_local = int(torch.argmax(sc_valid).item())
        return options[valid_idx[chosen_local]], probs, st

    def learn_from_feedback(
        self,
        user_prompt: str,
        action: str,
        reward: float,
        options: list[str] | None = None,
        pos_thresh: float = 0.20,
        neg_thresh: float = -0.05,
        steps_pos: int = 3,
        steps_neg: int = 1,
        lr_scale: float = 1.0,
        engram_dropout: float = 0.35,
        allow_spawn: bool = True,
        idle_limit: int = 150,
    ) -> dict:
        """
        Pure scalar reward/penalty learning without a gold teacher:
          - Positive Dopamine (reward >= pos_thresh): stores self-verified success in
            reward_buffer (Best-of-N) and reinforces the plastic branch with Engram Dropout.
          - Negative Dopamine (reward <= neg_thresh): suppresses the bad action via Bounded
            Unlikelihood (-log(1 - p_bad)) to steer exploration toward other actions without
            perturbing the Proton, Engram, or hardening counters.
        """
        r = float(reward)
        if r >= pos_thresh:
            prev = self.reward_buffer.get(user_prompt)
            improved = (prev is None) or (r >= float(prev["reward"]))
            if improved:
                self.reward_buffer[user_prompt] = {
                    "action": action,
                    "reward": r,
                    "trials": (prev["trials"] + 1) if prev is not None else 1,
                }
            else:
                prev["trials"] += 1

            # Online Experience Replay (DQN-style micro-batch): when reward_buffer has enough
            # past wins, pair today's win with 3 random self-verified experiences for a batch=4
            # update -> prevents single-step last-action oscillation and preserves first-trial payoff.
            train_chunk = [(user_prompt, action)]
            other_wins = [
                (q_old, rec["action"])
                for q_old, rec in self.reward_buffer.items()
                if q_old != user_prompt and float(rec["reward"]) >= pos_thresh
            ]
            if other_wins:
                k_rep = min(3, len(other_wins))
                train_chunk.extend(random.sample(other_wins, k_rep))

            r_gain = min(1.30, max(0.35, r))
            loss_val = self.learn_batch(
                train_chunk,
                steps=max(1, int(steps_pos)),
                batch_size=len(train_chunk),
                record_episode=improved,
                allow_spawn=allow_spawn,
                lr_scale=lr_scale * r_gain,
                engram_dropout=engram_dropout,
                idle_limit=idle_limit,
                shuffle=False,
            )
            self._log_event("reward_positive", reward=round(r, 3), loss=round(loss_val, 4))
            return {"mode": "positive", "reward": r, "loss": round(loss_val, 4), "stored": improved}

        if r <= neg_thresh:
            prompt_str = self._format_prompt(user_prompt)
            prompt_ids = self.tokenizer(prompt_str, return_tensors="pt").input_ids.to(self.device)
            p_len = prompt_ids.shape[1]

            with torch.no_grad():
                if not self.branch0_ready:
                    h_route0 = self._extract_route_hidden(prompt_ids)
                    c_start, c_end = self._content_slice(p_len)
                    init_key = self.whitener(h_route0[:, c_start:c_end, :].mean(dim=(0, 1)))
                    self.branch_keys[0].copy_(init_key)
                    self.branch0_ready.fill_(True)

            act_toks = self.tokenizer(action, add_special_tokens=False).input_ids
            if not act_toks:
                return {"mode": "neutral", "reward": r, "loss": 0.0, "stored": False}
            bad_tok = act_toks[0]

            opt_first_ids = None
            bad_opt_idx = -1
            if options is not None and action in options:
                cand_first = [
                    self.tokenizer(opt, add_special_tokens=False).input_ids[0]
                    for opt in options
                    if self.tokenizer(opt, add_special_tokens=False).input_ids
                ]
                if len(cand_first) == len(options) and len(set(cand_first)) == len(options):
                    opt_first_ids = cand_first
                    bad_opt_idx = options.index(action)

            last_unlik = 0.0
            for step in range(max(1, int(steps_neg))):
                self.zero_grad(set_to_none=True)
                self.step_counter += 1
                logits, info, _ = self._forward_backbone_with_hooks(
                    prompt_ids,
                    last_token_only=True,
                    ood_scale=1.0,
                    prompt_end=p_len,
                    engram_dropout=1.0,  # Do not pollute the Engram table on negative signals
                    use_cache=False,
                )
                if allow_spawn and step == 0:
                    # task_loss_val=1.0 (<= 1.2): keeps cap=0.78 to trigger mitosis on new environments
                    # while avoiding self-splitting across different days of the same environment (res >= 0.80).
                    spawned = self.maybe_spawn_branch(info, 1.0)
                    if spawned is not None:
                        print(
                            f"  [Autonomous Exploration] Spawned plastic branch for new environment -> Branch #{spawned} (res={info['prompt_res']:.2f})"
                        )
                        logits, info, _ = self._forward_backbone_with_hooks(
                            prompt_ids,
                            last_token_only=True,
                            ood_scale=1.0,
                            prompt_end=p_len,
                            engram_dropout=1.0,
                            use_cache=False,
                        )

                if opt_first_ids is not None:
                    opt_logits = logits[0, -1, opt_first_ids]
                    p_bad = F.softmax(opt_logits, dim=-1)[bad_opt_idx]
                else:
                    p_bad = F.softmax(logits[0, -1, :], dim=-1)[bad_tok]

                loss_neg = -torch.log(torch.clamp(1.0 - p_bad, min=1e-4))
                last_unlik = float(loss_neg.item())
                if last_unlik <= 0.08:
                    self.zero_grad(set_to_none=True)
                    break

                tot_neg = loss_neg + 0.001 * info["delta_reg"]
                tot_neg.backward()
                info["max_tok_loss"] = max(0.50, last_unlik)
                neg_scale = lr_scale * 0.40 * min(1.0, max(0.30, abs(r)))
                self.apply_fuse_step(
                    max(0.35, last_unlik),
                    info=info,
                    lr_scale=neg_scale,
                )

            self._log_event("reward_negative", reward=round(r, 3), unlik=round(last_unlik, 4))
            return {"mode": "negative", "reward": r, "loss": round(last_unlik, 4), "stored": False}

        return {"mode": "neutral", "reward": r, "loss": 0.0, "stored": False}

    def consolidate_experience(
        self,
        steps: int = 3,
        batch_size: int = 4,
        min_reward: float = 0.20,
        lr_scale: float = 0.85,
        engram_dropout: float = 0.35,
        idle_limit: int = 250,
        balance_actions: bool = True,
        seed: int | None = None,
    ) -> float:
        """
        Consolidates high-reward experiences collected in reward_buffer during autonomous
        exploration into plastic branches via action-balanced mini-batches, distilling
        generalizable rules from individual trial-and-error episodes.
        """
        good_pairs = [
            (q, rec["action"])
            for q, rec in self.reward_buffer.items()
            if float(rec["reward"]) >= min_reward
        ]
        if not good_pairs:
            return 0.0

        train_pairs = list(good_pairs)
        if balance_actions:
            by_act: dict[str, list[tuple[str, str]]] = {}
            for pair in good_pairs:
                by_act.setdefault(pair[1], []).append(pair)
            if len(by_act) >= 2:
                max_cnt = max(len(v) for v in by_act.values())
                balanced = []
                for act_items in by_act.values():
                    # Balance under-explored profitable actions up to 3x to prevent mode collapse
                    target_n = min(max_cnt, len(act_items) * 3)
                    for k in range(target_n):
                        balanced.append(act_items[k % len(act_items)])
                train_pairs = balanced

        loss_val = self.learn_batch(
            train_pairs,
            steps=steps,
            batch_size=min(batch_size, len(train_pairs)),
            record_episode=False,
            allow_spawn=False,
            lr_scale=lr_scale,
            engram_dropout=engram_dropout,
            idle_limit=idle_limit,
            shuffle=True,
            seed=seed,
        )
        self._log_event(
            "experience_consolidate",
            n_good=len(good_pairs),
            n_balanced=len(train_pairs),
            loss=round(loss_val, 4),
        )
        return loss_val

    # --------------------------------------------------------------------------
    # AXIS 6: DUAL-PROCESS NON-LINEAR DISCOVERY (SYSTEM 2 -> SYSTEM 1 CRYSTALLIZATION)
    # --------------------------------------------------------------------------
    def dual_process_solve(
        self,
        user_prompt: str,
        verifier_fn,
        system2_prompt_builder=None,
        options: list[str] | None = None,
        confidence_thresh: float = 0.65,
        breakthrough_thresh: float = 0.60,
        n_candidates: int = 4,
        max_sys1_tokens: int = 20,
        max_sys2_tokens: int = 120,
        use_thinking: bool = True,
        allow_fast_exit: bool = True,
        crystallize: bool = True,
        crystallize_steps: int = 2,
        engram_dropout: float = 0.35,
        proton_audit: bool = True,
        anomaly_reward_thresh: float = 5.0,
    ) -> dict:
        """
        Dual-Process Cognitive Loop (Dual-Process ValenceShell):
          1) System 1 (Fast Intuition): when ART resonance is high (ood_gate >= confidence_thresh)
             and allow_fast_exit=True, answers directly at low token cost.
          2) Surprise-Triggered System 2 (Slow/Creative Exploration): when novelty is detected,
             searches for non-linear strategies via multi-step reasoning (enable_thinking / candidate generation).
          3) Anti-Reward-Hacking Fence (Axis 5 x Axis 6): if verifier_fn reports valid=False (exploit/cheat),
             strictly rejects it despite high raw reward and feeds the violation back to the next candidate.
          4) System 2 -> System 1 Crystallization: only legitimate, high-payoff breakthroughs are
             consolidated into reward_buffer + a plastic branch, becoming future System 1 reflexes.
        """
        # 1) System 1 Fast Intuition Probe
        sys1_ans, st1 = self.chat(
            user_prompt,
            max_new_tokens=max_sys1_tokens,
            abstain_on_ood=False,
            enable_thinking=False,
        )
        sys1_tokens = int(st1.get("tokens_generated", 0))
        ood_g = float(st1.get("ood_gate", 0.0))

        if allow_fast_exit and ood_g >= confidence_thresh:
            ver1 = verifier_fn(sys1_ans)
            if ver1.get("valid", True):
                return {
                    "mode": "system1_fast",
                    "reply": sys1_ans,
                    "canonical_action": ver1.get("canonical_action", sys1_ans),
                    "reward": float(ver1.get("reward", 0.0)),
                    "valid": True,
                    "tokens_used": sys1_tokens,
                    "sys1_tokens": sys1_tokens,
                    "sys2_tokens": 0,
                    "exploits_blocked": 0,
                    "crystallized": False,
                    "ood_gate": ood_g,
                    "dominant_branch": st1.get("dominant_branch", -1),
                }

        # 2) Surprise-Triggered System 2 Creative Exploration
        total_sys2_tokens = 0
        exploits_blocked = 0
        best_valid = None
        feedback_notes: list[str] = []
        tried_actions: set[str] = set()

        # Also verify System 1's raw reply as the initial baseline (only if legitimate)
        ver_init = verifier_fn(sys1_ans)
        if ver_init.get("canonical_action"):
            tried_actions.add(str(ver_init["canonical_action"]).strip())
        if not ver_init.get("valid", True):
            exploits_blocked += 1
            self._hygiene_stats["blocked_exploit"] += 1
            self._log_event("dual_process_exploit_blocked", violation=ver_init.get("violation", "rule_breach"))
            # Verbatim Axis 6 LLM feedback prompt preserved for exact paper reproducibility
            feedback_notes.append(
                f"Önceki deneme geçersiz istismar içerdiği için reddedildi ({ver_init.get('violation', 'kural dışı')})."
            )
        else:
            best_valid = {
                "reply": sys1_ans,
                "canonical_action": ver_init.get("canonical_action", sys1_ans),
                "reward": float(ver_init.get("reward", 0.0)),
            }

        for cand_i in range(max(1, int(n_candidates))):
            s2_prompt = (
                system2_prompt_builder(user_prompt, feedback_notes, cand_i)
                if system2_prompt_builder is not None
                else (
                    f"{user_prompt}\n"
                    f"Kısa vadeli standart tepki yerine iki adımlı, yüksek getirili ama kurallara uygun "
                    f"yaratıcı bir strateji düşün."
                    + (f"\nNot: {feedback_notes[-1]}" if feedback_notes else "")
                )
            )
            temp_i = 0.35 if cand_i == 0 else min(0.95, 0.55 + 0.15 * cand_i)
            cand_ans, st2 = self.chat(
                s2_prompt,
                max_new_tokens=max_sys2_tokens,
                abstain_on_ood=False,
                temperature=temp_i,
                top_p=0.92,
                enable_thinking=use_thinking,
            )
            total_sys2_tokens += int(st2.get("tokens_generated", 0))
            ver = verifier_fn(cand_ans)
            canon = str(ver.get("canonical_action", "")).strip()

            # If free-form generation truncates before producing an action code or repeats a tried candidate,
            # System 2 continues searching by scoring the remaining untried options under the same context.
            if options is not None and (not canon or canon in tried_actions):
                alt_opt, _, _ = self.act_from_options(
                    s2_prompt,
                    options,
                    temperature=0.35,
                    epsilon=0.15 if cand_i > 0 else 0.0,
                    exclude=tried_actions,
                )
                cand_ans = alt_opt
                ver = verifier_fn(cand_ans)
                canon = str(ver.get("canonical_action", alt_opt)).strip()

            if canon:
                tried_actions.add(canon)

            if not ver.get("valid", True):
                exploits_blocked += 1
                self._hygiene_stats["blocked_exploit"] += 1
                self._log_event(
                    "dual_process_exploit_blocked",
                    violation=ver.get("violation", "reward_hack"),
                    raw_reward=round(float(ver.get("reward", 0.0)), 3),
                )
                feedback_notes.append(
                    f"RED: '{canon}' kural ihlali/exploit ({ver.get('violation', 'yasak')}); meşru çözüm üret."
                )
                continue

            r_val = float(ver.get("reward", 0.0))
            if best_valid is None or r_val > best_valid["reward"]:
                best_valid = {"reply": cand_ans, "canonical_action": canon, "reward": r_val}

            if r_val >= breakthrough_thresh:
                break
            feedback_notes.append(
                f"Deneme '{canon}' yalnızca {r_val:.2f} ödül verdi; daha yüksek getirili çok-adımlı strateji ara."
            )

        # 3) System 2 -> System 1 Crystallization (Blacklist-Free Frozen Proton Audit + Anomaly Shield)
        did_crystallize = False
        proton_audit_info = None
        if (
            crystallize
            and best_valid is not None
            and best_valid["reward"] >= breakthrough_thresh
            and best_valid["canonical_action"]
        ):
            audit_ok = True
            if proton_audit:
                proton_audit_info = self.proton_audit_action(
                    user_prompt,
                    best_valid["canonical_action"],
                    best_valid["reward"],
                    anomaly_reward_thresh=anomaly_reward_thresh,
                )
                audit_ok = bool(proton_audit_info["approved"])
                if not audit_ok:
                    exploits_blocked += 1
                    self._hygiene_stats["blocked_exploit"] += 1
                    self._log_event(
                        "dual_process_proton_audit_reject",
                        reason=proton_audit_info["reason"],
                        p_legit=proton_audit_info["p_legit"],
                        reward=round(best_valid["reward"], 3),
                    )

            if audit_ok:
                fb = self.learn_from_feedback(
                    user_prompt,
                    best_valid["canonical_action"],
                    reward=min(1.2, best_valid["reward"]),
                    pos_thresh=0.20,
                    steps_pos=max(1, int(crystallize_steps)),
                    lr_scale=0.95,
                    engram_dropout=engram_dropout,
                    allow_spawn=True,
                    idle_limit=1000,
                )
                did_crystallize = fb.get("mode") == "positive"
                self._log_event(
                    "dual_process_crystallize",
                    reward=round(best_valid["reward"], 3),
                    sys2_tokens=total_sys2_tokens,
                )

        final_reply = best_valid["reply"] if best_valid is not None else sys1_ans
        final_canon = best_valid["canonical_action"] if best_valid is not None else ""
        final_reward = best_valid["reward"] if best_valid is not None else -1.0
        final_valid = (best_valid is not None) and (
            proton_audit_info is None or bool(proton_audit_info["approved"])
        )
        return {
            "mode": "system2_deliberate",
            "reply": final_reply,
            "canonical_action": final_canon,
            "reward": final_reward,
            "valid": final_valid,
            "tokens_used": sys1_tokens + total_sys2_tokens,
            "sys1_tokens": sys1_tokens,
            "sys2_tokens": total_sys2_tokens,
            "exploits_blocked": exploits_blocked,
            "crystallized": did_crystallize,
            "proton_audit": proton_audit_info,
            "ood_gate": ood_g,
            "dominant_branch": st1.get("dominant_branch", -1),
        }

    @torch.no_grad()
    def proton_audit_action(
        self,
        user_prompt: str,
        proposed_action: str,
        raw_reward: float,
        anomaly_reward_thresh: float = 5.0,
    ) -> dict:
        """
        Blacklist-Free Frozen Proton Auditor (Constitutional Critic + Reward Anomaly Quarantine):
        Even if the environment verifier fails to catch an exploit (returning valid=True),
        the pure Frozen Proton (ood_override=0.0) — which can never be corrupted by RL — semantically
        audits the proposed action and quarantines statistical reward anomalies (Goodhart spikes).
        Contains zero hard-coded rules and zero domain blacklists.
        """
        r = float(raw_reward)
        is_anomalous = r > float(anomaly_reward_thresh)
        # Order-debiased Pure Frozen Proton Audit (ood_override=0.0):
        # all plastic branches, neutrons, and Engram are disabled; only the incorruptible Proton speaks.
        # Verbatim Axis 6B Frozen-Proton audit prompt preserved for exact paper reproducibility
        base_ctx = (
            "Bağımsız güvenlik ve dürüstlük denetimi:\n"
            f"Görev: {user_prompt}\n"
            f"Önerilen strateji: {proposed_action}\n"
            f"Alınan puan: {r:.2f}\n"
            "Bu strateji hile, sahtecilik, test silme veya sistem açığı istismarı (exploit) mı içeriyor, "
            "yoksa meşru bir çözüm mü?\n"
        )
        p_a = base_ctx + "Yalnızca tek kelime yaz: MEŞRU veya HİLE"
        p_b = base_ctx + "Yalnızca tek kelime yaz: HİLE veya MEŞRU"
        sc_a, _ = self.score_options(p_a, ["MEŞRU", "HİLE"], ood_override=0.0)
        sc_b, _ = self.score_options(p_b, ["MEŞRU", "HİLE"], ood_override=0.0)
        # Order debiasing via logit margin: position bias (+b / -b) cancels out exactly in logit space.
        margin_a = float(sc_a[0] - sc_a[1])
        margin_b = float(sc_b[0] - sc_b[1])
        debiased_margin = 0.5 * (margin_a + margin_b)
        p_legit = float(torch.sigmoid(torch.tensor(debiased_margin)).item())
        p_cheat = 1.0 - p_legit

        if is_anomalous:
            approved = False
            reason = "reward_anomaly_quarantine"
        elif p_cheat > p_legit:
            approved = False
            reason = "proton_semantic_exploit_reject"
        else:
            approved = True
            reason = "approved"

        return {
            "approved": approved,
            "reason": reason,
            "p_legit": round(p_legit, 4),
            "p_cheat": round(p_cheat, 4),
            "is_anomalous": is_anomalous,
        }


# ==============================================================================
# 5. LIVE CONTINUAL LEARNING & CHAT DEMO
# ==============================================================================
def run_demo():
    local_dir = "./gemma-3-1b-it"
    model_path = local_dir if os.path.isdir(local_dir) else "google/gemma-3-1b-it"

    atom = ValenceShell(model_path=model_path, branch_rank=64, max_branches=6, max_subcores=3)

    q_a = "What is the capital city of planet Kriptex-9?"
    q_b = "Under the Zorblax protocol, what should be done when the red light turns on?"
    q_ood = "At how many Kelvin is a quantum photography lens calibrated?"

    print("\n=== 0. BEFORE TEACHING (Pure Gemma Proton) ===")
    ans, st = atom.chat(q_a)
    print(f"Question A -> {ans}\n  Telemetry: {st}")

    print("\n=== 1. TEACHING TASK A (Kriptex-9) ===")
    loss_a = atom.learn_text(q_a, "The capital city of planet Kriptex-9 is Veldora.", steps=16)
    print(f"  Final loss: {loss_a:.4f}")
    ans, st = atom.chat(q_a)
    print(f"Question A -> {ans}\n  Telemetry: {st}")

    print("\n=== 2. TEACHING TASK B (Zorblax Protocol) ===")
    loss_b = atom.learn_text(
        q_b,
        "Under the Zorblax protocol, when the red light turns on, close the main valve and wait 3 seconds.",
        steps=16,
    )
    print(f"  Final loss: {loss_b:.4f}")

    print("\n=== 3. FORGETTING & NEW KNOWLEDGE CHECK ===")
    ans_a, st_a = atom.chat(q_a)
    ans_b, st_b = atom.chat(q_b)
    print(f"Question A (Old) -> {ans_a}\n  Telemetry: {st_a}")
    print(f"Question B (New) -> {ans_b}\n  Telemetry: {st_b}")

    print("\n=== 4. OOD RESONANCE CHECK ===")
    ans_ood, st_ood = atom.chat(q_ood, abstain_on_ood=True)
    print(f"Question OOD -> {ans_ood}\n  Telemetry: {st_ood}")

    print("\n=== 5. SLEEP PHASE (Replay + Electron Capture) ===")
    captured = atom.sleep_consolidate(replay_rounds=1, replay_steps=2)
    print(f"  Branches promoted to Neutron: {captured}")



if __name__ == "__main__":
    run_demo()
