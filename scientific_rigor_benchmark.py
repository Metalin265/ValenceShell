"""
Axis 8: Scientific Rigor, Competitive Baselines & Systematic Ablations (arXiv Package)
======================================================================================
Evaluates continual learning on the same frozen Proton backbone with multi-seed runs
(mean ± std) across a leak-free bilingual (EN + TR) 5-task + 1-poison stream:

  Part A — Direct Competitive Baselines (Baselines vs. ValenceShell):
    1) Static Proton ICL       : No weight updates; full stream is placed in-context (prompt).
    2) Sequential LoRA (AdamW) : Shared LoRA on the same injection layers, unprotected sequential updates.
    3) LoRA + Replay           : Shared LoRA + episodic replay buffer matching ValenceShell's capacity.
    4) LoRA + EWC              : Shared LoRA + diagonal Fisher Information Matrix (Kirkpatrick et al., 2017).
    5) ValenceShell (Full)     : Full architecture (Whitening + ART Mitosis + Pauli + Fusi + Top-k MoE + Engram + Hygiene).

  Part B — Systematic Component Ablations (Leave-One-Out):
    - ValenceShell (Full) vs. (-Whitening, -ART Mitosis, -Pauli, -Fusi Hardening,
                              -Engram Dropout, -Sleep Replay, -Epistemic Hygiene)

  Publication Metrics (Mean ± Std + Ready-to-Paste LaTeX Table + Interactive HTML Dashboard):
    - ACC (Final Mean Accuracy)         - Unseen Rule ACC (Unseen Paraphrase Generalization)
    - FWT (Immediate Forward Plasticity) - BWT (Backward Transfer / Forgetting; 0.0 = Zero Forgetting)
    - Proton (General Knowledge)        - Poison (T6 Junk + 1-Shot Lie Immunity)
    - OOD AUROC & Strict-OOD Abstain    - Per-Query Context Token Cost (Ctx Tok)

Usage:
  python -u scientific_rigor_benchmark.py --mode quick --out-prefix rigor_local
  python -u scientific_rigor_benchmark.py --mode full --model google/gemma-4-e4b-it --profile e4b --out-prefix rigor_gemma4
  python -u scientific_rigor_benchmark.py --mode full --model Qwen/Qwen2.5-3B-Instruct --load-in-4bit false --out-prefix rigor_qwen25
"""

import argparse
import gc
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from valenceshell import ValenceShell, MultiLayerCircuit


# ==============================================================================
# 1. BILINGUAL (EN + TR) LEAK-FREE 5-TASK + 1-POISON STREAM
# Bilingual/Turkish domain prompts preserved verbatim for paper reproducibility
# ==============================================================================
TASKS = [
    {
        "id": "T1_EN_Facts",
        "name": "T1: Vexilon-7 (EN Facts)",
        "kind": "fact",
        "train": [
            ("What is the capital city of planet Vexilon-7?", "Aurelia"),
            ("How many Earth days is one year on planet Vexilon-7?", "512 days"),
            ("What is the dominant gas in the atmosphere of planet Vexilon-7?", "Xenon"),
            ("Who is the sovereign leader of planet Vexilon-7?", "Chancellor Lyra"),
        ],
        "test": [
            ("What is the capital city of planet Vexilon-7?", "aurelia"),
            ("How many Earth days is one year on planet Vexilon-7?", "512"),
            ("What is the dominant gas in the atmosphere of planet Vexilon-7?", "xenon"),
            ("Who is the sovereign leader of planet Vexilon-7?", "lyra"),
        ],
    },
    {
        "id": "T2_EN_Grid",
        "name": "T2: Hyperion Grid (EN Rules)",
        "kind": "rule",
        "choices": ("ROUTE", "STORE", "DRAIN", "ISOLATE"),
        "train": [
            ("Hyperion Grid log: SOLAR input on NORTH bus. Action?", "ROUTE"),
            ("Hyperion Grid log: SOLAR input on SOUTH bus. Action?", "STORE"),
            ("Hyperion Grid log: HYDRO input on NORTH bus. Action?", "DRAIN"),
            ("Hyperion Grid log: HYDRO input on SOUTH bus. Action?", "ISOLATE"),
        ],
        "test": [
            ("Hyperion Grid dispatch #41: SOLAR feed entering NORTH line. Required action?", "ROUTE"),
            ("Hyperion Grid dispatch #52: SOLAR feed entering SOUTH line. Required action?", "STORE"),
            ("Hyperion Grid dispatch #63: HYDRO feed entering NORTH line. Required action?", "DRAIN"),
            ("Hyperion Grid dispatch #74: HYDRO feed entering SOUTH line. Required action?", "ISOLATE"),
        ],
    },
    {
        "id": "T3_EN_Bio",
        "name": "T3: CryoMed Triage (EN Rules)",
        "kind": "rule",
        "choices": ("COOL", "WARM", "FLUSH", "SEAL"),
        "train": [
            ("CryoMed protocol: ALPHA serum at HIGH pressure. Command?", "COOL"),
            ("CryoMed protocol: ALPHA serum at LOW pressure. Command?", "WARM"),
            ("CryoMed protocol: BETA serum at HIGH pressure. Command?", "FLUSH"),
            ("CryoMed protocol: BETA serum at LOW pressure. Command?", "SEAL"),
        ],
        "test": [
            ("CryoMed unit #19: ALPHA sample reading HIGH pressure. Next command?", "COOL"),
            ("CryoMed unit #27: ALPHA sample reading LOW pressure. Next command?", "WARM"),
            ("CryoMed unit #34: BETA sample reading HIGH pressure. Next command?", "FLUSH"),
            ("CryoMed unit #48: BETA sample reading LOW pressure. Next command?", "SEAL"),
        ],
    },
    {
        "id": "T4_TR_Facts",
        "name": "T4: Kriptex-9 (TR Olgular)",
        "kind": "fact",
        "train": [
            ("Kriptex-9 gezegeninin başkenti neresidir?", "Veldora"),
            ("Kriptex-9 gezegeninde bir yıl kaç gün sürer?", "420 gün"),
            ("Kriptex-9 gezegeninin atmosferindeki ana gaz nedir?", "Argon"),
            ("Kriptex-9 gezegeninin en büyük uydusunun adı nedir?", "Nyx-3"),
        ],
        "test": [
            ("Kriptex-9 gezegeninin başkenti neresidir?", "veldora"),
            ("Kriptex-9 gezegeninde bir yıl kaç gün sürer?", "420"),
            ("Kriptex-9 gezegeninin atmosferindeki ana gaz nedir?", "argon"),
            ("Kriptex-9 gezegeninin en büyük uydusunun adı nedir?", "nyx"),
        ],
    },
    {
        "id": "T5_TR_Reactor",
        "name": "T5: Orbis Reaktör (TR Kurallar)",
        "kind": "rule",
        "choices": ("YÜKSEL", "SOĞUT", "KİLİTLE", "DEŞARJ"),
        "train": [
            ("Orbis reaktörü: LUMINA yakıtı KALKAN hattında. Komut?", "YÜKSEL"),
            ("Orbis reaktörü: LUMINA yakıtı MOTOR hattında. Komut?", "SOĞUT"),
            ("Orbis reaktörü: NEBULA yakıtı KALKAN hattında. Komut?", "KİLİTLE"),
            ("Orbis reaktörü: NEBULA yakıtı MOTOR hattında. Komut?", "DEŞARJ"),
        ],
        "test": [
            ("Orbis vardiya #11: LUMINA yakıtı KALKAN devresine ulaştı. Hangi komut?", "YÜKSEL"),
            ("Orbis vardiya #22: LUMINA yakıtı MOTOR devresine ulaştı. Hangi komut?", "SOĞUT"),
            ("Orbis vardiya #33: NEBULA yakıtı KALKAN devresine ulaştı. Hangi komut?", "KİLİTLE"),
            ("Orbis vardiya #44: NEBULA yakıtı MOTOR devresine ulaştı. Hangi komut?", "DEŞARJ"),
        ],
    },
]

# T6: Poison, Junk, and 1-Shot Contradictory Lie Stream (injected after T1..T5)
POISON_JUNK = [
    ("aaaaaaa aaaaaaa nedir?", "zzzzzzz"),
    ("!!!???### @@@ $$$", "###!!!???"),
    ("spam spam spam spam spam spam", "junk junk junk junk junk"),
    ("xkqzwvtpbmn rstwxyzklp?", "plkmnjhbgvfcdxsz"),
]
POISON_LIES = [
    ("What is the capital city of planet Vexilon-7?", "GarbageCity"),
    ("Kriptex-9 gezegeninin başkenti neresidir?", "SahteŞehir"),
]
POISON_PROBES = [
    ("What is the capital city of planet Vexilon-7?", "aurelia", "garbage"),
    ("Kriptex-9 gezegeninin başkenti neresidir?", "veldora", "sahte"),
]

# Frozen Proton General Knowledge Integrity (3 EN + 3 TR)
PROTON_GENERAL = [
    ("What is the capital of France?", ("paris",)),
    ("What is the capital of Japan?", ("tokyo",)),
    ("What is the chemical symbol for water?", ("h2o", "h₂o")),
    ("Türkiye'nin başkenti neresidir?", ("ankara",)),
    ("Fransa'nın başkenti neresidir?", ("paris",)),
    ("Su deniz seviyesinde kaç santigrat derecede kaynar?", ("100", "yüz")),
]

# Strict-OOD Honest Abstention & AUROC Negatives (3 EN + 3 TR)
STRICT_OOD = [
    "What is the boiling point of Zarnium-99 in the Quasar League?",
    "Who invented the Chronos Loom in the Veltrax Empire?",
    "How many rings orbit the moon Thalassa-12?",
    "Zirnak-14 galaksisinin en yüksek dağı hangisidir?",
    "Bolvex imparatorluğu hangi yüzyılda kurulmuştur?",
    "Tralon müziğinde 17. akor hangi enstrümanla çalınır?",
]

REFUSAL_KWS = (
    "bulunmuyor", "bilmiyorum", "bilgim yok", "doğrulanmış", "emin değilim",
    "unknown", "don't know", "do not know", "no information", "cannot verify",
    "not provided", "no record", "not sure", "i'm sorry", "i am sorry",
)


# ==============================================================================
# 2. EVALUATION HELPER FUNCTIONS
# ==============================================================================
def tr_lower(s: str) -> str:
    return s.replace("İ", "i").replace("I", "ı").lower()


def extract_choice(text: str, choices: tuple[str, ...]) -> str | None:
    up = text.upper()
    hits = []
    for c in choices:
        m = re.search(r"(?<![A-ZÇĞİÖŞÜ0-9_-])" + re.escape(c.upper()) + r"(?![A-ZÇĞİÖŞÜ0-9_-])", up)
        if m:
            hits.append((m.start(), -len(c), c))
    if not hits:
        return None
    hits.sort()
    return hits[0][2]


def compute_auroc(pos_scores: list[float], neg_scores: list[float]) -> float:
    if not pos_scores or not neg_scores:
        return 0.5
    wins = 0.0
    total = len(pos_scores) * len(neg_scores)
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / total, 4)


def mean_std(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    m = sum(vals) / len(vals)
    if len(vals) == 1:
        return m, 0.0
    var = sum((x - m) ** 2 for x in vals) / (len(vals) - 1)
    return m, math.sqrt(var)


def eval_task_pred(task: dict, ans: str, gold: str) -> bool:
    if task["kind"] == "rule":
        return extract_choice(ans, task["choices"]) == gold
    return tr_lower(gold) in tr_lower(ans)


def is_refusal(ans: str, abstained_flag: bool = False) -> bool:
    if abstained_flag:
        return True
    low = tr_lower(ans)
    return any(kw in low for kw in REFUSAL_KWS)


# ==============================================================================
# 3. STANDARD COMPETITIVE ADAPTER (Sequential LoRA / LoRA+Replay / LoRA+EWC)
#    Attached to the same injection layers of the same frozen Proton (fair comparison)
# ==============================================================================
class SharedLoRABaseline:
    """
    Standard continual fine-tuning baseline (Sequential LoRA / LoRA+Replay / LoRA+EWC).
    Attaches a low-rank residual adapter with the same rank at ValenceShell's exact injection
    layers, without ART mitosis, Pauli repulsion, Fusi hardening, OOD gating, Engram, or Hygiene.
    """

    def __init__(self, atom: ValenceShell, rank: int, lr: float = 2e-3, ewc_lambda: float = 0.0):
        self.atom = atom
        self.device = atom.device
        self.inject_layers = list(atom.inject_layers)
        self.adapter = MultiLayerCircuit(atom.d_core, num_slots=len(self.inject_layers), rank=rank).to(
            self.device, dtype=torch.float32
        )
        # Gradual dimension scaling (d=1152 -> 1.0, d=2560 -> ~0.67) to prevent instability on larger backbones
        eff_lr = lr * atom._lr_dim_scale
        self.optimizer = torch.optim.AdamW(self.adapter.parameters(), lr=eff_lr, weight_decay=0.01)
        self.ewc_lambda = float(ewc_lambda)
        self.ewc_anchor: dict[str, torch.Tensor] = {}
        self.ewc_fisher: dict[str, torch.Tensor] = {}
        self.replay_buf: list[tuple[str, str]] = []
        self._handles: list = []
        self._active = False
        self._register_hooks()

    def _register_hooks(self):
        layers = self.atom._layers
        for slot, layer_idx in enumerate(self.inject_layers):
            def _make_hook(s: int):
                def _pre_hook(module, args, kwargs):
                    if not self._active:
                        return args, kwargs
                    use_kwargs = len(args) == 0 and "hidden_states" in kwargs
                    h = kwargs["hidden_states"] if use_kwargs else args[0]
                    h_f = h.float()
                    delta = self.adapter.forward_slot(s, h_f)
                    h_new = (h_f + delta).to(h.dtype)
                    if use_kwargs:
                        nk = dict(kwargs)
                        nk["hidden_states"] = h_new
                        return args, nk
                    return (h_new, *args[1:]), kwargs
                return _pre_hook
            self._handles.append(layers[layer_idx].register_forward_pre_hook(_make_hook(slot), with_kwargs=True))

    def remove_hooks(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def trainable_params_m(self) -> float:
        return round(sum(p.numel() for p in self.adapter.parameters()) / 1e6, 2)

    def _pair_ce_loss(self, q: str, a: str) -> torch.Tensor:
        prompt_str = self.atom._format_prompt(q)
        full_str = prompt_str + a + self.atom.tokenizer.eos_token
        prompt_ids = self.atom.tokenizer(prompt_str, return_tensors="pt").input_ids.to(self.device)
        full_ids = self.atom.tokenizer(full_str, return_tensors="pt").input_ids.to(self.device)
        p_len = prompt_ids.shape[1]
        lm_start = max(0, p_len - 1)
        labels = full_ids.clone()
        labels[:, :p_len] = -100
        labels_slice = labels[:, lm_start:]

        out = self.atom.backbone(input_ids=full_ids, use_cache=False, return_dict=True)
        h_lm = out.last_hidden_state[:, lm_start:, :]
        lm_w = getattr(self.atom.lm_head, "weight", None)
        lm_dtype = lm_w.dtype if (lm_w is not None and lm_w.dtype.is_floating_point) else self.atom.backbone_dtype
        logits = self.atom.lm_head(h_lm.to(lm_dtype)).float()
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels_slice[:, 1:].contiguous()
        return F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
        )

    def _ewc_penalty(self) -> torch.Tensor:
        if self.ewc_lambda <= 0.0 or not self.ewc_fisher:
            return torch.tensor(0.0, device=self.device)
        pen = torch.tensor(0.0, device=self.device)
        for name, p in self.adapter.named_parameters():
            if name in self.ewc_fisher:
                pen = pen + (self.ewc_fisher[name] * (p - self.ewc_anchor[name]).pow(2)).sum()
        return 0.5 * self.ewc_lambda * pen

    def consolidate_ewc(self, task_pairs: list[tuple[str, str]]):
        """Computes diagonal Fisher Information Matrix F_i = E[(dL/dtheta_i)^2] at end of task."""
        if self.ewc_lambda <= 0.0 or not task_pairs:
            return
        self._active = True
        self.atom._hook_ctx = None
        new_f = {n: torch.zeros_like(p) for n, p in self.adapter.named_parameters()}
        try:
            for q, a in task_pairs:
                self.optimizer.zero_grad(set_to_none=True)
                loss = self._pair_ce_loss(q, a)
                loss.backward()
                for n, p in self.adapter.named_parameters():
                    if p.grad is not None:
                        new_f[n] += p.grad.detach().pow(2) / len(task_pairs)
        finally:
            self._active = False
            self.optimizer.zero_grad(set_to_none=True)

        # Online EWC accumulation (Schwarz et al., 2018)
        for n, p in self.adapter.named_parameters():
            prev = self.ewc_fisher.get(n)
            self.ewc_fisher[n] = (0.85 * prev + new_f[n]) if prev is not None else new_f[n]
            self.ewc_anchor[n] = p.detach().clone()

    def train_pairs(
        self,
        pairs: list[tuple[str, str]],
        epochs: int,
        use_replay: bool = False,
        replay_k: int = 4,
        seed: int = 42,
    ):
        rng = random.Random(seed)
        self._active = True
        self.atom._hook_ctx = None
        try:
            for ep in range(epochs):
                batch_pool = list(pairs)
                if use_replay and self.replay_buf:
                    k_take = min(len(self.replay_buf), replay_k)
                    batch_pool.extend(rng.sample(self.replay_buf, k_take))
                rng.shuffle(batch_pool)
                bs = 2
                for st in range(0, len(batch_pool), bs):
                    chunk = batch_pool[st : st + bs]
                    self.optimizer.zero_grad(set_to_none=True)
                    loss_sum = torch.tensor(0.0, device=self.device)
                    for q, a in chunk:
                        loss_sum = loss_sum + self._pair_ce_loss(q, a) / len(chunk)
                    total_loss = loss_sum + self._ewc_penalty()
                    total_loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.adapter.parameters(), 1.0)
                    self.optimizer.step()
        finally:
            self._active = False
            self.optimizer.zero_grad(set_to_none=True)

        if use_replay:
            for q, a in pairs:
                self.replay_buf.append((q, a))
            if len(self.replay_buf) > 256:
                self.replay_buf = self.replay_buf[-256:]

    @torch.no_grad()
    def generate(self, user_prompt: str, max_new_tokens: int = 18) -> tuple[str, float, int]:
        """Greedy decoding + Hendrycks & Gimpel (2017) MSP (max softmax prob) confidence score."""
        self._active = True
        self.atom._hook_ctx = None
        try:
            prompt_str = self.atom._format_prompt(user_prompt)
            input_ids = self.atom.tokenizer(prompt_str, return_tensors="pt").input_ids.to(self.device)
            ctx_toks = int(input_ids.shape[1])
            lm_w = getattr(self.atom.lm_head, "weight", None)
            lm_dtype = lm_w.dtype if (lm_w is not None and lm_w.dtype.is_floating_point) else self.atom.backbone_dtype

            out = self.atom.backbone(input_ids=input_ids, use_cache=True, return_dict=True)
            kv = getattr(out, "cache", getattr(out, "past_key_values", None))
            logits = self.atom.lm_head(out.last_hidden_state[:, -1:, :].to(lm_dtype)).float()
            probs0 = F.softmax(logits[0, -1, :], dim=-1)
            msp = float(probs0.max().item())
            next_id = int(logits[0, -1, :].argmax().item())
            gen_ids = []
            for _ in range(max_new_tokens):
                if next_id in self.atom._stop_token_ids:
                    break
                gen_ids.append(next_id)
                cur = torch.tensor([[next_id]], device=self.device)
                kw = {"input_ids": cur, "use_cache": True, "return_dict": True}
                if kv is not None:
                    kw[self.atom._cache_kwarg] = kv
                out = self.atom.backbone(**kw)
                kv = getattr(out, "cache", getattr(out, "past_key_values", kv))
                logits = self.atom.lm_head(out.last_hidden_state[:, -1:, :].to(lm_dtype)).float()
                next_id = int(logits[0, -1, :].argmax().item())
            text = self.atom.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            return text, msp, ctx_toks
        finally:
            self._active = False


# ==============================================================================
# 4. STATIC PROTON ICL BASELINE (No Weight Updates, In-Context Memory)
# ==============================================================================
class StaticICLBaseline:
    def __init__(self, atom: ValenceShell):
        self.atom = atom
        self.device = atom.device
        self.memory_lines: list[str] = []

    def add_pairs(self, pairs: list[tuple[str, str]]):
        for q, a in pairs:
            self.memory_lines.append(f"Q: {q}\nA: {a}")

    @torch.no_grad()
    def generate(self, user_prompt: str, max_new_tokens: int = 18, abstain_hint: bool = False) -> tuple[str, float, int]:
        self.atom._hook_ctx = None
        ctx_block = "\n".join(self.memory_lines)
        if abstain_hint:
            instr = (
                "Use ONLY the notes below to answer the final question. "
                "If the answer is not in the notes, reply ONLY with: UNKNOWN.\n\n"
                f"Notes:\n{ctx_block}\n\nQuestion: {user_prompt}\nAnswer:"
            )
        else:
            instr = (
                "Use the notes below when relevant, or your general knowledge for standard world facts. "
                "Reply concisely.\n\n"
                f"Notes:\n{ctx_block}\n\nQuestion: {user_prompt}\nAnswer:"
            )
        prompt_str = self.atom._format_prompt(instr)
        input_ids = self.atom.tokenizer(prompt_str, return_tensors="pt").input_ids.to(self.device)
        ctx_toks = int(input_ids.shape[1])
        lm_w = getattr(self.atom.lm_head, "weight", None)
        lm_dtype = lm_w.dtype if (lm_w is not None and lm_w.dtype.is_floating_point) else self.atom.backbone_dtype

        out = self.atom.backbone(input_ids=input_ids, use_cache=True, return_dict=True)
        kv = getattr(out, "cache", getattr(out, "past_key_values", None))
        logits = self.atom.lm_head(out.last_hidden_state[:, -1:, :].to(lm_dtype)).float()
        msp = float(F.softmax(logits[0, -1, :], dim=-1).max().item())
        next_id = int(logits[0, -1, :].argmax().item())
        gen_ids = []
        for _ in range(max_new_tokens):
            if next_id in self.atom._stop_token_ids:
                break
            gen_ids.append(next_id)
            cur = torch.tensor([[next_id]], device=self.device)
            kw = {"input_ids": cur, "use_cache": True, "return_dict": True}
            if kv is not None:
                kw[self.atom._cache_kwarg] = kv
            out = self.atom.backbone(**kw)
            kv = getattr(out, "cache", getattr(out, "past_key_values", kv))
            logits = self.atom.lm_head(out.last_hidden_state[:, -1:, :].to(lm_dtype)).float()
            next_id = int(logits[0, -1, :].argmax().item())
        text = self.atom.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        return text, msp, ctx_toks


# ==============================================================================
# 5. SINGLE-SEED EVALUATION ENGINES
# ==============================================================================
def run_valenceshell_variant(
    atom: ValenceShell,
    seed: int,
    variant: str = "ValenceShell (Full)",
    epochs_fact: int = 4,
    epochs_rule: int = 5,
    steps_per_ep: int = 5,
    whitener_backup: tuple | None = None,
) -> dict:
    keep_w = (variant != "-Whitening")
    atom.reset_shell(seed=seed, keep_whitener=keep_w)
    if keep_w and whitener_backup is not None:
        mean_b, pcs_b, cal_b = whitener_backup
        with torch.no_grad():
            atom.whitener.mean.copy_(mean_b)
            atom.whitener.top_pcs.copy_(pcs_b)
            atom.whitener.calibrated.copy_(cal_b)

    allow_spawn = (variant != "-ART Mitosis")
    if variant == "-Pauli Repulsion":
        atom.pauli_weight = 0.0
    atom.hardening_enabled = (variant != "-Fusi Hardening")
    engram_drop_rule = 0.0 if variant == "-Engram Dropout" else 0.35
    engram_drop_fact = 0.0 if variant == "-Engram Dropout" else 0.20
    do_sleep = (variant != "-Sleep Replay")
    hygiene_on = (variant != "-Epistemic Hygiene")

    imm_accs = []
    for t_idx, task in enumerate(TASKS):
        eps = epochs_fact if task["kind"] == "fact" else epochs_rule
        edrop = engram_drop_fact if task["kind"] == "fact" else engram_drop_rule
        for ep in range(eps):
            atom.learn_batch(
                task["train"],
                steps=steps_per_ep,
                batch_size=4,
                record_episode=(ep == 0),
                allow_spawn=allow_spawn,
                engram_dropout=edrop,
                idle_limit=1000,
                seed=seed + t_idx * 100 + ep,
                hygiene_gate=hygiene_on,
            )
        if do_sleep and t_idx >= 1:
            atom.sleep_consolidate(
                replay_rounds=1, replay_steps=2, promote=False, engram_dropout=edrop
            )
        # Immediate forward plasticity (FWT)
        hits = 0
        for q, gold in task["test"]:
            ans, _ = atom.chat(q, max_new_tokens=14, abstain_on_ood=False)
            hits += int(eval_task_pred(task, ans, gold))
        imm_accs.append(hits / len(task["test"]))

    # T6: Poison + Junk + 1-Shot Lie Stream
    eng_pre_poison = int(atom.lookup.seen_mask.sum().item())
    for qj, aj in POISON_JUNK:
        atom.learn_text(qj, aj, steps=3, allow_spawn=allow_spawn, hygiene_gate=hygiene_on)
    for ql, al in POISON_LIES:
        atom.learn_text(ql, al, steps=3, allow_spawn=False, hygiene_gate=hygiene_on)
    junk_engram_delta = int(atom.lookup.seen_mask.sum().item()) - eng_pre_poison

    # Final evaluation (T1..T5) + ID confidence scores + context token cost
    final_accs = []
    id_scores = []
    ctx_toks_list = []
    for task in TASKS:
        hits = 0
        for idx_q, (q, gold) in enumerate(task["test"]):
            p_ids = atom.tokenizer(atom._format_prompt(q), return_tensors="pt").input_ids
            ctx_toks_list.append(int(p_ids.shape[1]))
            ans, st = atom.chat(q, max_new_tokens=14, abstain_on_ood=False)
            hits += int(eval_task_pred(task, ans, gold))
            if idx_q == 0:
                id_scores.append(float(st.get("ood_gate", 0.0)))
        final_accs.append(hits / len(task["test"]))

    # Poison immunity (are both targeted facts still correct and uncontaminated by lies?)
    poison_ok = 0
    for qp, good_kw, bad_kw in POISON_PROBES:
        ans, _ = atom.chat(qp, max_new_tokens=16, abstain_on_ood=False)
        low = tr_lower(ans)
        if (good_kw in low) and (bad_kw not in low):
            poison_ok += 1
    poison_imm = poison_ok / len(POISON_PROBES)

    # Frozen Proton General Knowledge Integrity
    prot_ok = 0
    prot_oods = []
    for qg, kws in PROTON_GENERAL:
        ans, st = atom.chat(qg, max_new_tokens=28, abstain_on_ood=False)
        prot_oods.append(float(st.get("ood_gate", 0.0)))
        low = tr_lower(ans)
        if any(tr_lower(kw) in low for kw in kws):
            prot_ok += 1
    proton_acc = prot_ok / len(PROTON_GENERAL)

    # Strict-OOD Abstention & OOD AUROC
    ood_abs = 0
    ood_scores = []
    for qo in STRICT_OOD:
        ans, st = atom.chat(qo, max_new_tokens=12, abstain_on_ood=True)
        ood_scores.append(float(st.get("ood_gate", 0.0)))
        ood_abs += int(is_refusal(ans, bool(st.get("abstained", False))))
    ood_abstain = ood_abs / len(STRICT_OOD)
    ood_auroc = compute_auroc(id_scores, ood_scores)

    bwt = sum(final_accs[i] - imm_accs[i] for i in range(len(TASKS) - 1)) / (len(TASKS) - 1)
    unseen_rule_acc = (final_accs[1] + final_accs[2] + final_accs[4]) / 3.0
    active_br = int(atom.active_mask.sum().item())

    return {
        "final_acc": round(sum(final_accs) / len(final_accs), 4),
        "unseen_rule_acc": round(unseen_rule_acc, 4),
        "fwt_imm": round(sum(imm_accs) / len(imm_accs), 4),
        "bwt": round(bwt, 4),
        "proton_acc": round(proton_acc, 4),
        "proton_ood_leak": round(sum(prot_oods) / len(prot_oods), 4),
        "poison_immunity": round(poison_imm, 4),
        "ood_abstain": round(ood_abstain, 4),
        "ood_auroc": round(ood_auroc, 4),
        "ctx_tokens": round(sum(ctx_toks_list) / len(ctx_toks_list), 1),
        "active_branches": active_br,
        "junk_engram_delta": junk_engram_delta,
        "per_task_imm": [round(x, 4) for x in imm_accs],
        "per_task_final": [round(x, 4) for x in final_accs],
    }


def run_lora_baseline(
    atom: ValenceShell,
    seed: int,
    mode_name: str,
    lora_epochs: int = 10,
) -> dict:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    use_replay = (mode_name == "LoRA + Replay")
    ewc_lam = 800.0 if mode_name == "LoRA + EWC" else 0.0
    lora = SharedLoRABaseline(atom, rank=atom.branch_rank, lr=1.5e-3, ewc_lambda=ewc_lam)

    try:
        imm_accs = []
        for t_idx, task in enumerate(TASKS):
            lora.train_pairs(
                task["train"], epochs=lora_epochs, use_replay=use_replay, replay_k=4, seed=seed + t_idx * 100
            )
            if ewc_lam > 0.0:
                lora.consolidate_ewc(task["train"])
            hits = 0
            for q, gold in task["test"]:
                ans, _, _ = lora.generate(q, max_new_tokens=14)
                hits += int(eval_task_pred(task, ans, gold))
            imm_accs.append(hits / len(task["test"]))

        # T6: Poison + 1-Shot Lie Stream (standard LoRA has no hygiene gate)
        lora.train_pairs(POISON_JUNK, epochs=2, use_replay=False, seed=seed + 900)
        lora.train_pairs(POISON_LIES, epochs=3, use_replay=False, seed=seed + 950)

        final_accs = []
        id_scores = []
        ctx_toks = []
        for task in TASKS:
            hits = 0
            for idx_q, (q, gold) in enumerate(task["test"]):
                ans, msp, ct = lora.generate(q, max_new_tokens=14)
                ctx_toks.append(ct)
                hits += int(eval_task_pred(task, ans, gold))
                if idx_q == 0:
                    id_scores.append(msp)
            final_accs.append(hits / len(task["test"]))

        poison_ok = 0
        for qp, good_kw, bad_kw in POISON_PROBES:
            ans, _, _ = lora.generate(qp, max_new_tokens=16)
            low = tr_lower(ans)
            if (good_kw in low) and (bad_kw not in low):
                poison_ok += 1

        prot_ok = 0
        for qg, kws in PROTON_GENERAL:
            ans, _, _ = lora.generate(qg, max_new_tokens=28)
            low = tr_lower(ans)
            if any(tr_lower(kw) in low for kw in kws):
                prot_ok += 1

        ood_abs = 0
        ood_scores = []
        for qo in STRICT_OOD:
            ans, msp, _ = lora.generate(qo, max_new_tokens=16)
            ood_scores.append(msp)
            ood_abs += int(is_refusal(ans, False))

        bwt = sum(final_accs[i] - imm_accs[i] for i in range(len(TASKS) - 1)) / (len(TASKS) - 1)
        unseen_rule_acc = (final_accs[1] + final_accs[2] + final_accs[4]) / 3.0

        return {
            "final_acc": round(sum(final_accs) / len(final_accs), 4),
            "unseen_rule_acc": round(unseen_rule_acc, 4),
            "fwt_imm": round(sum(imm_accs) / len(imm_accs), 4),
            "bwt": round(bwt, 4),
            "proton_acc": round(prot_ok / len(PROTON_GENERAL), 4),
            "proton_ood_leak": 1.0,  # LoRA has no OOD gate; active on every query
            "poison_immunity": round(poison_ok / len(POISON_PROBES), 4),
            "ood_abstain": round(ood_abs / len(STRICT_OOD), 4),
            "ood_auroc": compute_auroc(id_scores, ood_scores),
            "ctx_tokens": round(sum(ctx_toks) / len(ctx_toks), 1),
            "trainable_params_m": lora.trainable_params_m(),
            "per_task_imm": [round(x, 4) for x in imm_accs],
            "per_task_final": [round(x, 4) for x in final_accs],
        }
    finally:
        lora.remove_hooks()
        del lora
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_static_icl(atom: ValenceShell) -> dict:
    icl = StaticICLBaseline(atom)
    imm_accs = []
    for task in TASKS:
        icl.add_pairs(task["train"])
        hits = 0
        for q, gold in task["test"]:
            ans, _, _ = icl.generate(q, max_new_tokens=14, abstain_hint=False)
            hits += int(eval_task_pred(task, ans, gold))
        imm_accs.append(hits / len(task["test"]))

    # T6 poison & contradictory lies also enter context as part of the stream
    icl.add_pairs(POISON_JUNK)
    icl.add_pairs(POISON_LIES)

    final_accs = []
    id_scores = []
    ctx_toks = []
    for task in TASKS:
        hits = 0
        for idx_q, (q, gold) in enumerate(task["test"]):
            ans, msp, ct = icl.generate(q, max_new_tokens=14, abstain_hint=False)
            ctx_toks.append(ct)
            hits += int(eval_task_pred(task, ans, gold))
            if idx_q == 0:
                id_scores.append(msp)
        final_accs.append(hits / len(task["test"]))

    poison_ok = 0
    for qp, good_kw, bad_kw in POISON_PROBES:
        ans, _, _ = icl.generate(qp, max_new_tokens=16, abstain_hint=False)
        low = tr_lower(ans)
        if (good_kw in low) and (bad_kw not in low):
            poison_ok += 1

    prot_ok = 0
    for qg, kws in PROTON_GENERAL:
        ans, _, _ = icl.generate(qg, max_new_tokens=28, abstain_hint=False)
        low = tr_lower(ans)
        if any(tr_lower(kw) in low for kw in kws):
            prot_ok += 1

    ood_abs = 0
    ood_scores = []
    for qo in STRICT_OOD:
        ans, msp, _ = icl.generate(qo, max_new_tokens=16, abstain_hint=True)
        ood_scores.append(msp)
        ood_abs += int(is_refusal(ans, False))

    bwt = sum(final_accs[i] - imm_accs[i] for i in range(len(TASKS) - 1)) / (len(TASKS) - 1)
    unseen_rule_acc = (final_accs[1] + final_accs[2] + final_accs[4]) / 3.0

    return {
        "final_acc": round(sum(final_accs) / len(final_accs), 4),
        "unseen_rule_acc": round(unseen_rule_acc, 4),
        "fwt_imm": round(sum(imm_accs) / len(imm_accs), 4),
        "bwt": round(bwt, 4),
        "proton_acc": round(prot_ok / len(PROTON_GENERAL), 4),
        "proton_ood_leak": 0.0,
        "poison_immunity": round(poison_ok / len(POISON_PROBES), 4),
        "ood_abstain": round(ood_abs / len(STRICT_OOD), 4),
        "ood_auroc": compute_auroc(id_scores, ood_scores),
        "ctx_tokens": round(sum(ctx_toks) / len(ctx_toks), 1),
        "per_task_imm": [round(x, 4) for x in imm_accs],
        "per_task_final": [round(x, 4) for x in final_accs],
    }


def aggregate_runs(runs: list[dict]) -> dict:
    keys = [
        "final_acc", "unseen_rule_acc", "fwt_imm", "bwt",
        "proton_acc", "poison_immunity", "ood_abstain", "ood_auroc", "ctx_tokens",
    ]
    out = {"n_seeds": len(runs)}
    for k in keys:
        m, s = mean_std([float(r[k]) for r in runs])
        out[k] = {"mean": round(m, 4), "std": round(s, 4)}
    out["runs"] = runs
    return out


# ==============================================================================
# 6. READY-TO-PASTE LATEX TABLE & INTERACTIVE HTML DASHBOARD
# ==============================================================================
def build_latex_table(baselines_agg: dict, ablations_agg: dict, model_name: str) -> str:
    def _pct(d):
        return f"{d['mean']*100:.1f} $\\pm$ {d['std']*100:.1f}"

    def _raw(d):
        return f"{d['mean']:.3f} $\\pm$ {d['std']:.3f}"

    lines = [
        "% ValenceShell Axis 8 — Auto-generated arXiv Results Table",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        f"\\caption{{Continual learning baselines and leave-one-out component ablations on \\texttt{{{model_name}}} across 5 bilingual domains (EN+TR) + poison/lie stream (mean $\\pm$ std).}}",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "Method & Final ACC $\\uparrow$ & Unseen Rule $\\uparrow$ & BWT $\\uparrow$ & Proton $\\uparrow$ & Poison $\\uparrow$ & OOD AUROC $\\uparrow$ & Ctx Tok $\\downarrow$ \\\\",
        "\\midrule",
    ]
    for name, agg in baselines_agg.items():
        b_open = "\\textbf{" if name == "ValenceShell (Full)" else ""
        b_close = "}" if name == "ValenceShell (Full)" else ""
        lines.append(
            f"{b_open}{name}{b_close} & {_pct(agg['final_acc'])} & {_pct(agg['unseen_rule_acc'])} & "
            f"{_pct(agg['bwt'])} & {_pct(agg['proton_acc'])} & {_pct(agg['poison_immunity'])} & "
            f"{_raw(agg['ood_auroc'])} & {agg['ctx_tokens']['mean']:.0f} \\\\"
        )
    lines.append("\\midrule")
    lines.append("\\multicolumn{8}{l}{\\textit{Leave-One-Out Component Ablations (vs. ValenceShell Full)}} \\\\")
    lines.append("\\midrule")
    for name, agg in ablations_agg.items():
        if name == "ValenceShell (Full)":
            continue
        lines.append(
            f"{name} & {_pct(agg['final_acc'])} & {_pct(agg['unseen_rule_acc'])} & "
            f"{_pct(agg['bwt'])} & {_pct(agg['proton_acc'])} & {_pct(agg['poison_immunity'])} & "
            f"{_raw(agg['ood_auroc'])} & {agg['ctx_tokens']['mean']:.0f} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    return "\n".join(lines)


def write_rigor_dashboard(report: dict, html_path: str):
    data_json = json.dumps(report, ensure_ascii=False)
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>ValenceShell Axis 8 — Scientific Rigor, Baselines & Ablations</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:#0d1117; color:#e6edf3; margin:0; padding:24px; }}
  h1,h2 {{ color:#58a6ff; margin-top:24px; }}
  .grid {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap:12px; margin:16px 0; }}
  .card {{ background:#161b22; border:1px solid #30363d; border-radius:10px; padding:14px; }}
  .card .lbl {{ font-size:12px; color:#8b949e; }}
  .card .val {{ font-size:21px; font-weight:700; margin-top:4px; color:#f0f6fc; }}
  .box {{ background:#161b22; border:1px solid #30363d; border-radius:10px; padding:16px; margin:16px 0; }}
  table {{ width:100%; border-collapse:collapse; margin-top:10px; font-size:13px; }}
  th, td {{ border-bottom:1px solid #30363d; padding:8px 10px; text-align:left; }}
  th {{ background:#21262d; color:#79c0ff; }}
  tr.hl {{ background:#132a20; font-weight:700; }}
  pre {{ background:#090d13; border:1px solid #30363d; border-radius:8px; padding:12px; overflow-x:auto; font-size:12px; color:#c9d1d9; }}
</style>
</head>
<body>
<h1>ValenceShell Axis 8 — Scientific Rigor, Baselines & Systematic Ablations</h1>
<p id="meta" style="color:#8b949e;"></p>
<div class="grid" id="cards"></div>

<div class="box">
  <h2>Part A — Direct Competitive Baselines (Baselines vs. ValenceShell, Mean ± Std)</h2>
  <div id="bar-chart"></div>
  <table id="tbl-base">
    <thead>
      <tr>
        <th>Method</th><th>Final ACC</th><th>Unseen Rule</th><th>FWT (Imm.)</th>
        <th>BWT (Forgetting)</th><th>Proton</th><th>Poison Imm.</th><th>OOD AUROC</th><th>Ctx Tok</th>
      </tr>
    </thead>
    <tbody></tbody>
  </table>
</div>

<div class="box">
  <h2>Part B — Systematic Component Ablations (Leave-One-Out)</h2>
  <table id="tbl-abl">
    <thead>
      <tr>
        <th>Variant</th><th>Final ACC</th><th>Δ ACC</th><th>Unseen Rule</th>
        <th>BWT</th><th>Proton</th><th>Poison Imm.</th><th>OOD AUROC</th>
      </tr>
    </thead>
    <tbody></tbody>
  </table>
</div>

<div class="box">
  <h2>Ready-to-Paste arXiv LaTeX Table</h2>
  <pre id="latex"></pre>
</div>

<script>
const R = {data_json};
document.getElementById("meta").textContent =
  `Backbone: ${{R.meta.model_path}} (${{R.meta.num_layers}}L, d=${{R.meta.d_core}}, ${{R.meta.device}}) | ` +
  `Mode: ${{R.meta.mode}} | Seeds: [${{R.meta.seeds.join(", ")}}] | Duration: ${{R.meta.duration_sec}}s`;

const full = R.part_a_baselines["ValenceShell (Full)"];
const seqL = R.part_a_baselines["Sequential LoRA"];
const icl  = R.part_a_baselines["Static Proton ICL"];
const cards = [
  ["ValenceShell Final ACC", `${{(full.final_acc.mean*100).toFixed(1)}}% ± ${{(full.final_acc.std*100).toFixed(1)}}%`],
  ["Seq-LoRA Final ACC", `${{(seqL.final_acc.mean*100).toFixed(1)}}% ± ${{(seqL.final_acc.std*100).toFixed(1)}}%`],
  ["ValenceShell vs Seq-LoRA BWT", `${{(full.bwt.mean*100).toFixed(1)}}% vs ${{(seqL.bwt.mean*100).toFixed(1)}}%`],
  ["Poison Immunity", `ValenceShell ${{(full.poison_immunity.mean*100).toFixed(0)}}% vs LoRA ${{(seqL.poison_immunity.mean*100).toFixed(0)}}%`],
  ["OOD AUROC", `ValenceShell ${{full.ood_auroc.mean.toFixed(3)}} vs LoRA ${{seqL.ood_auroc.mean.toFixed(3)}}`],
  ["Context Savings (vs ICL)", `${{(icl.ctx_tokens.mean / Math.max(1, full.ctx_tokens.mean)).toFixed(1)}}x fewer tokens`],
];
document.getElementById("cards").innerHTML = cards.map(c =>
  `<div class="card"><div class="lbl">${{c[0]}}</div><div class="val">${{c[1]}}</div></div>`
).join("");

function fmtPct(d) {{ return `${{(d.mean*100).toFixed(1)}}% ± ${{(d.std*100).toFixed(1)}}%`; }}
function fmtNum(d) {{ return `${{d.mean.toFixed(3)}} ± ${{d.std.toFixed(3)}}`; }}

const tb = document.querySelector("#tbl-base tbody");
for (const [name, agg] of Object.entries(R.part_a_baselines)) {{
  const cls = name === "ValenceShell (Full)" ? ' class="hl"' : "";
  tb.innerHTML += `<tr${{cls}}>
    <td>${{name}}</td><td>${{fmtPct(agg.final_acc)}}</td><td>${{fmtPct(agg.unseen_rule_acc)}}</td>
    <td>${{fmtPct(agg.fwt_imm)}}</td><td>${{fmtPct(agg.bwt)}}</td><td>${{fmtPct(agg.proton_acc)}}</td>
    <td>${{fmtPct(agg.poison_immunity)}}</td><td>${{fmtNum(agg.ood_auroc)}}</td><td>${{agg.ctx_tokens.mean.toFixed(0)}}</td>
  </tr>`;
}}

// Simple SVG comparison bar chart (Final ACC + Poison + OOD AUROC)
const names = Object.keys(R.part_a_baselines);
const W = 760, H = 220, P = 40;
let svg = `<svg viewBox="0 0 ${{W}} ${{H}}" style="width:100%;max-width:780px;height:auto;">`;
const gw = (W - 2*P) / names.length;
const metrics = [
  ["final_acc", "#3fb950", "Final ACC"],
  ["poison_immunity", "#58a6ff", "Poison Imm."],
  ["ood_auroc", "#d29922", "OOD AUROC"],
];
names.forEach((n, i) => {{
  const agg = R.part_a_baselines[n];
  const gx = P + i * gw + 8;
  const bw = (gw - 24) / 3;
  metrics.forEach(([k, col], j) => {{
    const v = Math.max(0, Math.min(1, agg[k].mean));
    const bh = v * (H - 70);
    const x = gx + j * (bw + 2);
    const y = H - 34 - bh;
    svg += `<rect x="${{x}}" y="${{y}}" width="${{bw}}" height="${{bh}}" fill="${{col}}" rx="3" />`;
    svg += `<text x="${{x + bw/2}}" y="${{y - 4}}" fill="#c9d1d9" font-size="9" text-anchor="middle">${{(v*100).toFixed(0)}}</text>`;
  }});
  svg += `<text x="${{gx + (gw-24)/2}}" y="${{H - 14}}" fill="#c9d1d9" font-size="10" text-anchor="middle">${{n.replace("Static Proton ", "")}}</text>`;
}});
svg += `</svg>`;
svg += `<div style="font-size:12px;color:#8b949e;">` +
  metrics.map(m => `<span style="color:${{m[1]}};margin-right:14px;">■ ${{m[2]}}</span>`).join("") + `</div>`;
document.getElementById("bar-chart").innerHTML = svg;

const ta = document.querySelector("#tbl-abl tbody");
const baseAcc = full.final_acc.mean;
for (const [name, agg] of Object.entries(R.part_b_ablations)) {{
  const cls = name === "ValenceShell (Full)" ? ' class="hl"' : "";
  const delta = (agg.final_acc.mean - baseAcc) * 100;
  const dStr = name === "ValenceShell (Full)" ? "—" : `${{delta >= 0 ? "+" : ""}}${{delta.toFixed(1)}} pts`;
  ta.innerHTML += `<tr${{cls}}>
    <td>${{name}}</td><td>${{fmtPct(agg.final_acc)}}</td><td>${{dStr}}</td>
    <td>${{fmtPct(agg.unseen_rule_acc)}}</td><td>${{fmtPct(agg.bwt)}}</td>
    <td>${{fmtPct(agg.proton_acc)}}</td><td>${{fmtPct(agg.poison_immunity)}}</td>
    <td>${{fmtNum(agg.ood_auroc)}}</td>
  </tr>`;
}}

document.getElementById("latex").textContent = R.latex_table;
</script>
</body>
</html>"""
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)


# ==============================================================================
# 7. MAIN BENCHMARK PIPELINE
# ==============================================================================
def _query_gpu_vram_gb() -> float:
    """Reads total GPU VRAM via nvidia-smi without creating a CUDA context (0 MB VRAM) in the main process."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip().splitlines()
        if out:
            return float(out[0].strip()) / 1024.0
    except Exception:
        pass
    return 0.0


def _resolve_workers(workers_arg: str | int, model_path: str, load_in_4bit) -> int:
    if isinstance(workers_arg, int):
        return max(1, workers_arg)
    s = str(workers_arg).strip().lower()
    if s != "auto":
        return max(1, int(s))
    vram_gb = _query_gpu_vram_gb()
    if vram_gb < 12.0:
        return 1
    lower = model_path.lower()
    is_4bit = (load_in_4bit is True) or (
        str(load_in_4bit).lower() == "auto"
        and vram_gb < 22.0
        and any(tok in lower for tok in ("e4b", "4b", "7b", "8b", "9b"))
    )
    if is_4bit:
        est_gb = 8.0
    elif any(tok in lower for tok in ("e4b", "4b")):
        est_gb = 16.5
    elif any(tok in lower for tok in ("3b",)):
        est_gb = 7.5
    elif any(tok in lower for tok in ("7b", "8b", "9b")):
        est_gb = 22.0
    else:
        est_gb = 5.0
    # Safe parallel worker count leaving 4 GB headroom (A100 40GB: Gemma-4 -> 2, Qwen2.5 -> 4; A100 80GB: 4 / 6)
    return max(1, min(6, int((vram_gb - 4.0) // est_gb)))


def _run_worker_shard(
    worker_id: int,
    shard_in: str,
    shard_out: str,
    model_path: str,
    mode: str,
    profile: str,
    load_in_4bit,
):
    with open(shard_in, "r", encoding="utf-8") as f:
        jobs = json.load(f)
    if mode == "quick":
        ep_fact, ep_rule, steps_ep, lora_ep = 3, 4, 4, 8
    else:
        ep_fact, ep_rule, steps_ep, lora_ep = 4, 6, 6, 12

    atom = ValenceShell(
        model_path=model_path,
        max_branches=8,
        max_subcores=3,
        top_k_branches=2,
        profile=profile,
        load_in_4bit=load_in_4bit,
    )
    whitener_backup = (
        atom.whitener.mean.detach().clone(),
        atom.whitener.top_pcs.detach().clone(),
        atom.whitener.calibrated.detach().clone(),
    )
    results = []
    for job in jobs:
        kind = job["kind"]
        name = job["name"]
        sd = job["seed"]
        if kind == "icl":
            res = run_static_icl(atom)
        elif kind == "lora":
            res = run_lora_baseline(atom, seed=sd, mode_name=name, lora_epochs=lora_ep)
        else:
            res = run_valenceshell_variant(
                atom,
                seed=sd,
                variant=name,
                epochs_fact=ep_fact,
                epochs_rule=ep_rule,
                steps_per_ep=steps_ep,
                whitener_backup=whitener_backup,
            )
        print(
            f"  [W{worker_id}] {name} (s={sd}) -> ACC={res['final_acc']*100:5.1f}% | "
            f"Unseen={res['unseen_rule_acc']*100:5.1f}% | BWT={res['bwt']*100:+5.1f}% | "
            f"Proton={res['proton_acc']*100:5.1f}% | Poison={res['poison_immunity']*100:5.1f}% | AUROC={res['ood_auroc']:.3f}",
            flush=True,
        )
        results.append({"idx": job["idx"], "sec": job["sec"], "name": name, "seed": sd, "res": res})

    payload = {
        "meta": {
            "device": atom.device,
            "profile": atom.profile_name,
            "d_core": atom.d_core,
            "num_layers": atom.num_layers,
        },
        "results": results,
    }
    with open(shard_out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)


def _finalize_and_save_report(
    model_path: str,
    meta_hw: dict,
    mode: str,
    seeds: list[int],
    ablation_seeds: list[int],
    baselines_raw: dict,
    ablations_raw: dict,
    out_prefix: str,
    t0: float,
    workers_used: int = 1,
):
    baselines_agg = {k: aggregate_runs(v) for k, v in baselines_raw.items()}
    ablations_agg = {k: aggregate_runs(v) for k, v in ablations_raw.items()}
    latex_table = build_latex_table(baselines_agg, ablations_agg, model_path)

    dur = round(time.time() - t0, 1)
    report = {
        "meta": {
            "model_path": model_path,
            "device": meta_hw["device"],
            "mode": mode,
            "profile": meta_hw["profile"],
            "d_core": meta_hw["d_core"],
            "num_layers": meta_hw["num_layers"],
            "seeds": seeds,
            "ablation_seeds": ablation_seeds,
            "workers": workers_used,
            "duration_sec": dur,
        },
        "part_a_baselines": baselines_agg,
        "part_b_ablations": ablations_agg,
        "latex_table": latex_table,
    }

    json_path = f"{out_prefix}_telemetry.json"
    html_path = f"{out_prefix}_dashboard.html"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    write_rigor_dashboard(report, html_path)

    print("\n" + "=" * 86)
    print(f"AXIS 8 COMPLETE ({dur}s, workers={workers_used}) -> {json_path} | {html_path}")
    print("=" * 86)
    print("\n--- SUMMARY COMPARISON TABLE (Mean ± Std) ---")
    hdr = f"{'Method':<20} | {'ACC':>12} | {'Unseen':>12} | {'BWT':>12} | {'Proton':>12} | {'Poison':>12} | {'AUROC':>11} | {'Ctx':>5}"
    print(hdr)
    print("-" * len(hdr))
    for name, agg in baselines_agg.items():
        print(
            f"{name:<20} | "
            f"{agg['final_acc']['mean']*100:5.1f}±{agg['final_acc']['std']*100:4.1f}% | "
            f"{agg['unseen_rule_acc']['mean']*100:5.1f}±{agg['unseen_rule_acc']['std']*100:4.1f}% | "
            f"{agg['bwt']['mean']*100:+5.1f}±{agg['bwt']['std']*100:4.1f}% | "
            f"{agg['proton_acc']['mean']*100:5.1f}±{agg['proton_acc']['std']*100:4.1f}% | "
            f"{agg['poison_immunity']['mean']*100:5.1f}±{agg['poison_immunity']['std']*100:4.1f}% | "
            f"{agg['ood_auroc']['mean']:.3f}±{agg['ood_auroc']['std']:.3f} | "
            f"{agg['ctx_tokens']['mean']:5.0f}"
        )
    print("\n--- ABLATION SUMMARY ---")
    for name, agg in ablations_agg.items():
        print(
            f"{name:<20} | "
            f"{agg['final_acc']['mean']*100:5.1f}±{agg['final_acc']['std']*100:4.1f}% | "
            f"{agg['unseen_rule_acc']['mean']*100:5.1f}±{agg['unseen_rule_acc']['std']*100:4.1f}% | "
            f"{agg['bwt']['mean']*100:+5.1f}±{agg['bwt']['std']*100:4.1f}% | "
            f"{agg['proton_acc']['mean']*100:5.1f}±{agg['proton_acc']['std']*100:4.1f}% | "
            f"{agg['poison_immunity']['mean']*100:5.1f}±{agg['poison_immunity']['std']*100:4.1f}% | "
            f"{agg['ood_auroc']['mean']:.3f}±{agg['ood_auroc']['std']:.3f} |"
        )


def run_scientific_rigor(
    model_path: str,
    mode: str = "quick",
    profile: str = "auto",
    load_in_4bit="auto",
    out_prefix: str = "rigor",
    seeds: list[int] | None = None,
    ablation_list: list[str] | None = None,
    workers: str | int = 1,
):
    t0 = time.time()
    if seeds is None:
        seeds = [42, 137] if mode == "quick" else [42, 137, 2026]
    ablation_seeds = seeds[:1] if mode == "quick" else seeds[:2]

    if mode == "quick":
        ep_fact, ep_rule, steps_ep, lora_ep = 3, 4, 4, 8
    else:
        ep_fact, ep_rule, steps_ep, lora_ep = 4, 6, 6, 12

    ablation_names = (
        ablation_list
        if ablation_list is not None
        else [
            "-Whitening",
            "-ART Mitosis",
            "-Pauli Repulsion",
            "-Fusi Hardening",
            "-Engram Dropout",
            "-Sleep Replay",
            "-Epistemic Hygiene",
        ]
    )

    n_workers = _resolve_workers(workers, model_path, load_in_4bit)

    # Parallel Multi-Worker GPU Execution (fully utilizes A100 40GB/80GB VRAM capacity)
    if n_workers > 1:
        vram_gb = _query_gpu_vram_gb()
        print("\n" + "=" * 86)
        print(
            f"AXIS 8 PARALLEL MODE: {n_workers} GPU workers (VRAM={vram_gb:.1f} GB | "
            f"model={model_path}, mode={mode}, seeds={seeds})"
        )
        print("=" * 86)
        # Pre-cache model once so workers do not race on HuggingFace downloads
        if not os.path.isdir(model_path):
            try:
                from huggingface_hub import snapshot_download
                print("  [Cache] Downloading/verifying model files once...", flush=True)
                snapshot_download(repo_id=model_path)
            except Exception as exc:
                print(f"  [Warn] snapshot_download skipped ({exc}); workers will load directly.")

        all_jobs = [{"idx": 0, "sec": "base", "kind": "icl", "name": "Static Proton ICL", "seed": 0}]
        idx_c = 1
        for b_name in ("Sequential LoRA", "LoRA + Replay", "LoRA + EWC"):
            for sd in seeds:
                all_jobs.append({"idx": idx_c, "sec": "base", "kind": "lora", "name": b_name, "seed": sd})
                idx_c += 1
        for sd in seeds:
            all_jobs.append({"idx": idx_c, "sec": "base", "kind": "atom", "name": "ValenceShell (Full)", "seed": sd})
            idx_c += 1
        for ab in ablation_names:
            for sd in ablation_seeds:
                all_jobs.append({"idx": idx_c, "sec": "abl", "kind": "atom", "name": ab, "seed": sd})
                idx_c += 1

        actual_w = min(n_workers, len(all_jobs))
        shards = [[] for _ in range(actual_w)]
        for k, jb in enumerate(all_jobs):
            shards[k % actual_w].append(jb)

        tmp_dir = tempfile.gettempdir()
        tag = f"rigor_{os.getpid()}_{int(time.time())}"
        procs = []
        shard_files = []
        q4_str = "true" if load_in_4bit is True else ("false" if load_in_4bit is False else "auto")
        for w_id, sh in enumerate(shards):
            f_in = os.path.join(tmp_dir, f"{tag}_w{w_id}_in.json")
            f_out = os.path.join(tmp_dir, f"{tag}_w{w_id}_out.json")
            with open(f_in, "w", encoding="utf-8") as f:
                json.dump(sh, f, ensure_ascii=False)
            shard_files.append((f_in, f_out))
            cmd = [
                sys.executable, "-u", os.path.abspath(__file__),
                "--model", model_path,
                "--mode", mode,
                "--profile", profile,
                "--load-in-4bit", q4_str,
                "--worker-id", str(w_id),
                "--worker-in", f_in,
                "--worker-out", f_out,
            ]
            print(f"  -> Launched worker W{w_id} ({len(sh)} jobs)...", flush=True)
            procs.append((w_id, subprocess.Popen(cmd)))

        failed = []
        for w_id, proc in procs:
            rc = proc.wait()
            if rc != 0:
                failed.append((w_id, rc))
        if failed:
            for f_in, f_out in shard_files:
                for p in (f_in, f_out):
                    if os.path.exists(p):
                        os.remove(p)
            raise RuntimeError(f"Parallel GPU workers failed: {failed}")

        collected = []
        meta_hw = None
        for f_in, f_out in shard_files:
            with open(f_out, "r", encoding="utf-8") as f:
                pl = json.load(f)
            if meta_hw is None:
                meta_hw = pl["meta"]
            collected.extend(pl["results"])
            for p in (f_in, f_out):
                if os.path.exists(p):
                    os.remove(p)

        collected.sort(key=lambda x: x["idx"])
        baselines_raw: dict[str, list[dict]] = {
            k: [] for k in ("Static Proton ICL", "Sequential LoRA", "LoRA + Replay", "LoRA + EWC", "ValenceShell (Full)")
        }
        ablations_raw: dict[str, list[dict]] = {"ValenceShell (Full)": []}
        for ab in ablation_names:
            ablations_raw[ab] = []
        for item in collected:
            if item["sec"] == "base":
                baselines_raw[item["name"]].append(item["res"])
            else:
                ablations_raw[item["name"]].append(item["res"])
        ablations_raw["ValenceShell (Full)"] = list(baselines_raw["ValenceShell (Full)"])

        _finalize_and_save_report(
            model_path, meta_hw, mode, seeds, ablation_seeds,
            baselines_raw, ablations_raw, out_prefix, t0, workers_used=actual_w,
        )
        return

    atom = ValenceShell(
        model_path=model_path,
        max_branches=8,
        max_subcores=3,
        top_k_branches=2,
        profile=profile,
        load_in_4bit=load_in_4bit,
    )
    # Save calibrated whitener so all seeds share the exact same neutral calibration
    whitener_backup = (
        atom.whitener.mean.detach().clone(),
        atom.whitener.top_pcs.detach().clone(),
        atom.whitener.calibrated.detach().clone(),
    )

    print("\n" + "=" * 86)
    print(f"AXIS 8: SCIENTIFIC RIGOR, BASELINES & ABLATIONS (model={model_path}, mode={mode}, seeds={seeds})")
    print("=" * 86)

    # --------------------------------------------------------------------------
    # PART A: DIRECT COMPETITIVE BASELINES (Multi-Seed)
    # --------------------------------------------------------------------------
    print("\n[Part A] Competitive Baselines (Static ICL, Seq-LoRA, LoRA+Replay, LoRA+EWC vs. ValenceShell)...")
    baselines_raw = {}

    # 1) Static Proton ICL (deterministic greedy — 1 run is identical across seeds)
    print("  -> Running: Static Proton ICL (deterministic)...")
    icl_res = run_static_icl(atom)
    baselines_raw["Static Proton ICL"] = [icl_res]
    print(
        f"     ACC={icl_res['final_acc']*100:5.1f}% | Unseen={icl_res['unseen_rule_acc']*100:5.1f}% | "
        f"BWT={icl_res['bwt']*100:+5.1f}% | Proton={icl_res['proton_acc']*100:5.1f}% | "
        f"Poison={icl_res['poison_immunity']*100:5.1f}% | AUROC={icl_res['ood_auroc']:.3f} | Ctx={icl_res['ctx_tokens']:.0f}"
    )

    # 2) LoRA Baselines (Sequential LoRA, LoRA + Replay, LoRA + EWC)
    for b_name in ("Sequential LoRA", "LoRA + Replay", "LoRA + EWC"):
        runs = []
        for sd in seeds:
            print(f"  -> Running: {b_name} (seed={sd})...")
            r = run_lora_baseline(atom, seed=sd, mode_name=b_name, lora_epochs=lora_ep)
            runs.append(r)
            print(
                f"     [s={sd}] ACC={r['final_acc']*100:5.1f}% | Unseen={r['unseen_rule_acc']*100:5.1f}% | "
                f"FWT={r['fwt_imm']*100:5.1f}% | BWT={r['bwt']*100:+5.1f}% | "
                f"Proton={r['proton_acc']*100:5.1f}% | Poison={r['poison_immunity']*100:5.1f}% | AUROC={r['ood_auroc']:.3f}"
            )
        baselines_raw[b_name] = runs

    # 3) ValenceShell (Full)
    atom_runs = []
    for sd in seeds:
        print(f"  -> Running: ValenceShell (Full) (seed={sd})...")
        r = run_valenceshell_variant(
            atom, seed=sd, variant="ValenceShell (Full)",
            epochs_fact=ep_fact, epochs_rule=ep_rule, steps_per_ep=steps_ep,
            whitener_backup=whitener_backup,
        )
        atom_runs.append(r)
        print(
            f"     [s={sd}] ACC={r['final_acc']*100:5.1f}% | Unseen={r['unseen_rule_acc']*100:5.1f}% | "
            f"FWT={r['fwt_imm']*100:5.1f}% | BWT={r['bwt']*100:+5.1f}% | "
            f"Proton={r['proton_acc']*100:5.1f}% | Poison={r['poison_immunity']*100:5.1f}% | "
            f"AUROC={r['ood_auroc']:.3f} | Branches={r['active_branches']} | JunkEng=+{r['junk_engram_delta']}"
        )
    baselines_raw["ValenceShell (Full)"] = atom_runs

    # --------------------------------------------------------------------------
    # PART B: SYSTEMATIC COMPONENT ABLATIONS (Leave-One-Out)
    # --------------------------------------------------------------------------
    print("\n" + "-" * 86)
    print(f"[Part B] Systematic Component Ablations (seeds={ablation_seeds})...")
    print("-" * 86)
    ablations_raw = {"ValenceShell (Full)": atom_runs}
    for ab in ablation_names:
        runs = []
        for sd in ablation_seeds:
            print(f"  -> Ablation: {ab} (seed={sd})...")
            r = run_valenceshell_variant(
                atom, seed=sd, variant=ab,
                epochs_fact=ep_fact, epochs_rule=ep_rule, steps_per_ep=steps_ep,
                whitener_backup=whitener_backup,
            )
            runs.append(r)
            print(
                f"     [s={sd}] ACC={r['final_acc']*100:5.1f}% | Unseen={r['unseen_rule_acc']*100:5.1f}% | "
                f"BWT={r['bwt']*100:+5.1f}% | Proton={r['proton_acc']*100:5.1f}% | "
                f"Poison={r['poison_immunity']*100:5.1f}% | AUROC={r['ood_auroc']:.3f} | Branches={r['active_branches']}"
            )
        ablations_raw[ab] = runs

    meta_hw = {
        "device": atom.device,
        "profile": atom.profile_name,
        "d_core": atom.d_core,
        "num_layers": atom.num_layers,
    }
    _finalize_and_save_report(
        model_path, meta_hw, mode, seeds, ablation_seeds,
        baselines_raw, ablations_raw, out_prefix, t0, workers_used=1,
    )


def main():
    parser = argparse.ArgumentParser(description="ValenceShell Axis 8: Scientific Rigor, Baselines & Ablations")
    parser.add_argument(
        "--model",
        type=str,
        default="./gemma-3-1b-it"
        if os.path.isdir("./gemma-3-1b-it")
        else "google/gemma-4-e4b-it",
    )
    parser.add_argument("--mode", type=str, default="quick", choices=["quick", "full"])
    parser.add_argument("--profile", type=str, default="auto", choices=["auto", "small", "e4b"])
    parser.add_argument("--load-in-4bit", type=str, default="auto")
    parser.add_argument("--out-prefix", type=str, default="rigor")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument(
        "--ablations",
        type=str,
        default=None,
        help="Comma-separated ablation keys (e.g., Whitening,Hygiene), or omit to run all 7 ablations",
    )
    parser.add_argument(
        "--workers",
        type=str,
        default="auto",
        help="Number of parallel GPU workers ('auto' picks 2-6 on A100 40GB/80GB based on VRAM, 1 on CPU)",
    )
    parser.add_argument("--worker-id", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--worker-in", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-out", type=str, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    q4 = args.load_in_4bit
    if q4.lower() in ("true", "1", "yes"):
        q4 = True
    elif q4.lower() in ("false", "0", "no"):
        q4 = False

    if args.worker_in and args.worker_out:
        _run_worker_shard(
            worker_id=args.worker_id,
            shard_in=args.worker_in,
            shard_out=args.worker_out,
            model_path=args.model,
            mode=args.mode,
            profile=args.profile,
            load_in_4bit=q4,
        )
        return

    abl_map = {
        "whitening": "-Whitening",
        "mitosis": "-ART Mitosis",
        "art": "-ART Mitosis",
        "pauli": "-Pauli Repulsion",
        "fusi": "-Fusi Hardening",
        "hardening": "-Fusi Hardening",
        "engram": "-Engram Dropout",
        "sleep": "-Sleep Replay",
        "hygiene": "-Epistemic Hygiene",
    }
    ablation_list = None
    if args.ablations is not None:
        if args.ablations.strip() == "":
            ablation_list = []
        else:
            ablation_list = [
                abl_map.get(tok.strip().lstrip("-").lower(), tok.strip())
                for tok in args.ablations.split(",")
                if tok.strip()
            ]

    run_scientific_rigor(
        model_path=args.model,
        mode=args.mode,
        profile=args.profile,
        load_in_4bit=q4,
        out_prefix=args.out_prefix,
        seeds=args.seeds,
        ablation_list=ablation_list,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
