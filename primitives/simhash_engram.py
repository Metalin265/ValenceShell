"""Context-Bound Cross-Lingual SimHash Engram Memory (ValenceShell v2).

Replaces ValenceShell v1's global surface-bigram Bloom table (`AnchorLookupMemory`)
to solve two documented limitations (Deep Review & ROADMAP.md):
  1. Global Bloom Saturation & False OOD Activation:
     v1 stores non-calibration token bigrams in ONE global mask and lets
     `engram_ratio >= 0.75` boost `g_OOD` unconditionally, risking false activation
     when natural-language domains accumulate. `SimHashEngramMemory` binds every
     seen-slot mask to its owning orbital (`branch_id`) AND strictly gates readout
     by the router's active orbital weights `alpha` (`0.0000` leak whenever
     `alpha_0 == 1.0`, even after 1,000+ domains saturate global tables!).
  2. Cross-Lingual Surface Blindness:
     Surface token bigrams fail when a fact taught in English is queried in Turkish
     (or paraphrased). `SimHashEngramMemory` hashes whitened mid-layer Frozen
     Proton representations via frozen orthogonal SimHash hyperplanes
     (`sign(P_h @ W(h))` -> `num_heads` independent `hash_bits`-bit buckets),
     mapping cross-lingual paraphrases of the same concept to shared slots while
     keeping unrelated entities orthogonal.

Design invariants preserved:
  - Zero-initialized value tables (unseen slots output strictly `0.0`).
  - Frozen orthogonal hyperplane & value projections (zero shared-projection bleed).
  - Whole-sequence Engram Dropout `(B, 1, 1)` during rule training.
  - Pure `float32` internal math with automatic caller dtype (`bf16`/`fp16`/`fp32`) preservation.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimHashEngramMemory(nn.Module):
    """Context-bound, cross-lingual multi-head SimHash lookup memory for ValenceShell v2.

    Addressing:
      Given whitened mid-layer hidden states `q_sem` of shape `(B, T, d_route)` (or `(B, d_route)`),
      each head `h in {0..H-1}` projects `q_sem` onto `b = hash_bits` frozen orthogonal
      hyperplanes `P_h in R^{b x d_route}` and computes the `b`-bit Locality-Sensitive Hash
      (SimHash) bucket index:
          idx_h = sum_{k=0}^{b-1} 2^k * I[(q_sem @ P_h^T)_k >= 0]   in {0..2^b - 1}.

      To prevent cross-domain collisions at scale, bucket familiarity is tracked **per orbital**
      (`branch_seen_mask` of shape `(max_branches, H, num_slots)`). During inference,
      readout is strictly context-locked:
        - Each active orbital `m` masks readout to slots seen by orbital `m` (optional soft
          or hard context gate), and scales by `alpha[..., m]`, so whenever
          `WorkFunctionRouter` outputs `alpha_0 == 1.0` (`alpha == 0.0`), the Engram
          contributes **exact `0.0000`** regardless of how many domains have been stored!
    """

    def __init__(
        self,
        d_core: int,
        num_inject_layers: int = 3,
        max_branches: int = 16,
        num_heads: int = 16,
        hash_bits: int = 6,
        d_val: int = 64,
        seed: int = 42,
    ):
        super().__init__()
        self.d_core = int(d_core)
        self.num_inject_layers = int(num_inject_layers)
        self.max_branches = int(max_branches)
        self.num_heads = int(num_heads)
        self.hash_bits = int(hash_bits)
        self.num_slots = 1 << self.hash_bits
        self.d_val = int(d_val)
        if self.d_core < max(self.hash_bits, self.d_val):
            raise ValueError(
                f"d_core ({self.d_core}) must be >= max(hash_bits={self.hash_bits}, d_val={self.d_val}) for orthonormal QR."
            )

        # Frozen orthogonal SimHash hyperplanes: (H, hash_bits, d_core)
        gen = torch.Generator().manual_seed(seed)
        planes = []
        for _ in range(self.num_heads):
            raw = torch.randn(self.hash_bits, self.d_core, generator=gen)
            q_mat, _ = torch.linalg.qr(raw.T, mode="reduced")  # (d_core, hash_bits)
            planes.append(q_mat.T.contiguous())
        self.register_buffer("hyperplanes", torch.stack(planes, dim=0))  # (H, b, d_core)
        self.register_buffer(
            "bit_weights",
            (1 << torch.arange(self.hash_bits, dtype=torch.long)),  # (b,)
        )

        # Zero-initialized per-orbital sparse semantic memory tables: (max_branches, H, num_slots, d_val)
        self.tables = nn.Parameter(
            torch.zeros(self.max_branches, self.num_heads, self.num_slots, self.d_val)
        )

        # Frozen orthogonal readout projections per injection layer (zero cross-task bleed!)
        val_projs = []
        gate_projs = []
        for _ in range(self.num_inject_layers):
            rv = torch.randn(self.d_core, self.d_val, generator=gen)
            qv, _ = torch.linalg.qr(rv, mode="reduced")  # (d_core, d_val)
            val_projs.append(qv.T.contiguous())          # (d_val, d_core) -> Linear(d_val -> d_core)
            rg = torch.randn(self.d_core, self.d_val, generator=gen)
            qg, _ = torch.linalg.qr(rg, mode="reduced")
            gate_projs.append(qg.contiguous())           # (d_core, d_val)
        self.register_buffer("val_projs", torch.stack(val_projs, dim=0))    # (S, d_val, d_core)
        self.register_buffer("gate_projs", torch.stack(gate_projs, dim=0))  # (S, d_core, d_val)

        # Per-orbital 4-head SimHash Bloom mask: (max_branches, H, num_slots)
        # Tiny footprint: 16 * 4 * 1024 = 64 KB (uint8/bool)!
        self.register_buffer(
            "branch_seen",
            torch.zeros(self.max_branches, self.num_heads, self.num_slots, dtype=torch.bool),
        )
        # Optional neutral calibration exclusion mask (common neutral semantic buckets)
        self.register_buffer(
            "neutral_mask",
            torch.zeros(self.num_heads, self.num_slots, dtype=torch.bool),
        )

    @torch.no_grad()
    def grow_branches(self, add_n: int) -> int:
        n = int(add_n)
        if n <= 0:
            raise ValueError(f"grow_branches requires add_n > 0, got {add_n}")
        return self.resize_branches(self.max_branches + n)

    @torch.no_grad()
    def resize_branches(self, new_max_branches: int) -> int:
        tgt = int(new_max_branches)
        if tgt < 1:
            raise ValueError(f"resize_branches requires new_max_branches >= 1, got {new_max_branches}")
        cur = int(self.max_branches)
        if tgt == cur:
            return cur
        keep = min(cur, tgt)
        new_mask = torch.zeros(
            tgt, self.num_heads, self.num_slots,
            dtype=torch.bool, device=self.branch_seen.device,
        )
        new_mask[:keep].copy_(self.branch_seen[:keep])
        self.register_buffer("branch_seen", new_mask)

        new_tables = torch.zeros(
            tgt, self.num_heads, self.num_slots, self.d_val,
            dtype=self.tables.dtype, device=self.tables.device,
        )
        new_tables[:keep].copy_(self.tables.data[:keep])
        self.tables = nn.Parameter(new_tables, requires_grad=bool(self.tables.requires_grad))
        self.max_branches = tgt
        return tgt

    @torch.no_grad()
    def hash_vectors(self, q_white: torch.Tensor) -> torch.Tensor:
        """Compute multi-head SimHash bucket indices of shape `(..., H)` from whitened vectors."""
        qf = F.normalize(q_white.float(), dim=-1, eps=1e-6)
        # (..., d) x (H, b, d) -> (..., H, b)
        proj = torch.einsum("...d,hbd->...hb", qf, self.hyperplanes.float())
        bits = (proj >= 0.0).long()
        idx = (bits * self.bit_weights).sum(dim=-1)  # (..., H)
        return idx

    @torch.no_grad()
    def calibrate_neutral(self, neutral_q_white: torch.Tensor, min_freq: float = 0.10) -> None:
        """Record recurring neutral general-knowledge buckets without saturating on large corpora.

        Only masks buckets hit by `>= max(2, ceil(min_freq * N_cal))` neutral samples
        so calibrating on 100-1000+ neutral prompts never blacklists the entire 64-slot table.
        """
        if neutral_q_white.numel() == 0:
            return
        idx = self.hash_vectors(neutral_q_white).reshape(-1, self.num_heads)
        n_cal = idx.shape[0]
        thresh = max(2, int(math.ceil(float(min_freq) * n_cal))) if n_cal >= 2 else 1
        self.neutral_mask.zero_()
        for h in range(self.num_heads):
            counts = torch.bincount(idx[:, h], minlength=self.num_slots)
            self.neutral_mask[h] = counts >= thresh
        self.branch_seen &= ~self.neutral_mask.unsqueeze(0)

    @torch.no_grad()
    def mark_seen(self, q_white: torch.Tensor, branch_idx: int) -> int:
        """Mark semantic SimHash buckets as owned by `branch_idx` (excluding neutral buckets)."""
        if branch_idx < 0 or branch_idx >= self.max_branches:
            return 0
        idx = self.hash_vectors(q_white).reshape(-1, self.num_heads)
        newly_marked = 0
        for h in range(self.num_heads):
            uniq = torch.unique(idx[:, h])
            non_neutral = uniq[~self.neutral_mask[h, uniq]]
            if non_neutral.numel() > 0:
                before = int(self.branch_seen[branch_idx, h, non_neutral].sum().item())
                self.branch_seen[branch_idx, h, non_neutral] = True
                newly_marked += int(non_neutral.numel()) - before
        return newly_marked

    @torch.no_grad()
    def clear_branch(self, branch_idx: int) -> None:
        if 0 <= branch_idx < self.max_branches:
            self.branch_seen[branch_idx].zero_()
            self.tables.data[branch_idx].zero_()

    @torch.no_grad()
    def clear_slots(self, q_white: torch.Tensor, branch_idx: int) -> None:
        """Clear specific SimHash buckets for revised/contradicted prompts in `branch_idx` (FM-04)."""
        if not (0 <= branch_idx < self.max_branches):
            return
        idx = self.hash_vectors(q_white).reshape(-1, self.num_heads)
        for h in range(self.num_heads):
            slots = idx[:, h].unique()
            non_neutral = slots[~self.neutral_mask[h, slots]]
            if non_neutral.numel() > 0:
                self.branch_seen[branch_idx, h, non_neutral] = False
                self.tables.data[branch_idx, h, non_neutral].zero_()

    @torch.no_grad()
    def merge_branch(self, keep_idx: int, drop_idx: int) -> None:
        """Merge `drop_idx`'s seen buckets and table entries into `keep_idx`, then wipe `drop_idx`."""
        if (
            keep_idx == drop_idx
            or not (0 <= keep_idx < self.max_branches)
            or not (0 <= drop_idx < self.max_branches)
        ):
            return
        keep_seen = self.branch_seen[keep_idx]
        drop_seen = self.branch_seen[drop_idx]
        only_drop = drop_seen & ~keep_seen
        both = drop_seen & keep_seen
        if only_drop.any():
            self.tables.data[keep_idx][only_drop] = self.tables.data[drop_idx][only_drop]
        if both.any():
            self.tables.data[keep_idx][both] = 0.5 * (
                self.tables.data[keep_idx][both] + self.tables.data[drop_idx][both]
            )
        self.branch_seen[keep_idx] |= drop_seen
        self.clear_branch(drop_idx)

    @torch.no_grad()
    def familiarity(
        self,
        q_white: torch.Tensor,
        alpha: torch.Tensor,
        min_head_matches: int = 2,
    ) -> torch.Tensor:
        """Context-bound familiarity in `[0, 1]` strictly gated by active orbital weights `alpha`.

        Args:
            q_white: `(..., d)` whitened query vectors.
            alpha:   `(..., M)` orbital routing weights from `WorkFunctionRouter` (`sum <= 1`).
            min_head_matches: minimum SimHash heads agreeing inside the active orbital
                              (acts as a multi-head Bloom collision filter!).

        Returns:
            `(...,)` familiarity score in `[0, 1]`. Strictly `0.0` whenever `alpha.sum(-1) == 0.0`!
        """
        idx = self.hash_vectors(q_white)  # (..., H)
        orig_prefix = torch.broadcast_shapes(idx.shape[:-1], alpha.shape[:-1])
        flat_idx = idx.expand(*orig_prefix, self.num_heads).reshape(-1, self.num_heads)      # (N, H)
        flat_alpha = alpha.float().expand(*orig_prefix, alpha.shape[-1]).reshape(-1, alpha.shape[-1])  # (N, M)
        n = flat_idx.shape[0]
        m_act = min(flat_alpha.shape[1], self.max_branches)

        # Look up per-branch per-head seen bits: (M, H, N) -> (N, M, H)
        seen_sub = self.branch_seen[:m_act]  # (M, H, num_slots)
        head_hits = []
        for h in range(self.num_heads):
            # seen_sub[:, h, flat_idx[:, h]] -> (M, N)
            head_hits.append(seen_sub[:, h, flat_idx[:, h]].T)  # (N, M)
        hits = torch.stack(head_hits, dim=-1)  # (N, M, H)
        match_count = hits.sum(dim=-1)         # (N, M)
        # Multi-head Bloom filter: require >= min_head_matches out of H heads
        branch_fam = (match_count >= min_head_matches).float() * (
            match_count.float() / float(self.num_heads)
        )
        # Context lock: strictly weighted by active orbital weights `alpha`!
        # Whenever WorkFunctionRouter is silent (alpha_0 == 1.0 => alpha == 0.0), fam == 0.0!
        fam = (flat_alpha[:, :m_act] * branch_fam).sum(dim=-1)
        return fam.clamp(0.0, 1.0).reshape(orig_prefix)

    def fetch_embedding(
        self,
        q_white: torch.Tensor,
        alpha: torch.Tensor,
        engram_dropout: float = 0.0,
        training: bool = False,
        require_seen_gate: bool = True,
        min_head_matches: int = 0,
    ) -> torch.Tensor:
        """Retrieve context-bound per-orbital SimHash value embedding `(..., d_val)`.

        Gathers strictly from active orbitals (`alpha > 0`), excludes neutral buckets,
        and short-circuits to exact `0.0000` when `alpha == 0` everywhere.
        When `require_seen_gate=True` at eval time, normalizes by `num_heads` (preventing
        1-3 accidental sibling collisions from being amplified by 5x-8x!) and optionally
        requires `valid_count >= min_head_matches`.
        """
        idx = self.hash_vectors(q_white)  # (..., H)
        orig_prefix = torch.broadcast_shapes(idx.shape[:-1], alpha.shape[:-1])
        if training and engram_dropout >= 1.0:
            return q_white.new_zeros(*orig_prefix, self.d_val, dtype=torch.float32)
        flat_idx = idx.expand(*orig_prefix, self.num_heads).reshape(-1, self.num_heads)               # (N, H)
        flat_alpha = alpha.float().expand(*orig_prefix, alpha.shape[-1]).reshape(-1, alpha.shape[-1])  # (N, M)
        n = flat_idx.shape[0]
        m_act = min(flat_alpha.shape[1], self.max_branches)

        sel = torch.where((flat_alpha[:, :m_act] > 0.0).any(dim=0))[0]
        if sel.numel() == 0:
            return q_white.new_zeros(*orig_prefix, self.d_val, dtype=torch.float32)

        emb_total = torch.zeros(n, self.d_val, device=self.tables.device, dtype=torch.float32)
        use_seen_gate = require_seen_gate and not training

        for b_t in sel:
            b = int(b_t.item())
            sum_v = torch.zeros(n, self.d_val, device=self.tables.device, dtype=torch.float32)
            valid_count = torch.zeros(n, 1, device=self.tables.device, dtype=torch.float32)
            non_neutral_count = torch.zeros(n, 1, device=self.tables.device, dtype=torch.float32)
            for h in range(self.num_heads):
                h_idx = flat_idx[:, h]
                v_bh = self.tables[b, h, h_idx].float()  # (N, d_val)
                nn_h = (~self.neutral_mask[h, h_idx]).float().unsqueeze(-1)  # (N, 1)
                non_neutral_count = non_neutral_count + nn_h
                valid_h = nn_h
                if use_seen_gate:
                    valid_h = valid_h * self.branch_seen[b, h, h_idx].float().unsqueeze(-1)
                sum_v = sum_v + v_bh * valid_h
                valid_count = valid_count + valid_h
            if use_seen_gate:
                # Normalize by non-neutral heads (matches training scale while preventing 1-3 sibling collisions from blowing up!)
                emb_b = sum_v / non_neutral_count.clamp(min=1.0)
                if min_head_matches > 0:
                    emb_b = emb_b * (valid_count >= float(min_head_matches)).float()
            else:
                emb_b = sum_v / valid_count.clamp(min=1.0)
            emb_total = emb_total + flat_alpha[:, b : b + 1] * emb_b

        emb = emb_total.reshape(*orig_prefix, self.d_val)

        # Whole-sequence Engram Dropout (B, 1, ..., 1) during rule training
        if training and engram_dropout > 0.0:
            if emb.ndim <= 1:
                keep = (torch.rand((), device=emb.device) >= engram_dropout).float()
            else:
                bsz = emb.shape[0]
                keep = (torch.rand((bsz,) + (1,) * (emb.ndim - 1), device=emb.device) >= engram_dropout).float()
            emb = emb * keep / max(1e-4, 1.0 - engram_dropout)
        return emb

    def read_slot(self, emb: torch.Tensor, h_proton: torch.Tensor, slot: int) -> torch.Tensor:
        """Context-gated injection delta for layer `slot` (zero-init safe, preserves dtype)."""
        orig_dtype = h_proton.dtype
        hf = h_proton.float()
        ef = emb.float()
        # Context gate between frozen Proton state h and retrieved semantic embedding
        q_g = F.normalize(torch.matmul(hf, self.gate_projs[slot].float()), dim=-1, eps=1e-6)
        k_g = F.normalize(ef, dim=-1, eps=1e-6)
        ctx_gate = torch.sigmoid(4.0 * (q_g * k_g).sum(dim=-1, keepdim=True))
        delta = torch.matmul(ef * ctx_gate, self.val_projs[slot].float())
        return delta.to(orig_dtype)


# ==============================================================================
# v1 Global Surface-Bigram Bloom Baseline (for controlled Saturation & X-Lingual Comparison)
# ==============================================================================
class GlobalBigramBloomBaseline:
    """Faithful reproduction of ValenceShell v1's global 2-hash surface-bigram Bloom filter."""

    def __init__(self, num_slots: int = 1024):
        self.num_slots = int(num_slots)
        self.seen_h1 = torch.zeros(self.num_slots, dtype=torch.bool)
        self.seen_h2 = torch.zeros(self.num_slots, dtype=torch.bool)
        self.neutral_h1 = torch.zeros(self.num_slots, dtype=torch.bool)
        self.neutral_h2 = torch.zeros(self.num_slots, dtype=torch.bool)

    def _bigram_hashes(self, token_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        ids = token_ids.long().reshape(-1)
        if ids.numel() < 2:
            empty = torch.zeros(0, dtype=torch.long)
            return empty, empty
        a, b = ids[:-1], ids[1:]
        h1 = ((a * 1315423911) ^ (b * 2654435761)) % self.num_slots
        h2 = ((a * 2246822519) ^ (b * 3266489917)) % self.num_slots
        return h1.abs(), h2.abs()

    def calibrate_neutral(self, token_id_list) -> None:
        for tids in token_id_list:
            h1, h2 = self._bigram_hashes(tids)
            if h1.numel() > 0:
                self.neutral_h1[h1] = True
                self.neutral_h2[h2] = True

    def mark_seen(self, token_ids: torch.Tensor) -> None:
        h1, h2 = self._bigram_hashes(token_ids)
        if h1.numel() > 0:
            self.seen_h1[h1] = True
            self.seen_h2[h2] = True

    def engram_ratio(self, token_ids: torch.Tensor) -> float:
        h1, h2 = self._bigram_hashes(token_ids)
        if h1.numel() == 0:
            return 0.0
        non_neutral = ~(self.neutral_h1[h1] & self.neutral_h2[h2])
        if int(non_neutral.sum().item()) == 0:
            return 0.0
        h1_f, h2_f = h1[non_neutral], h2[non_neutral]
        hit = self.seen_h1[h1_f] & self.seen_h2[h2_f]
        return float(hit.float().mean().item())
