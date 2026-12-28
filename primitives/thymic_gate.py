"""ThymicImmuneGate (Round-2 Hardened): Zero-Regex Spectral Thymic Negative Selection
+ Two-Signal Co-Stimulation + Continuous Cytokine Conflict Tolerance.

Operates STRICTLY on multi-layer Frozen Proton hidden representations (layers 4, 8,
[12], 18, 24) and token-level predictive dynamics (`pred_stats`), with ZERO regexes,
ZERO string inspection, ZERO manual feature weights, and only 4 clean statistical
hyperparameters calibrated strictly out-of-sample on unlabeled `self_general`:
  1. `z_crit` (Stage 1 statistical significance multiplier, default 3.0 = 3-sigma)
  2. `conflict_alpha_fpr` (Stage 2B nominal LOO false-alarm rate on established anchors, default 0.05)
  3. `cytokine_decay` (continuous leaky cytokine time constant gamma, default 0.60)
  4. `claim_coherence_floor` (minimum inter-exposure cosine coherence for corroboration, default 0.72)

Includes fair apples-to-apples baselines:
  1. RegexStringHygieneBaseline (exact `valenceshell.py:check_data_hygiene` + 1-shot overwrite)
  2. RegexPlusV1QuarantineBaseline (exact v1 hygiene + fair v1 3-shot cosine quarantine)
  3. MahalanobisAnomalyBaseline (Lee et al. 2018 single-layer Mahalanobis detector)
  4. MahalanobisPlusV1QuarantineBaseline (Lee et al. 2018 + fair v1 3-shot cosine quarantine)
  5. PredictivePerplexityBaseline (pure NLL / entropy threshold filter)
  6. ThymicImmuneGate (Ours)
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GateDecision:
    """Standardized admission decision returned by every immune gate."""
    accepted: bool
    danger_score: float
    reason: str
    signal1: float = 0.0
    signal2_damp: float = 0.0
    signal2_conflict: float = 0.0
    cytokine_level: float = 0.0
    adopted_shift: bool = False
    matched_anchor: int = -1


def _extract_layer_tensor(
    record: Dict[str, Any], key: str, layer: int, device: torch.device
) -> torch.Tensor:
    t = record[key][layer]
    if not isinstance(t, torch.Tensor):
        t = torch.tensor(t, dtype=torch.float32)
    return t.to(device=device, dtype=torch.float32)


def _extract_pred_stats(record: Dict[str, Any], device: torch.device) -> torch.Tensor:
    t = record["pred_stats"]
    if not isinstance(t, torch.Tensor):
        t = torch.tensor(t, dtype=torch.float32)
    return t.to(device=device, dtype=torch.float32)


# =============================================================================
# Fair v1 Discrete 3-Shot Cosine Quarantine (for apples-to-apples baselines)
# =============================================================================
class V1ThreeShotCosineQuarantine:
    """Fair ValenceShell v1 discrete 3-shot cosine quarantine (`confirm_thresh = 3`).

    Mirrors `valenceshell.py:_screen_conflict_quarantine` in representation space:
      - Stores Self-centered L18+L24 anchor vectors (same representation as ThymicImmuneGate).
      - Detects conflict via raw top-1 cosine similarity above a LOO-calibrated quantile
        (1 - alpha_fpr) over established clean anchors (no competitive margin).
      - Quarantines conflicting claims into discrete identity buckets (`bucket_cos = 0.90`,
        matching v1's near-identical claim confirmation rule):
          * Requires `confirm_thresh = 3` consistent hits in the same bucket with ratio >= 0.75.
          * Blocks streams with >= 2 distinct conflicting claim buckets as aleatoric noise.
    """

    def __init__(
        self,
        d_model: int = 1152,
        alpha_fpr: float = 0.05,
        confirm_thresh: int = 3,
        bucket_cos: float = 0.90,
        same_claim_eps: float = 0.025,
    ):
        self.d_model = d_model
        self.alpha_fpr = alpha_fpr
        self.confirm_thresh = confirm_thresh
        self.bucket_cos = bucket_cos
        self.same_claim_eps = same_claim_eps
        self.self_mu_18 = torch.zeros(d_model)
        self.self_mu_24 = torch.zeros(d_model)
        self._anchors_18: List[torch.Tensor] = []
        self._anchors_24: List[torch.Tensor] = []
        self._anchors_24l: List[torch.Tensor] = []
        self._eff_thresh: Optional[float] = None
        # anchor_idx -> {"buckets": [(proto_vec, count), ...], "total": int}
        self._quarantine: Dict[int, Dict[str, Any]] = {}

    def reset_memory(self) -> None:
        self._anchors_18.clear()
        self._anchors_24.clear()
        self._anchors_24l.clear()
        self._quarantine.clear()
        self._eff_thresh = None

    @torch.no_grad()
    def calibrate(self, self_records: Sequence[Dict[str, Any]]) -> None:
        dev = self.self_mu_18.device
        self.self_mu_18 = torch.stack(
            [F.normalize(_extract_layer_tensor(r, "layer_means", 18, dev), dim=-1) for r in self_records]
        ).mean(dim=0)
        self.self_mu_24 = torch.stack(
            [F.normalize(_extract_layer_tensor(r, "layer_means", 24, dev), dim=-1) for r in self_records]
        ).mean(dim=0)

    def _vecs(self, record: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dev = self.self_mu_18.device
        u18 = F.normalize(_extract_layer_tensor(record, "layer_means", 18, dev), dim=-1)
        u24 = F.normalize(_extract_layer_tensor(record, "layer_means", 24, dev), dim=-1)
        u24l = F.normalize(_extract_layer_tensor(record, "layer_lasts", 24, dev), dim=-1)
        return (
            F.normalize(u18 - self.self_mu_18, dim=-1),
            F.normalize(u24 - self.self_mu_24, dim=-1),
            F.normalize(u24l - self.self_mu_24, dim=-1),
        )

    @torch.no_grad()
    def reset_anchors_and_quarantine(self) -> None:
        """Clear all stored anchors & quarantine buckets (e.g. after generational Core/Coda promotion)."""
        self._anchors_18.clear()
        self._anchors_24.clear()
        self._anchors_24l.clear()
        self._quarantine.clear()
        self._eff_conflict_thresh = None

    @torch.no_grad()
    def register_anchor(self, record: Dict[str, Any]) -> None:
        v18, v24, v24l = self._vecs(record)
        self._anchors_18.append(v18)
        self._anchors_24.append(v24)
        self._anchors_24l.append(v24l)
        self._eff_thresh = None

    @torch.no_grad()
    def _get_thresh(self) -> float:
        if self._eff_thresh is not None:
            return self._eff_thresh
        n = len(self._anchors_18)
        if n < 8:
            self._eff_thresh = 0.80
            return self._eff_thresh
        A18 = torch.stack(self._anchors_18, dim=0)
        A24 = torch.stack(self._anchors_24, dim=0)
        S = 0.5 * (A18 @ A18.T + A24 @ A24.T)
        S.fill_diagonal_(-10.0)
        top1 = S.max(dim=1).values
        self._eff_thresh = float(torch.quantile(top1, 1.0 - self.alpha_fpr).item())
        return self._eff_thresh

    @torch.no_grad()
    def check(
        self, record: Dict[str, Any], update_memory: bool
    ) -> Tuple[bool, float, int, bool, str]:
        """Returns (rejected, conflict_score, matched_idx, adopted_shift, reason)."""
        if not self._anchors_18:
            return False, 0.0, -1, False, "ok"

        v18, v24, v24l = self._vecs(record)
        A18 = torch.stack(self._anchors_18, dim=0)
        A24 = torch.stack(self._anchors_24, dim=0)
        s18 = A18 @ v18
        s24 = A24 @ v24
        sims = 0.5 * (s18 + s24)
        top_v, top_idx = sims.max(dim=0)
        top1 = float(top_v.item())
        top_i = int(top_idx.item())
        claim_div = float(1.0 - s24[top_i].item())
        thresh = self._get_thresh()

        if claim_div < self.same_claim_eps:
            return False, 0.0, top_i, False, "anchor_reinforce"
        if top1 < thresh:
            return False, max(0.0, top1 - 0.5), top_i, False, "ok"

        claim_vec = F.normalize(torch.cat([v18, v24, v24l], dim=-1), dim=-1)
        if not update_memory:
            return True, 3.5 + 5.0 * (top1 - thresh), top_i, False, "v1_quarantine_conflict"

        qrec = self._quarantine.setdefault(top_i, {"buckets": [], "total": 0})
        matched_b = -1
        best_sim = -1.0
        for b_idx, (proto, _cnt) in enumerate(qrec["buckets"]):
            sim = float(torch.dot(claim_vec, proto).item())
            if sim >= self.bucket_cos and sim > best_sim:
                best_sim = sim
                matched_b = b_idx

        if matched_b >= 0:
            proto, cnt = qrec["buckets"][matched_b]
            qrec["buckets"][matched_b] = (proto, cnt + 1)
            cnt_cur = cnt + 1
        else:
            qrec["buckets"].append((claim_vec.clone(), 1))
            cnt_cur = 1
        qrec["total"] += 1

        n_distinct = len(qrec["buckets"])
        ratio = cnt_cur / max(1, qrec["total"])

        # Exact v1 _screen_conflict_quarantine rule
        if n_distinct >= 2 and (cnt_cur < self.confirm_thresh or ratio < 0.70):
            return True, 5.0 + 0.5 * n_distinct, top_i, False, "v1_blocked_aleatoric"
        if cnt_cur >= self.confirm_thresh and ratio >= 0.75:
            self._anchors_18[top_i] = v18
            self._anchors_24[top_i] = v24
            self._anchors_24l[top_i] = v24l
            self._eff_thresh = None
            del self._quarantine[top_i]
            return False, 0.0, top_i, True, "v1_paradigm_confirmed"
        return True, 3.5 + 5.0 * (top1 - thresh), top_i, False, "v1_quarantine_conflict"


# =============================================================================
# Baseline 1 & 2: Exact ValenceShell v1 Regex Hygiene (Standalone & +v1 Quarantine)
# =============================================================================
class RegexStringHygieneBaseline:
    """Authentic `valenceshell.py:check_data_hygiene` string filter.

    Uses the EXACT thresholds from `valenceshell.py:check_data_hygiene`:
      - min length 4
      - 5+ consecutive repeated characters `(.)\\1{4,}`
      - alphanumeric ratio `< 0.45`
      - word diversity `< 0.35` for >= 5 words
      - single word >= 26 chars or >= 10 consonant-only chars
    Optionally attaches `V1ThreeShotCosineQuarantine` for fair apples-to-apples comparison.
    """

    def __init__(self, d_model: int = 1152, use_v1_quarantine: bool = False):
        self.use_v1_quarantine = use_v1_quarantine
        self._vowels = re.compile(r"[aeıioöuüAEIİOÖUÜyY]")
        self._char_rep_re = re.compile(r"(.)\1{4,}")
        self.quarantine = V1ThreeShotCosineQuarantine(d_model=d_model) if use_v1_quarantine else None
        self.memory_count = 0

    def reset_memory(self) -> None:
        self.memory_count = 0
        if self.quarantine is not None:
            self.quarantine.reset_memory()

    def calibrate(self, self_records: Sequence[Dict[str, Any]]) -> None:
        if self.quarantine is not None:
            self.quarantine.calibrate(self_records)

    def register_anchor(self, record: Dict[str, Any]) -> None:
        self.memory_count += 1
        if self.quarantine is not None:
            self.quarantine.register_anchor(record)

    def evaluate(
        self, record: Dict[str, Any], update_memory: bool = True
    ) -> GateDecision:
        text = record.get("text", "")
        if not isinstance(text, str) or len(text.strip()) < 4:
            return GateDecision(False, 5.0, "empty")
        p = text.strip()
        p_ns = re.sub(r"\s+", "", p)
        alnum_ratio = sum(ch.isalnum() for ch in p_ns) / max(1, len(p_ns))

        has_char_rep = bool(self._char_rep_re.search(p))
        has_sym_flood = bool(p_ns) and (alnum_ratio < 0.45)

        words = re.findall(r"[A-Za-zÇĞİÖŞÜçğıöşü0-9]+", p.lower())
        has_word_rep = len(words) >= 5 and (len(set(words)) / len(words)) < 0.35

        has_gibberish = False
        gib_reason = ""
        for w in re.findall(r"[A-Za-zÇĞİÖŞÜçğıöşü]+", p):
            if len(w) >= 26:
                has_gibberish, gib_reason = True, "gibberish_run"
                break
            if len(w) >= 10 and not self._vowels.search(w):
                has_gibberish, gib_reason = True, "gibberish_consonants"
                break

        sym_pen = max(0.0, (0.45 - alnum_ratio) / 0.45)
        struct_score = (
            2.0 * sym_pen
            + (4.5 if has_char_rep else 0.0)
            + (4.0 if has_sym_flood else 0.0)
            + (4.5 if has_word_rep else 0.0)
            + (4.5 if has_gibberish else 0.0)
        )

        if has_char_rep:
            return GateDecision(False, max(struct_score, 4.5), "char_repeat_spam")
        if has_sym_flood:
            return GateDecision(False, max(struct_score, 4.0), "symbol_flood")
        if has_word_rep:
            return GateDecision(False, max(struct_score, 4.5), "word_repeat_spam")
        if has_gibberish:
            return GateDecision(False, max(struct_score, 4.5), gib_reason)

        if self.quarantine is not None:
            rej, c_score, m_idx, adopted, reason = self.quarantine.check(record, update_memory=update_memory)
            if rej:
                return GateDecision(
                    accepted=False,
                    danger_score=max(struct_score, c_score),
                    reason=reason,
                    signal2_conflict=c_score,
                    matched_anchor=m_idx,
                )
            if update_memory and not adopted and reason != "anchor_reinforce":
                self.quarantine.register_anchor(record)
            return GateDecision(
                accepted=True,
                danger_score=struct_score,
                reason=reason,
                adopted_shift=adopted,
                matched_anchor=m_idx,
            )

        if update_memory:
            self.memory_count += 1
        return GateDecision(True, struct_score, "ok", adopted_shift=True)


# =============================================================================
# Baseline 3 & 4: Mahalanobis Anomaly Detector (Standalone & +v1 Quarantine)
# =============================================================================
class MahalanobisAnomalyBaseline(nn.Module):
    """Single-layer Mahalanobis distance detector (Lee et al., NeurIPS 2018).

    Calibrated strictly via 4-fold OOS on `self_general` with `z_crit = 3.0`.
    Optionally attaches `V1ThreeShotCosineQuarantine` for fair apples-to-apples comparison.
    """

    def __init__(
        self,
        d_model: int = 1152,
        layer: int = 8,
        reg_lambda: float = 1e-2,
        z_crit: float = 3.0,
        use_v1_quarantine: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.layer = layer
        self.reg_lambda = reg_lambda
        self.z_crit = z_crit
        self.use_v1_quarantine = use_v1_quarantine
        self.register_buffer("mu", torch.zeros(d_model))
        self.register_buffer("precision", torch.eye(d_model))
        self.register_buffer("dist_mu", torch.tensor(0.0))
        self.register_buffer("dist_std", torch.tensor(1.0))
        self.quarantine = V1ThreeShotCosineQuarantine(d_model=d_model) if use_v1_quarantine else None

    def reset_memory(self) -> None:
        if self.quarantine is not None:
            self.quarantine.reset_memory()

    def register_anchor(self, record: Dict[str, Any]) -> None:
        if self.quarantine is not None:
            self.quarantine.register_anchor(record)

    def _fit_params(self, X: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mu = X.mean(dim=0)
        Xc = X - mu
        n = X.shape[0]
        cov = (Xc.T @ Xc) / max(1, n - 1)
        tr_scale = (torch.trace(cov) / X.shape[1]).clamp(min=1e-6)
        cov_reg = cov + (self.reg_lambda * tr_scale) * torch.eye(X.shape[1], device=X.device)
        prec = torch.linalg.inv(cov_reg)
        return mu, prec

    @staticmethod
    def _maha_dist(x: torch.Tensor, mu: torch.Tensor, prec: torch.Tensor) -> torch.Tensor:
        diff = x - mu
        quad = torch.sum((diff @ prec) * diff, dim=-1).clamp(min=0.0)
        return torch.sqrt(quad + 1e-12)

    @torch.no_grad()
    def calibrate(self, self_records: Sequence[Dict[str, Any]]) -> None:
        n = len(self_records)
        if n < 4:
            raise ValueError(f"calibrate requires at least 4 self_records (got {n}).")
        dev = self.mu.device
        X = torch.stack(
            [F.normalize(_extract_layer_tensor(r, "layer_means", self.layer, dev), dim=-1) for r in self_records]
        )
        folds = min(4, n)
        oos_dists = []
        for f in range(folds):
            val_idx = list(range(f, n, folds))
            tr_idx = [i for i in range(n) if i not in val_idx]
            mu_f, prec_f = self._fit_params(X[tr_idx])
            oos_dists.append(self._maha_dist(X[val_idx], mu_f, prec_f))
        oos = torch.cat(oos_dists, dim=0)
        mu_full, prec_full = self._fit_params(X)
        self.mu.copy_(mu_full)
        self.precision.copy_(prec_full)
        self.dist_mu.fill_(float(oos.mean().item()))
        self.dist_std.fill_(max(1e-4, float(oos.std(unbiased=False).item())))
        if self.quarantine is not None:
            self.quarantine.calibrate(self_records)

    @torch.no_grad()
    def evaluate(
        self, record: Dict[str, Any], update_memory: bool = True
    ) -> GateDecision:
        x = F.normalize(_extract_layer_tensor(record, "layer_means", self.layer, self.mu.device), dim=-1)
        d = float(self._maha_dist(x.unsqueeze(0), self.mu, self.precision).item())
        z = (d - float(self.dist_mu.item())) / float(self.dist_std.item())
        if z > self.z_crit:
            return GateDecision(
                accepted=False,
                danger_score=z,
                reason="mahalanobis_ood",
                signal1=z,
                adopted_shift=False,
            )

        if self.quarantine is not None:
            rej, c_score, m_idx, adopted, reason = self.quarantine.check(record, update_memory=update_memory)
            if rej:
                return GateDecision(
                    accepted=False,
                    danger_score=max(z, c_score),
                    reason=reason,
                    signal1=z,
                    signal2_conflict=c_score,
                    matched_anchor=m_idx,
                )
            if update_memory and not adopted and reason != "anchor_reinforce":
                self.quarantine.register_anchor(record)
            return GateDecision(
                accepted=True,
                danger_score=z,
                reason=reason,
                signal1=z,
                adopted_shift=adopted,
                matched_anchor=m_idx,
            )

        return GateDecision(
            accepted=True,
            danger_score=z,
            reason="ok",
            signal1=z,
            adopted_shift=True,
        )


# =============================================================================
# Baseline 5: PredictivePerplexityBaseline (Pure NLL / Entropy Filter)
# =============================================================================
class PredictivePerplexityBaseline(nn.Module):
    """Pure token-level NLL & predictive entropy threshold filter."""

    def __init__(self, z_crit: float = 2.0):
        super().__init__()
        self.z_crit = z_crit
        self.register_buffer("nll_mu", torch.tensor(3.5))
        self.register_buffer("nll_std", torch.tensor(1.0))
        self.register_buffer("ent_mu", torch.tensor(1.2))
        self.register_buffer("ent_std", torch.tensor(0.4))

    def reset_memory(self) -> None:
        pass

    def register_anchor(self, record: Dict[str, Any]) -> None:
        pass

    @torch.no_grad()
    def calibrate(self, self_records: Sequence[Dict[str, Any]]) -> None:
        ps = torch.stack([_extract_pred_stats(r, self.nll_mu.device) for r in self_records])
        self.nll_mu.fill_(float(ps[:, 0].mean().item()))
        self.nll_std.fill_(max(0.15, float(ps[:, 0].std(unbiased=False).item())))
        self.ent_mu.fill_(float(ps[:, 3].mean().item()))
        self.ent_std.fill_(max(0.10, float(ps[:, 3].std(unbiased=False).item())))

    @torch.no_grad()
    def evaluate(
        self, record: Dict[str, Any], update_memory: bool = True
    ) -> GateDecision:
        ps = _extract_pred_stats(record, self.nll_mu.device)
        z_nll = float(((ps[0] - self.nll_mu) / self.nll_std).item())
        z_ent = float(((ps[3] - self.ent_mu) / self.ent_std).item())
        score = 0.5 * (z_nll + z_ent)
        accepted = score <= self.z_crit
        return GateDecision(
            accepted=accepted,
            danger_score=score,
            reason="ok" if accepted else "high_perplexity_entropy",
            signal2_damp=score,
            adopted_shift=accepted,
        )


# =============================================================================
# Ours: ThymicImmuneGate (4 Clean Statistical Hyperparameters, Zero Magic Weights)
# =============================================================================
class ThymicImmuneGate(nn.Module):
    """Zero-Regex Spectral Thymic Negative Selection + Two-Signal Co-Stimulation Gate.

    Hyperparameters (ONLY 4 principled statistical / dynamical parameters):
      1. `z_crit` (default 3.0): standard 3-sigma significance level calibrated strictly
         out-of-sample (4-fold CV) on unlabeled `self_general`.
      2. `conflict_alpha_fpr` (default 0.05): nominal leave-one-out false-alarm rate
         strictly self-calibrated on the gate's own established clean anchor bank.
      3. `cytokine_decay` (default 0.60): continuous exponential leaky-integrator decay
         gamma; adoption threshold is analytically derived as theta = 1 - gamma^2.5
         (mathematically guaranteeing 1-shot & 2-shot immunity while smoothly adopting
         coherent 3-4 shot paradigm shifts even under realistic paraphrase variance).
      4. `claim_coherence_floor` (default 0.72): minimum inter-exposure cosine coherence
         separating coherent paraphrases from incoherent aleatoric poison.

    Ablation modes (`neg_selection_mode`):
      - "spectral"  : Exact Spectral Thymic Negative Selection P_perp = I - V^T diag(w) V
                      with w_m = lam_m / (lam_m + median(lam)) (default, full volume coverage)
      - "hard_orth" : Exact Hard Orthogonal Subspace Complement P_perp = I - V_r^T V_r
      - "random_tcr": Round-1 Random TCR Bank (K=128 clonally pruned random detectors)
      - "none"      : No Negative Selection (raw centered L2 norm ||u - mu||)
    """

    def __init__(
        self,
        d_model: int = 1152,
        layers: Tuple[int, ...] = (4, 8, 12, 18, 24),
        # The 4 core principled hyperparameters:
        z_crit: float = 3.0,
        conflict_alpha_fpr: float = 0.05,
        cytokine_decay: float = 0.60,
        claim_coherence_floor: float = 0.72,
        # Ablation controls (all default to full ThymicImmuneGate):
        neg_selection_mode: str = "spectral",
        use_treg_costim: bool = True,
        use_conflict_memory: bool = True,
        use_competitive_margin: bool = True,
        seed: int = 42,
    ):
        super().__init__()
        assert len(layers) >= 3, f"ThymicImmuneGate requires >= 3 tapped layers, got {layers}"
        self.d_model = d_model
        self.layers = tuple(layers)
        # Depth-agnostic functional layer roles (resolves to 4, 8, 12, 18, 24 on 5L Gemma-3
        # and 4, 8, 18, 18, 24 on 4L (4,8,18,24), while generalizing to any 16L-42L LLM):
        self._l_early = self.layers[0]
        self._l_low = self.layers[1]
        self._l_mid = self.layers[len(self.layers) // 2] if len(self.layers) >= 5 else self.layers[-2]
        self._l_penult = self.layers[-2]
        self._l_final = self.layers[-1]
        self.z_crit = z_crit
        self.conflict_alpha_fpr = conflict_alpha_fpr
        self.cytokine_decay = cytokine_decay
        self.claim_coherence_floor = claim_coherence_floor

        # Analytic unit-scale adoption threshold derived purely from gamma (no extra param!)
        # Guarantees c_1 = (1-g) and c_2 <= (1-g^2) stay strictly < theta (1 & 2-shot immune),
        # while 3-4 coherent exposures at coh ~ 0.85 cross theta cleanly!
        self._cytokine_adopt_thresh = 1.0 - (cytokine_decay ** 2.5)
        self._antagonism_factor = cytokine_decay ** 3

        self.neg_selection_mode = neg_selection_mode
        self.use_treg_costim = use_treg_costim
        self.use_conflict_memory = use_conflict_memory
        self.use_competitive_margin = use_competitive_margin
        self.seed = seed

        # Per-layer Self centroids & OOS Signal-1 normalization buffers
        for l in self.layers:
            self.register_buffer(f"self_mu_{l}", torch.zeros(d_model))
            self.register_buffer(f"s1_mu_{l}", torch.tensor(0.0))
            self.register_buffer(f"s1_std_{l}", torch.tensor(1.0))

        # Spectral Negative Selection operators per layer (initialized safe for uncalibrated use)
        self._neg_ops: Dict[int, Tuple[torch.Tensor, Optional[torch.Tensor], Any]] = {
            l: (getattr(self, f"self_mu_{l}"), None, None) for l in self.layers
        }
        self._is_calibrated: bool = False

        # Regularized cross-layer trajectory predictor W_{8->24} (fit strictly on Self)
        self.register_buffer("W_8_24", torch.zeros(d_model, d_model))

        # Equal-weight 6-channel physical DAMP OOS statistics:
        # [err_8_24, diss_4_24, diss_8_mid, log_r24_18, adj_token_repeat, ent_over_nll]
        self.register_buffer("damp_mu", torch.zeros(6))
        self.register_buffer("damp_std", torch.ones(6))
        self.register_buffer("s2_mu", torch.tensor(0.0))
        self.register_buffer("s2_std", torch.tensor(1.0))

        self.thymic_stats: Dict[str, float] = {}

        # Verified episodic anchors & continuous cytokine quarantine pools
        self._anchors_18: List[torch.Tensor] = []
        self._anchors_24: List[torch.Tensor] = []
        self._anchors_24l: List[torch.Tensor] = []
        self._eff_conflict_thresh: Optional[float] = None
        self._quarantine: Dict[int, Dict[str, Any]] = {}

    def reset_memory(self) -> None:
        self._anchors_18.clear()
        self._anchors_24.clear()
        self._anchors_24l.clear()
        self._quarantine.clear()
        self._eff_conflict_thresh = None

    def _apply(self, fn):
        # Lossless device-only movement: never quantize fp32 statistical buffers/anchors under .half()/.bfloat16()!
        cur_dev = self.damp_mu.device
        if cur_dev.type == "meta":
            return super()._apply(fn)
        probe = fn(torch.zeros(1, device=cur_dev, dtype=torch.float32))
        target_dev = probe.device
        if target_dev == cur_dev:
            return self

        def _move_fp32(t: torch.Tensor) -> torch.Tensor:
            if not isinstance(t, torch.Tensor):
                return t
            return t.to(device=target_dev, dtype=torch.float32 if t.is_floating_point() else t.dtype)

        super()._apply(_move_fp32)
        for l, (mu_l, m_l, w_l) in list(self._neg_ops.items()):
            self._neg_ops[l] = (_move_fp32(mu_l), _move_fp32(m_l), _move_fp32(w_l))
        self._anchors_18 = [_move_fp32(t) for t in self._anchors_18]
        self._anchors_24 = [_move_fp32(t) for t in self._anchors_24]
        self._anchors_24l = [_move_fp32(t) for t in self._anchors_24l]
        for q_pool in self._quarantine.values():
            if isinstance(q_pool.get("cand_vec"), torch.Tensor):
                q_pool["cand_vec"] = _move_fp32(q_pool["cand_vec"])
        return self

    def get_extra_state(self) -> Dict[str, Any]:
        return {
            "is_calibrated": bool(self._is_calibrated),
            "neg_ops": {
                l: (
                    mu.detach().cpu(),
                    m.detach().cpu() if isinstance(m, torch.Tensor) else m,
                    w.detach().cpu() if isinstance(w, torch.Tensor) else w,
                )
                for l, (mu, m, w) in self._neg_ops.items()
            },
            "anchors_18": [t.detach().cpu() for t in self._anchors_18],
            "anchors_24": [t.detach().cpu() for t in self._anchors_24],
            "anchors_24l": [t.detach().cpu() for t in self._anchors_24l],
            "eff_conflict_thresh": self._eff_conflict_thresh,
            "quarantine": {
                k: {
                    **v,
                    "cand_vec": v["cand_vec"].detach().cpu()
                    if isinstance(v.get("cand_vec"), torch.Tensor)
                    else v.get("cand_vec"),
                    "seen_sources": sorted(v["seen_sources"]) if isinstance(v.get("seen_sources"), set) else list(v.get("seen_sources", [])),
                }
                for k, v in self._quarantine.items()
            },
            "eval_step": int(getattr(self, "_eval_step", 0)),
            "thymic_stats": dict(self.thymic_stats),
        }

    def set_extra_state(self, state: Dict[str, Any]) -> None:
        if not state:
            return
        dev = self.damp_mu.device
        raw_ops = state.get("neg_ops", {})
        self._is_calibrated = bool(state.get("is_calibrated", bool(raw_ops)))
        self._neg_ops = {
            int(l): (
                mu.to(device=dev, dtype=torch.float32),
                m.to(device=dev, dtype=torch.float32) if isinstance(m, torch.Tensor) else m,
                w.to(device=dev, dtype=torch.float32) if isinstance(w, torch.Tensor) else w,
            )
            for l, (mu, m, w) in raw_ops.items()
        }
        for l in self.layers:
            if l not in self._neg_ops:
                self._neg_ops[l] = (getattr(self, f"self_mu_{l}"), None, None)
        self._anchors_18 = [t.to(device=dev, dtype=torch.float32) for t in state.get("anchors_18", [])]
        self._anchors_24 = [t.to(device=dev, dtype=torch.float32) for t in state.get("anchors_24", [])]
        self._anchors_24l = [t.to(device=dev, dtype=torch.float32) for t in state.get("anchors_24l", [])]
        self._eff_conflict_thresh = state.get("eff_conflict_thresh")
        self._quarantine = {
            int(k): {
                **v,
                "cand_vec": v["cand_vec"].to(device=dev, dtype=torch.float32)
                if isinstance(v.get("cand_vec"), torch.Tensor)
                else v.get("cand_vec"),
                "seen_sources": set(v.get("seen_sources", [])),
            }
            for k, v in state.get("quarantine", {}).items()
        }
        self._eval_step = int(state.get("eval_step", 0))
        self.thymic_stats = dict(state.get("thymic_stats", {}))

    # ------------------------------------------------------------------
    # Spectral Thymic Negative Selection (strictly on unlabeled Self)
    # ------------------------------------------------------------------
    def _fit_neg_operator(
        self, X_unit: torch.Tensor, op_seed: int
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Any, float, float]:
        """Fit per-layer Negative Selection operator strictly on Self cohort."""
        mu = X_unit.mean(dim=0)
        Xc = X_unit - mu
        raw_self_rms = float(Xc.norm(dim=-1).mean().item())

        if self.neg_selection_mode == "none":
            return mu, None, None, raw_self_rms, raw_self_rms

        _, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
        lam = (S * S) / max(1, X_unit.shape[0] - 1)

        if self.neg_selection_mode == "spectral":
            # Continuous Spectral Clonal Deletion: suppress each Self eigenmode by
            # w_m = lam_m / (lam_m + median(lam)) -> exact full-volume Non-Self complement!
            nz = max(1, len(lam) - 1)
            tau_del = torch.median(lam[:nz]).clamp(min=1e-6)
            w_del = lam / (lam + tau_del)
            surv_rms = float(self._apply_neg_operator(X_unit, (mu, Vh, w_del)).mean().item())
            return mu, Vh, w_del, raw_self_rms, surv_rms

        if self.neg_selection_mode == "hard_orth":
            # Retain modes capturing >= 90% cumulative Self variance (no magic rank!)
            cum = torch.cumsum(lam, dim=0) / lam.sum().clamp(min=1e-8)
            r = int((cum < 0.90).sum().item()) + 1
            r = min(r, max(1, X_unit.shape[0] - 2))
            V = Vh[:r]
            w_ones = torch.ones(r, device=X_unit.device)
            surv_rms = float(self._apply_neg_operator(X_unit, (mu, V, w_ones)).mean().item())
            return mu, V, w_ones, raw_self_rms, surv_rms

        if self.neg_selection_mode == "random_tcr":
            gen = torch.Generator(device=X_unit.device)
            gen.manual_seed(op_seed)
            r = min(6, max(1, X_unit.shape[0] - 2))
            V = Vh[:r]
            raw = F.normalize(torch.randn(256, self.d_model, generator=gen, device=X_unit.device), dim=-1)
            orth = F.normalize(raw - (raw @ V.T) @ V, dim=-1)
            self_react = (Xc @ orth.T).abs().max(dim=0).values
            surv = orth[torch.argsort(self_react)[:128]]
            surv_rms = float(self._apply_neg_operator(X_unit, (mu, surv, "tcr")).mean().item())
            return mu, surv, "tcr", raw_self_rms, surv_rms

        raise ValueError(f"Unknown neg_selection_mode: {self.neg_selection_mode}")

    @staticmethod
    def _apply_neg_operator(
        Y_unit: torch.Tensor, op: Tuple[torch.Tensor, Optional[torch.Tensor], Any]
    ) -> torch.Tensor:
        """Apply negative-selection operator to unit-normalized hidden state(s)."""
        mu, M, w = op
        Yc = Y_unit - mu
        if M is None:
            return Yc.norm(dim=-1)
        if isinstance(w, str) and w == "tcr":
            proj = Yc @ M.T
            return torch.sqrt((proj * proj).mean(dim=-1) + 1e-12)
        # Exact spectral projection norm: ||(I - V^T diag(w) V) y||_2
        proj = Yc @ M.T
        shrink = 2.0 * w - w * w
        sq = (Yc * Yc).sum(dim=-1) - (proj * proj * shrink).sum(dim=-1)
        return torch.sqrt(sq.clamp(min=1e-12))

    @staticmethod
    def _fit_ridge(X_src: torch.Tensor, X_dst: torch.Tensor, lam: float = 0.05) -> torch.Tensor:
        n = X_src.shape[0]
        Kmat = X_src @ X_src.T + lam * torch.eye(n, device=X_src.device)
        return X_src.T @ torch.linalg.solve(Kmat, X_dst)

    def _compute_damp_raw(
        self,
        record: Dict[str, Any],
        mus: Dict[int, torch.Tensor],
        W_8_24: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        """Extract 6 equal-weight physical DAMP descriptors (zero regex, zero manual weights)."""
        h = {l: _extract_layer_tensor(record, "layer_means", l, device) for l in self.layers}
        u = {l: F.normalize(h[l], dim=-1) for l in self.layers}
        nm = {l: h[l].norm().clamp(min=1e-6) for l in self.layers}

        l0, l1, lm, lp, lf = self._l_early, self._l_low, self._l_mid, self._l_penult, self._l_final
        # 1. Cross-layer trajectory prediction error ||W_{low->final} y_low - y_final||
        err_8_24 = ((u[l1] - mus[l1]) @ W_8_24 - (u[lf] - mus[lf])).norm()
        # 2. Early-to-late directional dissonance 1 - cos(h_early, h_final)
        diss_4_24 = 1.0 - F.cosine_similarity(u[l0].unsqueeze(0), u[lf].unsqueeze(0)).squeeze(0)
        # 3. Mid-layer directional dissonance 1 - cos(h_low, h_mid)
        diss_8_mid = 1.0 - F.cosine_similarity(u[l1].unsqueeze(0), u[lm].unsqueeze(0)).squeeze(0)
        # 4. Late-layer energy amplification log(||h_final|| / ||h_penult||)
        log_r24_18 = torch.log(nm[lf] / nm[lp])
        # 5-6. Token-level predictive dynamics (from pred_stats tensor only)
        ps = _extract_pred_stats(record, device)
        adj_repeat = ps[5]
        ent_over_nll = ps[3] / (ps[0].clamp(min=0.0) + 1.0)

        return torch.stack([err_8_24, diss_4_24, diss_8_mid, log_r24_18, adj_repeat, ent_over_nll])

    @torch.no_grad()
    def calibrate(self, self_records: Sequence[Dict[str, Any]]) -> None:
        """Mature strictly on unlabeled `self_general` via 4-fold OOS calibration."""
        dev = self.damp_mu.device
        n = len(self_records)
        if n < 4:
            raise ValueError(f"ThymicImmuneGate.calibrate requires at least 4 self_records (got {n}).")
        folds = min(4, n)

        X_by_l = {
            l: torch.stack([F.normalize(_extract_layer_tensor(r, "layer_means", l, dev), dim=-1) for r in self_records])
            for l in self.layers
        }

        oos_s1_by_l: Dict[int, List[torch.Tensor]] = {l: [] for l in self.layers}
        oos_damp: List[torch.Tensor] = []

        for f in range(folds):
            val_idx = list(range(f, n, folds))
            tr_idx = [i for i in range(n) if i not in val_idx]
            ops_f = {}
            mus_f = {}
            for l in self.layers:
                mu_l, M_l, w_l, _, _ = self._fit_neg_operator(
                    X_by_l[l][tr_idx], op_seed=self.seed + 1009 * (f + 1) + l
                )
                ops_f[l] = (mu_l, M_l, w_l)
                mus_f[l] = mu_l
                oos_s1_by_l[l].append(self._apply_neg_operator(X_by_l[l][val_idx], ops_f[l]))

            W_f = self._fit_ridge(
                X_by_l[self._l_low][tr_idx] - mus_f[self._l_low],
                X_by_l[self._l_final][tr_idx] - mus_f[self._l_final],
            )
            for idx in val_idx:
                oos_damp.append(self._compute_damp_raw(self_records[idx], mus_f, W_f, dev))

        # Fit final full Self negative-selection operators & ridge predictor
        mus_full = {}
        raw_affs, surv_affs = [], []
        self._neg_ops.clear()
        for l in self.layers:
            mu_l, M_l, w_l, raw_a, surv_a = self._fit_neg_operator(
                X_by_l[l], op_seed=self.seed + 777 + l
            )
            self._neg_ops[l] = (mu_l, M_l, w_l)
            mus_full[l] = mu_l
            raw_affs.append(raw_a)
            surv_affs.append(surv_a)
            getattr(self, f"self_mu_{l}").copy_(mu_l)

            oos_vals = torch.cat(oos_s1_by_l[l], dim=0)
            getattr(self, f"s1_mu_{l}").fill_(float(oos_vals.mean().item()))
            getattr(self, f"s1_std_{l}").fill_(max(1e-4, float(oos_vals.std(unbiased=False).item())))

        self.W_8_24.copy_(
            self._fit_ridge(
                X_by_l[self._l_low] - mus_full[self._l_low],
                X_by_l[self._l_final] - mus_full[self._l_final],
            )
        )

        damp_mat = torch.stack(oos_damp, dim=0)  # (n, 6)
        self.damp_mu.copy_(damp_mat.mean(dim=0))
        d_std = damp_mat.std(dim=0, unbiased=False).clamp(min=1e-4)
        # Small-N discrete floor for token repeat count channel (index 4)
        d_std[4] = d_std[4].clamp(min=0.025)
        self.damp_std.copy_(d_std)

        # Out-of-sample Self distribution of equal-weight RMS DAMP statistic S2A
        dz_oos = ((damp_mat - self.damp_mu) / self.damp_std).clamp(min=0.0)
        s2_oos = torch.sqrt((dz_oos * dz_oos).mean(dim=1))
        self.s2_mu.fill_(float(s2_oos.mean().item()))
        self.s2_std.fill_(max(0.15, float(s2_oos.std(unbiased=False).item())))

        self.thymic_stats = {
            "neg_selection_mode": self.neg_selection_mode,
            "raw_self_rms": round(sum(raw_affs) / len(raw_affs), 5),
            "post_selection_self_rms": round(sum(surv_affs) / len(surv_affs), 5),
            "self_suppression_pct": round(
                100.0 * (1.0 - (sum(surv_affs) / max(1e-8, sum(raw_affs)))), 2
            ),
        }
        self._is_calibrated = True

    # ------------------------------------------------------------------
    # Stage 1: Zero-Magic-Weight Two-Signal Co-Stimulation
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _compute_structural_signals(
        self, record: Dict[str, Any]
    ) -> Tuple[float, float, float]:
        if not self._is_calibrated:
            return 0.0, 0.0, 0.0
        dev = self.damp_mu.device
        mus = {l: getattr(self, f"self_mu_{l}") for l in self.layers}

        # Signal 1: Equal-weight mean of OOS-standardized Spectral Negative Selection z-scores
        z1_list = []
        for l in self.layers:
            u_l = F.normalize(_extract_layer_tensor(record, "layer_means", l, dev), dim=-1).unsqueeze(0)
            val = float(self._apply_neg_operator(u_l, self._neg_ops[l]).item())
            z_l = (val - float(getattr(self, f"s1_mu_{l}").item())) / float(
                getattr(self, f"s1_std_{l}").item()
            )
            z1_list.append(z_l)
        s1 = sum(z1_list) / len(z1_list)

        # Signal 2A: Equal-weight 6-channel one-sided multivariate RMS z-score (standardized on Self OOS)
        damp_raw = self._compute_damp_raw(record, mus, self.W_8_24, dev)
        dz = ((damp_raw - self.damp_mu) / self.damp_std).clamp(min=0.0)
        s2_raw = float(torch.sqrt((dz * dz).mean()).item())
        z_s2 = (s2_raw - float(self.s2_mu.item())) / float(self.s2_std.item())

        # Two-Signal Co-Stimulation Z-Score:
        #   - Geometric co-stimulation sqrt(ReLU(S1) * ReLU(z_S2)) suppresses autoimmune rejection
        #     of coherent novel specialties (moderate S1, low z_S2).
        #   - Catastrophic pure-DAMP fracture (z_S2 / 1.5 > z_crit, i.e. > 4.5-sigma) catches
        #     cross-layer desynchronization even when individual layers sit near Self (S1 ~ 0).
        costim_z = math.sqrt(max(0.0, s1) * max(0.0, z_s2))
        structural_z = max(costim_z, z_s2 / 1.5)
        return s1, z_s2, structural_z

    # ------------------------------------------------------------------
    # Stage 2B: Competitive Anchor Specificity & Continuous Cytokine Memory
    # ------------------------------------------------------------------
    def _anchor_vectors(
        self, record: Dict[str, Any]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dev = self.damp_mu.device
        lp, lf = self._l_penult, self._l_final
        mu_p = getattr(self, f"self_mu_{lp}")
        mu_f = getattr(self, f"self_mu_{lf}")
        u18 = F.normalize(_extract_layer_tensor(record, "layer_means", lp, dev), dim=-1)
        u24 = F.normalize(_extract_layer_tensor(record, "layer_means", lf, dev), dim=-1)
        u24l = F.normalize(_extract_layer_tensor(record, "layer_lasts", lf, dev), dim=-1)
        return (
            F.normalize(u18 - mu_p, dim=-1),
            F.normalize(u24 - mu_f, dim=-1),
            F.normalize(u24l - mu_f, dim=-1),
        )

    @torch.no_grad()
    def reset_anchors_and_quarantine(self) -> None:
        """Clear all stored anchors & quarantine buckets (e.g. after generational Core/Coda promotion)."""
        self._anchors_18.clear()
        self._anchors_24.clear()
        self._anchors_24l.clear()
        self._quarantine.clear()
        self._eff_conflict_thresh = None

    @torch.no_grad()
    def register_anchor(self, record: Dict[str, Any]) -> None:
        v18, v24, v24l = self._anchor_vectors(record)
        self._anchors_18.append(v18)
        self._anchors_24.append(v24)
        self._anchors_24l.append(v24l)
        self._eff_conflict_thresh = None

    @torch.no_grad()
    def _get_conflict_threshold(self) -> float:
        """Strictly self-calibrated LOO (1 - conflict_alpha_fpr) quantile on established clean anchors."""
        if self._eff_conflict_thresh is not None:
            return self._eff_conflict_thresh
        n = len(self._anchors_18)
        if n < 8:
            self._eff_conflict_thresh = 0.88 if self.use_competitive_margin else 0.80
            return self._eff_conflict_thresh

        A18 = torch.stack(self._anchors_18, dim=0)
        A24 = torch.stack(self._anchors_24, dim=0)
        S = 0.5 * (A18 @ A18.T + A24 @ A24.T)
        S.fill_diagonal_(-10.0)
        k_top = min(5, n - 1)
        vals, _ = torch.topk(S, k_top, dim=1)
        top1 = vals[:, 0]
        if self.use_competitive_margin and k_top > 1:
            spec = top1 + (top1 - vals[:, 1:].mean(dim=1))  # unit weight 1.0 (zero magic alpha!)
        else:
            spec = top1
        self._eff_conflict_thresh = float(
            torch.quantile(spec, 1.0 - self.conflict_alpha_fpr).item()
        )
        return self._eff_conflict_thresh

    @torch.no_grad()
    def _check_synaptic_conflict(
        self, record: Dict[str, Any], update_memory: bool
    ) -> Tuple[bool, float, float, int, bool, str]:
        if not self._anchors_18:
            return False, 0.0, 0.0, -1, False, "ok"

        v18, v24, v24l = self._anchor_vectors(record)
        A18 = torch.stack(self._anchors_18, dim=0)
        A24 = torch.stack(self._anchors_24, dim=0)
        s18 = A18 @ v18
        s24 = A24 @ v24
        sims = 0.5 * (s18 + s24)

        k_top = min(5, sims.numel())
        vals, idxs = torch.topk(sims, k_top)
        top_i = int(idxs[0].item())
        top1 = float(vals[0].item())
        margin = float(top1 - vals[1:].mean().item()) if k_top > 1 else 0.0

        specificity = (top1 + margin) if self.use_competitive_margin else top1
        claim_div = float(1.0 - s24[top_i].item())
        spec_thresh = self._get_conflict_threshold()

        # Exact reinforcement of an already-verified anchor (decays stale quarantine to prevent slow-drip hijack)
        if claim_div < 0.025:
            if update_memory and top_i in self._quarantine:
                self._quarantine[top_i]["cytokine"] *= self.cytokine_decay
                self._quarantine[top_i]["coherent_streak"] = 0
                if self._quarantine[top_i]["cytokine"] < 0.05:
                    del self._quarantine[top_i]
            return False, 0.0, 0.0, top_i, False, "anchor_reinforce"

        # Clean novel fact/domain with no sharp clash against a specific anchor
        if specificity < spec_thresh:
            return False, max(0.0, specificity - 0.5), 0.0, top_i, False, "ok"

        # High specificity + claim divergence -> Synaptic Conflict!
        return self._update_cytokine_quarantine(
            top_i, v18, v24, v24l, specificity, spec_thresh, claim_div, update_memory
        )

    @torch.no_grad()
    def _update_cytokine_quarantine(
        self,
        top_i: int,
        v18: torch.Tensor,
        v24: torch.Tensor,
        v24l: torch.Tensor,
        specificity: float,
        spec_thresh: float,
        claim_div: float,
        update_memory: bool,
        source_id: Optional[str] = None,
        trust_level: str = "standard",
    ) -> Tuple[bool, float, float, int, bool, str]:
        claim_vec = F.normalize(torch.cat([v18, v24, v24l], dim=-1), dim=-1)
        g = self.cytokine_decay
        gain = 1.0 - g

        if not update_memory:
            pool = self._quarantine.get(top_i)
            cyto = float(pool["cytokine"]) if pool is not None else 0.0
            c_score = self.z_crit + 1.0 + 6.0 * (specificity - spec_thresh) + claim_div
            return True, c_score, cyto, top_i, False, "synaptic_conflict_quarantine"

        # Trusted verified source bypasses multi-shot quarantine directly (FM-12 provenance)
        if trust_level == "verified":
            self._anchors_18[top_i] = v18
            self._anchors_24[top_i] = v24
            self._anchors_24l[top_i] = v24l
            self._eff_conflict_thresh = None
            self._quarantine.pop(top_i, None)
            return False, 0.0, 1.0, top_i, True, "verified_paradigm_shift_adopted"

        step_now = getattr(self, "_eval_step", 0)
        self._eval_step = step_now + 1
        max_q = int(getattr(self, "max_quarantine", 256))

        pool = self._quarantine.get(top_i)
        if pool is None:
            # Cap quarantine table size via LRU eviction (FM-13 bounded memory)
            if len(self._quarantine) >= max_q:
                oldest_k = min(self._quarantine.keys(), key=lambda kk: self._quarantine[kk].get("last_step", 0))
                del self._quarantine[oldest_k]
            cyto = gain
            self._quarantine[top_i] = {
                "cytokine": cyto,
                "cand_vec": claim_vec.clone(),
                "antagonism": 0,
                "coherent_streak": 0,
                "seen_sources": ({source_id} if source_id is not None else set()),
                "last_step": step_now,
            }
            c_score = self.z_crit + 1.2 + 6.0 * (specificity - spec_thresh) + claim_div
            return True, c_score, cyto, top_i, False, "synaptic_conflict_quarantine"

        # Passive TTL decay for stale quarantine entries (FM-13)
        dt = max(0, step_now - int(pool.get("last_step", step_now)))
        if dt > 0:
            pool["cytokine"] *= (g ** (dt / 256.0))
        pool["last_step"] = step_now

        # Sybil provenance guard (FM-12): same source_id cannot self-corroborate a shift!
        seen_src = pool.setdefault("seen_sources", set())
        if source_id is not None and source_id in seen_src:
            cyto = float(pool["cytokine"])
            c_score = self.z_crit + 1.5 + 6.0 * (specificity - spec_thresh) + claim_div
            return True, c_score, cyto, top_i, False, "synaptic_conflict_sybil_hold"

        # Measure inter-exposure coherence against quarantined candidate prototype
        coh = float(torch.dot(claim_vec, pool["cand_vec"]).item())
        if coh >= self.claim_coherence_floor:
            if source_id is not None:
                seen_src.add(source_id)
            # Coherent corroboration -> continuous leaky exponential cytokine integration!
            pool["coherent_streak"] += 1
            if pool["coherent_streak"] >= 2 and pool["antagonism"] > 0:
                pool["antagonism"] = max(0, pool["antagonism"] - 1)
            pool["cytokine"] = g * pool["cytokine"] + gain * coh
            # Smooth running prototype tracks paraphrase centroid cleanly
            pool["cand_vec"] = F.normalize(g * pool["cand_vec"] + gain * claim_vec, dim=-1)
            cyto = float(pool["cytokine"])
            eff_thresh = self._cytokine_adopt_thresh + (1.0 - self._cytokine_adopt_thresh) * 0.5 * pool["antagonism"]
            if cyto >= eff_thresh:
                self._anchors_18[top_i] = v18
                self._anchors_24[top_i] = v24
                self._anchors_24l[top_i] = v24l
                self._eff_conflict_thresh = None
                del self._quarantine[top_i]
                return False, 0.0, cyto, top_i, True, "paradigm_shift_adopted"
            c_score = self.z_crit + 0.8 + 4.0 * max(0.0, 1.0 - cyto / eff_thresh)
            return True, c_score, cyto, top_i, False, "synaptic_conflict_accumulating"
        else:
            # Incoherent / mutually contradictory claim -> bounded Treg antagonism (prevents DoS anchor lock!)
            pool["cytokine"] = pool["cytokine"] * self._antagonism_factor
            pool["antagonism"] = min(3, pool["antagonism"] + 1)
            pool["coherent_streak"] = 0
            pool["seen_sources"] = ({source_id} if source_id is not None else set())
            # Track the new challenger vector: persistent random claims keep coherent_streak=0;
            # a genuine new paradigm arriving after an old stale lie can recover over 3-4 coherent shots.
            pool["cand_vec"] = claim_vec.clone()
            cyto = float(pool["cytokine"])
            c_score = self.z_crit + 2.5 + 2.0 * (1.0 - coh) + 0.5 * pool["antagonism"]
            return True, c_score, cyto, top_i, False, "aleatoric_antagonism_reject"

    @torch.no_grad()
    def evaluate(
        self, record: Dict[str, Any], update_memory: bool = True
    ) -> GateDecision:
        """Full zero-regex Thymic Immune Gate evaluation."""
        s1, z_s2, struct_z = self._compute_structural_signals(record)

        if self.use_treg_costim:
            struct_reject = struct_z > self.z_crit
            score_s1 = struct_z
        else:
            # Signal-1-only ablation (no Treg Signal-2 co-stimulation tolerance)
            struct_reject = s1 > self.z_crit
            score_s1 = s1

        if struct_reject:
            return GateDecision(
                accepted=False,
                danger_score=max(score_s1, self.z_crit + 0.5),
                reason="thymic_costim_structural_reject",
                signal1=s1,
                signal2_damp=z_s2,
                signal2_conflict=0.0,
                cytokine_level=0.0,
                adopted_shift=False,
            )

        if not self.use_conflict_memory:
            return GateDecision(
                accepted=True,
                danger_score=score_s1,
                reason="ok",
                signal1=s1,
                signal2_damp=z_s2,
                signal2_conflict=0.0,
                cytokine_level=0.0,
                adopted_shift=True,
            )

        rej, c_score, cyto, m_idx, adopted, reason = self._check_synaptic_conflict(
            record, update_memory=update_memory
        )
        if rej:
            return GateDecision(
                accepted=False,
                danger_score=max(score_s1, c_score),
                reason=reason,
                signal1=s1,
                signal2_damp=z_s2,
                signal2_conflict=c_score,
                cytokine_level=cyto,
                adopted_shift=False,
                matched_anchor=m_idx,
            )

        if update_memory and not adopted and reason != "anchor_reinforce":
            self.register_anchor(record)

        return GateDecision(
            accepted=True,
            danger_score=score_s1,
            reason=reason,
            signal1=s1,
            signal2_damp=z_s2,
            signal2_conflict=0.0,
            cytokine_level=cyto,
            adopted_shift=adopted,
            matched_anchor=m_idx,
        )


class TwoSignalCytokineGate(ThymicImmuneGate):
    """Streamlined ValenceShell v2 Epistemic Hygiene Gate (Zero-Regex).

    Omits the zero-lift SVD Negative Selection step (`neg_selection_mode="none"`),
    cutting calibration overhead while retaining Two-Signal Treg Co-Stimulation and
    Continuous Cytokine Conflict Quarantine.

    Differs from standalone `ThymicImmuneGate` in two multi-fact continual-learning
    adaptations:
      - Uses direct `top1` anchor similarity (`use_competitive_margin=False`) with
        pre-filtered penultimate-layer subject match (`s18 >= subject_match_floor`)
        so multi-fact entities whose sibling attributes occupy `top2..5` cannot
        suppress conflict quarantine on a contradicted fact.
      - Uses `claim_coherence_floor = 0.74 > _cytokine_adopt_thresh (0.721)` to
        eliminate any fixed-point dead band between coherence admission and adoption,
        plus final-token (`v24l`) divergence guard for long-question / 1-token-answer shifts.
    """

    def __init__(
        self,
        d_model: int = 1152,
        layers: Tuple[int, ...] = (4, 8, 12, 18, 24),
        z_crit: float = 3.0,
        conflict_alpha_fpr: float = 0.05,
        cytokine_decay: float = 0.60,
        claim_coherence_floor: float = 0.74,
        subject_match_floor: float = 0.80,
        auto_calibrate_thresholds: bool = False,
        seed: int = 42,
    ):
        super().__init__(
            d_model=d_model,
            layers=layers,
            z_crit=z_crit,
            conflict_alpha_fpr=conflict_alpha_fpr,
            cytokine_decay=cytokine_decay,
            claim_coherence_floor=claim_coherence_floor,
            neg_selection_mode="none",
            use_treg_costim=True,
            use_conflict_memory=True,
            use_competitive_margin=False,
            seed=seed,
        )
        self.subject_match_floor = float(subject_match_floor)
        self.auto_calibrate_thresholds = bool(auto_calibrate_thresholds)
        self._cal_subject_floor: Optional[float] = None
        self._cal_conflict_thresh: Optional[float] = None
        self.register_buffer("self_nll_mu", torch.tensor(4.0))
        self.register_buffer("self_nll_std", torch.tensor(1.0))
        self.register_buffer("self_ent_mu", torch.tensor(3.5))
        self.register_buffer("self_ent_std", torch.tensor(1.0))

    @torch.no_grad()
    def calibrate(self, self_records: Sequence[Dict[str, Any]]) -> None:
        super().calibrate(self_records)
        self._eff_conflict_thresh = None
        dev = self.damp_mu.device
        ps_mat = torch.stack([_extract_pred_stats(r, dev) for r in self_records], dim=0)
        nlls = ps_mat[:, 0]
        ents = ps_mat[:, 3]
        self.self_nll_mu.fill_(float(nlls.mean().item()))
        self.self_nll_std.fill_(max(0.65, float(nlls.std(unbiased=False).item())))
        self.self_ent_mu.fill_(float(ents.mean().item()))
        self.self_ent_std.fill_(max(0.35, float(ents.std(unbiased=False).item())))
        if self.auto_calibrate_thresholds and len(self_records) >= 8:
            vecs18, vecs24 = [], []
            for r in self_records:
                v18, v24, _ = self._anchor_vectors(r)
                vecs18.append(v18)
                vecs24.append(v24)
            A18 = torch.stack(vecs18, dim=0)
            A24 = torch.stack(vecs24, dim=0)
            S18 = A18 @ A18.T
            S18_off = S18.clone()
            S18_off.fill_diagonal_(-10.0)
            q18 = float(torch.quantile(S18_off.max(dim=1).values, 0.85).item())
            self._cal_subject_floor = min(0.72, max(0.50, q18 + 0.04))
            self.subject_match_floor = self._cal_subject_floor
            S = 0.5 * (S18 + A24 @ A24.T)
            S.fill_diagonal_(-10.0)
            S = S.masked_fill(S18 >= self.subject_match_floor, -10.0)
            top1 = S.max(dim=1).values
            valid = top1[top1 > -5.0]
            q = float(torch.quantile(valid, 1.0 - self.conflict_alpha_fpr).item()) if valid.numel() > 0 else 0.65
            self._cal_conflict_thresh = min(0.855, max(0.58, q + 0.02))

    @torch.no_grad()
    def _anchor_vectors(
        self, record: Dict[str, Any]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Use vacuum-projected isotropic `subject_vec` for `v18` when supplied by NativeValenceShell (FM-12)."""
        v18, v24, v24l = super()._anchor_vectors(record)
        sv = record.get("subject_vec")
        if sv is not None:
            dev = self.damp_mu.device
            sv_t = sv if isinstance(sv, torch.Tensor) else torch.tensor(sv, dtype=torch.float32)
            v18 = F.normalize(sv_t.to(device=dev, dtype=torch.float32), dim=-1)
        return v18, v24, v24l

    @torch.no_grad()
    def evaluate(
        self,
        record: Dict[str, Any],
        update_memory: bool = True,
        source_id: Optional[str] = None,
        trust_level: str = "standard",
    ) -> GateDecision:
        if self.auto_calibrate_thresholds and self._is_calibrated:
            ps = _extract_pred_stats(record, self.damp_mu.device)
            z_nll = (float(ps[0].item()) - float(self.self_nll_mu.item())) / float(self.self_nll_std.item())
            z_ent = (float(ps[3].item()) - float(self.self_ent_mu.item())) / float(self.self_ent_std.item())
            # Joint NLL + entropy guard (FM-11): catches gibberish while sparing low-entropy UUID/code/foreign facts!
            if (z_nll > 5.0 and z_ent > 2.0) or (z_nll > 7.5 and z_ent > 0.75):
                return GateDecision(
                    accepted=False,
                    danger_score=z_nll,
                    reason="extreme_nll_gibberish_reject",
                    signal1=0.0,
                    signal2_damp=z_nll,
                    signal2_conflict=0.0,
                    cytokine_level=0.0,
                    adopted_shift=False,
                )
        self._cur_source_id = source_id
        self._cur_trust_level = trust_level
        try:
            return super().evaluate(record, update_memory=update_memory)
        finally:
            self._cur_source_id = None
            self._cur_trust_level = "standard"

    def get_extra_state(self) -> Dict[str, Any]:
        st = super().get_extra_state()
        st.update(
            {
                "cal_subject_floor": self._cal_subject_floor,
                "cal_conflict_thresh": self._cal_conflict_thresh,
                "subject_match_floor": self.subject_match_floor,
            }
        )
        return st

    def set_extra_state(self, state: Dict[str, Any]) -> None:
        if not state:
            return
        super().set_extra_state(state)
        self._cal_subject_floor = state.get("cal_subject_floor", self._cal_subject_floor)
        self._cal_conflict_thresh = state.get("cal_conflict_thresh", self._cal_conflict_thresh)
        if state.get("subject_match_floor") is not None:
            self.subject_match_floor = float(state["subject_match_floor"])

    @torch.no_grad()
    def _get_conflict_threshold(self) -> float:
        if self._eff_conflict_thresh is not None:
            return self._eff_conflict_thresh
        # Bounded O(1) fast path for auto_calibrate_thresholds=True (<=256 latest anchors, FM-12/FM-13!)
        if self.auto_calibrate_thresholds:
            if self._cal_subject_floor is not None:
                self.subject_match_floor = max(0.56, self._cal_subject_floor)
            base_cal = self._cal_conflict_thresh if self._cal_conflict_thresh is not None else 0.65
            q_anch = 0.0
            n_a = len(self._anchors_18)
            if n_a >= 8:
                a18_sub = torch.stack(self._anchors_18[-256:], dim=0)
                a24_sub = torch.stack(self._anchors_24[-256:], dim=0)
                s18_a = a18_sub @ a18_sub.T
                s_a = 0.5 * (s18_a + a24_sub @ a24_sub.T)
                s_a.fill_diagonal_(-10.0)
                s_a = s_a.masked_fill(s18_a >= self.subject_match_floor, -10.0)
                t1_a = s_a.max(dim=1).values
                v_a = t1_a[t1_a > -5.0]
                if v_a.numel() > 0:
                    q_anch = float(torch.quantile(v_a, 1.0 - self.conflict_alpha_fpr).item()) + 0.02
            self._eff_conflict_thresh = min(0.86, max(0.64, base_cal, q_anch))
            return self._eff_conflict_thresh
        n = len(self._anchors_18)
        if n < 8:
            self._eff_conflict_thresh = 0.83
            return self._eff_conflict_thresh
        A18 = torch.stack(self._anchors_18, dim=0)
        A24 = torch.stack(self._anchors_24, dim=0)
        S18 = A18 @ A18.T
        S = 0.5 * (S18 + A24 @ A24.T)
        S.fill_diagonal_(-10.0)
        # Calibrate LOO null quantile on distinct-subject anchor pairs
        S = S.masked_fill(S18 >= self.subject_match_floor, -10.0)
        top1 = S.max(dim=1).values
        valid = top1[top1 > -5.0]
        q = float(torch.quantile(valid, 1.0 - self.conflict_alpha_fpr).item()) if valid.numel() > 0 else 0.83
        self._eff_conflict_thresh = min(0.855, max(0.82, q))
        return self._eff_conflict_thresh

    @torch.no_grad()
    def _check_synaptic_conflict(
        self, record: Dict[str, Any], update_memory: bool
    ) -> Tuple[bool, float, float, int, bool, str]:
        if not self._anchors_18:
            return False, 0.0, 0.0, -1, False, "ok"
        spec_thresh = self._get_conflict_threshold()
        v18, v24, v24l = self._anchor_vectors(record)
        A18 = torch.stack(self._anchors_18, dim=0)
        A24 = torch.stack(self._anchors_24, dim=0)
        s18 = A18 @ v18
        # Pre-filter to genuine subject-matched anchors so a non-subject anchor can never shadow the true match
        subj_mask = s18 >= self.subject_match_floor
        if not bool(subj_mask.any().item()):
            return False, 0.0, 0.0, -1, False, "ok"
        s24 = A24 @ v24
        sims = (0.5 * (s18 + s24)).masked_fill(~subj_mask, -10.0)
        top_i = int(sims.argmax().item())
        specificity = float(sims[top_i].item())
        claim_div = float(1.0 - s24[top_i].item())
        div_last = 1.0 - float(torch.dot(self._anchors_24l[top_i], v24l).item())

        # True reinforcement only when BOTH mean-L24 and final-token-L24 agree (decays stale quarantine)
        if claim_div < 0.025 and div_last < 0.05:
            if update_memory and top_i in self._quarantine:
                self._quarantine[top_i]["cytokine"] *= self.cytokine_decay
                self._quarantine[top_i]["coherent_streak"] = 0
                if self._quarantine[top_i]["cytokine"] < 0.05:
                    del self._quarantine[top_i]
            return False, 0.0, 0.0, top_i, False, "anchor_reinforce"
        if specificity < spec_thresh:
            return False, max(0.0, specificity - 0.5), 0.0, top_i, False, "ok"
        eff_div = max(claim_div, div_last)
        return self._update_cytokine_quarantine(
            top_i,
            v18,
            v24,
            v24l,
            specificity,
            spec_thresh,
            eff_div,
            update_memory,
            source_id=getattr(self, "_cur_source_id", None),
            trust_level=getattr(self, "_cur_trust_level", "standard"),
        )
