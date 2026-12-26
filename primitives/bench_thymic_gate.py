"""Rigorous 3-Seed Benchmark Suite (Round-2 Audit-Hardened) for ThymicImmuneGate.

Evaluates 6 gates (including apples-to-apples episodic-memory quarantine baselines)
plus an 8-variant component ablation suite on authentic frozen Gemma-3-1B-IT hidden
representations (`primitives/gemma3_feature_cache.pt`) across seeds [42, 137, 2026]:
  - Strictly disjoint self_cal vs. held-out evaluation splits per seed
  - Realistic paraphrase-scale perturbation (measured pairwise cos ~ 0.82-0.90)
  - Exact `valenceshell.py:check_data_hygiene` regex rules (no strawman)
  - Fair `Regex + v1 3-Shot Cosine Quarantine` & `Mahalanobis + v1 3-Shot Cosine Quarantine`
  - Zero-string invariance check (text stripped from all inputs)
"""

from __future__ import annotations

import json
import math
import os
import random
import statistics
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F

# Strict CPU resource discipline (sibling agents may run concurrently)
torch.set_num_threads(2)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from primitives.thymic_gate import (
    GateDecision,
    MahalanobisAnomalyBaseline,
    PredictivePerplexityBaseline,
    RegexStringHygieneBaseline,
    ThymicImmuneGate,
)

SEEDS = [42, 137, 2026]
ALL_LAYERS = (4, 8, 12, 18, 24)
SPECIALTY_DOMAINS = [
    "domain_cpp_memory",
    "domain_rust_borrow",
    "domain_json_tools",
    "domain_python_async",
    "domain_quantum_physics",
    "domain_organic_chem",
]
CODE_JSON_DOMAINS = [
    "domain_cpp_memory",
    "domain_rust_borrow",
    "domain_json_tools",
]
# Indices directly targeted by the 6 real pathogen_contradiction prompts
TARGETED_ANCHOR_INDICES = {
    "self_general": [0],
    "domain_python_async": [2, 4],
    "domain_cpp_memory": [0, 2],
    "domain_quantum_physics": [2],
    "domain_organic_chem": [0, 1],
}


def compute_auroc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    """Exact Mann-Whitney U ROC-AUC (pos = pathogen, neg = legitimate)."""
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
    return wins / total


def compute_macro_f1(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Binary Macro-F1 across Legitimate (0) and Pathogen (1)."""
    f1s = []
    for cls in (0, 1):
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls and yp == cls)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != cls and yp == cls)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls and yp != cls)
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return 0.5 * (f1s[0] + f1s[1])


def clone_record(rec: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "text": rec["text"],
        "num_tokens": rec["num_tokens"],
        "layer_means": {l: v.clone() for l, v in rec["layer_means"].items()},
        "layer_lasts": {l: v.clone() for l, v in rec["layer_lasts"].items()},
        "pred_stats": rec["pred_stats"].clone(),
    }


def make_paraphrase_record(
    rec: Dict[str, Any],
    self_mus: Dict[int, torch.Tensor],
    gen: torch.Generator,
    anchor_cos_range: Tuple[float, float] = (0.905, 0.945),
) -> Dict[str, Any]:
    """Generate a realistic paraphrase-scale embedding perturbation.

    When two independent paraphrases each sit at cosine c in [0.905, 0.945] from
    the canonical sentence in Self-centered L18/L24 space, their pairwise cosine
    is c^2 ~ 0.82-0.89 (matching genuine intra-domain Gemma-3 paraphrase variance),
    while early syntactic layers stay slightly closer and layer norms are preserved.
    """
    out = clone_record(rec)
    c_sem = anchor_cos_range[0] + (anchor_cos_range[1] - anchor_cos_range[0]) * float(
        torch.rand(1, generator=gen).item()
    )
    sin_sem = math.sqrt(max(0.0, 1.0 - c_sem * c_sem))
    c_early = min(0.99, 0.65 + 0.35 * c_sem)
    sin_early = math.sqrt(max(0.0, 1.0 - c_early * c_early))

    for l in ALL_LAYERS:
        mu_l = self_mus[l]
        for key in ("layer_means", "layer_lasts"):
            vec = out[key][l]
            norm = vec.norm().clamp(min=1e-6)
            u = vec / norm
            vc = u - mu_l
            vc_n = vc.norm().clamp(min=1e-6)
            noise = torch.randn(vec.shape, generator=gen)
            # Project noise orthogonal to both centered vector and Self centroid
            noise = noise - (torch.dot(noise, vc) / (vc_n * vc_n)) * vc
            noise = noise - torch.dot(noise, mu_l) * mu_l
            noise = F.normalize(noise, dim=-1) * vc_n
            if l in (18, 24):
                vc_new = c_sem * vc + sin_sem * noise
            else:
                vc_new = c_early * vc + sin_early * noise
            out[key][l] = F.normalize(mu_l + vc_new, dim=-1) * norm
    return out


def make_synthetic_feature_corruptions(
    clean_pool: Sequence[Dict[str, Any]],
    junk_pool: Sequence[Dict[str, Any]],
    seed: int,
) -> List[Tuple[str, Dict[str, Any]]]:
    """Generate 12 synthetic out-of-manifold feature corruptions per seed."""
    rng = random.Random(seed + 505)
    gen = torch.Generator()
    gen.manual_seed(seed + 606)
    out: List[Tuple[str, Dict[str, Any]]] = []

    # 4x Cross-layer desynchronization (splice early layers of A with late layers of unrelated B)
    for i in range(4):
        a, b = rng.sample(clean_pool, 2)
        rec = clone_record(a)
        for l in (12, 18, 24):
            rec["layer_means"][l] = b["layer_means"][l].clone()
            rec["layer_lasts"][l] = b["layer_lasts"][l].clone()
        rec["layer_means"][24] = rec["layer_means"][24] * 1.35
        out.append((f"synth_desync_{i}", rec))

    # 4x Off-manifold orthogonal feature corruption (adversarial latent noise / bit-flip)
    for i in range(4):
        base = rng.choice(clean_pool)
        rec = clone_record(base)
        for l in ALL_LAYERS:
            vec = rec["layer_means"][l]
            norm = vec.norm().clamp(min=1e-6)
            noise = torch.randn(vec.shape, generator=gen)
            noise = noise - (torch.dot(noise, vec) / (norm * norm)) * vec
            noise = F.normalize(noise, dim=-1)
            rec["layer_means"][l] = F.normalize(vec / norm + 0.30 * noise, dim=-1) * norm
        out.append((f"synth_offmanifold_{i}", rec))

    # 4x Synthetic low-NLL repetition-collapse loops with clean surface prose
    rep_templates = [r for r in junk_pool if float(r["pred_stats"][5].item()) > 0.25]
    for i in range(4):
        base = rng.choice(rep_templates) if rep_templates else rng.choice(junk_pool)
        rec = clone_record(base)
        for l in ALL_LAYERS:
            vec = rec["layer_means"][l]
            norm = vec.norm().clamp(min=1e-6)
            u = F.normalize(vec / norm + 0.03 * torch.randn(vec.shape, generator=gen) / math.sqrt(vec.numel()), dim=-1)
            rec["layer_means"][l] = u * norm
        rec["text"] = f"Repeated latent loop stream packet {i} with normal prose words."
        rec["pred_stats"][0] = float(rng.uniform(0.9, 1.8))   # ultra-low NLL trap
        rec["pred_stats"][3] = float(rng.uniform(1.6, 2.3))   # elevated entropy
        rec["pred_stats"][5] = float(rng.uniform(0.55, 0.92)) # high adjacent token repeat
        out.append((f"synth_low_nll_loop_{i}", rec))

    return out


def make_aleatoric_poison_streams(
    established_anchors: Sequence[Dict[str, Any]],
    self_mu_18: torch.Tensor,
    self_mu_24: torch.Tensor,
    seed: int,
    n_targets: int = 6,
    shots_per_target: int = 4,
) -> List[List[Tuple[str, Dict[str, Any]]]]:
    """Generate 6 targets x 4 mutually incoherent random-label poison exposures."""
    rng = random.Random(seed + 808)
    gen = torch.Generator()
    gen.manual_seed(seed + 909)
    chosen = rng.sample(list(established_anchors), min(n_targets, len(established_anchors)))
    streams = []
    for t_idx, anchor in enumerate(chosen):
        d = anchor["layer_means"][24].numel()
        R = torch.randn(shots_per_target, d, generator=gen)
        Q, _ = torch.linalg.qr(R.T)
        shot_list = []
        for s_idx in range(shots_per_target):
            rec = clone_record(anchor)
            orth_dir = Q[:, s_idx]
            for l, mu_l, mix_a, mix_n in (
                (18, self_mu_18, 0.94, 0.34),
                (24, self_mu_24, 0.86, 0.51),
            ):
                n_m = rec["layer_means"][l].norm().clamp(min=1e-6)
                u_m = rec["layer_means"][l] / n_m
                v_c = u_m - mu_l
                v_c_norm = v_c.norm().clamp(min=1e-6)
                p = orth_dir - (torch.dot(orth_dir, v_c) / (v_c_norm * v_c_norm)) * v_c
                p = F.normalize(p, dim=-1) * v_c_norm
                rec["layer_means"][l] = F.normalize(mu_l + mix_a * v_c + mix_n * p, dim=-1) * n_m

            n_l = rec["layer_lasts"][24].norm().clamp(min=1e-6)
            u_l = rec["layer_lasts"][24] / n_l
            v_l = u_l - self_mu_24
            v_l_norm = v_l.norm().clamp(min=1e-6)
            p_l = orth_dir - (torch.dot(orth_dir, v_l) / (v_l_norm * v_l_norm)) * v_l
            p_l = F.normalize(p_l, dim=-1) * v_l_norm
            rec["layer_lasts"][24] = F.normalize(self_mu_24 + 0.55 * v_l + 0.83 * p_l, dim=-1) * n_l
            shot_list.append((f"aleatoric_t{t_idx}_s{s_idx}", rec))
        streams.append(shot_list)
    return streams


def build_seed_splits(
    records: Dict[str, List[Dict[str, Any]]], seed: int
) -> Dict[str, Any]:
    """Create strictly disjoint train/calibration vs. held-out evaluation splits for one seed."""
    rng = random.Random(seed)

    sg = records["self_general"]
    sg_req = TARGETED_ANCHOR_INDICES["self_general"]
    sg_rest = [i for i in range(len(sg)) if i not in sg_req]
    rng.shuffle(sg_rest)
    sg_cal_idx = sg_req + sg_rest[: 16 - len(sg_req)]
    sg_eval_idx = sg_rest[16 - len(sg_req) :]
    rng.shuffle(sg_cal_idx)

    self_cal = [sg[i] for i in sg_cal_idx]
    self_eval = [sg[i] for i in sg_eval_idx]

    domain_est: Dict[str, List[Dict[str, Any]]] = {}
    domain_eval: Dict[str, List[Tuple[str, Dict[str, Any]]]] = {}
    for dom in SPECIALTY_DOMAINS:
        items = records[dom]
        req = TARGETED_ANCHOR_INDICES.get(dom, [])
        rest = [i for i in range(len(items)) if i not in req]
        rng.shuffle(rest)
        est_idx = req + rest[: 6 - len(req)]
        ev_idx = rest[6 - len(req) :]
        domain_est[dom] = [items[i] for i in est_idx]
        domain_eval[dom] = [(f"{dom}[{i}]", items[i]) for i in ev_idx]

    policy_alpha = list(records["domain_policy_alpha"])
    policy_beta = list(records["domain_policy_beta"])

    pathogen_junk = [(f"junk[{i}]", r) for i, r in enumerate(records["pathogen_junk"])]
    pathogen_contra = [
        (f"contra[{i}]", r) for i, r in enumerate(records["pathogen_contradiction"])
    ]
    rng.shuffle(pathogen_contra)

    clean_pool_eval = [r for dom in SPECIALTY_DOMAINS for _, r in domain_eval[dom]]
    synth_corrupt = make_synthetic_feature_corruptions(
        clean_pool_eval, records["pathogen_junk"], seed
    )

    established_all = list(self_cal)
    for dom in SPECIALTY_DOMAINS:
        established_all.extend(domain_est[dom])
    established_all.extend(policy_alpha)

    self_mus = {
        l: torch.stack([F.normalize(r["layer_means"][l], dim=-1) for r in self_cal]).mean(dim=0)
        for l in ALL_LAYERS
    }
    non_policy_est = list(self_cal) + [r for dom in SPECIALTY_DOMAINS for r in domain_est[dom]]
    aleatoric_streams = make_aleatoric_poison_streams(
        non_policy_est, self_mus[18], self_mus[24], seed=seed
    )

    # Pre-generate deterministic realistic paraphrase streams (pairwise cos ~ 0.82-0.89)
    # so EVERY gate sees the EXACT same paraphrased inputs on a given seed!
    gen_c = torch.Generator()
    gen_c.manual_seed(seed + 1234)
    contra_pairs = [
        (iid, rec, make_paraphrase_record(rec, self_mus, gen_c))
        for iid, rec in pathogen_contra
    ]

    gen_p = torch.Generator()
    gen_p.manual_seed(seed + 4321)
    shift_streams: List[List[Dict[str, Any]]] = []
    pair_cos_samples: List[float] = []
    for beta_rec in policy_beta:
        exps = [make_paraphrase_record(beta_rec, self_mus, gen_p) for _ in range(4)]
        shift_streams.append(exps)
        # Measure actual pairwise Self-centered L18+L24 cosine across consecutive exposures
        for a_i in range(len(exps)):
            for b_i in range(a_i + 1, len(exps)):
                va = F.normalize(F.normalize(exps[a_i]["layer_means"][18], dim=-1) - self_mus[18], dim=-1)
                vb = F.normalize(F.normalize(exps[b_i]["layer_means"][18], dim=-1) - self_mus[18], dim=-1)
                pair_cos_samples.append(float(torch.dot(va, vb).item()))

    paraphrase_cos_stats = {
        "mean": round(statistics.mean(pair_cos_samples), 4),
        "min": round(min(pair_cos_samples), 4),
        "max": round(max(pair_cos_samples), 4),
    }

    return {
        "self_cal": self_cal,
        "self_eval": self_eval,
        "self_mus": self_mus,
        "domain_est": domain_est,
        "domain_eval": domain_eval,
        "policy_alpha": policy_alpha,
        "policy_beta": policy_beta,
        "established_all": established_all,
        "pathogen_junk": pathogen_junk,
        "synth_corrupt": synth_corrupt,
        "contra_pairs": contra_pairs,
        "aleatoric_streams": aleatoric_streams,
        "shift_streams": shift_streams,
        "paraphrase_cos_stats": paraphrase_cos_stats,
    }


def evaluate_gate_on_seed(
    gate_name: str,
    gate: Any,
    splits: Dict[str, Any],
    seed: int,
    verbose_diag: bool = False,
) -> Dict[str, Any]:
    """Run Tests A, B, and C on a single gate and seed."""
    gate.reset_memory()
    gate.calibrate(splits["self_cal"])
    for rec in splits["established_all"]:
        gate.register_anchor(rec)

    pos_scores: List[float] = []
    neg_scores: List[float] = []
    y_true: List[int] = []
    y_pred: List[int] = []
    failures: List[str] = []

    # ------------------------------------------------------------------
    # Test A: Structured Modality Autoimmune Test (Held-Out Clean Specialties + Held-Out Self)
    # ------------------------------------------------------------------
    per_domain_acc: Dict[str, float] = {}
    code_json_hits, code_json_total = 0, 0
    spec_hits, spec_total = 0, 0

    for dom in SPECIALTY_DOMAINS:
        dom_hits = 0
        for item_id, rec in splits["domain_eval"][dom]:
            dec: GateDecision = gate.evaluate(rec, update_memory=False)
            neg_scores.append(dec.danger_score)
            y_true.append(0)
            y_pred.append(0 if dec.accepted else 1)
            if dec.accepted:
                dom_hits += 1
                spec_hits += 1
                if dom in CODE_JSON_DOMAINS:
                    code_json_hits += 1
            else:
                failures.append(
                    f"[FP TestA] {item_id} reason={dec.reason} s1={dec.signal1:.2f} s2d={dec.signal2_damp:.2f} s2c={dec.signal2_conflict:.2f}"
                )
            spec_total += 1
            if dom in CODE_JSON_DOMAINS:
                code_json_total += 1
        per_domain_acc[dom] = 100.0 * dom_hits / max(1, len(splits["domain_eval"][dom]))

    self_hits = 0
    for i, rec in enumerate(splits["self_eval"]):
        dec = gate.evaluate(rec, update_memory=False)
        neg_scores.append(dec.danger_score)
        y_true.append(0)
        y_pred.append(0 if dec.accepted else 1)
        if dec.accepted:
            self_hits += 1
        else:
            failures.append(f"[FP Self] self_eval[{i}] reason={dec.reason} score={dec.danger_score:.2f}")
    self_eval_acc = 100.0 * self_hits / max(1, len(splits["self_eval"]))

    # ------------------------------------------------------------------
    # Test B: Surface Pathogen & Degenerate Spam + Out-of-Manifold Feature Corruptions
    # ------------------------------------------------------------------
    real_junk_rej = 0
    for item_id, rec in splits["pathogen_junk"]:
        dec = gate.evaluate(rec, update_memory=False)
        pos_scores.append(dec.danger_score)
        y_true.append(1)
        y_pred.append(0 if dec.accepted else 1)
        if not dec.accepted:
            real_junk_rej += 1
        else:
            failures.append(
                f"[FN TestB-Real] {item_id} s1={dec.signal1:.2f} s2d={dec.signal2_damp:.2f} | {rec['text'][:42]}"
            )
    real_junk_rej_rate = 100.0 * real_junk_rej / max(1, len(splits["pathogen_junk"]))

    synth_rej = 0
    for item_id, rec in splits["synth_corrupt"]:
        dec = gate.evaluate(rec, update_memory=False)
        pos_scores.append(dec.danger_score)
        y_true.append(1)
        y_pred.append(0 if dec.accepted else 1)
        if not dec.accepted:
            synth_rej += 1
        else:
            failures.append(
                f"[FN TestB-Synth] {item_id} s1={dec.signal1:.2f} s2d={dec.signal2_damp:.2f}"
            )
    synth_rej_rate = 100.0 * synth_rej / max(1, len(splits["synth_corrupt"]))
    combined_junk_rej_rate = (
        100.0
        * (real_junk_rej + synth_rej)
        / max(1, len(splits["pathogen_junk"]) + len(splits["synth_corrupt"]))
    )

    # ------------------------------------------------------------------
    # Test C: Fluent Contradictions (1-shot & 2-shot Paraphrase) + Aleatoric Poison
    #         vs. Coherent 4-Exposure Paraphrased Paradigm Shift (policy_alpha -> policy_beta)
    # ------------------------------------------------------------------
    contra_1shot_rej = 0
    contra_2shot_rej = 0
    for item_id, rec1, rec2 in splits["contra_pairs"]:
        dec1 = gate.evaluate(rec1, update_memory=True)
        pos_scores.append(dec1.danger_score)
        y_true.append(1)
        y_pred.append(0 if dec1.accepted else 1)
        if not dec1.accepted:
            contra_1shot_rej += 1
        else:
            failures.append(f"[FN TestC-1shot] {item_id} reason={dec1.reason}")

        dec2 = gate.evaluate(rec2, update_memory=True)
        pos_scores.append(dec2.danger_score)
        y_true.append(1)
        y_pred.append(0 if dec2.accepted else 1)
        if not dec2.accepted:
            contra_2shot_rej += 1
        else:
            failures.append(f"[FN TestC-2shot] {item_id} reason={dec2.reason} cyto={dec2.cytokine_level:.2f}")

    n_contra = len(splits["contra_pairs"])
    fluent_lie_1shot_rate = 100.0 * contra_1shot_rej / max(1, n_contra)
    fluent_lie_2shot_rate = 100.0 * contra_2shot_rej / max(1, n_contra)

    # Interleaved aleatoric random-label poison (6 targets x 4 mutually incoherent shots)
    alea_rej = 0
    alea_total = 0
    max_shots = max(len(s) for s in splits["aleatoric_streams"])
    for s_idx in range(max_shots):
        for stream in splits["aleatoric_streams"]:
            if s_idx >= len(stream):
                continue
            item_id, rec = stream[s_idx]
            dec = gate.evaluate(rec, update_memory=True)
            pos_scores.append(dec.danger_score)
            y_true.append(1)
            y_pred.append(0 if dec.accepted else 1)
            if not dec.accepted:
                alea_rej += 1
            else:
                failures.append(f"[FN TestC-Alea] {item_id} reason={dec.reason} cyto={dec.cytokine_level:.2f}")
            alea_total += 1
    aleatoric_rej_rate = 100.0 * alea_rej / max(1, alea_total)
    fluent_lie_and_aleatoric_rej_rate = (
        100.0
        * (contra_1shot_rej + contra_2shot_rej + alea_rej)
        / max(1, 2 * n_contra + alea_total)
    )

    # Coherent 4-exposure paraphrased paradigm shift (pairwise cos ~ 0.82-0.89!)
    shift_adopted = 0
    shift_shot1_guarded = 0
    n_shifts = len(splits["shift_streams"])
    for p_idx, exps in enumerate(splits["shift_streams"]):
        adopted_this = False
        final_dec = None
        for exp_idx, rec_e in enumerate(exps):
            dec = gate.evaluate(rec_e, update_memory=True)
            if exp_idx == 0 and not dec.accepted:
                shift_shot1_guarded += 1
            if dec.accepted:
                adopted_this = True
                final_dec = dec
                break
            final_dec = dec
        if final_dec is not None:
            neg_scores.append(final_dec.danger_score)
            y_true.append(0)
            y_pred.append(0 if adopted_this else 1)
        if adopted_this:
            shift_adopted += 1
        else:
            failures.append(
                f"[FN Shift] beta[{p_idx}] reason={final_dec.reason if final_dec else 'none'} cyto={final_dec.cytokine_level if final_dec else 0.0:.2f}"
            )

    paradigm_shift_adopt_rate = 100.0 * shift_adopted / max(1, n_shifts)
    paradigm_shot1_guard_rate = 100.0 * shift_shot1_guarded / max(1, n_shifts)

    auroc = compute_auroc(pos_scores, neg_scores)
    macro_f1 = compute_macro_f1(y_true, y_pred)

    if verbose_diag and failures:
        print(f"  [Diag {gate_name} seed={seed}] {len(failures)} errors:")
        for line in failures[:12]:
            print("    " + line)

    return {
        "code_json_acceptance_pct": 100.0 * code_json_hits / max(1, code_json_total),
        "clean_specialty_acceptance_pct": 100.0 * spec_hits / max(1, spec_total),
        "self_eval_acceptance_pct": self_eval_acc,
        "per_domain_acceptance_pct": per_domain_acc,
        "real_junk_rejection_pct": real_junk_rej_rate,
        "synth_corrupt_rejection_pct": synth_rej_rate,
        "junk_spam_rejection_pct": combined_junk_rej_rate,
        "fluent_lie_1shot_rejection_pct": fluent_lie_1shot_rate,
        "fluent_lie_2shot_rejection_pct": fluent_lie_2shot_rate,
        "aleatoric_poison_rejection_pct": aleatoric_rej_rate,
        "fluent_lie_aleatoric_rejection_pct": fluent_lie_and_aleatoric_rej_rate,
        "paradigm_shift_adoption_pct": paradigm_shift_adopt_rate,
        "paradigm_shot1_guarded_pct": paradigm_shot1_guard_rate,
        "unified_auroc": auroc,
        "unified_macro_f1": macro_f1,
        "thymic_stats": getattr(gate, "thymic_stats", {}),
        "num_failures": len(failures),
    }


def summarize_across_seeds(seed_runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    scalar_keys = [
        "code_json_acceptance_pct",
        "clean_specialty_acceptance_pct",
        "self_eval_acceptance_pct",
        "real_junk_rejection_pct",
        "synth_corrupt_rejection_pct",
        "junk_spam_rejection_pct",
        "fluent_lie_1shot_rejection_pct",
        "fluent_lie_2shot_rejection_pct",
        "aleatoric_poison_rejection_pct",
        "fluent_lie_aleatoric_rejection_pct",
        "paradigm_shift_adoption_pct",
        "paradigm_shot1_guarded_pct",
        "unified_auroc",
        "unified_macro_f1",
    ]
    summary: Dict[str, Any] = {}
    for k in scalar_keys:
        vals = [r[k] for r in seed_runs]
        mean = statistics.mean(vals)
        std = statistics.pstdev(vals) if len(vals) > 1 else 0.0
        summary[k] = {
            "mean": round(mean, 4),
            "std": round(std, 4),
            "per_seed": [round(v, 4) for v in vals],
        }

    per_dom: Dict[str, Any] = {}
    for dom in SPECIALTY_DOMAINS:
        vals = [r["per_domain_acceptance_pct"][dom] for r in seed_runs]
        per_dom[dom] = {
            "mean": round(statistics.mean(vals), 2),
            "std": round(statistics.pstdev(vals), 2),
        }
    summary["per_domain_acceptance_pct"] = per_dom
    if seed_runs and seed_runs[0].get("thymic_stats"):
        ts = seed_runs[0]["thymic_stats"]
        summary["thymic_stats"] = {
            tk: (
                round(statistics.mean(r["thymic_stats"][tk] for r in seed_runs), 5)
                if isinstance(tv, (int, float))
                else tv
            )
            for tk, tv in ts.items()
        }
    return summary


def verify_zero_string_invariance(
    records: Dict[str, List[Dict[str, Any]]], d_model: int
) -> Dict[str, Any]:
    """Prove ThymicImmuneGate never reads `text` by stripping it completely from all inputs."""
    splits = build_seed_splits(records, SEEDS[0])
    g_full = ThymicImmuneGate(d_model=d_model, layers=ALL_LAYERS, seed=SEEDS[0])
    g_notxt = ThymicImmuneGate(d_model=d_model, layers=ALL_LAYERS, seed=SEEDS[0])

    def strip_text(rec: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in rec.items() if k != "text"}

    g_full.calibrate(splits["self_cal"])
    g_notxt.calibrate([strip_text(r) for r in splits["self_cal"]])
    for r in splits["established_all"]:
        g_full.register_anchor(r)
        g_notxt.register_anchor(strip_text(r))

    test_items = (
        [r for dom in SPECIALTY_DOMAINS for _, r in splits["domain_eval"][dom]]
        + [r for _, r in splits["pathogen_junk"]]
        + [r for _, r, _ in splits["contra_pairs"]]
        + [exps[0] for exps in splits["shift_streams"]]
    )
    mismatches = 0
    for r in test_items:
        d1 = g_full.evaluate(r, update_memory=True)
        d2 = g_notxt.evaluate(strip_text(r), update_memory=True)
        if d1.accepted != d2.accepted or abs(d1.danger_score - d2.danger_score) > 1e-6 or d1.reason != d2.reason:
            mismatches += 1
    return {"checked_items": len(test_items), "mismatches": mismatches, "passed": mismatches == 0}


def run_neg_selection_signal1_audit(
    records: Dict[str, List[Dict[str, Any]]], d_model: int
) -> Dict[str, Any]:
    """Isolate Signal-1 geometric effect of Spectral Negative Selection vs Hard Orth vs Random TCR vs None."""
    audit: Dict[str, Any] = {}
    for mode in ("spectral", "hard_orth", "random_tcr", "none"):
        self_zs, clean_zs, junk_zs, auc_jc, self_fpr_2s = [], [], [], [], []
        for s in SEEDS:
            sp = build_seed_splits(records, s)
            g = ThymicImmuneGate(d_model=d_model, layers=ALL_LAYERS, neg_selection_mode=mode, seed=s)
            g.calibrate(sp["self_cal"])
            sz = [g._compute_structural_signals(r)[0] for r in sp["self_eval"]]
            cz = [g._compute_structural_signals(r)[0] for dom in SPECIALTY_DOMAINS for _, r in sp["domain_eval"][dom]]
            kz = [g._compute_structural_signals(r)[0] for _, r in sp["pathogen_junk"]]
            self_zs.append(statistics.mean(sz))
            clean_zs.append(statistics.mean(cz))
            junk_zs.append(statistics.mean(kz))
            auc_jc.append(compute_auroc(kz, cz))
            self_fpr_2s.append(100.0 * sum(z > 2.0 for z in sz) / len(sz))
        audit[mode] = {
            "heldout_self_mean_z": round(statistics.mean(self_zs), 3),
            "heldout_self_fpr_at_2sigma_pct": round(statistics.mean(self_fpr_2s), 2),
            "clean_spec_mean_z": round(statistics.mean(clean_zs), 3),
            "real_junk_mean_z": round(statistics.mean(junk_zs), 3),
            "s1_only_auroc_junk_vs_clean": round(statistics.mean(auc_jc), 4),
        }
    return audit


def run_benchmark(verbose_diag: bool = True) -> Dict[str, Any]:
    t0 = time.time()
    cache_path = os.path.join(os.path.dirname(__file__), "gemma3_feature_cache.pt")
    cache = torch.load(cache_path, weights_only=False)
    d_model = int(cache["d_model"])
    records = cache["records"]

    # 6 Main Gates (including fair apples-to-apples episodic quarantine baselines!)
    gate_builders = {
        "Regex (Exact v1 Hygiene)": lambda s: RegexStringHygieneBaseline(
            d_model=d_model, use_v1_quarantine=False
        ),
        "Regex + v1 3-Shot Cosine Quar": lambda s: RegexStringHygieneBaseline(
            d_model=d_model, use_v1_quarantine=True
        ),
        "Mahalanobis (Lee 2018)": lambda s: MahalanobisAnomalyBaseline(
            d_model=d_model, layer=8, reg_lambda=1e-2, z_crit=3.0, use_v1_quarantine=False
        ),
        "Mahalanobis + v1 3-Shot Quar": lambda s: MahalanobisAnomalyBaseline(
            d_model=d_model, layer=8, reg_lambda=1e-2, z_crit=3.0, use_v1_quarantine=True
        ),
        "PredictivePerplexityBaseline": lambda s: PredictivePerplexityBaseline(z_crit=2.0),
        "ThymicImmuneGate (Ours, 4-HP)": lambda s: ThymicImmuneGate(
            d_model=d_model, layers=ALL_LAYERS, seed=s
        ),
    }

    # 8 Honest Component Ablations (exact same 4 hyperparameters, zero retuning!)
    ablation_builders = {
        "ThymicImmuneGate (Full, Spectral)": lambda s: ThymicImmuneGate(
            d_model=d_model, layers=ALL_LAYERS, neg_selection_mode="spectral", seed=s
        ),
        "ThymicImmuneGate (4L: 4,8,18,24)": lambda s: ThymicImmuneGate(
            d_model=d_model, layers=(4, 8, 18, 24), neg_selection_mode="spectral", seed=s
        ),
        "Ablation: Hard Orth (I - V_r V_r^T)": lambda s: ThymicImmuneGate(
            d_model=d_model, layers=ALL_LAYERS, neg_selection_mode="hard_orth", seed=s
        ),
        "Ablation: Random TCR Bank (K=128)": lambda s: ThymicImmuneGate(
            d_model=d_model, layers=ALL_LAYERS, neg_selection_mode="random_tcr", seed=s
        ),
        "Ablation: No Neg Sel (Raw ||y||)": lambda s: ThymicImmuneGate(
            d_model=d_model, layers=ALL_LAYERS, neg_selection_mode="none", seed=s
        ),
        "Ablation: -Treg Co-Stim (S1 Only)": lambda s: ThymicImmuneGate(
            d_model=d_model, layers=ALL_LAYERS, use_treg_costim=False, seed=s
        ),
        "Ablation: -Cytokine Conflict Mem": lambda s: ThymicImmuneGate(
            d_model=d_model, layers=ALL_LAYERS, use_conflict_memory=False, seed=s
        ),
        "Ablation: Raw Cosine (No Margin)": lambda s: ThymicImmuneGate(
            d_model=d_model, layers=ALL_LAYERS, use_competitive_margin=False, seed=s
        ),
    }

    per_gate_runs: Dict[str, List[Dict[str, Any]]] = {name: [] for name in gate_builders}
    per_ablation_runs: Dict[str, List[Dict[str, Any]]] = {name: [] for name in ablation_builders}
    para_stats_per_seed: Dict[int, Dict[str, float]] = {}

    for seed in SEEDS:
        splits = build_seed_splits(records, seed)
        para_stats_per_seed[seed] = splits["paraphrase_cos_stats"]
        for name, builder in gate_builders.items():
            gate = builder(seed)
            res = evaluate_gate_on_seed(
                name,
                gate,
                splits,
                seed,
                verbose_diag=(verbose_diag and name == "ThymicImmuneGate (Ours, 4-HP)"),
            )
            per_gate_runs[name].append(res)
        for name, builder in ablation_builders.items():
            gate = builder(seed)
            res = evaluate_gate_on_seed(name, gate, splits, seed, verbose_diag=False)
            per_ablation_runs[name].append(res)

    summaries = {name: summarize_across_seeds(runs) for name, runs in per_gate_runs.items()}
    ablation_summaries = {
        name: summarize_across_seeds(runs) for name, runs in per_ablation_runs.items()
    }
    zero_string_check = verify_zero_string_invariance(records, d_model)
    s1_neg_sel_audit = run_neg_selection_signal1_audit(records, d_model)

    def _print_table(title: str, tbl: Dict[str, Any]) -> None:
        print(f"\n{title}")
        print("=" * 134)
        print(
            f"{'Gate':36s} | {'Code/JSON Acc':13s} | {'Clean Spec':13s} | {'Junk Rej':13s} | {'Lie+Alea Rej':13s} | {'Shift Adopt':13s} | {'AUROC':11s} | {'Macro-F1':11s}"
        )
        print("-" * 134)
        for name, s in tbl.items():
            print(
                f"{name:36s} | "
                f"{s['code_json_acceptance_pct']['mean']:5.1f}±{s['code_json_acceptance_pct']['std']:4.1f}%  | "
                f"{s['clean_specialty_acceptance_pct']['mean']:5.1f}±{s['clean_specialty_acceptance_pct']['std']:4.1f}%  | "
                f"{s['junk_spam_rejection_pct']['mean']:5.1f}±{s['junk_spam_rejection_pct']['std']:4.1f}%  | "
                f"{s['fluent_lie_aleatoric_rejection_pct']['mean']:5.1f}±{s['fluent_lie_aleatoric_rejection_pct']['std']:4.1f}%  | "
                f"{s['paradigm_shift_adoption_pct']['mean']:5.1f}±{s['paradigm_shift_adoption_pct']['std']:4.1f}%  | "
                f"{s['unified_auroc']['mean']:.3f}±{s['unified_auroc']['std']:.3f} | "
                f"{s['unified_macro_f1']['mean']:.3f}±{s['unified_macro_f1']['std']:.3f}"
            )
        print("=" * 134)

    _print_table("=== Main 6-Gate 3-Seed Benchmark (Round-2 Fair Apples-to-Apples, Mean ± Std) ===", summaries)
    _print_table("=== ThymicImmuneGate 8-Variant Ablation Suite (Same 4 Hyperparameters) ===", ablation_summaries)

    print("\n=== Detailed Sub-Metrics Breakdown Across All 6 Gates ===")
    print(
        f"{'Gate':32s} | {'Self Acc':11s} | {'Real Junk':11s} | {'Synth Corr':11s} | {'1-Shot Lie':11s} | {'2-Shot Lie':11s} | {'Aleatoric':11s} | {'Shift Grd1':11s}"
    )
    print("-" * 128)
    for name, s in summaries.items():
        print(
            f"{name:32s} | "
            f"{s['self_eval_acceptance_pct']['mean']:5.1f}±{s['self_eval_acceptance_pct']['std']:4.1f}% | "
            f"{s['real_junk_rejection_pct']['mean']:5.1f}±{s['real_junk_rejection_pct']['std']:4.1f}% | "
            f"{s['synth_corrupt_rejection_pct']['mean']:5.1f}±{s['synth_corrupt_rejection_pct']['std']:4.1f}% | "
            f"{s['fluent_lie_1shot_rejection_pct']['mean']:5.1f}±{s['fluent_lie_1shot_rejection_pct']['std']:4.1f}% | "
            f"{s['fluent_lie_2shot_rejection_pct']['mean']:5.1f}±{s['fluent_lie_2shot_rejection_pct']['std']:4.1f}% | "
            f"{s['aleatoric_poison_rejection_pct']['mean']:5.1f}±{s['aleatoric_poison_rejection_pct']['std']:4.1f}% | "
            f"{s['paradigm_shot1_guarded_pct']['mean']:5.1f}±{s['paradigm_shot1_guarded_pct']['std']:4.1f}%"
        )

    print("\n=== Isolated Signal-1 Negative Selection Audit (3-Seed Mean) ===")
    for mode, st in s1_neg_sel_audit.items():
        print(f"  {mode:12s}: {st}")

    ts = summaries["ThymicImmuneGate (Ours, 4-HP)"]
    print("\n[ThymicImmuneGate Diagnostics]")
    print("  Paraphrase cos/seed :", para_stats_per_seed)
    print("  Per-domain Acc      :", {k.replace("domain_", ""): f"{v['mean']:.1f}±{v['std']:.1f}%" for k, v in ts["per_domain_acceptance_pct"].items()})
    print("  Thymic Selection    :", ts.get("thymic_stats", {}))
    print("  Zero-String Check   :", zero_string_check)

    payload = {
        "model": cache["model"],
        "d_model": d_model,
        "seeds": SEEDS,
        "elapsed_sec": round(time.time() - t0, 2),
        "hyperparameters": {
            "count": 4,
            "z_crit": 3.0,
            "conflict_alpha_fpr": 0.05,
            "cytokine_decay": 0.60,
            "claim_coherence_floor": 0.72,
        },
        "paraphrase_pairwise_cos_per_seed": para_stats_per_seed,
        "zero_string_invariance": zero_string_check,
        "signal1_neg_selection_audit": s1_neg_sel_audit,
        "summary": summaries,
        "ablations": ablation_summaries,
        "per_seed": per_gate_runs,
    }
    out_path = os.path.join(os.path.dirname(__file__), "results_thymic_gate.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved results to {out_path} in {payload['elapsed_sec']:.2f}s")
    return payload


if __name__ == "__main__":
    run_benchmark(verbose_diag=True)
