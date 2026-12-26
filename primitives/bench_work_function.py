"""Rigorous 3-Seed Benchmark Suite for WorkFunctionRouter vs MoE/ValenceShell Baselines (Round-2 Fair Audit).

Evaluates 6+ routers across seeds [42, 137, 2026]:
  - StandardTopKSoftmax      (Switch/Mixtral Top-k Softmax + aux load-balance loss)
  - ThresholdedTopKSoftmax   (Post-hoc OOF 5th-percentile thresholded Softmax, zero OOD peeking)
  - SigmoidTopK              (DeepSeek-V3 bias-adjusted Sigmoid Top-k)
  - ThresholdedSigmoidTopK   (Post-hoc OOF 5th-percentile thresholded Sigmoid, zero OOD peeking)
  - GlobalCosineGate         (ValenceShell v1 flat global cosine >= 0.55, tau=0.12 — trained with
                              the EXACT SAME 120-step discriminative objective as WorkFunctionRouter in Test A!)
  - WorkFunctionRouter       (Ours: Yukawa local screening lambda_i + photoelectric Phi_i with unified
                              sample-size-aware Blom predictive calibration + analytical Vacuum alpha_0 + WKB)

Benchmarks:
  - Test A: Real Gemma-3-1B Crowded-Domain + OOD + Self-Vacuum Benchmark (Layer 8 & Layer 4+8)
  - Test B: High-Scale M=256 Heterogeneous-Density Synthetic Manifold (200 dense + 56 sparse + 500 OOD)
  - Test C: End-to-End 16-Expert MoE Training from Random Keys (+ NaiveReLU ablation & r_vac sensitivity)
  - Latency Profile: Forward routing latency (ms) at M=256 (B=1 and B=64)

Saves complete structured results to `primitives/results_work_function.json`.
"""

from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
from typing import Callable, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Strict CPU thread cap (sibling agents share this CPU)
torch.set_num_threads(2)

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from work_function_router import (
    GlobalCosineGateRouter,
    PostHocThresholdRouter,
    ProtonWhitener,
    RouterOutput,
    SigmoidTopKRouter,
    StandardTopKSoftmaxRouter,
    WorkFunctionRouter,
)

SEEDS = [42, 137, 2026]

DOMAINS_9 = [
    "domain_python_async",     # 0 (crowded pair A)
    "domain_python_pandas",    # 1 (crowded pair A)
    "domain_cpp_memory",       # 2 (crowded pair B)
    "domain_rust_borrow",      # 3 (crowded pair B)
    "domain_json_tools",       # 4
    "domain_quantum_physics",  # 5
    "domain_organic_chem",     # 6
    "domain_policy_alpha",     # 7 (crowded pair C)
    "domain_policy_beta",      # 8 (crowded pair C)
]
CROWDED_INDICES = {0, 1, 2, 3, 7, 8}
OOD_GROUPS = ["ood_near", "ood_far", "self_general", "pathogen_junk"]


# ==============================================================================
# Statistical, OOF Calibration & Metric Helpers
# ==============================================================================

def set_all_seeds(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)


def compute_auroc(pos_scores: torch.Tensor, neg_scores: torch.Tensor) -> float:
    """Exact Mann-Whitney U ROC-AUC (pos = in-domain, neg = OOD)."""
    p = pos_scores.detach().float().reshape(-1, 1)
    n = neg_scores.detach().float().reshape(1, -1)
    if p.numel() == 0 or n.numel() == 0:
        return 0.5
    gt = (p > n).float().mean().item()
    eq = (p == n).float().mean().item()
    return float(gt + 0.5 * eq)


def aggregate_seeds(seed_dicts: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    keys = list(seed_dicts[0].keys())
    out = {}
    for k in keys:
        vals = [float(d[k]) for d in seed_dicts]
        out[k] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "per_seed": vals,
        }
    return out


def make_stratified_folds(y: torch.Tensor, n_folds: int, seed: int) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Stratified k-fold split indices on training labels y (exact LOO when n_i == n_folds)."""
    g = torch.Generator().manual_seed(seed + 777)
    num_classes = int(y.max().item()) + 1
    fold_bins: List[List[torch.Tensor]] = [[] for _ in range(n_folds)]
    for c in range(num_classes):
        c_idx = torch.nonzero(y == c, as_tuple=False).squeeze(-1)
        perm = c_idx[torch.randperm(c_idx.numel(), generator=g)]
        for k in range(n_folds):
            fold_bins[k].append(perm[k::n_folds])
    folds = []
    all_n = y.size(0)
    for k in range(n_folds):
        val_idx = torch.cat([b for b in fold_bins[k] if b.numel() > 0], dim=0)
        mask = torch.ones(all_n, dtype=torch.bool)
        mask[val_idx] = False
        tr_idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        folds.append((tr_idx, val_idx))
    return folds


def collect_oof_scores_cls(
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    fit_fn: Callable[[torch.Tensor, torch.Tensor, int], nn.Module],
    n_folds: int,
    seed: int,
) -> torch.Tensor:
    """Collect unbiased out-of-fold (OOF/LOO) in-domain `ood_score` values strictly on X_tr."""
    folds = make_stratified_folds(y_tr, n_folds=n_folds, seed=seed)
    oof_scores = torch.empty(X_tr.size(0), dtype=torch.float32)
    for f_idx, (tr_i, va_i) in enumerate(folds):
        rtr_f = fit_fn(X_tr[tr_i], y_tr[tr_i], seed + 17 * f_idx)
        rtr_f.eval()
        with torch.no_grad():
            oof_scores[va_i] = rtr_f(X_tr[va_i]).ood_score.float()
    return oof_scores


def evaluate_router_classification(
    router: nn.Module,
    X_id: torch.Tensor,
    y_id: torch.Tensor,
    ood_dict: Dict[str, torch.Tensor],
    crowded_mask: torch.Tensor,
) -> Dict[str, float]:
    """Strict routing evaluation: silenced in-domain queries count as WRONG for Top-1 ACC."""
    router.eval()
    with torch.no_grad():
        out_id: RouterOutput = router(X_id)
        alpha_sum_id = out_id.alpha.sum(dim=-1)
        active_id = alpha_sum_id > 0.0
        preds_id = out_id.alpha.argmax(dim=-1)
        correct_id = active_id & (preds_id == y_id)

        in_domain_acc = correct_id.float().mean().item() * 100.0
        crowded_acc = correct_id[crowded_mask].float().mean().item() * 100.0
        energy_acc = (out_id.energies.argmax(dim=-1) == y_id).float().mean().item() * 100.0
        false_silence = (~active_id).float().mean().item() * 100.0
        mean_alpha0_id = out_id.alpha_0.mean().item()

        true_w = out_id.alpha.gather(-1, y_id.unsqueeze(-1)).squeeze(-1)
        bleed_mask = active_id & crowded_mask
        if bleed_mask.any():
            crowded_bleed = (1.0 - true_w[bleed_mask] / (alpha_sum_id[bleed_mask] + 1e-8)).mean().item() * 100.0
        else:
            crowded_bleed = 0.0

        ood_scores_all = []
        ood_silent_all = []
        per_group_silence = {}
        for gname, X_o in ood_dict.items():
            out_o: RouterOutput = router(X_o)
            silent_o = out_o.alpha.sum(dim=-1) == 0.0
            per_group_silence[gname] = silent_o.float().mean().item() * 100.0
            ood_silent_all.append(silent_o)
            ood_scores_all.append(out_o.ood_score)

        ood_silent_cat = torch.cat(ood_silent_all, dim=0)
        ood_scores_cat = torch.cat(ood_scores_all, dim=0)
        exact_ood_silence = ood_silent_cat.float().mean().item() * 100.0
        auroc = compute_auroc(out_id.ood_score, ood_scores_cat)

    res = {
        "in_domain_acc": in_domain_acc,
        "crowded_acc": crowded_acc,
        "energy_top1_acc": energy_acc,
        "exact_ood_silence": exact_ood_silence,
        "false_silence": false_silence,
        "ood_auroc": auroc,
        "crowded_bleed": crowded_bleed,
        "mean_alpha0_id": mean_alpha0_id,
    }
    for gname, val in per_group_silence.items():
        res[f"silence_{gname}"] = val
    return res


# ==============================================================================
# Test A: Real Gemma-3-1B Crowded-Domain + OOD + Self-Vacuum Benchmark
# ==============================================================================

def extract_cache_feature(rec: dict, mode: str) -> torch.Tensor:
    if mode == "L8":
        return rec["layer_means"][8].float()
    elif mode == "L4+L8":
        v4 = F.normalize(rec["layer_means"][4].float(), dim=-1, eps=1e-6)
        v8 = F.normalize(rec["layer_means"][8].float(), dim=-1, eps=1e-6)
        return torch.cat([v4, v8], dim=-1)
    raise ValueError(f"Unknown feature mode: {mode}")


def split_test_a(cache: dict, mode: str, seed: int):
    recs = cache["records"]
    g = torch.Generator().manual_seed(seed)

    sg_all = torch.stack([extract_cache_feature(r, mode) for r in recs["self_general"]])
    sg_perm = torch.randperm(sg_all.size(0), generator=g)
    sg_tr, sg_te = sg_all[sg_perm[:12]], sg_all[sg_perm[12:]]

    X_tr_list, y_tr_list, X_te_list, y_te_list = [], [], [], []
    for idx, dom in enumerate(DOMAINS_9):
        v = torch.stack([extract_cache_feature(r, mode) for r in recs[dom]])
        perm = torch.randperm(v.size(0), generator=g)
        mid = v.size(0) // 2
        X_tr_list.append(v[perm[:mid]])
        y_tr_list.append(torch.full((mid,), idx, dtype=torch.long))
        X_te_list.append(v[perm[mid:]])
        y_te_list.append(torch.full((v.size(0) - mid,), idx, dtype=torch.long))

    X_tr = torch.cat(X_tr_list, dim=0)
    y_tr = torch.cat(y_tr_list, dim=0)
    X_te = torch.cat(X_te_list, dim=0)
    y_te = torch.cat(y_te_list, dim=0)

    whitener = ProtonWhitener(X_tr.size(-1), num_pcs=5).fit(sg_tr)
    Z_tr = whitener(X_tr)
    Z_te = whitener(X_te)
    Z_sg_tr = whitener(sg_tr)

    ood_dict = {
        "ood_near": whitener(torch.stack([extract_cache_feature(r, mode) for r in recs["ood_near"]])),
        "ood_far": whitener(torch.stack([extract_cache_feature(r, mode) for r in recs["ood_far"]])),
        "self_general": whitener(sg_te),
        "pathogen_junk": whitener(torch.stack([extract_cache_feature(r, mode) for r in recs["pathogen_junk"]])),
    }
    return Z_tr, y_tr, Z_te, y_te, Z_sg_tr, ood_dict


def _fit_softmax_test_a(Z_tr: torch.Tensor, y_tr: torch.Tensor, seed: int) -> StandardTopKSoftmaxRouter:
    d, M = Z_tr.size(-1), len(DOMAINS_9)
    centroids = torch.stack([F.normalize(Z_tr[y_tr == i].mean(dim=0), dim=0) for i in range(M)])
    set_all_seeds(seed)
    r_soft = StandardTopKSoftmaxRouter(d, M, top_k=2, tau=0.12, aux_loss_coef=0.02, normalize_input=True)
    r_soft.init_from_prototypes(centroids)
    opt = torch.optim.AdamW(r_soft.parameters(), lr=0.03, weight_decay=1e-2)
    r_soft.train()
    for _ in range(120):
        opt.zero_grad()
        out = r_soft(Z_tr)
        loss = F.cross_entropy(out.energies, y_tr) + out.aux_loss
        loss.backward()
        opt.step()
    return r_soft


def _fit_sigmoid_test_a(Z_tr: torch.Tensor, y_tr: torch.Tensor, seed: int) -> SigmoidTopKRouter:
    d, M = Z_tr.size(-1), len(DOMAINS_9)
    centroids = torch.stack([F.normalize(Z_tr[y_tr == i].mean(dim=0), dim=0) for i in range(M)])
    set_all_seeds(seed)
    r_sig = SigmoidTopKRouter(d, M, top_k=2, tau=0.12, bias_update_rate=0.01, normalize_input=True)
    r_sig.init_from_prototypes(centroids)
    opt = torch.optim.AdamW(r_sig.parameters(), lr=0.03, weight_decay=1e-2)
    r_sig.train()
    y_oh = F.one_hot(y_tr, num_classes=M).float()
    for _ in range(120):
        opt.zero_grad()
        logits = r_sig.gate(F.normalize(Z_tr, dim=-1, eps=1e-6)) / r_sig.tau
        loss = F.binary_cross_entropy_with_logits(logits, y_oh)
        loss.backward()
        opt.step()
        with torch.no_grad():
            r_sig.update_load_bias(r_sig(Z_tr).alpha)
    return r_sig


def _train_manifold_anchored_keys(
    keys_param: nn.Parameter,
    Z_tr: torch.Tensor,
    y_tr: torch.Tensor,
    centroids: torch.Tensor,
    steps: int = 120,
    lr: float = 0.025,
):
    """Shared 120-step manifold-anchored discriminative key training (identical for GlobalCosineGate & WorkFunctionRouter)."""
    opt = torch.optim.Adam([keys_param], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        k_norm = F.normalize(keys_param, dim=-1, eps=1e-6)
        cos_sim = torch.matmul(Z_tr, k_norm.T).clamp(-1.0, 1.0)
        loss_cls = F.cross_entropy(cos_sim / 0.08, y_tr)
        loss_anchor = 0.40 * (1.0 - (k_norm * centroids).sum(dim=-1)).mean()
        loss = loss_cls + loss_anchor
        loss.backward()
        opt.step()


def fit_routers_test_a(
    Z_tr: torch.Tensor,
    y_tr: torch.Tensor,
    Z_sg_tr: torch.Tensor,
    seed: int,
) -> Dict[str, nn.Module]:
    d = Z_tr.size(-1)
    M = len(DOMAINS_9)
    centroids = torch.stack([F.normalize(Z_tr[y_tr == i].mean(dim=0), dim=0) for i in range(M)])

    # 1. StandardTopKSoftmax + Post-Hoc OOF ThresholdedTopKSoftmax (4-fold stratified OOF, q=0.05)
    r_soft = _fit_softmax_test_a(Z_tr, y_tr, seed)
    oof_soft = collect_oof_scores_cls(Z_tr, y_tr, _fit_softmax_test_a, n_folds=4, seed=seed)
    r_soft_thr = PostHocThresholdRouter(copy.deepcopy(r_soft))
    r_soft_thr.set_threshold_from_scores(oof_soft, quantile=0.05)

    # 2. SigmoidTopK + Post-Hoc OOF ThresholdedSigmoidTopK (4-fold stratified OOF, q=0.05)
    r_sig = _fit_sigmoid_test_a(Z_tr, y_tr, seed)
    oof_sig = collect_oof_scores_cls(Z_tr, y_tr, _fit_sigmoid_test_a, n_folds=4, seed=seed)
    r_sig_thr = PostHocThresholdRouter(copy.deepcopy(r_sig))
    r_sig_thr.set_threshold_from_scores(oof_sig, quantile=0.05)

    # 3a. GlobalCosineGate (ValenceShell v1 — FAIR 120-step trained keys, identical objective to WorkFunctionRouter!)
    set_all_seeds(seed)
    r_cos_trained = GlobalCosineGateRouter(d, M, top_k=2, threshold=0.55, tau=0.12, use_whitener=False)
    r_cos_trained.init_from_prototypes(centroids)
    r_cos_trained.train()
    _train_manifold_anchored_keys(r_cos_trained.keys, Z_tr, y_tr, centroids, steps=120, lr=0.025)

    # 3b. GlobalCosineGate_Centroid (untrained ValenceShell v1 prototype reference)
    set_all_seeds(seed)
    r_cos_cent = GlobalCosineGateRouter(d, M, top_k=2, threshold=0.55, tau=0.12, use_whitener=False)
    r_cos_cent.init_from_prototypes(centroids)

    # 4. WorkFunctionRouter (Ours: IDENTICAL 120-step trained keys + local Yukawa lambda_i + unified Blom Phi_i!)
    set_all_seeds(seed)
    r_wf = WorkFunctionRouter(
        d_model=d,
        num_experts=M,
        top_k=2,
        init_lambda=0.80,
        init_phi=0.22,
        kappa_pauli=0.65,
        beta_yuk=0.5,
        tau_emit=0.015,
        gamma_0=0.25,
        tau_tun=0.18,
        kappa_tun=0.5,
        use_whitener=False,
        use_wkb=True,
    )
    r_wf.init_from_prototypes(centroids)
    r_wf.train()
    _train_manifold_anchored_keys(r_wf.keys, Z_tr, y_tr, centroids, steps=120, lr=0.025)
    # Unified sample-size-aware Blom predictive calibration (z_id=None -> ZERO per-test manual z_id!)
    r_wf.calibrate_from_clusters(
        Z_tr,
        y_tr,
        X_vacuum=Z_sg_tr,
        z_id=None,
        lam_scale=1.0,
        vac_quantile=0.98,
        vac_margin=0.015,
        use_loo_correction=True,
        loo_power=1.0,
    )

    return {
        "StandardTopKSoftmax": r_soft,
        "ThresholdedTopKSoftmax": r_soft_thr,
        "SigmoidTopK": r_sig,
        "ThresholdedSigmoidTopK": r_sig_thr,
        "GlobalCosineGate_Cent": r_cos_cent,
        "GlobalCosineGate_Fair": r_cos_trained,
        "WorkFunctionRouter": r_wf,
    }


def run_test_a(cache: dict) -> Dict[str, dict]:
    router_order = [
        "StandardTopKSoftmax",
        "ThresholdedTopKSoftmax",
        "SigmoidTopK",
        "ThresholdedSigmoidTopK",
        "GlobalCosineGate_Cent",
        "GlobalCosineGate_Fair",
        "WorkFunctionRouter",
    ]
    results = {}
    for mode in ["L8", "L4+L8"]:
        per_router_seeds: Dict[str, List[dict]] = {n: [] for n in router_order}
        for seed in SEEDS:
            Z_tr, y_tr, Z_te, y_te, Z_sg_tr, ood_dict = split_test_a(cache, mode, seed)
            crowded_mask = torch.tensor([int(y.item()) in CROWDED_INDICES for y in y_te], dtype=torch.bool)
            routers = fit_routers_test_a(Z_tr, y_tr, Z_sg_tr, seed)
            for name in router_order:
                m = evaluate_router_classification(routers[name], Z_te, y_te, ood_dict, crowded_mask)
                per_router_seeds[name].append(m)
        results[mode] = {name: aggregate_seeds(vals) for name, vals in per_router_seeds.items()}
    return results


# ==============================================================================
# Test B: High-Scale M=256 Heterogeneous-Density Synthetic Manifold (S^255)
# ==============================================================================

def generate_test_b_manifold(seed: int):
    g = torch.Generator().manual_seed(seed)
    d = 256
    n_clusters = 10
    per_cluster = 20
    n_dense = n_clusters * per_cluster  # 200
    n_sparse = 56
    M = n_dense + n_sparse  # 256

    Q, _ = torch.linalg.qr(torch.randn(d, d, generator=g))
    cluster_centers = Q[:n_clusters]
    bg_dir = Q[n_clusters]
    sparse_orth = Q[n_clusters + 1 : n_clusters + 1 + n_sparse]

    prototypes = []
    for c_idx in range(n_clusters):
        center = cluster_centers[c_idx]
        raw_u = torch.randn(per_cluster, d, generator=g)
        raw_u = raw_u - (raw_u @ center).unsqueeze(-1) * center
        raw_u = F.normalize(raw_u, dim=-1)
        for j in range(per_cluster):
            alpha_mix = 0.954 + 0.012 * (float(j % 3) - 1.0)
            beta_mix = math.sqrt(max(1.0 - alpha_mix * alpha_mix, 1e-6))
            p = F.normalize(alpha_mix * center + beta_mix * raw_u[j], dim=-1)
            prototypes.append(p)

    alpha_sp = math.sqrt(0.20)
    beta_sp = math.sqrt(0.80)
    for s_idx in range(n_sparse):
        p = F.normalize(alpha_sp * bg_dir + beta_sp * sparse_orth[s_idx], dim=-1)
        prototypes.append(p)

    prototypes = torch.stack(prototypes, dim=0)

    n_tr_per = 16
    n_te_per = 12
    X_tr_list, y_tr_list, X_te_list, y_te_list = [], [], [], []
    for i in range(M):
        p = prototypes[i]
        is_dense = i < n_dense
        noise_scale = 0.24 if is_dense else 1.42
        for split_n, x_acc, y_acc in [(n_tr_per, X_tr_list, y_tr_list), (n_te_per, X_te_list, y_te_list)]:
            eps = torch.randn(split_n, d, generator=g)
            eps = eps - (eps @ p).unsqueeze(-1) * p
            eps = F.normalize(eps, dim=-1)
            rad = noise_scale * (0.85 + 0.30 * torch.rand(split_n, 1, generator=g))
            pts = F.normalize(p.unsqueeze(0) + rad * eps, dim=-1)
            x_acc.append(pts)
            y_acc.append(torch.full((split_n,), i, dtype=torch.long))

    X_tr = torch.cat(X_tr_list, dim=0)
    y_tr = torch.cat(y_tr_list, dim=0)
    X_te = torch.cat(X_te_list, dim=0)
    y_te = torch.cat(y_te_list, dim=0)

    near_ood_list = []
    for k in range(250):
        c = cluster_centers[k % n_clusters]
        eps = torch.randn(d, generator=g)
        eps = eps - (eps @ c) * c
        eps = F.normalize(eps, dim=-1)
        target_cos = 0.68 + 0.10 * torch.rand(1, generator=g).item()
        pt = F.normalize(target_cos * c + math.sqrt(1.0 - target_cos * target_cos) * eps, dim=-1)
        near_ood_list.append(pt)
    ood_near = torch.stack(near_ood_list, dim=0)

    far_raw = torch.randn(250, d, generator=g)
    ood_far = F.normalize(0.20 * bg_dir.unsqueeze(0) + far_raw / math.sqrt(d), dim=-1)

    dense_p = prototypes[:n_dense]
    sparse_p = prototypes[n_dense:]
    c0 = dense_p[:per_cluster]
    c0_sim = c0 @ c0.T
    dense_nn_cos = (c0_sim - 2.0 * torch.eye(per_cluster)).max(dim=-1).values.mean().item()
    sp_sim = sparse_p @ sparse_p.T
    sparse_nn_cos = (sp_sim - 2.0 * torch.eye(n_sparse)).max(dim=-1).values.mean().item()
    geom_stats = {"dense_intra_cluster_nn_cos": dense_nn_cos, "sparse_nn_cos": sparse_nn_cos}

    return prototypes, X_tr, y_tr, X_te, y_te, {"dense_near_ood": ood_near, "far_ood": ood_far}, geom_stats


def _fit_softmax_test_b(X_tr: torch.Tensor, y_tr: torch.Tensor, seed: int) -> StandardTopKSoftmaxRouter:
    d, M = X_tr.size(-1), 256
    centroids = torch.stack([F.normalize(X_tr[y_tr == i].mean(dim=0), dim=0) for i in range(M)])
    set_all_seeds(seed)
    r_soft = StandardTopKSoftmaxRouter(d, M, top_k=2, tau=0.08, aux_loss_coef=0.02, normalize_input=True)
    r_soft.init_from_prototypes(centroids)
    opt = torch.optim.AdamW(r_soft.parameters(), lr=0.04, weight_decay=1e-3)
    r_soft.train()
    for _ in range(60):
        opt.zero_grad()
        out = r_soft(X_tr)
        loss = F.cross_entropy(out.energies, y_tr) + out.aux_loss
        loss.backward()
        opt.step()
    return r_soft


def _fit_sigmoid_test_b(X_tr: torch.Tensor, y_tr: torch.Tensor, seed: int) -> SigmoidTopKRouter:
    d, M = X_tr.size(-1), 256
    centroids = torch.stack([F.normalize(X_tr[y_tr == i].mean(dim=0), dim=0) for i in range(M)])
    set_all_seeds(seed)
    r_sig = SigmoidTopKRouter(
        d, M, top_k=2, tau=0.08, bias_update_rate=0.005, normalize_input=True, use_logit_bias=True
    )
    r_sig.init_from_prototypes(centroids)
    with torch.no_grad():
        r_sig.gate.bias.fill_(-0.5)
    opt = torch.optim.AdamW(r_sig.parameters(), lr=0.04, weight_decay=1e-3)
    y_oh = F.one_hot(y_tr, num_classes=M).float()
    pos_w = torch.full((M,), float(M - 1) * 0.25)
    r_sig.train()
    for _ in range(60):
        opt.zero_grad()
        logits = r_sig.gate(X_tr) / r_sig.tau
        loss = F.binary_cross_entropy_with_logits(logits, y_oh, pos_weight=pos_w)
        loss.backward()
        opt.step()
        with torch.no_grad():
            r_sig.update_load_bias(r_sig(X_tr).alpha)
    return r_sig


def run_test_b() -> dict:
    router_order = [
        "StandardTopKSoftmax",
        "ThresholdedTopKSoftmax",
        "SigmoidTopK",
        "ThresholdedSigmoidTopK",
        "GlobalCosineGate",
        "WorkFunctionRouter",
    ]
    per_router_seeds: Dict[str, List[dict]] = {n: [] for n in router_order}
    geom_list = []

    for seed in SEEDS:
        _, X_tr, y_tr, X_te, y_te, ood_dict, geom_stats = generate_test_b_manifold(seed)
        geom_list.append(geom_stats)
        d, M = 256, 256
        dense_mask = y_te < 200
        sparse_mask = y_te >= 200
        centroids = torch.stack([F.normalize(X_tr[y_tr == i].mean(dim=0), dim=0) for i in range(M)])

        # 1. StandardTopKSoftmax + Post-Hoc OOF ThresholdedTopKSoftmax (4-fold stratified OOF, q=0.05)
        r_soft = _fit_softmax_test_b(X_tr, y_tr, seed)
        oof_soft = collect_oof_scores_cls(X_tr, y_tr, _fit_softmax_test_b, n_folds=4, seed=seed)
        r_soft_thr = PostHocThresholdRouter(copy.deepcopy(r_soft))
        r_soft_thr.set_threshold_from_scores(oof_soft, quantile=0.05)

        # 2. SigmoidTopK + Post-Hoc OOF ThresholdedSigmoidTopK (4-fold stratified OOF, q=0.05)
        r_sig = _fit_sigmoid_test_b(X_tr, y_tr, seed)
        oof_sig = collect_oof_scores_cls(X_tr, y_tr, _fit_sigmoid_test_b, n_folds=4, seed=seed)
        r_sig_thr = PostHocThresholdRouter(copy.deepcopy(r_sig))
        r_sig_thr.set_threshold_from_scores(oof_sig, quantile=0.05)

        # 3. GlobalCosineGate (ValenceShell v1: flat threshold=0.55, tau=0.12)
        set_all_seeds(seed)
        r_cos = GlobalCosineGateRouter(d, M, top_k=2, threshold=0.55, tau=0.12, use_whitener=False)
        r_cos.init_from_prototypes(centroids)

        # 4. WorkFunctionRouter (Unified sample-size-aware Blom calibration, z_id=None -> ZERO per-test manual z_id!)
        set_all_seeds(seed)
        r_wf = WorkFunctionRouter(
            d_model=d,
            num_experts=M,
            top_k=2,
            init_lambda=0.80,
            init_phi=0.25,
            kappa_pauli=0.65,
            beta_yuk=0.5,
            tau_emit=0.025,
            gamma_0=0.25,
            tau_tun=0.18,
            kappa_tun=0.5,
            use_whitener=False,
            use_wkb=True,
        )
        r_wf.init_from_prototypes(centroids)
        r_wf.calibrate_from_clusters(
            X_tr, y_tr, X_vacuum=None, z_id=None, lam_scale=1.0, use_loo_correction=True, loo_power=1.0
        )

        routers = {
            "StandardTopKSoftmax": r_soft,
            "ThresholdedTopKSoftmax": r_soft_thr,
            "SigmoidTopK": r_sig,
            "ThresholdedSigmoidTopK": r_sig_thr,
            "GlobalCosineGate": r_cos,
            "WorkFunctionRouter": r_wf,
        }
        for name in router_order:
            rtr = routers[name]
            m = evaluate_router_classification(rtr, X_te, y_te, ood_dict, dense_mask)
            with torch.no_grad():
                out_te = rtr(X_te)
                act = out_te.alpha.sum(dim=-1) > 0.0
                corr = act & (out_te.alpha.argmax(dim=-1) == y_te)
                m["dense_acc"] = corr[dense_mask].float().mean().item() * 100.0
                m["sparse_acc"] = corr[sparse_mask].float().mean().item() * 100.0
                m["dense_false_silence"] = (~act[dense_mask]).float().mean().item() * 100.0
                m["sparse_false_silence"] = (~act[sparse_mask]).float().mean().item() * 100.0
            per_router_seeds[name].append(m)

    return {
        "geometry": {
            "dense_intra_cluster_nn_cos": float(np.mean([x["dense_intra_cluster_nn_cos"] for x in geom_list])),
            "sparse_nn_cos": float(np.mean([x["sparse_nn_cos"] for x in geom_list])),
        },
        "routers": {name: aggregate_seeds(vals) for name, vals in per_router_seeds.items()},
    }


# ==============================================================================
# Test C: End-to-End 16-Expert MoE Training + OOF Thresholded Baselines + r_vac Sensitivity
# ==============================================================================

class MoEModel(nn.Module):
    """16-expert MoE with an immutable zero-delta Proton vacuum path (alpha_0)."""

    def __init__(self, router: nn.Module, d_in: int, d_out: int, num_experts: int = 16, d_hidden: int = 32):
        super().__init__()
        self.router = router
        self.num_experts = num_experts
        self.w1 = nn.Parameter(torch.randn(num_experts, d_in, d_hidden) * (1.0 / math.sqrt(d_in)))
        self.b1 = nn.Parameter(torch.zeros(num_experts, d_hidden))
        self.w2 = nn.Parameter(torch.randn(num_experts, d_hidden, d_out) * (1.0 / math.sqrt(d_hidden)))
        self.b2 = nn.Parameter(torch.zeros(num_experts, d_out))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, RouterOutput]:
        r_out: RouterOutput = self.router(x)
        h = F.gelu(torch.einsum("bd,mdh->bmh", x, self.w1) + self.b1.unsqueeze(0))
        e_out = torch.einsum("bmh,mho->bmo", h, self.w2) + self.b2.unsqueeze(0)
        y_delta = torch.einsum("bm,bmo->bo", r_out.alpha, e_out)
        return y_delta, r_out


def generate_test_c_data(seed: int, d_in: int = 64, d_out: int = 16, num_clusters: int = 16):
    g = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(d_in, d_in, generator=g))
    centers = Q[:num_clusters]

    W_true = torch.randn(num_clusters, d_in, d_out, generator=g) * (1.5 / math.sqrt(d_in))
    b_true = torch.randn(num_clusters, d_out, generator=g) * 0.8

    def sample_id(n_per: int):
        xs, ys, cids = [], [], []
        for c in range(num_clusters):
            eps = torch.randn(n_per, d_in, generator=g)
            eps = eps - (eps @ centers[c]).unsqueeze(-1) * centers[c]
            eps = F.normalize(eps, dim=-1)
            x = F.normalize(centers[c].unsqueeze(0) + 0.35 * eps, dim=-1)
            y = torch.tanh(x @ W_true[c] + b_true[c])
            xs.append(x)
            ys.append(y)
            cids.append(torch.full((n_per,), c, dtype=torch.long))
        return torch.cat(xs), torch.cat(ys), torch.cat(cids)

    X_tr, Y_tr, C_tr = sample_id(40)   # 640 train
    X_te, Y_te, C_te = sample_id(20)   # 320 test

    orth_sub = Q[num_clusters:]
    z_ood = torch.randn(200, orth_sub.size(0), generator=g)
    X_ood = F.normalize(z_ood @ orth_sub, dim=-1)
    return X_tr, Y_tr, C_tr, X_te, Y_te, C_te, X_ood


def _build_and_train_moe(
    rtr: nn.Module,
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    seed: int,
    d_in: int = 64,
    d_out: int = 16,
    M: int = 16,
    epochs: int = 90,
) -> Tuple[MoEModel, float]:
    set_all_seeds(seed + 1000)
    model = MoEModel(rtr, d_in, d_out, num_experts=M, d_hidden=32)
    model.eval()
    with torch.no_grad():
        _, init_out = model(X_tr[:64])
        init_silence = (init_out.alpha.sum(dim=-1) == 0.0).float().mean().item() * 100.0

    opt = torch.optim.Adam(model.parameters(), lr=0.015)
    batch_size = 64
    n_tr = X_tr.size(0)
    g_shuf = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n_tr, generator=g_shuf)
        for b0 in range(0, n_tr, batch_size):
            idx = perm[b0 : b0 + batch_size]
            xb, yb = X_tr[idx], Y_tr[idx]
            opt.zero_grad()
            pred, r_out = model(xb)
            loss = F.mse_loss(pred, yb) + r_out.aux_loss
            loss.backward()
            opt.step()
            if isinstance(rtr, SigmoidTopKRouter):
                rtr.update_load_bias(r_out.alpha)
    return model, init_silence


def _eval_moe(model: MoEModel, init_silence: float, X_te: torch.Tensor, Y_te: torch.Tensor, X_ood: torch.Tensor, M: int = 16) -> Dict[str, float]:
    model.eval()
    with torch.no_grad():
        pred_te, out_te = model(X_te)
        mse_te = F.mse_loss(pred_te, Y_te).item()

        alpha_sum = out_te.alpha.sum(dim=-1)
        false_silence = (alpha_sum == 0.0).float().mean().item() * 100.0
        expert_mass = out_te.alpha.mean(dim=0)
        total_mass = expert_mass.sum().item()
        if total_mass > 1e-8:
            p_exp = expert_mass / total_mass
            awake_experts = int((p_exp >= 0.01).sum().item())
            ent = -(p_exp * torch.log(p_exp.clamp(min=1e-12))).sum().item()
            norm_entropy = ent / math.log(M)
        else:
            awake_experts = 0
            norm_entropy = 0.0

        pred_ood, out_ood = model(X_ood)
        ood_silence = (out_ood.alpha.sum(dim=-1) == 0.0).float().mean().item() * 100.0
        ood_leak_norm = pred_ood.norm(dim=-1).mean().item()
        auroc = compute_auroc(out_te.ood_score, out_ood.ood_score)

    return {
        "init_silence_pct": init_silence,
        "test_mse": mse_te,
        "awake_experts": float(awake_experts),
        "norm_entropy": norm_entropy,
        "false_silence": false_silence,
        "exact_ood_silence": ood_silence,
        "ood_leak_l2": ood_leak_norm,
        "ood_auroc": auroc,
    }


def _collect_oof_scores_moe(
    router_factory: Callable[[int], nn.Module],
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    C_tr: torch.Tensor,
    n_folds: int,
    seed: int,
) -> torch.Tensor:
    folds = make_stratified_folds(C_tr, n_folds=n_folds, seed=seed)
    oof_scores = torch.empty(X_tr.size(0), dtype=torch.float32)
    for f_idx, (tr_i, va_i) in enumerate(folds):
        rtr_f = router_factory(seed + 31 * f_idx)
        m_f, _ = _build_and_train_moe(rtr_f, X_tr[tr_i], Y_tr[tr_i], seed + 31 * f_idx)
        m_f.eval()
        with torch.no_grad():
            _, out_va = m_f(X_tr[va_i])
            oof_scores[va_i] = out_va.ood_score.float()
    return oof_scores


def run_test_c() -> Tuple[dict, dict]:
    d_in, d_out, M = 64, 16, 16
    router_names = [
        "StandardTopKSoftmax",
        "ThresholdedTopKSoftmax",
        "SigmoidTopK",
        "ThresholdedSigmoidTopK",
        "GlobalCosineGate",
        "WorkFunction_NaiveReLU",
        "WorkFunction_WKB",
    ]
    per_router_seeds: Dict[str, List[dict]] = {n: [] for n in router_names}
    r_vac_values = [0.98, 1.08, 1.18]
    rvac_seeds: Dict[str, List[dict]] = {f"r_vac={v:.2f}": [] for v in r_vac_values}

    for seed in SEEDS:
        X_tr, Y_tr, C_tr, X_te, Y_te, C_te, X_ood = generate_test_c_data(seed, d_in, d_out, M)

        # 1. StandardTopKSoftmax + Post-Hoc OOF ThresholdedTopKSoftmax (4-fold OOF, q=0.05)
        def _mk_soft(s: int):
            set_all_seeds(s + 1000)
            return StandardTopKSoftmaxRouter(d_in, M, top_k=2, tau=0.2, aux_loss_coef=0.05, normalize_input=True)

        m_soft, sil_soft = _build_and_train_moe(_mk_soft(seed), X_tr, Y_tr, seed)
        per_router_seeds["StandardTopKSoftmax"].append(_eval_moe(m_soft, sil_soft, X_te, Y_te, X_ood, M))

        oof_soft = _collect_oof_scores_moe(_mk_soft, X_tr, Y_tr, C_tr, n_folds=4, seed=seed)
        m_soft_thr = copy.deepcopy(m_soft)
        thr_soft_rtr = PostHocThresholdRouter(m_soft_thr.router)
        thr_soft_rtr.set_threshold_from_scores(oof_soft, quantile=0.05)
        m_soft_thr.router = thr_soft_rtr
        per_router_seeds["ThresholdedTopKSoftmax"].append(_eval_moe(m_soft_thr, sil_soft, X_te, Y_te, X_ood, M))

        # 2. SigmoidTopK + Post-Hoc OOF ThresholdedSigmoidTopK (4-fold OOF, q=0.05)
        def _mk_sig(s: int):
            set_all_seeds(s + 1000)
            return SigmoidTopKRouter(d_in, M, top_k=2, tau=0.2, bias_update_rate=0.02, normalize_input=True)

        m_sig, sil_sig = _build_and_train_moe(_mk_sig(seed), X_tr, Y_tr, seed)
        per_router_seeds["SigmoidTopK"].append(_eval_moe(m_sig, sil_sig, X_te, Y_te, X_ood, M))

        oof_sig = _collect_oof_scores_moe(_mk_sig, X_tr, Y_tr, C_tr, n_folds=4, seed=seed)
        m_sig_thr = copy.deepcopy(m_sig)
        thr_sig_rtr = PostHocThresholdRouter(m_sig_thr.router)
        thr_sig_rtr.set_threshold_from_scores(oof_sig, quantile=0.05)
        m_sig_thr.router = thr_sig_rtr
        per_router_seeds["ThresholdedSigmoidTopK"].append(_eval_moe(m_sig_thr, sil_sig, X_te, Y_te, X_ood, M))

        # 3. GlobalCosineGate
        set_all_seeds(seed + 1000)
        r_cos = GlobalCosineGateRouter(d_in, M, top_k=2, threshold=0.55, tau=0.12, use_whitener=False)
        m_cos, sil_cos = _build_and_train_moe(r_cos, X_tr, Y_tr, seed)
        per_router_seeds["GlobalCosineGate"].append(_eval_moe(m_cos, sil_cos, X_te, Y_te, X_ood, M))

        # 4. WorkFunction_NaiveReLU (identical Continuum Vacuum Floor + Vacuum Capture + Pauli, NO WKB)
        set_all_seeds(seed + 1000)
        r_naive = WorkFunctionRouter(
            d_in, M, top_k=2, init_lambda=0.60, init_phi=0.35,
            kappa_pauli=0.5, beta_yuk=0.5, tau_emit=0.05, gamma_0=0.25,
            tau_tun=0.18, kappa_tun=0.6, r_vac=1.08,
            vac_capture_coef=0.10, pauli_repulse_coef=0.25, pauli_margin=0.35,
            use_wkb=False,
        )
        with torch.no_grad():
            r_naive.raw_phi.fill_(-1.0)
        m_naive, sil_naive = _build_and_train_moe(r_naive, X_tr, Y_tr, seed)
        per_router_seeds["WorkFunction_NaiveReLU"].append(_eval_moe(m_naive, sil_naive, X_te, Y_te, X_ood, M))

        # 5. WorkFunction_WKB + 3-value r_vac sensitivity check (r_vac in [0.98, 1.08, 1.18])
        for rv in r_vac_values:
            set_all_seeds(seed + 1000)
            r_wkb = WorkFunctionRouter(
                d_in, M, top_k=2, init_lambda=0.60, init_phi=0.35,
                kappa_pauli=0.5, beta_yuk=0.5, tau_emit=0.05, gamma_0=0.25,
                tau_tun=0.18, kappa_tun=0.6, r_vac=rv,
                vac_capture_coef=0.10, pauli_repulse_coef=0.25, pauli_margin=0.35,
                use_wkb=True,
            )
            with torch.no_grad():
                r_wkb.raw_phi.fill_(-1.0)
            m_wkb, sil_wkb = _build_and_train_moe(r_wkb, X_tr, Y_tr, seed)
            eval_wkb = _eval_moe(m_wkb, sil_wkb, X_te, Y_te, X_ood, M)
            rvac_seeds[f"r_vac={rv:.2f}"].append(eval_wkb)
            if abs(rv - 1.08) < 1e-6:
                per_router_seeds["WorkFunction_WKB"].append(eval_wkb)

    main_c = {name: aggregate_seeds(vals) for name, vals in per_router_seeds.items()}
    sens_c = {k: aggregate_seeds(vals) for k, vals in rvac_seeds.items()}
    return main_c, sens_c


# ==============================================================================
# Latency Profiling at M=256
# ==============================================================================

def profile_latency_m256() -> dict:
    d, M = 256, 256
    r_soft = StandardTopKSoftmaxRouter(d, M, top_k=2, normalize_input=True)
    r_sig = SigmoidTopKRouter(d, M, top_k=2, normalize_input=True)
    routers = {
        "StandardTopKSoftmax": r_soft,
        "ThresholdedTopKSoftmax": PostHocThresholdRouter(copy.deepcopy(r_soft), threshold=0.0),
        "SigmoidTopK": r_sig,
        "ThresholdedSigmoidTopK": PostHocThresholdRouter(copy.deepcopy(r_sig), threshold=0.5),
        "GlobalCosineGate": GlobalCosineGateRouter(d, M, top_k=2, use_whitener=False),
        "WorkFunctionRouter": WorkFunctionRouter(d, M, top_k=2, use_whitener=False),
    }
    res = {}
    for name, rtr in routers.items():
        rtr.eval()
        res[name] = {}
        for bs in [1, 64]:
            x = F.normalize(torch.randn(bs, d), dim=-1)
            with torch.no_grad():
                for _ in range(30):
                    _ = rtr(x)
                iters = 300 if bs == 1 else 150
                t0 = time.perf_counter()
                for _ in range(iters):
                    _ = rtr(x)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0 / iters
            res[name][f"B{bs}_ms"] = round(elapsed_ms, 4)
    return res


# ==============================================================================
# Pretty Table Printing & Main Entrypoint
# ==============================================================================

def fmt_ms(stat: Dict[str, float], digits: int = 1) -> str:
    return f"{stat['mean']:.{digits}f} ± {stat['std']:.{digits}f}"


def main():
    t_start = time.time()
    cache_path = os.path.join(_THIS_DIR, "gemma3_feature_cache.pt")
    cache = torch.load(cache_path, weights_only=False)
    print(f"[Bench Round-2 Fair Audit] Loaded Gemma-3-1B cache ({cache['model']}, d={cache['d_model']})")

    print("\n=== Test A: Real Gemma-3-1B Crowded-Domain + OOD + Self-Vacuum (3 seeds, Fair Trained Baselines) ===")
    res_a = run_test_a(cache)
    for mode in ["L8", "L4+L8"]:
        print(f"\n--- Test A ({mode}) ---")
        hdr = f"{'Router':24s} | {'ID ACC%':12s} | {'Crowd ACC%':12s} | {'OOD Sil%':12s} | {'FalseSil%':12s} | {'AUROC':11s} | {'Bleed%':11s}"
        print(hdr)
        print("-" * len(hdr))
        for name, m in res_a[mode].items():
            print(
                f"{name:24s} | {fmt_ms(m['in_domain_acc']):12s} | {fmt_ms(m['crowded_acc']):12s} | "
                f"{fmt_ms(m['exact_ood_silence']):12s} | {fmt_ms(m['false_silence']):12s} | "
                f"{fmt_ms(m['ood_auroc'], 3):11s} | {fmt_ms(m['crowded_bleed']):11s}"
            )
            if name in ("ThresholdedTopKSoftmax", "ThresholdedSigmoidTopK", "GlobalCosineGate_Fair", "WorkFunctionRouter"):
                print(
                    f"   OOD Silence breakdown -> near={m['silence_ood_near']['mean']:.1f}%, "
                    f"far={m['silence_ood_far']['mean']:.1f}%, self={m['silence_self_general']['mean']:.1f}%, "
                    f"junk={m['silence_pathogen_junk']['mean']:.1f}%"
                )

    print("\n=== Test B: M=256 Heterogeneous-Density Manifold (3 seeds, Unified Blom z(n_i)) ===")
    res_b = run_test_b()
    print(f"Manifold geometry: dense_nn_cos={res_b['geometry']['dense_intra_cluster_nn_cos']:.3f}, sparse_nn_cos={res_b['geometry']['sparse_nn_cos']:.3f}")
    hdr = f"{'Router':24s} | {'ID ACC%':12s} | {'Dense%':12s} | {'Sparse%':12s} | {'OOD Sil%':12s} | {'FalseSil%':12s} | {'AUROC':11s} | {'Bleed%':11s}"
    print(hdr)
    print("-" * len(hdr))
    for name, m in res_b["routers"].items():
        print(
            f"{name:24s} | {fmt_ms(m['in_domain_acc']):12s} | {fmt_ms(m['dense_acc']):12s} | "
            f"{fmt_ms(m['sparse_acc']):12s} | {fmt_ms(m['exact_ood_silence']):12s} | "
            f"{fmt_ms(m['false_silence']):12s} | {fmt_ms(m['ood_auroc'], 3):11s} | {fmt_ms(m['crowded_bleed']):11s}"
        )
        if name in ("ThresholdedTopKSoftmax", "ThresholdedSigmoidTopK", "GlobalCosineGate", "WorkFunctionRouter"):
            print(
                f"   Detail -> dense_near_ood_sil={m['silence_dense_near_ood']['mean']:.1f}%, "
                f"far_ood_sil={m['silence_far_ood']['mean']:.1f}%, "
                f"dense_false_sil={m['dense_false_silence']['mean']:.1f}%, "
                f"sparse_false_sil={m['sparse_false_silence']['mean']:.1f}%"
            )

    print("\n=== Test C: End-to-End 16-Expert MoE Training from Random Keys (3 seeds) ===")
    res_c, res_c_rvac = run_test_c()
    hdr = f"{'Router':24s} | {'InitSil%':8s} | {'Test MSE':14s} | {'Awake/16':10s} | {'Entropy':11s} | {'FalseSil%':10s} | {'OOD Sil%':12s} | {'OOD Leak':12s} | {'AUROC':11s}"
    print(hdr)
    print("-" * len(hdr))
    for name, m in res_c.items():
        print(
            f"{name:24s} | {m['init_silence_pct']['mean']:8.1f} | {fmt_ms(m['test_mse'], 4):14s} | "
            f"{fmt_ms(m['awake_experts'], 1):10s} | {fmt_ms(m['norm_entropy'], 3):11s} | "
            f"{fmt_ms(m['false_silence'], 1):10s} | {fmt_ms(m['exact_ood_silence']):12s} | "
            f"{fmt_ms(m['ood_leak_l2'], 4):12s} | {fmt_ms(m['ood_auroc'], 3):11s}"
        )

    print("\n--- Test C r_vac Sensitivity Check (WorkFunction_WKB, 3 seeds) ---")
    hdr_s = f"{'Setting':14s} | {'Test MSE':14s} | {'Awake/16':10s} | {'Entropy':11s} | {'FalseSil%':10s} | {'OOD Sil%':12s} | {'OOD Leak':12s} | {'AUROC':11s}"
    print(hdr_s)
    print("-" * len(hdr_s))
    for k, m in res_c_rvac.items():
        print(
            f"{k:14s} | {fmt_ms(m['test_mse'], 4):14s} | {fmt_ms(m['awake_experts'], 1):10s} | "
            f"{fmt_ms(m['norm_entropy'], 3):11s} | {fmt_ms(m['false_silence'], 1):10s} | "
            f"{fmt_ms(m['exact_ood_silence']):12s} | {fmt_ms(m['ood_leak_l2'], 4):12s} | {fmt_ms(m['ood_auroc'], 3):11s}"
        )

    print("\n=== Profiling Forward Routing Latency at M=256 ===")
    res_lat = profile_latency_m256()
    for name, m in res_lat.items():
        print(f"  {name:24s}: B=1 -> {m['B1_ms']:.4f} ms | B=64 -> {m['B64_ms']:.4f} ms")

    payload = {
        "audit_round": 2,
        "seeds": SEEDS,
        "unified_calibration_rule": "Blom order-statistic predictive quantile: z(n_i) = Phi^{-1}((n_i - 3/8)/(n_i + 1/4)) * sqrt(1 + 1/n_i) with exact LOO radius debiasing",
        "elapsed_seconds": round(time.time() - t_start, 2),
        "test_a_gemma3_1b": res_a,
        "test_b_m256_heterogeneous": res_b,
        "test_c_e2e_moe_16": res_c,
        "test_c_r_vac_sensitivity": res_c_rvac,
        "latency_m256": res_lat,
    }
    out_path = os.path.join(_THIS_DIR, "results_work_function.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[Bench] Saved complete Round-2 results to {out_path} in {payload['elapsed_seconds']:.1f}s")


if __name__ == "__main__":
    main()
