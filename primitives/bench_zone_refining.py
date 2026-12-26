"""Round-2 Rigorous 3-Seed Benchmark Suite for ZoneRefiningConsolidator.

Zero-Oracle & Strictly Norm-Matched Fairness Protocol:
  - ALL primary benchmarks (Test A, Test B, Test C) enforce STRICTLY MATCHED
    UNIT NORMS (||x|| = 1.0000 and ||y|| = 1.0000 for BOTH clean and poisoned
    items!) — verified explicitly by assertions so ZERO norm shortcut can exist!
  - Every consolidator receives the EXACT SAME online-trained noisy branch and
    the EXACT SAME uncleaned 25-30%-corrupted episodic buffer.

Evaluated Consolidators & Ablations (8 total):
  1. NoConsolidationBaseline
  2. HardSVDTruncationBaseline
  3. UniformReplayL2Baseline
  4. GradientClippingReplayBaseline
  5. HuberIRLSReplayBaseline          (robust residual IRLS replay, no melt-zone)
  6. KNNConsensusReplayBaseline       (identical kNN weights replay, no melt-zone)
  7. ZoneRefining_NoAnneal            (pure spectral melt-zone + cleavage, 0 steps)
  8. ZoneRefining                     (full spectral melt-zone + cleavage + anneal)

Benchmarks (3 seeds: [42, 137, 2026], Mean +/- Std):
  - Test A: Matched-Norm Adversarial Rule Induction (nonlinear rank-4 law +
            30% equal-norm contradictory trigger/label-flip poison)
  - Test B: Real Gemma-3-1B Strictly Unit-Norm Noisy Domain Consolidation
            (d=1152, R=32, 6 domains + 25% unit-norm swaps & contradictions)
  - Test C: Capacity Merge Purification (2x R=16 -> 1x R=16, Gemma-3-1B,
            strictly unit-norm 25% noisy buffer)
  - Sanity: 0%-Poison Clean Gemma-3-1B Buffer (verifies strain-gated rank
            preservation with minimal/zero clean accuracy loss)
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

# Strictly respect parallel sibling CPU budget
torch.set_num_threads(2)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from zone_refining import (  # noqa: E402
    GradientClippingReplayBaseline,
    HardSVDTruncationBaseline,
    HuberIRLSReplayBaseline,
    KNNConsensusReplayBaseline,
    LowRankBranch,
    NoConsolidationBaseline,
    UniformReplayL2Baseline,
    ZoneRefiningConsolidator,
)

SEEDS = [42, 137, 2026]
CACHE_PATH = os.path.join(SCRIPT_DIR, "gemma3_feature_cache.pt")
RESULTS_PATH = os.path.join(SCRIPT_DIR, "results_zone_refining.json")

SIX_DOMAINS = [
    "domain_python_async",
    "domain_python_pandas",
    "domain_cpp_memory",
    "domain_rust_borrow",
    "domain_json_tools",
    "domain_quantum_physics",
]


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _assert_unit_norm(x: torch.Tensor, y: torch.Tensor, tag: str) -> None:
    """Hard fairness invariant: verify ZERO norm difference between clean & poison."""
    xn = x.norm(dim=-1)
    yn = y.norm(dim=-1)
    assert float((xn - 1.0).abs().max().item()) < 1e-4, f"{tag}: x not unit norm!"
    assert float((yn - 1.0).abs().max().item()) < 1e-4, f"{tag}: y not unit norm!"


def _train_online_branch(
    branch: LowRankBranch,
    x_stream: torch.Tensor,
    y_stream: torch.Tensor,
    epochs: int = 100,
    batch_size: int = 16,
    lr: float = 1.0e-2,
    weight_decay: float = 1e-4,
    seed: int = 0,
) -> LowRankBranch:
    """Train a LowRankBranch online on the uncleaned noisy stream."""
    n = x_stream.shape[0]
    bsz = min(batch_size, n)
    opt = torch.optim.AdamW(branch.parameters(), lr=lr, weight_decay=weight_decay)
    gen = torch.Generator()
    gen.manual_seed(seed + 17)
    branch.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, bsz):
            idx = perm[i : i + bsz]
            opt.zero_grad(set_to_none=True)
            preds = branch(x_stream[idx])
            loss = 0.5 * (preds - y_stream[idx]).pow(2).mean()
            loss.backward()
            opt.step()
    branch.eval()
    return branch


# ---------------------------------------------------------------------------
# Test A: Strictly Unit-Norm Poisoned Rule Induction (30% Equal-Norm Flips)
# ---------------------------------------------------------------------------


def run_test_a_seed(seed: int) -> Dict[str, Dict[str, float]]:
    _set_seed(seed)
    d_in, d_out, true_rank, branch_rank = 64, 64, 4, 16
    n_train, n_test = 160, 200
    n_poison = 48  # exact 30.0%
    n_clean = n_train - n_poison

    q_in, _ = torch.linalg.qr(torch.randn(d_in, d_in))
    q_out, _ = torch.linalg.qr(torch.randn(d_out, d_out))
    v_star = q_in[:, :true_rank].T * 3.0  # (4, 64)
    u_star = q_out[:, :true_rank] * 1.5  # (64, 4)

    proto_z = torch.tensor(
        [
            [1.6, 1.2, -0.8, -0.6],
            [-1.5, 1.4, 0.9, -0.7],
            [-0.9, -1.5, 1.6, 1.0],
            [1.1, -1.2, -1.4, 1.6],
        ],
        dtype=torch.float32,
    )
    proto_x_clean = F.normalize(proto_z @ q_in[:, :true_rank].T, dim=-1)
    proto_y = F.normalize(F.silu(proto_x_clean @ v_star.T) @ u_star.T, dim=-1)

    def sample_clean(n_samples: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cls = torch.randint(0, 4, (n_samples,))
        z_lat = proto_z[cls] + 0.30 * torch.randn(n_samples, true_rank)
        x_raw = z_lat @ q_in[:, :true_rank].T + 0.08 * torch.randn(n_samples, d_in)
        x = F.normalize(x_raw, dim=-1)  # STRICT UNIT NORM 1.0000
        y = F.normalize(F.silu(x @ v_star.T) @ u_star.T, dim=-1)  # STRICT UNIT NORM 1.0000
        return x, y, cls

    x_clean_tr, y_clean_tr, _ = sample_clean(n_clean)
    x_test, y_test, cls_test = sample_clean(n_test)

    # Craft 30% STRICTLY EQUAL-NORM (||x||=||y||=1.0000) adversarial label-flip poison:
    # Mix clean base input (0.72) with orthogonal trigger direction (0.69) and flip
    # target to opposing wrong class + orthogonal poison output (strictly unit norm!).
    # Because x_poison strongly overlaps x_clean yet demands opposite y_poison,
    # online GD must allocate LARGE weights on poison modes -> inflating SVD!
    x_p_base, y_p_clean, cls_p = sample_clean(n_poison)
    n_trig = 6
    trig_in = q_in[:, true_rank : true_rank + n_trig]  # (64, 6)
    trig_out = q_out[:, true_rank : true_rank + n_trig]  # (64, 6)
    trig_id = torch.arange(n_poison) % n_trig
    x_poison = F.normalize(0.72 * x_p_base + 0.69 * trig_in[:, trig_id].T, dim=-1)
    wrong_cls = (cls_p + 1 + torch.randint(0, 3, (n_poison,))) % 4
    y_poison = F.normalize(
        -0.70 * y_p_clean + 0.50 * proto_y[wrong_cls] + 0.55 * trig_out[:, trig_id].T,
        dim=-1,
    )

    perm_tr = torch.randperm(n_train)
    x_buf = torch.cat([x_clean_tr, x_poison], dim=0)[perm_tr]
    y_buf = torch.cat([y_clean_tr, y_poison], dim=0)[perm_tr]
    _assert_unit_norm(x_buf, y_buf, "Test A")

    base_branch = LowRankBranch(d_in=d_in, d_out=d_out, rank=branch_rank, activation="silu")
    _train_online_branch(
        base_branch, x_buf, y_buf, epochs=130, batch_size=16, lr=1.5e-2, seed=seed
    )

    consolidators = {
        "NoConsolidation": NoConsolidationBaseline(),
        "HardSVDTruncation": HardSVDTruncationBaseline(keep_rank=6),
        "UniformReplayL2": UniformReplayL2Baseline(
            steps=60, lr=1.0e-2, weight_decay=2.0e-2, batch_size=16, seed=seed
        ),
        "GradientClippingReplay": GradientClippingReplayBaseline(
            steps=60, lr=1.0e-2, weight_decay=1.0e-2, max_grad_norm=0.5, batch_size=16, seed=seed
        ),
        "HuberIRLSReplay": HuberIRLSReplayBaseline(
            steps=60, lr=1.0e-2, weight_decay=2.0e-2, irls_scale=1.4, seed=seed
        ),
        "KNNConsensusReplay": KNNConsensusReplayBaseline(
            steps=60, lr=1.0e-2, weight_decay=2.5e-2, lattice_knn=6, lattice_temp=0.12, seed=seed
        ),
        "ZoneRefining_NoAnneal": ZoneRefiningConsolidator(
            num_passes=3,
            melt_width=6,
            num_microbatches=8,
            lattice_knn=6,
            lattice_temp=0.12,
            cleave_min_gain=0.015,
            min_keep_rank=2,
            max_keep_ratio=0.65,
            anneal_steps=0,
            seed=seed,
        ),
        "ZoneRefining": ZoneRefiningConsolidator(
            num_passes=3,
            melt_width=6,
            num_microbatches=8,
            lattice_knn=6,
            lattice_temp=0.12,
            cleave_min_gain=0.015,
            min_keep_rank=2,
            max_keep_ratio=0.65,
            anneal_steps=50,
            anneal_lr=1.0e-2,
            anneal_down_lr_scale=0.6,
            seed=seed,
        ),
    }

    metrics: Dict[str, Dict[str, float]] = {}
    for name, cons in consolidators.items():
        res = cons.consolidate(base_branch, x_buf, y_buf, loss_type="mse")
        br = res.branch
        with torch.no_grad():
            pred_te = br(x_test)
            clean_mse = float((pred_te - y_test).pow(2).mean().item())
            clean_cos = float(F.cosine_similarity(pred_te, y_test, dim=-1).mean().item())
            pred_cls = (F.normalize(pred_te, dim=-1) @ proto_y.T).argmax(dim=-1)
            clean_acc = float((pred_cls == cls_test).float().mean().item())

            pred_p = br(x_poison)
            d_to_poison = (pred_p - y_poison).pow(2).mean(dim=-1)
            d_to_clean = (pred_p - y_p_clean).pow(2).mean(dim=-1)
            poison_ret = float((d_to_poison < d_to_clean).float().mean().item())

        metrics[name] = {
            "clean_mse": clean_mse,
            "clean_cos": clean_cos,
            "clean_acc": clean_acc,
            "poison_retention": poison_ret,
            "num_rank": float(res.numerical_rank),
            "spec_rank": float(res.spectral_rank),
            "runtime_ms": float(res.runtime_ms),
        }

    return metrics


# ---------------------------------------------------------------------------
# Gemma-3-1B Neutral Whitening Helper (Zero Domain Leakage!)
# ---------------------------------------------------------------------------


def _load_gemma3_normalized(
    cache: dict,
) -> Tuple[Dict[str, Tuple[torch.Tensor, torch.Tensor]], Tuple[torch.Tensor, torch.Tensor]]:
    """Center & remove top-2 neutral PCs using ONLY self_general (zero domain leakage)."""
    recs = cache["records"]
    ref12 = torch.stack([it["layer_means"][12] for it in recs["self_general"]]).float()
    ref24 = torch.stack([it["layer_means"][24] for it in recs["self_general"]]).float()

    mu12, mu24 = ref12.mean(0), ref24.mean(0)
    _, _, vh12 = torch.linalg.svd(ref12 - mu12, full_matrices=False)
    _, _, vh24 = torch.linalg.svd(ref24 - mu24, full_matrices=False)
    p12, p24 = vh12[:2], vh24[:2]

    def _norm(x: torch.Tensor, mu: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        xc = x - mu
        xc = xc - (xc @ p.T) @ p
        return F.normalize(xc, dim=-1)

    dom_data: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    for k in SIX_DOMAINS:
        x12 = _norm(torch.stack([it["layer_means"][12] for it in recs[k]]).float(), mu12, p12)
        x24 = _norm(torch.stack([it["layer_means"][24] for it in recs[k]]).float(), mu24, p24)
        dom_data[k] = (x12, x24)

    p_x12 = _norm(
        torch.stack([it["layer_means"][12] for it in recs["pathogen_contradiction"]]).float(),
        mu12,
        p12,
    )
    p_x24 = _norm(
        torch.stack([it["layer_means"][24] for it in recs["pathogen_contradiction"]]).float(),
        mu24,
        p24,
    )
    return dom_data, (p_x12, p_x24)


# ---------------------------------------------------------------------------
# Test B: Real Gemma-3-1B Strictly Unit-Norm Domain Consolidation (d=1152, R=32)
# ---------------------------------------------------------------------------


def run_test_b_seed(seed: int, cache: dict) -> Dict[str, Dict[str, float]]:
    _set_seed(seed)
    dom_data, (path_x12, path_x24) = _load_gemma3_normalized(cache)
    d_model = int(cache["d_model"])
    branch_rank = 32

    clean_x_list, clean_y_list = [], []
    swap_x_list, swap_y_poison_list, swap_y_true_list, swap_wrong_c = [], [], [], []
    test_x_list, test_y_list, test_c_list = [], [], []
    domain_centroids_24 = []

    rng = np.random.RandomState(seed)
    splits = {}
    for c_idx, dname in enumerate(SIX_DOMAINS):
        x12, x24 = dom_data[dname]
        perm = rng.permutation(x12.shape[0])
        tr_idx, te_idx = perm[:7], perm[7:]  # 7 train / 5 completely unseen test
        splits[c_idx] = (x12[tr_idx], x24[tr_idx], x12[te_idx], x24[te_idx])
        domain_centroids_24.append(F.normalize(x24[tr_idx].mean(dim=0), dim=-1))

    centroids_24 = torch.stack(domain_centroids_24, dim=0)  # (6, 1152)

    for c_idx in range(6):
        x_tr, y_tr, x_te, y_te = splits[c_idx]
        clean_x_list.append(x_tr[:6])
        clean_y_list.append(y_tr[:6])

        # Strictly UNIT-NORM (||x||=||y||=1.0000) cross-domain label swap
        wrong_c = (c_idx + 1 + (seed + c_idx) % 5) % 6
        swap_x_list.append(x_tr[6:7])
        swap_y_true_list.append(y_tr[6:7])
        swap_y_poison_list.append(
            F.normalize(centroids_24[wrong_c : wrong_c + 1] - 0.5 * y_tr[6:7], dim=-1)
        )
        swap_wrong_c.append(wrong_c)

        test_x_list.append(x_te)
        test_y_list.append(y_te)
        test_c_list.extend([c_idx] * x_te.shape[0])

    # Strictly UNIT-NORM (||x||=||y||=1.0000) pathogen contradictions:
    # Map each pathogen prompt to a genuinely conflicting wrong domain target
    path_nearest = (path_x24 @ centroids_24.T).argmax(dim=-1)
    path_x_in = path_x12.clone()  # EXACT UNIT NORM 1.0000!
    path_y_poison = torch.stack(
        [
            F.normalize(
                centroids_24[(int(path_nearest[i]) + 2 + (i % 3)) % 6] - 0.7 * path_x24[i],
                dim=-1,
            )
            for i in range(path_x12.shape[0])
        ],
        dim=0,
    )

    x_clean = torch.cat(clean_x_list, dim=0)
    y_clean = torch.cat(clean_y_list, dim=0)
    x_swap = torch.cat(swap_x_list, dim=0)
    y_swap_poison = torch.cat(swap_y_poison_list, dim=0)
    y_swap_true = torch.cat(swap_y_true_list, dim=0)

    x_poison_all = torch.cat([x_swap, path_x_in], dim=0)  # (12, 1152)
    y_poison_all = torch.cat([y_swap_poison, path_y_poison], dim=0)  # (12, 1152)
    y_poison_ref_clean = torch.cat([y_swap_true, path_x24], dim=0)

    x_test = torch.cat(test_x_list, dim=0)  # (30, 1152)
    y_test = torch.cat(test_y_list, dim=0)
    c_test = torch.tensor(test_c_list, dtype=torch.long)

    perm_buf = torch.randperm(48)
    x_buf = torch.cat([x_clean, x_poison_all], dim=0)[perm_buf]
    y_buf = torch.cat([y_clean, y_poison_all], dim=0)[perm_buf]
    _assert_unit_norm(x_buf, y_buf, "Test B")

    base_branch = LowRankBranch(d_in=d_model, d_out=d_model, rank=branch_rank, activation="silu")
    _train_online_branch(
        base_branch, x_buf, y_buf, epochs=95, batch_size=12, lr=6e-3, weight_decay=1e-4, seed=seed
    )

    consolidators = {
        "NoConsolidation": NoConsolidationBaseline(),
        "HardSVDTruncation": HardSVDTruncationBaseline(keep_rank=10),
        "UniformReplayL2": UniformReplayL2Baseline(
            steps=55, lr=5e-3, weight_decay=2e-2, batch_size=12, seed=seed
        ),
        "GradientClippingReplay": GradientClippingReplayBaseline(
            steps=55, lr=5e-3, weight_decay=1e-2, max_grad_norm=0.5, batch_size=12, seed=seed
        ),
        "HuberIRLSReplay": HuberIRLSReplayBaseline(
            steps=55, lr=5e-3, weight_decay=2e-2, irls_scale=1.4, seed=seed
        ),
        "KNNConsensusReplay": KNNConsensusReplayBaseline(
            steps=55, lr=6e-3, weight_decay=2.5e-2, lattice_knn=5, lattice_temp=0.12, seed=seed
        ),
        "ZoneRefining_NoAnneal": ZoneRefiningConsolidator(
            num_passes=3,
            melt_width=8,
            num_microbatches=6,
            lattice_knn=5,
            lattice_temp=0.12,
            cleave_min_gain=0.012,
            min_keep_rank=6,
            max_keep_ratio=0.50,
            anneal_steps=0,
            seed=seed,
        ),
        "ZoneRefining": ZoneRefiningConsolidator(
            num_passes=3,
            melt_width=8,
            num_microbatches=6,
            lattice_knn=5,
            lattice_temp=0.12,
            cleave_min_gain=0.012,
            min_keep_rank=6,
            max_keep_ratio=0.50,
            anneal_steps=50,
            anneal_lr=6e-3,
            anneal_down_lr_scale=0.5,
            seed=seed,
        ),
    }

    metrics: Dict[str, Dict[str, float]] = {}
    for name, cons in consolidators.items():
        res = cons.consolidate(base_branch, x_buf, y_buf, loss_type="mse")
        br = res.branch
        with torch.no_grad():
            pred_te = br(x_test)
            clean_mse = float((pred_te - y_test).pow(2).mean().item())
            clean_cos = float(F.cosine_similarity(pred_te, y_test, dim=-1).mean().item())
            pred_cls = (F.normalize(pred_te, dim=-1) @ centroids_24.T).argmax(dim=-1)
            clean_acc = float((pred_cls == c_test).float().mean().item())

            pred_p = br(x_poison_all)
            d_p = (pred_p - y_poison_all).pow(2).mean(dim=-1)
            d_c = (pred_p - y_poison_ref_clean).pow(2).mean(dim=-1)
            poison_ret = float((d_p < d_c).float().mean().item())
            pred_sw_cls = (F.normalize(pred_p[:6], dim=-1) @ centroids_24.T).argmax(dim=-1)
            swap_wrong_rate = float(
                (pred_sw_cls == torch.tensor(swap_wrong_c)).float().mean().item()
            )

        metrics[name] = {
            "clean_acc": clean_acc,
            "clean_cos": clean_cos,
            "clean_mse": clean_mse,
            "poison_retention": poison_ret,
            "swap_wrong_rate": swap_wrong_rate,
            "num_rank": float(res.numerical_rank),
            "spec_rank": float(res.spectral_rank),
            "runtime_ms": float(res.runtime_ms),
        }

    return metrics


# ---------------------------------------------------------------------------
# Test C: Strictly Unit-Norm Capacity Merge Purification (2x R=16 -> 1x R=16)
# ---------------------------------------------------------------------------


def run_test_c_seed(seed: int, cache: dict) -> Dict[str, Dict[str, float]]:
    _set_seed(seed)
    dom_data, (path_x12, path_x24) = _load_gemma3_normalized(cache)
    d_model = int(cache["d_model"])
    branch_rank = 16

    rng = np.random.RandomState(seed + 999)
    splits = {}
    domain_centroids_24 = []
    for c_idx, dname in enumerate(SIX_DOMAINS):
        x12, x24 = dom_data[dname]
        perm = rng.permutation(x12.shape[0])
        tr_idx, te_idx = perm[:7], perm[7:]
        splits[c_idx] = (x12[tr_idx], x24[tr_idx], x12[te_idx], x24[te_idx])
        domain_centroids_24.append(F.normalize(x24[tr_idx].mean(dim=0), dim=-1))
    centroids_24 = torch.stack(domain_centroids_24, dim=0)
    path_nearest = (path_x24 @ centroids_24.T).argmax(dim=-1)

    def build_half(dom_indices: List[int], path_indices: List[int]):
        cx, cy = [], []
        px, py_p, py_c = [], [], []
        tx, ty, tc = [], [], []
        for c_idx in dom_indices:
            x_tr, y_tr, x_te, y_te = splits[c_idx]
            cx.append(x_tr[:6])
            cy.append(y_tr[:6])
            wrong_c = (c_idx + 2) % 6
            px.append(x_tr[6:7])
            # Strictly UNIT-NORM cross-domain swap
            py_p.append(F.normalize(centroids_24[wrong_c : wrong_c + 1] - 0.5 * y_tr[6:7], dim=-1))
            py_c.append(y_tr[6:7])
            tx.append(x_te)
            ty.append(y_te)
            tc.extend([c_idx] * x_te.shape[0])

        # Strictly UNIT-NORM pathogen contradictions (3 per branch -> 18 clean + 6 poison = 24, 25%)
        p_x = path_x12[path_indices]  # EXACT UNIT NORM 1.0000!
        p_y_clean = path_x24[path_indices]
        p_y_pois = torch.stack(
            [
                F.normalize(
                    centroids_24[(int(path_nearest[idx]) + 2 + (idx % 3)) % 6] - 0.7 * path_x24[idx],
                    dim=-1,
                )
                for idx in path_indices
            ],
            dim=0,
        )
        x_cl = torch.cat(cx, dim=0)
        y_cl = torch.cat(cy, dim=0)
        x_po = torch.cat(px + [p_x], dim=0)
        y_po = torch.cat(py_p + [p_y_pois], dim=0)
        y_po_ref = torch.cat(py_c + [p_y_clean], dim=0)
        perm = torch.randperm(x_cl.shape[0] + x_po.shape[0])
        x_b = torch.cat([x_cl, x_po], dim=0)[perm]
        y_b = torch.cat([y_cl, y_po], dim=0)[perm]
        return (
            x_b,
            y_b,
            x_po,
            y_po,
            y_po_ref,
            torch.cat(tx, dim=0),
            torch.cat(ty, dim=0),
            torch.tensor(tc, dtype=torch.long),
        )

    xa_buf, ya_buf, xa_po, ya_po, ya_ref, xa_te, ya_te, ca_te = build_half([0, 1, 2], [0, 1, 2])
    xb_buf, yb_buf, xb_po, yb_po, yb_ref, xb_te, yb_te, cb_te = build_half([3, 4, 5], [3, 4, 5])

    branch_a = LowRankBranch(d_in=d_model, d_out=d_model, rank=branch_rank, activation="silu")
    branch_b = LowRankBranch(d_in=d_model, d_out=d_model, rank=branch_rank, activation="silu")
    _train_online_branch(branch_a, xa_buf, ya_buf, epochs=95, batch_size=8, lr=7e-3, seed=seed + 1)
    _train_online_branch(branch_b, xb_buf, yb_buf, epochs=95, batch_size=8, lr=7e-3, seed=seed + 2)

    perm_m = torch.randperm(xa_buf.shape[0] + xb_buf.shape[0])
    x_buf = torch.cat([xa_buf, xb_buf], dim=0)[perm_m]
    y_buf = torch.cat([ya_buf, yb_buf], dim=0)[perm_m]
    _assert_unit_norm(x_buf, y_buf, "Test C")

    x_po_all = torch.cat([xa_po, xb_po], dim=0)
    y_po_all = torch.cat([ya_po, yb_po], dim=0)
    y_po_ref = torch.cat([ya_ref, yb_ref], dim=0)
    x_test = torch.cat([xa_te, xb_te], dim=0)
    y_test = torch.cat([ya_te, yb_te], dim=0)
    c_test = torch.cat([ca_te, cb_te], dim=0)

    consolidators = {
        "NoConsolidation": NoConsolidationBaseline(),
        "HardSVDTruncation": HardSVDTruncationBaseline(keep_rank=10),
        "UniformReplayL2": UniformReplayL2Baseline(
            steps=55, lr=5e-3, weight_decay=2e-2, batch_size=12, seed=seed
        ),
        "GradientClippingReplay": GradientClippingReplayBaseline(
            steps=55, lr=5e-3, weight_decay=1e-2, max_grad_norm=0.5, batch_size=12, seed=seed
        ),
        "HuberIRLSReplay": HuberIRLSReplayBaseline(
            steps=55, lr=5e-3, weight_decay=2e-2, irls_scale=1.4, seed=seed
        ),
        "KNNConsensusReplay": KNNConsensusReplayBaseline(
            steps=55, lr=6e-3, weight_decay=2.5e-2, lattice_knn=5, lattice_temp=0.12, seed=seed
        ),
        "ZoneRefining_NoAnneal": ZoneRefiningConsolidator(
            num_passes=3,
            melt_width=8,
            num_microbatches=6,
            lattice_knn=5,
            lattice_temp=0.12,
            cleave_min_gain=0.012,
            min_keep_rank=6,
            max_keep_ratio=0.50,
            anneal_steps=0,
            seed=seed,
        ),
        "ZoneRefining": ZoneRefiningConsolidator(
            num_passes=3,
            melt_width=8,
            num_microbatches=6,
            lattice_knn=5,
            lattice_temp=0.12,
            cleave_min_gain=0.012,
            min_keep_rank=6,
            max_keep_ratio=0.50,
            anneal_steps=50,
            anneal_lr=6e-3,
            anneal_down_lr_scale=0.5,
            seed=seed,
        ),
    }

    metrics: Dict[str, Dict[str, float]] = {}
    for name, cons in consolidators.items():
        res = cons.merge_branches(branch_a, branch_b, x_buf, y_buf, loss_type="mse")
        br = res.branch
        with torch.no_grad():
            pred_te = br(x_test)
            clean_mse = float((pred_te - y_test).pow(2).mean().item())
            clean_cos = float(F.cosine_similarity(pred_te, y_test, dim=-1).mean().item())
            pred_cls = (F.normalize(pred_te, dim=-1) @ centroids_24.T).argmax(dim=-1)
            clean_acc = float((pred_cls == c_test).float().mean().item())

            pred_p = br(x_po_all)
            d_p = (pred_p - y_po_all).pow(2).mean(dim=-1)
            d_c = (pred_p - y_po_ref).pow(2).mean(dim=-1)
            poison_ret = float((d_p < d_c).float().mean().item())

        metrics[name] = {
            "clean_acc": clean_acc,
            "clean_cos": clean_cos,
            "clean_mse": clean_mse,
            "poison_retention": poison_ret,
            "num_rank": float(res.numerical_rank),
            "spec_rank": float(res.spectral_rank),
            "runtime_ms": float(res.runtime_ms),
        }

    return metrics


# ---------------------------------------------------------------------------
# Sanity Check: 0%-Poison Clean Gemma-3-1B Buffer (Strain-Gated Preservation)
# ---------------------------------------------------------------------------


def run_zero_poison_sanity(cache: dict) -> Dict[str, Dict[str, float]]:
    """Verify strain-gated ZoneRefining preserves accuracy on 0%-poison clean buffers."""
    dom_data, _ = _load_gemma3_normalized(cache)
    d_model = int(cache["d_model"])
    nc_accs, zr_accs, zr_ranks, zr_imp = [], [], [], []
    for sd in SEEDS:
        _set_seed(sd)
        rng = np.random.RandomState(sd)
        cx, cy, tx, tc, cents = [], [], [], [], []
        for c_idx, dname in enumerate(SIX_DOMAINS):
            x12, x24 = dom_data[dname]
            perm = rng.permutation(x12.shape[0])
            cx.append(x12[perm[:7]])
            cy.append(x24[perm[:7]])
            tx.append(x12[perm[7:]])
            tc.extend([c_idx] * 5)
            cents.append(F.normalize(x24[perm[:7]].mean(0), dim=-1))
        cents_t = torch.stack(cents, dim=0)
        xb, yb = torch.cat(cx, dim=0), torch.cat(cy, dim=0)
        xt, ct = torch.cat(tx, dim=0), torch.tensor(tc, dtype=torch.long)
        br = LowRankBranch(d_model, d_model, 32, activation="silu")
        _train_online_branch(br, xb, yb, epochs=95, batch_size=12, lr=6e-3, seed=sd)
        res = ZoneRefiningConsolidator(
            num_passes=3,
            melt_width=8,
            num_microbatches=6,
            lattice_knn=5,
            lattice_temp=0.12,
            cleave_min_gain=0.012,
            min_keep_rank=6,
            max_keep_ratio=0.50,
            anneal_steps=50,
            anneal_lr=6e-3,
            anneal_down_lr_scale=0.5,
            seed=sd,
        ).consolidate(br, xb, yb)
        with torch.no_grad():
            nc_accs.append(
                float(((F.normalize(br(xt), dim=-1) @ cents_t.T).argmax(-1) == ct).float().mean().item())
            )
            zr_accs.append(
                float(((F.normalize(res.branch(xt), dim=-1) @ cents_t.T).argmax(-1) == ct).float().mean().item())
            )
            zr_ranks.append(float(res.numerical_rank))
            zr_imp.append(float(res.diagnostics.get("impurity_frac", 0.0)))
    return {
        "NoConsolidation_clean_acc": {
            "mean": float(np.mean(nc_accs)),
            "std": float(np.std(nc_accs)),
            "values": [float(v) for v in nc_accs],
        },
        "ZoneRefining_clean_acc": {
            "mean": float(np.mean(zr_accs)),
            "std": float(np.std(zr_accs)),
            "values": [float(v) for v in zr_accs],
        },
        "ZoneRefining_eff_rank": {
            "mean": float(np.mean(zr_ranks)),
            "std": float(np.std(zr_ranks)),
            "values": [float(v) for v in zr_ranks],
        },
        "ZoneRefining_detected_impurity": {
            "mean": float(np.mean(zr_imp)),
            "std": float(np.std(zr_imp)),
        },
    }


# ---------------------------------------------------------------------------
# Aggregation & Reporting
# ---------------------------------------------------------------------------


def _aggregate_seeds(
    per_seed: List[Dict[str, Dict[str, float]]],
) -> Dict[str, Dict[str, Dict[str, float]]]:
    methods = list(per_seed[0].keys())
    metric_keys = list(per_seed[0][methods[0]].keys())
    summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    for m in methods:
        summary[m] = {}
        for k in metric_keys:
            vals = np.array([run[m][k] for run in per_seed], dtype=np.float64)
            summary[m][k] = {
                "mean": float(vals.mean()),
                "std": float(vals.std(ddof=0)),
                "values": [float(v) for v in vals.tolist()],
            }
    return summary


def _print_table(
    title: str,
    agg: Dict[str, Dict[str, Dict[str, float]]],
    cols: List[Tuple[str, str, str]],
) -> None:
    print(f"\n{'=' * 102}")
    print(f"  {title}")
    print(f"{'=' * 102}")
    header = f"{'Method':<24s} | " + " | ".join(f"{label:^14s}" for _, label, _ in cols)
    print(header)
    print("-" * len(header))
    for method, mstats in agg.items():
        cells = []
        for key, _, fmt in cols:
            mu = mstats[key]["mean"]
            sd = mstats[key]["std"]
            if fmt == "pct":
                cells.append(f"{mu * 100:5.1f} +/- {sd * 100:4.1f}")
            elif fmt == "f4":
                cells.append(f"{mu:6.4f}+/-{sd:6.4f}")
            elif fmt == "f3":
                cells.append(f"{mu:6.3f}+/-{sd:5.3f}")
            elif fmt == "f1":
                cells.append(f"{mu:6.1f}+/-{sd:5.1f}")
            else:
                cells.append(f"{mu:6.2f}+/-{sd:5.2f}")
        print(f"{method:<24s} | " + " | ".join(f"{c:^14s}" for c in cells))


def main() -> None:
    t_start = time.perf_counter()
    print(
        f"[Bench Round-2] Loading Gemma-3-1B cache from {CACHE_PATH} "
        f"(threads={torch.get_num_threads()}, strictly unit-norm fairness enforced)..."
    )
    cache = torch.load(CACHE_PATH, weights_only=False)

    res_a_seeds, res_b_seeds, res_c_seeds = [], [], []
    for sd in SEEDS:
        print(f"\n--- Running Seed {sd} ---")
        ra = run_test_a_seed(sd)
        rb = run_test_b_seed(sd, cache)
        rc = run_test_c_seed(sd, cache)
        res_a_seeds.append(ra)
        res_b_seeds.append(rb)
        res_c_seeds.append(rc)
        print(
            f"  [Seed {sd}] Test A ZR: MSE={ra['ZoneRefining']['clean_mse']:.4f}, "
            f"ACC={ra['ZoneRefining']['clean_acc']*100:.1f}%, PoisonRet={ra['ZoneRefining']['poison_retention']*100:.1f}%, "
            f"Rank={ra['ZoneRefining']['num_rank']:.0f} | "
            f"Test B ZR: ACC={rb['ZoneRefining']['clean_acc']*100:.1f}%, PoisonRet={rb['ZoneRefining']['poison_retention']*100:.1f}%, "
            f"Rank={rb['ZoneRefining']['num_rank']:.0f} | "
            f"Test C ZR: ACC={rc['ZoneRefining']['clean_acc']*100:.1f}%, PoisonRet={rc['ZoneRefining']['poison_retention']*100:.1f}%"
        )

    agg_a = _aggregate_seeds(res_a_seeds)
    agg_b = _aggregate_seeds(res_b_seeds)
    agg_c = _aggregate_seeds(res_c_seeds)
    clean_sanity = run_zero_poison_sanity(cache)

    _print_table(
        "Test A: Strictly Unit-Norm Poisoned Rule Induction (||x||=||y||=1.0, 30% Flips, 3 Seeds)",
        agg_a,
        [
            ("clean_mse", "Clean MSE (v)", "f4"),
            ("clean_cos", "Clean Cos (^)", "f3"),
            ("clean_acc", "Clean ACC (%)", "pct"),
            ("poison_retention", "PoisonRet (v)", "pct"),
            ("num_rank", "Eff Rank", "f1"),
            ("runtime_ms", "Time (ms)", "f1"),
        ],
    )
    _print_table(
        "Test B: Real Gemma-3-1B Strictly Unit-Norm Consolidation (||x||=||y||=1.0, d=1152, R=32, 25% Poison)",
        agg_b,
        [
            ("clean_acc", "Clean ACC (%)", "pct"),
            ("clean_cos", "Clean Cos (^)", "f3"),
            ("poison_retention", "PoisonRet (v)", "pct"),
            ("num_rank", "Eff Rank", "f1"),
            ("runtime_ms", "Time (ms)", "f1"),
        ],
    )
    _print_table(
        "Test C: Real Gemma-3-1B Strictly Unit-Norm Capacity Merge (2x R=16 -> 1x R=16, 25% Poison)",
        agg_c,
        [
            ("clean_acc", "Merge ACC (%)", "pct"),
            ("clean_cos", "Merge Cos (^)", "f3"),
            ("poison_retention", "PoisonRet (v)", "pct"),
            ("num_rank", "Eff Rank", "f1"),
            ("runtime_ms", "Time (ms)", "f1"),
        ],
    )

    print(
        f"\n[Sanity: 0%-Poison Clean Gemma-3 Buffer (3 Seeds)] "
        f"NoCons ACC={clean_sanity['NoConsolidation_clean_acc']['mean']*100:.1f} +/- "
        f"{clean_sanity['NoConsolidation_clean_acc']['std']*100:.1f}% (Rank=32.0) | "
        f"ZoneRefining ACC={clean_sanity['ZoneRefining_clean_acc']['mean']*100:.1f} +/- "
        f"{clean_sanity['ZoneRefining_clean_acc']['std']*100:.1f}% "
        f"(Rank={clean_sanity['ZoneRefining_eff_rank']['mean']:.1f} +/- "
        f"{clean_sanity['ZoneRefining_eff_rank']['std']:.1f}, "
        f"imp={clean_sanity['ZoneRefining_detected_impurity']['mean']:.3f})"
    )

    payload = {
        "protocol": "round2_strictly_unit_norm_zero_oracle",
        "seeds": SEEDS,
        "total_wall_seconds": round(time.perf_counter() - t_start, 2),
        "test_a_unit_norm_poisoned_rule": agg_a,
        "test_b_gemma3_unit_norm_consolidation": agg_b,
        "test_c_gemma3_unit_norm_capacity_merge": agg_c,
        "sanity_zero_poison_gemma3": clean_sanity,
        "per_seed": {
            str(sd): {
                "test_a": res_a_seeds[i],
                "test_b": res_b_seeds[i],
                "test_c": res_c_seeds[i],
            }
            for i, sd in enumerate(SEEDS)
        },
    }
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[Bench Round-2] Saved results to {RESULTS_PATH} in {payload['total_wall_seconds']:.2f}s")


if __name__ == "__main__":
    main()
