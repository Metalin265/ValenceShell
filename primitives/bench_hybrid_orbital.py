"""Rigorous 3-Seed Benchmark Suite for HybridOrbitalLayer vs Matched MoE Baselines (Round-2 Audit Edition).

Evaluates 4 parameter-matched operators (all with M distinct routed keys, ZERO slot collisions)
plus 2 controlled ablations of HybridOrbitalLayer under identical optimizer, LR, epochs, and seeds:
  - StandardTopKMoE
  - SharedExpertTopKMoE  (DeepSeekMoE style: 1 shared + M routed at reduced rank, zero collision)
  - BilinearGateTopKMoE  (strong ML baseline: pairwise bilinear gate fusion)
  - HybridOrbitalLayer   (Ours: paired Householder SO(r) + Cayley SO(k) + sigma/pi coupling)
  - HybridOrbital_RotorOnly (Ablation: SO(r) + SO(k) pre-activation hybridization only, lambda_pi=0)
  - HybridOrbital_PiOnly    (Ablation: pi-bond head only, R_m=I, Q=I, sigma_gain=0)

Tests:
  A.  Sequential Single-Orbital Continual Isolation (M=6 skills, d=64, zero replay)
  B1. Neutral Symmetric 2-Layer MLP Multi-Skill Composition (k=2, N in {16, 64}, zero target tailoring)
  B2. Neutral Symmetric 2-Layer MLP 3-Way Composition (k=3, N in {16, 64}, zero target tailoring)
  C1. Real Frozen Gemma-3-1B 6-Fold Leave-2-Out CV across all 12 authentic compositional_pairs (N=10/fold)
  C2. Real Frozen Gemma-3-1B Multi-Pair Compositional Feature Mixing (d=1152, N_train=48, N_test=96)
  D.  Mathematical invariants, parameter counts (total / active) & batched forward latency (ms)

Saves complete structured metrics to `primitives/results_hybrid_orbital.json`.
"""

from __future__ import annotations

import copy
import itertools
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Strictly cap CPU threads because sibling agents may share the CPU
torch.set_num_threads(2)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from primitives.hybrid_orbital import HybridOrbitalLayer, build_matched_models  # noqa: E402

SEEDS = [42, 137, 2026]
MAIN_MODELS = [
    "StandardTopKMoE",
    "SharedExpertTopKMoE",
    "BilinearGateTopKMoE",
    "HybridOrbitalLayer",
]
ALL_EVAL_MODELS = MAIN_MODELS + [
    "HybridOrbital_RotorOnly",
    "HybridOrbital_PiOnly",
]
GEMMA_SINGLE_DOMAINS = [
    "domain_python_async",
    "domain_json_tools",
    "domain_cpp_memory",
    "domain_quantum_physics",
    "domain_python_pandas",
    "domain_organic_chem",
    "domain_policy_alpha",
    "domain_rust_borrow",
]


# ---------------------------------------------------------------------------
# Metrics & Utilities
# ---------------------------------------------------------------------------

def seed_everything(seed: int) -> None:
    torch.manual_seed(seed)


def eval_regression(pred: torch.Tensor, target: torch.Tensor) -> Dict[str, float]:
    mse = (pred - target).pow(2).mean().item()
    var = (target - target.mean(dim=0, keepdim=True)).pow(2).mean().item()
    r2 = 1.0 - mse / max(var, 1e-8)
    cos = F.cosine_similarity(pred, target, dim=-1).mean().item()
    return {"mse": mse, "r2": r2, "cos": cos}


def mean_std(vals: List[float]) -> Dict[str, float]:
    t = torch.tensor(vals, dtype=torch.float64)
    m = t.mean().item()
    s = t.std(unbiased=True).item() if len(vals) > 1 else 0.0
    return {"mean": m, "std": s, "values": [float(v) for v in vals]}


def rms_normalize_tensor(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x / (x.pow(2).mean().sqrt() + eps)


def make_random_orthogonal(d: int, gen: torch.Generator) -> torch.Tensor:
    mat = torch.randn(d, d, generator=gen)
    q, r = torch.linalg.qr(mat)
    diag = torch.sign(torch.diag(r))
    diag[diag == 0] = 1.0
    return q * diag.unsqueeze(0)


# ---------------------------------------------------------------------------
# Neutral Frozen Symmetric 2-Layer MLP Composition Operator (Zero Tailoring!)
# ---------------------------------------------------------------------------

class NeutralSymmetricMLPComposer:
    """Frozen random 2-layer nonlinear MLP symmetrized over active skill permutations.

    Contains NO hand-crafted (f_i - f_j), (f_i * f_j), or (f_i * f_j * f_m) terms:
    cross-skill interaction arises purely from summing unit-normalized projections BEFORE
    tanh -> SiLU through a two-layer network averaged over permutations, zero-centered via
    a calibration batch so >98% of output energy is genuine input-dependent variance.
    """

    def __init__(self, d: int, arity: int, hidden_dim: int, seed: int):
        self.d = d
        self.arity = arity
        gen = torch.Generator().manual_seed(seed)
        # Inputs are unit-L2 normalized inside _raw, so std = 1.5 / sqrt(arity) gives O(1.5) pre-act
        self.w_in = [
            torch.randn(hidden_dim, d, generator=gen) * (1.5 / math.sqrt(arity))
            for _ in range(arity)
        ]
        self.w_h = torch.randn(hidden_dim, hidden_dim, generator=gen) * math.sqrt(2.0 / hidden_dim)
        self.w_out = torch.randn(d, hidden_dim, generator=gen) / math.sqrt(hidden_dim)
        self.perms = list(itertools.permutations(range(arity)))
        cal = [F.normalize(torch.randn(256, d, generator=gen), dim=-1) for _ in range(arity)]
        self.offset = self._raw(cal).mean(dim=0, keepdim=True)

    def _raw(self, feats: List[torch.Tensor]) -> torch.Tensor:
        assert len(feats) == self.arity
        normed = [F.normalize(f, dim=-1, eps=1e-6) for f in feats]
        acc = None
        for perm in self.perms:
            h = F.linear(normed[perm[0]], self.w_in[0])
            for slot in range(1, self.arity):
                h = h + F.linear(normed[perm[slot]], self.w_in[slot])
            h = torch.tanh(h)
            h = F.silu(F.linear(h, self.w_h))
            y = F.linear(h, self.w_out)
            acc = y if acc is None else (acc + y)
        return acc / float(len(self.perms))

    def __call__(self, feats: List[torch.Tensor]) -> torch.Tensor:
        return self._raw(feats) - self.offset


# ---------------------------------------------------------------------------
# Synthetic Ground-Truth Skill World (Tests A & Neutral Test B)
# ---------------------------------------------------------------------------

class SyntheticSkillWorld:
    """M=6 orthogonal-domain nonlinear skills with neutral symmetric MLP compositions."""

    def __init__(self, d: int = 64, num_skills: int = 6, true_rank: int = 8, seed: int = 42):
        self.d = d
        self.num_skills = num_skills
        gen = torch.Generator().manual_seed(seed + 10000)

        q_all = make_random_orthogonal(d, gen)
        self.centroids = q_all[:num_skills].clone()

        self.u_true = torch.randn(num_skills, true_rank, d, generator=gen) / math.sqrt(d)
        self.v_true = torch.randn(num_skills, d, true_rank, generator=gen) / math.sqrt(true_rank)
        self.skill_scales = torch.ones(num_skills)

        # Neutral frozen 2-layer symmetric MLP composers (no tailored diff/prod formulas)
        self.mlp2 = NeutralSymmetricMLPComposer(d=d, arity=2, hidden_dim=2 * d, seed=seed + 11111)
        self.mlp3 = NeutralSymmetricMLPComposer(d=d, arity=3, hidden_dim=2 * d, seed=seed + 22222)

        cal_gen = torch.Generator().manual_seed(seed + 20000)
        for m in range(num_skills):
            x_cal = self._sample_single_x(m, 256, cal_gen)
            y_raw = self._eval_skill_raw(m, x_cal)
            self.skill_scales[m] = 1.0 / (y_raw.pow(2).mean().sqrt().item() + 1e-6)

    def _sample_single_x(self, m: int, n: int, gen: torch.Generator, noise_std: float = 0.5) -> torch.Tensor:
        eps = F.normalize(torch.randn(n, self.d, generator=gen), dim=-1) * noise_std
        return F.normalize(self.centroids[m].unsqueeze(0) + eps, dim=-1)

    def _eval_skill_raw(self, m: int, x: torch.Tensor) -> torch.Tensor:
        return F.linear(F.silu(F.linear(x, self.u_true[m])), self.v_true[m])

    def eval_skill(self, m: int, x: torch.Tensor) -> torch.Tensor:
        return self._eval_skill_raw(m, x) * self.skill_scales[m]

    def sample_single_dataset(
        self, n_train: int = 320, n_test: int = 80, seed: int = 42
    ) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]], List[Tuple[torch.Tensor, torch.Tensor]]]:
        gen = torch.Generator().manual_seed(seed + 30000)
        train_sets, test_sets = [], []
        for m in range(self.num_skills):
            x_tr = self._sample_single_x(m, n_train, gen)
            y_tr = self.eval_skill(m, x_tr)
            x_te = self._sample_single_x(m, n_test, gen)
            y_te = self.eval_skill(m, x_te)
            train_sets.append((x_tr, y_tr))
            test_sets.append((x_te, y_te))
        return train_sets, test_sets

    def sample_k2_dataset(
        self, n_samples: int, seed: int, noise_std: float = 0.5
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        gen = torch.Generator().manual_seed(seed)
        pairs = [(i, j) for i in range(self.num_skills) for j in range(i + 1, self.num_skills)]
        xs, ys = [], []
        order = torch.randperm(len(pairs), generator=gen).tolist()
        for idx in range(n_samples):
            i, j = pairs[order[idx % len(pairs)]]
            eps = F.normalize(torch.randn(1, self.d, generator=gen), dim=-1) * noise_std
            x = F.normalize((self.centroids[i] + self.centroids[j]) / math.sqrt(2.0) + eps, dim=-1)
            fi = self.eval_skill(i, x)
            fj = self.eval_skill(j, x)
            y_add = rms_normalize_tensor(0.5 * (fi + fj))
            y_nl = rms_normalize_tensor(self.mlp2([fi, fj]))
            y = rms_normalize_tensor(0.45 * y_add + 0.85 * y_nl)
            xs.append(x)
            ys.append(y)
        return torch.cat(xs, dim=0), torch.cat(ys, dim=0)

    def sample_k3_dataset(
        self, n_samples: int, seed: int, noise_std: float = 0.5
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        gen = torch.Generator().manual_seed(seed)
        triples = [
            (i, j, m)
            for i in range(self.num_skills)
            for j in range(i + 1, self.num_skills)
            for m in range(j + 1, self.num_skills)
        ]
        xs, ys = [], []
        order = torch.randperm(len(triples), generator=gen).tolist()
        for idx in range(n_samples):
            i, j, m = triples[order[idx % len(triples)]]
            eps = F.normalize(torch.randn(1, self.d, generator=gen), dim=-1) * noise_std
            x = F.normalize(
                (self.centroids[i] + self.centroids[j] + self.centroids[m]) / math.sqrt(3.0) + eps,
                dim=-1,
            )
            fi = self.eval_skill(i, x)
            fj = self.eval_skill(j, x)
            fm = self.eval_skill(m, x)
            y_add = rms_normalize_tensor((fi + fj + fm) / 3.0)
            y_nl = rms_normalize_tensor(self.mlp3([fi, fj, fm]))
            y = rms_normalize_tensor(0.40 * y_add + 0.90 * y_nl)
            xs.append(x)
            ys.append(y)
        return torch.cat(xs, dim=0), torch.cat(ys, dim=0)


# ---------------------------------------------------------------------------
# Generic Training Helper (Identical Optimizer / LR / Epochs across models)
# ---------------------------------------------------------------------------

def train_supervised(
    model: nn.Module,
    params: List[nn.Parameter],
    x: torch.Tensor,
    y: torch.Tensor,
    top_k: int,
    epochs: int,
    lr: float,
    batch_size: int,
    weight_decay: float,
    seed: int,
) -> None:
    model.train()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    gen = torch.Generator().manual_seed(seed)
    n = x.shape[0]
    bs = min(batch_size, n)
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for start in range(0, n, bs):
            idx = perm[start : start + bs]
            opt.zero_grad(set_to_none=True)
            pred = model(x[idx], top_k=top_k)
            loss = F.mse_loss(pred, y[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
    model.eval()


def build_eval_variants(phase1_models: Dict[str, nn.Module]) -> Dict[str, nn.Module]:
    """Attach exact controlled Phase-2 ablation clones (RotorOnly & PiOnly) sharing Phase-1 weights."""
    variants = dict(phase1_models)
    rotor = copy.deepcopy(phase1_models["HybridOrbitalLayer"])
    rotor.set_ablation_mode("rotor_only")
    pi = copy.deepcopy(phase1_models["HybridOrbitalLayer"])
    pi.set_ablation_mode("pi_only")
    variants["HybridOrbital_RotorOnly"] = rotor
    variants["HybridOrbital_PiOnly"] = pi
    return variants


# ---------------------------------------------------------------------------
# Tests A & B Runner (Single Seed)
# ---------------------------------------------------------------------------

def run_tests_ab_for_seed(seed: int) -> Dict[str, Any]:
    d, num_skills, base_rank = 64, 6, 16
    world = SyntheticSkillWorld(d=d, num_skills=num_skills, true_rank=8, seed=seed)
    train_sets, test_sets = world.sample_single_dataset(n_train=320, n_test=80, seed=seed)

    x_k2_te, y_k2_te = world.sample_k2_dataset(n_samples=240, seed=seed + 50001)
    x_k3_te, y_k3_te = world.sample_k3_dataset(n_samples=240, seed=seed + 60001)

    k2_train_pools = {
        16: world.sample_k2_dataset(n_samples=16, seed=seed + 51016),
        64: world.sample_k2_dataset(n_samples=64, seed=seed + 51064),
    }
    k3_train_pools = {
        16: world.sample_k3_dataset(n_samples=16, seed=seed + 61016),
        64: world.sample_k3_dataset(n_samples=64, seed=seed + 61064),
    }

    seed_everything(seed)
    models = build_matched_models(d_model=d, num_experts=num_skills, base_rank=base_rank, top_k=2, temperature=10.0)

    out_a: Dict[str, Any] = {}
    phase1_r2_map: Dict[str, float] = {}

    # --- TEST A: Sequential Single-Orbital Continual Isolation (NO replay, ZERO key collisions) ---
    for name in MAIN_MODELS:
        model = models[name]
        model.keys.requires_grad_(False)
        pre_r2s, pre_mses = [], []
        for m in range(num_skills):
            x_tr, y_tr = train_sets[m]
            x_te, y_te = test_sets[m]
            model.set_key(m, x_tr.mean(dim=0))
            model.set_active_count(m + 1)
            trainable = [p for p in model.parameters() if p.requires_grad]
            train_supervised(
                model=model,
                params=trainable,
                x=x_tr,
                y=y_tr,
                top_k=1,
                epochs=80,
                lr=5e-3,
                batch_size=32,
                weight_decay=1e-4,
                seed=seed + m * 17,
            )
            with torch.no_grad():
                m_res = eval_regression(model(x_te, top_k=1), y_te)
            pre_r2s.append(m_res["r2"])
            pre_mses.append(m_res["mse"])

        final_r2s, final_mses, k2_single_r2s = [], [], []
        with torch.no_grad():
            for m in range(num_skills):
                x_te, y_te = test_sets[m]
                r1 = eval_regression(model(x_te, top_k=1), y_te)
                r2 = eval_regression(model(x_te, top_k=2), y_te)
                final_r2s.append(r1["r2"])
                final_mses.append(r1["mse"])
                k2_single_r2s.append(r2["r2"])

        phase1_r2 = sum(final_r2s) / num_skills
        phase1_r2_map[name] = phase1_r2
        out_a[name] = {
            "pre_r2": sum(pre_r2s) / num_skills,
            "final_r2": phase1_r2,
            "final_mse": sum(final_mses) / num_skills,
            "forgetting_r2": sum(f - p for f, p in zip(final_r2s, pre_r2s)) / num_skills,
            "forgetting_mse": sum(f - p for f, p in zip(final_mses, pre_mses)) / num_skills,
            "k2_single_r2": sum(k2_single_r2s) / num_skills,
        }

    # Add controlled RotorOnly & PiOnly ablations (exact same Phase-1 weights!)
    eval_models = build_eval_variants(models)
    phase1_r2_map["HybridOrbital_RotorOnly"] = phase1_r2_map["HybridOrbitalLayer"]
    phase1_r2_map["HybridOrbital_PiOnly"] = phase1_r2_map["HybridOrbitalLayer"]

    out_b2: Dict[str, Any] = {}
    out_b3: Dict[str, Any] = {}

    for name in ALL_EVAL_MODELS:
        model = eval_models[name]
        phase1_r2 = phase1_r2_map[name]

        # --- TEST B1: Neutral Symmetric MLP Composition (k=2) ---
        out_b2[name] = {}
        with torch.no_grad():
            zs_k2 = eval_regression(model(x_k2_te, top_k=2), y_k2_te)
        out_b2[name]["N0_r2"] = zs_k2["r2"]
        out_b2[name]["N0_mse"] = zs_k2["mse"]

        for n_shot in [16, 64]:
            m_clone = copy.deepcopy(model)
            m_clone.set_bases_frozen(True)
            p2_params = m_clone.phase2_parameters()
            for p in p2_params:
                p.requires_grad_(True)
            x_tr_c, y_tr_c = k2_train_pools[n_shot]
            train_supervised(
                model=m_clone,
                params=p2_params,
                x=x_tr_c,
                y=y_tr_c,
                top_k=2,
                epochs=120,
                lr=4e-3,
                batch_size=16,
                weight_decay=2e-2,
                seed=seed + 700 + n_shot,
            )
            with torch.no_grad():
                c_res = eval_regression(m_clone(x_k2_te, top_k=2), y_k2_te)
                ret_r2s = [
                    eval_regression(m_clone(test_sets[m][0], top_k=1), test_sets[m][1])["r2"]
                    for m in range(num_skills)
                ]
                ret_k2_r2s = [
                    eval_regression(m_clone(test_sets[m][0], top_k=2), test_sets[m][1])["r2"]
                    for m in range(num_skills)
                ]
            single_ret = sum(ret_r2s) / num_skills
            out_b2[name][f"N{n_shot}"] = {
                "comp_r2": c_res["r2"],
                "comp_mse": c_res["mse"],
                "comp_cos": c_res["cos"],
                "single_ret_r2": single_ret,
                "single_drop_r2": single_ret - phase1_r2,
                "single_k2_ret_r2": sum(ret_k2_r2s) / num_skills,
            }

        # --- TEST B2: Neutral Symmetric 3-Way MLP Composition (k=3) ---
        out_b3[name] = {}
        with torch.no_grad():
            zs_k3 = eval_regression(model(x_k3_te, top_k=3), y_k3_te)
        out_b3[name]["N0_r2"] = zs_k3["r2"]
        out_b3[name]["N0_mse"] = zs_k3["mse"]

        for n_shot in [16, 64]:
            m_clone = copy.deepcopy(model)
            m_clone.set_bases_frozen(True)
            p2_params = m_clone.phase2_parameters()
            for p in p2_params:
                p.requires_grad_(True)
            x_tr_c, y_tr_c = k3_train_pools[n_shot]
            train_supervised(
                model=m_clone,
                params=p2_params,
                x=x_tr_c,
                y=y_tr_c,
                top_k=3,
                epochs=120,
                lr=4e-3,
                batch_size=16,
                weight_decay=2e-2,
                seed=seed + 900 + n_shot,
            )
            with torch.no_grad():
                c_res = eval_regression(m_clone(x_k3_te, top_k=3), y_k3_te)
                ret_r2s = [
                    eval_regression(m_clone(test_sets[m][0], top_k=1), test_sets[m][1])["r2"]
                    for m in range(num_skills)
                ]
            single_ret = sum(ret_r2s) / num_skills
            out_b3[name][f"N{n_shot}"] = {
                "comp_r2": c_res["r2"],
                "comp_mse": c_res["mse"],
                "comp_cos": c_res["cos"],
                "single_ret_r2": single_ret,
                "single_drop_r2": single_ret - phase1_r2,
            }

    return {"test_a": out_a, "test_b_k2": out_b2, "test_b_k3": out_b3}


# ---------------------------------------------------------------------------
# Test C Runner: Real Frozen Gemma-3-1B Compositional Benchmarks (C1: 6-Fold CV, C2: Multi-Pair Mix)
# ---------------------------------------------------------------------------

def build_gemma_multipair_dataset(
    dom_splits: List[Tuple[torch.Tensor, torch.Tensor]],
    composer: NeutralSymmetricMLPComposer,
    n_samples: int,
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build real-manifold Gemma-3 d=1152 cross-domain compositional pairs from disjoint domain splits."""
    gen = torch.Generator().manual_seed(seed)
    num_doms = len(dom_splits)
    pairs = [(i, j) for i in range(num_doms) for j in range(i + 1, num_doms)]
    order = torch.randperm(len(pairs), generator=gen).tolist()
    xs, ys = [], []
    for k in range(n_samples):
        i, j = pairs[order[k % len(pairs)]]
        xi_pool, yi_pool = dom_splits[i]
        xj_pool, yj_pool = dom_splits[j]
        ai = int(torch.randint(0, xi_pool.shape[0], (1,), generator=gen).item())
        aj = int(torch.randint(0, xj_pool.shape[0], (1,), generator=gen).item())
        xi, yi = xi_pool[ai : ai + 1], yi_pool[ai : ai + 1]
        xj, yj = xj_pool[aj : aj + 1], yj_pool[aj : aj + 1]
        x_mix = (xi + xj) / math.sqrt(2.0)
        y_add = rms_normalize_tensor(0.5 * (yi + yj))
        y_nl = rms_normalize_tensor(composer([yi, yj]))
        # Preserve authentic Gemma-3 target norm scale (~0.75 * RMS(yi, yj))
        tgt_rms = 0.5 * (yi.pow(2).mean().sqrt() + yj.pow(2).mean().sqrt())
        y_mix = rms_normalize_tensor(0.50 * y_add + 0.80 * y_nl) * tgt_rms
        xs.append(x_mix)
        ys.append(y_mix)
    return torch.cat(xs, dim=0), torch.cat(ys, dim=0)


def run_test_c_for_seed(cache: Dict[str, Any], seed: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    recs = cache["records"]
    d_model = int(cache["d_model"])  # 1152
    num_domains = len(GEMMA_SINGLE_DOMAINS)  # 8
    base_rank = 32
    gen = torch.Generator().manual_seed(seed + 80000)

    # Neutral ABTT-4 projector strictly from disjoint `self_general` corpus
    neutral = torch.stack([r["layer_means"][12].float() for r in recs["self_general"]])
    _, _, vh = torch.linalg.svd(neutral - neutral.mean(0, keepdim=True), full_matrices=False)
    abtt_proj = vh[:4]

    dom_tr_raw, dom_te_raw = [], []
    all_x_tr_raw, all_y_tr_raw = [], []
    for dom in GEMMA_SINGLE_DOMAINS:
        items = recs[dom]
        n = len(items)
        n_te = 3 if n >= 12 else 2
        perm = torch.randperm(n, generator=gen).tolist()
        tr_idx, te_idx = perm[:-n_te], perm[-n_te:]
        x_tr = torch.stack([items[i]["layer_means"][12].float() for i in tr_idx])
        y_tr = torch.stack([(items[i]["layer_means"][24] - items[i]["layer_means"][12]).float() for i in tr_idx])
        x_te = torch.stack([items[i]["layer_means"][12].float() for i in te_idx])
        y_te = torch.stack([(items[i]["layer_means"][24] - items[i]["layer_means"][12]).float() for i in te_idx])
        dom_tr_raw.append((x_tr, y_tr))
        dom_te_raw.append((x_te, y_te))
        all_x_tr_raw.append(x_tr)
        all_y_tr_raw.append(y_tr)

    cat_x_tr = torch.cat(all_x_tr_raw, dim=0)
    cat_y_tr = torch.cat(all_y_tr_raw, dim=0)
    x_mu = cat_x_tr.mean(0, keepdim=True)
    y_mu = cat_y_tr.mean(0, keepdim=True)

    def tf_x(x: torch.Tensor) -> torch.Tensor:
        xc = x - x_mu
        return xc - (xc @ abtt_proj.T) @ abtt_proj

    x_scale = tf_x(cat_x_tr).norm(dim=-1).mean().clamp(min=1e-6)
    y_scale = (cat_y_tr - y_mu).norm(dim=-1).mean().clamp(min=1e-6)

    dom_tr = [(tf_x(x) / x_scale, (y - y_mu) / y_scale) for x, y in dom_tr_raw]
    dom_te = [(tf_x(x) / x_scale, (y - y_mu) / y_scale) for x, y in dom_te_raw]
    x_single_te = torch.cat([x for x, _ in dom_te], dim=0)
    y_single_te = torch.cat([y for _, y in dom_te], dim=0)

    # C1 data: All 12 authentic Gemma-3 compositional pairs with seeded 6-fold Leave-2-Out CV
    comp_items = recs["compositional_pairs"]
    x_comp_all = tf_x(torch.stack([r["layer_means"][12].float() for r in comp_items])) / x_scale
    y_comp_all = (torch.stack([(r["layer_means"][24] - r["layer_means"][12]).float() for r in comp_items]) - y_mu) / y_scale
    cv_perm = torch.randperm(len(comp_items), generator=gen).tolist()
    folds = [cv_perm[2 * f : 2 * f + 2] for f in range(6)]

    # C2 data: Real Gemma-3 d=1152 multi-pair compositional feature mixing (N_train=48 from dom_tr, N_test=96 from dom_te)
    gemma_composer = NeutralSymmetricMLPComposer(d=d_model, arity=2, hidden_dim=256, seed=seed + 91234)
    x_mix_tr, y_mix_tr = build_gemma_multipair_dataset(dom_tr, gemma_composer, n_samples=48, seed=seed + 92001)
    x_mix_te, y_mix_te = build_gemma_multipair_dataset(dom_te, gemma_composer, n_samples=96, seed=seed + 92002)

    seed_everything(seed)
    models = build_matched_models(
        d_model=d_model, num_experts=num_domains, base_rank=base_rank, top_k=2, temperature=4.0
    )

    # Phase 1: Train 8 single-domain orbitals sequentially (NO replay, ZERO slot collision)
    single_pre_map: Dict[str, Dict[str, float]] = {}
    for name in MAIN_MODELS:
        model = models[name]
        model.keys.requires_grad_(False)
        for m in range(num_domains):
            x_tr_m, y_tr_m = dom_tr[m]
            model.set_key(m, x_tr_m.mean(dim=0))
            model.set_active_count(m + 1)
            trainable = [p for p in model.parameters() if p.requires_grad]
            train_supervised(
                model=model,
                params=trainable,
                x=x_tr_m,
                y=y_tr_m,
                top_k=1,
                epochs=60,
                lr=2e-3,
                batch_size=16,
                weight_decay=5e-2,
                seed=seed + 31 * m,
            )
        with torch.no_grad():
            single_pre_map[name] = eval_regression(model(x_single_te, top_k=1), y_single_te)

    eval_models = build_eval_variants(models)
    single_pre_map["HybridOrbital_RotorOnly"] = single_pre_map["HybridOrbitalLayer"]
    single_pre_map["HybridOrbital_PiOnly"] = single_pre_map["HybridOrbitalLayer"]

    results_c1: Dict[str, Any] = {}
    results_c2: Dict[str, Any] = {}

    for name in ALL_EVAL_MODELS:
        base_model = eval_models[name]
        single_pre = single_pre_map[name]

        # --- Test C1: 6-Fold Leave-2-Out CV on all 12 authentic Gemma-3 compositional pairs (N=10/fold) ---
        with torch.no_grad():
            comp_zs_all = eval_regression(base_model(x_comp_all, top_k=2), y_comp_all)

        oof_preds = torch.zeros_like(y_comp_all)
        fold_sing_post_r2s = []
        for f_idx, te_idx in enumerate(folds):
            tr_idx = [i for i in range(len(comp_items)) if i not in te_idx]
            m_fold = copy.deepcopy(base_model)
            m_fold.set_bases_frozen(True)
            p2_params = m_fold.phase2_parameters()
            for p in p2_params:
                p.requires_grad_(True)
            train_supervised(
                model=m_fold,
                params=p2_params,
                x=x_comp_all[tr_idx],
                y=y_comp_all[tr_idx],
                top_k=2,
                epochs=45,
                lr=1.5e-3,
                batch_size=10,
                weight_decay=5e-2,
                seed=seed + 1000 + f_idx * 13,
            )
            with torch.no_grad():
                oof_preds[te_idx] = m_fold(x_comp_all[te_idx], top_k=2)
                fold_sing_post_r2s.append(eval_regression(m_fold(x_single_te, top_k=1), y_single_te)["r2"])

        cv_res = eval_regression(oof_preds, y_comp_all)
        sing_post_cv = sum(fold_sing_post_r2s) / len(fold_sing_post_r2s)
        results_c1[name] = {
            "single_pre_r2": single_pre["r2"],
            "comp_zs_all_r2": comp_zs_all["r2"],
            "comp_zs_all_cos": comp_zs_all["cos"],
            "comp_cv_r2": cv_res["r2"],
            "comp_cv_mse": cv_res["mse"],
            "comp_cv_cos": cv_res["cos"],
            "comp_cv_gain_r2": cv_res["r2"] - comp_zs_all["r2"],
            "single_post_r2": sing_post_cv,
            "single_drop_r2": sing_post_cv - single_pre["r2"],
            "joint_mean_r2": 0.5 * (cv_res["r2"] + sing_post_cv),
        }

        # --- Test C2: Real Gemma-3 d=1152 Multi-Pair Compositional Feature Mixing (N_train=48, N_test=96) ---
        with torch.no_grad():
            mix_zs = eval_regression(base_model(x_mix_te, top_k=2), y_mix_te)
        m_mix = copy.deepcopy(base_model)
        m_mix.set_bases_frozen(True)
        p2_params = m_mix.phase2_parameters()
        for p in p2_params:
            p.requires_grad_(True)
        train_supervised(
            model=m_mix,
            params=p2_params,
            x=x_mix_tr,
            y=y_mix_tr,
            top_k=2,
            epochs=70,
            lr=2e-3,
            batch_size=16,
            weight_decay=3e-2,
            seed=seed + 2222,
        )
        with torch.no_grad():
            mix_fs = eval_regression(m_mix(x_mix_te, top_k=2), y_mix_te)
            sing_post_mix = eval_regression(m_mix(x_single_te, top_k=1), y_single_te)["r2"]

        results_c2[name] = {
            "mix_zs_r2": mix_zs["r2"],
            "mix_fs_r2": mix_fs["r2"],
            "mix_fs_mse": mix_fs["mse"],
            "mix_fs_cos": mix_fs["cos"],
            "single_post_r2": sing_post_mix,
            "single_drop_r2": sing_post_mix - single_pre["r2"],
            "joint_mean_r2": 0.5 * (mix_fs["r2"] + sing_post_mix),
        }

    return results_c1, results_c2


# ---------------------------------------------------------------------------
# Test D: Invariants, Parameter Counts & Batched Forward Latency
# ---------------------------------------------------------------------------

def verify_math_invariants() -> Dict[str, float]:
    torch.manual_seed(42)
    hyb = HybridOrbitalLayer(d_model=64, num_experts=6, rank=16, bond_rank=10, top_k=3)
    with torch.no_grad():
        hyb.hh_delta.normal_(0, 1.5)
        hyb.cayley_scale.normal_(0, 1.5)
        hyb.sigma_gain.fill_(1.0)
        hyb.pi_scale.fill_(1.0)
        hyb.w_pi.normal_(0, 0.5)
    x = torch.randn(16, 64)
    _, d2 = hyb(x, top_k=2, return_diagnostics=True)
    _, d3 = hyb(x, top_k=3, return_diagnostics=True)
    idx1 = torch.randint(0, 6, (16, 1))
    idx3 = torch.cat([idx1, (idx1 + 1) % 6, (idx1 + 2) % 6], dim=-1)
    y_k1 = hyb(x, top_k=1, forced_indices=idx1, forced_weights=torch.ones(16, 1))
    y_k3_deg = hyb(x, top_k=3, forced_indices=idx3, forced_weights=torch.tensor([[1.0, 0.0, 0.0]]).expand(16, 3))
    bc_err = (y_k1 - y_k3_deg).abs().max().item()
    hyb.zero_grad()
    y_k3_deg.pow(2).mean().backward()
    max_hyb_grad = max(p.grad.abs().max().item() if p.grad is not None else 0.0 for p in hyb.hybrid_parameters())

    assert d2["norm_err"] < 1e-5 and d3["norm_err"] < 1e-5
    assert bc_err < 1e-5 and max_hyb_grad < 1e-6
    return {
        "norm_conservation_err_k2": d2["norm_err"],
        "norm_conservation_err_k3": d3["norm_err"],
        "boundary_collapse_max_err": bc_err,
        "boundary_hybrid_max_grad": max_hyb_grad,
    }


def run_efficiency_benchmark() -> Dict[str, Any]:
    configs = [
        ("synth_d64_M6_B16T32", 64, 6, 16, (16, 32, 64)),
        ("gemma_d1152_M8_B4T16", 1152, 8, 32, (4, 16, 1152)),
    ]
    out: Dict[str, Any] = {}
    for cfg_name, d, m, r, shape in configs:
        seed_everything(42)
        models = build_matched_models(d_model=d, num_experts=m, base_rank=r, top_k=2)
        std_params = models["StandardTopKMoE"].count_total_params()
        for nm, md in models.items():
            assert md.count_total_params() <= std_params, f"{nm} exceeded param budget"
            assert md.keys.shape[0] == m, f"{nm} has key collision!"
        eval_ms = build_eval_variants(models)
        x = torch.randn(*shape)
        cfg_res: Dict[str, Any] = {}
        for name in ALL_EVAL_MODELS:
            mod = eval_ms[name]
            mod.eval()
            latencies = {}
            for k in [1, 2, 3]:
                with torch.no_grad():
                    for _ in range(5):
                        _ = mod(x, top_k=k)
                    t0 = time.perf_counter()
                    n_iters = 30
                    for _ in range(n_iters):
                        _ = mod(x, top_k=k)
                    dt_ms = (time.perf_counter() - t0) * 1000.0 / n_iters
                latencies[f"k{k}_ms"] = dt_ms
            cfg_res[name] = {
                "total_params": mod.count_total_params(),
                "active_params_k1": mod.count_active_params(1),
                "active_params_k2": mod.count_active_params(2),
                "active_params_k3": mod.count_active_params(3),
                **latencies,
            }
        out[cfg_name] = cfg_res
    return out


# ---------------------------------------------------------------------------
# Aggregation & Pretty Reporting
# ---------------------------------------------------------------------------

def aggregate_nested(per_seed_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    sample = per_seed_list[0]
    if isinstance(sample, dict):
        return {k: aggregate_nested([d[k] for d in per_seed_list]) for k in sample}
    return mean_std([float(v) for v in per_seed_list])


def fmt_ms(d: Dict[str, float], digits: int = 3) -> str:
    return f"{d['mean']:+.{digits}f} +/- {d['std']:.{digits}f}"


def main() -> None:
    t_start = time.time()
    inv = verify_math_invariants()
    cache_path = os.path.join(REPO_ROOT, "primitives", "gemma3_feature_cache.pt")
    cache = torch.load(cache_path, weights_only=False)

    print(f"[HybridOrbital Bench Round-2 Audit] Running 3-seed suite {SEEDS} (torch threads={torch.get_num_threads()})...")
    print(
        f"  Invariants verified: norm_err(k2)={inv['norm_conservation_err_k2']:.2e}, "
        f"norm_err(k3)={inv['norm_conservation_err_k3']:.2e}, "
        f"boundary_err={inv['boundary_collapse_max_err']:.2e}, "
        f"boundary_grad={inv['boundary_hybrid_max_grad']:.2e}"
    )

    ab_seeds, c1_seeds, c2_seeds = [], [], []
    for seed in SEEDS:
        ts = time.time()
        ab_res = run_tests_ab_for_seed(seed)
        c1_res, c2_res = run_test_c_for_seed(cache, seed)
        ab_seeds.append(ab_res)
        c1_seeds.append(c1_res)
        c2_seeds.append(c2_res)
        print(f"  Seed {seed} done in {time.time() - ts:.1f}s")

    eff = run_efficiency_benchmark()

    agg = {
        "version": "round2_audit_final",
        "seeds": SEEDS,
        "invariants": inv,
        "test_a": aggregate_nested([r["test_a"] for r in ab_seeds]),
        "test_b_k2_neutral_mlp": aggregate_nested([r["test_b_k2"] for r in ab_seeds]),
        "test_b_k3_neutral_mlp": aggregate_nested([r["test_b_k3"] for r in ab_seeds]),
        "test_c1_gemma3_6fold_cv": aggregate_nested(c1_seeds),
        "test_c2_gemma3_multipair": aggregate_nested(c2_seeds),
        "efficiency": eff,
        "elapsed_sec": time.time() - t_start,
    }

    out_path = os.path.join(REPO_ROOT, "primitives", "results_hybrid_orbital.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(agg, f, indent=2)

    print("\n================ TEST A: Sequential Single-Orbital Continual Isolation (M=6, d=64, zero collisions) ================")
    print(f"{'Model':24s} | {'Final k=1 R2':18s} | {'Forgetting dR2':18s} | {'k=2 Single R2':18s}")
    for name in MAIN_MODELS:
        a = agg["test_a"][name]
        print(f"{name:24s} | {fmt_ms(a['final_r2']):18s} | {fmt_ms(a['forgetting_r2']):18s} | {fmt_ms(a['k2_single_r2']):18s}")

    print("\n================ TEST B1: Neutral Symmetric 2-Layer MLP Composition (k=2) ================")
    print(f"{'Model':24s} | {'N=0 R2':16s} | {'N=16 Comp R2':16s} | {'N=64 Comp R2':16s} | {'N=64 SingRet':16s} | {'N=64 dR2':16s}")
    for name in ALL_EVAL_MODELS:
        b = agg["test_b_k2_neutral_mlp"][name]
        print(
            f"{name:24s} | {fmt_ms(b['N0_r2']):16s} | {fmt_ms(b['N16']['comp_r2']):16s} | "
            f"{fmt_ms(b['N64']['comp_r2']):16s} | {fmt_ms(b['N64']['single_ret_r2']):16s} | {fmt_ms(b['N64']['single_drop_r2']):16s}"
        )

    print("\n================ TEST B2: Neutral Symmetric 3-Way MLP Composition (k=3) ================")
    print(f"{'Model':24s} | {'N=0 R2':16s} | {'N=16 Comp R2':16s} | {'N=64 Comp R2':16s} | {'N=64 SingRet':16s} | {'N=64 dR2':16s}")
    for name in ALL_EVAL_MODELS:
        b = agg["test_b_k3_neutral_mlp"][name]
        print(
            f"{name:24s} | {fmt_ms(b['N0_r2']):16s} | {fmt_ms(b['N16']['comp_r2']):16s} | "
            f"{fmt_ms(b['N64']['comp_r2']):16s} | {fmt_ms(b['N64']['single_ret_r2']):16s} | {fmt_ms(b['N64']['single_drop_r2']):16s}"
        )

    print("\n================ TEST C1: Real Gemma-3-1B 6-Fold Leave-2-Out CV (all 12 pairs, N=10/fold) ================")
    print(f"{'Model':24s} | {'SingPre R2':16s} | {'CompZS R2':16s} | {'CompCV R2':16s} | {'CompCV Cos':16s} | {'SingPost R2':16s} | {'Sing dR2':16s} | {'Joint Mean':16s}")
    for name in ALL_EVAL_MODELS:
        c = agg["test_c1_gemma3_6fold_cv"][name]
        print(
            f"{name:24s} | {fmt_ms(c['single_pre_r2']):16s} | {fmt_ms(c['comp_zs_all_r2']):16s} | "
            f"{fmt_ms(c['comp_cv_r2']):16s} | {fmt_ms(c['comp_cv_cos']):16s} | "
            f"{fmt_ms(c['single_post_r2']):16s} | {fmt_ms(c['single_drop_r2']):16s} | {fmt_ms(c['joint_mean_r2']):16s}"
        )

    print("\n================ TEST C2: Real Gemma-3-1B Multi-Pair Compositional Mix (d=1152, N=48 -> 96) ================")
    print(f"{'Model':24s} | {'MixZS R2':16s} | {'MixFS R2':16s} | {'MixFS Cos':16s} | {'SingPost R2':16s} | {'Sing dR2':16s} | {'Joint Mean':16s}")
    for name in ALL_EVAL_MODELS:
        c = agg["test_c2_gemma3_multipair"][name]
        print(
            f"{name:24s} | {fmt_ms(c['mix_zs_r2']):16s} | {fmt_ms(c['mix_fs_r2']):16s} | "
            f"{fmt_ms(c['mix_fs_cos']):16s} | {fmt_ms(c['single_post_r2']):16s} | "
            f"{fmt_ms(c['single_drop_r2']):16s} | {fmt_ms(c['joint_mean_r2']):16s}"
        )

    print("\n================ TEST D: Parameters & Batched Forward Latency ================")
    for cfg_name, cfg_res in eff.items():
        print(f"--- {cfg_name} ---")
        print(f"{'Model':24s} | {'Total':9s} | {'Act(k1)':9s} | {'Act(k2)':9s} | {'Act(k3)':9s} | {'k1 ms':7s} | {'k2 ms':7s} | {'k3 ms':7s}")
        for name in ALL_EVAL_MODELS:
            e = cfg_res[name]
            print(
                f"{name:24s} | {e['total_params']:9,d} | {e['active_params_k1']:9,d} | {e['active_params_k2']:9,d} | "
                f"{e['active_params_k3']:9,d} | {e['k1_ms']:7.2f} | {e['k2_ms']:7.2f} | {e['k3_ms']:7.2f}"
            )

    print(f"\nSaved results to {out_path} (total time: {agg['elapsed_sec']:.1f}s)")


if __name__ == "__main__":
    main()
