"""Rigorous 3-Seed Benchmark Suite for `DendriticPlasticBlock` (Zero Global Backprop).

Round-2 Audit-Hardened Suite evaluating parameter-matched methods (+ fair controls):
  - FullBackpropAdapter            (Gold-standard global `.backward()` upper bound)
  - FullBackprop_FusiFuseON        (Apples-to-apples global backprop + identical Fusi & subunit gating)
  - LastLayerOnlyAdapter           (Matched-param O(1)-memory final-layer-only baseline)
  - ForwardSPSA_Adapter            (Zero-order MeZO/SPSA backprop-free baseline)
  - Dendritic (Random DFA)         (Naive random orthogonal apical feedback)
  - Dendritic (Proton-Aligned)     (Ours: compact low-rank factored apical + per-head routing)
  - Dendritic (Proton + Fusi Fuse) (Ours + Fusi cascade energy fuse for continual learning)

Benchmarks:
  Test A1: Multi-Hop Compositional Learning in Deep Frozen Transformer (L=24, single retrieval stage L14)
  Test A2: Realistic Multi-Layer Active Attention Mixing Stress Test (L=24, full 1.0x attention across
           all 24 layers + distributed Hop-1 at L10 and Hop-2 at L14!)
  Test B : Sequential Continual Learning (4 Tasks) comparing Dendritic+Fusi vs FullBackprop+Fusi
  Test C : Real Gemma-3-1B Multi-Layer Residual Adaptation (`gemma3_feature_cache.pt`, d=1152)
  Test D : True Depth-Scaling Saved Activation Memory, Static Apical Buffers, TOTAL Update Footprint,
           One-Time JVP Calibration Latency, Step Latency (L in {8,16,32,64}, d=512, T=128), and
           Llama-3-8B (d=4096, H=32) static memory projection.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Strict CPU thread budget (parallel agents sharing CPU)
torch.set_num_threads(2)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dendritic_block import (
    DendriticPlasticSystem,
    ForwardSPSA_Adapter,
    FrozenTransformerBackbone,
    FrozenVectorTransportBackbone,
    FullBackpropAdapter,
    LastLayerOnlyAdapter,
    compute_llama3_8b_projection_mb,
    measure_step_memory_breakdown_mb,
)

SEEDS = [42, 137, 2026]
SPECIALIST_DOMAINS = [
    "domain_python_async",
    "domain_python_pandas",
    "domain_cpp_memory",
    "domain_rust_borrow",
    "domain_json_tools",
    "domain_quantum_physics",
    "domain_organic_chem",
    "domain_policy_alpha",
]


def set_all_seeds(seed: int) -> None:
    torch.manual_seed(seed)


def mean_std(vals: Sequence[float]) -> Dict[str, float]:
    vals = [float(v) for v in vals]
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {"mean": round(m, 4), "std": round(s, 4), "values": [round(v, 4) for v in vals]}


@torch.no_grad()
def eval_accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor, batch_size: int = 64) -> float:
    correct = 0
    total = x.shape[0]
    for i in range(0, total, batch_size):
        xb = x[i : i + batch_size]
        yb = y[i : i + batch_size]
        logits = model(xb)
        preds = logits.argmax(dim=-1)
        correct += int((preds == yb).sum().item())
    return correct / max(1, total)


# ===========================================================================
# Synthetic Deep Frozen Proton Construction (Tests A1, A2 & B)
# ===========================================================================

class MultiHopWorld:
    """Two-stage compositional sequence world anchored to a deep frozen L=24 Transformer.

    Sequence layout (T = 7, d = 128):
      - Tokens 0..5 : 6 context slots. Each slot carries an orthogonal slot key k_t
                      and either:
                        (Canonical pretraining): ground-truth canonical value v_t in S_val
                        (Novel domain task):     S_val = 0, raw nonlinear cipher x_t in S_obs!
      - Token 6     : Query / readout token carrying two query keys (k_a, k_b) specifying
                      which two context slots (a, b) must be retrieved and composed via
                      the 2x2 compositional rule table:
                        y = 2 * ((c_a // 2) % 2) + (c_b % 2) in {0, 1, 2, 3}.

    Knowing only slot a or only slot b caps accuracy at 50%; `LastLayerOnlyAdapter`
    cannot see raw S_obs on context tokens (frozen attention never copies S_obs into
    token 6) and hits an information-theoretic ceiling near 25% chance.
    """

    def __init__(self, d_model: int = 128, n_slots: int = 6, n_classes: int = 4, seed: int = 42):
        self.d_model = d_model
        self.n_slots = n_slots
        self.seq_len = n_slots + 1
        self.n_classes = n_classes

        g = torch.Generator().manual_seed(seed)
        q_raw = torch.randn(d_model, d_model, generator=g)
        Q, _ = torch.linalg.qr(q_raw)
        self.Q = Q

        # Orthogonal semantic subspaces in R^128 (non-axis-aligned via Q)
        self.B_key1 = Q[:, 0:16]     # Slot key / query key 1 (16-dim)
        self.B_key2 = Q[:, 16:32]    # Query key 2 (16-dim)
        self.B_val = Q[:, 32:48]     # Canonical value subspace on context tokens (16-dim)
        self.B_ret1 = Q[:, 48:64]    # Retrieved Hop-1 value slot on query token (16-dim)
        self.B_ret2 = Q[:, 64:80]    # Retrieved Hop-2 value slot on query token (16-dim)
        self.B_obs = Q[:, 80:112]    # Novel domain observation subspace (32-dim)
        self.B_role = Q[:, 112:128]  # Role & domain tag markers (16-dim)

        keys_raw = torch.randn(n_slots, 16, generator=g)
        qk, _ = torch.linalg.qr(keys_raw.t())
        self.slot_keys = qk[:, :n_slots].t().contiguous() * math.sqrt(16.0)

        vals_raw = torch.randn(n_classes, 16, generator=g)
        qv, _ = torch.linalg.qr(vals_raw.t())
        self.val_protos = qv[:, :n_classes].t().contiguous() * math.sqrt(16.0)

        self.ctx_marker = self.B_role[:, 0] * 2.0
        self.qry_marker = self.B_role[:, 1] * 2.0

        self.domain_ciphers = []
        for dom_idx in range(5):
            gd = torch.Generator().manual_seed(seed * 100 + dom_idx + 17)
            w_raw = torch.randn(32, 6, generator=gd)
            qw, _ = torch.linalg.qr(w_raw)
            dom_tag = self.B_role[:, 2 + dom_idx] * 3.0
            perm = torch.randperm(n_classes, generator=gd)
            centers = qw[:, :4].t().contiguous() * 2.2
            rot_raw = torch.randn(32, 32, generator=gd)
            R_dom, _ = torch.linalg.qr(rot_raw)
            self.domain_ciphers.append({
                "centers": centers @ R_dom,
                "bend_dir": qw[:, 4:6].t().contiguous() @ R_dom,
                "tag": dom_tag,
                "perm": perm,
            })

    def _compose_2hop(self, c_a: torch.Tensor, c_b: torch.Tensor) -> torch.Tensor:
        """2x2 compositional rule table: y = 2 * ((c_a // 2) % 2) + (c_b % 2)."""
        bit_a = (c_a // 2) % 2
        bit_b = c_b % 2
        return bit_a * 2 + bit_b

    def sample_canonical(self, n: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
        g = torch.Generator().manual_seed(seed)
        x = torch.zeros(n, self.seq_len, self.d_model)
        slot_c = torch.randint(0, self.n_classes, (n, self.n_slots), generator=g)
        a_idx = torch.randint(0, self.n_slots, (n,), generator=g)
        b_off = torch.randint(1, self.n_slots, (n,), generator=g)
        b_idx = (a_idx + b_off) % self.n_slots

        for t in range(self.n_slots):
            k_vec = self.slot_keys[t].unsqueeze(0) @ self.B_key1.t()
            v_vec = self.val_protos[slot_c[:, t]] @ self.B_val.t()
            obs_noise = (torch.randn(n, 32, generator=g) * 0.5) @ self.B_obs.t()
            x[:, t, :] = k_vec + v_vec + obs_noise + self.ctx_marker

        q_a = self.slot_keys[a_idx] @ self.B_key1.t()
        q_b = self.slot_keys[b_idx] @ self.B_key2.t()
        x[:, -1, :] = q_a + q_b + self.qry_marker

        c_a = slot_c[torch.arange(n), a_idx]
        c_b = slot_c[torch.arange(n), b_idx]
        y = self._compose_2hop(c_a, c_b)
        return x, y

    def sample_novel_domain(
        self,
        n: int,
        domain_id: int,
        seed: int,
        include_domain_tag: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        g = torch.Generator().manual_seed(seed)
        cipher = self.domain_ciphers[domain_id]
        centers = cipher["centers"]
        bend_dir = cipher["bend_dir"]
        perm = cipher["perm"]
        tag = cipher["tag"] if include_domain_tag else torch.zeros(self.d_model)

        x = torch.zeros(n, self.seq_len, self.d_model)
        raw_c = torch.randint(0, self.n_classes, (n, self.n_slots), generator=g)
        slot_c = perm[raw_c]

        z = torch.randn(n, self.n_slots, 32, generator=g) * 0.45
        b0 = (z @ bend_dir[0]).pow(2).unsqueeze(-1) * 0.35
        raw_obs = centers[raw_c] + z + b0 * bend_dir[1].view(1, 1, 32)

        a_idx = torch.randint(0, self.n_slots, (n,), generator=g)
        b_off = torch.randint(1, self.n_slots, (n,), generator=g)
        b_idx = (a_idx + b_off) % self.n_slots

        for t in range(self.n_slots):
            k_vec = self.slot_keys[t].unsqueeze(0) @ self.B_key1.t()
            obs_vec = raw_obs[:, t, :] @ self.B_obs.t()
            x[:, t, :] = k_vec + obs_vec + self.ctx_marker + tag

        q_a = self.slot_keys[a_idx] @ self.B_key1.t()
        q_b = self.slot_keys[b_idx] @ self.B_key2.t()
        x[:, -1, :] = q_a + q_b + self.qry_marker + tag

        c_a = slot_c[torch.arange(n), a_idx]
        c_b = slot_c[torch.arange(n), b_idx]
        y = self._compose_2hop(c_a, c_b)
        return x, y


def build_frozen_proton_24L(
    world: MultiHopWorld,
    seed: int,
    multi_layer_attn: bool = False,
) -> Tuple[FrozenTransformerBackbone, float]:
    """Construct & pretrain a genuine 24-layer Transformer Proton (>97% canonical acc), then freeze it.

    Two regimes:
      - `multi_layer_attn=False` (Test A1 & Test B):
          Single retrieval stage at Layer 14 (Head 0 -> slot a into B_ret1, Head 1 -> slot b
          into B_ret2), mild `0.15x` context attention elsewhere, upper FFNs (15..23) pretrained
          on canonical 2x2 composition `bit_a*2 + bit_b`.
      - `multi_layer_attn=True` (Test A2 realistic multi-layer active attention stress test):
          * ALL 24 layers run FULL-SCALE (`1.0x`, NOT `0.15x`) multi-head self-attention
            (projected orthogonal to unseen B_obs so LastLayerOnlyAdapter still cannot cheat)!
          * Hop-1 retrieval happens at **Layer 10** (Head 0: slot a -> B_ret1, while Heads 1..3
            run full `1.0x` active contextual attention mixing!).
          * Hop-2 retrieval happens at **Layer 14** (Head 1: slot b -> B_ret2, while Heads 0,2,3
            run full `1.0x` active contextual attention mixing!).
          * Upper layers 15..23 train BOTH active attention (orthogonal to B_obs) + FFNs on
            canonical 2x2 composition `bit_a*2 + bit_b`, then ALL 24 layers + head are FROZEN!
    """
    set_all_seeds(seed)
    d = world.d_model
    n_heads = 4
    hd = d // n_heads
    backbone = FrozenTransformerBackbone(
        n_layers=24, d_model=d, n_heads=n_heads, d_ff=256, n_classes=world.n_classes, seed=seed
    )

    P_no_obs = torch.eye(d) - world.B_obs @ world.B_obs.t()

    with torch.no_grad():
        if not multi_layer_attn:
            for idx, layer in enumerate(backbone.layers):
                if idx < 14:
                    layer.o_proj.weight.mul_(0.15)
                    layer.v_proj.weight.copy_(layer.v_proj.weight @ P_no_obs)
                    layer.ff_out.weight.mul_(0.25)
                    for p in layer.parameters():
                        p.requires_grad_(False)
                elif idx == 14:
                    layer.q_proj.weight.zero_()
                    layer.k_proj.weight.zero_()
                    layer.v_proj.weight.zero_()
                    layer.o_proj.weight.zero_()
                    layer.ff_out.weight.zero_()

                    layer.q_proj.weight[0:16, :] = 5.5 * world.B_key1.t()
                    layer.k_proj.weight[0:16, :] = 5.5 * world.B_key1.t()
                    layer.q_proj.weight[16, :] = 6.0 * world.B_role[:, 1]
                    layer.k_proj.weight[16, :] = 6.0 * world.B_role[:, 0] - 12.0 * world.B_role[:, 1]
                    layer.v_proj.weight[0:16, :] = world.B_val.t()
                    layer.o_proj.weight[:, 0:16] = 2.5 * world.B_ret1

                    layer.q_proj.weight[hd : hd + 16, :] = 5.5 * world.B_key2.t()
                    layer.k_proj.weight[hd : hd + 16, :] = 5.5 * world.B_key1.t()
                    layer.q_proj.weight[hd + 16, :] = 6.0 * world.B_role[:, 1]
                    layer.k_proj.weight[hd + 16, :] = 6.0 * world.B_role[:, 0] - 12.0 * world.B_role[:, 1]
                    layer.v_proj.weight[hd : hd + 16, :] = world.B_val.t()
                    layer.o_proj.weight[:, hd : hd + 16] = 2.5 * world.B_ret2

                    for p in layer.parameters():
                        p.requires_grad_(False)
                else:
                    layer.v_proj.weight.copy_(layer.v_proj.weight @ P_no_obs)
                    layer.o_proj.weight.mul_(0.15)
                    for p_grp in (layer.ln1.parameters(), layer.q_proj.parameters(),
                                  layer.k_proj.parameters(), layer.v_proj.parameters(),
                                  layer.o_proj.parameters()):
                        for param in p_grp:
                            param.requires_grad_(False)
        else:
            # Realistic multi-layer active attention mixing:
            # Keep FULL 1.0x attention across all 24 layers (no 0.15x attenuation!),
            # distribute Hop-1 retrieval at Layer 10 and Hop-2 retrieval at Layer 14,
            # while keeping all non-retrieval heads active on non-B_obs channels.
            for idx, layer in enumerate(backbone.layers):
                layer.v_proj.weight.copy_(layer.v_proj.weight @ P_no_obs)
                if idx < 10 or (10 < idx < 14):
                    # Active 1.0x residual-scaled MHA + FFN (1/sqrt(24) depth scaling already in layer)
                    layer.ff_out.weight.mul_(0.45)
                    for p in layer.parameters():
                        p.requires_grad_(False)
                elif idx == 10:
                    # Distributed Hop-1 retrieval in Head 0; Heads 1, 2, 3 remain full 1.0x active MHA!
                    layer.q_proj.weight[0:hd, :].zero_()
                    layer.k_proj.weight[0:hd, :].zero_()
                    layer.v_proj.weight[0:hd, :].zero_()
                    layer.o_proj.weight[:, 0:hd].zero_()
                    layer.q_proj.weight[0:16, :] = 6.0 * world.B_key1.t()
                    layer.k_proj.weight[0:16, :] = 6.0 * world.B_key1.t()
                    layer.q_proj.weight[16, :] = 6.5 * world.B_role[:, 1]
                    layer.k_proj.weight[16, :] = 6.5 * world.B_role[:, 0] - 13.0 * world.B_role[:, 1]
                    layer.v_proj.weight[0:16, :] = world.B_val.t()
                    layer.o_proj.weight[:, 0:16] = 2.8 * world.B_ret1
                    for p in layer.parameters():
                        p.requires_grad_(False)
                elif idx == 14:
                    # Distributed Hop-2 retrieval in Head 1; Heads 0, 2, 3 remain full 1.0x active MHA!
                    layer.q_proj.weight[hd : 2 * hd, :].zero_()
                    layer.k_proj.weight[hd : 2 * hd, :].zero_()
                    layer.v_proj.weight[hd : 2 * hd, :].zero_()
                    layer.o_proj.weight[:, hd : 2 * hd].zero_()
                    layer.q_proj.weight[hd : hd + 16, :] = 6.0 * world.B_key2.t()
                    layer.k_proj.weight[hd : hd + 16, :] = 6.0 * world.B_key1.t()
                    layer.q_proj.weight[hd + 16, :] = 6.5 * world.B_role[:, 1]
                    layer.k_proj.weight[hd + 16, :] = 6.5 * world.B_role[:, 0] - 13.0 * world.B_role[:, 1]
                    layer.v_proj.weight[hd : hd + 16, :] = world.B_val.t()
                    layer.o_proj.weight[:, hd : hd + 16] = 2.8 * world.B_ret2
                    for p in layer.parameters():
                        p.requires_grad_(False)
                else:
                    # Upper layers 15..23: full 1.0x active MHA (orthogonal to B_obs) + trainable FFNs
                    for p_grp in (layer.ln1.parameters(), layer.q_proj.parameters(),
                                  layer.k_proj.parameters(), layer.v_proj.parameters(),
                                  layer.o_proj.parameters()):
                        for param in p_grp:
                            param.requires_grad_(False)

    train_params = [p for p in backbone.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(train_params, lr=4e-3, weight_decay=1e-4)

    x_can_tr, y_can_tr = world.sample_canonical(1024, seed=seed + 1000)
    x_can_te, y_can_te = world.sample_canonical(256, seed=seed + 2000)

    bs = 64
    for epoch in range(28):
        perm = torch.randperm(x_can_tr.shape[0])
        for i in range(0, x_can_tr.shape[0], bs):
            idx = perm[i : i + bs]
            opt.zero_grad(set_to_none=True)
            logits = backbone(x_can_tr[idx])
            loss = F.cross_entropy(logits, y_can_tr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_params, 2.0)
            opt.step()
        if (epoch + 1) >= 6 and (epoch + 1) % 3 == 0:
            if eval_accuracy(backbone, x_can_te, y_can_te) >= 0.98:
                break

    can_acc = eval_accuracy(backbone, x_can_te, y_can_te)
    backbone.freeze_backbone(freeze_head=True)
    return backbone, can_acc


# ===========================================================================
# Test A1 & A2: Multi-Hop Compositional Learning (Single-Stage & Multi-Layer Attn)
# ===========================================================================

def _run_test_a_regime(seeds: Sequence[int], multi_layer_attn: bool, title: str) -> Dict:
    print("\n" + "=" * 78)
    print(title)
    print("        Adapters at layers [6, 12, 18, 23], matched parameter count (24,576)")
    print("=" * 78)

    adapter_layers = (6, 12, 18, 23)
    rank = 24
    n_train = 512
    n_test = 256
    batch_size = 32
    n_epochs = 20

    if not multi_layer_attn:
        method_names = [
            "FullBackpropAdapter",
            "LastLayerOnlyAdapter",
            "ForwardSPSA_Adapter",
            "Dendritic_RandomDFA",
            "Dendritic_IdentityDFA",
            "Dendritic_ProtonAligned_SelfOnly",
            "Dendritic_ProtonAligned_Full",
        ]
    else:
        method_names = [
            "FullBackpropAdapter",
            "LastLayerOnlyAdapter",
            "ForwardSPSA_Adapter",
            "Dendritic_RandomDFA",
            "Dendritic_StaticCanonicalCal",
            "Dendritic_UnsupStreamCal",
        ]

    per_method_accs: Dict[str, List[float]] = {m: [] for m in method_names}
    per_method_times: Dict[str, List[float]] = {m: [] for m in method_names}
    per_method_cal_times: Dict[str, List[float]] = {m: [] for m in method_names}
    per_method_apical_mb: Dict[str, float] = {}
    canonical_accs: List[float] = []
    grad_align_logs: Dict[str, List[Dict]] = {m: [] for m in method_names if m.startswith("Dendritic_")}
    param_counts: Dict[str, int] = {}

    lr_use = 3e-3 if multi_layer_attn else 5e-3

    for seed in seeds:
        world = MultiHopWorld(d_model=128, n_slots=6, n_classes=4, seed=seed)
        backbone, can_acc = build_frozen_proton_24L(world, seed=seed, multi_layer_attn=multi_layer_attn)
        canonical_accs.append(can_acc)

        x_cal, _ = world.sample_canonical(10, seed=seed + 3000)
        x_tr, y_tr = world.sample_novel_domain(n_train, domain_id=0, seed=seed + 4000)
        x_te, y_te = world.sample_novel_domain(n_test, domain_id=0, seed=seed + 5000)
        # Separate unlabeled operating-point stream samples (disjoint from train & test; ZERO labels!)
        x_stream_unsup, _ = world.sample_novel_domain(10, domain_id=0, seed=seed + 3500)

        zero_shot_acc = eval_accuracy(backbone, x_te, y_te)
        print(f"\n[Seed {seed}] Frozen Proton canonical acc={can_acc*100:.1f}%, novel zero-shot={zero_shot_acc*100:.1f}%")

        for mname in method_names:
            set_all_seeds(seed + 77)
            cal_s = 0.0
            if mname == "FullBackpropAdapter":
                model = FullBackpropAdapter(backbone, adapter_layers, rank=rank, lr=lr_use)
            elif mname == "LastLayerOnlyAdapter":
                model = LastLayerOnlyAdapter(backbone, adapter_layers, rank=rank, lr=lr_use)
            elif mname == "ForwardSPSA_Adapter":
                model = ForwardSPSA_Adapter(backbone, adapter_layers, rank=rank, lr=5e-3, eps=1e-2, n_probes=2)
            elif mname == "Dendritic_RandomDFA":
                model = DendriticPlasticSystem(backbone, adapter_layers, rank=rank, apical_mode="random_dfa", lr=lr_use)
            elif mname == "Dendritic_IdentityDFA":
                model = DendriticPlasticSystem(backbone, adapter_layers, rank=rank, apical_mode="identity", lr=lr_use)
            elif mname == "Dendritic_ProtonAligned_SelfOnly":
                model = DendriticPlasticSystem(backbone, adapter_layers, rank=rank, apical_mode="proton_aligned_self", lr=lr_use)
                cal_s = model.calibrate_apical_transport(x_cal, n_probes=64, eps=1e-2, apical_rank_self=32)
            elif mname == "Dendritic_StaticCanonicalCal":
                model = DendriticPlasticSystem(
                    backbone, adapter_layers, rank=rank, apical_mode="proton_aligned",
                    lr=lr_use, sharpness_weighted=True,
                )
                cal_s = model.calibrate_apical_transport(
                    x_cal, n_probes=96, eps=1e-2, apical_rank_self=48, apical_rank_cross=24
                )
            elif mname == "Dendritic_UnsupStreamCal":
                model = DendriticPlasticSystem(
                    backbone, adapter_layers, rank=rank, apical_mode="proton_aligned",
                    lr=lr_use, sharpness_weighted=True,
                )
                cal_s = model.calibrate_apical_transport(
                    x_stream_unsup, n_probes=96, eps=1e-2, apical_rank_self=48, apical_rank_cross=24
                )
            elif mname == "Dendritic_ProtonAligned_Full":
                model = DendriticPlasticSystem(
                    backbone, adapter_layers, rank=rank, apical_mode="proton_aligned",
                    lr=lr_use, sharpness_weighted=True,
                )
                cal_s = model.calibrate_apical_transport(
                    x_cal, n_probes=96, eps=1e-2, apical_rank_self=32, apical_rank_cross=24
                )
            else:
                raise ValueError(mname)

            param_counts[mname] = model.count_trainable_params()
            per_method_cal_times[mname].append(cal_s)
            if isinstance(model, DendriticPlasticSystem):
                per_method_apical_mb[mname] = round(model.total_static_apical_memory_bytes() / (1024.0 * 1024.0), 4)
            else:
                per_method_apical_mb[mname] = 0.0

            if mname in grad_align_logs:
                align = model.measure_gradient_alignment(x_tr[:32], y_tr[:32])
                grad_align_logs[mname].append(align)

            t0 = time.perf_counter()
            g_perm = torch.Generator().manual_seed(seed + 999)
            for _epoch in range(n_epochs):
                perm = torch.randperm(n_train, generator=g_perm)
                for i in range(0, n_train, batch_size):
                    idx = perm[i : i + batch_size]
                    model.train_step(x_tr[idx], y_tr[idx])
            elapsed = time.perf_counter() - t0

            acc = eval_accuracy(model, x_te, y_te)
            per_method_accs[mname].append(acc)
            per_method_times[mname].append(elapsed)

            extra = ""
            if mname in grad_align_logs:
                a6 = grad_align_logs[mname][-1][6]
                a12 = grad_align_logs[mname][-1][12]
                a23 = grad_align_logs[mname][-1][23]
                extra = (
                    f" | cal={cal_s:.2f}s apical={per_method_apical_mb[mname]:.3f}MB"
                    f" | L6(ctx={a6['cos_context']:+.3f}) L12(ctx={a12['cos_context']:+.3f}) L23(ro={a23['cos_readout']:+.3f})"
                )
            print(f"  {mname:36s}: acc={acc*100:5.1f}%  time={elapsed:5.2f}s{extra}")

    summary = {
        "multi_layer_attn": multi_layer_attn,
        "canonical_proton_acc": mean_std(canonical_accs),
        "param_counts": param_counts,
        "static_apical_mb": per_method_apical_mb,
        "methods": {
            m: {
                "test_acc": mean_std(per_method_accs[m]),
                "train_time_s": mean_std(per_method_times[m]),
                "calibration_time_s": mean_std(per_method_cal_times[m]),
            }
            for m in method_names
        },
        "gradient_alignment_seed0": {
            m: {str(k): v for k, v in grad_align_logs[m][0].items()}
            for m in grad_align_logs
        },
    }
    print(f"\n--- {title.split(':')[0]} Summary (3-Seed Mean +/- Std) ---")
    for m in method_names:
        ms = summary["methods"][m]["test_acc"]
        print(f"  {m:36s}: {ms['mean']*100:5.1f}% +/- {ms['std']*100:4.1f}%")
    return summary


def run_test_a(seeds: Sequence[int]) -> Dict:
    return _run_test_a_regime(
        seeds,
        multi_layer_attn=False,
        title="TEST A1: Multi-Hop Compositional Learning in Deep Frozen Transformer (L=24, Single Retrieval Stage L14)",
    )


def run_test_a2(seeds: Sequence[int]) -> Dict:
    return _run_test_a_regime(
        seeds,
        multi_layer_attn=True,
        title="TEST A2: Multi-Layer Active Attention Mixing Stress Test (L=24, Full 1.0x Attn + Hop-1@L10, Hop-2@L14)",
    )


# ===========================================================================
# Test B: Sequential Continual Learning (4 Tasks) — Apples-to-Apples Fusi Control
# ===========================================================================

def run_test_b(seeds: Sequence[int]) -> Dict:
    print("\n" + "=" * 78)
    print("TEST B: Sequential Continual Learning (4 Tasks) — Apples-to-Apples Fusi Control")
    print("        Includes FullBackprop_FusiFuseON (identical subunit keys + sparse_topk=8 + Fusi)")
    print("=" * 78)

    adapter_layers = (6, 12, 18, 23)
    rank = 32
    n_tasks = 4
    n_train = 320
    n_test = 160
    batch_size = 32
    n_epochs = 16

    method_names = [
        "FullBackpropAdapter",
        "FullBackprop_FusiFuseON",
        "LastLayerOnlyAdapter",
        "ForwardSPSA_Adapter",
        "Dendritic_FuseOFF",
        "Dendritic_FusiFuseON",
    ]
    results_acc: Dict[str, List[float]] = {m: [] for m in method_names}
    results_bwt: Dict[str, List[float]] = {m: [] for m in method_names}
    results_matrices: Dict[str, List[List[List[float]]]] = {m: [] for m in method_names}
    param_counts: Dict[str, int] = {}

    for seed in seeds:
        world = MultiHopWorld(d_model=128, n_slots=6, n_classes=4, seed=seed)
        backbone, can_acc = build_frozen_proton_24L(world, seed=seed, multi_layer_attn=False)
        x_cal, _ = world.sample_canonical(10, seed=seed + 3000)

        tasks_tr = [
            world.sample_novel_domain(n_train, domain_id=t, seed=seed + 6000 + t * 100)
            for t in range(n_tasks)
        ]
        tasks_te = [
            world.sample_novel_domain(n_test, domain_id=t, seed=seed + 7000 + t * 100)
            for t in range(n_tasks)
        ]
        print(f"\n[Seed {seed}] Frozen Proton canonical acc={can_acc*100:.1f}%")

        for mname in method_names:
            set_all_seeds(seed + 123)
            if mname == "FullBackpropAdapter":
                model = FullBackpropAdapter(backbone, adapter_layers, rank=rank, lr=5e-3)
            elif mname == "FullBackprop_FusiFuseON":
                model = FullBackpropAdapter(
                    backbone, adapter_layers, rank=rank, lr=6e-3,
                    fusi_fuse_enabled=True, fusi_tau_base=0.0,
                    fusi_tau_scale=0.02, fusi_kappa=8.0, sparse_topk=8,
                )
            elif mname == "LastLayerOnlyAdapter":
                model = LastLayerOnlyAdapter(backbone, adapter_layers, rank=rank, lr=5e-3)
            elif mname == "ForwardSPSA_Adapter":
                model = ForwardSPSA_Adapter(backbone, adapter_layers, rank=rank, lr=6e-3, eps=1e-2, n_probes=2)
            elif mname == "Dendritic_FuseOFF":
                model = DendriticPlasticSystem(
                    backbone, adapter_layers, rank=rank, apical_mode="proton_aligned",
                    lr=5e-3, fusi_fuse_enabled=False, sparse_topk=None,
                )
                model.calibrate_apical_transport(
                    x_cal, n_probes=64, eps=1e-2, apical_rank_self=32, apical_rank_cross=24
                )
            elif mname == "Dendritic_FusiFuseON":
                model = DendriticPlasticSystem(
                    backbone, adapter_layers, rank=rank, apical_mode="proton_aligned",
                    lr=6e-3, fusi_fuse_enabled=True, fusi_tau_base=0.0,
                    fusi_tau_scale=0.02, fusi_kappa=8.0, sparse_topk=8,
                )
                model.calibrate_apical_transport(
                    x_cal, n_probes=64, eps=1e-2, apical_rank_self=32, apical_rank_cross=24
                )
            else:
                raise ValueError(mname)

            param_counts[mname] = model.count_trainable_params()
            R = [[0.0 for _ in range(n_tasks)] for _ in range(n_tasks)]
            for t_idx in range(n_tasks):
                # Fair task-boundary optimizer-moment reset for non-Fusi baselines
                if t_idx > 0:
                    if isinstance(model, FullBackpropAdapter) and not model.fusi_fuse_enabled:
                        model.optimizer = torch.optim.AdamW(model.adapters.parameters(), lr=5e-3, weight_decay=1e-4)
                    elif isinstance(model, LastLayerOnlyAdapter):
                        model.optimizer = torch.optim.AdamW(model.adapter.parameters(), lr=5e-3, weight_decay=1e-4)
                    elif isinstance(model, ForwardSPSA_Adapter):
                        model._step = 0
                        for k in model._m:
                            model._m[k].zero_()
                            model._v[k].zero_()
                    elif isinstance(model, DendriticPlasticSystem) and mname == "Dendritic_FuseOFF":
                        for b in model.blocks.values():
                            b.m_down.zero_()
                            b.v_down.zero_()
                            b.m_up.zero_()
                            b.v_up.zero_()
                            b._step = 0

                x_tr, y_tr = tasks_tr[t_idx]
                g_perm = torch.Generator().manual_seed(seed + 888 + t_idx)
                for _ep in range(n_epochs):
                    perm = torch.randperm(n_train, generator=g_perm)
                    for i in range(0, n_train, batch_size):
                        idx = perm[i : i + batch_size]
                        model.train_step(x_tr[idx], y_tr[idx])

                if mname in ("Dendritic_FusiFuseON", "FullBackprop_FusiFuseON"):
                    model.consolidate_fusi(strength=10.0)

                for eval_j in range(n_tasks):
                    R[t_idx][eval_j] = eval_accuracy(model, tasks_te[eval_j][0], tasks_te[eval_j][1])

            final_acc = sum(R[-1]) / n_tasks
            bwt = sum(R[-1][j] - R[j][j] for j in range(n_tasks - 1)) / (n_tasks - 1)
            results_acc[mname].append(final_acc)
            results_bwt[mname].append(bwt)
            results_matrices[mname].append([[round(v, 4) for v in row] for row in R])
            diag_str = "/".join(f"{R[j][j]*100:.0f}" for j in range(n_tasks))
            fin_str = "/".join(f"{R[-1][j]*100:.0f}" for j in range(n_tasks))
            print(
                f"  {mname:26s}: Final ACC={final_acc*100:5.1f}%  BWT={bwt*100:+6.1f}%"
                f"  (diag=[{diag_str}] -> final=[{fin_str}])"
            )

    summary = {
        "param_counts": param_counts,
        "methods": {
            m: {
                "final_acc": mean_std(results_acc[m]),
                "bwt": mean_std(results_bwt[m]),
                "matrix_seed0": results_matrices[m][0],
            }
            for m in method_names
        },
    }
    print("\n--- Test B Summary (3-Seed Mean +/- Std) ---")
    for m in method_names:
        a = summary["methods"][m]["final_acc"]
        b = summary["methods"][m]["bwt"]
        print(f"  {m:26s}: Final ACC={a['mean']*100:5.1f}% +/- {a['std']*100:4.1f}%  |  BWT={b['mean']*100:+6.1f}% +/- {b['std']*100:4.1f}%")
    return summary


# ===========================================================================
# Test C: Real Gemma-3-1B Multi-Layer Residual Adaptation (`gemma3_feature_cache.pt`)
# ===========================================================================

def load_gemma3_cache_clean(path: str = "primitives/gemma3_feature_cache.pt") -> Dict:
    raw = torch.load(path, weights_only=False)
    layers = tuple(raw["layers"])
    clean_records = {}
    for grp, items in raw["records"].items():
        clean_items = []
        for it in items:
            clean_items.append({
                "layer_means": {l: it["layer_means"][l].float().clone() for l in layers},
                "layer_lasts": {l: it["layer_lasts"][l].float().clone() for l in layers},
                "pred_stats": it["pred_stats"].float().clone(),
            })
        clean_records[grp] = clean_items
    return {"d_model": int(raw["d_model"]), "layers": layers, "records": clean_records}


def run_test_c(seeds: Sequence[int]) -> Dict:
    print("\n" + "=" * 78)
    print("TEST C: Real Gemma-3-1B Multi-Layer Residual Adaptation (d=1152, L4->8->12->18->24)")
    print("=" * 78)

    cache = load_gemma3_cache_clean()
    d_model = cache["d_model"]
    layers = cache["layers"]
    recs = cache["records"]

    layer_mean: Dict[int, torch.Tensor] = {}
    layer_rms: Dict[int, float] = {}
    self_layer_vecs: Dict[int, torch.Tensor] = {}
    for l in layers:
        vecs = [it["layer_means"][l] for it in recs["self_general"]] + [
            it["layer_lasts"][l] for it in recs["self_general"]
        ]
        mat = torch.stack(vecs, dim=0)
        mu = mat.mean(dim=0, keepdim=True)
        centered = mat - mu
        rms = float(centered.pow(2).mean().sqrt().clamp(min=1e-6).item())
        layer_mean[l] = mu
        layer_rms[l] = rms
        self_layer_vecs[l] = centered / rms

    def norm_vec(v: torch.Tensor, l: int) -> torch.Tensor:
        return (v - layer_mean[l].squeeze(0)) / layer_rms[l]

    domain_prompts: List[List[Tuple[torch.Tensor, torch.Tensor]]] = []
    for d_name in SPECIALIST_DOMAINS:
        items = []
        for it in recs[d_name]:
            items.append((norm_vec(it["layer_means"][4], 4), norm_vec(it["layer_lasts"][4], 4)))
        domain_prompts.append(items)

    adapter_layers = (0, 1, 2, 3)
    rank = 16
    method_names = [
        "FullBackpropAdapter",
        "LastLayerOnlyAdapter",
        "ForwardSPSA_Adapter",
        "Dendritic_RandomDFA",
        "Dendritic_ProtonAligned",
    ]
    per_method_accs: Dict[str, List[float]] = {m: [] for m in method_names}
    per_method_times: Dict[str, List[float]] = {m: [] for m in method_names}
    per_method_cal_times: Dict[str, List[float]] = {m: [] for m in method_names}
    per_method_apical_mb: Dict[str, float] = {}
    surrogate_cos_logs: List[List[float]] = []
    align_logs: Dict[str, List[Dict]] = {"Dendritic_RandomDFA": [], "Dendritic_ProtonAligned": []}
    param_counts: Dict[str, int] = {}

    for seed in seeds:
        set_all_seeds(seed)
        backbone = FrozenVectorTransportBackbone(
            d_model=d_model, n_stages=4, n_classes=len(SPECIALIST_DOMAINS), hidden_dim=384
        )
        stage_cos = []
        for s_idx in range(4):
            src_l, dst_l = layers[s_idx], layers[s_idx + 1]
            x_src = self_layer_vecs[src_l]
            y_dst = self_layer_vecs[dst_l]
            stage = backbone.stages[s_idx]
            opt_s = torch.optim.AdamW(stage.parameters(), lr=3e-3, weight_decay=1e-2)
            for _ in range(90):
                opt_s.zero_grad(set_to_none=True)
                loss_s = F.mse_loss(stage(x_src), y_dst)
                loss_s.backward()
                opt_s.step()
            with torch.no_grad():
                cos_val = F.cosine_similarity(stage(x_src), y_dst, dim=-1).mean().item()
                stage_cos.append(round(cos_val, 4))
        surrogate_cos_logs.append(stage_cos)

        with torch.no_grad():
            q_head, _ = torch.linalg.qr(torch.randn(d_model, len(SPECIALIST_DOMAINS)))
            backbone.readout_head.weight.copy_(q_head.t() * 2.0)
        backbone.freeze_backbone(freeze_head=True)

        g_sp = torch.Generator().manual_seed(seed + 4242)
        x_tr_list, y_tr_list, x_te_list, y_te_list = [], [], [], []
        for cls_id, items in enumerate(domain_prompts):
            n_items = len(items)
            perm = torch.randperm(n_items, generator=g_sp).tolist()
            n_test_cls = max(2, n_items // 4)
            te_ids = set(perm[:n_test_cls])
            for idx_p, (xm, xl) in enumerate(items):
                if idx_p in te_ids:
                    x_te_list.append(xm)
                    y_te_list.append(cls_id)
                else:
                    x_tr_list.extend([xm, xl])
                    y_tr_list.extend([cls_id, cls_id])
        x_tr = torch.stack(x_tr_list, dim=0)
        y_tr = torch.tensor(y_tr_list, dtype=torch.long)
        x_te = torch.stack(x_te_list, dim=0)
        y_te = torch.tensor(y_te_list, dtype=torch.long)

        x_cal = self_layer_vecs[4][:16]
        print(f"\n[Seed {seed}] Frozen Gemma-3 transport fit cos={stage_cos} | train={len(x_tr)}, test={len(x_te)}")

        n_epochs = 30
        bs = 16
        for mname in method_names:
            set_all_seeds(seed + 55)
            cal_s = 0.0
            if mname == "FullBackpropAdapter":
                model = FullBackpropAdapter(backbone, adapter_layers, rank=rank, lr=3e-3)
            elif mname == "LastLayerOnlyAdapter":
                model = LastLayerOnlyAdapter(backbone, adapter_layers, rank=rank, lr=3e-3)
            elif mname == "ForwardSPSA_Adapter":
                model = ForwardSPSA_Adapter(backbone, adapter_layers, rank=rank, lr=4e-3, eps=1e-2, n_probes=2)
            elif mname == "Dendritic_RandomDFA":
                model = DendriticPlasticSystem(backbone, adapter_layers, rank=rank, apical_mode="random_dfa", lr=3e-3)
            elif mname == "Dendritic_ProtonAligned":
                model = DendriticPlasticSystem(backbone, adapter_layers, rank=rank, apical_mode="proton_aligned", lr=3e-3)
                # Compact rank-64 factored P_self (vs dense 1152x1152 = 9x smaller static footprint!)
                cal_s = model.calibrate_apical_transport(x_cal, n_probes=96, eps=1e-2, apical_rank_self=64)
            else:
                raise ValueError(mname)

            param_counts[mname] = model.count_trainable_params()
            per_method_cal_times[mname].append(cal_s)
            if isinstance(model, DendriticPlasticSystem):
                per_method_apical_mb[mname] = round(model.total_static_apical_memory_bytes() / (1024.0 * 1024.0), 3)
            else:
                per_method_apical_mb[mname] = 0.0

            if mname in align_logs:
                align_logs[mname].append(model.measure_gradient_alignment(x_tr[:24], y_tr[:24]))

            t0 = time.perf_counter()
            g_perm = torch.Generator().manual_seed(seed + 777)
            for _ep in range(n_epochs):
                perm = torch.randperm(x_tr.shape[0], generator=g_perm)
                for i in range(0, x_tr.shape[0], bs):
                    idx = perm[i : i + bs]
                    model.train_step(x_tr[idx], y_tr[idx])
            elapsed = time.perf_counter() - t0

            acc = eval_accuracy(model, x_te, y_te)
            per_method_accs[mname].append(acc)
            per_method_times[mname].append(elapsed)

            extra = ""
            if mname in align_logs:
                al = align_logs[mname][-1]
                extra = (
                    f" | cal={cal_s:.2f}s apical={per_method_apical_mb[mname]:.2f}MB"
                    f" | L0={al[0]['cos_all']:+.3f}, L1={al[1]['cos_all']:+.3f}, L2={al[2]['cos_all']:+.3f}, L3={al[3]['cos_all']:+.3f}"
                )
            print(f"  {mname:26s}: acc={acc*100:5.1f}%  time={elapsed:5.2f}s{extra}")

    summary = {
        "d_model": d_model,
        "layers": list(layers),
        "domains": SPECIALIST_DOMAINS,
        "surrogate_fit_cos_seed0": surrogate_cos_logs[0],
        "param_counts": param_counts,
        "static_apical_mb": per_method_apical_mb,
        "methods": {
            m: {
                "test_acc": mean_std(per_method_accs[m]),
                "train_time_s": mean_std(per_method_times[m]),
                "calibration_time_s": mean_std(per_method_cal_times[m]),
            }
            for m in method_names
        },
        "gradient_alignment_seed0": {
            m: {str(k): v for k, v in align_logs[m][0].items()}
            for m in align_logs
        },
    }
    print("\n--- Test C Summary (3-Seed Mean +/- Std) ---")
    for m in method_names:
        ms = summary["methods"][m]["test_acc"]
        print(f"  {m:26s}: {ms['mean']*100:5.1f}% +/- {ms['std']*100:4.1f}%")
    return summary


# ===========================================================================
# Test D: True Depth-Scaling Activation + Static Apical + TOTAL Footprint & Latency
# ===========================================================================

def run_test_d(depths: Sequence[int] = (8, 16, 32, 64)) -> Dict:
    print("\n" + "=" * 78)
    print("TEST D: True Depth-Scaling Saved Activation Memory, Static Apical Buffers,")
    print("        TOTAL Update Footprint (MB), One-Time Calibration Time, & Step Latency")
    print("        d_model=512, T=128, H=8, d_ff=2048, batch=2, 4 adapters rank=16")
    print("        Factored apical ranks: r_self=32, r_cross=16 (O(M*H*d*r_p) static!)")
    print("=" * 78)

    d_model = 512
    seq_len = 128
    n_heads = 8
    d_ff = 2048
    bsz = 2
    rank = 16
    r_self = 32
    r_cross = 16
    n_classes = 8
    n_timed_steps = 3

    # Compact calibration config used to measure authentic one-time JVP calibration wall time
    cal_bsz = 2
    cal_seq_len = 8
    cal_n_probes = 32

    sweep_results = {}
    for L in depths:
        set_all_seeds(42 + L)
        adapter_layers = (L // 4, L // 2, (3 * L) // 4, L - 1)
        backbone = FrozenTransformerBackbone(
            n_layers=L, d_model=d_model, n_heads=n_heads, d_ff=d_ff, n_classes=n_classes, seed=42 + L
        )
        backbone.freeze_backbone(freeze_head=True)

        x = torch.randn(bsz, seq_len, d_model)
        y = torch.randint(0, n_classes, (bsz,))
        x_cal = torch.randn(cal_bsz, cal_seq_len, d_model)

        dendritic_model = DendriticPlasticSystem(
            backbone, adapter_layers, rank=rank, apical_mode="proton_aligned", lr=1e-3
        )
        # Authentic one-time JVP calibration producing genuine low-rank factored (A, B) buffers!
        cal_time_s = dendritic_model.calibrate_apical_transport(
            x_cal,
            n_probes=cal_n_probes,
            eps=1e-2,
            apical_rank_self=r_self,
            apical_rank_cross=r_cross,
        )

        models = {
            "FullBackpropAdapter": FullBackpropAdapter(backbone, adapter_layers, rank=rank, lr=1e-3),
            "DendriticPlasticBlock": dendritic_model,
            "LastLayerOnlyAdapter": LastLayerOnlyAdapter(backbone, adapter_layers, rank=rank, lr=1e-3),
            "ForwardSPSA_Adapter": ForwardSPSA_Adapter(
                backbone, adapter_layers, rank=rank, lr=1e-3, eps=1e-2, n_probes=1
            ),
        }

        depth_entry = {
            "adapter_layers": list(adapter_layers),
            "dendritic_onetime_calibration_s": round(cal_time_s, 3),
            "methods": {},
        }
        print(f"\n[Depth L={L:2d}] adapters={adapter_layers} | one-time JVP cal={cal_time_s:.2f}s (T_cal={cal_seq_len}, K={cal_n_probes})")
        for mname, model in models.items():
            model.train_step(x, y)
            mem = measure_step_memory_breakdown_mb(model, x, y)
            step_ms = []
            for _ in range(n_timed_steps):
                t0 = time.perf_counter()
                model.train_step(x, y)
                step_ms.append((time.perf_counter() - t0) * 1000.0)

            ms_stat = mean_std(step_ms)
            depth_entry["methods"][mname] = {
                **mem,
                "step_time_ms": ms_stat,
                "trainable_params": model.count_trainable_params(),
            }
            print(
                f"  {mname:22s}: act={mem['saved_activation_mb']:6.2f} MB "
                f"(auto={mem['autograd_saved_mb']:6.2f}, loc={mem['local_cache_mb']:4.2f}) + "
                f"apical={mem['static_apical_buffers_mb']:4.2f} MB => "
                f"TOTAL={mem['total_update_footprint_mb']:6.2f} MB | "
                f"step={ms_stat['mean']:6.1f} +/- {ms_stat['std']:4.1f} ms"
            )

        bp = depth_entry["methods"]["FullBackpropAdapter"]
        dn = depth_entry["methods"]["DendriticPlasticBlock"]
        depth_entry["dendritic_vs_backprop"] = {
            "activation_memory_reduction_x": round(bp["saved_activation_mb"] / max(1e-6, dn["saved_activation_mb"]), 2),
            "total_footprint_reduction_x": round(bp["total_update_footprint_mb"] / max(1e-6, dn["total_update_footprint_mb"]), 2),
            "step_speedup_x": round(bp["step_time_ms"]["mean"] / max(1e-6, dn["step_time_ms"]["mean"]), 2),
        }
        print(
            f"  --> Dendritic vs FullBackprop at L={L}: "
            f"{depth_entry['dendritic_vs_backprop']['activation_memory_reduction_x']:.2f}x less activation mem, "
            f"{depth_entry['dendritic_vs_backprop']['total_footprint_reduction_x']:.2f}x less TOTAL footprint, "
            f"{depth_entry['dendritic_vs_backprop']['step_speedup_x']:.2f}x step speedup"
        )
        sweep_results[str(L)] = depth_entry

    llama3_proj = compute_llama3_8b_projection_mb(
        d_model=4096, n_heads=32, n_adapter_layers=4, r_self=64, r_cross=32
    )
    print(
        f"\n[Llama-3-8B Scale Projection: d=4096, H=32, M=4, r_self=64, r_cross=32]"
        f"\n  Old Dense Apical Buffers (fp32): {llama3_proj['dense_fp32_mb']:.1f} MB (~{llama3_proj['dense_fp32_mb']/1024:.2f} GB)"
        f"\n  New Factored Apical (fp32)     : {llama3_proj['factored_fp32_mb']:.1f} MB ({llama3_proj['compression_ratio_fp32_x']:.1f}x smaller!)"
        f"\n  New Factored Apical (bf16)     : {llama3_proj['factored_bf16_mb']:.1f} MB ({llama3_proj['compression_ratio_bf16_x']:.1f}x smaller!)"
    )

    return {
        "config": {
            "d_model": d_model,
            "seq_len": seq_len,
            "n_heads": n_heads,
            "d_ff": d_ff,
            "batch_size": bsz,
            "rank": rank,
            "apical_rank_self": r_self,
            "apical_rank_cross": r_cross,
            "cal_config": {"batch_size": cal_bsz, "seq_len": cal_seq_len, "n_probes": cal_n_probes},
        },
        "depths": sweep_results,
        "llama3_8b_projection": llama3_proj,
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark DendriticPlasticBlock vs Baselines (Round-2)")
    parser.add_argument("--tests", type=str, default="A1,A2,B,C,D", help="Comma-separated tests (A1,A2,B,C,D)")
    parser.add_argument("--seeds", type=str, default="42,137,2026", help="Comma-separated seeds")
    parser.add_argument("--out", type=str, default="primitives/results_dendritic.json")
    args = parser.parse_args()

    tests = [t.strip().upper() for t in args.tests.split(",") if t.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    t_start = time.perf_counter()
    results = {
        "meta": {
            "round": 2,
            "seeds": seeds,
            "torch_version": torch.__version__,
            "num_threads": torch.get_num_threads(),
        }
    }

    if "A1" in tests or "A" in tests:
        results["test_A1_multihop"] = run_test_a(seeds)
    if "A2" in tests or "A" in tests:
        results["test_A2_multilayer_active_attn"] = run_test_a2(seeds)
    if "B" in tests:
        results["test_B_continual"] = run_test_b(seeds)
    if "C" in tests:
        results["test_C_gemma3_real"] = run_test_c(seeds)
    if "D" in tests:
        results["test_D_depth_scaling"] = run_test_d()

    results["meta"]["total_wall_s"] = round(time.perf_counter() - t_start, 2)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Round-2 benchmark results to {args.out} in {results['meta']['total_wall_s']:.1f}s")


if __name__ == "__main__":
    main()
