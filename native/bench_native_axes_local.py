"""Fast local verification of all 6 Phase-3 Native ValenceShell axes before TPU v6e-1 launch.

Verifies end-to-end on CPU (~15-30s):
  1. `preset_50m` / `preset_300m` / `preset_1b` meta-device parameter & buffer audit
  2. Static-shape `forward_xla_pretrain()` + Co-Trained Isotropy Loss (anisotropy reduction)
  3. Native Mid-Generation Dynamic Re-Routing (`route_sequence_windows` & `generate_dynamic`)
  4. Compact `d_route` `ThymicImmuneGate` (zero-regex junk rejection) + `sleep_consolidate_native` (ZoneRefining + R->1)
  5. Deterministic Verifiable RLVR Sandbox (`learn_from_verifier_rlvr`, zero gold labels!)
"""

from __future__ import annotations

import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from native.valenceshell_native import NativeValenceConfig, NativeValenceShell
from native.bench_mini_native import VOCAB_SIZE, TOK2ID, encode, make_graph_sample, make_continual_domain_data

torch.set_num_threads(4)


def main() -> None:
    t0 = time.perf_counter()
    random.seed(42)
    torch.manual_seed(42)

    # 1. Meta-device audits across 50M / 300M / 1B presets (verifies zero meta-init bugs)
    print("=== 1. Meta-Device Preset Audits (50M / 300M / 1B) ===")
    with torch.device("meta"):
        for name, fn in [
            ("50M (TPU v6e-1)", NativeValenceConfig.preset_50m),
            ("300M", NativeValenceConfig.preset_300m),
            ("1B", NativeValenceConfig.preset_1b),
        ]:
            m_meta = NativeValenceShell(fn())
            a = m_meta.parameter_audit()
            gate_mb = (m_meta.immune_gate.W_8_24.numel() * 4) / (1024 * 1024)
            print(
                f"  {name:16s} | total={a['total_params']/1e6:6.1f}M "
                f"(proton={a['proton_params']/1e6:5.1f}M, shell={a['shell_params']/1e6:4.1f}M [{a['shell_pct_of_total']}%]) "
                f"| depth R1={a['effective_depth_R1']}L -> R8={a['effective_depth_Rmax']}L | gate_W={gate_mb:.2f} MB"
            )

    # 2. XLA-Static Pretrain + Co-Trained Isotropy Regularizer
    print("\n=== 2. Static XLA Pretrain + Co-Trained Isotropy Loss ===")
    cfg = NativeValenceConfig(
        vocab_size=VOCAB_SIZE,
        d_model=128,
        n_heads=4,
        n_kv_heads=4,
        d_ff=384,
        n_prelude=1,
        n_core=1,
        n_coda=1,
        max_seq_len=96,
        max_recurrence=6,
        default_train_recurrence=4,
        bptt_steps=4,
        max_branches=6,
        branch_rank=32,
        top_k=2,
        d_route=64,
        engram_heads=8,
        engram_bits=6,
        engram_d_val=32,
    )
    model = NativeValenceShell(cfg)
    rng = random.Random(123)
    pre_samples = [make_graph_sample(rng, n_nodes=6, hops=rng.randint(1, 3)) for _ in range(96)]
    opt = torch.optim.AdamW(model.proton_parameters(), lr=4e-3, weight_decay=1e-2)
    model.train()
    first_lm, last_lm, first_iso, last_iso = 0.0, 0.0, 0.0, 0.0
    for step in range(1, 101):
        batch = [pre_samples[(step * 16 + j) % len(pre_samples)] for j in range(16)]
        xs = torch.stack([b[0] for b in batch], dim=0)
        labels = xs.clone()
        opt.zero_grad(set_to_none=True)
        tot, lm, iso, rvec = model.forward_xla_pretrain(
            xs, labels, recurrence_steps=4, iso_weight=0.02, r1_sup_weight=0.25, mid_sup_weight=0.15
        )
        tot.backward()
        torch.nn.utils.clip_grad_norm_(model.proton_parameters(), 1.0)
        opt.step()
        if step == 1:
            first_lm, first_iso = float(lm.item()), float(iso.item())
        last_lm, last_iso = float(lm.item()), float(iso.item())
    aniso = model.measure_anisotropy(rvec)
    print(f"  XLA pretrain 100 steps: lm {first_lm:.3f}->{last_lm:.3f} | iso {first_iso:.4f}->{last_iso:.4f} | route anisotropy={aniso:.4f}")
    assert last_lm < first_lm, "XLA pretrain LM loss did not decrease!"
    assert aniso < 0.75, f"Expected healthy route isotropy (<0.75), got {aniso}"

    # Freeze Proton & Calibrate Vacuum + Native d_route ThymicImmuneGate
    model.freeze_proton()
    vac_ids = [b[0][: b[1]] for b in pre_samples[:32]]
    model.calibrate_vacuum(vac_ids)
    assert model.immune_gate._is_calibrated, "Native ThymicImmuneGate failed to calibrate!"

    # 3. Continual Domains + Mid-Generation Dynamic Re-Routing (Lifting T=1 Prompt Lock!)
    print("\n=== 3. Mid-Generation Dynamic Re-Routing (Multi-Segment Stream) ===")
    da_tr, _ = make_continual_domain_data("DA", entity_offset=0, answer_offset=0, n_facts=4)
    db_tr, _ = make_continual_domain_data("DB", entity_offset=4, answer_offset=2, n_facts=4)
    dc_tr, _ = make_continual_domain_data("DC", entity_offset=8, answer_offset=4, n_facts=4)
    ra = model.learn_domain_batch(da_tr, steps=80, recurrence_steps=3, lr=1.2e-2, batch_size=4)
    rb = model.learn_domain_batch(db_tr, steps=60, recurrence_steps=3, lr=1.2e-2, batch_size=4)
    rc = model.learn_domain_batch(dc_tr, steps=60, recurrence_steps=3, lr=1.2e-2, batch_size=4)
    print(f"  Learned domains: DA={ra} | DB={rb} | DC={rc}")

    # Concatenate: [DA prompt (9 tok)] + [DB prompt (9 tok)] + [Neutral Proton (13 tok)] + [DC prompt (9 tok)]
    seg_a = da_tr[0][0][: da_tr[0][1]]
    seg_b = db_tr[0][0][: db_tr[0][1]]
    seg_n = vac_ids[0]
    seg_c = dc_tr[0][0][: dc_tr[0][1]]
    stream = torch.cat([seg_a, seg_b, seg_n, seg_c], dim=0)
    win_trace = model.route_sequence_windows(stream, window_size=9, stride=9)
    orbs_seen = [w["top_orbital"] for w in win_trace]
    print(f"  Stream window trace (DA -> DB -> Neutral -> DC): {win_trace}")
    assert ra["orbital"] in orbs_seen and rb["orbital"] in orbs_seen and rc["orbital"] in orbs_seen and (-1 in orbs_seen), (
        f"Expected dynamic stream switching across orbitals {ra['orbital']},{rb['orbital']},{rc['orbital']} and Proton (-1), got {orbs_seen}"
    )
    gen_ids, gen_trace = model.generate_dynamic(seg_a, max_new_tokens=6, recurrence_steps=3, adaptive_halt=True, reroute_window=9, reroute_every=3)
    print(f"  generate_dynamic: generated {int(gen_ids.numel() - seg_a.numel())} tokens | first step={gen_trace[0]}")
    assert len(gen_trace) == 6

    # 4. Zero-Regex Native ThymicImmuneGate + Zone-Refining + R->1 Sleep Consolidation
    print("\n=== 4. Native ThymicImmuneGate + ZoneRefining + R->1 Sleep Consolidation ===")
    junk_rep = torch.full((24,), TOK2ID["N0"], dtype=torch.long)
    dec_junk = model.screen_input_hygiene(junk_rep, update_memory=False)
    dec_clean = model.screen_input_hygiene(vac_ids[0], update_memory=False)
    print(f"  Hygiene junk(repeat): accepted={dec_junk.accepted} (reason={dec_junk.reason}, danger={dec_junk.danger_score:.2f})")
    print(f"  Hygiene clean(self):  accepted={dec_clean.accepted} (reason={dec_clean.reason}, danger={dec_clean.danger_score:.2f})")
    assert not dec_junk.accepted, "ThymicImmuneGate failed to reject repetitive junk stream!"

    sleep_rep = model.sleep_consolidate_native(orbital_idx=ra["orbital"], r_teacher=3, zone_refine=True, distill_r1=True, distill_steps=90, distill_lr=1.5e-2)
    print(f"  sleep_consolidate_native(DA): {sleep_rep}")
    assert len(sleep_rep["refined"]) == 1 and sleep_rep["distilled"][0]["post_myelin"] >= 0.75

    # 5. Deterministic Verifiable RLVR Sandbox (Zero Gold Labels!)
    print("\n=== 5. Deterministic Verifiable RLVR Sandbox (Zero Gold Labels!) ===")
    # Brand-new domain DOOD with 4 unseen entities E12..E15; verifier accepts ONLY target node N{(k+1)%6}
    rlvr_tasks = []
    for k in range(4):
        p_ids = encode(["<BOS>", "DOOD", f"E{12 + k}", "|", "S", f"N{k % 6}", "H", "K2", "="])
        target_tok = TOK2ID[f"N{(k + 1) % 6}"]

        def _make_verifier(tgt: int):
            def _verify(comp_ids: torch.Tensor):
                ok = (comp_ids.numel() >= 1) and (int(comp_ids[0].item()) == tgt)
                return ok, (1.0 if ok else 0.0)
            return _verify

        rlvr_tasks.append((p_ids, _make_verifier(target_tok)))

    pre_hits = sum(
        int(vfn(model.generate_dynamic(p, max_new_tokens=1, recurrence_steps=3, adaptive_halt=False, temperature=0.0)[0][len(p):])[0])
        for p, vfn in rlvr_tasks
    )
    rlvr_res = model.learn_from_verifier_rlvr(
        rlvr_tasks,
        max_new_tokens=1,
        r_explore=3,
        n_rollouts=32,
        temperature=2.2,
        train_steps=80,
        lr=1.5e-2,
        distill_to_r1=True,
    )
    post_hits = 0
    post_steps = []
    solved_steps = []
    for p, vfn in rlvr_tasks:
        g_ids, tr = model.generate_dynamic(p, max_new_tokens=1, recurrence_steps=3, adaptive_halt=True, temperature=0.0)
        ok, _ = vfn(g_ids[len(p):])
        post_hits += int(ok)
        post_steps.append(tr[0]["steps_taken"])
        if ok:
            solved_steps.append(tr[0]["steps_taken"])
    print(f"  RLVR Sandbox: pre={pre_hits}/4 -> solved_in_explore={rlvr_res['solved_tasks']}/4 -> post_greedy_R1={post_hits}/4 (steps={post_steps})")
    assert rlvr_res["solved_tasks"] >= 3 and post_hits >= rlvr_res["solved_tasks"]
    assert solved_steps and all(s == 1 for s in solved_steps), f"Expected all solved RLVR tasks to halt at R=1, got {solved_steps}"

    # 6. Zero-Global-Backprop Local Dendritic Plasticity (`learn_domain_dendritic`)
    print("\n=== 6. Zero-Global-Backprop Local Dendritic Plasticity ===")
    dend_tr = [
        (encode(["<BOS>", "DC", f"E{12 + k}", "|", "S", f"N{k % 6}", "H", "K1", "=", f"N{(k + 3) % 6}"]), 9)
        for k in range(4)
    ]
    d_res = model.learn_domain_dendritic(dend_tr, steps=70, lr=2e-2)
    dend_hits = 0
    for ids, pl in dend_tr:
        g_ids, tr = model.generate_dynamic(ids[:pl], max_new_tokens=1, recurrence_steps=3, adaptive_halt=True, temperature=0.0)
        dend_hits += int(int(g_ids[-1].item()) == int(ids[pl].item()))
    print(f"  Dendritic (zero-backprop): {d_res} | greedy_R1_acc={dend_hits}/4")
    assert d_res["zero_global_backprop"] is True and d_res["loss"] < 0.25 and dend_hits == 4

    print(f"\n=== ALL_6_NATIVE_AXES_LOCAL_CHECKS_PASSED! ({time.perf_counter()-t0:.1f}s) ===")


if __name__ == "__main__":
    main()
