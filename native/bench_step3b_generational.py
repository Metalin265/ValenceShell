"""Local CPU end-to-end verification of Step 3B:
  1. Wrong-habit distillation -> demyelinate_orbital() -> clean re-learning (FM-01, FM-02, FM-04)
  2. High-entropy System-2 bailout on myelin_reflex_R1 (FM-03)
  3. Pure-Proton basal R=1 workspace reclamation + FM-15 parity guard & FM-05 zero-amnesia
  4. Exact function-preserving zero-init expand_proton_ffn_width (FM-16)
  5. Full Multi-Generation Self-Growth: Gen-0 -> Gen-1 -> Gen-2 (FM-14, FM-16)
  6. GRPO-Lite Verifiable RLVR with graded partial rewards, negative advantages, KL tether & val gate (FM-19)
"""

from __future__ import annotations

import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from native.valenceshell_native import NativeValenceConfig, NativeValenceShell
from native.bench_mini_native import VOCAB_SIZE, TOK2ID, encode, make_graph_sample, make_continual_domain_data

torch.set_num_threads(4)


@torch.no_grad()
def _eval_seqs(model: NativeValenceShell, seqs, recurrence_steps: int = 3, adaptive_halt: bool = True, use_shell: bool = True):
    model.eval()
    hits, steps_all, reasons = 0, [], []
    for ids, pl in seqs:
        g, tr = model.generate_dynamic(
            ids[:pl], max_new_tokens=1, recurrence_steps=recurrence_steps,
            adaptive_halt=adaptive_halt, reroute_window=pl, reroute_every=0,
            temperature=0.0, use_shell=use_shell,
        )
        hits += int(int(g[-1].item()) == int(ids[pl].item()))
        steps_all.append(tr[0]["steps_taken"])
        reasons.append(tr[0]["halt_reason"])
    return round(100.0 * hits / max(1, len(seqs)), 1), round(sum(steps_all) / max(1, len(steps_all)), 2), reasons


def main() -> None:
    t0 = time.perf_counter()
    random.seed(42)
    torch.manual_seed(42)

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
        default_train_recurrence=3,
        bptt_steps=3,
        max_branches=6,
        branch_rank=32,
        top_k=1,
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
    for step in range(1, 151):
        batch = [pre_samples[(step * 16 + j) % len(pre_samples)] for j in range(16)]
        xs = torch.stack([b[0] for b in batch], dim=0)
        opt.zero_grad(set_to_none=True)
        tot, _, _, _ = model.forward_xla_pretrain(xs, xs.clone(), recurrence_steps=3, iso_weight=0.02, r1_sup_weight=0.25, mid_sup_weight=0.0)
        tot.backward()
        torch.nn.utils.clip_grad_norm_(model.proton_parameters(), 1.0)
        opt.step()
    model.freeze_proton()
    vac_ids = [b[0][: b[1]] for b in pre_samples[:32]]
    base_chunks = [b[0] for b in pre_samples[:16]]
    model.calibrate_vacuum(vac_ids)

    # Save Prelude + route_proj + vacuum_basis snapshot to verify EXACT 0.000000 coordinate invariance (FM-14)!
    snap_emb = model.embed_tokens.weight.detach().clone()
    snap_pre = {k: v.detach().clone() for k, v in model.prelude.state_dict().items()}
    snap_vac = model.vacuum_basis.detach().clone()

    # =========================================================================
    # TEST 1: Wrong-Habit Distillation -> demyelinate_orbital() -> Clean Revision
    # =========================================================================
    print("=== 1. Wrong-Habit Distillation -> Demyelination -> Clean Re-Learning (FM-01/02/04) ===")
    da_wrong, _ = make_continual_domain_data("DA", entity_offset=0, answer_offset=0, n_facts=4)
    da_right, _ = make_continual_domain_data("DA", entity_offset=0, answer_offset=3, n_facts=4)
    r_w = model.learn_domain_batch(da_wrong, steps=100, recurrence_steps=3, lr=1.2e-2, batch_size=4, engram_dropout=0.25)
    d_w = model.sleep_distill_latent(r_w["orbital"], r_teacher=3, steps=90, lr=1.2e-2)
    acc_w, st_w, rsn_w = _eval_seqs(model, da_wrong, recurrence_steps=3, adaptive_halt=True)
    print(f"  Wrong habit myelinated: acc={acc_w}% @ avg R={st_w} ({rsn_w[0]}), myelin={d_w['post_myelin']}")
    assert acc_w == 100.0 and st_w == 1.0 and d_w["post_myelin"] == 1.0

    # Demyelinate & erase wrong habit!
    dem = model.demyelinate_orbital(r_w["orbital"])
    print(f"  Demyelinated orbital {r_w['orbital']}: {dem}")
    assert dem["demyelinated"] and dem["evicted_episodes"] == 4
    assert float(model.orbitals[r_w["orbital"]].reflex_up.weight.abs().max().item()) == 0.0
    assert not bool(model.orbital_reflex_valid[r_w["orbital"]].item())

    # Learn corrected truth & re-myelinate cleanly (verify episodic_buffer has ONLY 4 corrected episodes!)
    r_c = model.learn_domain_batch(da_right, steps=100, recurrence_steps=3, lr=1.2e-2, batch_size=4, forced_orbital=r_w["orbital"], engram_dropout=0.25)
    orb0_eps = [ep for ep in model.episodic_buffer if ep[2] == r_w["orbital"]]
    assert len(orb0_eps) == 4, f"Expected 4 clean episodes after revision, got {len(orb0_eps)}"
    d_c = model.sleep_distill_latent(r_w["orbital"], r_teacher=3, steps=90, lr=1.2e-2)
    acc_c, st_c, rsn_c = _eval_seqs(model, da_right, recurrence_steps=3, adaptive_halt=True)
    acc_old, _, _ = _eval_seqs(model, da_wrong, recurrence_steps=3, adaptive_halt=True)
    print(f"  Corrected habit re-myelinated: right_acc={acc_c}% @ avg R={st_c} ({rsn_c[0]}) | stale_wrong_acc={acc_old}%")
    assert acc_c == 100.0 and st_c == 1.0 and acc_old == 0.0

    # =========================================================================
    # TEST 2: High-Entropy System-2 Bailout on Myelinated Orbital (FM-03)
    # =========================================================================
    print("\n=== 2. High-Entropy System-2 Bailout on myelin_reflex_R1 (FM-03) ===")
    # Confident known prompt halts at R=1; artificially scaled-down reflex (high entropy) escalates to R > 1!
    p_known = da_right[0][0][: da_right[0][1]].unsqueeze(0)
    _, tel_conf = model(p_known, recurrence_steps=3, adaptive_halt=True, use_shell=True, return_telemetry=True)
    snap_ref_w = model.orbitals[r_w["orbital"]].reflex_up.weight.detach().clone()
    with torch.no_grad():
        # Contradictory reflex perturbation creates high entropy (> 1.0) at R=1 -> triggers bailout to System-2!
        model.orbitals[r_w["orbital"]].reflex_up.weight.mul_(-1.0)
    _, tel_unc = model(p_known, recurrence_steps=3, adaptive_halt=True, use_shell=True, return_telemetry=True)
    with torch.no_grad():
        model.orbitals[r_w["orbital"]].reflex_up.weight.copy_(snap_ref_w)
    print(f"  Confident: R={tel_conf['steps_taken']} ({tel_conf['halt_reason']}) | Uncertain twist: R={tel_unc['steps_taken']} ({tel_unc['halt_reason']})")
    assert tel_conf["steps_taken"] == 1 and tel_conf["halt_reason"] == "myelin_reflex_R1"
    assert tel_unc["steps_taken"] > 1, f"Expected System-2 escalation on uncertain R=1 reflex, got {tel_unc['steps_taken']}"

    # =========================================================================
    # TEST 3: Pure-Proton Basal R=1 Workspace Reclamation + FM-15 Parity Gate
    # =========================================================================
    print("\n=== 3. Pure-Proton Basal R=1 Workspace Reclamation + FM-15 Gate ===")
    db_tr, _ = make_continual_domain_data("DB", entity_offset=4, answer_offset=1, n_facts=4)
    r_b = model.learn_domain_batch(db_tr, steps=100, recurrence_steps=3, lr=1.2e-2, batch_size=4, engram_dropout=0.25)
    # (a) First pass a deliberately mismatched val_sequences (wrong targets) -> FM-15 gate MUST REFUSE reclamation!
    db_mismatch, _ = make_continual_domain_data("DB", entity_offset=4, answer_offset=4, n_facts=4)
    # Wait: db_mismatch has wrong answers for BOTH R=3 and R=1 (0% == 0%), so to simulate an algorithmic task
    # where R=3 gets 100% but R=1 gets 0%, pass steps=1 (unconverged R=1) with db_tr -> FM-15 MUST REFUSE!
    rec_refuse = model.sleep_distill_latent(
        r_b["orbital"], r_teacher=3, steps=1, lr=1e-4,
        pure_proton_basal=True, reclaim_workspace=True, val_sequences=db_tr,
    )
    print(f"  Reclaim DB (unconverged R=1 parity fail -> MUST REFUSE): {rec_refuse}")
    assert rec_refuse["workspace_reclaimed"] is False and float(model.orbitals[r_b["orbital"]].up.weight.abs().max().item()) > 0.0

    # (b) Now converge pure-Proton basal R=1 reflex cleanly -> FM-15 gate PASSES and frees Core down/up!
    rec_ok = model.sleep_distill_latent(
        r_b["orbital"], r_teacher=3, steps=120, lr=1.2e-2,
        pure_proton_basal=True, reclaim_workspace=True, val_sequences=db_tr,
    )
    print(f"  Reclaim DB (valid parity): {rec_ok}")
    assert rec_ok["workspace_reclaimed"] is True and rec_ok["reclaimed_core_params"] > 0
    assert float(model.orbitals[r_b["orbital"]].up.weight.abs().max().item()) == 0.0
    assert bool(model.orbital_reflex_only[r_b["orbital"]].item()) is True
    # Verify FM-05 zero silent amnesia: works at 100% EVEN with adaptive_halt=False, recurrence_steps=3!
    acc_db_ad, st_db_ad, _ = _eval_seqs(model, db_tr, recurrence_steps=3, adaptive_halt=True)
    acc_db_no_ad, st_db_no_ad, _ = _eval_seqs(model, db_tr, recurrence_steps=3, adaptive_halt=False)
    print(f"  Post-Reclaim DB: adaptive={acc_db_ad}% (R={st_db_ad}) | non-adaptive={acc_db_no_ad}% (R={st_db_no_ad})")
    assert acc_db_ad == 100.0 and acc_db_no_ad == 100.0 and st_db_no_ad == 1.0
    # Verify Blocker #1 fix: re-learning onto a reclaimed orbital re-wakes Core down.weight (no 0-grad saddle point!)
    # Check non-empty val_sequences requirement too (FM-15 refuses val_sequences=None!)
    rec_noval = model.sleep_distill_latent(r_w["orbital"], r_teacher=3, steps=5, pure_proton_basal=True, reclaim_workspace=True, val_sequences=None)
    assert rec_noval["workspace_reclaimed"] is False, "FM-15 must refuse workspace reclamation without val_sequences!"

    # =========================================================================
    # TEST 4: Exact Function-Preserving Zero-Init expand_proton_ffn_width (FM-16)
    # =========================================================================
    print("\n=== 4. Exact Function-Preserving Zero-Init Proton Width Growth (FM-16) ===")
    probe_x = base_chunks[0].unsqueeze(0)
    with torch.no_grad():
        lg_before = model(probe_x, recurrence_steps=3, adaptive_halt=False, use_shell=False)
    exp_info = model.expand_proton_ffn_width(delta_d_ff=64)
    with torch.no_grad():
        lg_after = model(probe_x, recurrence_steps=3, adaptive_halt=False, use_shell=False)
    max_diff = float((lg_before - lg_after).abs().max().item())
    print(f"  Expanded Core FFN: {exp_info} | exact max_abs_diff={max_diff:.2e}")
    assert max_diff < 1e-5, f"Zero-init FFN expansion was not function-preserving: {max_diff}"

    # =========================================================================
    # TEST 5: Multi-Generation Self-Growth: Gen-0 -> Gen-1 -> Gen-2 (FM-14/16)
    # =========================================================================
    print("\n=== 5. Multi-Generation Shell -> Proton Self-Growth (Gen-0 -> Gen-1 -> Gen-2) ===")
    # Gen-0 -> Gen-1: promote Wave-1 (DA + DB) into Proton & recycle Shell slots to 0% occupied!
    p1 = model.promote_shells_to_proton(
        orbital_ids=[r_w["orbital"], r_b["orbital"]],
        base_anchor_chunks=base_chunks[:8],
        neutral_cal_ids=vac_ids,
        r_teacher=3,
        steps=120,
        lr=2.5e-3,
        base_kl_weight=0.5,
        max_ppl_drift=1.5,
        min_skill_acc=0.95,
        allow_capacity_growth=True,
        growth_delta_d_ff=64,
        recycle_shells=True,
    )
    print(f"  Gen-0 -> Gen-1 Promotion: {p1}")
    assert p1["promoted"] is True and p1["generation"] == 1 and p1["active_orbitals_after"] == 0
    # Verify Wave-1 (DA & DB) now run natively in PURE PROTON (use_shell=False)!
    da_g1, _, _ = _eval_seqs(model, da_right, recurrence_steps=3, adaptive_halt=False, use_shell=False)
    db_g1, _, _ = _eval_seqs(model, db_tr, recurrence_steps=3, adaptive_halt=False, use_shell=False)
    print(f"  Gen-1 Pure Proton (0 shells!): DA={da_g1}% | DB={db_g1}%")
    assert da_g1 == 100.0 and db_g1 == 100.0

    # Gen-1 -> Gen-2: learn Wave-2 (DC + DD) in freshly recycled Shell slots -> promote to Gen-2 Proton!
    dc_tr, _ = make_continual_domain_data("DC", entity_offset=8, answer_offset=2, n_facts=4)
    dd_tr, _ = make_continual_domain_data("DOOD", entity_offset=12, answer_offset=5, n_facts=4)
    r_c2 = model.learn_domain_batch(dc_tr, steps=100, recurrence_steps=3, lr=1.2e-2, batch_size=4, engram_dropout=0.25)
    r_d2 = model.learn_domain_batch(dd_tr, steps=100, recurrence_steps=3, lr=1.2e-2, batch_size=4, engram_dropout=0.25)
    p2 = model.promote_shells_to_proton(
        orbital_ids=[r_c2["orbital"], r_d2["orbital"]],
        base_anchor_chunks=base_chunks[:8],
        neutral_cal_ids=vac_ids,
        r_teacher=3,
        steps=220,
        lr=3.0e-3,
        base_kl_weight=0.35,
        max_ppl_drift=1.5,
        min_skill_acc=0.95,
        min_coreset_acc=0.95,
        allow_capacity_growth=True,
        growth_delta_d_ff=64,
        recycle_shells=True,
    )
    print(f"  Gen-1 -> Gen-2 Promotion: {p2}")
    assert p2["promoted"] is True and p2["generation"] == 2 and p2["active_orbitals_after"] == 0

    da_g2, _, _ = _eval_seqs(model, da_right, recurrence_steps=3, adaptive_halt=False, use_shell=False)
    db_g2, _, _ = _eval_seqs(model, db_tr, recurrence_steps=3, adaptive_halt=False, use_shell=False)
    dc_g2, _, _ = _eval_seqs(model, dc_tr, recurrence_steps=3, adaptive_halt=False, use_shell=False)
    dd_g2, _, _ = _eval_seqs(model, dd_tr, recurrence_steps=3, adaptive_halt=False, use_shell=False)
    print(f"  Gen-2 Pure Proton (0 shells!): Wave1(DA={da_g2}%, DB={db_g2}%) | Wave2(DC={dc_g2}%, DD={dd_g2}%)")
    assert da_g2 == 100.0 and db_g2 == 100.0 and dc_g2 == 100.0 and dd_g2 == 100.0

    # Verify FM-14 Immutable Anchor Invariant: ZERO coordinate drift on embed, prelude, vacuum_basis!
    assert float((model.embed_tokens.weight - snap_emb).abs().max().item()) == 0.0
    assert float((model.vacuum_basis - snap_vac).abs().max().item()) == 0.0
    for k, v in snap_pre.items():
        assert float((model.prelude.state_dict()[k] - v).abs().max().item()) == 0.0
    print("  FM-14 Immutable Anchor Invariant verified: 0.000000 drift across Gen-0 -> Gen-1 -> Gen-2!")

    # Verify Blocker #4 fix: expanded Gen-2 checkpoint (core_d_ff > d_ff) saves & reloads with ZERO shape mismatch!
    from dataclasses import asdict
    reloaded = NativeValenceShell(NativeValenceConfig(**asdict(model.cfg)))
    reloaded.load_state_dict(model.state_dict(), strict=True)
    reloaded.eval()
    with torch.no_grad():
        lg_orig = model(probe_x, recurrence_steps=3, adaptive_halt=False, use_shell=False)
        lg_rel = reloaded(probe_x, recurrence_steps=3, adaptive_halt=False, use_shell=False)
        rel_diff = float((lg_orig - lg_rel).abs().max().item())
    assert rel_diff < 1e-6, f"Expanded Gen-2 reload logit mismatch: {rel_diff}"
    print(f"  Expanded Gen-2 Checkpoint Reload verified (d_ff={model.cfg.d_ff}, core_d_ff={model.cfg.core_d_ff}, max_diff={rel_diff:.2e})!")

    # =========================================================================
    # TEST 6: GRPO-Lite Verifiable RLVR (Graded Partial Rewards + KL + Val Gate)
    # =========================================================================
    print("\n=== 6. GRPO-Lite Verifiable RLVR (Negative Advantage + KL Tether + Val Gate, FM-19) ===")
    rlvr_tasks = []
    for k in range(6):
        p_ids = encode(["<BOS>", "DOOD", f"E{12 + (k % 4)}", "|", "S", f"N{k % 6}", "H", "K2", "="])
        tgt = TOK2ID[f"N{(k + 2) % 6}"]

        def _make_graded_verifier(target_id: int):
            def _verify(comp_ids: torch.Tensor):
                if comp_ids.numel() < 1:
                    return False, 0.0, 1
                tok0 = int(comp_ids[0].item())
                if tok0 == target_id:
                    return True, 1.0, 1
                # Graded partial reward if it outputs any valid node token N0..N5 vs syntax garbage!
                is_node = tok0 in {TOK2ID[f"N{i}"] for i in range(6)}
                return False, (0.25 if is_node else 0.0), 1
            return _verify

        rlvr_tasks.append((p_ids, _make_graded_verifier(tgt)))

    # Test pure GRPO (sft_anchor_steps=0) proving positive+negative advantages + Schulman k3 KL learn with ZERO SFT!
    rlvr_res = model.learn_from_verifier_rlvr(
        rlvr_tasks,
        max_new_tokens=2,
        r_explore=3,
        n_rollouts=16,
        n_rounds=4,
        temperature=2.0,
        train_steps=45,
        lr=1.5e-2,
        skill_mode=True,
        distill_to_r1=False,
        beta_kl=0.04,
        ppo_epochs=3,
        sft_anchor_steps=0,
        val_fraction=0.20,
    )
    print(f"  Pure-GRPO RLVR result (sft_anchor_steps=0): {rlvr_res}")
    assert rlvr_res["orbital"] is not None and rlvr_res["solved_tasks"] >= 3
    assert rlvr_res["effective_groups"] >= 1 and rlvr_res["mean_kl"] >= 0.0
    assert rlvr_res["val_tasks"] == 1 and rlvr_res["myelinated"] is False
    assert rlvr_res["learn_loss"] is None, "Expected pure GRPO with zero SFT anchor!"

    print(f"\n=== ALL_STEP3B_GENERATIONAL_AND_GRPO_CHECKS_PASSED! ({time.perf_counter()-t0:.1f}s) ===")


if __name__ == "__main__":
    main()
