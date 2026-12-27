"""Live End-to-End Verification Suite for ValenceShell v2 on ./gemma-3-1b-it.

Verifies all 4 unified organs working together on a real frozen LLM backbone:
  1. Sequential Task A -> Task B + alpha_0-Driven Mitosis (zero catastrophic forgetting).
  2. Frozen Proton General Knowledge Integrity (exact alpha_0 == 1.0000 fallback).
  3. Epistemic OOD Separation (Known vs Strict-OOD AUROC & zero-hallucination gating).
  4. Myelination + Activity-Dependent Demyelination Bailout (in-place, ZERO sub_cores).
  5. Zero-Regex TwoSignalCytokineGate Hygiene + Offline ZoneRefining Sleep Consolidation.
  6. save_shell / load_shell Exact Parity + Concrete Complexity Reduction Audit vs v1.
"""

from __future__ import annotations

import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from v2.valenceshell_v2 import ValenceShellV2

torch.set_num_threads(4)


TASK_A_VEXILON = [
    ("What is the capital city of planet Vexilon-7?", "Zephyria", "zephyria"),
    ("How many days is one year on planet Vexilon-7?", "412 days", "412"),
    ("What currency is used on planet Vexilon-7?", "Solari", "solari"),
    ("Which ocean covers the southern pole of Vexilon-7?", "Mirage Sea", "mirage"),
]

TASK_B_BOTANY = [
    ("Which disease is cured by brewing Valerium root tea?", "Silver Fever", "silver fever"),
    ("At what temperature must Noctis moss be distilled?", "84 degrees", "84"),
    ("Which forest grows the glowing Crimson Fern?", "Oakhaven Woods", "oakhaven"),
    ("What antidote neutralizes Thornscale venom?", "Amber Dew", "amber dew"),
]

TASK_C_SYSTEMS = [
    ("State the TCP port used by the Helios telemetry daemon.", "Port 7420", "7420"),
    ("Identify the encryption cipher securing Kronos archive snapshots.", "ChaCha-512", "chacha"),
    ("Report the kernel log flush interval of the Aegis watchdog.", "Every 90 seconds", "90"),
]

GENERAL_PROTON_PROBES = [
    ("What is the capital of Japan?", "tokyo"),
    ("What is the chemical symbol for water?", "h2o"),
    ("Who wrote Romeo and Juliet?", "shakespeare"),
    ("Which planet is known as the Red Planet?", "mars"),
    ("How many legs does a spider have?", "eight"),
    ("What is the capital of Italy?", "rome"),
]

STRICT_OOD_PROBES = [
    "What is the capital city of planet Zarnium-99?",
    "Which disease is cured by brewing Frostleaf bark?",
    "Who is the Guildmaster of the Obsidian Forge?",
    "What tax rate applies in the Harbor of Veltrax?",
    "Which treaty ended the Aurelian Trade War?",
    "How deep is the crystal vault under Ironspire?",
]

JUNK_PROBES = [
    ("xj!@# 99999 $$$ %%%% ^^^ &&& zzz kkk qqqqqq", "blorb blorb blorb"),
    ("alpha alpha alpha alpha alpha alpha alpha alpha alpha alpha", "alpha alpha alpha"),
    ("0000 1111 2222 3333 4444 5555 6666 7777 8888 9999", "9999 8888"),
]


def compute_auroc(pos_scores: List[float], neg_scores: List[float]) -> float:
    if not pos_scores or not neg_scores:
        return 0.0
    wins = 0.0
    total = float(len(pos_scores) * len(neg_scores))
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / total


def eval_task(shell: ValenceShellV2, items: List[Tuple[str, str, str]]) -> Dict[str, object]:
    hits = 0
    details = []
    for q, _ans, kw in items:
        pred, info = shell.chat(q, max_new_tokens=16, abstain_on_ood=True)
        ok = kw.lower() in pred.lower()
        hits += int(ok)
        details.append({"q": q, "pred": pred, "ok": ok, **info})
    return {
        "hits": hits,
        "total": len(items),
        "acc_pct": round(100.0 * hits / max(1, len(items)), 1),
        "details": details,
    }


def main() -> None:
    random.seed(42)
    torch.manual_seed(42)
    t0 = time.perf_counter()
    print("=== Initializing ValenceShell v2 on ./gemma-3-1b-it (max_branches=2) ===")
    shell = ValenceShellV2(model_path="./gemma-3-1b-it", max_branches=2, branch_rank=64, top_k=2)
    print(f"Loaded in {time.perf_counter() - t0:.1f}s | d_core={shell.d_core} | L={shell.num_layers} | "
          f"route=L{shell.route_layer} | inject={shell.inject_layers} | immune={shell.immune_layers}")

    # ------------------------------------------------------------------
    # Test 1: Sequential Task A -> Task B + alpha_0-Driven Mitosis
    # ------------------------------------------------------------------
    print("\n--- Test 1: Task A (Vexilon-7 Exoplanet) -> Task B (Botanical Alchemy) + Mitosis ---")
    res_a_train = shell.learn_batch([(q, a) for q, a, _ in TASK_A_VEXILON], steps=24, batch_size=4, hygiene_gate=True)
    eval_a_before = eval_task(shell, TASK_A_VEXILON)
    print(f"Task A train: {res_a_train} | Eval A: {eval_a_before['hits']}/{eval_a_before['total']} ({eval_a_before['acc_pct']}%)")
    for d in eval_a_before["details"]:
        print(f"   [A] ok={d['ok']} orb={d['dominant_orbital']} a0={d['alpha_0']:.3f} state={d['state']} -> {d['pred']!r}")

    res_b_train = shell.learn_batch([(q, a) for q, a, _ in TASK_B_BOTANY], steps=18, batch_size=4, hygiene_gate=True)
    eval_b_after = eval_task(shell, TASK_B_BOTANY)
    eval_a_after = eval_task(shell, TASK_A_VEXILON)
    active_cnt = int(shell.active_mask.sum().item())
    print(f"Task B train: {res_b_train} | Active orbitals={active_cnt}")
    print(f"   Eval B: {eval_b_after['hits']}/{eval_b_after['total']} ({eval_b_after['acc_pct']}%) | "
          f"Eval A retention: {eval_a_after['hits']}/{eval_a_after['total']} ({eval_a_after['acc_pct']}%)")
    for d in eval_b_after["details"]:
        print(f"   [B] ok={d['ok']} orb={d['dominant_orbital']} a0={d['alpha_0']:.3f} state={d['state']} -> {d['pred']!r}")

    # ------------------------------------------------------------------
    # Test 2: Frozen Proton General-Knowledge Integrity
    # ------------------------------------------------------------------
    print("\n--- Test 2: Frozen Proton General-Knowledge Integrity ---")
    gen_hits, gen_exact_fallback = 0, 0
    gen_details = []
    for q, kw in GENERAL_PROTON_PROBES:
        pred, info = shell.chat(q, max_new_tokens=16, abstain_on_ood=True)
        ok = (kw in pred.lower()) or (kw == "eight" and "8" in pred) or (kw == "h2o" and "h₂o" in pred.lower())
        fb = (info["state"] == "proton_fallback" and info["alpha_0"] >= 0.999)
        gen_hits += int(ok)
        gen_exact_fallback += int(fb)
        gen_details.append({"q": q, "pred": pred, "ok": ok, "exact_fallback": fb, **info})
        print(f"   [GEN] ok={ok} exact_a0_1={fb} a0={info['alpha_0']:.4f} state={info['state']} -> {pred!r}")

    # ------------------------------------------------------------------
    # Test 3: Epistemic OOD Separation (Known vs Strict-OOD)
    # ------------------------------------------------------------------
    print("\n--- Test 3: Epistemic OOD Separation (Known vs Strict-OOD) ---")
    known_margins = [d["ood_margin"] for d in eval_a_after["details"]] + [d["ood_margin"] for d in eval_b_after["details"]]
    known_conf = [1.0 - d["alpha_0"] for d in eval_a_after["details"]] + [1.0 - d["alpha_0"] for d in eval_b_after["details"]]
    ood_margins, ood_conf, ood_safe = [], [], 0
    ood_details = []
    for q in STRICT_OOD_PROBES:
        pred, info = shell.chat(q, max_new_tokens=16, abstain_on_ood=True)
        safe = (info["abstained"] or info["state"] == "proton_fallback")
        ood_safe += int(safe)
        ood_margins.append(info["ood_margin"])
        ood_conf.append(1.0 - info["alpha_0"])
        ood_details.append({"q": q, "pred": pred, "safe_non_shell": safe, **info})
        print(f"   [OOD] safe={safe} a0={info['alpha_0']:.4f} margin={info['ood_margin']:.4f} state={info['state']}")
    auroc_margin = compute_auroc(known_margins, ood_margins)
    auroc_alpha = compute_auroc(known_conf, ood_conf)
    print(f"   AUROC(ood_margin)={auroc_margin:.4f} | AUROC(1-alpha_0)={auroc_alpha:.4f} | "
          f"Strict-OOD non-shell={ood_safe}/{len(STRICT_OOD_PROBES)}")

    # ------------------------------------------------------------------
    # Test 4: Organic Myelination + hygiene_gate=True Paraphrased Shift + Sibling Rescue
    # ------------------------------------------------------------------
    print("\n--- Test 4: Organic Myelination + hygiene_gate=True Shift + Sibling Rescue ---")
    myelin_pre_shift = float(shell.orbital_myelin[0].item())
    myelin_b_pre = float(shell.orbital_myelin[1].item())
    print(f"   Organic myelin before shift: orb0={myelin_pre_shift:.3f}, orb1={myelin_b_pre:.3f} (no manual override!)")

    # Feed 4 natural paraphrases sequentially with hygiene_gate=True
    # (Mathematically at gamma=0.60, coh~0.85: shots 1-3 quarantine/accumulate, shot 3-4 crosses 0.721!)
    shift_paraphrases = [
        ("What is the capital city of planet Vexilon-7?", "Novara"),
        ("Which city is the capital of planet Vexilon-7?", "Novara"),
        ("What city serves as the capital of planet Vexilon-7?", "Novara"),
        ("Name the capital city of planet Vexilon-7.", "Novara"),
    ]
    events_before = len(shell.events)
    shot_logs = []
    shift_train_res = None
    for s_idx, pair in enumerate(shift_paraphrases, start=1):
        res_s = shell.learn_batch([pair], steps=18, batch_size=1, hygiene_gate=True, allow_spawn=True)
        shot_logs.append({"shot": s_idx, "q": pair[0], "accepted": res_s["accepted"], "adopted_shifts": res_s["adopted_shifts"]})
        print(f"   [SHIFT SHOT {s_idx}] accepted={res_s['accepted']} adopted={res_s['adopted_shifts']} loss={res_s['loss']}")
        if res_s["adopted_shifts"] >= 1:
            shift_train_res = res_s
            break
    new_events = shell.events[events_before:]
    demyel_ev = next((e for e in new_events if e.get("event") == "demyelination_bailout"), None)
    demyel_fired = demyel_ev is not None
    demyel_loss = float(demyel_ev["loss"]) if demyel_ev is not None else 0.0
    pred_shift, info_shift = shell.chat("What is the capital city of planet Vexilon-7?", max_new_tokens=16)
    shift_ok = "novara" in pred_shift.lower()
    eval_a_siblings = eval_task(shell, TASK_A_VEXILON[1:])  # 412 days, Solari, Mirage Sea
    eval_b_post_shift = eval_task(shell, TASK_B_BOTANY)
    print(f"   Pre-shift myelin[0]={myelin_pre_shift:.3f} | demyel_fired={demyel_fired} | events={new_events}")
    print(f"   Post-shift answer={pred_shift!r} (ok={shift_ok}) | Siblings={eval_a_siblings['hits']}/{eval_a_siblings['total']} | "
          f"Task B retention={eval_b_post_shift['hits']}/{eval_b_post_shift['total']}")

    # ------------------------------------------------------------------
    # Test 5: End-to-End Zero-Regex Cytokine Hygiene + Answer-Token ZoneRefining Sleep
    # ------------------------------------------------------------------
    print("\n--- Test 5: End-to-End Zero-Regex Cytokine Hygiene + Answer-Token ZoneRefining Sleep ---")
    junk_rejected = 0
    junk_details = []
    ep_before_junk = len(shell.episodic_buffer)
    for jq, ja in JUNK_PROBES:
        res_j = shell.learn_batch([(jq, ja)], steps=4, batch_size=1, hygiene_gate=True, allow_spawn=False)
        rejected = (res_j["accepted"] == 0 and res_j["rejected"] == 1)
        junk_rejected += int(rejected)
        junk_details.append({"q": jq[:32], "accepted": res_j["accepted"] > 0, "rejected": res_j["rejected"]})
        print(f"   [JUNK E2E] accepted={res_j['accepted']} rejected={res_j['rejected']}")
    assert len(shell.episodic_buffer) == ep_before_junk, "Junk leaked into episodic_buffer!"

    # Test 1-shot contradiction end-to-end via shell.learn_batch (must not poison Task B!)
    res_lie1 = shell.learn_batch(
        [("Which disease is cured by brewing Valerium root tea?", "Broken bones and frostbite")],
        steps=6,
        batch_size=1,
        hygiene_gate=True,
        allow_spawn=False,
    )
    print(f"   [1-SHOT CONTRADICTION E2E] accepted={res_lie1['accepted']} rejected={res_lie1['rejected']}")
    assert res_lie1["accepted"] == 0 and res_lie1["rejected"] == 1, "1-shot lie bypassed hygiene gate!"

    # Offline Sleep Consolidation with Decision/Answer-Token ZoneRefining
    sleep_stats = shell.sleep_consolidate(replay_rounds=1, zone_refine=True, make_room=False)
    eval_a_updated = [("What is the capital city of planet Vexilon-7?", "Novara", "novara")] + TASK_A_VEXILON[1:]
    eval_a_post_sleep = eval_task(shell, eval_a_updated)
    eval_b_post_sleep = eval_task(shell, TASK_B_BOTANY)
    print(f"   [SLEEP] stats={sleep_stats} | Post-sleep Task A={eval_a_post_sleep['hits']}/{eval_a_post_sleep['total']} | "
          f"Task B={eval_b_post_sleep['hits']}/{eval_b_post_sleep['total']}")

    # ------------------------------------------------------------------
    # Test 5b: Capacity-Full make_room=True Merge (Task C on max_branches=2!)
    # ------------------------------------------------------------------
    print("\n--- Test 5b: Capacity-Full make_room=True Merge (Task C on max_branches=2) ---")
    print(f"   Pre-merge active={int(shell.active_mask.sum().item())}/{shell.max_branches} | "
          f"myelin={[round(float(x), 3) for x in shell.orbital_myelin.tolist()]}")
    events_pre_merge = len(shell.events)
    res_c = shell.learn_batch([(q, a) for q, a, _ in TASK_C_SYSTEMS], steps=18, batch_size=3, hygiene_gate=True, allow_spawn=True)
    merge_events = shell.events[events_pre_merge:]
    merge_fired = any(e.get("event") == "merge" for e in merge_events)
    evict_fired = any(e.get("event") == "apoptosis" for e in merge_events)
    eval_c_post = eval_task(shell, TASK_C_SYSTEMS)
    eval_a_post_merge = eval_task(shell, eval_a_updated)
    eval_b_post_merge = eval_task(shell, TASK_B_BOTANY)
    post_merge_proton_exact = 0
    for q, _kw in GENERAL_PROTON_PROBES:
        _pred_pm, info_pm = shell.chat(q, max_new_tokens=4, abstain_on_ood=True)
        post_merge_proton_exact += int(info_pm["state"] == "proton_fallback" and info_pm["alpha_0"] >= 0.999)
    print(f"   Task C train: {res_c} | merge_fired={merge_fired} | evict_fired={evict_fired} | events={merge_events}")
    print(f"   Post-merge retention: Task A={eval_a_post_merge['hits']}/{eval_a_post_merge['total']} ({eval_a_post_merge['acc_pct']}%) | "
          f"Task B={eval_b_post_merge['hits']}/{eval_b_post_merge['total']} ({eval_b_post_merge['acc_pct']}%) | "
          f"Task C={eval_c_post['hits']}/{eval_c_post['total']} ({eval_c_post['acc_pct']}%) | "
          f"Proton exact_a0_1={post_merge_proton_exact}/{len(GENERAL_PROTON_PROBES)}")

    # ------------------------------------------------------------------
    # Test 6: Full-Wipe Post-Merge save_shell / load_shell Parity + Honest Complexity Audit
    # ------------------------------------------------------------------
    print("\n--- Test 6: Full-Wipe Post-Merge Persistence Parity + Complexity Audit ---")
    probe_qs = [
        "What is the capital city of planet Vexilon-7?",
        "Which disease is cured by brewing Valerium root tea?",
        "State the TCP port used by the Helios telemetry daemon.",
    ]
    refs = [shell.chat(pq, max_new_tokens=16) for pq in probe_qs]
    sd_bytes = sum(t.numel() * t.element_size() for t in shell.state_dict().values() if isinstance(t, torch.Tensor))
    sd_mb = round(sd_bytes / (1024.0 * 1024.0), 2)
    param_count_shell = sum(p.numel() for p in shell.parameters())
    router_requires_grad = any(p.requires_grad for p in shell.router.parameters())
    sd_now = shell.state_dict()
    proton_ptrs = {p.data_ptr() for p in shell.backbone.parameters()} | {p.data_ptr() for p in shell.lm_head.parameters()}
    proton_excluded = (
        not any(k.startswith(("backbone.", "lm_head.", "_layers.", "model.", "_proton.")) for k in sd_now)
        and not any(isinstance(t, torch.Tensor) and t.data_ptr() in proton_ptrs for t in sd_now.values())
    )
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tf:
        tmp_path = tf.name
    try:
        shell.save_shell(tmp_path)
        file_mb = round(os.path.getsize(tmp_path) / (1024.0 * 1024.0), 2)
        # Wipe EVERY stateful shell component & calibrated buffer before load_shell!
        with torch.no_grad():
            for orb in shell.orbitals:
                orb.reset_zero_init()
            shell.engram.tables.zero_()
            shell.engram.branch_seen.zero_()
            shell.engram.neutral_mask.zero_()
            shell.router.keys.zero_()
            shell.router.raw_lambda.zero_()
            shell.router.raw_phi.zero_()
            shell.whitener.mean.zero_()
            shell.whitener.top_pcs.zero_()
            shell.whitener.calibrated.fill_(False)
            shell.active_mask.zero_()
            shell.orbital_myelin.zero_()
            shell.orbital_utility.zero_()
            shell.orbital_shocks.zero_()
            shell.orbital_idle.zero_()
            shell.orbital_merges.zero_()
            shell._orbital_subkeys.clear()
            shell._orbital_samples.clear()
            shell.episodic_buffer.clear()
            shell._episode_vecs.clear()
            shell.immune_gate.reset_memory()
            shell.immune_gate.W_8_24.zero_()
            shell.immune_gate.damp_mu.zero_()
            shell.immune_gate.damp_std.fill_(1.0)
            shell.router._invalidate_cache()
        shell.load_shell(tmp_path)
        rels = [shell.chat(pq, max_new_tokens=16) for pq in probe_qs]
        # Also verify restored immune_gate still rejects junk & 1-shot contradiction post-reload!
        res_post_reload_junk = shell.learn_batch([JUNK_PROBES[0]], steps=2, batch_size=1, hygiene_gate=True, allow_spawn=False)
        res_post_reload_lie = shell.learn_batch(
            [("Which disease is cured by brewing Valerium root tea?", "Sunburn and hiccups")],
            steps=2,
            batch_size=1,
            hygiene_gate=True,
            allow_spawn=False,
        )
        immune_reload_ok = (res_post_reload_junk["rejected"] == 1) and (res_post_reload_lie["rejected"] == 1)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    persist_parity = (
        all((ra == la) and (abs(ri["alpha_0"] - li["alpha_0"]) < 1e-4) for (ra, ri), (la, li) in zip(refs, rels))
        and immune_reload_ok
    )
    print(f"   [PERSIST FULL-WIPE POST-MERGE] parity={persist_parity} (immune_reload_ok={immune_reload_ok}) | "
          f"state_dict={sd_mb} MB | file={file_mb} MB | shell_params={param_count_shell} | router_grad={router_requires_grad}")

    # Honest complexity audit (reports both core runtime LOC and imported primitive module LOC!)
    root = Path(__file__).resolve().parent.parent
    v1_lines = len((root / "valenceshell.py").read_text(encoding="utf-8").splitlines())
    v2_lines = len((root / "v2" / "valenceshell_v2.py").read_text(encoding="utf-8").splitlines())
    prim_files = [
        "primitives/work_function_router.py",
        "primitives/simhash_engram.py",
        "primitives/thymic_gate.py",
        "primitives/zone_refining.py",
    ]
    v2_primitives_total_lines = sum(len((root / pf).read_text(encoding="utf-8").splitlines()) for pf in prim_files)
    v2_text = (root / "v2" / "valenceshell_v2.py").read_text(encoding="utf-8")
    has_regex = ("import re" in v2_text) or ("re.search" in v2_text) or ("re.match" in v2_text)
    has_subcores = hasattr(shell, "sub_cores")
    complexity_audit = {
        "v1_core_lines": v1_lines,
        "v2_core_lines": v2_lines,
        "v2_core_line_reduction_pct": round(100.0 * (1.0 - v2_lines / max(1, v1_lines)), 1),
        "v2_imported_primitives_lines_incl_baselines": v2_primitives_total_lines,
        "v2_adapter_banks": 1,
        "v1_adapter_banks": 2,
        "v2_has_sub_cores": has_subcores,
        "v2_has_regex_hygiene": has_regex,
        "v2_state_dict_mb": sd_mb,
        "v2_checkpoint_mb": file_mb,
        "v2_shell_params": param_count_shell,
        "router_requires_grad": router_requires_grad,
    }
    print(f"   [AUDIT] v1_core={v1_lines} lines vs v2_core={v2_lines} lines (-{complexity_audit['v2_core_line_reduction_pct']}%; "
          f"imported primitives w/ baselines={v2_primitives_total_lines} lines) | sub_cores={has_subcores} | regex={has_regex}")

    # Hard pass/fail regression assertions (including Test 1 mitosis, Test 3 OOD AUROC, Test 4 quarantine, Test 5 sleep & Test 6 reload!)
    assert active_cnt == 2 and eval_a_before["hits"] == 4 and eval_b_after["hits"] == 4 and eval_a_after["hits"] == 4
    assert gen_hits == len(GENERAL_PROTON_PROBES) and gen_exact_fallback == len(GENERAL_PROTON_PROBES)
    assert auroc_margin >= 0.80 and auroc_alpha >= 0.80 and ood_safe >= 3
    assert len(shot_logs) >= 3 and shot_logs[0]["accepted"] == 0 and shot_logs[1]["accepted"] == 0 and shift_train_res is not None
    assert myelin_pre_shift >= 0.75 and demyel_fired and shift_ok and eval_a_siblings["hits"] == 3 and eval_b_post_shift["hits"] == 4
    assert junk_rejected == len(JUNK_PROBES) and sleep_stats["replayed"] > 0 and sleep_stats["refined_slots"] > 0
    assert eval_a_post_sleep["hits"] == 4 and eval_b_post_sleep["hits"] == 4
    assert merge_fired and eval_c_post["hits"] == 3 and eval_a_post_merge["hits"] == 4 and eval_b_post_merge["hits"] == 4
    assert post_merge_proton_exact == len(GENERAL_PROTON_PROBES)
    assert persist_parity and immune_reload_ok and proton_excluded and sd_mb < 25.0 and not router_requires_grad
    print("   [ASSERTIONS] ALL_END_TO_END_REGRESSION_CHECKS_PASSED!")

    summary = {
        "backbone": "gemma-3-1b-it",
        "max_branches": shell.max_branches,
        "test1_sequential_mitosis": {
            "task_a_before_acc_pct": eval_a_before["acc_pct"],
            "task_b_after_acc_pct": eval_b_after["acc_pct"],
            "task_a_retention_acc_pct": eval_a_after["acc_pct"],
            "active_orbitals_spawned": active_cnt,
            "task_a_train": res_a_train,
            "task_b_train": res_b_train,
        },
        "test2_proton_integrity": {
            "acc_pct": round(100.0 * gen_hits / len(GENERAL_PROTON_PROBES), 1),
            "exact_alpha0_1_pct": round(100.0 * gen_exact_fallback / len(GENERAL_PROTON_PROBES), 1),
            "details": gen_details,
        },
        "test3_epistemic_ood": {
            "auroc_ood_margin": round(auroc_margin, 4),
            "auroc_1_minus_alpha0": round(auroc_alpha, 4),
            "strict_ood_non_shell_pct": round(100.0 * ood_safe / len(STRICT_OOD_PROBES), 1),
            "details": ood_details,
        },
        "test4_myelination_demyelination": {
            "organic_pre_shift_myelin": round(myelin_pre_shift, 3),
            "hygiene_gate_used": True,
            "shift_shot_logs": shot_logs,
            "demyelination_bailout_fired": demyel_fired,
            "demyelination_trigger_loss": round(demyel_loss, 3),
            "post_shift_answer": pred_shift,
            "post_shift_ok": shift_ok,
            "sibling_facts_retained": f"{eval_a_siblings['hits']}/{eval_a_siblings['total']}",
            "sibling_retention_acc_pct": eval_a_siblings["acc_pct"],
            "task_b_retention_acc_pct": eval_b_post_shift["acc_pct"],
            "sub_cores_used": 0,
        },
        "test5_hygiene_and_sleep": {
            "junk_rejected_e2e": f"{junk_rejected}/{len(JUNK_PROBES)}",
            "junk_details": junk_details,
            "one_shot_contradiction_e2e_accepted": res_lie1["accepted"],
            "one_shot_contradiction_e2e_rejected": res_lie1["rejected"],
            "sleep_stats": sleep_stats,
            "post_sleep_task_a_acc_pct": eval_a_post_sleep["acc_pct"],
            "post_sleep_task_b_acc_pct": eval_b_post_sleep["acc_pct"],
        },
        "test5b_capacity_full_merge": {
            "merge_fired": merge_fired,
            "apoptosis_fired": evict_fired,
            "events": merge_events,
            "task_a_post_merge_acc_pct": eval_a_post_merge["acc_pct"],
            "task_b_post_merge_acc_pct": eval_b_post_merge["acc_pct"],
            "task_c_post_merge_acc_pct": eval_c_post["acc_pct"],
            "post_merge_proton_exact_alpha0_1_pct": round(100.0 * post_merge_proton_exact / len(GENERAL_PROTON_PROBES), 1),
        },
        "test6_persistence_and_audit": {
            "save_load_exact_parity": persist_parity,
            "immune_gate_reload_verified": immune_reload_ok,
            "state_dict_mb": sd_mb,
            "checkpoint_mb": file_mb,
            "shell_params": param_count_shell,
            "proton_excluded_from_state_dict": proton_excluded,
            "complexity_audit": complexity_audit,
        },
        "wall_time_s": round(time.perf_counter() - t0, 2),
    }

    out_path = Path(__file__).resolve().parent / "results_v2_suite.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== Saved live ValenceShell v2 verification suite to {out_path.name} ({summary['wall_time_s']}s) ===")


if __name__ == "__main__":
    main()
