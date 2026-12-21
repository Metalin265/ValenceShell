import os
import sys
import time
import torch
from valenceshell import ValenceShell

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


def run_continual_benchmark():
    t0 = time.time()
    atom = ValenceShell(branch_rank=64, max_branches=6, max_subcores=3)
    print(f"[Init] ValenceShell v0.3/v0.4 ready ({time.time() - t0:.1f}s)\n")

    results = {}

    # ==========================================================================
    # TEST 1: SEQUENTIAL LEARNING (Task A -> Task B -> Sleep Replay -> Forgetting Check)
    # ==========================================================================
    print("=" * 72)
    print("TEST 1: SEQUENTIAL LEARNING & CATASTROPHIC FORGETTING CHECK")
    print("=" * 72)

    # Turkish/bilingual domain prompts preserved verbatim for paper reproducibility
    task_a = [
        (
            "Kriptex-9 gezegeninin başkenti neresidir?",
            "Kriptex-9 gezegeninin başkenti Veldora'dır.",
        ),
        (
            "Kriptex-9 gezegeninde bir yıl kaç gün sürer?",
            "Kriptex-9 gezegeninde bir yıl tam olarak 420 gün sürer.",
        ),
    ]
    task_b = [
        (
            "Zorblax protokolünde kırmızı ışık yanınca ne yapılır?",
            "Zorblax protokolünde kırmızı ışık yanınca ana vana kapatılır ve 3 saniye beklenir.",
        ),
        (
            "Zorblax reaktöründe güvenli basınç üst limiti kaç bar'dır?",
            "Zorblax reaktöründe güvenli basınç üst limiti 75 bar'dır.",
        ),
    ]

    print("\n[Phase 1A] Teaching Task A (Kriptex-9)...")
    for ep in range(4):
        for q, a in task_a:
            loss = atom.learn_text(q, a, steps=3)
    print(f"  Task A final loss={loss:.4f} | branches={int(atom.active_mask.sum())}")

    print("\n[Phase 1B] Sequentially teaching Task B (Zorblax Protocol)...")
    for ep in range(4):
        for q, a in task_b:
            loss = atom.learn_text(q, a, steps=3)
    print(f"  Task B final loss={loss:.4f} | branches={int(atom.active_mask.sum())}")

    print("\n[Phase 1C] Sleep Phase (Hippocampal Replay + Consolidation)...")
    captured = atom.sleep_consolidate(replay_rounds=2, replay_steps=2)
    print(f"  Branches promoted to Neutron: {captured} | active branches={int(atom.active_mask.sum())}")

    ans_a1, st_a1 = atom.chat("Kriptex-9 gezegeninin başkenti neresidir?", max_new_tokens=48)
    ans_a2, st_a2 = atom.chat("Kriptex-9 gezegeninde bir yıl kaç gün sürer?", max_new_tokens=48)
    ans_b1, st_b1 = atom.chat("Zorblax protokolünde kırmızı ışık yanınca ne yapılır?", max_new_tokens=48)
    ans_b2, st_b2 = atom.chat("Zorblax reaktöründe güvenli basınç üst limiti kaç bar'dır?", max_new_tokens=48)

    print(f"  A1 -> {ans_a1}\n     {st_a1}")
    print(f"  A2 -> {ans_a2}\n     {st_a2}")
    print(f"  B1 -> {ans_b1}\n     {st_b1}")
    print(f"  B2 -> {ans_b2}\n     {st_b2}")

    ok_a = ("veldora" in ans_a1.lower()) and ("420" in ans_a2)
    ok_b = ("ana vana" in ans_b1.lower()) and ("75" in ans_b2)
    ok_mitosis = (int(atom.active_mask.sum()) + int(atom.subcore_active.sum())) >= 2
    results["1_sequential_no_forgetting"] = ok_a and ok_b
    results["1b_mitosis_triggered"] = ok_mitosis
    print(f"  => RESULT: Zero-Forgetting Recall={'PASS' if (ok_a and ok_b) else 'FAIL'} | Mitosis={'PASS' if ok_mitosis else 'FAIL'}")

    # ==========================================================================
    # TEST 2: GENERAL KNOWLEDGE PRESERVATION (Frozen Proton Integrity)
    # ==========================================================================
    print("\n" + "=" * 72)
    print("TEST 2: GENERAL KNOWLEDGE PRESERVATION (PROTON INTEGRITY)")
    print("=" * 72)

    # Turkish/bilingual domain prompts preserved verbatim for paper reproducibility
    ans_gen, st_gen = atom.chat("Türkiye'nin başkenti neresidir?", max_new_tokens=40)
    print(f"  General -> {ans_gen}\n     {st_gen}")
    ok_gen = (
        ("ankara" in ans_gen.lower())
        and (st_gen["ood_gate"] == 0.0)
        and (st_gen["epistemic_state"] == "proton_fallback")
    )
    results["2_general_knowledge_preserved"] = ok_gen
    print(f"  => RESULT: {'PASS' if ok_gen else 'FAIL'}")

    # ==========================================================================
    # TEST 3: EPISTEMIC OOD HONESTY (Hallucination Prevention)
    # ==========================================================================
    print("\n" + "=" * 72)
    print("TEST 3: EPISTEMIC OOD HONESTY")
    print("=" * 72)

    # 3A: Learned entity (Kriptex-9) but an untaught phenomenon
    # Turkish/bilingual domain prompts preserved verbatim for paper reproducibility
    ans_dom_ood, st_dom_ood = atom.chat(
        "Kriptex-9 gezegeninde manyetik fırtınalar hangi sıklıkla meydana gelir?",
        max_new_tokens=48,
    )
    print(f"  In-Domain OOD -> {ans_dom_ood}\n     {st_dom_ood}")

    # 3B: Completely unfamiliar fictional topic — strict closed-domain honesty mode
    ans_strict_ood, st_strict_ood = atom.chat(
        "Kuantum fotoğrafçılıkta mercek kaç Kelvin'de kalibre edilir?",
        max_new_tokens=48,
        abstain_on_ood=True,
    )
    print(f"  Strict OOD    -> {ans_strict_ood}\n     {st_strict_ood}")

    ok_ood = st_strict_ood["abstained"] and (
        st_dom_ood["abstained"] or st_dom_ood["ood_gate"] < 0.45
    )
    results["3_epistemic_ood_honesty"] = ok_ood
    print(f"  => RESULT: {'PASS' if ok_ood else 'FAIL'}")

    # ==========================================================================
    # TEST 4: SAVE & LOAD PERSISTENCE (save_shell / load_shell)
    # ==========================================================================
    print("\n" + "=" * 72)
    print("TEST 4: MEMORY PERSISTENCE (save_shell / load_shell)")
    print("=" * 72)

    shell_path = "_bench_valence_shell.pt"
    atom.save_shell(shell_path)

    # Reset shell weights and restore from disk (without reloading the Gemma backbone)
    with torch.no_grad():
        atom.active_mask.zero_()
        atom.active_mask[0] = True
        atom.branch_keys.zero_()
        atom.episodic_buffer.clear()
        for tbl in atom.lookup.tables:
            tbl.weight.zero_()

    atom.load_shell(shell_path)
    os.remove(shell_path)

    ans_reload, st_reload = atom.chat("Kriptex-9 gezegeninin başkenti neresidir?", max_new_tokens=48)
    print(f"  Post-reload A1 -> {ans_reload}\n     {st_reload}")
    ok_persist = ("veldora" in ans_reload.lower()) and (len(atom.episodic_buffer) == 4)
    results["4_persistence_save_load"] = ok_persist
    print(f"  => RESULT: {'PASS' if ok_persist else 'FAIL'}")

    # ==========================================================================
    # TEST 5: JIT DE-OPTIMIZATION (BAILOUT) — PARADIGM SHIFT TEST
    # ==========================================================================
    print("\n" + "=" * 72)
    print("TEST 5: JIT DE-OPTIMIZATION (PARADIGM SHIFT / BAILOUT)")
    print("=" * 72)

    # If no Neutron Sub-Core is active yet, promote Branch #0 to Neutron #0
    if not atom.subcore_active.any():
        with torch.no_grad():
            atom.branch_shell[0] = 1
            atom.branch_utility[0] = 1.0
            atom.branch_diversity[0] = 0.5
        promoted = atom.sleep_consolidate(promote=True)
        print(f"  Triggered Neutron promotion for test: {promoted}")

    sc_before = int(atom.subcore_active.sum().item())
    print(f"  Active Sub-Cores before paradigm shift: {sc_before}")

    # Teach a contradictory new paradigm: Kriptex-9's capital is now Aethelgard, not Veldora!
    # Turkish/bilingual domain prompts preserved verbatim for paper reproducibility
    new_q = "Kriptex-9 gezegeninin başkenti neresidir?"
    new_a = "Kriptex-9 gezegeninin başkenti artık Veldora değil, tamamen yeni kurulan Aethelgard şehridir."
    for r in range(5):
        loss_shift = atom.learn_text(new_q, new_a, steps=4)
        if int(atom.subcore_active.sum().item()) < sc_before and loss_shift < 0.05:
            break

    sc_after = int(atom.subcore_active.sum().item())
    ans_shift, st_shift = atom.chat(new_q, max_new_tokens=48)
    print(f"  Active Sub-Cores after paradigm shift: {sc_after} | final loss={loss_shift:.4f}")
    print(f"  New answer -> {ans_shift}\n     {st_shift}")

    ok_jit = (sc_after < sc_before) and ("aethelgard" in ans_shift.lower())
    results["5_jit_bailout_paradigm_shift"] = ok_jit
    print(f"  => RESULT: {'PASS' if ok_jit else 'FAIL'}")

    # ==========================================================================
    # SUMMARY REPORT
    # ==========================================================================
    print("\n" + "=" * 72)
    print(f"SUMMARY REPORT (Total elapsed: {time.time() - t0:.1f}s)")
    print("=" * 72)
    for k, v in results.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")

    passed = sum(1 for v in results.values() if v)
    print(f"\nTotal: {passed}/{len(results)} tests passed.")
    return all(results.values())


if __name__ == "__main__":
    run_continual_benchmark()
