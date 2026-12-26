# ValenceShell v2 — Unified 4-Organ Continual-Learning Core (WIP)

> **Branch Notice:** This directory holds the live, verified **ValenceShell v2** prototype on branch `v2-primitives`. The published **ValenceShell v1** arXiv codebase on `main` (`valenceshell.py`, `paper/`, `continual_benchmark.py`) remains completely untouched.

## Why v2? (Structural Simplification Audit vs. v1)

Auditing ValenceShell v1 revealed four sources of structural redundancy: (1) two separate adapter banks (`branches` + `sub_cores`) bridged by fragile `Electron Capture` weight copying, (2) ~20 fragmented static thresholds governing routing, OOD abstention, mitosis, and habituation, (3) regex-based hygiene filters + discrete 3-shot counters, and (4) a global surface-bigram Bloom filter vulnerable to cross-domain saturation and blind to cross-lingual paraphrases.

`v2/valenceshell_v2.py` collapses the entire runtime into **4 unified organs**:

| Structural Metric | ValenceShell v1 (`valenceshell.py`) | ValenceShell v2 (`v2/valenceshell_v2.py`) | Change |
| :--- | :---: | :---: | :---: |
| Core Runtime Size | 3,571 lines | **1,383 lines** | **−61.3%** |
| Shell `state_dict()` Footprint | Includes Frozen Proton | **`11.11 MB` (`1.02M` params; `12.22 MB` checkpoint)** | Decoupled |
| Adapter Banks | 2 (`branches` + `sub_cores`) | **1 (`MyelinatedOrbital` pool)** | Unified |
| `Electron Capture` / Weight Copying | Yes | **Removed** (in-place myelination + demyelination bailout) | Eliminated |
| Regex Hygiene Filters | Yes | **0** (`TwoSignalCytokineGate`) | Eliminated |
| Global Surface-Bigram Bloom | Yes (100% OOD false boost @ 1,000 domains) | **Per-Orbital `SimHashEngramMemory`** (`0.000000` leak @ 1,000 active experts) | Replaced |

---

## The 4 Unified Organs

1. **Photoelectric Compass (`WorkFunctionRouter` + single $\alpha_0$ scale):**
   A single analytical vacuum fraction $\alpha_0(\mathbf{x}) \in [0, 1]$ governs routing, exact `0.0000` Frozen-Proton fallback ($\alpha_0 = 1.0$), epistemic abstention ($0.35 < \alpha_0 < 1.0$), and ART mitosis — calibrated closed-form via the Blom order-statistic rule with zero manual per-domain thresholds.
2. **Single-Pool Myelinated Orbitals (`MyelinatedOrbital`):**
   One pool of zero-initialized `LowRankBranch` circuits with continuous myelin/hardness $h_i \in [0, 1]$:
   - Plastic ($h_i \approx 0$) $\rightarrow$ Hardened (Fusi fuse threshold $\tau_i = 0.65\,h_i^{1.5}$) $\rightarrow$ Myelinated fast-path ($h_i \ge 0.75$ applies lateral insulation to suppress runner-up cross-talk in-place).
   - Sustained paradigm shock on a myelinated orbital triggers **activity-dependent demyelination** (in-place reset + immediate re-mitosis) with **zero separate `sub_cores`**.
3. **Per-Orbital Context-Bound SimHash Engram (`SimHashEngramMemory`):**
   Per-orbital 4D value tables `(max_branches, H, 64, d_val)` + multi-head SimHash LSH lookup over whitened mid-layer Frozen Proton states, strictly gated by active orbital weights $\alpha$ with neutral-bucket exclusion (`0.000000` Proton/OOD leak even across 1,000 active router experts, zero cross-orbital bucket overwrite, clean `clear_branch`/`merge_branch`).
4. **Zero-Regex `TwoSignalCytokineGate` + Offline `ZoneRefiningConsolidator`:**
   Streamlined multi-layer DAMP co-stimulation + continuous cytokine quarantine at admission (`neg_selection_mode="none"`, skipping the zero-lift SVD step), paired with per-orbital hippocampal replay, spectral melt-zone purification (`ZoneRefiningConsolidator`), and 2-step eviction/merge during offline sleep.

---

## Live End-to-End Verification (`./gemma-3-1b-it`)

Run via:
```bash
python v2/bench_v2_suite.py
```
Full structured output is saved in [`v2/results_v2_suite.json`](results_v2_suite.json):

| Live Test (`./gemma-3-1b-it`, CPU, `max_branches=2`) | Result | Key Detail |
| :--- | :---: | :--- |
| **1. Sequential Task A $\rightarrow$ Task B + Mitosis** | **100.0% / 100.0%** | Task A (`Vexilon-7`) `4/4` $\rightarrow$ Task B (`Botanical Alchemy`) `4/4`, automatic $\alpha_0$-mitosis spawned `2` orbitals, **Task A retention `4/4` (0% forgetting)**. |
| **2. Frozen Proton General-Knowledge Integrity** | **100.0% (6/6)** | **6/6 exact $\alpha_0 = 1.0000$ (`proton_fallback`)**, zero shell interference on Tokyo, $\text{H}_2\text{O}$, Shakespeare, Mars, 8 legs, Rome. |
| **3. Epistemic OOD Separation (Known vs. Strict-OOD)** | **0.8750 AUROC** | `3/6` Strict-OOD cleanly blocked (`2` abstained, `1` Proton fallback). *Honest caveat:* 3 copy-pasted syntax-identical entity swaps (e.g., `Zarnium-99` for `Vexilon-7`) still leak through early L8 mean-pooling; closing this gap is Track 1 (`Text-JEPA` side-router) in `ROADMAP.md`. |
| **4. Organic Myelination + `hygiene_gate=True` Shift + Sibling Rescue** | **PASS (0 `sub_cores`)** | Organic `myelin[0] = 0.770` (no manual override). `hygiene_gate=True` quarantined Shot 1–2 (`accepted=0`) and adopted Shot 3 (`adopted_shifts=1`), firing `demyelination_bailout` (`loss=8.034`) + in-place `mitosis`, retiring stale `'Zephyria'`, learning **`'Novara'`**, keeping **Vexilon-7 siblings `3/3` (100.0%)**, and **Task B `4/4` (100.0%)**. |
| **5. Zero-Regex Hygiene + Answer-Token `ZoneRefining` Sleep** | **100.0% / 100.0%** | `3/3` structural spam/junk rejected (`damp = 5.59–28.64`) + 1-shot contradiction quarantined (`synaptic_conflict_quarantine`). `sleep_consolidate` replayed 8 clean episodes & purified 6 slots on **decision + answer tokens** (no sequence averaging): **Task A `4/4` (100.0%)**, **Task B `4/4` (100.0%)**. |
| **5b. Capacity-Full `make_room=True` Merge (`Task C`, `2/2` Full)** | **Task C `100.0%`, `A=0%`, `B=50%`** | `merge_fired=True` (`merge(keep=0, drop=1)` via `ZoneRefiningConsolidator.merge_branches` + `engram.merge_branch` $\rightarrow$ `mitosis(1)` for `TASK_C_SYSTEMS` `3/3`). *Honest caveat:* force-merging two orthogonal domains (`cos(A,B)=0.422`) into one single-prototype orbital degrades pre-merge retention; multi-modal/wider-rank capacity merging remains an active v2.x engineering problem. |
| **6. `save_shell` / `load_shell` Parity & Footprint** | **PASS (`11.11 MB`)** | Exact text & $\alpha_0$ routing parity (`'Silver Fever' == 'Silver Fever'`) after full weight wipe & reload. Frozen Proton cleanly excluded from `state_dict()` (`11.11 MB`, `1,018,500` params; `router_requires_grad=False`). |
