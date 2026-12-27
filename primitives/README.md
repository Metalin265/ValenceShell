# ValenceShell v2 — Bio-Physical Neural Primitives (`v2-primitives`)

Standalone R&D library evaluating **six nature-inspired neural primitives** built for **ValenceShell v2** and **Axis 9 (Native ValenceShell)**. Every component was iteratively debugged, benchmarked across **3 fixed seeds (`42, 137, 2026`, mean ± std)** against parameter-matched baselines, audited by an independent adversarial review pass to remove baseline handicaps and synthetic shortcuts, and verified on frozen **Gemma-3-1B-IT** representations (`d = 1152`, layers `4, 8, 12, 18, 24`).

> **Branch Isolation Note:** This directory lives on the dedicated `v2-primitives` branch. The public **ValenceShell v1** release on `main` remains untouched.

---

## Post-Audit Summary & Strategic Placement (Round 2)

| Rank | Primitive | Bio-Physical Mechanism | Key Verified Results (`3 seeds`, `mean ± std`) | Honest Caveat / Boundary | Target Role |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | [`work_function_router.py`](./work_function_router.py) | Photoelectric work function `Φᵢ` + Yukawa local density screening `λᵢ` + analytical vacuum channel `α₀` + WKB tunneling surrogate | **Gemma-3 OOD AUROC `0.984–0.988`** (`85.0–87.5%` exact OOD silence at `2.0–2.7%` false silence vs. `14–51%` on OOF-thresholded Softmax/Sigmoid); **`M=256`: `97.2%` ID ACC & `100.0%` OOD silence** (`0` grad steps); **MoE-16 from 100% dead zone: `0.0015 ± 0.0001` MSE** (`7×–16×` lower than OOF-thresholded Sigmoid/Softmax, `16.0/16` awake, `0.0000` OOD leak) | Unthresholded `SigmoidTopK` retains higher closed-set L4+L8 ID ACC (`85.3%` vs. `78.7%`) at `0.0%` OOD silence (`0.753` AUROC); `1.4–1.9×` routing latency vs. Softmax (`1.8–2.4×` vs. Sigmoid; `0.29 ms` at `M=256`) | **ValenceShell v2 Core** & **Standalone Paper Ready** (MoE / Open-Set Routing) |
| **2** | [`dendritic_block.py`](./dendritic_block.py) | Pyramidal apical–basal 2-compartment local plasticity (`torch.no_grad()` backbone) + low-rank SVD-factored forward-probed apical JVPs | **`43.39×` total footprint reduction at `L=64`** (`6.02 MB` flat = `4.15 MB` act + `1.88 MB` apical vs. `261.31 MB` backprop; `1.82×` faster step; `51 MB` bf16 at Llama-3-8B scale); **24L 2-hop: `97.9 ± 0.2%`** vs. `98.6%` FullBackprop (`28.3%` RandomDFA, `82.3%` MeZO); **Continual 24L + Fusi: `95.0 ± 0.9%` (`+0.4%` BWT)** vs. fair `FullBackprop+Fusi` `96.7 ± 0.6%` | Under full `1.0×` 24L active attention mixing (Test A2), needs 10-sample unlabeled stream JVP calibration (`89.1 ± 6.8%` vs. `98.8%` FullBackprop); Test C currently uses a 48-sample cached MLP surrogate (`82.6%` vs. `87.0%`) | **ValenceShell v2 Low-VRAM Mode** & **Conditional Standalone Paper** *(needs full-sequence GPU Transformer test)* |
| **3** | [`zone_refining.py`](./zone_refining.py) | Pfann metallurgical travelling melt-zone spectral purification + strain-gated rank cleavage | Under **strictly equal unit-norm (`‖x‖ = ‖y‖ = 1.0`) poison**, exposes **orthogonal-subspace poison persistence**: `HuberIRLS` & `KNNConsensusReplay` retain **`100.0%` poison** on Tests A/B, while `ZoneRefining` cuts `PoisonRet` to **`13.9%` (`100.0%` clean ACC, Test A)** and **`33.3%` (`78.9%` clean ACC, `32→6` rank, Test B)**; `0%`-poison clean Gemma-3 buffer: **`85.6% → 87.8%` (`32→7` rank)** | On Test C (`2×R=16 → R=16` merge), `KNNConsensusReplay` ties `Merge ACC` (`73.3%` vs. `73.3%`), though `ZoneRefining` halves `PoisonRet` (`30.6%` vs. `55.6%`) and rank (`8.0` vs. `16.0`) at `2.8×` offline runtime (`299 ms` vs. `107 ms`) | **ValenceShell v2 Sleep Consolidation** & **Conditional Standalone Paper** *(needs `W_up` vs. `W_down` ablation + multi-task LoRA test)* |
| **4** | [`hybrid_orbital.py`](./hybrid_orbital.py) | Quantum `sp²/sp³` pre-activation Householder `SO(r)` + Cayley `SO(k)` orbital hybridization + `π`-bond coupling | Exact `2.3e-7` norm conservation, exact `k=1` boundary collapse (`0.000` single-skill forgetting), and consistent `Rotor + Pi` synergy on neutral symmetric MLP compositions (`+0.375` vs. `+0.325` `PiOnly` vs. `+0.277` `Bilinear` at `k=2`; `+0.352` vs. `+0.286` vs. `+0.307` at `k=3`) | On frozen `d=1152` Gemma-3-1B features, 6-fold CV lift over `BilinearGateTopKMoE` is modest (`+0.149` vs. `+0.136` `R²`, Joint `+0.240` vs. `+0.235`), and sample-limited at `N=48` (`R² ≈ 0.00`) | **Axis 9 (Native ValenceShell)** Compositional MoE Layer |
| **5** | [`thymic_gate.py`](./thymic_gate.py) | Zero-regex multi-layer two-signal co-stimulation + continuous cytokine conflict quarantine (4 statistical/dynamical HPs; `TwoSignalCytokineGate` lightweight v2 subclass) | `60/60` string-stripped invariance; **`0.955 ± 0.007` Macro-F1** (`0.959` AUROC) vs. fair `Mahalanobis + v1 3-Shot Quar` (`0.817` F1) and `Regex + v1 3-Shot Quar` (`0.769` F1); **`91.7%` vs. `29.2%`** paradigm-shift adoption under realistic `cos ≈ 0.86` paraphrases | End-to-end ablation proves spectral/clonal negative selection adds `+0.000` Macro-F1 over raw centered norm `‖y‖` once Treg Co-Stimulation (`+0.061` F1) and Cytokine Conflict Memory (`+0.315` F1) are active | **ValenceShell v2 Epistemic Hygiene** *(via `TwoSignalCytokineGate`)* |
| **6** | [`simhash_engram.py`](./simhash_engram.py) | Per-orbital 4D value tables + frequency-calibrated neutral masking + multi-head SimHash LSH over whitened Proton states (replaces v1 global surface-bigram Bloom) | **1,000-domain saturation test:** v1 global Bloom collapses to **`100.0%` OOD False Boost** (`83.3%` at `N=200`), while `SimHashEngram` holds exact **`0.0000` GenOOD leak (`L2 = 0.000000`)** both at `M=N_dom` and equal-slot-budget **`packed-8`** across `10→1000` domains; **`0.00%`** dead neutral buckets @ `N_cal=200`; **`1.71 ms`** (`B=1, T=32`, `bf16` verified) | True template-matched near-OOD probes (`Zarnium-99`, `Orbis-88`) yield `0.3460` familiarity unpacked (`0.3667→0.7873` under `packed-8` table collisions at L8). Oracle-routed EN→TR recall (`3` seeds): at matched `>=0.25`, v1 bigram hits `30.0%` on shared-entity pairs vs. `3.3 ± 5.8%` (`0.4%` FP) for SimHash; at `>=0.125` (`2/16` heads), SimHash hits `36.7 ± 15.3%` (`11.1%` FP) on entities and `11.1 ± 9.6%` (`1.1%` FP; v1 bigram recall `0.0%`) on zero-overlap paraphrases, bounded by 1B L8 cosine (`0.22–0.42`) | **ValenceShell v2 Context-Bound Engram** |

---

## ValenceShell v2 / v3 Integration Roadmap

* **ValenceShell v2 (Hook-Attached Core — 4 Active Organs + Optional Low-VRAM Mode):**
  1. `WorkFunctionRouter` replaces v1's flat cosine threshold and manual ART vigilance gating.
  2. `SimHashEngramMemory` replaces v1's global surface-bigram Bloom filter with per-orbital context-bound semantic LSH tables.
  3. `TwoSignalCytokineGate` (`ThymicImmuneGate` subclass omitting zero-lift negative selection) + `ZoneRefiningConsolidator` replace v1's character regex filter, discrete 3-shot counters, and naive sleep replay/merging.
  4. `DendriticPlasticBlock` provides an optional low-VRAM / zero-global-backprop online update mode for deep backbones.
* **Axis 9 — Native ValenceShell (From-Scratch 150M–300M Prototype):**
  * Integrates `HybridOrbitalLayer` directly inside co-trained transformer blocks where hidden representations adapt jointly to pre-activation `SO(r)/SO(k)` hybridization.

---

## Integration Hardening Status

All six modules have been hardened and verified for drop-in LLM integration beyond standalone CPU `float32` tests:
* **Mixed-precision safety (`bfloat16` / `float16`):** Routing physics, Cayley linear solves (`k >= 4`), SVD/Cholesky melt-zone linear algebra, and local AdamW-Fuse updates run in `fp32` internally and return outputs in the caller's dtype.
* **Device & serialization safety:** `DendriticPlasticBlock` (factored apical JVPs) and `ThymicImmuneGate` (negative-selection operators, anchors, quarantine pools) implement `_apply` and `get_extra_state`/`set_extra_state` for lossless `.to(device)` and `state_dict()` persistence; `WorkFunctionRouter` invalidates eval caches via `load_state_dict` post-hooks.
* **Backbone universality & edge cases:** `DendriticPlasticBlock` supports exact analytical `norm_vjp` for `nn.LayerNorm`, `Llama/Qwen RMSNorm`, and Gemma `(1 + weight)` `RMSNorm`, plus `(B, T, V)` causal multi-token LM loss with `ignore_index=-100`; `ThymicImmuneGate` maps layer roles dynamically across any `16L–42L` backbone; `WorkFunctionRouter`, `HybridOrbitalLayer` (`zero_init_output=True`), and `ZoneRefiningConsolidator` handle `M=1` zygote branches and `n < 4` newborn buffers safely.

---

## File Inventory

| Component | Module | 3-Seed Benchmark | Aggregated Telemetry |
| :--- | :--- | :--- | :--- |
| Feature Extraction | [`extract_gemma3_cache.py`](./extract_gemma3_cache.py) | — | `gemma3_feature_cache.pt` *(gitignored, regenerated locally)* |
| Work-Function Router | [`work_function_router.py`](./work_function_router.py) | [`bench_work_function.py`](./bench_work_function.py) | [`results_work_function.json`](./results_work_function.json) |
| Dendritic Local-Plasticity | [`dendritic_block.py`](./dendritic_block.py) | [`bench_dendritic.py`](./bench_dendritic.py) | [`results_dendritic.json`](./results_dendritic.json) |
| Zone-Refining Consolidator | [`zone_refining.py`](./zone_refining.py) | [`bench_zone_refining.py`](./bench_zone_refining.py) | [`results_zone_refining.json`](./results_zone_refining.json) |
| Hybrid Orbital Layer | [`hybrid_orbital.py`](./hybrid_orbital.py) | [`bench_hybrid_orbital.py`](./bench_hybrid_orbital.py) | [`results_hybrid_orbital.json`](./results_hybrid_orbital.json) |
| Thymic Immune Gate | [`thymic_gate.py`](./thymic_gate.py) | [`bench_thymic_gate.py`](./bench_thymic_gate.py) | [`results_thymic_gate.json`](./results_thymic_gate.json) |
| SimHash Engram Memory | [`simhash_engram.py`](./simhash_engram.py) | [`bench_simhash_engram.py`](./bench_simhash_engram.py) | [`results_simhash_engram.json`](./results_simhash_engram.json) |
| Unified v2 Core | [`../v2/valenceshell_v2.py`](../v2/valenceshell_v2.py) | [`../v2/bench_v2_suite.py`](../v2/bench_v2_suite.py) | [`../v2/results_v2_suite.json`](../v2/results_v2_suite.json) |
| Consolidated Summary | — | — | [`unified_summary.json`](./unified_summary.json) |

---

## Reproducing All Benchmarks

1. **Generate the Frozen Gemma-3-1B Feature Cache** (one-time, ~90s on CPU from `./gemma-3-1b-it`):
   ```bash
   python primitives/extract_gemma3_cache.py
   ```
2. **Run Individual 3-Seed Benchmark Suites** (`seeds = [42, 137, 2026]`):
   ```bash
   python primitives/bench_work_function.py
   python primitives/bench_dendritic.py
   python primitives/bench_zone_refining.py
   python primitives/bench_hybrid_orbital.py
   python primitives/bench_thymic_gate.py
   python primitives/bench_simhash_engram.py
   ```
3. **Run the Live End-to-End ValenceShell v2 Verification Suite** (`./gemma-3-1b-it`):
   ```bash
   python v2/bench_v2_suite.py
   ```
