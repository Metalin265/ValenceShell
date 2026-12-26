# ValenceShell v2 — Bio-Physical Neural Primitives (`v2-primitives`)

Isolated R&D directory evaluating **five standalone nature-inspired neural primitives** intended for **ValenceShell v2** and **Axis 9 (Native ValenceShell)**. Every primitive was developed and benchmarked across **3 random seeds (`42, 137, 2026`, `mean ± std`)** against parameter-matched modern baselines, audited by an independent adversarial review pass to remove baseline handicaps and synthetic shortcuts, and re-verified on cached frozen **Gemma-3-1B-IT** representations (`d = 1152`, layers `4, 8, 12, 18, 24`).

> **Branch Isolation Note:** All code in this folder lives strictly on the local `v2-primitives` branch. No ValenceShell v1 root files on `main` are modified.

---

## Summary & Grounded Publication Verdict (Post-Audit Round 2)

| Rank | Primitive | Physical / Biological Inspiration | Key Verified Empirical Result (`3 seeds`, `mean ± std`) | Honest Limitation / Caveat | Recommended Path |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | [`work_function_router.py`](./work_function_router.py) | Photoelectric work function $\Phi_i$ + Yukawa local screening $\lambda_i$ + analytical vacuum $\alpha_0$ + WKB tunneling surrogate | **Gemma-3 OOD AUROC `0.984–0.988`** (`85.0–87.5%` exact OOD silence at `2.0–2.7%` false silence vs `14–51%` on OOF-thresholded Softmax/Sigmoid); **`M=256`: `97.2%` ID ACC & `100.0%` OOD silence** (`0` grad steps); **MoE-16 from 100% dead zone: `0.0015 ± 0.0001` MSE** (`7×–16×` lower than OOF-thresholded Sigmoid/Softmax, `16.0/16` awake, `0.0000` OOD leak) | Unthresholded `SigmoidTopK` retains higher closed-set ID ACC on L4+L8 (`85.3%` vs `78.7%`) at the cost of `0.0%` OOD silence (`0.753` AUROC); `1.3–1.4×` routing latency (`0.41 ms` at `M=256`) | **Standalone Paper Ready** (MoE / Open-Set Routing) |
| **2** | [`dendritic_block.py`](./dendritic_block.py) | Pyramidal apical-basal 2-compartment local credit assignment (`torch.no_grad()` backbone) + low-rank SVD-factored forward-probed apical JVPs | **`43.39×` total footprint reduction at `L=64`** (`6.02 MB` flat = `4.15 MB` act + `1.88 MB` apical vs `261.31 MB` backprop; `1.82×` faster step; `51 MB` bf16 at Llama-3-8B scale); **24L 2-hop: `97.9 ± 0.2%`** vs `98.6%` FullBackprop (`28.3%` RandomDFA, `82.3%` MeZO); **Continual 24L + Fusi: `95.0 ± 0.9%` (`+0.4%` BWT)** vs fair `FullBackprop+Fusi` `96.7 ± 0.6%` | Under full `1.0x` 24L active attention mixing (Test A2), requires 10-sample unlabeled stream JVP calibration (`89.1 ± 6.8%` vs `98.8%` FullBackprop); Test C currently uses a 48-sample cached MLP surrogate (`82.6%` vs `87.0%`) | **Conditional Standalone Paper** *(after adding a full sequence Transformer GPU benchmark)* |
| **3** | [`zone_refining.py`](./zone_refining.py) | Pfann metallurgical travelling melt-zone spectral purification + strain-gated rank cleavage | Under **strictly equal-norm (`||x||=||y||=1.0`) poison**, exposes **orthogonal-subspace poison persistence**: `HuberIRLS` & `KNNConsensusReplay` retain **`100.0%` poison** on Tests A/B, whereas `ZoneRefining` cuts `PoisonRet` to **`13.9%` (`100.0%` clean ACC, Test A)** and **`33.3%` (`78.9%` clean ACC, `32→6` rank, Test B)**; `0%`-poison clean Gemma-3 buffer: **`85.6% → 87.8%` (`32→7` rank)** | On Test C (`2×R=16 → R=16` merge), `KNNConsensusReplay` ties `Merge ACC` (`73.3%` vs `73.3%`), though `ZoneRefining` halves `PoisonRet` (`30.6%` vs `55.6%`) and rank (`8.0` vs `16.0`) at `2.8×` offline runtime (`299 ms` vs `107 ms`) | **Conditional Standalone Paper** *(after adding `W_up` vs `W_down` cleavage ablation + multi-task LLM LoRA test)* |
| **4** | [`hybrid_orbital.py`](./hybrid_orbital.py) | Quantum $sp^2/sp^3$ pre-activation Householder $SO(r)$ + Cayley $SO(k)$ orbital hybridization + $\pi$-bond head | Exact `2.3e-7` norm conservation, exact $k=1$ collapse (`0.000` single-skill forgetting), and consistent `Rotor + Pi` synergy on neutral symmetric MLP compositions (`+0.375` vs `+0.325` `PiOnly` vs `+0.277` `Bilinear` at $k=2$; `+0.352` vs `+0.286` vs `+0.307` at $k=3$) | On frozen `d=1152` Gemma-3-1B features, 6-fold CV gain over `BilinearGateTopKMoE` is modest (`+0.149` vs `+0.136` $R^2$, Joint `+0.240` vs `+0.235`), and sample-limited at `N=48` (`R^2 ≈ 0.00`) | **ValenceShell v2 Section** (Axis 3 / Axis 9 Compositional MoE) |
| **5** | [`thymic_gate.py`](./thymic_gate.py) | Zero-regex multi-layer two-signal co-stimulation + continuous cytokine conflict quarantine (4 statistical/dynamical HPs) | `60/60` string-stripped invariance; **`0.955 ± 0.007` Macro-F1** (`0.959` AUROC) vs fair `Mahalanobis + v1 3-Shot Quar` (`0.817` F1) and `Regex + v1 3-Shot Quar` (`0.769` F1); **`91.7%` vs `29.2%`** paradigm-shift adoption under realistic `cos ≈ 0.86` paraphrases | End-to-end ablation shows spectral/clonal negative selection adds `+0.000` Macro-F1 over raw centered norm `||y||` once Treg Co-Stimulation (`+0.061` F1) and Cytokine Conflict Memory (`+0.315` F1) are active | **ValenceShell v2 Section** (Axis 5 Zero-Regex Epistemic Hygiene) |

---

## Reproducing All Benchmarks

1. **Generate the Frozen Gemma-3-1B Feature Cache** (one-time, ~90s on CPU from `./gemma-3-1b-it`):
   ```powershell
   python primitives/extract_gemma3_cache.py
   ```
2. **Run Individual 3-Seed Benchmark Suites** (`seeds = [42, 137, 2026]`):
   ```powershell
   python primitives/bench_work_function.py
   python primitives/bench_dendritic.py
   python primitives/bench_zone_refining.py
   python primitives/bench_hybrid_orbital.py
   python primitives/bench_thymic_gate.py
   ```

Each script writes its full per-seed and aggregated `mean ± std` telemetry to `primitives/results_<name>.json`. See [`unified_summary.json`](./unified_summary.json) for the consolidated post-audit comparison.
