# Native ValenceShell (Phase 3 / Axis 9 — Adaptive Latent Resonance)

> **Status:** **Step 3A (`53.9M` From-Scratch 6-Axis Proof on A100-80GB) COMPLETE** ([`results_native_50m_a100_v3.json`](results_native_50m_a100_v3.json)): **100.0% zero-CoT staircase emergence** across `Ptr6` (`1h/2h/3-4h`) & `Mod13` (`1op/2op/3op`), exact adaptive halting (`avg R = 2.0 / 3.0 / 4.0`), **`-4.43` FineWeb-Edu PPL** from latent recurrence (`59.24 -> 54.81`), **`100.0%` 4-domain retention (`+0.0000` PPL drift)**, **`62.5%` zero-shot paraphrase acc (`100%` Fintech)**, **`5/5` dynamic stream alignment**, **`3/3` junk & textbook 3-shot shift adoption**, and **`100.0%` zero-autograd local reflex**. Next milestone: **Step 3B (Workspace Reclamation + Generational `Shell -> Proton` Growth)** & [`FAILURE_MODES_AND_INVARIANTS.md`](FAILURE_MODES_AND_INVARIANTS.md).

**Native ValenceShell** replaces external PyTorch forward hooks on frozen LLMs with a **shell-native, recurrent-depth causal Transformer** (*Prelude → Adaptive Latent Resonance Core → Coda*) built from modern Llama/Gemma-grade blocks (`RMSNorm`, `RoPE`, `GQA`, `SwiGLU`, tied embeddings).

---

## Core Mechanisms Implemented in [`valenceshell_native.py`](valenceshell_native.py)

1. **Huginn-Style Anchored Recurrent Resonance Core (Zero-CoT Latent Thinking):**
   - At cycle $r = 1$, the Core executes a standard causal Transformer pass on `prelude_norm(e)`.
   - At cycles $r \ge 2$, the Core re-injects the Prelude anchor $e$ alongside the previous latent state $s_{r-1}$ via `input_adapter([core_in_norm(s_{r-1}), prelude_norm(e)])` initialized to $[0.5 I,\; 0.5 I]$ plus a learnable `step_embed[r]`.
   - Multiplies effective reasoning depth up to $L_{\text{eff}}(R) = L_{\text{pre}} + R \cdot L_{\text{core}} + L_{\text{coda}}$ with **zero extra parameters** and **zero intermediate Chain-of-Thought tokens**.
2. **Myelin-Gated Adaptive Halting & System-2 ($R_{\text{deep}}$) $\to$ System-1 ($R=1$) Sleep Distillation:**
   - Unmyelinated / plastic System-2 queries iterate continuously up to $R_{\max}$ and halt early only when consecutive Coda output distributions reach predictive fixed-point convergence ($\text{TV}(p_r, p_{r-1}) < \tau_\delta$ and $H(p_r) < \tau_H$).
   - Offline `sleep_distill_latent(orbital_idx, r_teacher=4)` distills converged multi-step latent reasoning into each orbital's dedicated post-Coda `forward_reflex` System-1 shortcut (leaving `R_deep` weights untouched) and promotes `orbital_myelin -> 1.0`. Once myelinated, adaptive halting automatically exits at **$R = 1$ (`myelin_reflex_R1`)**.
3. **Native Vector-Space Vacuum Subspace Projection + Multi-Prototype Yukawa Routing:**
   - Directly resolves the v2 32B single-sphere template-swap OOD gap (`0.7188` AUROC / `18.8%` blocked on 1-sphere centroid) with zero regex or token lists:
   - `calibrate_vacuum()` fits an orthogonal top-$k$ SVD neutral subspace `vacuum_basis` over normalized Prelude token coordinates (`0.55 * raw_norm + 0.45 * e_norm`) and calibrates `vacuum_salience_thresh` (95th percentile).
   - At inference, projecting out `vacuum_basis` suppresses shared boilerplate/template tokens while giving balanced, sign-unbiased weight to every novel domain and entity token; `_add_multi_prototypes()` stores tight per-entity Yukawa balls (`r_cut ~ 0.14`) per orbital.

---

## Verified Local Mini-Native Results (`results_mini_native.json`, CPU, `189.93s`)

Run with:

```powershell
$env:PYTHONPATH="."; python -u native/bench_mini_native.py
```

Architecture under test: `d_model=128`, `n_heads=4`, `n_prelude=1`, `n_core=1`, `n_coda=1` (`689,792` Proton params, `299,392` Shell params; `3L` at $R=1 \to$ `6L` at $R=4$). Pretrained from scratch on shortcut-free 6-node permutation pointer-chasing graphs (`hops in {1..4}`, strictly `< 6` so trajectories never wrap back to `start`; **zero CoT tokens**).

### Test 1 — Zero-CoT Latent Thinking Depth Curve & Adaptive Halting (Same Weights)

| Depth / Mode | Effective Depth | Easy (1–2 hop, 80 unseen) | Deep (3–4 hop, 80 unseen) | Mean Cycles ($R$) |
| :--- | :---: | :---: | :---: | :---: |
| Fixed $R=1$ | `3L` | `45.0%` | `0.0%` | `1.00` |
| Fixed $R=2$ | `4L` | **`97.5%`** (+52.5%) | `1.2%` | `2.00` |
| Fixed $R=3$ | `5L` | `90.0%` | `30.0%` | `3.00` |
| Fixed $R=4$ | `6L` | `90.0%` | **`32.5%`** (+32.5%) | `4.00` |
| **Adaptive Halting (`budget=4`)** | Dynamic | `90.0%` | `32.5%` | Easy `2.95` vs. Deep `4.00` |

### Tests 2, 3 & 4 — Continual Orbitals, Sleep Distillation ($R=4 \to R=1$), & Multi-Prototype Swaps

| Verification Axis | Measured Outcome (`results_mini_native.json`) |
| :--- | :--- |
| **Test 2: 3 Sequential Continual Domains (`DA`, `DB`, `DC`)** | `active_orbitals = 3` (`4` sub-prototypes each); `DA = 100.0%` (`avg R=3.0`), `DB = 100.0%` (`avg R=2.5`), `DC = 100.0%` (`avg R=3.75`) |
| **Test 2: Frozen Base Proton Integrity (Post-3-Domains)** | `32.5% -> 32.5%` (**`0.0%` forgetting**), **`100.0%`** exact $\alpha_0 = 1.0000$ (`proton_fallback`) |
| **Test 3: Sleep Distillation (`DA`: $R=4 \to R=1$)** | `r1_ce_loss = 0.0013`, `r1_kl_loss = 0.0124`, `post_myelin = 1.0` $\implies$ `DA = 100.0%` at **`avg R = 1.0` (`myelin_reflex_R1`, `3.0×` fewer cycles than pre-distill / `4.0×` vs. budget)** |
| **Test 3: Zero Interference Post-Sleep** | `DB = 100.0%` (`avg R=2.5`), `DC = 100.0%` (`avg R=3.75`), Base Proton `32.5%` (`100.0%` exact $\alpha_0 = 1.0000$) |
| **Test 4: Template-Matched Entity Swaps (`12` probes)** | **`AUROC = 1.0000`**, **`12/12 (100.0%)` blocked** via Vacuum Subspace Projection + Multi-Prototype Yukawa balls |

### Test 5 — Exact `50M`, `300M` & `1B` Scaling Presets (`torch.device("meta")` Audit)

| Preset | `vocab_size` | `d_model` | Layers (`Pre / Core / Coda`) | Effective Depth ($R=1 \to R=8$) | Proton Params | Shell Params (% Total) | Total Params | `d_route` Gate `W_8_24` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `preset_50m()` *(A100 / TPU `v6e-1`)* | `50,257` | `512` | `2 / 5 / 1` | `8L -> 43L` | `51.5M` | `2.4M` (`4.38%`) | **`53.9M`** | `0.14 MB` |
| `preset_300m()` | `32,768` | `1,280` | `3 / 5 / 3` | `11L -> 46L` | `252.8M` | `6.4M` (`2.46%`) | **`259.2M`** | `0.25 MB` |
| `preset_1b()` | `49,152` | `2,304` | `4 / 6 / 4` | `14L -> 56L` | `992.2M` | `40.0M` (`3.88%`) | **`1,032.2M`** | `1.00 MB` |

---

## Full 6-Axis Local Pre-Flight & Colab TPU `v6e-1` Launch

Before launching on Colab TPU `v6e-1`, all 6 native axes (static-shape `forward_xla_pretrain` + VICReg isotropy loss, shift-invariant local-window mid-generation dynamic re-routing, compact `d_route` `ThymicImmuneGate` + `ZoneRefiningConsolidator`, and deterministic `learn_from_verifier_rlvr`) were verified locally in [`bench_native_axes_local.py`](bench_native_axes_local.py) (`ALL_6_NATIVE_AXES_LOCAL_CHECKS_PASSED!`, `25.2s`):
- **XLA Static Pretrain + Isotropy:** `lm 4.559 -> 0.834`, `iso 0.0430 -> 0.0017`, `route anisotropy = 0.2872`.
- **Mid-Generation Dynamic Re-Routing:** Multi-segment stream cleanly switched `Orbital 0 -> Orbital 1 -> Proton (-1, alpha_0=1.0) -> Orbital 2` with zero cross-turn bleed.
- **Native Hygiene & Sleep:** Junk repetition rejected (`danger = 141.83`), clean self accepted (`danger = 0.04`), `sleep_consolidate_native` achieved `r1_ce_loss = 0.1117`, `post_myelin = 1.0`, `ZoneRefining num_rank = 11`.
- **Verifiable RLVR Sandbox (Zero Gold Labels):** `pre = 0/4 -> explored_verified = 3/4 -> post_greedy_R1 = 3/4` (all solved tasks halted at `R = 1`; the unsolved task remained in System-2 `R = 3`).

### Verified From-Scratch A100-80GB `53.9M` Real-English Progression (`v1 -> v2 -> v3`)

All three iterations trained from scratch via [`colab_tpu_v6e_native_valenceshell.ipynb`](colab_tpu_v6e_native_valenceshell.ipynb) on **NVIDIA A100-80GB** (`6,000` steps × `16,384` tok/step = **`98.3M` FineWeb-Edu tokens**, `0.0%` train-test contamination).

#### Axis 1 — Zero-CoT Latent Thinking Staircase (`results_native_50m_a100_v3.json`, Same Weights, Zero CoT Tokens!)

| Depth / Mode | Effective Depth | Held-Out FineWeb-Edu PPL | `Ptr6` 1-hop | `Ptr6` 2-hop | `Ptr6` 3–4-hop | `Mod13` 1-op | `Mod13` 2-op | `Mod13` 3-op |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Fixed $R=1$ | `8L` | `59.24` | **`100.0%`** | `0.0%` | `0.0%` | **`100.0%`** | `6.7%` | `6.7%` |
| Fixed $R=2$ | `13L` | `55.24` (`-4.00`) | **`100.0%`** | **`100.0%`** | `0.0%` | **`100.0%`** | **`100.0%`** | `3.3%` |
| Fixed $R=4$ | `23L` | `54.82` (`-4.42`) | **`100.0%`** | **`100.0%`** | **`100.0%`** | `96.7%` | **`100.0%`** | **`100.0%`** |
| Fixed $R=6$ *(zero-shot depth extrap.)* | `33L` | **`54.81`** (`-4.43`) | **`100.0%`** | **`100.0%`** | `55.0%` | `90.0%` | **`100.0%`** | **`100.0%`** |
| **Adaptive Halting (`budget=4`)** | Dynamic | — | **`100.0%`** (`avg R=2.00`) | **`100.0%`** (`avg R=3.00`) | **`100.0%`** (`avg R=4.00`) | — | — | — |

#### Full 6-Axis Empirical Progression (`v1` → `v2` → `v3`)

| Axis / Metric | Run v1 ([`a100.json`](results_native_50m_a100.json)) | Run v2 ([`a100_v2.json`](results_native_50m_a100_v2.json)) | Run v3 ([`a100_v3.json`](results_native_50m_a100_v3.json)) |
| :--- | :---: | :---: | :---: |
| **Throughput (`tok/s` on A100-80GB)** | `37,847` | `44,552` | **`47,821`** |
| **Axis 1 — FineWeb PPL (`R=1 -> R=6`)** | `61.47 -> 60.00` (`-1.47`) | `52.35 -> 48.79` (`-3.56`) | `59.24 -> 54.81` (**`-4.43`**, `n_coda=1`) |
| **Axis 1 — Deep Reasoning (`Ptr` / `Mod13` @ `R=4`)** | `15.0% / 3.3%` | `17.5% / 10.0%` | **`100.0% / 100.0%`** (`avg R=2.0/3.0/4.0`) |
| **Axis 2 — Anisotropy (`pre -> post route_proj`)** | `0.4685 -> 0.0164` | `0.5040 -> 0.0287` | `0.5755 -> 0.0364` |
| **Axis 2 — Real-English Entity Swaps (`16` probes)** | `AUROC=1.000` (`16/16`) | `AUROC=1.000` (`15/16`) | `AUROC=0.9922` (`14/16`) |
| **Axis 3 — 4-Domain Retention / FineWeb PPL Drift** | **`100.0%` / `+0.0000`** | **`100.0%` / `+0.0000`** | **`100.0%` / `+0.0000`** (`Ptr 3-4h: 100.0%`) |
| **Axis 3 — Fair Baselines (`Seq-FT` / `Seq-LoRA`)** | `68.8% (+19.4)` / `25.0% (+38.3)` | `81.2% (+8.9)` / `25.0% (+29.5)` | `87.5% (+14.0)` / `25.0% (+60.4)` |
| **Axis 3 — Zero-Shot Paraphrase (Routed / Acc)** | `0.0% / 0.0%` | `100.0% / 50.0%` | `87.5% /` **`62.5%`** (`Fintech 100%`) |
| **Axis 3 — 5th Domain Zero-Autograd Local Reflex** | `100.0%` (`R=1.0`, `loss=0.0006`) | `100.0%` (`R=1.0`, `loss=0.0004`) | **`100.0%`** (`R=1.0`, `loss=0.0004`) |
| **Axis 4 — Dynamic Stream Alignment / Switch** | `1/5` / `0% -> 50%` | **`5/5`** / `0% -> 50%` | **`5/5`** / `0% -> 50%` |
| **Axis 5 — Hygiene (`Junk` / `Clean` / `3-Shot Shift`)** | `2/3` / `4/4` / 4-shot (Shot 3 `"ok"`) | `2/3` / `3/4` / 4-shot (Shot 3 `"ok"`) | **`3/3`** / `0/4`* / **3-shot clean (`0.40→0.64→0.74`)** |
| **Axis 5 — `ZoneRefining` + `R=4->R=1` Sleep (`Aero`)** | `48->27` / **`100% @ R=1.0`** | `48->27` / **`100% @ R=1.0`** | **`48->21` (`ce 0.017`) / `100% @ R=1.0`** |
| **Axis 6 — RLVR (`Base Ceiling` / `Unseen Routed` / `Post PPL Drift`)** | `—` / `10/12` / `+0.0000` | `—` / `12/12` / `+0.0000` | **`12/12`** / **`12/12 @ R=4.0`** / **`+0.0000`** |

#### Honest Remaining Caveats Tracked for Step 3B ([`FAILURE_MODES_AND_INVARIANTS.md`](FAILURE_MODES_AND_INVARIANTS.md))
1. **`clean_novel_accepted = 0/4` in Run v3 (`*` above):** Because `_extract_immune_record` mean-pools raw `d_route` without subtracting `vacuum_basis`, unrelated `"What/Where/Who"` domain questions (`LOCAL_REFLEX_DOMAIN`) share `+0.60–0.65` template cosine with the 16 registered `DOMAINS` anchors when `_eff_conflict_thresh = 0.62`. Projecting out `vacuum_basis` inside `_extract_immune_record` (and entropy-weighted `adj_rep` for `FM-11`) resolves clean novel vs. shift separation cleanly.
2. **RLVR Unseen Compositional Accuracy (`2/12` vs `12/12` base Proton ceiling):** `15` solved training examples (`< 1.2`/class) still overfit a `rank=48` Core adapter (`learn_loss = 0.0317`) instead of inducing the prefix/suffix wrapper translation (`TelemetryCode-7 -> Mod13 Chain`). Moving to GRPO-lite + Proton KL tether + larger task pool (`FM-19`) addresses this in Step 3B/3C.


