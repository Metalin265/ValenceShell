# Native ValenceShell (Phase 3 / Axis 9 — Adaptive Latent Resonance)

> **Status:** Local **Mini-Native (`0.69M` Proton / `0.99M` total, CPU)** causal-Transformer verification suite **PASSED (5/5 tests)**, plus `meta`-device parameter audits for `preset_300m()` (`259.2M`) and `preset_1b()` (`1,032.2M`). Real-text GPU pretraining / warm-start upcycling at `15M–30M` and `1B` scale is the next GPU phase.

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
| `preset_50m()` *(TPU `v6e-1`)* | `50,257` | `512` | `2 / 4 / 2` | `8L -> 36L` | `51.5M` | `2.4M` (`4.42%`) | **`53.9M`** | `0.14 MB` |
| `preset_300m()` | `32,768` | `1,280` | `3 / 5 / 3` | `11L -> 46L` | `252.8M` | `6.4M` (`2.46%`) | **`259.2M`** | `0.25 MB` |
| `preset_1b()` | `49,152` | `2,304` | `4 / 6 / 4` | `14L -> 56L` | `992.2M` | `40.0M` (`3.88%`) | **`1,032.2M`** | `1.00 MB` |

---

## Full 6-Axis Local Pre-Flight & Colab TPU `v6e-1` Launch

Before launching on Colab TPU `v6e-1`, all 6 native axes (static-shape `forward_xla_pretrain` + VICReg isotropy loss, shift-invariant local-window mid-generation dynamic re-routing, compact `d_route` `ThymicImmuneGate` + `ZoneRefiningConsolidator`, and deterministic `learn_from_verifier_rlvr`) were verified locally in [`bench_native_axes_local.py`](bench_native_axes_local.py) (`ALL_6_NATIVE_AXES_LOCAL_CHECKS_PASSED!`, `25.2s`):
- **XLA Static Pretrain + Isotropy:** `lm 4.559 -> 0.834`, `iso 0.0430 -> 0.0017`, `route anisotropy = 0.2872`.
- **Mid-Generation Dynamic Re-Routing:** Multi-segment stream cleanly switched `Orbital 0 -> Orbital 1 -> Proton (-1, alpha_0=1.0) -> Orbital 2` with zero cross-turn bleed.
- **Native Hygiene & Sleep:** Junk repetition rejected (`danger = 141.83`), clean self accepted (`danger = 0.04`), `sleep_consolidate_native` achieved `r1_ce_loss = 0.1117`, `post_myelin = 1.0`, `ZoneRefining num_rank = 11`.
- **Verifiable RLVR Sandbox (Zero Gold Labels):** `pre = 0/4 -> explored_verified = 3/4 -> post_greedy_R1 = 3/4` (all solved tasks halted at `R = 1`; the unsolved task remained in System-2 `R = 3`).

### Verified From-Scratch A100-80GB `53.9M` Real-English Results (`results_native_50m_a100.json`)

Trained from scratch via [`colab_tpu_v6e_native_valenceshell.ipynb`](colab_tpu_v6e_native_valenceshell.ipynb) on **NVIDIA A100-80GB** (`6,000` steps × `16,384` tok/step = **`98.3M` tokens**, `37,847 tok/s`, `80% FineWeb-Edu + 20% zero-CoT reasoning`, `0.0%` train-test contamination):

| Axis / Metric | Measured Result (`results_native_50m_a100.json`) |
| :--- | :--- |
| **Axis 1 — Real-English Held-Out FineWeb-Edu PPL (`R=1 -> R=2 -> R=4 -> R=6`)** | `61.47 -> 59.92 -> 59.99 -> 60.00` (**`-1.55` PPL drop** from 1 extra latent cycle; `Ptr8`/`Mod13` stayed at chance `15% / 3.3%` at `98.3M` tokens) |
| **Axis 2 — Co-Trained Isotropy (`pre -> post route_proj`)** | `0.4685 ->` **`0.0164`** (near-exact spherical isotropy on held-out FineWeb-Edu) |
| **Axis 2 — Real-English Template-Matched Entity Swaps (`16` probes)** | **`AUROC = 1.0000`**, **`16/16 (100.0%)` blocked** (up from `0.7188` / `18.8%` on 32B hook-based v2) |
| **Axis 3 — 4 Continual Real-English Domains vs. Fair Baselines** | **Native: `100.0%` retention, `+0.0000` FineWeb PPL drift (`59.99`, `100.0%` exact $\alpha_0=1.0$)** vs. `Seq-FT (lr=5e-5)`: `68.8%` (`+19.42` PPL drift) and `Seq-LoRA (r48)`: `25.0%` (`+38.27` PPL drift) |
| **Axis 3 — Zero-Autograd Local Reflex (5th Domain, `@torch.no_grad()`)** | `loss = 0.0006`, **`100.0%` acc at `avg R = 1.0` (`post_myelin = 1.0`)**, Domain 1 untouched (`100.0%`) |
| **Axis 4 — Fixed-Window Dynamic Re-Routing (`FIXED_WIN=16`, Zero Boundary Leak)** | `T=1`-Locked: `0.0%` vs. **Dynamic (`every=0` and `every=4`): `50.0%`** (hysteresis prevented mid-answer derouting) |
| **Axis 5 — Compact `0.14 MB` `TwoSignalCytokineGate` + Sleep (`ZoneRefining` + `R4->R1`)** | Clean TPR **`4/4 (100%)`**, Junk `2/3`, 1-shot lie blocked (`True`), 4-shot paradigm shift **adopted (`cyto 0.400 -> 0.634 -> 0.762`)**; `ZoneRefining` compressed rank `48 -> 27` (`ce 0.0348 -> 0.0479`, `rolled_back = False`); **`Aerospace` post-sleep `100.0%` at `avg R = 1.0` (`myelin_reflex_R1`, `4.0×` less Core compute)** |
| **Axis 6 — Verifiable RLVR (`TelemetryCode-7`, `16` Train + `12` Unseen)** | Skill-mode routing sent **`10/12 (83.3%)`** unseen tasks into RLVR Orbital 5; `4/4` explored tasks mastered & distilled (`r1_ce = 0.011`, `post_myelin = 1.0`), final post-all FineWeb PPL **`59.99` (`+0.0000` drift, `100.0%` exact $\alpha_0=1.0$)**; unseen accuracy `0/12` because base `54M` Proton hadn't grokked `Mod13` yet (`3.3%`) |

#### Honest Diagnostic Takeaways Before Scaling to `1.5B–3B` Upcycling
1. **Paraphrase Routing Tightness (`0.0%` routed on `PARAPHRASE_EVAL` vs. `100.0%` swap block):** Including same-orbital sibling questions in `r_sep` shrank per-question `r_cut` to `~0.26` (`cos >= 0.966`) on the ultra-isotropic `0.0164` space, rejecting natural paraphrases (`r ~ 0.35–0.45`) and slightly noisy `FIXED_WIN=16` windows (`1/5` alignment / `50%` switch). Restricting `r_sep` strictly to **inter-orbital** prototypes fixes both paraphrases and fixed-window switching cleanly while keeping entity swaps blocked.
2. **Base Arithmetic Grokking Limit at `98.3M` Tokens:** While real-English `FineWeb-Edu` already gained `-1.55` PPL from `R=1 -> R=2`, `54M` on `98.3M` tokens did not yet grok `8`-node pointer chasing (`15%`) or `Mod13` (`3.3%`) under whole-sequence CE — directly explaining why compositional `TelemetryCode-7` RLVR routed unseen queries (`10/12`) but could not compose an unlearned arithmetic substrate. **Recurrent Upcycling of a fluent `1.5B–3B` backbone (`Qwen2.5-1.5B` / `Qwen2.5-3B`)** provides fluent English, math, and Python from Step 0.


