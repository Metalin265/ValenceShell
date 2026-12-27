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

### Test 5 — Exact `300M` & `1B` Scaling Presets (`torch.device("meta")` Audit)

| Preset | `vocab_size` | `d_model` | Layers (`Pre / Core / Coda`) | Effective Depth ($R=1 \to R=8$) | Proton Params | Shell Params (% Total) | Total Params |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `preset_300m()` | `32,768` | `1,280` | `3 / 5 / 3` | `11L -> 46L` | `252.8M` | `6.4M` (`2.46%`) | **`259.2M`** |
| `preset_1b()` | `49,152` | `2,304` | `4 / 6 / 4` | `14L -> 56L` | `992.2M` | `40.0M` (`3.88%`) | **`1,032.2M`** |

---

## Honest Scope Notes & Next GPU Steps

- **Synthetic CPU Scale Caveat:** `bench_mini_native.py` validates the exact recurrent-depth, myelinated halting, sleep-distillation, and vacuum-subspace routing mechanics on a `0.69M` CPU model in ~3 minutes. Because it uses only `1,350` CPU steps on 6-node permutation graphs (`720` permutations), deep 3–4 hop accuracy reaches `32.5%` (vs. `0.0%` at $R=1$ and `16.7%` random chance) rather than saturation, and the 3 continual domains are symbolic rather than open-ended natural language.
- **Next Phase (GPU):** Scale to natural-language / algorithmic reasoning pretraining on Colab A100/H100 (first `15M–30M` from scratch, then warm-start upcycling a pretrained `~1B` backbone such as Llama-3.2-1B / Qwen2.5-1.5B into `preset_1b()`'s `Prelude -> Recurrent Core -> Coda` layout so compute goes toward learning recurrent latent thinking rather than re-learning English syntax from scratch).
