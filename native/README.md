# Native ValenceShell (Phase 3 / Axis 9 — Adaptive Latent Resonance)

> **Status:** **Step 3A (`53.9M` From-Scratch 6-Axis Proof on A100-80GB) & Step 3B (A100-80GB Generational Self-Growth `Gen-0 → Gen-1 → Gen-2`, Reversible Demyelination, Workspace Reclamation & Pure GRPO RLVR) COMPLETE** ([`results_native_50m_a100_v3.json`](results_native_50m_a100_v3.json), [`results_native_50m_step3b_generational.json`](results_native_50m_step3b_generational.json)). **Step 3C v2.2 (Pre-3C `FM-17/18/07–12` Hardening + 5-Period Multi-Wave Consolidation + Dynamic On-Demand Orbital Growth + Stratified Coreset Replay + 3-Stage Neurogenesis + 28th Axis `HumanEvalFix-Test` + Turkish `Gen-12/13` & `BILGEM-AI` Eval Suite)** is code-complete (local suites verified; A100-80GB v2.2 full run pending) — see [`../ROADMAP.md`](../ROADMAP.md) & [`FAILURE_MODES_AND_INVARIANTS.md`](FAILURE_MODES_AND_INVARIANTS.md).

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
3. **Native Vector-Space Vacuum Subspace Projection + Cross-Prompt Resonant Core + Multi-Prototype Yukawa Routing:**
   - Directly resolves the v2 32B single-sphere template-swap OOD gap (`0.7188` AUROC / `18.8%` blocked on 1-sphere centroid) with zero regex or token lists:
   - `calibrate_vacuum()` fits an orthogonal top-$k$ SVD neutral subspace `vacuum_basis` over normalized Prelude token coordinates (`0.55 * raw_norm + 0.45 * e_norm`) and calibrates `vacuum_salience_thresh` (95th percentile).
   - At inference, projecting out `vacuum_basis` suppresses shared boilerplate/template tokens while Cross-Prompt Resonant Core (`_compute_resonant_prototype`) + `_add_multi_prototypes()` store vacuum-bounded Yukawa balls (`AUROC = 0.992–1.000` on template-matched swaps, `87.5–100%` paraphrase routing).
4. **Reversible Demyelination, Pure-Proton Workspace Reclamation & Generational `Shell → Proton` Self-Growth (Step 3B):**
   - `demyelinate_orbital()` cleanly erases wrong/outdated System-1 habits (zeroing `reflex_up`, resetting `myelin`, evicting contradicted episodes, calling `engram.clear_slots()`, and re-waking reclaimed Core `down` weights), paired with `FM-03` high-entropy `R=1 → System-2` bailout.
   - `sleep_distill_latent(..., pure_proton_basal=True, reclaim_workspace=True, val_sequences=...)` distills mastered `R_deep` habits onto pure Frozen Proton `R=1` states and frees Core `down/up` parameters strictly when full-answer held-out validation parity passes (`FM-15`).
   - `promote_shells_to_proton()` + `expand_proton_ffn_width()` fold saturated Shell waves into `Core + Coda` via memory-safe top-K Dual-KL distillation (preserving full-vocab `log_softmax` partition function and per-sample `.backward()` accumulation), keeping `embed_tokens + prelude + route_proj + vacuum_basis` permanently frozen (`0.000000` `FM-14` drift), recycling Shell slots to `0%`, and refreshing `immune_gate` calibration & anchors.
   - **Dynamic On-Demand Orbital Bank Growth & Stratified Coreset Replay (v2.2):** When `auto_grow_orbitals=True` (default in `from_hf_qwen3()`), `spawn_orbital()` grows the orbital bank (`orbitals`, `router`, `engram`, lifecycle buffers) on demand via `expand_orbital_bank()` in `orbital_grow_chunk` increments (safety cap `256`, zero hardcoded `32` ceiling, auto-resized on `strict=True` checkpoint reload), while `auto_grow_orbitals=False` preserves `FM-06` LRU eviction. Newly appended router slots stay zero-norm so active experts' `d_nn` and OOD silence are undisturbed. `promoted_coreset` tags every episode as `(ids, pl, "g{gen}_o{oid}")` (backward-compatible with legacy 2-tuples), gates on `min(micro, macro)` across groups, and replays round-robin by group.
   - **Demand-Driven Organic Neurogenesis (`FM-16` — 4-Pillar Squeeze Fuse & `24×` Shielded SwiGLU Expansion):** Every promotion first attempts fixed-capacity plasticity (`+0` params, `0.0` pretrained weight decay; on upcycled LLMs, `Core/Coda Attention` + `norm1` stay **fully frozen at `0.000000` drift** to preserve 128K Dynamic YaRN retrieval heads, while `Core/Coda FFN` + `norm2` + `final_norm` + `input_adapter` adapt at `1.0×` Core MLP / `0.025×` Core `norm2` / `0.03×` Coda). Fixed capacity is accepted without adding parameters only when all four pillars clear: (1) high mastery (`fixed_cap_min_acc`), (2) in-sample anchor headroom (`<= 75%` of PPL & ChatML gates), (3) LR- & scale-invariant Core FFN subspace overwrite rank (`base_mlp_stable_rank = ||ΔW||_F² / ||ΔW||_2²`, with a `0.25%` per-matrix `bf16` ULP noise floor) and weight-RMS-normalized Frobenius displacement (`14 × lr / rms_mlp`), and (4) out-of-sample unanchored KL divergence (`T = 1.0`) measured on untrained multi-modal `neutral_cal_ids` probes. Narrow updates stay at `+0` params; multi-domain waves that trip any fuse snapshot `best_fixed_snap` (`0%` rollback risk) and escalate to zero-init SwiGLU neurogenesis (`new_down = 0.0` exact `0.00e+00` initial delta, `0.7×` RMS-matched `gate/up` init on upcycled LLMs, `6.0×` fresh-slice LR vs. `0.25×` `lerp`-shielded prior-generation FFN = **`24×` plasticity split**). Expansion is accepted only on 3-pillar Pareto improvement (`+1.5%` accuracy gain, `>=25%` anchor-drift relief, or `>=45%` base-FFN overwriting reduction without out-of-sample KL blowup); otherwise `best_fixed_snap` is restored cleanly.
5. **Production GRPO Verifiable RLVR (`learn_from_verifier_rlvr`, Step 3B + v2.1 Core):**
   - Left-padded parallel multi-prompt rollouts (`P × G`, exact-`R` KV-cache, EOS-masked), graded partial rewards + group-relative advantages (`A_k`), PPO ratio clipping, memory-safe token-level `O(T)` Schulman `k3` Frozen-Proton KL tether, full-dataset `ppo_epochs` cycling, `target_kl` early stopping, and a `20%` internal held-out validation gate (`FM-19`).
   - **v2.1 RLVR Extensions *(implemented for post-Gen-11 / future runs; end-to-end speedup pending Step 3C benchmarking)*:** ZPD two-stage adaptive rollouts (`G_probe` early-stop on mastered/repeat dead-wall tasks + stochastic `include_greedy=False` expansion), cerebellar error-driven self-repair (`repair_prompt_fn` routed strictly through `scd_buffer` closed-book reverse-KL distillation and final closed-book verification), prefix-divergence negative-advantage attenuation (preserving premature-EOS penalties), strictly 50/50-balanced KL-tethered `PASS/FAIL` self-verification (`self_verify_prompt_fn`, run after solver SFT anchor), and a synchronous hippocampal contrastive replay buffer (reusing cached Frozen-Proton `ref_lp` with clamped `ref_kl_k3` importance weights and off-policy `target_kl` isolation). Multi-GPU async actor–learner decoupling, execution-grounded saturation scaffolding, and proposer–solver self-play are conservatively deferred to `v3` (`8B–70B+`).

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

#### Step 3B Verified A100-80GB Results (`results_native_50m_step3b_generational.json`, `53.9M` Real English)
Resumed straight from the Gen-0 Proton checkpoint (`native_50m_proton_v3_latest.pt`) via [`colab_a100_step3b_generational.ipynb`](colab_a100_step3b_generational.ipynb) (strict disjoint FineWeb-Edu PPL split: `12` anchor chunks vs. `12` held-out eval chunks):

| Step 3B Pillar | Verified A100-80GB Result (`53.9M` Real English) |
| :--- | :--- |
| **Test A — Reversible Demyelination (`FM-01/02/04`) + Bailout (`FM-03`)** | Wrong habit `100.0% @ R=1.0 (myelin_reflex_R1)` $\to$ `demyelinate_orbital(0)` (`4` eps evicted, `myelin=0.0`) $\to$ Corrected **`100.0% @ R=3.0`**, stale wrong **`0.0%`**; Bailout: confident `R=1 (myelin_reflex_R1)` vs. uncertain **`R=3 (converged_R3)`** |
| **Test B — Pure-Proton `R=1` Workspace Reclamation (`FM-15`/`FM-05`)** | **`49,200` Core params freed** (`workspace_reclaimed=True`, held-out paraphrase parity `0.5 == 0.5`); post-reclaim: **`100.0% @ R=1.0`** (`adaptive=True` AND `adaptive=False`, zero silent amnesia!), paraphrase `50.0% @ R=1.0` |
| **Test C — Hygiene (`FM-11/12/13`)** | **`3/3` junk blocked**, **`2/2` JSON/CSV spared**, 1-shot lie blocked, **textbook 3-shot shift** (`0.400 → 0.637 → 0.750 paradigm_shift_adopted`). *Honest caveat:* `clean_novel_accepted = 0/4` on trained 54M because `L=96` FineWeb calibration produces a lower conflict threshold than short `L=16` WH-Q&A causal similarity (tracked for Pre-3C length-matched anchor LOO calibration). |
| **Generational Growth (`Gen-0 → Gen-1 → Gen-2`, `FM-14/16`)** | **`Gen-0`:** Held-out PPL `58.41`, `Ptr6 100%`, `Mod13 100%`. **`Gen-1` (0 shells!):** Wave-1 `4/4` domains **`100.0%`**, `Ptr6 100%`, `Mod13 100%`, anchor `ΔPPL=+0.965` / held-out `60.53`. **`Gen-2` (0 shells!):** Wave-1 **`100.0%`** + Wave-2 **`100.0%`** (**32/32 facts across 8 domains native in pure Proton!**), `Ptr6 100%`, `Mod13 100%`, anchor `ΔPPL=+1.045` / held-out `62.14` (`+3.73` total vs. `Seq-FT +14.0` / `Seq-LoRA +60.4` for 4 domains), **`FM-14` drift `0.000000`**, strict Gen-2 checkpoint reload passed. *(Fixed `d_ff=1536` fit both waves without needing width expansion; `expand_proton_ffn_width` zero-init `0.00e+00` + reload verified in [`bench_step3b_generational.py`](bench_step3b_generational.py).)* |
| **Pure Production GRPO RLVR (`sft_anchor_steps=0`, `FM-19`)** | On freshly recycled `Gen-2` Orbital 0 (`0` gold labels, `0` SFT steps, `7,392` rollouts): `mean_reward: 0.247 → 0.413`, `pass_rate: 22.0% → 38.2%`, `solved = 52/77 (67.5%)`, **held-out `val = 13/19 (68.4%)`**, **unseen `20`-task `7/20 → 11/20`** (`24/39 = 61.5%` pooled strictly unseen vs. `35%` pre), `unseen_routed = 20/20`, **`+0.0000` PPL drift (`100%` exact `α₀ = 1.0`)** |

#### Verified Pre-3C Systems Gates (Complete — `8/8` in [`bench_pre3c_hardening.py`](bench_pre3c_hardening.py))
- Single-slot Core KV-cache (`FM-17`), `O(d)` latent-state convergence halting (`FM-18`), multi-modal code/JSON/long-prompt vacuum & length-calibrated hygiene (`FM-07`–`FM-12`), Dynamic YaRN `128K` + chunked prefill, dynamic on-demand orbital growth (`auto_grow_orbitals`), and stratified coreset replay.


