# ValenceShell Roadmap (Focused 3-Phase Plan)

> **Scope Note on v1:** **ValenceShell v1** (`main`) is a focused **proof-of-concept research prototype** validating stratified continual-learning principles across 8 controlled axes and 3 open-weights LLM families (`Gemma-3-1B`, `Qwen2.5-3B`, `Gemma-4-E4B`). Rather than layering endless hook-based side-projects onto small frozen models, our roadmap converges on **three decisive phases** leading directly to a co-trained **Native ValenceShell**.

---

## Current Maturity Matrix (What Is Solved vs. Active / Next)

To prevent scope drift and keep every claim grounded in persisted artifacts, this table tracks the exact status of every ValenceShell axis on `v2-primitives` (`Qwen2.5-32B-Instruct`, `Gemma-3-1B-IT`, and from-scratch `53.9M` Native A100-80GB verified):

| Capability / Axis | Status | Grounded Reality & Remaining Gap |
| :--- | :---: | :--- |
| **Photoelectric Routing & $\alpha_0$ Vacuum Gate (`WorkFunctionRouter`)** | **Solved** | `100/100` exact $\alpha_0 = 1.0000$ on MMLU-100 at **32B** and `100.0%` exact $\alpha_0 = 1.0$ on FineWeb-Edu at **53.9M Native** (`+0.0000` PPL drift). |
| **Co-Trained Isotropy, Cross-Prompt Resonant Core & Entity-Swap Blocking** | **Solved (`native/`)** | Co-trained `route_proj` collapses anisotropy `0.504 -> 0.029` on A100; Cross-Prompt Resonant Core achieves **`100.0%` (`8/8`) paraphrase routing** + **`1.0000` AUROC** on 16 real-English template-matched entity swaps simultaneously (zero regex). |
| **Single-Pool Myelinated Orbitals & In-Place Demyelination** | **Solved** | Unified orbital pool beats fair `Seq-FT` & `Seq-LoRA` on both 32B (`85.0%` vs `20.0%`) and 53.9M Native (`100.0%` retention, `+0.0000` PPL drift vs `Seq-FT 81.2% / +8.87 PPL` and `Seq-LoRA 25.0% / +29.53 PPL`). |
| **Zero-Regex Epistemic Hygiene (`TwoSignalCytokineGate`)** | **Solved** | `0.14 MB` `d_route` gate with periodic autocorrelation & neutral-calibrated thresholds (Gemma-3 `AUROC=0.959`, `Macro-F1=0.955`; Native 54M `3/3` junk, `4/4` clean novel, 1-shot lie blocked, corroborated shift adopted). |
| **Context-Bound Semantic Engram (`SimHashEngramMemory`)** | **Solved** | Per-orbital SimHash with `min_head_matches` Bloom gating holds `0.000000` general-OOD leak across `10->1,000` domains and blocks accidental sibling-fact collisions on paraphrases. |
| **Spectral Sleep Consolidation (`ZoneRefiningConsolidator`)** | **Solved** | Compresses 54M Native orbital rank `48 -> 27` with `rolled_back=False` (`ce: 0.028 -> 0.058`) and cuts orthogonal-subspace poison from `100%` to `13.9–33.3%`. |
| **Zero-Autograd Local Reflex Plasticity (`DendriticPlasticBlock`)** | **Solved (`native/`)** | Wired directly into `NativeValenceShell.learn_domain_dendritic()`: learns 5th real-English domain on A100 with **`torch.no_grad()`**, `loss=0.0004`, **`100.0%` acc @ `avg R=1.0`**, `0%` forgetting. |
| **Mid-Generation Dynamic Re-Routing (Lifting `T=1` Lock)** | **Solved (`native/`)** | Query-agnostic 2-scale local window + Nyquist `stride=4` + `shell_start` Turn-1 isolation hits **`5/5 (100%)`** multi-domain stream alignment on A100 (`T=1`-Locked `0.0%` vs Dynamic switch). |
| **Adaptive Latent Resonance (Zero-CoT Depth Scaling + System-2→1 Sleep)** | **Solved (`53.9M` A100 v3)** | Verified on `53.9M` from-scratch A100 (`results_native_50m_a100_v3.json`): **100.0% zero-CoT staircase** across `Ptr6` (`1h/2h/3-4h`) & `Mod13` (`1op/2op/3op`), exact adaptive halting (`avg R = 2.0 / 3.0 / 4.0`), **`-4.43` FineWeb-Edu PPL** (`59.24 -> 54.81`), and `R=4 -> R=1` `myelin_reflex_R1` (`100.0%` acc, `4×` compute cut). |
| **System-2→1 Workspace Reclamation, Pure GRPO RLVR & Generational Growth** | **Solved (`53.9M` A100)** | Verified in [`native/results_native_50m_step3b_generational.json`](native/results_native_50m_step3b_generational.json): reversible `demyelinate_orbital` (`100%` revised / `0%` stale) + `FM-03` bailout (`R=1 -> R=3`), `49,200` Core params reclaimed (`FM-15`), `3/3` junk + `2/2` JSON/CSV + 3-shot shift (`0.40->0.64->0.75`), **`Gen-0 → Gen-1 → Gen-2`** (`8/8` domains `100.0%` + `Ptr6/Mod13 100.0%` in pure Proton with `0` shells & `0.000000` `FM-14` drift), and **Pure GRPO** (`sft_anchor_steps=0`: `68.4%` val / `11/20` unseen / `+0.0000` PPL drift). *Caveat:* `clean_novel = 0/4` on short WH-Q&A vs. `L=96` FineWeb calibration (Pre-3C). |
| **Recurrent KV-Cache, State Halting & Multi-Modal Code/JSON Hardening** | **Next Gate (Pre-3C)** | Mandatory before `1.5B` open-ended/coding benchmarks: single-slot Core KV-cache (`FM-17`), `O(d)` latent-state convergence halting (`FM-18`), and multi-modal prose+code+JSON vacuum / hygiene / long-prompt routing (`FM-07`–`FM-12`). |

---

## Phase 1 — ValenceShell v1 Publication (`main` — Complete)

- Frozen-hook 8-axis continual-learning proof-of-concept, 7-component leave-one-out ablation, cross-family verification (`Gemma-3-1B`, `Qwen2.5-3B`, `Gemma-4-E4B`), and `B=256` GPU latency scaling.
- Ready for arXiv publication on `main` (strictly isolated from v2/v3 development).

---

## Phase 2 — ValenceShell v2 Scale & Public Benchmark Verification (`v2-primitives` — Complete, Verified at 32B)

The 4-organ hook-attached **ValenceShell v2** core and its 6 standalone primitives are verified defect-free on `Gemma-3-1B-IT` and scaled to **`Qwen2.5-32B-Instruct`** (`4-bit` NF4 on A100-80GB: `100/100` MMLU exact $\alpha_0=1.0$, `1.0000` OOD AUROC, `85.0%` 5-domain retention vs. `20.0%` Seq-LoRA / `25.0%` O-LoRA). **Phase 2 is frozen** — no further hook-based side-projects will be added; all core innovation advances in Phase 3 (`native/`).

---

## Phase 3 — Native ValenceShell (`Axis 9` — Primary Scientific Frontier, Active)

Transition from external hooks on frozen LLMs to a **co-trained, self-growing Native ValenceShell** ([`native/`](native/README.md)), structured in four disciplined, zero-bloat steps:

### Step 3A — From-Scratch `53.9M` 6-Axis Proof (Complete — A100-80GB v3)
- Validated cleanly on `preset_50m` (`51.5M` Proton + `2.4M` Shell [`4.38%`], `n_prelude=2, n_core=5, n_coda=1`, effective depth `8L -> 43L` @ $R \in [1, 8]$; persisted in [`native/results_native_50m_a100_v3.json`](native/results_native_50m_a100_v3.json)):
  1. Monotonic zero-CoT latent depth scaling (`-4.43` FineWeb PPL; `100.0%` staircase on `Ptr6 1h/2h/3-4h` & `Mod13 1op/2op/3op`; exact `avg R = 2.0 / 3.0 / 4.0` adaptive halting),
  2. Co-trained vector-space isotropy (`0.576 -> 0.036`) + Cross-Prompt Resonant Core (`AUROC=0.992–1.000` swaps, `87.5–100%` paraphrase routing),
  3. Zero-forgetting continual learning (`100.0%` 4-domain retention, `+0.0000` FineWeb PPL drift, `100.0%` post-learning `Ptr6 3-4h`) + zero-autograd local reflex plasticity (`100.0%` @ `avg R=1.0`),
  4. Query-agnostic mid-generation dynamic re-routing (`5/5` stream alignment, Turn-1 isolation),
  5. Compact `0.14 MB` `TwoSignalCytokineGate` (`3/3` junk, 1-shot lie blocked, clean 3-shot shift adoption) + `ZoneRefining` (`48 -> 21`, `rolled_back=False`) + `R=4 -> R=1` myelination (`100.0%` @ `avg R=1.0`),
  6. Procedural verifiable RLVR plumbing (`12/12` base ceiling, `12/12` unseen routing @ `R=4.0`, `+0.0000` PPL drift).

### Step 3B — Workspace Reclamation, Production GRPO RLVR & Generational Self-Growth (`Gen-0 -> Gen-1 -> Gen-2`, Complete — A100-80GB)
Verified on our `53.9M` **Gen-0 Proton** (`native_50m_proton_v3_latest.pt`, persisted in [`native/results_native_50m_step3b_generational.json`](native/results_native_50m_step3b_generational.json)):
1. **Reversible Demyelination (`FM-01/02/04`) & High-Entropy Bailout (`FM-03`):** Wrong habit (`100% @ R=1`) cleanly erased (`evicted_episodes=4`) and replaced (`100%` right / `0%` stale wrong); uncertain twist escalates `R=1 -> R=3 (converged_R3)`.
2. **Pure-Proton Basal `R=1` Workspace Reclamation (`FM-15`/`FM-05`):** Reclaimed `49,200` Core params gated on held-out paraphrase parity (`0.5 == 0.5`), holding `100.0% @ R=1.0` under both `adaptive=True` and `adaptive=False`.
3. **Generational `Shell → Proton` Self-Growth (`Gen-0 → Gen-1 → Gen-2`, `FM-14`/`FM-16`):** Promoted Wave-1 (`4` domains) $\to$ **Gen-1 Proton** (`active_orbitals=0`, `100%` Wave-1 + `100%` `Ptr6`/`Mod13`, anchor `ΔPPL=+0.965` / disjoint held-out `58.41 -> 60.53`) and Wave-2 (`4` domains) $\to$ **Gen-2 Proton** (`active_orbitals=0`, **`100%` Wave-1 + `100%` Wave-2 + `100%` `Ptr6`/`Mod13`**, anchor `ΔPPL=+1.045` / disjoint held-out `62.14`, exact `0.000000` `FM-14` drift, strict checkpoint reload passed).
4. **Pure Production GRPO RLVR (`sft_anchor_steps=0`, `FM-19`):** `7,392` rollouts with `0` gold labels & `0` SFT steps on recycled Gen-2 Orbital 0 lifted `pass_rate: 22.0% -> 38.2%`, `val_ratio = 68.4% (13/19)`, strictly unseen `7/20 -> 11/20` (`61.5%` pooled unseen), `20/20` routed, `+0.0000` PPL drift.
5. **Hygiene (`FM-11/12/13`):** `3/3` junk blocked, `2/2` JSON/CSV spared, 1-shot lie blocked, textbook 3-shot shift (`0.400 -> 0.637 -> 0.750`). *(Short-Q&A `clean_novel = 0/4` vs. `L=96` FineWeb calibration logged for Pre-3C length-matched anchor LOO.)*

### Step 3C — Systems Hardening & `Qwen3-1.7B` Core-Only Recurrent Upcycling (Next)
Executed strictly in two sub-stages so `1.7B` open-ended coding/math benchmarks run fast and cleanly without tripping on prose-only assumptions:
1. **Pre-1.7B Systems & Multi-Modal Hardening Gates (Mandatory before `Qwen3-1.7B` runs):**
   - **Recurrent KV-Cache & Latent Halting (`FM-17`, `FM-18`):** Implement final-state single-slot (`1×` VRAM) Core KV sharing + append-only causal shell switching + `O(d)` latent-state convergence halting (`||s_r - s_{r-1}|| / ||s_r|| < delta_tol`, removing the `ent < 0.25` open-ended lock and `(R-1)` wasted Coda passes).
   - **Code/JSON/Long-Context Routing & Hygiene (`FM-07`–`FM-12`):** Multi-modal prose+code+JSON+SQL vacuum via streaming `O(d²)` covariance `eigh` (`k <= 128`), suffix-entropy-weighted `adj_rep`, `M=1` incremental online token-pack resonance, strided long-prompt (`100–500` tok) routing + 2-step OOD exit, and optional lightweight **Text-JEPA** masked-span side-router if dense code/tool/multimodal routing needs it.
2. **`Qwen/Qwen3-1.7B` Core-Only Recurrent Upcycling & 3-Generation Compositional Sandbox Curriculum:**
   - **Foundation Backbone:** **`Qwen/Qwen3-1.7B`** (Apache 2.0, ungated, `28L`, `d=2048`, `d_ff=6144`, `GQA 16/8`, pure dense SwiGLU/RMSNorm/RoPE — exact 1-to-1 fit with `NativeValenceShell` Core blocks; optional `Qwen/Qwen3-0.6B` fast smoke-test). Fits cleanly within a ~20h/month A100-80GB budget (~3.4 GB bf16 weights).
   - **Fixed `Gen-0 → Gen-1 → Gen-2 → Gen-3` Sandbox Progression (100% deterministic Python verifiers, zero LLM-as-a-judge):**
     1. **`Gen-0` (Upcycled Proton Baseline):** Freeze `embed + prelude + route_proj + multi-modal vacuum`; record reference **FineWeb-Edu PPL**, **MMLU-subset**, **GSM8K**, and **HumanEval**.
     2. **`Gen-0 → Gen-1` (Sandbox 1 — Custom Symbolic DSL `ValenceDSL` + Wave-1 Domains):** Pure GRPO on a novel deterministic symbolic state-machine / rule language never seen in pretraining (graded rewards `0.2 / 0.5 / 1.0`) + 4 factual specialist domains -> Dual-KL promote into **Gen-1 Proton**, recycle Shell to `0%`.
     3. **`Gen-1 → Gen-2` (Sandbox 2 — Isolated Python Unit-Test Coding + Wave-2 Domains):** Pure GRPO with isolated `subprocess` Python unit-test verifier (syntax `0.2` / partial pass `0.5` / full+edge pass `1.0`) + 4 technical domains + JSON/CSV/shift hygiene stress test -> promote into **Gen-2 Proton** (with automatic zero-init `core_d_ff` expansion if needed), recycle Shell to `0%`.
     4. **`Gen-2 → Gen-3` (Sandbox 3 — Compositional `ValenceDSL + Python` Synthesis & Live Revision):** Compositional tasks requiring **native Gen-1 `ValenceDSL`** rules combined with **native Gen-2 Python** synthesis + live neuroplastic revision (`demyelinate_orbital` + 3-shot shift) -> promote into **Gen-3 Proton**, recycle Shell to `0%`.
   - **Head-to-Head Baselines:** Compare across all 3 waves against **Seq-LoRA**, **O-LoRA**, and **RAG + OOD Router** on retention, public suite preservation (MMLU/GSM8K/HumanEval), and compositional Sandbox-3 transfer.

### Step 3D — ValenceShell v2 / Native Paper & Release Freeze Gate
Freeze scope and publish the **ValenceShell v2 (Native)** technical report & open-source release once all three empirical pillars are complete with persisted artifacts:
1. **53.9M From-Scratch 6-Axis Proof** *(Complete — Step 3A)*,
2. **Multi-Generation Self-Growth (`Gen-0 -> Gen-1 -> Gen-2`) + Reversible Demyelination + Production GRPO RLVR** *(Complete — Step 3B)*,
3. **`Qwen3-1.7B` Core-Only Recurrent Upcycling across 3 Compositional Sandbox Generations on MMLU / GSM8K / HumanEval vs. Modern Continual Baselines** *(Step 3C)*.

---

## Appendix — Deferred Systems & Ecosystem Engineering (Post-Publication)

Valuable deployment capabilities intentionally deferred from the scientific critical path until after Step 3D:
- **Full Multimodal (Vision/Audio) Text-JEPA Side-Router** (Balestriero & LeCun, 2026) extending modality-agnostic routing beyond text/code/JSON into image and audio streams.
- **Portable Shells via Procrustes Conjugation (*Plato's Key* Migration):** Cross-backbone warm-start (`h_B ≈ mu_B + s * R @ (h_A - mu_A)` with rectangular semi-orthogonal / pseudoinverse $R^+$ when $d_A \neq d_B$, `W_down_B = (1/s) W_down_A R^+`, mean-shift bias compensation `b_B = b_A + W_down_A mu_A - W_down_B mu_B`, and `W_up_B = s R W_up_A`).
- **Asynchronous Multi-Tenant KV-Cache Serving** (versioned S-LoRA / Punica-style batched shell inference decoupled from background `sleep_consolidate`).
- **`10^4+` Domain HNSW/NVMe Offloading & Provenance-Tagged GDPR Unlearning.**
