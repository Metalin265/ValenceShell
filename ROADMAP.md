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
| **Recurrent KV-Cache, State Halting, 128K YaRN & Multi-Modal Hardening** | **Solved (`native/`)** | Verified in [`native/bench_pre3c_hardening.py`](native/bench_pre3c_hardening.py) (**7/7 PASS**): bit-exact `from_hf_qwen3` (`0.00e+00`), exact-`R` KV-cache (`4.77e-07` @ `R=3`), `O(d)` latent halting (`FM-18`), official HF `128K` Dynamic YaRN (`0.00e+00`) + chunked prefill, streaming `O(d²)` vacuum (`2.53e-07`), `FM-11..13` Sybil-proof hygiene (`4/4` clean novel, `2/2` JSON/CSV, `3/3` junk, 3-shot shift), scale-invariant geometry/VRAM/relative-PPL adaptation (`max_ppl_rel_drift=0.08`, μP LR, `tasks_per_round="auto"`, `steps="auto"`, `coreset_per_orbital="auto"`). |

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

### Step 3C — Systems Hardening & `Qwen3-1.7B` v2.2 Periodic Multi-Wave Self-Growth (`Gen-0 -> Gen-11` + TR `Gen-12/13`)
1. **Pre-1.7B Systems, 128K YaRN & Scale-Invariant Adaptation (Complete — Verified `7/7` in `bench_pre3c_hardening.py`):**
   - Exact-`R` `RecurrentKVCache` (`FM-17`), `O(d)` latent-state convergence halting (`FM-18`), official HF `128K` Dynamic YaRN + 4096-tok chunked prefill, streaming `O(d²)` vacuum + `M=1` merge + `FM-09` strided scan + `FM-11..13` Sybil-proof hygiene.
   - Zero model-size cherry-picking: `from_hf_qwen3()` auto-derives layer split, `branch_rank = d_model // 16`, and enables **Dynamic On-Demand Orbital Growth (`auto_grow_orbitals=True`)**; wave-scaled organic `GROWTH_SCHEDULE = (d_ff//6, d_ff//3, d_ff//2)` (`1024/2048/3072` = `+100.7M -> +201.3M -> +302.0M` on 1.7B; always trying `+0` first, then `(2048, 3072)` for 3-gen Periods `P1..P3` and `(1024, 2048, 3072)` for 1–2-gen sleeps `P4..P5`), OOM-safe `MAX_CORE_DFF`, μP width-scaled `PROMOTE_LR`, scale-invariant relative PPL gate (`max_ppl_rel_drift = 0.08`), `tasks_per_round="auto"`, `steps="auto"`, `coreset_per_orbital="auto"`, and `max_eps_per_orbital=None`.
2. **`Qwen/Qwen3-1.7B` v2.2 5-Period Multi-Wave Consolidation Curriculum ([`native/colab_a100_step3c_qwen3_1_7b.ipynb`](native/colab_a100_step3c_qwen3_1_7b.ipynb), `CKPT_PREFIX="v4"`, reuses `v3_gen0_*`):**
   - Prior v2.1 per-generation sleep (`Gen-0..Gen-7`) surfaced single-wave R=2 style drift (`Gen-5` IFEval `72% -> 56%`) and flat-coreset squeeze (`Gen-7` PPL `16.868 -> 17.320`, MBPP `47.9% -> 37.5%`). **v2.2** replaces 13 single-wave sleeps with **5 balanced Period sleeps (`PERIOD_SLEEP_GENS = {3, 6, 9, 11, 13}`)** + **Stratified Coreset Replay** (`(ids, pl, "g{gen}_o{oid}")`, `min(micro, macro)` gating & round-robin replay) + **28th held-out axis `HumanEvalFix-Test` (`44` disjoint `_hef_perm[120:]` tasks)**:
     - **5-Period Multi-Wave Consolidation (`TARGET_GEN = 3` for `FAST_SMOKE`, `6` default covering Periods 1–2, `11` EN peak, `13` EN+TR):**
       - **Period 1 (`Gen-1..3`, sleep at `Gen-3` — ~1,137 tasks + Isolated Wiped Audits):**
         - **Gen-1 (Math & Logic — 296):** `GSM8K-Train` (256) + `Boolean Logic` (40)
         - **Gen-2 (Core Code — 374):** FULL `MBPP-Train` (374)
         - **Gen-3 (Natural Sciences — 467 + Isolated Audits):** `ARC-Challenge-Train` (240) + `SciQ-Train` (160) + `SciCode` (60) + 7 STEM reference docs + Isolated Wiped Audits (`FM-11..13`, Live Revision, All-6-Primitives) on `Gen-3` P1 pure Proton
       - **Period 2 (`Gen-4..6`, sleep at `Gen-6` — ~542 tasks):**
         - **Gen-4 (Constraints, Epistemic Calibration & Agentic Tools — 157):** `IFEval` (60) + 60/40 Medium-Hard `Epistemic Calibration` (60) + `SQLite/JSON Tools` (24) + Real STEM+Python `Compositional` (12)
         - **Gen-5 (SWE Debugging & Algo — 246):** `HumanEvalFix` (120) + pre-2024 `LeetCode-Train` (120) + Multi-Skill (6)
         - **Gen-6 (ML & Finance — 139):** `TAT-QA-Train` (120) + ML/Finance/Stdin Algo code (16) + Docs
       - **Period 3 (`Gen-7..9`, sleep at `Gen-9` — ~813 tasks):**
         - **Gen-7 (2D Spatial & Planning — 167):** Programmatic `2D Grid` (80, 60% hint-free) + `Blocks-World Planning` (80) + Grid Code (5) + Docs
         - **Gen-8 (Law & Causality — 267):** `CaseHOLD-Train` (160) + `SuperGLUE COPA-Train` (100) + Defeasible/Game Code (5) + Docs
         - **Gen-9 (Medicine, Psych/ToM & Multilingual — 379):** `MedQA-USMLE-Train` (160) + `SocialIQA-Train` (120) + disjoint-language `Belebele` (80) + DSM/Clinical/Lang (15) + Docs
       - **Period 4 (`Gen-10..11`, sleep at `Gen-11` — ~474 tasks, EN Peak):**
         - **Gen-10 (Pragmatics, Irony, Creative & Visual UI — 179):** `Sarcasm-Train` (120, CoT) + `Pragmatics` (16, CoT) + `Creative Anti-Slop` (24) + `Visual SVG/HTML` (16) + Docs
         - **Gen-11 (Pure Deep Reasoning Amplifier — 295):** `qwedsacf/competition_math` Level 1–4 exact-rational `\boxed{}` (160, `768 tok/8`) + `WildEval/ZebraLogic` CSP deduction (120, `768 tok/8`) + 12 Deep Algorithmic Solvers + OpenStax Calculus/Algebra Handbook
       - **Period 5 (`Gen-12..13`, sleep at `Gen-13` — Turkish Specialization & Official TÜBİTAK `BILGEM-AI` Held-Out Evaluation, Cell 10):**
         - **Turkish-aware BM25 & Verifiers:** Locale-exact `İ/ı` casing, Unicode + 5-char agglutinative stemming (`DomainHandbook(..., lang="tr")`), bilingual `verify_mcq_letter` (`Cevap:`/`Yanıt:`), Turkish `1.250,50 TL` numeric parser (`parse_tr_number`/`grade_tr_number`), `run_tr_ifeval_verifier` (Turkish abbreviations + anti-slop), and `grade_tr_omniscience` (anti-hallucination for fake statutes).
         - **Gen-12 (Turkish Core, History & Reasoning — ~516 tasks):** `Alaeddin/wikipedia-turkish` + Turkish History/Grammar Handbook + `turkish-db/turkish-grammar-mmlu` (140) + `malhajar/mmlu_tr-v0.2` `validation` (120) + curated Türk Tarihi MCQ (36) + `ituperceptron/turkish-math-186k` exact-rational (120) + `TR-IFEval-Train` (60) + official double-negation/exception logic (40).
         - **Gen-13 (Expanded Turkish Applied — ~488 tasks):** `hasankursun/turkish-legislation-corpus` (`mevzuat.gov.tr`) + `Alaeddin/wikipedia-turkish` + `Turkish-NLI/legal_nli_TR_V1` (120) + `malhajar/mmlu_tr-v0.2` Law/Medicine/Finance/Management `validation` (140) + Turkish→Python & Law/Tax/Finance *Rules-as-Code* (48) + Turkish Enterprise `1.250,50 TL` Financials / SQLite / JSON Tools (48) + `TR-Epistemic` 60/40 fake-statute traps (60) + Turkish Idioms/Irony/Cultural Context (48) + `LongCtx-TR` contracts (24).
         - **Zero-Contamination Held-Out Turkish Eval (`eval_turkish_suite`, 10 axes alongside all 28 English axes):** `BILGEM-AI/ARC-Challenge-TR`, `BILGEM-AI/GSM8K-TR`, `BILGEM-AI/Hellaswag-TR`, `BILGEM-AI/PIQA-TR`, `AYueksel/TurkishMMLU` (`All/test` + separate `History`), disjoint `facebook/belebele` `tur_Latn`, `TR-IFEval-Unseen` (24), `TR-Omniscience-Unseen` (30), `TR-Fin/SQL/Tool-Unseen` (20), and `TR-Wiki-PPL` (`skip_rows=55000`).

### Step 3D — ValenceShell v2 / Native Paper & Release Freeze Gate
Freeze scope and publish the **ValenceShell v2 (Native)** technical report & open-source release once all three empirical pillars are complete with persisted artifacts:
1. **53.9M From-Scratch 6-Axis Proof** *(Complete — Step 3A)*,
2. **Multi-Generation Self-Growth (`Gen-0 -> Gen-1 -> Gen-2`) + Reversible Demyelination + Production GRPO RLVR** *(Complete — Step 3B)*,
3. **`Qwen3-1.7B` 11-Generation Real-World Self-Growth across 28 Held-Out Axes (A100-80GB; plus optional post-`Gen-11` Turkish `Gen-12/13` continuation)** *(Step 3C — Running Next)*.

---

## Appendix — ValenceShell v3 Roadmap & Deferred Production Scaling (Post-Step-3D)

High-value scaling and deployment upgrades intentionally deferred until v2's dense 10-generation empirical results are persisted (avoiding premature complexity and confounding variables during Step 3C):
- **Sparse MoE Proton Expansion (50+ Generation Lifelong Scaling):** Convert generational `+100M` FFN expansions into sparse Proton experts (with aux load-balancing & zero-init gating) so a model growing to `7B–15B+` total knowledge over 30–50+ generations retains `~2B` active-parameter inference speed and VRAM.
- **Multi-Shell Compositional Routing (`top_k > 1`):** Enable pre-sleep live blending of multiple active Valence Shells with cross-orbital interference regularization for zero-sleep real-time assistants (not needed in generational sleep cycles where composition happens cleanly inside the Proton).
- **Optional Subjective Reward / VLM Judge Layer:** Pair deterministic GRPO verifiers with an optional VLM/preference judge strictly for aesthetics-heavy and subjective axes (e.g., visual frontend craft, literary voice) where unit tests only check structural validity.
- **Cryptographic / Trust-Weighted Source Provenance for Cytokine Hygiene:** Layer external source reputation / cryptographic attestation above `TwoSignalCytokineGate` to defend against coordinated multi-source (`3+` distinct `source_id`) disinformation campaigns.
- **Low-VRAM / Edge Sleep Consolidation & Multimodal Prelude Extension:** Memory-efficient (quantized / LoRA-factored) sleep promotion for consumer GPUs plus **Full Multimodal (Vision/Audio) Text-JEPA Side-Router** (Balestriero & LeCun, 2026) and extensible modality adapters without breaking `FM-14` text coordinate invariance.
- **Portable Shells via Procrustes Conjugation (*Plato's Key* Migration):** Cross-backbone warm-start (`h_B ≈ mu_B + s * R @ (h_A - mu_A)` with rectangular semi-orthogonal / pseudoinverse $R^+$ when $d_A \neq d_B$, `W_down_B = (1/s) W_down_A R^+`, mean-shift bias compensation `b_B = b_A + W_down_A mu_A - W_down_B mu_B`, and `W_up_B = s R W_up_A`).
- **Asynchronous Multi-Tenant KV-Cache Serving** (versioned S-LoRA / Punica-style batched shell inference decoupled from background `sleep_consolidate`) & **`10^4+` Domain HNSW/NVMe Offloading with Provenance-Tagged GDPR Unlearning.**
- **Post-Gen-11 Held-Out External Benchmarks & Personality Alignment Backlog:**
  - **`MATH-500` (Strictly Held-Out Post-Gen-11 Eval):** Evaluate finished `Gen-11` Proton on the official 500-problem `MATH-500` test subset (never trained on; Gen-11 trains strictly on `competition_math` `split="train"`).
  - **Custom Brand Personality Profile (`AA-PersonalityBench`, Post-Gen-11 Style Layer):** After deterministic RLVR finishes, add an optional lightweight DPO / Shell style layer shaping the 8 AA-PersonalityBench axes (*High Transparency, High Organization, High Conviction / Low Sycophancy, Ultra-Low Slop, Crisp Concision*).
  - **Recurrent Disagreement & Semantic-Entropy Epistemic Calibration (Post-Gen-11 / v3):** Avoid naive token-1 entropy cutoffs (which misfire on valid phrasing synonyms like *"Alexander"* vs *"Fleming"* and on creative writing). Instead, leverage ValenceShell's native **latent-step disagreement (`R=1` vs `R=2..4`) + multi-sample semantic consistency** to calibrate an epistemic transparency Shell that abstains on genuinely uncertain factual queries without collapsing into 100% refusal or hurting creative diversity.
  - **False-Premise Detection, Step-Error Critique & Anti-Sycophancy (`4B/8B+` / v3):** Beyond factual abstention (`Omniscience`), split user-error handling into two tracks for larger backbones without spending a separate dense generation: (1) mix `15–20%` deterministic **False-Premise & Step-Error Critique RLVR** tasks (identifying invalid premises or the first faulty step in a user-provided math/code/legal argument and stating the corrected result) into `Gen-4` (Epistemic) and `Gen-11` (Deep Reasoning) to sharpen internal verification circuits; (2) address conversational **Anti-Sycophancy** (resisting false user framing) inside the post-RLVR `AA-PersonalityBench` *High Conviction / Low Sycophancy* style layer.
  - **Multi-Turn Stateful Enterprise Operations (`EnterpriseOps-Gym-AA`, v3):** Extend RLVR from single-turn verifiers to containerized multi-turn stateful tool-use episodes (164 SQL tables, 512 enterprise tools across ITSM/HR/CSM/Email/Drive with outcome-based DB state verification).
  - **Research-Grade Frontier Physics (`CritPt`, v3 `14B–32B+` Scale):** Reserve unpublished research-level physics problems (`CritPt`) for larger `14B–32B+` ValenceShell backbones where `pass@8 > 0` provides real GRPO signal.
  - **Gen-1..Gen-3 Budget Parity (Done in Notebook):** `Gen-1` `logic_grpo` (`6->8` rollouts), `Gen-2` `mbpp_grpo` (`256->320`), `Gen-3` `arc_grpo` & `sciq_grpo` (`384/6->512/8`), and `sci_grpo` (`192/6->256/8`) are now upgraded in `colab_a100_step3c_qwen3_1_7b.ipynb` for all future from-scratch runs (`4B/8B`/paper reproductions).
- **RLVR v2.1 Bio-Inspired Core (Implemented in `native/valenceshell_native.py` — Post-`Gen-11` / Future Runs) & Conservatively Deferred Large-Scale RLVR (`v3`):**
  - *Implemented now (intended for `1.7B+` continual RLVR runs; not yet empirically benchmarked at `7B–70B+`):*
    1. **ZPD Adaptive Rollouts (`adaptive_zpd_rollouts`):** Probes `G_probe` rollouts first, stopping early on mastered (`K/K`) or repeat dead-wall (`0/K` with zero reward variance; requires 2 prior zero-variance rounds when no repair/SCD fallback is configured) tasks and expanding only informative or first-time tasks with pure stochastic Stage-2 rollouts (`include_greedy=False`).
    2. **Cerebellar Error-Driven Self-Repair (`repair_prompt_fn`):** Feeds sanitized verifier diagnostics (omitting assert literals, raw `KeyError`/custom exception messages, expected SQL rows, target JSON values, and goal stacks) into a bounded self-correction pass whose passing outputs enter `scd_buffer` for closed-book KL-tethered distillation and final closed-book greedy verification.
    3. **Prefix-Divergence Credit Assignment (`prefix_credit_assignment`):** Attenuates negative advantages on shared longest-common-prefix tokens matching a passing rollout while preserving full penalty weight on premature EOS stops.
    4. **Free `PASS/FAIL` Self-Verification (`self_verify_prompt_fn`):** Trains a strictly 50/50-balanced, KL-tethered internal-critic signal from mixed pass/fail rollout pairs (running after solver SFT anchor updates, deduplicated, up to 4 pairs / 8 episodes scaled as `solved // 16` ≈ `≤ 12.5%` of solver episodes; skipped when `solved < 16`).
    5. **Synchronous Hippocampal Contrastive Replay (`contrastive_replay_*`):** Caches high-contrast GRPO groups with their Frozen-Proton `ref_lp` values for bounded off-policy reuse (`max_age=2`, advantage damping `0.75`, clipped `ref_kl_k3` importance weight, isolated from per-round on-policy `target_kl` early stopping).
  - *Conservatively deferred to `v3` (`8B–70B+` & multi-GPU clusters):*
    - **Multi-GPU Asynchronous Actor–Learner Rollout/Train Decoupling:** Decouple long-CoT (`8k–16k` tok) generation workers from learner GPUs over the `ContrastiveReplayBuffer` interface to eliminate long-tail straggler idle time on `8+` GPU clusters (cannot be exercised or verified on a single A100).
    - **Execution-Grounded Saturation Scaffolding & Proposer–Solver Self-Play:** Defer free-form proposer–solver co-evolution until `7B–70B+` models saturate real-world datasets (`>= 90%` solved), strictly anchored to execution-grounded verifiers (Python/SymPy/Lean/simulator computes ground truth) to avoid `1.7B` self-poisoning and reward hacking.
    - **High-Entropy Fork Tree/Vine Branching:** Upgrade prefix-divergence credit weighting into dynamic mid-chain KV-fork branching once CoT horizons scale to `4k–16k` tokens.
