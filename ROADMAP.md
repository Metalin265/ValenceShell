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
| **Adaptive Latent Resonance (Zero-CoT Depth Scaling + System-2→1 Sleep)** | **Active (`53.9M` A100 v3)** | FineWeb-Edu PPL drops monotonically `52.35 (R=1) -> 49.53 (R=2) -> 48.80 (R=4) -> 48.79 (R=6)` (`-3.56` PPL, zero CoT) and `R=4 -> R=1` `myelin_reflex_R1` cuts compute `4×` at `100.0%` acc; v3 A100 run (`4e1734d`) tests 3-stage depth curriculum + damped BPTT on `Ptr6`/`Mod13` + procedural RLVR. |
| **System-2→1 Workspace Reclamation & Generational Shell→Proton Growth** | **Next Milestone (Step 3B)** | Currently `sleep_distill_latent` frees `4×` inference compute and `ZoneRefining` shrinks spectral rank, but orbital slots remain occupied. Next milestone adds pure-Proton basal reflex distillation (freeing Core `down/up`) + **Generational Shell→Proton Promotion / Capacity Growth** (`Gen-0 -> Gen-1 -> Gen-2`) so filled Shells crystallize into a stronger Proton and recycle to `0%` occupied. |

---

## Phase 1 — ValenceShell v1 Publication (`main` — Complete)

- Frozen-hook 8-axis continual-learning proof-of-concept, 7-component leave-one-out ablation, cross-family verification (`Gemma-3-1B`, `Qwen2.5-3B`, `Gemma-4-E4B`), and `B=256` GPU latency scaling.
- Ready for arXiv publication on `main` (strictly isolated from v2/v3 development).

---

## Phase 2 — ValenceShell v2 Scale & Public Benchmark Verification (`v2-primitives` — Verified at 32B)

The 4-organ hook-attached **ValenceShell v2** core and its 6 standalone primitives are verified defect-free on `Gemma-3-1B-IT` and scaled to **`Qwen2.5-32B-Instruct`** (`4-bit` NF4 on A100-80GB: `100/100` MMLU exact $\alpha_0=1.0$, `1.0000` OOD AUROC, `85.0%` 5-domain retention vs. `20.0%` Seq-LoRA / `25.0%` O-LoRA). **No further hook-based side-projects will be added**; all core innovation moves forward in Phase 3 (`native/`).

---

## Phase 3 — Native ValenceShell (`Axis 9` — Primary Scientific Frontier, Active)

Transition from external hooks on frozen LLMs to a **co-trained, self-growing Native ValenceShell** ([`native/`](native/README.md)), structured in three disciplined, zero-bloat steps:

### Step 3A — From-Scratch `53.9M` 6-Axis Proof (Active, A100-80GB)
- Validate all 6 native axes cleanly on `preset_50m` (`51.5M` Proton + `2.4M` Shell [`4.38%`], `n_prelude=2, n_core=5, n_coda=1`, effective depth `8L -> 43L` @ $R \in [1, 8]$):
  1. Monotonic zero-CoT latent depth scaling (FineWeb-Edu PPL + curriculum-staged `Ptr6`/`Mod13` with damped BPTT),
  2. Co-trained vector-space isotropy + Cross-Prompt Resonant Core (`100%` paraphrase routing & entity-swap blocking),
  3. Zero-forgetting continual learning (`+0.0000` PPL drift) + zero-autograd local reflex plasticity,
  4. Query-agnostic mid-generation dynamic re-routing with Turn-1 isolation,
  5. Compact `0.14 MB` `TwoSignalCytokineGate` + `ZoneRefining` + `R=4 -> R=1` latent myelination,
  6. Procedural verifiable RLVR (`engram_dropout=1.0`, System-2 preserved).

### Step 3B — Workspace Reclamation & Generational Self-Growth (`Gen-0 -> Gen-1 -> Gen-2`, Next)
Built directly on our verified `53.9M` **Gen-0 Proton checkpoint** (`native_50m_proton_v3_latest.pt`, zero wasted re-pretraining!) **before** scaling to `1.5B`, keeping the design strictly minimal (no unnecessary biological complexity) and resolving the pre-3B architectural invariants in [`native/FAILURE_MODES_AND_INVARIANTS.md`](native/FAILURE_MODES_AND_INVARIANTS.md) (`FM-01`–`FM-06`, `FM-12`–`FM-16`):
1. **Reversible Reflexes & Safe Demyelination (`FM-01`–`FM-03`):**
   - Add high-entropy System-2 bailout on `myelin_reflex_R1` + `demyelinate_orbital()` (zeroing stale `reflex_down/up`, dropping `myelin=0.0`, replacing contradicted `episodic_buffer` entries by prompt prefix, and clearing stale Engram slots).
2. **Pure-Proton Basal `R=1` Reflex Distillation (Freeing Core System-2 Workspace, `FM-15`):**
   - Distill mastered System-2 (`R=4`) orbitals directly onto the **pure Frozen Proton `R=1` state** (`alpha=0` in Core) rather than as a residual on top of `orbitals[i]`'s `r=0` output. Gate Core `down/up` workspace reclamation strictly on **held-out unseen validation parity** (`acc_unseen_R1 >= acc_unseen_R4 - 0.02`, never training CE alone).
3. **Within-Generation Shell Growth + Cross-Generation `Shell -> Proton` Growth (`Gen-0 -> Gen-1 -> Gen-2`, `FM-14`, `FM-16`):**
   - **Within each generation:** Shell grows organically across distinct domains/skills via mitosis (`Orbital 0 -> 1 -> ... -> M`).
   - **Between generations (when Shell saturates):** Keep `embed_tokens + prelude + route_proj + lm_head + vacuum_*` **permanently frozen** (zero coordinate drift!), promote mastered Shell skills into `Core`/`Coda` via **Dual-KL Distillation** (`Teacher = Gen-g + mastered Shells`, anchored on base corpus + tiny per-skill coreset), and trigger zero-init Proton width/capacity growth (`d_ff` / Shell capacity scaling) whenever fixed-capacity promotion cannot stay lossless (`ΔPPL <= eps`, `skill_acc >= thresh`).
   - Re-calibrate `immune_gate` (with vacuum-subtracted `_extract_immune_record` fixing `FM-12`), recycle mastered Shell slots back to **empty (`0%` occupied)**, and send the stronger **`Gen-1` Proton** into a brand-new, harder **`Gen-2`** domain/sandbox wave.

### Step 3C — `1.5B` Core-Only Recurrent Upcycling & Real-World Sandbox (Post-3B)
- Once Step 3B proves clean multi-generation growth on `54M–150M`, scale via **`1.5B` Core-Only Recurrent Upcycling** (preferred over jumping prematurely to `3B` so multiple sandbox + promotion generations fit comfortably within a 20h/month A100 budget) and evaluate on real isolated coding/math sandboxes + public LLM benchmarks (MMLU, GSM8K, HumanEval).

---

## Appendix — Deferred Systems & Ecosystem Engineering (Post-Native)

Valuable deployment capabilities intentionally deferred from the scientific critical path until after Phase 3:
- **Modality-Agnostic Text-JEPA Side-Router** (inspired by Balestriero & LeCun, 2026) for routing dense code, JSON tool calls, and multimodal inputs without relying on early LLM hidden states.
- **Portable Shells via Procrustes Conjugation (*Plato's Key* Migration):** Cross-backbone warm-start (`h_B ≈ mu_B + s * R @ (h_A - mu_A)` with rectangular semi-orthogonal / pseudoinverse $R^+$ when $d_A \neq d_B$, `W_down_B = (1/s) W_down_A R^+`, mean-shift bias compensation `b_B = b_A + W_down_A mu_A - W_down_B mu_B`, and `W_up_B = s R W_up_A`).
- **Asynchronous Multi-Tenant KV-Cache Serving** (versioned S-LoRA / Punica-style batched shell inference decoupled from background `sleep_consolidate`).
- **`10^4+` Domain HNSW/NVMe Offloading & Provenance-Tagged GDPR Unlearning.**
