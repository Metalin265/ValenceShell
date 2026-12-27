# ValenceShell Roadmap (Focused 3-Phase Plan)

> **Scope Note on v1:** **ValenceShell v1** (`main`) is a focused **proof-of-concept research prototype** validating stratified continual-learning principles across 8 controlled axes and 3 open-weights LLM families (`Gemma-3-1B`, `Qwen2.5-3B`, `Gemma-4-E4B`). Rather than layering endless hook-based side-projects onto small frozen models, our roadmap converges on **three decisive phases** leading directly to a co-trained **Native ValenceShell**.

---

## Current Maturity Matrix (What Is Solved vs. Still PoC / Untouched)

To prevent scope drift and keep every claim grounded in persisted artifacts, this table tracks the exact status of every ValenceShell axis as of `v2-primitives` (`Qwen2.5-32B-Instruct` A100 & `Gemma-3-1B-IT` verified):

| Capability / Axis | Status | Grounded Reality & Remaining Gap |
| :--- | :---: | :--- |
| **Photoelectric Routing & $\alpha_0$ Vacuum Gate (`WorkFunctionRouter`)** | **Mostly Solved** | `100/100` exact $\alpha_0 = 1.0000$ on public MMLU-100 and `1.0000` AUROC on `32/32` general + code/JSON OOD at **32B** (`Qwen2.5-32B-Instruct`). *Remaining gap:* 1 spherical centroid per multi-question domain leaks syntax-identical entity swaps (`0.7188` AUROC at 32B vs. `1.0000` for per-fact vector lookup on the exact same L20 vectors). |
| **Single-Pool Myelinated Orbitals & In-Place Demyelination** | **Solved** | Replaced v1 `branches` + `sub_cores` + weight copying with 1 unified pool; verified with organic myelination + sibling rescue on both 1B and 32B (`85.0%` 5-domain retention vs. `20.0%` Seq-LoRA / `25.0%` O-LoRA at 32B). |
| **Zero-Regex Epistemic Hygiene (`TwoSignalCytokineGate`)** | **Solved** | `3/3` junk rejected, 1-shot contradiction blocked, paraphrased 3-shot shift adopted on 1B & 32B. *Optimization note:* dense `(d, d)` `W_8_24` takes `100 MB` at `d = 5120` (can be low-rank factored `~3×` smaller). |
| **Context-Bound Semantic Engram (`SimHashEngramMemory`)** | **Solved** | Per-orbital 4D SimHash tables hold `0.000000` general-OOD leak across `10→1,000` domains (vs. `100%` false boost on v1 global bigram Bloom). |
| **Spectral Sleep Consolidation (`ZoneRefiningConsolidator`)** | **Mostly Solved** | Cuts unit-norm orthogonal-subspace poison from `100%` (`HuberIRLS`/`KNN`) to `13.9–33.3%` while purifying clean Gemma-3 buffers; verified on decision+answer tokens in v2. |
| **Low-VRAM Local Plasticity (`DendriticPlasticBlock`)** | **Standalone Only** | Verified `43.4×` memory reduction standalone, but **not yet wired** into `valenceshell_v2.py` (which still uses standard backprop through upper frozen layers). |
| **Continuous Vector-Space Whitening & Sub-Prototype Geometry** | **Solved in `native/` (Mini-Native)** | Replaced flat 40-sentence whitening + 1 centroid with SVD **Vacuum Subspace Projection** + **multi-prototype Yukawa balls** in `native/valenceshell_native.py`, jumping template-matched entity-swap blocking to **`12/12 (100.0%)` / `AUROC = 1.0000`** on Mini-Native (pending real-text GPU scaling). |
| **Autonomous RLVR / Verifiable Sandbox Apprenticeship (Axes 6–7)** | **Still v1 PoC** | Untouched since v1's 4-action `Mini-VendingBench`; real manual + isolated coding/math sandbox RLVR & context distillation is not yet built. |
| **Mid-Generation Dynamic Re-Routing (Lifting `T=1` Lock)** | **Untouched** | Routing still locks on the initial prompt vector; long CoT and multi-turn agent trajectories cannot switch orbitals mid-rollout yet. |
| **Adaptive Latent Resonance (Latent Thinking + Myelinated Halting)** | **Prototype Verified (`native/`)** | Verified end-to-end on `0.69M` Mini-Native CPU (`R=1 -> R=4` zero-CoT lift `45.0% -> 97.5%` easy / `0.0% -> 32.5%` deep, `0.0%` Proton forgetting across 3 domains, `R=4 -> R=1` `myelin_reflex_R1` sleep distillation at `100.0%` acc) + `preset_1b()` (`1,032.2M` params, `56L` eff. depth) audited; GPU `15M–30M` / `1B` upcycling next. |

---

## Phase 1 — ValenceShell v1 Publication (`main` — Complete)

- Frozen-hook 8-axis continual-learning proof-of-concept, 7-component leave-one-out ablation, cross-family verification (`Gemma-3-1B`, `Qwen2.5-3B`, `Gemma-4-E4B`), and `B=256` GPU latency scaling.
- Ready for arXiv publication on `main` (strictly isolated from v2/v3 development).

---

## Phase 2 — ValenceShell v2 Scale & Public Benchmark Verification (`v2-primitives` — Active)

The 4-organ hook-attached **ValenceShell v2** core (`WorkFunctionRouter`, `MyelinatedOrbital`, `SimHashEngramMemory`, `TwoSignalCytokineGate` + `ZoneRefiningConsolidator`) and its 6 standalone primitives are verified defect-free on `./gemma-3-1b-it`. **No further small-model hook complexity will be added here**; Phase 2 consists strictly of decisive GPU validation via [`v2/colab_v2_scale_and_benchmarks.ipynb`](v2/colab_v2_scale_and_benchmarks.ipynb):

1. **Larger Backbone Scaling (`7B–32B`, `bf16` & `4-bit` NF4):**
   - Verify depth-proportional hook invariance, `fp32` shell overhead (`< 1%` VRAM), exact $\alpha_0 = 1.0000$ Frozen-Proton fallback, organic myelination + demyelination bailout, and capacity-full orbital merging on `14B–32B` open-weights backbones (e.g., `Qwen2.5-14B/32B-Instruct`, `Gemma-2-27B`).
2. **Standard Public Benchmarks & Head-to-Head Modern Baselines:**
   - **MMLU Proton-Integrity Audit (`100+` questions):** Verify exact `0.0%` general-knowledge degradation post-learning.
   - **Multi-Domain Continual Stream & Expanded OOD Audit (`N=48+` probes):** Direct comparison against **Sequential LoRA**, **Orthogonal Continual LoRA (O-LoRA)**, and **RAG + Whitened Cosine/OOD Router** on retention, general-knowledge drift, 1-shot poison resistance, and decode latency.

---

## Phase 3 — Native ValenceShell (`Axis 9` — Primary Scientific Frontier, Active)

Transition from external forward hooks on frozen pretrained LLMs to a **shell-native, co-trained architecture** — validated locally on **Mini-Native (`0.69M` CPU)** in [`native/`](native/README.md) before GPU scaling to **`15M–30M` (from scratch)** and **`1B` (`preset_1b()`, `1,032.2M` params, `56L` effective depth @ $R=8$ via recurrent upcycling)**:

1. **Adaptive Latent Resonance Core (*Recurrent Depth + Myelinated Halting*):**
   - Inspired by depth-recurrent transformers (*Huginn*) and continuous latent thought (*COCONUT*), structure the Native Proton as **Prelude → Recurrent Resonance Core ($R \in [1, 8]$ continuous latent cycles) → Coda**.
   - **Myelinated (`System 1`) orbitals** halt at $R = 1$ (single-pass instant reflex, zero extra compute), while **novel, uncertain, or multi-orbital (`HybridOrbitalLayer`) queries** resonate silently in continuous vector space for $R = 4\text{–}8$ steps before emitting the first token.
   - **Sleep Distillation (*System 2 → System 1*):** Offline consolidation crystallizes converged multi-step latent trajectories ($R = 6$) into $R = 1$ myelinated reflexes.
2. **Co-Trained Native Primitives:**
   - Integrate `WorkFunctionRouter` (eliminating early-layer chat-template hijack natively), `HybridOrbitalLayer` (co-adapted `SO(r)/SO(k)` pre-activation hybridization), `SimHashEngramMemory`, and optional `DendriticPlasticBlock` local updates directly inside transformer blocks.
3. **Verifiable Sandbox Apprenticeship (RLVR + Context Distillation):**
   - Supply domain manuals inside an isolated verifiable coding/math sandbox (**deterministic sandbox isolators + Frozen-Proton Auditor**), letting the Latent Resonance Core iterate via verifiable rewards and crystallize verified multi-step trajectories into specialist orbitals without keeping manuals in context.

---

## Appendix — Deferred Systems & Ecosystem Engineering (Post-Native)

Valuable deployment capabilities intentionally deferred from the scientific critical path until after Phase 3:
- **Modality-Agnostic Text-JEPA Side-Router** (inspired by Balestriero & LeCun, 2026) for routing dense code, JSON tool calls, and multimodal inputs without relying on early LLM hidden states.
- **Portable Shells via Procrustes Conjugation (*Plato's Key* Migration):** Cross-backbone warm-start (`h_B ≈ mu_B + s * R @ (h_A - mu_A)` with rectangular semi-orthogonal / pseudoinverse $R^+$ when $d_A \neq d_B$, `W_down_B = (1/s) W_down_A R^+`, mean-shift bias compensation `b_B = b_A + W_down_A mu_A - W_down_B mu_B`, and `W_up_B = s R W_up_A`).
- **Asynchronous Multi-Tenant KV-Cache Serving** (versioned S-LoRA / Punica-style batched shell inference decoupled from background `sleep_consolidate`).
- **`10^4+` Domain HNSW/NVMe Offloading & Provenance-Tagged GDPR Unlearning.**
