# ValenceShell Roadmap (Focused 3-Phase Plan)

> **Scope Note on v1:** **ValenceShell v1** (`main`) is a focused **proof-of-concept research prototype** validating stratified continual-learning principles across 8 controlled axes and 3 open-weights LLM families (`Gemma-3-1B`, `Qwen2.5-3B`, `Gemma-4-E4B`). Rather than layering endless hook-based side-projects onto small frozen models, our roadmap converges on **three decisive phases** leading directly to a co-trained **Native ValenceShell**.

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

## Phase 3 — Native ValenceShell (`Axis 9` — Primary Scientific Frontier)

Transition from external forward hooks on frozen pretrained LLMs to a **shell-native, co-trained architecture** — validated first as a **Mini-Native (`15M–30M`) causal Transformer prototype** on multi-step reasoning + continual rule-learning tasks before scaling to **`150M–300M`**:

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
