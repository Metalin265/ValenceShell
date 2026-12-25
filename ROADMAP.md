# ValenceShell Roadmap (v2 & Research Frontier)

> **Scope Note on v1:** **ValenceShell v1** is an intentionally focused **proof-of-concept research prototype** validating the core stratified continual-learning principles across 8 controlled axes and 3 open-weights LLM families (`Gemma-3-1B`, `Qwen2.5-3B`, `Gemma-4-E4B`). It is **not** yet a drop-in production deployment framework—several components (such as discrete-menu immediate-reward RL in `Mini-VendingBench`, 40-sentence flat whitening, and single-prompt decoding locks) were kept minimal by design to isolate mechanisms cleanly for the v1 paper.

This roadmap documents known v1 boundaries and concrete architectural, evaluation, and systems milestones prioritized across three stages: **`[v2.0 — Immediate]`**, **`[v2.x — Systems & Research]`**, and **`[v3 / Axis 9 — Frontier]`**.

---

## Track 1 — Routing Geometry, Auto-Calibration & Long-Context Composition

1. **Coarse-to-Fine Local Whitening, Auto-Calibration & Modality-Agnostic Text-JEPA Side-Router** `[v2.0 — Immediate]` / `[v2.x — Systems & Research]`
   - *v1 boundary:* Flat global All-but-the-Top whitening (`m=5` PCs on a 40-sentence calibration pool) cleanly separates distinct domains, yet autoregressive LLM hidden states remain polluted by syntactic/surface nuisance variables; dense clusters of thousands of near-duplicate real-world sub-domains (e.g., overlapping corporate policies or API versions) can crowd a single global cosine space; and dense code blocks, JSON tool calls, or multimodal tokens degrade chat-template margin detection and surface bigram Engram signals.
   - *v2.0 direction:* Expand calibration to multi-thousand multilingual corpora, add two-stage **coarse-to-fine local whitening** (cluster-local mean/PC subtraction computed without online router gradient updates, preserving a drift-free coordinate anchor) paired with multi-layer (early lexical + mid semantic) readouts, and run **hyperparameter sensitivity sweeps & data-driven auto-calibration** for key thresholds (OOD margin, Pauli margin, hardening thresholds) so hook-based v2 does not rely on hand-tuned constants.
   - *v2.x direction:* Explore replacing or augmenting the LLM mid-layer router hook with a compact, **frozen Text-JEPA side-encoder** (~109M params, inspired by Balestriero & LeCun, 2026) strictly for routing keys `K`, ART novelty, and OOD calibration—enabling paraphrase/cross-lingual invariance and **modality-agnostic routing** across natural language, structured code, JSON tool calls, and multimodal inputs while eliminating chat-template hijack and decoupling router coordinates from the generative backbone.

2. **Dynamic Mid-Generation Routing (Lifting the `T=1` Lock)** `[v2.x — Systems & Research]`
   - *v1 boundary:* Locking single-token decoding (`T=1`) to the initial prompt vector `p` prevents template-suffix hijack on short Q&A, but prevents switching active branches mid-rollout during 2,000-token chain-of-thought or multi-stage agent trajectories.
   - *v2.x direction:* Periodic sliding-window re-routing during generation gated by semantic-shift triggers and uncertainty spikes.

3. **Beyond `Top-2` Multi-Branch Interaction & Long-Document Pooling** `[v2.x — Systems & Research]`
   - *v1 boundary:* Global mean-pooling over very long prompts dilutes localized cues, and `Top-2` selection + two-hop clause decomposition limits simultaneous synthesis across 5–10 interacting domain constraints.
   - *v2.x direction:* Segment/attention-weighted key pooling and adaptive `Top-k` activation with orthogonal subspace composition.

---

## Track 2 — Production Serving, Scale, Security & Migration

4. **Asynchronous Frozen Serving & Multi-Turn KV-Cache Consistency** `[v2.x — Systems & Research]`
   - *v1 boundary:* Live inference providers require immutable batched weights for high GPU throughput; mutating shell weights between turns also invalidates cached KV states from earlier turns.
   - *v2.x direction:* Separate **frozen multi-tenant shell serving** (e.g., S-LoRA / Punica-style batched execution of versioned shell snapshots) from **asynchronous background consolidation** (`sleep_consolidate`), with explicit shell-version tags for safe KV-cache invalidation or prefix recomputation.

5. **Ultra-Large Branch Banks (`10^4+` Domains), Dynamic Engram & Bounded Replay Drift** `[v2.x — Systems & Research]`
   - *v1 boundary:* Active GPU scaling is verified up to `B=256` branches (`1.019×–1.032×` decode latency), the 2-hash bigram Engram table uses a fixed slot budget (`1024–4096`) that can saturate over months of ingestion, and repeated Functional Replay Merges under a fixed episodic replay budget risk cumulative compression drift (*silent forgetting*) across hundreds of sequential domains.
   - *v2.x direction:* Keep lightweight routing keys + ANN index (HNSW/FAISS) on GPU while streaming `Top-k` branch weights from CPU RAM/NVMe; introduce dynamically resizable or semantic-codebook Engram tables; and bound long-horizon merge drift via stratified rehearsal quotas and importance-weighted consolidation schedules beyond fixed `neutron_evict_idle` thresholds.

6. **Adversarial & Privacy Hardening (Coordinated Attacks, Early Crystallization & Unlearning)** `[v2.x — Systems & Research]`
   - *v1 boundary:* A 3-confirmation quarantine blocks accidental 1–2 shot lies, yet a coordinated attacker could submit 3 identical lies or trigger 3 deliberate shocks to force a JIT-bailout denial-of-service on a healthy Neutron; crystallized System 1 rules can also miss subtle edge-case shifts; and repeated replay merges complicate provable data deletion (GDPR unlearning).
   - *v2.x direction:* Source-trust / rate-limited confirmation gates for quarantine & JIT bailout; calibrated confidence-margin triggers to re-wake System 2 on subtle edge cases; and provenance-tagged modular branches for verifiable unlearning.

7. **Portable Shells via Procrustes Conjugation (*Plato's Key* Migration)** `[v2.x — Systems & Research]`
   - *v1 boundary:* Shell weights, whitener statistics, and Engram projections are tied to a specific frozen Proton's hidden dimension and tokenizer (*backbone lock-in*).
   - *v2.x direction:* Leverage closed-form affine alignment between frozen LLMs (`h_B ≈ mu_B + s * R @ (h_A - mu_A)`, inspired by Stanford Hazy Research's *Plato's Key*, where `R` is orthogonal when `d_A == d_B` or a rectangular semi-orthogonal / ridge projection with pseudoinverse `R^+` when `d_A != d_B`) to zero-shot warm-start branch keys and bias-compensated low-rank bottlenecks across backbone upgrades:
     - `k_B = R @ k_A`
     - `W_down_B = (1 / s) * W_down_A @ R^+` (reduces to `R.T` when `R` is square orthogonal)
     - `b_B = b_A + W_down_A @ mu_A - W_down_B @ mu_B` *(mean-shift compensation)*
     - `W_up_B = s * R @ W_up_A` *(bias-free residual output)*
     followed by brief episodic-replay alignment rounds (`sleep_consolidate`) instead of retraining accumulated shells from scratch.

---

## Track 3 — Public Benchmarks, Verifiable Sandbox Apprenticeship & Native ValenceShell

8. **Public Benchmark Breadth, Modern Baselines & 32B–70B Verification** `[v2.0 — Immediate]`
   - Complement v1's zero-contamination synthetic suites with standardized public continual-learning benchmarks (e.g., TRACE, 100+ question MMLU Proton-integrity audits, full long-horizon tool-use VendingBench) and direct comparisons against modern baselines including **RAG + OOD/Embedding Router**, task-routed continual LoRA (**O-LoRA / InfLoRA**), and memory-based model editors (**GRACE / WISE**).
   - Verify hook scaling on 32B–70B backbones paired with activation-checkpointed or forward-gradient shell updates to keep online backprop VRAM bounded.

9. **Documentation + Verifiable Sandbox Apprenticeship (Real Autonomous RLVR)** `[v2.x — Systems & Research]`
   - *v1 boundary:* Autonomous reward-only learning in v1 (`Mini-VendingBench`) was intentionally kept simple (4 discrete actions, immediate scalar net profit) as a minimal proof of concept—far simpler than open-ended real-world skill acquisition.
   - *v2.x direction:* Build a robotics-style **manual + verifiable simulator apprenticeship** pipeline on top of a standard pretrained Frozen Proton: supply domain documentation (e.g., C++/Python reference manuals) inside an isolated verifiable coding/tool sandbox (compiler + hidden LeetCode-style unit tests), let System 2 iterate via verifiable rewards (RLVR) protected by **deterministic sandbox isolators** (read-only test harness, process/network isolation) **paired with the Frozen-Proton Auditor** against subtle reward/test-tampering hacks, and crystallize verified multi-step trajectories into specialist domain branches *without* keeping the documentation in context (**context distillation** + `engram_dropout`), scaling cleanly to open-ended action spaces and delayed credit assignment.

10. **Axis 9 — Native ValenceShell & Progressive Shell Solidification** `[v3 / Axis 9 — Frontier]`
    - Transition from external forward-hook attachment to a **shell-aware Proton** (`150M–300M` prototype via continual streaming mid-training or from-scratch co-training, optionally leveraging a clean JEPA-aligned representation core) so universal knowledge, plastic shell routing, norm balance, and epistemic abstention emerge end-to-end.
    - Explore **Progressive Shell Solidification** (curriculum-staged growth: solidifying foundational `Math/Symbolic Tool` → `Coding` → `Science` → `Long-Horizon Agent` Neutrons as gated frozen core layers before expanding fresh shell headroom).
