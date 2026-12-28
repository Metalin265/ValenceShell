# Native ValenceShell — Architectural Failure Modes & Hard Invariants

> **Purpose:** Adversarial red-team registry of real structural, logical, and scaling failure points discovered across `native/valenceshell_native.py`, `primitives/`, and the planned **Step 3B (Workspace Reclamation + Generational Shell→Proton Growth)** & **Step 3C (`1.5B` Upcycling)** phases.
>
> Every entry below was verified directly against source lines (and empirical simulations where applicable) by two independent red-team audits (`Lifecycle & Plasticity` and `Routing, Hygiene & Scaling`). Zero cosmetic nitpicks — every item is a concrete point-of-failure with a minimal, zero-bloat invariant/fix.

---

## Priority Summary by Phase

| Phase Gate | Must-Fix IDs | Why Blocking |
| :--- | :--- | :--- |
| **Before Step 3B (Reclamation & Generational Growth)** | `FM-01`, `FM-02`, `FM-03`, `FM-04`, `FM-05`, `FM-06`, `FM-13`, `FM-14`, `FM-15`, `FM-16` | Wrong-habit revision, `episodic_buffer` poisoning, Slot-0 eviction thrashing, coordinate drift, and promotion forgetting will break any multi-generation loop. |
| **Before Real Multi-Modal / Code Agent Deployment** | `FM-07`, `FM-08`, `FM-09`, `FM-10`, `FM-11`, `FM-12` | Code/JSON syntax hijack, `M=1` orbital explosion, long-prompt trailing-window blindness, and structured-data hygiene false positives break non-prose continual streams. |
| **Before Step 3C (`1.5B` Inference & Coding RLVR)** | `FM-17`, `FM-18`, `FM-19` | `O(G·T²·R)` uncached decode, `ent < 0.25` halting lock on open-ended text, and sparse-reward RLVR deadlocks block real `1.5B` latency and coding/math apprenticeship. |

---

## Bucket 1 — Wrong-Habit Distillation, Corrections & Plasticity State Consistency

### `FM-01` [CRITICAL] Zombie System-1 Reflex & Unwired Revision / Hygiene Gate
- **Location:** `native/valenceshell_native.py` (`learn_domain_batch`, `forward`, `learn_domain_dendritic`, `learn_from_verifier_rlvr`)
- **Failure Mechanism:**
  1. Updating an existing orbital via `learn_domain_batch` trains only Core `down/up` + `engram.tables` and lowers `orbital_myelin <= 0.50`, **without zeroing `orbitals[i].reflex_down/up`**.
  2. `forward()` activates `use_reflex = (steps_taken == 1) and (alpha.abs().max() > 0.0)` regardless of `orbital_myelin`, so any `R=1` call fires the **stale wrong reflex** on top of newly corrected Core weights.
  3. `screen_input_hygiene()` and `register_hygiene_anchor()` are never called automatically inside learning entry points, and `adopted_shift=True` has no automatic demyelination hook.
- **Minimal Invariant / Fix:**
  - Add `demyelinate_orbital(orb_id)`: zero `reflex_up.weight`, set `orbital_myelin[orb_id] = 0.0`, clear `orbital_reflex_valid[orb_id] = False`, and evict contradicted episodes.
  - Gate `use_reflex` strictly on `orbital_reflex_valid`.
  - Wire optional `use_hygiene_gate: bool = True` directly into `learn_domain_batch` & `learn_domain_dendritic` (deferred anchor commit post-update).

### `FM-02` [CRITICAL] Contradictory Prompt Poisoning in `episodic_buffer`
- **Location:** `native/valenceshell_native.py` (`_record_episodes_dedup`, `sleep_distill_latent`, `sleep_consolidate_native`)
- **Failure Mechanism:**
  - `_record_episodes_dedup` deduplicates by **full sequence** `(ids, p_len, orb_id)` instead of prompt prefix `(ids[:p_len], orb_id)`.
  - Revising Fact A `(P || A)` to Fact B `(P || B)` keeps **both** in `episodic_buffer`. On the next sleep distillation, identical basal states `h(P)` have conflicting targets `A` and `B`, mathematically lower-bounding CE at `ln(2) ≈ 0.693 > 0.55` (`eval_max_ce`), permanently blocking myelination and corrupting `ZoneRefining`'s CE rollback guard.
- **Minimal Invariant / Fix:**
  - Key `_record_episodes_dedup` by `(tuple(c_ids[:p_len].tolist()), int(orb_id))` (plus high prompt cosine `> 0.985` replacement) so newer verified answers overwrite old episodes for the same prompt in-place.

### `FM-03` [CRITICAL] Blind `myelin_reflex_R1` Lock-In, Unnormalized `weighted_myelin` & Failed-Dendritic Flag
- **Location:** `native/valenceshell_native.py` (`_route_native`, `forward`, `learn_domain_dendritic`)
- **Failure Mechanism:**
  1. `myelin_reflex_R1` forces `eff_budget = 1` **before** inspecting `R=1` output entropy — a myelinated orbital cannot escalate to System-2 (`R=4`) on an uncertain twist/edge case.
  2. `weighted_myelin = (alpha * orbital_myelin).sum(dim=-1)` is unnormalized: even a 100%-myelinated single orbital at borderline `alpha = 0.70, alpha_0 = 0.30` yields `0.70 < 0.75`, disabling `myelin_reflex_R1` and silencing reflex-only orbitals; conversely `alpha = [0.65 (1.0), 0.35 (0.35)]` gives `0.77 >= 0.75`, aborting Orbital B's System-2!
  3. Batch-wide `.all()` couples independent batch items so 1 unmyelinated item disables `R=1` reflex for myelinated items.
  4. `learn_domain_dendritic` sets `orbital_myelin[orb_id] = 1.0 if last_loss < 0.35 else 0.75` — even a completely failed update (`loss = 10.0`) hits the `>= 0.75` threshold!
- **Minimal Invariant / Fix:**
  - At `r = 0` under `myelin_reflex`, check 1-token probe entropy (`with use_reflex=True`): halt at `R=1` ONLY if confident (`ent < halt_entropy_tol`), else seamlessly escalate to `r = 1..r_budget-1` (System-2 bailout).
  - Require **all** active orbitals (`alpha_i > 0.15`) to satisfy `myelin_i >= 0.75` (never average unnormalized `alpha * myelin`).
  - Fix `learn_domain_dendritic` fallback to `0.0` (not `0.75`), and default inference routing to `top_k = 1` until `HybridOrbitalLayer` is explicitly co-trained for `k >= 2`.

### `FM-04` [HIGH] Stale `SimHashEngram` Slots, 6-Bit Collision Saturation & Train/Eval Scale Skew
- **Location:** `primitives/simhash_engram.py` (`fetch_embedding`, `mark_seen`), `native/valenceshell_native.py` (`engram_bits = 6`)
- **Failure Mechanism:**
  1. No per-key slot invalidation exists; revising an orbital with `engram_dropout=1.0`, `learn_domain_dendritic`, or paraphrased prompts leaves old Fact-A hashes firing forever.
  2. `engram_bits = 6` (`64` slots/head) saturates at ~45 facts per orbital (`1 - (63/64)^45 ≈ 51%` seen), causing unseen queries to clear `min_head_matches=4` via birthday-paradox collisions.
  3. Training divides `sum_v` by `valid_count` (non-neutral heads) while eval divides by `num_heads`, shrinking eval amplitude whenever `neutral_mask` blocks heads.
- **Minimal Invariant / Fix:**
  - Add `engram.clear_slots(q_white, branch_idx)` for targeted revision; normalize eval by `non_neutral_count.clamp(min=1.0)`; raise `engram_bits` to `10–12` (`1024–4096` slots/head) with `num_heads = 8` for multi-fact scaling.

### `FM-05` [HIGH] Dendritic Silent Amnesia & Bidirectional Corruption with Core / `ZoneRefining`
- **Location:** `native/valenceshell_native.py` (`learn_domain_dendritic`, `learn_domain_batch`, `sleep_consolidate_native`, `forward`)
- **Failure Mechanism:**
  1. Under default `forward(adaptive_halt=False, recurrence_steps=4)`, dendritic (`reflex_only`) orbitals execute `R=4` -> `use_reflex = False` -> **0% accuracy (total silent amnesia)**.
  2. Mixing `learn_domain_batch` and `learn_domain_dendritic` on the same orbital corrupts basal states (`engram_delta=None` mismatch), overwrites `myelin=1.0` without distilling prior `R=4` facts, or makes `sleep_distill_latent` overwrite dendritic facts with wrong Frozen Proton teacher logits.
  3. `sleep_consolidate_native` passes all prompt + answer tokens (~90% unsupervised prompt tokens!) into `ZoneRefining` and skips `reflex_only` orbitals completely.
- **Minimal Invariant / Fix:**
  - Track a registered bool buffer `orbital_reflex_only`; never mix Core and dendritic writes on the same orbital without an explicit mode upgrade (replaying `episodic_buffer` into Core and clearing `reflex_up`); force `R=1` (or apply cached `h1` reflex) when active orbital is `reflex_only`.
  - Slice `ZoneRefining` inputs strictly to answer positions `[p_len - 1 : -1]`.

---

## Bucket 2 — Capacity Saturation, Eviction & Long-Horizon Routing

### `FM-06` [CRITICAL] `spawn_orbital` Eviction Leaks Dead Episodes/Anchors & Thrashes Slot 0
- **Location:** `native/valenceshell_native.py` (`spawn_orbital`, `_add_multi_prototypes`)
- **Failure Mechanism:**
  1. When `max_branches` is full, `spawn_orbital` overwrites `idx = orbital_utility.argmin()`, **without purging `bid == idx` from `episodic_buffer`** or pruning `immune_gate` anchors → future sleep distillation mixes dead evicted domain episodes into the new orbital.
  2. `orbital_utility` is never updated on inference hits; saturated orbitals tie at `1.0` (or `0.35`), so `argmin()` deterministically kills **Orbital 0** repeatedly (or immediately kills a brand-new orbital before it sleeps).
  3. Existing peer orbitals' radii are never symmetrically tightened against newly spawned Orbital `idx`.
- **Minimal Invariant / Fix:**
  - Purge `bid == idx` from `episodic_buffer` and tag/prune `immune_gate` anchors on eviction.
  - Track `orbital_last_used` (LRU) + grace period so eviction picks lowest `(utility, last_used)` rather than Slot 0.
  - Symmetrically re-tighten any peer subproto whose `r_cut > sep_frac * dist(peer, new_proto)`.

### `FM-07` [CRITICAL] Code / SQL / JSON Global Syntax Hijack in `_compute_resonant_prototype`
- **Location:** `native/valenceshell_native.py` (`_extract_prompt_route_and_tokens`, `_compute_resonant_prototype`, `_add_multi_prototypes`)
- **Failure Mechanism:**
  - Under prose-calibrated `vacuum_basis`, code/SQL/JSON syntax tokens (`def`, `return`, `self`, `SELECT`, `FROM`, `{`, `}`) sit outside the vacuum and receive high salience + `res ≈ 1.0` across all `M` prompts in a code domain batch.
  - `_compute_resonant_prototype` concentrates mass on universal syntax instead of domain identifiers → the first code orbital hijacks **all** unrelated Python/SQL/JSON queries and prevents subsequent code domains from spawning via mitosis.
- **Minimal Invariant / Fix:**
  - Calibrate `vacuum_basis` on a balanced multi-modal corpus (English prose + Python/C++ + JSON + SQL + math).
  - Weight cross-prompt token resonance by base-model surprise (token NLL / rarity) so predictable syntax keywords are suppressed relative to genuine domain identifiers.

### `FM-08` [CRITICAL] Incremental Online Learning (`M = 1`) Orbital Fragmentation Explosion
- **Location:** `native/valenceshell_native.py` (`_compute_resonant_prototype`, `learn_domain_batch`)
- **Failure Mechanism:**
  - Under 1-fact-at-a-time online learning (`len(valid_seqs) == 1`), `_compute_resonant_prototype` is never called (`m_cnt < 2`). Fact 1 spawns Orbital 0 with a raw-prompt singleton ball (`cos >= 0.85`). Fact 2 about the **same entity** with a different predicate has `cos ≈ 0.45–0.65`, failing routing (`alpha_0 = 1.0`) and spuriously spawning Orbital 1 — fragmenting one entity across 10+ orbitals until Slot-0 thrashing begins.
- **Minimal Invariant / Fix:**
  - Keep a tiny per-orbital cache (up to 8 `(u_tok, w_sal)` prompt packs). On `M = 1` arrival, check token-level cross-prompt resonance against existing orbitals' cached packs: if salient-token resonance `>= 0.80`, merge into that orbital and immediately upgrade its prototype via `_compute_resonant_prototype([cached + new])`.

### `FM-09` [CRITICAL] Trailing-Window Lock Loses Early Entities on Long Prompts + One-Way Hysteresis Trap
- **Location:** `native/valenceshell_native.py` (`_route_local_window`, `generate_dynamic`)
- **Failure Mechanism:**
  1. When `prompt_len > reroute_window` (`16–20`), `generate_dynamic` inspects **only** the last 16/12 tokens. On realistic 100–500 token prompts where the domain entity appears at token 10 and tokens 100–150 are generic formatting instructions, the orbital is completely missed (`proton_fallback`).
  2. During decoding (`step > 0`), `(locked_start, locked_end)` only updates when `rt_c["state"] == "shell_known"`, creating a **one-way trap** where generation can enter a Shell orbital but can never exit back to `proton_fallback` when the topic shifts to general text.
- **Minimal Invariant / Fix:**
  - On `step == 0` prefill for `seq_len > w_sz`, scan strided windows across the full prompt (selecting the most recent / highest-margin `shell_known` span while keeping `shell_start = 0` for the initial turn), or complement with global top-`K` high-salience token pooling.
  - Add a 2-step consecutive-OOD counter (`ood_streak >= 2`) in `generate_dynamic` so generation cleanly exits back to `proton_fallback`.

### `FM-10` [HIGH] Sub-Prototype Compression Amnesia / Vacuum Breach & Dense SVD OOM
- **Location:** `native/valenceshell_native.py` (`_add_multi_prototypes`, `calibrate_vacuum`, `_pool_prelude_vector`)
- **Failure Mechanism:**
  1. Nearest-pair compression (`vm = normalize(va+vb)`, `lm = max(la,lb)`, `pm = min(pa,pb)`) neither expands `r_cut` to enclose `va, vb` (creating a dead midpoint outside both original balls!) nor re-checks `q_vac` / `external_protos` (allowing merged balls to pierce vacuum and swallow swaps).
  2. `calibrate_vacuum` concatenates all tokens into `(N_tok, d_model)` for dense SVD (OOM at `d=2304`, 1k docs), caps rank at `<= 32`, and uses a single scalar salience threshold that flattens out-of-modality prompts.
- **Minimal Invariant / Fix:**
  - Only merge subprotos with `sim >= 0.50` and re-calibrate `(lm, pm)` from `r_merged = max(r_a, r_b) + d(vm, va)` strictly bounded by vacuum & external peers (else evict LRU subproto or split orbital).
  - Replace full SVD with streaming `O(d^2)` covariance `torch.linalg.eigh(C)`, raise cap to `min(128, d_model // 8)`, and combine corpus salience with per-prompt relative salience `relu(sal - median(sal))`.

---

## Bucket 3 — Epistemic Hygiene (`TwoSignalCytokineGate`) Adversarial & Scaling Traps

### `FM-11` [CRITICAL] Periodic `adj_rep` & Prose `z_nll` Reject Valid JSON, CSV, Tables, Unit Tests & Non-English Text
- **Location:** `native/valenceshell_native.py` (`_extract_immune_record`), `primitives/thymic_gate.py` (`TwoSignalCytokineGate.evaluate`)
- **Failure Mechanism:**
  - Verified empirically with exact GPT-2 BPE tokenizations: full-lag periodic `adj_rep` scores **`0.881` (`34σ`)** on JSON arrays, **`0.818` (`31σ`)** on CSV rows, **`0.800` (`31σ`)** on Python unit tests, and **`0.489` (`18σ`)** on Markdown tables — triggering hard `thymic_costim_structural_reject` on clean structured data!
  - Hard-rejecting `z_nll > 6.0` calibrated on English prose falsely rejects valid non-English text (Turkish/CJK/Arabic), UUIDs/hex, or dense math on an English-pretrained Proton.
- **Minimal Invariant / Fix:**
  - Replace raw `adj_rep` with **entropy-collapsed repetition** `adj_rep * (1 - clamp(std_ent / max(mean_ent, 0.5), 0, 1))` (spam repeats identically with flat low entropy, while JSON/CSV/tests have high entropy variance at changing payload values).
  - Calibrate DAMP + NLL on a multi-modal/multilingual neutral set and never hard-reject on `z_nll` alone without elevated `z_ent` or trajectory fracture.

### `FM-12` [CRITICAL] 3-Shot Sybil / Repetition Poisoning, Paraphrase Bypass & Raw-Pooling WH-Template False Positives
- **Location:** `primitives/thymic_gate.py` (`_update_cytokine_quarantine`, `_check_synaptic_conflict`, `evaluate`), `native/valenceshell_native.py` (`_extract_immune_record`); **confirmed live in `results_native_50m_a100_v3.json` (`clean_novel_accepted = 0/4` vs `3/3` clean shift)**
- **Failure Mechanism:**
  1. **WH-Template False Positives (`clean_novel = 0/4` in Run v3):** `_extract_immune_record` computes `layer_means[idx] = proj.mean(dim=0)` **without projecting out `vacuum_mean`/`vacuum_basis`**. Unrelated `"What / Where / Who ...?"` novel questions (`LOCAL_REFLEX_DOMAIN`) share `+0.60–0.65` template cosine with the 16 registered `DOMAINS` anchors, tripping `_eff_conflict_thresh = 0.62` as false `synaptic_conflict_quarantine`.
  2. **3-Shot Sybil Overwrite:** Pure geometric corroboration cannot distinguish a real world-shift from 3 paraphrased lies inside a single prompt-injected webpage/tool output (`0.40 → 0.62 → 0.752 >= 0.7211 → paradigm_shift_adopted`).
  3. **1-Shot Paraphrase Anchor Planting:** Any contradicting paraphrase that slips just below `subject_match_floor` returns `"ok"` and immediately calls `register_anchor(record)`, planting the lie as a permanent co-existing anchor on Shot 1.
- **Minimal Invariant / Fix:**
  - Project out `vacuum_mean`/`vacuum_basis` (or mean-center against neutral calibration embeddings) inside `_extract_immune_record` before computing `layer_means` for `TwoSignalCytokineGate` so shared `"What/Where/Who"` templates cancel out cleanly (keeping `4/4` clean novel acceptance AND `3/3` corroborated shift!).
  - Track lightweight provenance `seen_sources: Set[str]` per quarantine pool: advance `cytokine` at most once per distinct source/session, requiring `>= 3` independent sources OR explicit `trust_level == VERIFIED` (sandbox/privileged user) to adopt a shift.

### `FM-13` [HIGH] Wasted `O(N²)` → `O(N³)` Anchor Bomb, Lost Calibration on Reload & Unbounded `_quarantine` Leak
- **Location:** `primitives/thymic_gate.py` (`register_anchor`, `_get_conflict_threshold`, `get_extra_state`, `_update_cytokine_quarantine`)
- **Failure Mechanism:**
  1. `register_anchor` resets `_eff_conflict_thresh = None` on every accepted input; the next `evaluate()` stacks Python lists and computes `A18 @ A18.T` + `A24 @ A24.T` (`O(N²·d)`) **even when `auto_calibrate_thresholds=True`, where `S18` and `S` are immediately discarded!** Cumulative lifetime cost is `O(N³·d)` + `3.2+ GB` RAM at `N = 20k`.
  2. `TwoSignalCytokineGate` does not serialize `_cal_subject_floor`, `_cal_conflict_thresh`, or calibrated `subject_match_floor` in `get_extra_state()/set_extra_state()` — checkpoint reload silently reverts to `0.80`!
  3. `_quarantine` has no TTL or cap, leaking memory and allowing slow-drip poisoning across months (`0.40 → 0.62 → 0.75` with zero time decay).
- **Minimal Invariant / Fix:**
  - Short-circuit `if self.auto_calibrate_thresholds:` **before** `torch.stack` / `A18 @ A18.T` (`O(1)` instant return); store anchors in pre-allocated contiguous tensors (subsampling `<= 512` when `auto_calibrate_thresholds=False`).
  - Persist `_cal_subject_floor`, `_cal_conflict_thresh`, and `subject_match_floor` in `get_extra_state()/set_extra_state()`.
  - Add monotonic step/timestamp decay (`cyto *= g ** (dt / ttl)`) and `max_quarantine = 256` pruning.

---

## Bucket 4 — Step 3B Traps (Workspace Reclamation + Generational `Shell → Proton` Promotion)

### `FM-14` [CRITICAL] The Coordinate Drift Trap (Weight-Tied `lm_head` & `immune_gate` Coupling)
- **Location:** `native/valenceshell_native.py` (`embed_tokens`, `lm_head`, `prelude`, `route_proj`, `_extract_immune_record`) & `ROADMAP.md` (Step 3B)
- **Failure Mechanism:**
  - `_pool_prelude_vector` uses `0.55 * emb_raw + 0.45 * prelude(emb_raw)` and `lm_head.weight` is tied to `embed_tokens.weight`. Updating **any** of `embed_tokens`, `lm_head`, `prelude`, or `route_proj` during `Shell → Proton` promotion rotates `route_vec`, instantly breaking `vacuum_basis`, all surviving `_orbital_subprotos`, and every `SimHashEngram` bit!
  - Even with Prelude frozen, modifying `Core` or `Coda` invalidates `immune_gate` (`W_8_24`, `damp_mu/std`, `self_nll/ent`, `_anchors_18/24/24l`) and shifts the manifold seen by any unpromoted surviving orbitals.
- **Minimal Invariant / Fix:**
  - **Hard Immutable Anchor Invariant:** Permanently freeze `embed_tokens`, `prelude`, `route_proj`, `lm_head`, and `vacuum_*` across all generations; absorb promoted skills strictly inside `Core`/`Coda`.
  - After every generational promotion, immediately re-run `immune_gate.calibrate(neutral_ids)` + re-extract `_anchors_{18,24,24l}` and replay any unpromoted orbitals from `episodic_buffer`.

### `FM-15` [CRITICAL] The Free-Workspace Trap (Zeroing `down/up` Destroys Unseen Multi-Hop Generalization)
- **Location:** `ROADMAP.md` (Step 3B) & `native/valenceshell_native.py` (`sleep_distill_latent`, `forward`)
- **Failure Mechanism:**
  - `reflex_down/up` sits after all `Coda` attention layers; it can overfit finite training episodes to `CE < 0.25` while destroying out-of-sample generalization on multi-hop algorithmic skills (`Ptr6`, `Mod13`) that genuinely require `R=4` Core recurrence. Once `down/up` is zeroed, System-2 escalation (`R > 1`) hits blank weights (`0%` amnesia).
- **Minimal Invariant / Fix:**
  - Gate `down/up` workspace reclamation strictly on **held-out unseen validation parity** (`acc_unseen_R1 >= acc_unseen_R4 - 0.02`, NEVER training CE alone), confining reclamation automatically to declarative/1-step skills while preserving Core weights for multi-hop skills.

### `FM-16` [CRITICAL] Generational Promotion Forgetting & Unbounded `Gen-0 → Gen-10` Bloat
- **Location:** `ROADMAP.md` (Step 3B)
- **Failure Mechanism:**
  - Nonlinear conditionally-gated orbitals (`alpha_i · W_up(SiLU(W_down·h))`) cannot be linearly merged into Proton weights. Unconditionally appending orbital neurons into `Core` `SwiGLUMLP` activates them on neutral text (`alpha_0 = 1.0`), spiking base PPL and inflating `Core` FLOPs `6×+` over 10 generations. Conversely, fixed-size distillation without anchoring on `p_{Gen-g}` causes compounding forgetting of Gen-1 skills by Gen-3.
- **Minimal Invariant / Fix:**
  - Promote into **fixed-size `Core`/`Coda`** via **Dual-KL Distillation** (`Teacher = Gen-g Proton + mastered Shells`, `Student = Gen-(g+1) Proton` at `alpha = 0`) over `base_corpus + tiny_gen_coreset` (4–8 prompts/skill) + `active_shell_eps`.
  - Trigger capacity growth (zero-init `down_proj` width expansion) **only** if fixed-capacity promotion fails the acceptance gate (`ΔPPL <= eps` and `skill_acc >= thresh`).

---

## Bucket 5 — Recurrent Core (`R > 1`) Inference & RLVR Scaling (Pre-Step 3C `1.5B`)

### `FM-17` [CRITICAL] Missing KV-Cache (`O(G·T²·R)`) & Variable-`R` KV-Cache Alignment Conflict
- **Location:** `native/valenceshell_native.py` (`CausalGQAAttention`, `_run_core_step`, `generate_dynamic`)
- **Failure Mechanism:**
  - Every generated token recomputes the entire `[0..P+t]` sequence across `Prelude + Core × R + Coda` (100×–300× slower at `1.5B, T=2048`).
  - Under variable per-token `R`, token `t-1` halting at `R=2` leaves no `K/V^{(3..5)}` for token `t` running `R=6`; storing `R_max` separate KV caches explodes VRAM `8×`; retroactively changing `shell_start` mid-generation invalidates cached Core KV states.
- **Minimal Invariant / Fix:**
  - Adopt **final-state single-slot (`1×` VRAM) Core KV sharing**: each past token commits only its final converged `(K_j, V_j)` to a single Core KV cache while token `t` refines `(K_t^{(r)}, V_t^{(r)})` in-place across `r = 0..R_t-1` (matched during pretraining/upcycling via stochastic halt-state KV freezing).
  - Enforce **append-only causal shell switching** (`shell_start_new = max(shell_start_old, cur_pos)`).

### `FM-18` [CRITICAL] `adaptive_halt` (`ent < 0.25`) Burns `100%` Budget on Open-Ended Text + `(R-1)` Full-Sequence Coda Waste
- **Location:** `native/valenceshell_native.py` (`_run_coda`, `forward`)
- **Failure Mechanism:**
  1. Natural English/code has irreducible aleatoric entropy `2.3–3.9` nats (`>> 0.25`), so `(tv_dist < 0.06) & (ent < 0.25)` almost never fires on open-ended generation, burning `100%` of `R_max`.
  2. `_run_coda(last_token_only=True)` runs all `Coda` blocks over the **entire `seq_len` BEFORE slicing `h[:, -1:, :]`**, adding `~67%` wasted compute per step at `1.5B`.
- **Minimal Invariant / Fix:**
  - Halt on `O(d)` latent-state convergence (`||s_r[:, -1] - s_{r-1}[:, -1]|| / ||s_r[:, -1]|| < delta_tol`), requiring **zero** Coda/`lm_head` passes inside the recurrence loop and functioning cleanly regardless of aleatoric entropy.

### `FM-19` [CRITICAL] RLVR Sparse-Reward Cliff, Low-Sample Adapter Memorization & Premature Skill-Ball Anchoring
- **Location:** `native/valenceshell_native.py` (`learn_from_verifier_rlvr`); **confirmed live in `results_native_50m_a100_v2.json` (`16/16` train vs `1/12` unseen) & `v3.json` (`12/12` base Proton ceiling vs `2/12` unseen from `15` solved train tasks)**
- **Failure Mechanism:**
  1. **Low-Sample Wrapper Memorization (Confirmed in Run v3):** Even when Base Proton achieves `12/12 (100%)` on the underlying `Mod13` primitive, training a `rank=48` Core adapter on only `15` solved `TelemetryCode-7` examples (`< 1.2` samples/digit) memorizes the 15 training digits (`learn_loss=0.0317`) instead of inducing the prefix/suffix translation (`TelemetryCode-7 -> Mod13 Chain`), leaving unseen accuracy at `2/12`.
  2. **Sparse-Reward Deadlock:** Positive-only rejection sampling performs zero updates when all rollouts fail (deadlocking on multi-token code/math).
  3. **Multi-Token Trailing Garbage:** With `verified_span_tokens=None` (required for variable-length code), unverified trailing tokens after a passing block get baked into `best_seq`.
  4. **Premature Skill-Ball Anchoring & Myelination:** `_add_multi_prototypes(orb_id, all_prompt_rvs, skill_mode=True)` claims the entire skill domain even if only a small fraction of tasks solved; gating myelination on training `solved_ratio` (not held-out validation) lobotomizes System-2 on unseen tasks.
- **Minimal Invariant / Fix:**
  - Upgrade to **GRPO-lite** group-relative advantage weighting with graded partial rewards (`rew ∈ [0, 1]`) + small Proton KL tether (`beta_kl`) + larger exploration task pool (`>= 64–128` tasks so memorizing individual outputs is harder than learning the wrapper rule).
  - Let `verify_fn` return an optional `verified_end_idx` for exact variable-length span truncation.
  - Hold out a 20% internal validation split of `tasks`: gate both full-prompt `skill_mode` anchoring AND `R_explore → R=1` myelination strictly on held-out validation pass rate.
