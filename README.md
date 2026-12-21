# ValenceShell

**Addressing the Continual Learning Quadrilemma for Frozen LLMs via Self-Regulating Neuroplastic Shells**

[![Backbones](https://img.shields.io/badge/Backbones-Gemma--3%20%7C%20Gemma--4%20%7C%20Qwen2.5-0F766E)]()
[![OOD AUROC](https://img.shields.io/badge/OOD%20AUROC-1.000%20%C2%B1%200.000-2563EB)]()
[![Poison Immunity](https://img.shields.io/badge/Poison%20Immunity-100.0%25-15803D)]()
[![O(k) Scaling](https://img.shields.io/badge/256--Branch%20Decode-1.02x%20(100%25%20Routing)-7C3AED)]()

**ValenceShell** is a backbone-agnostic, self-regulating continual-learning prototype attached via PyTorch forward hooks to frozen foundation LLMs (*Frozen Proton*). Inspired by stratified atomic energy shells, Adaptive Resonance Theory (ART), Fusi synaptic cascades, and Pauli exclusion, ValenceShell is designed to address the **Continual Learning Quadrilemma**—balancing continual plasticity, zero shell leakage into pretrained general knowledge, calibrated epistemic safety, and $O(1)$ prompt / $O(k)$ active compute scaling.

<p align="center">
  <img src="paper/figures/fig1_architecture.png" alt="ValenceShell Architecture" width="95%">
</p>

---

## Headline Results (Verified Across Gemma-3-1B, Qwen2.5-3B, and Gemma-4-E4B)

### 1. Addressing the Continual Learning Quadrilemma (Axis 8 — 3 Seeds, Mean $\pm$ Std)

| Backbone | Method | Final ACC $\uparrow$ | BWT $\uparrow$ | Proton $\uparrow$ | Poison Imm. $\uparrow$ | OOD Abs / AUROC $\uparrow$ | Ctx Tok $\downarrow$ |
|---|---|---:|---:|---:|---:|---:|---:|
| **Gemma-4-E4B** | Static Proton ICL | **95.0%** | **-6.2%** | **100.0%** | 50.0% | 100% / 0.400 | 650 (`24×`) |
| | Sequential LoRA | 25.0 ± 8.7% | -56.2% | 44.4% | 0.0% | 0% / 0.444 | **27** |
| | LoRA + EWC | 25.0 ± 10.0% | -45.8% | 55.5% | 33.3% | 0% / 0.589 | **27** |
| | LoRA + Replay | 60.0 ± 13.2% | -8.3% | 50.0% | 66.7% | 0% / 0.711 | **27** |
| | **ValenceShell (Full)** | 65.0 ± 5.0% | -12.5 ± 0.0% | 83.3% (`0.000` leak) | **100.0 ± 0.0%** | **100% / 1.000** | **27** |
| **Qwen2.5-3B** | Static Proton ICL | 65.0% | +0.0% | **83.3%** | 0.0% | 100% / 0.000 | 682 (`14×`) |
| | Sequential LoRA | 20.0 ± 5.0% | -77.1% | 38.9% | 16.7% | 0% / 0.367 | **48** |
| | LoRA + EWC | 28.3 ± 7.6% | -64.6% | 44.4% | 0.0% | 0% / 0.489 | **48** |
| | LoRA + Replay | **88.3 ± 2.9%** | -12.5% | 55.5% | 66.7% | 0% / 0.733 | **48** |
| | **ValenceShell (Full)** | 75.0 ± 5.0% | **+2.1 ± 3.6%** | 66.7% (`0.000` leak) | **100.0 ± 0.0%** | **100% / 1.000** | **48** |

<p align="center">
  <img src="paper/figures/fig2_pareto_quadrilemma.png" alt="Quadrilemma Pareto Frontier" width="95%">
</p>

### 2. Multi-Axis Verification Summary (Axes 1–7)

| Axis | Benchmark Suite | Verified Result (`Gemma-4-E4B` / Cross-Family) |
|---|---|---|
| **1** | `continual_benchmark.py`, `valence_arena.py` | 6/6 foundation PASS; `75.6%` unseen ARC-Mini cells; `15×` habituation `dw = 0.000000` |
| **2** | `capacity_boundary_benchmark.py` (`3×` full) | 12 domains / 4 branches: `3.7×` rule retention (`10.4% → 38.5%`), `0/12` wipeouts |
| **3** | `compositional_benchmark.py` | `5/5` isolated branches, `100%` clause-pair hit, `D+E` two-hop `100%`, `A∘B` `56.2%` vs `6.2%` `k=1` |
| **4** | `skill_acquisition_benchmark.py` (0-label RL) | 40-day `Mini-VendingBench`: `-60 → +85.0 cents` (**100% oracle Opt / 93.8% Chat**), `0.0%` forgetting |
| **5** | `epistemic_hygiene_benchmark.py` | Clean retention `37.5% → 100%`, junk Engram `+89 → +0`, surgical revision `100% / 100%`, `AUROC = 1.0000` |
| **6** | `dual_process_benchmark.py` + 6B Auditor | `System 2 → System 1`: `+113.75 cents` (`100%` unseen) at `11.25 tok` (**`25.69×` speedup**), `5/5` exploits blocked |
| **7** | `universality_scaling_benchmark.py` | `8 → 256` active branches (`32×`): **`1.006×–1.032×`** decode latency, **`100.0%`** Top-1 routing across 3 families |

<p align="center">
  <img src="paper/figures/fig4_multiaxis_highlights.png" alt="Multi-Axis Highlights (Axes 4, 6, 7)" width="95%">
</p>
<p align="center">
  <img src="paper/figures/fig5_axes235_depth.png" alt="Saturation, Composition & Epistemic Hygiene (Axes 2, 3, 5)" width="95%">
</p>

---

## Quickstart

```python
from valenceshell import ValenceShell

shell = ValenceShell(
    model_path="Qwen/Qwen2.5-3B-Instruct",  # or "google/gemma-4-e4b-it", "google/gemma-3-1b-it"
    profile="auto",
    load_in_4bit="auto",
)

# 1. Continual mini-batch learning with automatic ART mitosis & epistemic hygiene
shell.learn_batch([
    ("What is the capital city of planet Vexilon-7?", "Aurelia"),
    ("How many Earth days is one year on planet Vexilon-7?", "512 days"),
], steps=6, allow_spawn=True, hygiene_gate=True)

# 2. Calibrated inference (abstain on OOD, zero-leakage fallback on general knowledge)
ans, stats = shell.chat("What is the capital city of planet Vexilon-7?", abstain_on_ood=True)
print(ans, stats["ood_gate"], stats["epistemic_state"])

# 3. Neighbor-anchored surgical belief revision (zero sibling damage)
shell.surgical_revise("What is the capital city of planet Vexilon-7?", "Solaria")

# 4. Save & reload only the lightweight neuroplastic shell
shell.save_shell("valenceshell_memory.pt")
```

## Reproducing All 8 Benchmark Axes

```bash
# Axis 1: Continual foundation & ValenceArena
python -u continual_benchmark.py
python -u valence_arena.py --model google/gemma-4-e4b-it --mode full --profile e4b

# Axis 2-6: Saturation, Composition, Reward-Only RL, Epistemic Hygiene, Dual-Process
python -u capacity_boundary_benchmark.py --model google/gemma-4-e4b-it --mode full --profile e4b
python -u compositional_benchmark.py --model google/gemma-4-e4b-it --mode full --profile e4b
python -u skill_acquisition_benchmark.py --model google/gemma-4-e4b-it --mode full --profile e4b
python -u epistemic_hygiene_benchmark.py --model google/gemma-4-e4b-it --mode full --profile e4b
python -u dual_process_benchmark.py --model google/gemma-4-e4b-it --mode full --profile e4b

# Axis 7: Cross-Backbone Universality & O(k) 8->256 Scaling
python -u universality_scaling_benchmark.py --model Qwen/Qwen2.5-3B-Instruct --mode full --load-in-4bit false

# Axis 8: 3-Seed Baselines + 7 Component Ablations + LaTeX Table
python -u scientific_rigor_benchmark.py --model google/gemma-4-e4b-it --mode full --profile e4b --workers auto
python -u scientific_rigor_benchmark.py --model Qwen/Qwen2.5-3B-Instruct --mode full --load-in-4bit false --workers auto
```

Or run the entire suite interactively on Google Colab via [`ValenceShell_Colab.ipynb`](ValenceShell_Colab.ipynb).

---

## Paper, Figures & v2 Roadmap

- **LaTeX manuscript:** [`paper/main.tex`](paper/main.tex) + [`paper/references.bib`](paper/references.bib) (ready to upload directly to **Overleaf** or **arXiv**).
- **Publication figures:** [`paper/figures/`](paper/figures/) (regenerable via `python -u paper/generate_figures.py`).
- **v2 Roadmap & Known Boundaries:** [`ROADMAP.md`](ROADMAP.md) (detailed scaling plan covering local whitening, dynamic mid-generation routing, KV-cache serving, adversarial hardening, and Axis 9 Native ValenceShell).
