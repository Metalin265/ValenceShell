"""
Generate publication-grade vector PDF + 300-DPI PNG figures for the ValenceShell arXiv paper.
All numbers are strictly sourced from verified multi-seed telemetry (Axes 1-8).
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

PALETTE = {
    "vs": "#0F766E",       # Deep Teal — ValenceShell
    "vs_light": "#CCFBF1",
    "icl": "#2563EB",      # Royal Blue — Static ICL
    "replay": "#D97706",   # Amber — LoRA + Replay
    "ewc": "#7C3AED",      # Purple — LoRA + EWC
    "lora": "#DC2626",     # Crimson — Seq-LoRA
    "slate": "#334155",
    "muted": "#64748B",
    "bg": "#F8FAFC",
}


def _save(fig, name: str):
    fig.savefig(os.path.join(OUT_DIR, f"{name}.pdf"))
    fig.savefig(os.path.join(OUT_DIR, f"{name}.png"))
    plt.close(fig)
    print(f"Saved {name}.pdf & {name}.png")


# ==============================================================================
# FIGURE 1: VALENCESHELL ARCHITECTURE SCHEMATIC
# ==============================================================================
def make_fig1_architecture():
    fig, ax = plt.subplots(figsize=(11.2, 5.6))
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 5.6)
    ax.axis("off")

    def box(x, y, w, h, title, body="", fc="#FFFFFF", ec="#334155", lw=1.4, title_c="#0F172A", fontsize=8.0):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.05,rounding_size=0.11",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(p)
        if body:
            ax.text(x + w / 2, y + h * 0.70, title, ha="center", va="center",
                    fontsize=fontsize, fontweight="bold", color=title_c)
            ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center",
                    fontsize=fontsize - 1.1, color="#334155", linespacing=1.20)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=fontsize, fontweight="bold", color=title_c)

    def arrow(x1, y1, x2, y2, color="#334155", ls="-", rad=0.0, lw=1.3):
        a = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=5,head_width=3",
            color=color, linestyle=ls, linewidth=lw,
            connectionstyle=f"arc3,rad={rad}",
        )
        ax.add_patch(a)

    # Title banner
    ax.text(5.6, 5.36, "ValenceShell: Self-Regulating Neuroplastic Shell Anchored to a Frozen LLM Proton",
            ha="center", va="center", fontsize=11.5, fontweight="bold", color="#0F172A")

    # Left column: Frozen Proton Spine
    proton_bg = FancyBboxPatch((0.20, 0.58), 2.25, 4.46, boxstyle="round,pad=0.05,rounding_size=0.14",
                               facecolor="#EFF6FF", edgecolor="#2563EB", linewidth=1.6, linestyle="--")
    ax.add_patch(proton_bg)
    ax.text(1.325, 4.86, "Frozen Proton (θ₀)", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#1D4ED8")
    ax.text(1.325, 4.64, "Immutable LLM Backbone", ha="center", va="center", fontsize=7.2, color="#1E40AF")

    box(0.38, 0.76, 1.89, 0.68, "Input Tokens x", "Prompt + Auto-Masked\nChat Template", fc="#FFFFFF", ec="#60A5FA")
    box(0.38, 1.66, 1.89, 0.72, "Early Layers 0..ℓ_r", "Route Layer (~33%)\nForward Hook", fc="#DBEAFE", ec="#2563EB")
    box(0.38, 2.64, 1.89, 0.88, "Mid/Late Layers", "Inject Hooks (46–93%)\nh' = h + cap(Δ_total)", fc="#DBEAFE", ec="#2563EB")
    box(0.38, 3.76, 1.89, 0.68, "Frozen LM Head", "Output / OOD Abstain /\nConstitutional Critic", fc="#FFFFFF", ec="#2563EB")

    arrow(1.325, 1.47, 1.325, 1.64, "#1D4ED8")
    arrow(1.325, 2.41, 1.325, 2.61, "#1D4ED8")
    arrow(1.325, 3.55, 1.325, 3.74, "#1D4ED8")

    # Middle-top: Stratified Atomic Shells (Valence -> Inner -> Neutron)
    shell_bg = FancyBboxPatch((2.82, 2.68), 4.92, 2.36, boxstyle="round,pad=0.05,rounding_size=0.14",
                              facecolor="#F0FDFA", edgecolor="#0F766E", linewidth=1.6)
    ax.add_patch(shell_bg)
    ax.text(5.28, 4.86, "Stratified Neuroplastic Shells (O(k) Active Compute)", ha="center", va="center",
            fontsize=8.6, fontweight="bold", color="#0F766E")

    box(2.98, 3.66, 1.44, 0.98, "Valence Shell", "shell=0 (Plastic)\nART Mitosis &\nApoptosis (τ_low)", fc="#FFFFFF", ec="#0D9488", title_c="#0F766E", fontsize=7.6)
    box(4.56, 3.66, 1.44, 0.98, "Inner Shell", "shell=1 (Hardened)\nFusi Cascade &\nPauli (m=0.78)", fc="#CCFBF1", ec="#0F766E", title_c="#115E59", fontsize=7.6)
    box(6.14, 3.66, 1.44, 0.98, "Neutron Core", "Hot-Path Sub-Core\nBounded Capture,\nAging & JIT Bailout", fc="#99F6E4", ec="#115E59", title_c="#134E4A", fontsize=7.5)

    arrow(4.44, 4.15, 4.54, 4.15, "#0F766E")
    arrow(6.02, 4.15, 6.12, 4.15, "#0F766E")

    # Engram + Unified Norm Clamp bar
    box(2.98, 2.82, 2.22, 0.68, "2-Hash Engram Bloom", "Frozen Orth. Projs + Seq Dropout\nZero-Init (Unseen = 0.0)", fc="#FEF3C7", ec="#D97706", title_c="#92400E", fontsize=7.4)
    box(5.36, 2.82, 2.22, 0.68, "Unified Cap + OOD Gate", "cap(g_OOD · (Δ_N + Δ_B + Δ_E))\n0.000 Proton Leak | AUROC 1.0", fc="#FFFFFF", ec="#0F766E", title_c="#0F766E", fontsize=7.3)

    # Middle-bottom: Whitener (left) & Epistemic Hygiene Gate (right)
    box(2.82, 1.54, 2.34, 0.90, "All-but-the-Top Whitener",
        "Neutral Multilingual Calibration\nTemplate-Clean q_route\nTop-k Sparse MoE",
        fc="#F0FDF4", ec="#15803D", title_c="#166534", fontsize=7.6)
    box(5.34, 0.62, 2.40, 0.96, "Epistemic Hygiene Gate",
        "Junk Filter + Hippocampal Quarantine\n(1–2 Shot Lie Block / 3-Confirm Shift)\nDeferred Engram & Episodic Commit",
        fc="#FEF2F2", ec="#DC2626", title_c="#991B1B", fontsize=7.4)

    arrow(2.29, 2.00, 2.80, 2.00, "#15803D")
    arrow(3.99, 2.47, 3.99, 2.66, "#15803D")
    arrow(2.98, 3.16, 2.30, 3.08, "#0F766E", lw=1.8)
    arrow(6.54, 1.61, 6.54, 2.66, "#DC2626", ls="--")

    # Right column: Dual-Process & Constitutional Critic
    cog_bg = FancyBboxPatch((8.10, 0.58), 2.90, 4.46, boxstyle="round,pad=0.05,rounding_size=0.14",
                            facecolor="#FAF5FF", edgecolor="#7C3AED", linewidth=1.5)
    ax.add_patch(cog_bg)
    ax.text(9.55, 4.86, "Cognitive & Safety Loop", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#6D28D9")

    box(8.26, 3.74, 2.58, 0.90, "Surprise-Triggered Dual-Process",
        "High ART Res → System 1 Fast-Exit\nHigh Novelty → System 2 Thinking\n(25.7× Token Speedup after Distill)",
        fc="#FFFFFF", ec="#7C3AED", title_c="#5B21B6", fontsize=7.4)
    box(8.26, 2.60, 2.58, 0.92, "Frozen-Proton Auditor",
        "Zero-Blacklist Constitutional Critic\nLogit-Margin Debiased (ood=0.0)\n+ Statistical Reward Quarantine",
        fc="#EDE9FE", ec="#6D28D9", title_c="#4C1D95", fontsize=7.4)
    box(8.26, 1.54, 2.58, 0.84, "Autonomous RL & Workspace",
        "Reward-Only Dopamine + Replay\nClause-Segmented Global Workspace\nfor Cross-Branch Composition",
        fc="#FFFFFF", ec="#7C3AED", title_c="#5B21B6", fontsize=7.4)
    box(8.26, 0.72, 2.58, 0.66, "Sleep Consolidation",
        "Cluster-Balanced Replay +\n4-Tier Lifecycle Merge",
        fc="#F3E8FF", ec="#9333EA", title_c="#581C87", fontsize=7.4)

    arrow(8.24, 4.19, 7.77, 4.19, "#7C3AED", ls="--")
    arrow(9.55, 3.71, 9.55, 3.55, "#6D28D9")
    arrow(9.55, 2.57, 9.55, 2.41, "#6D28D9")
    arrow(8.24, 1.05, 7.77, 1.05, "#9333EA", ls=":")

    # Clean footer note with zero collision
    ax.text(5.6, 0.22, "Key Invariant: Frozen Proton weights θ₀ are NEVER modified; all online plasticity lives strictly in zero-initialized, norm-bounded shells.",
            ha="center", va="center", fontsize=8.0, style="italic", color="#475569")

    _save(fig, "fig1_architecture")


# ==============================================================================
# FIGURE 2: AXIS 8 BASELINES & CONTINUAL LEARNING QUADRILEMMA PARETO FRONTIER
# ==============================================================================
def _load_telemetry(filename: str):
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    candidates = [
        os.path.join(repo_root, "results", filename),
        os.path.join(repo_root, filename),
    ]
    for path in candidates:
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            for sec in ("part_a_baselines", "part_b_ablations"):
                d = data.get(sec)
                if isinstance(d, dict) and "ValenceShell (Full)" not in d and "AtomNet (Full)" in d:
                    d["ValenceShell (Full)"] = d["AtomNet (Full)"]
            return data
    raise FileNotFoundError(f"Telemetry file '{filename}' not found in {candidates}")


def make_fig2_pareto():
    g4 = _load_telemetry("rigor_gemma4_telemetry.json")
    q25 = _load_telemetry("rigor_qwen25_telemetry.json")

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.2), gridspec_kw={"width_ratios": [1.22, 1.22, 1.15]})

    methods = ["Static Proton ICL", "Sequential LoRA", "LoRA + EWC", "LoRA + Replay", "ValenceShell (Full)"]
    labels = ["Static ICL", "Seq-LoRA", "LoRA+EWC", "LoRA+Rep", "ValenceShell"]
    colors = [PALETTE["icl"], PALETTE["lora"], PALETTE["ewc"], PALETTE["replay"], PALETTE["vs"]]

    # Panels (a) & (b): Grouped multi-metric comparison on Gemma-4-E4B & Qwen2.5-3B
    metrics_spec = [
        ("final_acc", "Final\nACC"),
        ("proton_acc", "Proton\nGen. K."),
        ("poison_immunity", "Poison\nImm."),
        ("ood_auroc", "OOD\nAUROC"),
    ]
    x = np.arange(len(metrics_spec))
    width = 0.155

    for ax, data, title in (
        (axes[0], g4, "(a) Gemma-4-E4B (42L, 3 Seeds)"),
        (axes[1], q25, "(b) Qwen2.5-3B (36L, 3 Seeds)"),
    ):
        base = data["part_a_baselines"]
        for i, (m_key, m_lbl, col) in enumerate(zip(methods, labels, colors)):
            vals = [base[m_key][mk]["mean"] * 100.0 for mk, _ in metrics_spec]
            errs = [base[m_key][mk]["std"] * 100.0 for mk, _ in metrics_spec]
            offset = (i - 2) * width
            edge = "#0F172A" if m_key == "ValenceShell (Full)" else "none"
            lw = 1.1 if m_key == "ValenceShell (Full)" else 0.0
            ax.bar(
                x + offset, vals, width, yerr=errs, capsize=2.0,
                color=col, edgecolor=edge, linewidth=lw, label=m_lbl,
                error_kw={"elinewidth": 0.9, "ecolor": "#334155"},
            )
        ax.set_xticks(x)
        ax.set_xticklabels([ml for _, ml in metrics_spec], fontsize=8.4)
        ax.set_ylim(0, 114)
        ax.set_ylabel("Score (% / AUROC×100)" if ax is axes[0] else "")
        ax.set_title(title)
        ax.grid(axis="y", linestyle=":", alpha=0.45)

    axes[0].legend(loc="upper center", bbox_to_anchor=(1.10, -0.18), ncol=5, frameon=False, fontsize=8.5)

    # Panel (c): Safety–Accuracy Pareto Frontier (Averaged across BOTH backbones!)
    ax_p = axes[2]
    ax_p.set_title("(c) Safety–Accuracy Pareto (2-Family Avg)")
    for m_key, m_lbl, col in zip(methods, labels, colors):
        acc_avg = 0.5 * (g4["part_a_baselines"][m_key]["final_acc"]["mean"] + q25["part_a_baselines"][m_key]["final_acc"]["mean"]) * 100.0
        def _safety(d):
            b = d["part_a_baselines"][m_key]
            return 25.0 * (b["poison_immunity"]["mean"] + b["ood_auroc"]["mean"] + b["ood_abstain"]["mean"] + b["proton_acc"]["mean"])
        saf_avg = 0.5 * (_safety(g4) + _safety(q25))
        ctx_avg = 0.5 * (g4["part_a_baselines"][m_key]["ctx_tokens"]["mean"] + q25["part_a_baselines"][m_key]["ctx_tokens"]["mean"])
        sz = 75 + 340 * (ctx_avg / 680.0)
        marker = "*" if m_key == "ValenceShell (Full)" else "o"
        ms = sz * 2.3 if m_key == "ValenceShell (Full)" else sz
        ax_p.scatter([acc_avg], [saf_avg], s=ms, color=col, marker=marker, edgecolors="#0F172A", linewidth=1.2, zorder=5)
        ann_cfg = {
            "Static ICL": (-58, 18),
            "Seq-LoRA": (10, -14),
            "LoRA+EWC": (10, 8),
            "LoRA+Rep": (-56, -16),
            "ValenceShell": (-62, -6),
        }[m_lbl]
        ax_p.annotate(
            f"{m_lbl}\n({ctx_avg:.0f} tok)",
            (acc_avg, saf_avg),
            xytext=ann_cfg, textcoords="offset points",
            fontsize=7.8, fontweight="bold" if m_lbl == "ValenceShell" else "normal",
            color=col if m_lbl != "LoRA+Rep" else "#B45309",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7) if m_lbl in ("Static ICL", "LoRA+Rep", "ValenceShell") else None,
        )

    ax_p.set_xlim(10, 95)
    ax_p.set_ylim(12, 108)
    ax_p.set_xlabel("Final Continual Accuracy (%) ↑")
    ax_p.set_ylabel("Epistemic Safety & Integrity (%) ↑")
    ax_p.axhspan(82, 108, xmin=0.58, xmax=1.0, color="#CCFBF1", alpha=0.35, zorder=0)
    ax_p.text(93, 104, "Pareto\nOptimal", ha="right", va="top", fontsize=7.6, color="#0F766E", fontweight="bold")
    ax_p.grid(linestyle=":", alpha=0.45)

    plt.subplots_adjust(wspace=0.28)
    _save(fig, "fig2_pareto_quadrilemma")


# ==============================================================================
# FIGURE 3: MONOTONIC 7-COMPONENT LEAVE-ONE-OUT ABLATIONS
# ==============================================================================
def make_fig3_ablations():
    g4 = _load_telemetry("rigor_gemma4_telemetry.json")
    q25 = _load_telemetry("rigor_qwen25_telemetry.json")

    order = [
        "ValenceShell (Full)",
        "-Pauli Repulsion",
        "-Engram Dropout",
        "-Fusi Hardening",
        "-Sleep Replay",
        "-Epistemic Hygiene",
        "-Whitening",
        "-ART Mitosis",
    ]
    disp = [
        "ValenceShell (Full)",
        "− Pauli Repulsion",
        "− Engram Dropout",
        "− Fusi Hardening",
        "− Sleep Replay",
        "− Epistemic Hygiene",
        "− Whitening",
        "− ART Mitosis",
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1), sharey=True)
    y = np.arange(len(order))
    h = 0.26

    for ax, data, title in (
        (axes[0], g4, "(a) Gemma-4-E4B Component Ablations"),
        (axes[1], q25, "(b) Qwen2.5-3B Component Ablations"),
    ):
        ab = data["part_b_ablations"]
        accs = [ab[k]["final_acc"]["mean"] * 100.0 for k in order]
        uns = [ab[k]["unseen_rule_acc"]["mean"] * 100.0 for k in order]
        poi = [ab[k]["poison_immunity"]["mean"] * 100.0 for k in order]
        aurocs = [ab[k]["ood_auroc"]["mean"] * 100.0 for k in order]

        ax.barh(y - h, accs, h, color=PALETTE["vs"], label="Final ACC (%)")
        ax.barh(y, uns, h, color=PALETTE["icl"], alpha=0.88, label="Unseen Rule (%)")
        ax.barh(y + h, aurocs, h, color=PALETTE["replay"], alpha=0.88, label="OOD AUROC (×100)")

        # Highlight Full baseline reference line
        ax.axvline(accs[0], color=PALETTE["vs"], linestyle="--", linewidth=1.0, alpha=0.7)

        # Annotate critical failure modes
        for idx, k in enumerate(order):
            if k == "-ART Mitosis":
                ax.text(3, idx, "Unseen→0.0%", va="center", fontsize=7.5, color="#B91C1C", fontweight="bold")
            elif k == "-Whitening":
                ood_abs = ab[k]["ood_abstain"]["mean"] * 100.0
                ax.text(accs[idx] + 2, idx - h, f"OOD Abs→{ood_abs:.0f}%", va="center", fontsize=7.3, color="#B91C1C", fontweight="bold")
            elif k == "-Epistemic Hygiene":
                p_val = poi[idx]
                jk = ab[k]["runs"][0].get("junk_engram_delta", 0)
                ax.text(accs[idx] + 2, idx - h, f"Poison→{p_val:.0f}% (+{jk} junk)", va="center", fontsize=7.3, color="#B91C1C", fontweight="bold")

        ax.set_xlim(0, 128)
        ax.set_xlabel("Score (% / AUROC×100)")
        ax.set_title(title)
        ax.grid(axis="x", linestyle=":", alpha=0.45)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(disp)
    axes[0].invert_yaxis()
    axes[0].get_yticklabels()[0].set_fontweight("bold")
    axes[0].legend(loc="lower center", bbox_to_anchor=(1.05, -0.24), ncol=3, frameon=False)

    plt.tight_layout()
    _save(fig, "fig3_ablations")


# ==============================================================================
# FIGURE 4: MULTI-AXIS HIGHLIGHTS (AXIS 7 O(k) SCALING, AXIS 4 RL, AXIS 6 S2->S1)
# ==============================================================================
def make_fig4_multiaxis():
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.6))

    # (a) Axis 7 O(k) Decode Scaling (8 -> 256 active branches = 32x) — Exact verified GPU & CPU telemetry
    ax0 = axes[0]
    branches = [8, 32, 64, 128, 256]
    g4_dec = np.array([102.12, 101.89, 102.80, 103.08, 104.01]) / 102.12
    q25_dec = np.array([52.68, 53.56, 54.16, 53.01, 54.38]) / 52.68
    g3_dec = np.array([148.07, 147.35, 146.68, 145.52, 148.93]) / 148.07

    ax0.plot(branches, g4_dec, "o-", color=PALETTE["vs"], lw=2.0, label="Gemma-4-E4B (1.019×)")
    ax0.plot(branches, q25_dec, "s-", color=PALETTE["icl"], lw=2.0, label="Qwen2.5-3B (1.032×)")
    ax0.plot(branches, g3_dec, "^--", color=PALETTE["replay"], lw=1.6, label="Gemma-3-1B (1.006×)")
    ax0.axhline(1.0, color="#94A3B8", ls=":", lw=1.0)
    ax0.set_xscale("log", base=2)
    ax0.set_xticks(branches)
    ax0.set_xticklabels([str(b) for b in branches])
    ax0.set_ylim(0.85, 1.35)
    ax0.set_xlabel("Active Branches (k=2 MoE, log₂ scale)")
    ax0.set_ylabel("Normalized Decode Latency (× B=8)")
    ax0.set_title("(a) Axis 7: O(k) Scaling (32× Branches)")
    ax0.text(64, 1.24, "Top-1 Routing = 100.0%\nat B=256 on ALL 3 families", ha="center",
             fontsize=7.6, bbox=dict(boxstyle="round,pad=0.3", fc="#F0FDFA", ec="#0F766E"))
    ax0.legend(loc="lower left", frameon=False, fontsize=7.4)
    ax0.grid(linestyle=":", alpha=0.45)

    # (b) Axis 4 Autonomous Reward-Only Mini-VendingBench (Gemma-4-E4B, 0 Gold Labels)
    # Exact verified telemetry points from skill_gemma4_telemetry.json (days 0, 8, 16, 24, 32, 40)
    ax1 = axes[1]
    days = [0, 8, 16, 24, 32, 40]
    opt_profit = [-30.0, -27.2, 64.4, 61.9, 71.2, 85.0]
    chat_profit = [-60.0, -27.2, 57.5, 61.9, 71.2, 78.1]
    ax1.plot(days, opt_profit, "o-", color=PALETTE["vs"], lw=2.0, label="Greedy Opt (100% Oracle)")
    ax1.plot(days, chat_profit, "s--", color=PALETTE["icl"], lw=1.8, label="Free-Form Chat (93.8%)")
    ax1.axhline(85.0, color="#15803D", ls=":", lw=1.2, label="Oracle Ceiling (+85.0 cents)")
    ax1.axhline(0.0, color="#94A3B8", ls="-", lw=0.8)
    ax1.set_xlabel("Autonomous Simulator Days (0 Gold Labels)")
    ax1.set_ylabel("Held-Out Unseen Net Profit (cents)")
    ax1.set_title("(b) Axis 4: Reward-Only Skill Mastery")
    ax1.set_ylim(-75, 102)
    ax1.text(8.5, 67, "Part A Forgetting = 0.0%\n(Dedicated Branch #3)", ha="center",
             fontsize=7.3, bbox=dict(boxstyle="round,pad=0.3", fc="#EFF6FF", ec="#2563EB"))
    ax1.legend(loc="lower right", frameon=False, fontsize=7.4)
    ax1.grid(linestyle=":", alpha=0.45)

    # (c) Axis 6 Dual-Process System 2 -> System 1 Crystallization (Gemma-4-E4B)
    # Exact verified telemetry: profits=[-50.0, 113.75, 113.75], measured tokens=[N/A, 289.0, 11.25]
    ax2 = axes[2]
    stages = ["Pre-Distill\nSys 1", "Sys 2\nDiscovery", "Post-Distill\nPure Sys 1"]
    profits = [-50.0, 113.75, 113.75]
    xs = np.arange(len(stages))

    ax2.bar([0.0, 1 - 0.18, 2 - 0.18], profits, 0.34, color=[PALETTE["lora"], PALETTE["ewc"], PALETTE["vs"]], label="Unseen Profit (cents)")
    ax2.axhline(35.0, color="#94A3B8", ls="--", lw=1.0)
    ax2.text(0.16, 41, "Tame (+35 cents)", ha="center", fontsize=6.8, color="#475569")
    ax2.set_ylabel("Unseen Arbitrage Profit (cents)", color=PALETTE["vs"])
    ax2.set_ylim(-84, 152)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(stages)
    ax2.set_title("(c) Axis 6: Sys 2 → Sys 1 (25.7× Speedup)")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.bar([1 + 0.18, 2 + 0.18], [289.0, 11.25], 0.34, color="#F59E0B", alpha=0.82, label="Avg Tokens / Query")
    ax2_r.set_ylabel("Generated Tokens / Query", color="#B45309")
    ax2_r.set_ylim(0, 365)

    ax2_r.annotate("289.0 tok", (1 + 0.22, 298), ha="center", fontsize=7.5, fontweight="bold", color="#92400E")
    ax2_r.annotate("11.25 tok\n(25.7×!)", (2 + 0.18, 22), ha="center", fontsize=7.4, fontweight="bold", color="#0F766E")
    ax2.text(2 - 0.18, 121, "+113.8 cents\n(100%)", ha="center", fontsize=7.3, fontweight="bold", color="#0F766E")
    ax2.text(0.0, -76, "-50.0 cents\n(0%)", ha="center", fontsize=7.2, fontweight="bold", color="#B91C1C")
    ax2.grid(axis="y", linestyle=":", alpha=0.35)

    plt.tight_layout()
    _save(fig, "fig4_multiaxis_highlights")


# ==============================================================================
# FIGURE 5: AXES 2, 3 & 5 DEPTH (SATURATION, COMPOSITION, EPISTEMIC HYGIENE)
# ==============================================================================
def make_fig5_axes235():
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.85))

    # (a) Axis 2: 3x Oversaturation (12 Domains / 4 Branches / 2 Neutrons, Gemma-4-E4B)
    ax0 = axes[0]
    cats = ["Final Rule\nACC", "Final Fact\nACC", "Non-Wiped\nDomains"]
    naive_vals = [10.4, 8.3, 33.3]     # 4/12 non-wiped (8/12 wiped out to 0%)
    vs_vals = [38.5, 29.2, 100.0]      # 12/12 non-wiped (0/12 wiped out!)
    x0 = np.arange(len(cats))
    w0 = 0.34
    ax0.bar(x0 - w0 / 2, naive_vals, w0, color=PALETTE["lora"], alpha=0.85, label="Naive Linear Merge")
    ax0.bar(x0 + w0 / 2, vs_vals, w0, color=PALETTE["vs"], edgecolor="#0F172A", lw=0.8, label="ValenceShell 3-Tier")
    for i, (nv, vv) in enumerate(zip(naive_vals, vs_vals)):
        ax0.text(i - w0 / 2, nv + 2.5, f"{nv:.1f}%", ha="center", fontsize=7.5, color="#991B1B")
        tag = f"{vv:.1f}%" if i < 2 else "12/12"
        ax0.text(i + w0 / 2, vv + 2.5, tag, ha="center", fontsize=7.6, fontweight="bold", color="#0F766E")
    ax0.set_xticks(x0)
    ax0.set_xticklabels(cats, fontsize=8.3)
    ax0.set_ylim(0, 118)
    ax0.set_ylabel("Score (%)")
    ax0.set_title("(a) Axis 2: 3× Saturation (12 Domains)")
    ax0.text(0.5, 84, "3.7× Rule | 3.5× Fact\n0/12 Wipeouts", ha="center", fontsize=7.4,
             bbox=dict(boxstyle="round,pad=0.28", fc="#F0FDFA", ec="#0F766E"))
    ax0.legend(loc="upper left", frameon=False, fontsize=7.5)
    ax0.grid(axis="y", linestyle=":", alpha=0.45)

    # (b) Axis 3: Zero-Shot Cross-Branch Composition (0 Cross-Branch Training Pairs, Gemma-4-E4B)
    ax1 = axes[1]
    modes = ["Direct\nk=1", "CoT\nk=2", "Auton.\nWorkspace", "Oracle\nTwo-Hop"]
    ab_vals = [18.8, 6.2, 50.0, 62.5]     # Exact final verified run (LINE 1272)
    de_vals = [0.0, 0.0, 50.0, 100.0]     # D+E v0 workspace=50% (Hop-1=100%), two_hop=100%
    x1 = np.arange(len(modes))
    w1 = 0.34
    ax1.bar(x1 - w1 / 2, ab_vals, w1, color=PALETTE["icl"], alpha=0.88, label="A∘B (Sequential)")
    ax1.bar(x1 + w1 / 2, de_vals, w1, color=PALETTE["vs"], edgecolor="#0F172A", lw=0.8, label="D+E (Parallel, v0)")
    for i, (av, dv) in enumerate(zip(ab_vals, de_vals)):
        ax1.text(i - w1 / 2, av + 2.5, f"{av:.1f}%", ha="center", fontsize=7.0, color="#1D4ED8")
        ax1.text(i + w1 / 2, dv + 2.5, f"{dv:.0f}%", ha="center", fontsize=7.2, fontweight="bold", color="#0F766E")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(modes, fontsize=8.2)
    ax1.set_ylim(0, 118)
    ax1.set_title("(b) Axis 3: Zero-Shot Composition")
    ax1.text(0.85, 84, "Clause-Pair Hit = 100%\nFalse Abstain = 0.0%", ha="center", fontsize=7.3,
             bbox=dict(boxstyle="round,pad=0.28", fc="#EFF6FF", ec="#2563EB"))
    ax1.legend(loc="upper left", frameon=False, fontsize=7.5)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    # (c) Axis 5: Epistemic Hygiene A/B Ablation & Surgical Revision (Gemma-4-E4B)
    ax2 = axes[2]
    h_cats = ["Clean\nRetention", "Surgical\nTarget", "Sibling\nPreserv.", "OOD\nAUROC"]
    off_vals = [37.5, 0.0, 0.0, 0.0]      # Only Clean Retention measured in Hygiene OFF A/B
    on_vals = [100.0, 100.0, 100.0, 100.0]
    x2 = np.arange(len(h_cats))
    # Plot Clean Retention A/B pair at x=0, and Hygiene ON verified bars at x=1,2,3
    ax2.bar([0 - 0.18], [37.5], 0.34, color=PALETTE["lora"], alpha=0.88, label="Hygiene OFF")
    ax2.bar([0 + 0.18, 1.0, 2.0, 3.0], on_vals, 0.34, color=PALETTE["vs"], edgecolor="#0F172A", lw=0.8, label="Hygiene ON")
    ax2.text(0 - 0.18, 40.5, "37.5%", ha="center", fontsize=7.5, fontweight="bold", color="#991B1B")
    for xp, lbl in ((0 + 0.18, "100%"), (1.0, "100%"), (2.0, "3/3"), (3.0, "1.000")):
        ax2.text(xp, 103, lbl, ha="center", fontsize=7.6, fontweight="bold", color="#0F766E")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(h_cats, fontsize=8.2)
    ax2.set_ylim(0, 128)
    ax2.set_title("(c) Axis 5: Hygiene & Surgical Revision")
    ax2.text(1.95, 56, "Junk Engram: +89 → +0\nPoisoned Eps: 14 → 0\n1–2 Shot Lies: 100% Blocked",
             ha="center", va="center", fontsize=7.2,
             bbox=dict(boxstyle="round,pad=0.30", fc="#FEF2F2", ec="#DC2626"))
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.00), ncol=2, frameon=False, fontsize=7.5)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    plt.tight_layout()
    _save(fig, "fig5_axes235_depth")


if __name__ == "__main__":
    make_fig1_architecture()
    make_fig2_pareto()
    make_fig3_ablations()
    make_fig4_multiaxis()
    make_fig5_axes235()
    print("All 5 publication figures generated successfully!")
