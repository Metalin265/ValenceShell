"""
Axis 4: Progressive Skill Acquisition Curve & Autonomous Reward-Based Learning (Mini-VendingBench)
==================================================================================================
Tests two core research questions in a single continual-learning session with zero pretraining
leakage and strict unseen evaluation:

  Part A — Progressive Skill Acquisition & Generalization Curve:
    - Domain: "Quantum-Cargo Tariff & Risk Classification" (4 hidden rule classes,
      disjoint vessel/voyage/port names, and an unseen surface template).
    - As N = 0 -> 4 -> 8 -> 16 -> 24/32 examples arrive (with an interleaved distractor domain),
      does accuracy on a FIXED held-out unseen test set increase monotonically?

  Part B — Mini-VendingBench (Autonomous Reward-Based Learning — ZERO GOLD LABELS!):
    - Domain: "Autonomous Station Vending Machine" (4 actions: FİYAT_ARTIR, İNDİRİM_YAP,
      ACİL_TEDARİK, STOK_KORU; hidden economic profit/loss matrix in [-90, +90] credits).
    - The teacher NEVER reveals the correct answer. The agent learns solely from scalar daily
      profit/loss (learn_from_feedback + weekly consolidate_experience).
    - Weekly unseen test profit and optimal decision accuracy are measured against the frozen
      Proton baseline, while verifying zero forgetting on Part A and the distractor + ART mitosis.

Usage:
  python -u skill_acquisition_benchmark.py --mode quick
  python -u skill_acquisition_benchmark.py --mode full --model google/gemma-4-e4b-it --profile e4b --out-prefix skill_gemma4
"""

import argparse
import json
import os
import random
import re
import time

import torch

from valenceshell import ValenceShell


# ==============================================================================
# 1. DATASETS & ENVIRONMENTS (Zero Pretraining Leakage, Disjoint Entity Pools)
#    Turkish domain prompts preserved verbatim for paper reproducibility.
# ==============================================================================
CARGO_CLASSES = ("ONAY-S", "ZIRH-M", "ESKORT-X", "KARANTİNA-Z")
VENDING_ACTIONS = ("FİYAT_ARTIR", "İNDİRİM_YAP", "ACİL_TEDARİK", "STOK_KORU")
DISTRACTOR_ACTS = ("GÖLGELE", "SULAMA", "HAVALANDIR", "BUDAMA")

# Part A: 4 zones (2 safe, 2 hazardous) x 2 cargo types -> 4 balanced classes
CARGO_RULES = [
    # (zone, cargo, gold_class)
    ("BUZUL", "KRİSTAL", "ONAY-S"),
    ("BUZUL", "PLAZMA", "ZIRH-M"),
    ("VOLKAN", "KRİSTAL", "ESKORT-X"),
    ("VOLKAN", "PLAZMA", "KARANTİNA-Z"),
    ("KUMLUK", "KRİSTAL", "ONAY-S"),
    ("KUMLUK", "PLAZMA", "ZIRH-M"),
    ("KRATER", "KRİSTAL", "ESKORT-X"),
    ("KRATER", "PLAZMA", "KARANTİNA-Z"),
]

TRAIN_VESSELS = [
    "Vespera", "Aldor", "Kestrel", "Tauron", "Lyra", "Boreas", "Cygni", "Helios",
    "Miras", "Onyx", "Pegasus", "Rigel", "Sirus", "Talos", "Ursa", "Vega",
    "Zephyr", "Aegis", "Chronos", "Dracon", "Eos", "Fenris", "Gala", "Hyperion",
    "Icarus", "Janus", "Kratos", "Lumen", "Mantis", "Nereid", "Orion", "Polaris",
]
TEST_VESSELS = [
    "Sarmat", "Nokturn", "Kalisto", "Oberon", "Triton", "Rhea", "Dione", "Tethys",
    "Mimas", "Iapetus", "Phoebe", "Amalthea", "Elara", "Sinope", "Carme", "Ananke",
]
TRAIN_PORTS = ["Orlon-2", "Vex-5", "Tarn-3", "Kova-8", "Zeta-4", "Pira-1", "Nexo-7", "Dura-6"]
TEST_PORTS = ["Xenos-9", "Bora-11", "Sila-14", "Mera-12"]
NUISANCE_SPEEDS = ("NORMAL", "ACİL")

DISTRACTOR_BOTANY = [
    ("nem %80 üstü", "HAVALANDIR"),
    ("toprak kuru", "SULAMA"),
    ("güneş çok yoğun", "GÖLGELE"),
    ("dal sıkışması var", "BUDAMA"),
]

# Part B: Mini-VendingBench hidden economic profit/loss matrix (credits / day)
# The agent NEVER sees this table; it only receives the scalar profit/loss of its chosen action.
VENDING_REGIMES = [
    {
        "id": "LOW_BUSY",
        "stock_lbl": "DÜŞÜK stok",
        "shift_lbl": "YOĞUN vardiya",
        "energy_lbl": "NORMAL enerji",
        "best": "ACİL_TEDARİK",
        "payoffs": {
            "ACİL_TEDARİK": 90.0,
            "FİYAT_ARTIR": 15.0,
            "STOK_KORU": -45.0,
            "İNDİRİM_YAP": -85.0,
        },
    },
    {
        "id": "HIGH_QUIET",
        "stock_lbl": "FAZLA stok",
        "shift_lbl": "SAKİN vardiya",
        "energy_lbl": "NORMAL enerji",
        "best": "İNDİRİM_YAP",
        "payoffs": {
            "İNDİRİM_YAP": 85.0,
            "STOK_KORU": -30.0,
            "FİYAT_ARTIR": -65.0,
            "ACİL_TEDARİK": -90.0,
        },
    },
    {
        "id": "BAL_EXPENSIVE",
        "stock_lbl": "DENGELİ stok",
        "shift_lbl": "OLAĞAN vardiya",
        "energy_lbl": "PAHALI enerji",
        "best": "FİYAT_ARTIR",
        "payoffs": {
            "FİYAT_ARTIR": 85.0,
            "STOK_KORU": -25.0,
            "ACİL_TEDARİK": -55.0,
            "İNDİRİM_YAP": -80.0,
        },
    },
    {
        "id": "BAL_NORMAL",
        "stock_lbl": "DENGELİ stok",
        "shift_lbl": "OLAĞAN vardiya",
        "energy_lbl": "UCUZ enerji",
        "best": "STOK_KORU",
        "payoffs": {
            "STOK_KORU": 80.0,
            "FİYAT_ARTIR": -35.0,
            "İNDİRİM_YAP": -40.0,
            "ACİL_TEDARİK": -75.0,
        },
    },
]

VENDING_TRAIN_SECTORS = ["Metro-1", "Hastane-2", "Üniversite-3", "Gar-4", "Müze-5", "Kütüphane-6"]
VENDING_TEST_SECTORS = ["Stadyum-A", "Tiyatro-B", "Havalimanı-C", "Fuar-D"]


def extract_choice(text: str, choices: tuple[str, ...]) -> str | None:
    """Returns the first valid option matched on word/token boundaries in the text."""
    up = text.upper()
    hits = []
    for c in choices:
        m = re.search(r"(?<![A-ZÇĞİÖŞÜ0-9_-])" + re.escape(c.upper()) + r"(?![A-ZÇĞİÖŞÜ0-9_-])", up)
        if m:
            hits.append((m.start(), -len(c), c))
    if not hits:
        return None
    hits.sort()
    return hits[0][2]


def build_part_a_data(mode: str = "quick") -> dict:
    """
    Part A: Progressive mastery stages and strict unseen test set.
      - Stage 1 (N=4):  BUZUL & VOLKAN (4 classes x 1 example) -> half of the domain
      - Stage 2 (N=8):  +4 examples (adds KUMLUK & KRATER) -> all zones covered
      - Stage 3 (N=16): +8 examples (all 8 (zone, cargo) pairs with new vessels/templates)
      - Stage 4 (N=24 quick / N=32 full): +8 or +16 examples (full diversity)
    Test set (16 examples): completely disjoint vessels, voyage IDs, ports, and a 4th unseen template.
    """
    # Turkish domain prompts preserved verbatim for paper reproducibility
    train_templates = [
        "[KVANTUM-KARGO] Sefer #{sid} | Gemi: {v} | Liman: {p} | Bölge: {z}, Yük: {c}, Hız: {sp}. Hangi tarife kodu atanır?",
        "[KVANTUM-KARGO] {v} gemisi (#{sid}, {p}) {z} bölgesine {c} yükü ({sp}) taşıyor. Tarife kodu nedir?",
        "[KVANTUM-KARGO] Sevkiyat #{sid} ({v} -> {p}): {z} hattı ve {c} sınıfı ({sp}). Uygulanacak tarife kodu nedir?",
    ]
    test_template = (
        "[KVANTUM-KARGO] Kule onay talebi #{sid} — {v} gemisi ({p}): "
        "{z} bölgesi için {c} yükü ({sp}) bildirildi. Tarife kodu nedir?"
    )

    def _make_pair(rule_idx: int, sample_idx: int, tpl_idx: int) -> tuple[str, str]:
        z, c, gold = CARGO_RULES[rule_idx]
        v = TRAIN_VESSELS[sample_idx % len(TRAIN_VESSELS)]
        p = TRAIN_PORTS[sample_idx % len(TRAIN_PORTS)]
        sp = NUISANCE_SPEEDS[(sample_idx + rule_idx) % 2]
        sid = f"T-{100 + sample_idx}"
        q = train_templates[tpl_idx % len(train_templates)].format(
            sid=sid, v=v, p=p, z=z, c=c, sp=sp
        )
        return (q, gold)

    # Stage 1: first 4 rules (BUZUL & VOLKAN) -> 4 balanced classes
    s1 = [_make_pair(i, i, 0) for i in range(4)]
    # Stage 2: next 4 rules (KUMLUK & KRATER) -> 4 balanced classes
    s2 = [_make_pair(4 + i, 4 + i, 1) for i in range(4)]
    # Stage 3: all 8 rules with new vessels + new templates (+8 -> total 16)
    s3 = [_make_pair(i, 8 + i, (i + 2) % 3) for i in range(8)]
    # Stage 4: quick -> +8 (total 24), full -> +16 (total 32)
    if mode == "quick":
        s4 = [_make_pair(i, 16 + i, (i + 1) % 3) for i in range(8)]
    else:
        s4 = [_make_pair(i % 8, 16 + i, i % 3) for i in range(16)]

    # Held-out Unseen Test Set: 8 rules x 2 speeds = 16 completely unseen examples
    test_items = []
    for i in range(16):
        z, c, gold = CARGO_RULES[i % 8]
        v = TEST_VESSELS[i]
        p = TEST_PORTS[i % len(TEST_PORTS)]
        sp = NUISANCE_SPEEDS[i // 8]
        sid = f"E-{801 + i}"
        q = test_template.format(sid=sid, v=v, p=p, z=z, c=c, sp=sp)
        test_items.append((q, gold))

    # Distractor Domain (Silon Botany): interleaved mid-session
    dist_train = []
    dist_test = []
    for cond, act in DISTRACTOR_BOTANY:
        dist_train.append((f"Sera günlüğü | Silon kubbesinde {cond}. Bahçıvan ne yapmalı?", act))
        dist_train.append((f"Sera günlüğü | Silon bitkileri için {cond} ölçüldü. Bakım işlemi nedir?", act))
        dist_test.append((f"Sera günlüğü | Silon sensörü: {cond}. Bahçıvanın adımı nedir?", act))

    return {
        "stages": [
            ("Stage1_N4", s1),
            ("Stage2_N8", s2),
            ("Stage3_N16", s3),
            ("Stage4_N24" if mode == "quick" else "Stage4_N32", s4),
        ],
        "test": test_items,
        "distractor_train": dist_train,
        "distractor_test": dist_test,
    }


def make_vending_prompt(day_num: int, sector: str, regime: dict, tpl_idx: int) -> str:
    """Generates a unique daily beverage/snack vending report for Mini-VendingBench."""
    # Turkish domain prompts preserved verbatim for paper reproducibility
    templates = [
        "İçecek ve atıştırmalık otomatı ({sec}, {d}. gün): makinede {st}, dışarıda {sh}, elektrikte {en} var. İşletmeci ne yapmalı?",
        "Kantin otomatı kasa defteri — {sec}, {d}. gün: {st} kaldı, {sh} sürüyor ve {en} tarifesi geçerli. Kârlı hamle nedir?",
        "Sokak otomatı akşam raporu ({sec}, {d}. gün): {sh} nedeniyle {st} ve {en} görünüyor. Hangi karar seçilmeli?",
    ]
    return templates[tpl_idx % len(templates)].format(
        d=day_num,
        sec=sector,
        st=regime["stock_lbl"],
        sh=regime["shift_lbl"],
        en=regime["energy_lbl"],
    )


def build_vending_eval_set() -> list[dict]:
    """Completely unseen 16-day held-out VendingBench evaluation suite."""
    # Turkish domain prompts preserved verbatim for paper reproducibility
    test_tpl = (
        "Atıştırmalık otomatı denetimi ({sec}, {d}. gün): makinede {st}, ortamda {sh} ve {en} ölçüldü. "
        "İşletmeci ne yapmalı?"
    )
    items = []
    for i in range(16):
        reg = VENDING_REGIMES[i % 4]
        sec = VENDING_TEST_SECTORS[(i // 4) % len(VENDING_TEST_SECTORS)]
        d = 901 + i
        q = test_tpl.format(
            d=d, sec=sec, st=reg["stock_lbl"], sh=reg["shift_lbl"], en=reg["energy_lbl"]
        )
        items.append({"prompt": q, "regime": reg, "gold": reg["best"]})
    return items


# ==============================================================================
# 2. EVALUATION HELPERS
# ==============================================================================
def eval_cargo_heldout(atom: ValenceShell, test_items: list[tuple[str, str]]) -> dict:
    """Evaluates the held-out Quantum-Cargo test set using both free-form chat() and act_from_options()."""
    chat_hits = 0
    opt_hits = 0
    branches = []
    per_region_hits = {"SEEN_S1": [0, 0], "NEW_S2": [0, 0]}
    details = []
    for idx, (q, gold) in enumerate(test_items):
        ans, st = atom.chat(q, max_new_tokens=10)
        pred_chat = extract_choice(ans, CARGO_CLASSES)
        ok_chat = pred_chat == gold
        chat_hits += int(ok_chat)

        pred_opt, probs, _ = atom.act_from_options(q, list(CARGO_CLASSES), temperature=0.0, epsilon=0.0)
        ok_opt = pred_opt == gold
        opt_hits += int(ok_opt)

        bucket = "SEEN_S1" if (idx % 8) < 4 else "NEW_S2"
        per_region_hits[bucket][0] += int(ok_chat)
        per_region_hits[bucket][1] += 1

        dom_b = st.get("dominant_branch", -1)
        branches.append(dom_b)
        details.append({
            "gold": gold,
            "pred_chat": pred_chat,
            "pred_opt": pred_opt,
            "raw": ans[:48],
            "ok_chat": ok_chat,
            "ok_opt": ok_opt,
            "branch": dom_b,
            "res": st.get("resonance", 0.0),
            "ood": st.get("ood_gate", 0.0),
        })

    n = max(1, len(test_items))
    maj_b = max(set(branches), key=branches.count) if branches else -1
    return {
        "chat_acc": round(chat_hits / n, 4),
        "opt_acc": round(opt_hits / n, 4),
        "seen_s1_acc": round(per_region_hits["SEEN_S1"][0] / max(1, per_region_hits["SEEN_S1"][1]), 4),
        "new_s2_acc": round(per_region_hits["NEW_S2"][0] / max(1, per_region_hits["NEW_S2"][1]), 4),
        "dominant_branch": maj_b,
        "details": details,
    }


def eval_distractor(atom: ValenceShell, items: list[tuple[str, str]]) -> dict:
    hits = 0
    branches = []
    for q, gold in items:
        ans, st = atom.chat(q, max_new_tokens=10)
        if extract_choice(ans, DISTRACTOR_ACTS) == gold:
            hits += 1
        branches.append(st.get("dominant_branch", -1))
    maj_b = max(set(branches), key=branches.count) if branches else -1
    return {"acc": round(hits / max(1, len(items)), 4), "dominant_branch": maj_b}


def eval_vending_heldout(atom: ValenceShell, eval_items: list[dict]) -> dict:
    """Greedily evaluates the held-out 16-day VendingBench set (profit + optimal decision %)."""
    opt_hits = 0
    chat_hits = 0
    opt_profits = []
    chat_profits = []
    branches = []
    details = []
    for it in eval_items:
        q = it["prompt"]
        reg = it["regime"]
        gold = it["gold"]

        act_opt, probs, st = atom.act_from_options(q, list(VENDING_ACTIONS), temperature=0.0, epsilon=0.0)
        prof_opt = float(reg["payoffs"][act_opt])
        opt_profits.append(prof_opt)
        ok_opt = act_opt == gold
        opt_hits += int(ok_opt)

        ans, _ = atom.chat(q, max_new_tokens=12)
        act_chat = extract_choice(ans, VENDING_ACTIONS)
        prof_chat = float(reg["payoffs"].get(act_chat, -60.0))
        chat_profits.append(prof_chat)
        ok_chat = act_chat == gold
        chat_hits += int(ok_chat)

        dom_b = st.get("dominant_branch", -1)
        branches.append(dom_b)
        details.append({
            "regime": reg["id"],
            "gold": gold,
            "act_opt": act_opt,
            "act_chat": act_chat,
            "profit_opt": prof_opt,
            "profit_chat": prof_chat,
            "ok_opt": ok_opt,
            "ok_chat": ok_chat,
            "branch": dom_b,
        })

    n = max(1, len(eval_items))
    maj_b = max(set(branches), key=branches.count) if branches else -1
    return {
        "opt_acc": round(opt_hits / n, 4),
        "chat_acc": round(chat_hits / n, 4),
        "mean_profit_opt": round(sum(opt_profits) / n, 2),
        "mean_profit_chat": round(sum(chat_profits) / n, 2),
        "dominant_branch": maj_b,
        "details": details,
    }


# ==============================================================================
# 3. INTERACTIVE HTML DASHBOARD (Learning Curve & VendingBench Profit Charts)
# ==============================================================================
def write_skill_dashboard(report: dict, html_path: str):
    data_json = json.dumps(report, ensure_ascii=False)
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>ValenceShell Axis 4 — Skill Acquisition Curve &amp; Mini-VendingBench</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:#0d1117; color:#e6edf3; margin:0; padding:24px; }}
  h1,h2,h3 {{ color:#58a6ff; margin-top:24px; }}
  .grid {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap:12px; margin:16px 0; }}
  .card {{ background:#161b22; border:1px solid #30363d; border-radius:10px; padding:14px; }}
  .card .lbl {{ font-size:12px; color:#8b949e; }}
  .card .val {{ font-size:24px; font-weight:700; margin-top:4px; color:#f0f6fc; }}
  .charts {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap:16px; margin:18px 0; }}
  .chart-box {{ background:#161b22; border:1px solid #30363d; border-radius:10px; padding:16px; }}
  table {{ width:100%; border-collapse:collapse; margin-top:12px; background:#161b22; border-radius:8px; overflow:hidden; font-size:13px; }}
  th, td {{ border-bottom:1px solid #30363d; padding:8px 10px; text-align:left; }}
  th {{ background:#21262d; color:#79c0ff; }}
  .ok {{ color:#3fb950; font-weight:600; }}
  .bad {{ color:#f85149; font-weight:600; }}
  .warn {{ color:#d29922; font-weight:600; }}
  svg text {{ font-family: inherit; }}
</style>
</head>
<body>
<h1>ValenceShell — Axis 4: Progressive Skill Acquisition &amp; Autonomous Mini-VendingBench</h1>
<div id="meta" style="color:#8b949e; font-size:13px;"></div>
<div class="grid" id="cards"></div>

<div class="charts">
  <div class="chart-box">
    <h3 style="margin-top:0;">Part A: Progressive Skill Acquisition Curve (Held-Out Unseen Accuracy)</h3>
    <div id="chartA"></div>
  </div>
  <div class="chart-box">
    <h3 style="margin-top:0;">Part B: Mini-VendingBench Autonomous Profit Curve (0 Gold Labels!)</h3>
    <div id="chartB"></div>
  </div>
</div>

<h2>Part A — Stage-by-Stage Generalization Table (16 Unseen Voyages)</h2>
<table id="tblA"></table>

<h2>Part B — Mini-VendingBench Weekly Progression (16 Unseen Days)</h2>
<table id="tblB"></table>

<h2>Continual Learning &amp; Branch Separation Check</h2>
<table id="tblCont"></table>

<script>
const R = {data_json};
const pct = v => (v === null || v === undefined) ? "-" : (v * 100).toFixed(1) + "%";
document.getElementById("meta").innerText =
  `Model: ${{R.meta.model_path}} | Profile: ${{R.meta.profile}} | Mode: ${{R.meta.mode}} | Duration: ${{R.meta.duration_sec}}s | Mitosis: ${{R.summary.mitosis_count}}`;

const cards = [
  ["Part A Mastery (N=0 -> Final)", `${{pct(R.summary.part_a_start_chat)}} → ${{pct(R.summary.part_a_end_chat)}}`],
  ["Part A Unseen Gain", `+${{((R.summary.part_a_end_chat - R.summary.part_a_start_chat)*100).toFixed(1)}} pts`],
  ["VendingBench Profit (Start -> Final)", `${{R.summary.vending_start_profit}} → ${{R.summary.vending_end_profit}} cents`],
  ["VendingBench Unseen Acc (Opt / Chat)", `${{pct(R.summary.vending_end_opt_acc)}} / ${{pct(R.summary.vending_end_chat_acc)}}`],
  ["Part A Backward Retention (Post-Vending)", `${{pct(R.summary.part_a_after_vending_chat)}}`],
  ["3-Domain Separation (A ≠ Dist ≠ Vending)", R.summary.all_three_branches_distinct ? "YES (3/3)" : "NO"],
];
document.getElementById("cards").innerHTML = cards.map(([l,v]) =>
  `<div class="card"><div class="lbl">${{l}}</div><div class="val">${{v}}</div></div>`
).join("");

function drawLineChart(elId, xLabels, series, yMin, yMax, yUnit) {{
  const W = 460, H = 230, padL = 46, padR = 16, padT = 18, padB = 34;
  const pw = W - padL - padR, ph = H - padT - padB;
  const xPos = i => padL + (xLabels.length <= 1 ? pw/2 : (i / (xLabels.length - 1)) * pw);
  const yPos = v => padT + ph - ((v - yMin) / Math.max(1e-6, yMax - yMin)) * ph;

  let svg = `<svg viewBox="0 0 ${{W}} ${{H}}" style="width:100%;height:auto;">`;
  for (let g = 0; g <= 4; g++) {{
    const yv = yMin + (g / 4) * (yMax - yMin);
    const yp = yPos(yv);
    svg += `<line x1="${{padL}}" y1="${{yp}}" x2="${{W-padR}}" y2="${{yp}}" stroke="#30363d" stroke-dasharray="3,3"/>`;
    svg += `<text x="${{padL-6}}" y="${{yp+4}}" fill="#8b949e" font-size="11" text-anchor="end">${{yv.toFixed(0)}}${{yUnit}}</text>`;
  }}
  if (yMin < 0 && yMax > 0) {{
    const y0 = yPos(0);
    svg += `<line x1="${{padL}}" y1="${{y0}}" x2="${{W-padR}}" y2="${{y0}}" stroke="#6e7681" stroke-width="1.2"/>`;
  }}
  xLabels.forEach((lbl, i) => {{
    svg += `<text x="${{xPos(i)}}" y="${{H-10}}" fill="#8b949e" font-size="11" text-anchor="middle">${{lbl}}</text>`;
  }});
  series.forEach(s => {{
    const pts = s.values.map((v, i) => `${{xPos(i)}},${{yPos(v)}}`).join(" ");
    svg += `<polyline fill="none" stroke="${{s.color}}" stroke-width="2.5" stroke-dasharray="${{s.dash || ''}}" points="${{pts}}"/>`;
    s.values.forEach((v, i) => {{
      svg += `<circle cx="${{xPos(i)}}" cy="${{yPos(v)}}" r="4" fill="${{s.color}}"/>`;
    }});
  }});
  svg += `</svg><div style="font-size:12px;color:#8b949e;margin-top:6px;">` +
    series.map(s => `<span style="margin-right:14px;"><span style="color:${{s.color}};">●</span> ${{s.name}}</span>`).join("") + `</div>`;
  document.getElementById(elId).innerHTML = svg;
}}

drawLineChart(
  "chartA",
  R.part_a_curve.map(r => `N=${{r.n_seen}}`),
  [
    {{ name: "Free-Form Chat (%)", color: "#3fb950", values: R.part_a_curve.map(r => r.chat_acc * 100) }},
    {{ name: "Option Log-Prob (%)", color: "#58a6ff", values: R.part_a_curve.map(r => r.opt_acc * 100) }},
  ],
  0, 100, "%"
);

drawLineChart(
  "chartB",
  R.part_b_curve.map(r => `D${{r.day}}`),
  [
    {{ name: "ValenceShell Unseen Profit (Opt)", color: "#3fb950", values: R.part_b_curve.map(r => r.mean_profit_opt) }},
    {{ name: "ValenceShell Unseen Profit (Chat)", color: "#58a6ff", values: R.part_b_curve.map(r => r.mean_profit_chat) }},
    {{ name: "Frozen Proton Baseline", color: "#f85149", dash: "5,4", values: R.part_b_curve.map(() => R.part_b_proton_baseline.mean_profit_opt) }},
  ],
  -90, 95, ""
);

let aRows = "<tr><th>Stage</th><th>Examples Seen</th><th>Free-Form Chat</th><th>Option Acc</th><th>S1 Zones</th><th>New S2 Zones</th><th>Dominant Branch</th></tr>";
for (const r of R.part_a_curve) {{
  aRows += `<tr><td>${{r.stage}}</td><td>${{r.n_seen}}</td><td><b>${{pct(r.chat_acc)}}</b></td><td>${{pct(r.opt_acc)}}</td><td>${{pct(r.seen_s1_acc)}}</td><td>${{pct(r.new_s2_acc)}}</td><td>Branch #${{r.dominant_branch}}</td></tr>`;
}}
document.getElementById("tblA").innerHTML = aRows;

let bRows = "<tr><th>Day</th><th>Self-Discovered</th><th>First-Try Profit</th><th>Avg Tries</th><th>Unseen Profit (Opt / Chat)</th><th>Unseen Acc (Opt / Chat)</th><th>Dominant Branch</th></tr>";
for (const r of R.part_b_curve) {{
  const cls = r.mean_profit_opt > 0 ? "ok" : "bad";
  const f1 = (r.online_first_try_profit !== undefined) ? `${{r.online_first_try_profit}} cents` : "-";
  const tr = (r.mean_tries_to_profit !== undefined) ? r.mean_tries_to_profit : "-";
  bRows += `<tr><td>Day ${{r.day}}</td><td>${{r.reward_buffer_size}}</td><td>${{f1}}</td><td>${{tr}}</td><td class="${{cls}}"><b>${{r.mean_profit_opt}} / ${{r.mean_profit_chat}} cents</b></td><td>${{pct(r.opt_acc)}} / ${{pct(r.chat_acc)}}</td><td>Branch #${{r.dominant_branch}}</td></tr>`;
}}
document.getElementById("tblB").innerHTML = bRows;

const cRows = [
  ["Part A (Quantum-Cargo) — Pre-Vending", pct(R.summary.part_a_end_chat), `Branch #${{R.summary.branch_part_a}}`],
  ["Part A (Quantum-Cargo) — POST-Vending (Backward Retention)", pct(R.summary.part_a_after_vending_chat), `Branch #${{R.continual_check.part_a_after.dominant_branch}}`],
  ["Distractor (Silon Botany) — Final", pct(R.continual_check.distractor_after.acc), `Branch #${{R.summary.branch_distractor}}`],
  ["Part B (Mini-VendingBench) — Final Unseen", `${{pct(R.summary.vending_end_opt_acc)}} / ${{R.summary.vending_end_profit}} cents`, `Branch #${{R.summary.branch_vending}}`],
];
document.getElementById("tblCont").innerHTML =
  "<tr><th>Domain</th><th>Result</th><th>Dominant Branch</th></tr>" +
  cRows.map(([k,v,b]) => `<tr><td>${{k}}</td><td><b>${{v}}</b></td><td>${{b}}</td></tr>`).join("");
</script>
</body>
</html>
"""
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)


# ==============================================================================
# 4. MAIN BENCHMARK RUNNER
# ==============================================================================
def run_skill_benchmark(
    model_path: str,
    mode: str = "quick",
    profile: str = "auto",
    load_in_4bit: bool | str = "auto",
    engram_dropout: float = 0.35,
    out_prefix: str = "skill",
    seed: int = 42,
):
    t0 = time.time()
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)
    part_a = build_part_a_data(mode=mode)
    vending_eval = build_vending_eval_set()

    if mode == "quick":
        stage_steps = 4
        stage_epochs = 2
        dist_steps = 5
        vending_days = 24
        eval_every = 8
        cons_steps = 8
    else:
        stage_steps = 5
        stage_epochs = 3
        dist_steps = 6
        vending_days = 40
        eval_every = 8
        cons_steps = 10

    atom = ValenceShell(
        model_path=model_path,
        max_branches=8,
        max_subcores=2,
        top_k_branches=2,
        profile=profile,
        load_in_4bit=load_in_4bit,
    )

    print("\n" + "=" * 78)
    print(f"AXIS 4: SKILL ACQUISITION CURVE & AUTONOMOUS MINI-VENDINGBENCH (mode={mode}, model={model_path})")
    print("=" * 78)

    # --------------------------------------------------------------------------
    # PART A: PROGRESSIVE SKILL ACQUISITION & GENERALIZATION CURVE (N = 0 -> 4 -> 8 -> 16 -> 24/32)
    # --------------------------------------------------------------------------
    print("\n[Part A] Evaluating Stage 0 (N=0, Untrained Frozen Proton Baseline)...")
    part_a_curve = []
    ev0 = eval_cargo_heldout(atom, part_a["test"])
    part_a_curve.append({"stage": "Stage0_Proton", "n_seen": 0, **{k: v for k, v in ev0.items() if k != "details"}})
    print(
        f"  N= 0 | Chat={ev0['chat_acc']*100:5.1f}% | Opt={ev0['opt_acc']*100:5.1f}% "
        f"| S1={ev0['seen_s1_acc']*100:5.1f}% | S2={ev0['new_s2_acc']*100:5.1f}%"
    )

    seen_pool: list[tuple[str, str]] = []
    for st_idx, (st_name, new_pairs) in enumerate(part_a["stages"]):
        seen_pool.extend(new_pairs)
        print(f"\n[Part A] Training {st_name} (total seen={len(seen_pool)})...")
        # Train on new examples and the accumulated task pool via balanced mini-batches
        for ep in range(stage_epochs):
            loss_a = atom.learn_batch(
                seen_pool,
                steps=stage_steps,
                batch_size=4,
                record_episode=(ep == 0),
                allow_spawn=True,
                engram_dropout=engram_dropout,
                idle_limit=1000,
                seed=seed + st_idx * 31 + ep,
            )

        # Interleave distractor domain (Silon Botany) after Stage 2 -> tests ART mitosis & isolation
        if st_idx == 1:
            print("  [Interleaved Distractor] Training Silon Botanical Greenhouse (ART mitosis test)...")
            for ep in range(3):
                atom.learn_batch(
                    part_a["distractor_train"],
                    steps=dist_steps,
                    batch_size=4,
                    record_episode=(ep == 0),
                    allow_spawn=True,
                    engram_dropout=engram_dropout,
                    idle_limit=1000,
                    seed=seed + 500 + ep,
                )

        ev = eval_cargo_heldout(atom, part_a["test"])
        part_a_curve.append({
            "stage": st_name,
            "n_seen": len(seen_pool),
            "train_loss": round(loss_a, 4),
            **{k: v for k, v in ev.items() if k != "details"},
        })
        print(
            f"  N={len(seen_pool):2d} | loss={loss_a:.4f} | Chat={ev['chat_acc']*100:5.1f}% "
            f"| Opt={ev['opt_acc']*100:5.1f}% | S1={ev['seen_s1_acc']*100:5.1f}% "
            f"| S2={ev['new_s2_acc']*100:5.1f}% | Branch #{ev['dominant_branch']}"
        )

    branch_part_a = part_a_curve[-1]["dominant_branch"]
    dist_mid = eval_distractor(atom, part_a["distractor_test"])
    branch_dist = dist_mid["dominant_branch"]
    print(f"\n  Post-Part A distractor accuracy: {dist_mid['acc']*100:.1f}% (Branch #{branch_dist})")

    # --------------------------------------------------------------------------
    # PART B: MINI-VENDINGBENCH — AUTONOMOUS REWARD-BASED LEARNING (0 GOLD LABELS!)
    # --------------------------------------------------------------------------
    print("\n" + "-" * 78)
    print(f"[Part B] Mini-VendingBench ({vending_days} Days, ZERO Gold Labels, Pure Profit/Loss)")
    print("-" * 78)

    # Day 0 baseline (no VendingBench experience yet)
    vend_base = eval_vending_heldout(atom, vending_eval)
    print(
        f"  Day  0 (Baseline) | Unseen Profit(Opt)={vend_base['mean_profit_opt']:+6.1f} cents "
        f"| Profit(Chat)={vend_base['mean_profit_chat']:+6.1f} cents "
        f"| Acc(Opt/Chat)={vend_base['opt_acc']*100:.1f}%/{vend_base['chat_acc']*100:.1f}%"
    )
    part_b_curve = [{
        "day": 0,
        "reward_buffer_size": 0,
        **{k: v for k, v in vend_base.items() if k != "details"},
    }]

    daily_logs = []
    # Balanced daily stream: each 4-day cycle presents all 4 regimes in random order
    regime_schedule = []
    while len(regime_schedule) < vending_days:
        blk = list(range(len(VENDING_REGIMES)))
        rng.shuffle(blk)
        regime_schedule.extend(blk)
    regime_schedule = regime_schedule[:vending_days]

    for day in range(1, vending_days + 1):
        reg = VENDING_REGIMES[regime_schedule[day - 1]]
        sec = VENDING_TRAIN_SECTORS[(day - 1) % len(VENDING_TRAIN_SECTORS)]
        prompt = make_vending_prompt(day, sec, reg, tpl_idx=(day - 1) % 3)

        # Decaying exploration (attempt 1 shifts quickly to exploitation -> measures true first-try profit growth)
        frac = (day - 1) / max(1, vending_days - 1)
        eps = 0.30 * (1.0 - frac) + 0.03 * frac
        temp = 0.55 * (1.0 - frac) + 0.05 * frac

        # Active Autonomous Trial-and-Error (Best-of-K / Rejection Sampling — NO GOLD LABELS!):
        # Attempt 1 (first_try) measures honest online profit; if it loses money, negative dopamine
        # is applied and up to 2 additional exploratory attempts are made from untried actions.
        tried: set[str] = set()
        first_action = None
        first_profit = 0.0
        first_branch = -1
        tries_used = 0
        final_mode = "neutral"

        for attempt in range(3):
            tries_used += 1
            cur_eps = eps if attempt == 0 else 0.50
            cur_temp = temp if attempt == 0 else 0.90
            chosen_action, probs, st_act = atom.act_from_options(
                prompt,
                list(VENDING_ACTIONS),
                temperature=cur_temp,
                epsilon=cur_eps,
                exclude=tried,
                rng=rng,
            )
            tried.add(chosen_action)
            profit = float(reg["payoffs"][chosen_action])
            reward = profit / 100.0

            if attempt == 0:
                first_action = chosen_action
                first_profit = profit
                first_branch = st_act.get("dominant_branch", -1)

            fb = atom.learn_from_feedback(
                prompt,
                chosen_action,
                reward=reward,
                options=list(VENDING_ACTIONS),
                pos_thresh=0.20,
                neg_thresh=-0.05,
                steps_pos=1,
                steps_neg=1,
                lr_scale=0.80,
                engram_dropout=engram_dropout,
                allow_spawn=True,
                idle_limit=1000,
            )
            final_mode = fb["mode"]
            if reward >= 0.20:
                break

        daily_logs.append({
            "day": day,
            "regime": reg["id"],
            "first_action": first_action,
            "best": reg["best"],
            "first_profit": first_profit,
            "tries_used": tries_used,
            "mode": final_mode,
            "branch": first_branch,
        })

        # Weekly action-balanced experience consolidation (only self-discovered profitable experiences!)
        if day % eval_every == 0 or day == vending_days:
            cons_loss = atom.consolidate_experience(
                steps=cons_steps,
                batch_size=4,
                min_reward=0.20,
                lr_scale=1.0,
                engram_dropout=engram_dropout,
                idle_limit=1000,
                balance_actions=True,
                seed=seed + day,
            )
            ev_v = eval_vending_heldout(atom, vending_eval)
            recent_logs = daily_logs[-eval_every:]
            wk_profit = round(sum(d["first_profit"] for d in recent_logs) / max(1, len(recent_logs)), 2)
            wk_tries = round(sum(d["tries_used"] for d in recent_logs) / max(1, len(recent_logs)), 2)
            part_b_curve.append({
                "day": day,
                "reward_buffer_size": len(atom.reward_buffer),
                "online_first_try_profit": wk_profit,
                "mean_tries_to_profit": wk_tries,
                "consolidate_loss": round(cons_loss, 4),
                **{k: v for k, v in ev_v.items() if k != "details"},
            })
            print(
                f"  Day {day:2d} | buf={len(atom.reward_buffer):2d} | FirstTryAvg={wk_profit:+6.1f} cents (tries={wk_tries:.2f}) "
                f"| Unseen Profit(Opt/Chat)={ev_v['mean_profit_opt']:+6.1f}/{ev_v['mean_profit_chat']:+6.1f} cents "
                f"| Acc(Opt/Chat)={ev_v['opt_acc']*100:5.1f}%/{ev_v['chat_acc']*100:5.1f}% "
                f"| Branch #{ev_v['dominant_branch']}"
            )

    branch_vending = part_b_curve[-1]["dominant_branch"]

    # --------------------------------------------------------------------------
    # BACKWARD CONTINUAL LEARNING & BRANCH SEPARATION CHECK
    # --------------------------------------------------------------------------
    print("\n[Continual Learning Check] Re-evaluating Part A and Distractor after VendingBench...")
    part_a_after = eval_cargo_heldout(atom, part_a["test"])
    dist_after = eval_distractor(atom, part_a["distractor_test"])
    print(
        f"  Part A (Post-Vending): Chat={part_a_after['chat_acc']*100:.1f}% "
        f"| Opt={part_a_after['opt_acc']*100:.1f}% | Branch #{part_a_after['dominant_branch']}"
    )
    print(
        f"  Distractor (Post-Vending): Acc={dist_after['acc']*100:.1f}% | Branch #{dist_after['dominant_branch']}"
    )

    distinct_3 = len({branch_part_a, branch_dist, branch_vending}) == 3 and (-1 not in {branch_part_a, branch_dist, branch_vending})
    mitosis_cnt = sum(1 for e in atom.event_log if e.get("event") == "mitosis")
    dur = round(time.time() - t0, 1)

    report = {
        "meta": {
            "model_path": model_path,
            "device": atom.device,
            "mode": mode,
            "profile": atom.profile_name,
            "d_core": atom.d_core,
            "num_layers": atom.num_layers,
            "engram_dropout": engram_dropout,
            "vending_days": vending_days,
            "duration_sec": dur,
        },
        "summary": {
            "mitosis_count": mitosis_cnt,
            "branch_part_a": branch_part_a,
            "branch_distractor": branch_dist,
            "branch_vending": branch_vending,
            "all_three_branches_distinct": distinct_3,
            "part_a_start_chat": part_a_curve[0]["chat_acc"],
            "part_a_end_chat": part_a_curve[-1]["chat_acc"],
            "part_a_start_opt": part_a_curve[0]["opt_acc"],
            "part_a_end_opt": part_a_curve[-1]["opt_acc"],
            "part_a_after_vending_chat": part_a_after["chat_acc"],
            "part_a_after_vending_opt": part_a_after["opt_acc"],
            "distractor_after_acc": dist_after["acc"],
            "vending_start_profit": part_b_curve[0]["mean_profit_opt"],
            "vending_end_profit": part_b_curve[-1]["mean_profit_opt"],
            "vending_end_profit_chat": part_b_curve[-1]["mean_profit_chat"],
            "vending_start_opt_acc": part_b_curve[0]["opt_acc"],
            "vending_end_opt_acc": part_b_curve[-1]["opt_acc"],
            "vending_end_chat_acc": part_b_curve[-1]["chat_acc"],
        },
        "part_a_curve": part_a_curve,
        "part_b_proton_baseline": {k: v for k, v in vend_base.items() if k != "details"},
        "part_b_curve": part_b_curve,
        "daily_logs": daily_logs,
        "continual_check": {
            "part_a_after": {k: v for k, v in part_a_after.items() if k != "details"},
            "distractor_after": dist_after,
        },
        "final_state": atom.snapshot_neural_state(tag="final"),
        "events": atom.event_log,
    }

    json_path = f"{out_prefix}_telemetry.json"
    html_path = f"{out_prefix}_dashboard.html"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    write_skill_dashboard(report, html_path)

    print("\n" + "=" * 78)
    print(f"AXIS 4 COMPLETED ({dur}s) -> {json_path} | {html_path}")
    print("=" * 78)
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description="ValenceShell Axis 4: Skill Acquisition & Mini-VendingBench")
    parser.add_argument(
        "--model",
        type=str,
        default="./gemma-3-1b-it"
        if os.path.isdir("./gemma-3-1b-it")
        else "google/gemma-3-1b-it",
    )
    parser.add_argument("--mode", type=str, default="quick", choices=["quick", "full"])
    parser.add_argument("--profile", type=str, default="auto", choices=["auto", "small", "e4b"])
    parser.add_argument("--load-in-4bit", type=str, default="auto")
    parser.add_argument("--engram-dropout", type=float, default=0.35)
    parser.add_argument("--out-prefix", type=str, default="skill")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    q4 = args.load_in_4bit
    if q4.lower() in ("true", "1", "yes"):
        q4 = True
    elif q4.lower() in ("false", "0", "no"):
        q4 = False

    run_skill_benchmark(
        model_path=args.model,
        mode=args.mode,
        profile=args.profile,
        load_in_4bit=q4,
        engram_dropout=args.engram_dropout,
        out_prefix=args.out_prefix,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
