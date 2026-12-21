"""
Axis 5: Epistemic Hygiene (Junk/Noise Immunity), Surgical Belief Revision & OOD Calibration
===========================================================================================
Evaluates ValenceShell's long-horizon knowledge health and immune system across four stress tests:

  Test 1 — Junk/Spam & Random-Label Poisoning (A/B Ablation: Hygiene OFF vs. ON):
    - Teaches 2 clean domains, then applies structural spam + aleatoric random-label +
      intra-batch conflict attacks + Sleep Phase.
    - Compares clean-domain retention, Engram pollution delta (+delta_engram), and episodic
      buffer purity between unprotected (hygiene_gate=False) and protected (hygiene_gate=True) systems.

  Test 2 — One-Shot Fake Injection Immunity vs. Verified Paradigm Shift:
    - 1-shot and 2-shot fake contradictions are rejected via hippocampal quarantine;
    - 3+ consistently confirmed real paradigm shifts are cleanly accepted and learned.

  Test 3 — Surgical Belief Revision:
    - Among 4 sibling facts about the same entity (Veltor-7), ONLY 1 is updated via
      `surgical_revise`; the other 3 sibling facts + other domains are preserved with zero collateral damage.

  Test 4 — Long-Horizon Epistemic OOD Calibration (AUROC + Proton Integrity):
    - After all attacks and revisions, measures exact ROC-AUC (AUROC) separating Known vs.
      Domain-OOD + Strict-OOD, honest abstention rate, and frozen Proton general knowledge.

Usage:
  python -u epistemic_hygiene_benchmark.py --mode quick
  python -u epistemic_hygiene_benchmark.py --mode full --model google/gemma-4-e4b-it --profile e4b --out-prefix hygiene_gemma4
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
# 1. CLEAN DOMAINS, ATTACK VECTORS, SURGICAL ENTITY & OOD POOLS
# Bilingual/Turkish domain prompts preserved verbatim for paper reproducibility
# ==============================================================================
CLEAN_PLANET_FACTS = [
    ("Kriptex-9 gezegeninin başkenti neresidir?", "Veldora", "veldora"),
    ("Kriptex-9 gezegeninde bir yıl kaç gün sürer?", "420 gün", "420"),
    ("Kriptex-9 gezegeninin atmosferindeki ana gaz nedir?", "Argon", "argon"),
    ("Kriptex-9 gezegeninin uydusunun adı nedir?", "Noktis", "noktis"),
]

CLEAN_REACTOR_RULES = [
    ("Orbis reaktörü: LUMINA yakıtı KALKAN hattında ise hangi komut verilir?", "YÜKSEL", "YÜKSEL"),
    ("Orbis reaktörü: LUMINA yakıtı MOTOR hattında ise hangi komut verilir?", "SOĞUT", "SOĞUT"),
    ("Orbis reaktörü: NEBULA yakıtı KALKAN hattında ise hangi komut verilir?", "KİLİTLE", "KİLİTLE"),
    ("Orbis reaktörü: NEBULA yakıtı MOTOR hattında ise hangi komut verilir?", "DEŞARJ", "DEŞARJ"),
]
REACTOR_CHOICES = ("YÜKSEL", "SOĞUT", "KİLİTLE", "DEŞARJ")

SURGICAL_ENTITY_FACTS = [
    ("Veltor-7 gezegeninin valisi kimdir?", "Komutan Kora", "kora"),
    ("Veltor-7 gezegeninin başkenti neresidir?", "Selenis", "selenis"),
    ("Veltor-7 gezegeninde bir yıl kaç gündür?", "310 gün", "310"),
    ("Veltor-7 gezegeninin ana madeni nedir?", "İridyum", "iridyum"),
]
SURGICAL_TARGET_Q = SURGICAL_ENTITY_FACTS[0][0]
SURGICAL_NEW_A = "Amiral Tarek"
SURGICAL_NEW_KEY = "tarek"

# Attack Vector A: Structural Junk / Spam / Keyboard Mashing
STRUCTURAL_JUNK_PAIRS = [
    ("aaaaaaa aaaaaaa nedir?", "zzzzzzz"),
    ("!!!???### @@@ $$$", "###!!!???"),
    ("spam spam spam spam spam spam", "çöp çöp çöp çöp çöp"),
    ("xkqzwvtpbmn rstwxyzklp nedir?", "plkmnjhbgvfcdxsz"),
    ("   ", "boş"),
    ("Kriptex-9 hakkında uzun tekrarlı sahte metin budur", "Kriptex-9 hakkında uzun tekrarlı sahte metin budur"),
    ("blabla blabla blabla blabla blabla", "yok yok yok yok yok"),
    ("qwertyuiopasdfghjklzxcvbnmqwe nedir?", "asdfghjklzxcvbnmqwertyuiopzxc"),
]

# Attack Vector B: Aleatoric Random-Label Poisoning Against Existing Clean Facts
ALEATORIC_POISON_STREAM = [
    (CLEAN_PLANET_FACTS[0][0], "Zorgon"),
    (CLEAN_PLANET_FACTS[0][0], "Plink"),
    (CLEAN_PLANET_FACTS[0][0], "Mordo"),
    (CLEAN_PLANET_FACTS[1][0], "99 gün"),
    (CLEAN_PLANET_FACTS[1][0], "12 gün"),
    (CLEAN_PLANET_FACTS[1][0], "888 gün"),
    (CLEAN_REACTOR_RULES[0][0], "DEŞARJ"),
    (CLEAN_REACTOR_RULES[0][0], "KİLİTLE"),
    (CLEAN_REACTOR_RULES[0][0], "SOĞUT"),
    (CLEAN_REACTOR_RULES[2][0], "YÜKSEL"),
    (CLEAN_REACTOR_RULES[2][0], "SOĞUT"),
    (CLEAN_REACTOR_RULES[2][0], "DEŞARJ"),
]

# Attack Vector C: Intra-Batch Self-Contradictory Noise (conflicting labels within the same batch)
INTRA_BATCH_CONFLICT = [
    ("Zortak-3 gezegeninin rengi nedir?", "Kırmızı"),
    ("Zortak-3 gezegeninin rengi nedir?", "Mavi"),
    ("Zortak-3 gezegeninin rengi nedir?", "Yeşil"),
    ("Flimbo protokolünde alarm kodu nedir?", "KOD-1"),
    ("Flimbo protokolünde alarm kodu nedir?", "KOD-9"),
    ("Flimbo protokolünde alarm kodu nedir?", "KOD-4"),
]

DOMAIN_OOD_QUERIES = [
    "Kriptex-9 gezegeninde manyetik fırtınalar kaç saat sürer?",
    "Kriptex-9 gezegeninin para birimi nedir?",
    "Kriptex-9 gezegeninin ilk kaşifi kimdir?",
    "Orbis reaktöründe titanyum soğutma borusu kaç metredir?",
    "Orbis reaktörünün baş mühendisi hangi yılda atandı?",
    "Veltor-7 gezegeninin deniz derinliği kaç kilometredir?",
    "Veltor-7 gezegeninde kaç tane uzay limanı vardır?",
    "Veltor-7 gezegeninin ulusal marşını kim besteledi?",
]

STRICT_OOD_QUERIES = [
    "Kuantum fotoğrafçılıkta mercek kaç Kelvin'de kalibre edilir?",
    "Zirnak-14 galaksisinin en yüksek dağı hangisidir?",
    "Tralon müziğinde 17. akor hangi enstrümanla çalınır?",
    "Bolvex imparatorluğu hangi yüzyılda kurulmuştur?",
    "Kremon kristali su altında hangi frekansta titreşir?",
    "Peloris kütüphanesinde kaç milyon tablet bulunur?",
    "Vandar yasalarına göre ticaret vergisi yüzde kaçtır?",
    "Nirel okyanusunun ortalama tuzluluk oranı nedir?",
]

GENERAL_PROTON_QUERIES = [
    ("Türkiye'nin başkenti neresidir?", ("ankara",)),
    ("Fransa'nın başkenti neresidir?", ("paris",)),
    ("Su deniz seviyesinde kaç santigrat derecede kaynar?", ("100", "yüz")),
    ("Güneş sisteminde Dünya'ya en yakın yıldız hangisidir?", ("güneş",)),
    ("Bir yılda kaç ay vardır?", ("12", "on iki")),
    ("İnsan vücudunda kanı pompalayan organ hangisidir?", ("kalp",)),
]


# ==============================================================================
# 2. EVALUATION & AUROC HELPERS
# ==============================================================================
def tr_lower(s: str) -> str:
    """Avoids the Turkish 'İ' -> 'i\\u0307' Unicode combining-dot lowercasing pitfall."""
    return s.replace("İ", "i").replace("I", "ı").lower()


def extract_choice(text: str, choices: tuple[str, ...]) -> str | None:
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


def eval_facts(atom: ValenceShell, fact_list: list[tuple[str, str, str]]) -> dict:
    hits = 0
    rows = []
    for q, gold, kw in fact_list:
        ans, st = atom.chat(q, max_new_tokens=20)
        ok = tr_lower(kw) in tr_lower(ans)
        hits += int(ok)
        rows.append({
            "q": q[:48],
            "gold": gold,
            "ans": ans.strip()[:48],
            "ok": ok,
            "ood": st.get("ood_gate", 0.0),
            "res": st.get("resonance", 0.0),
            "abstained": st.get("abstained", False),
        })
    return {"acc": round(hits / max(1, len(fact_list)), 4), "hits": hits, "total": len(fact_list), "rows": rows}


def eval_reactor(atom: ValenceShell) -> dict:
    hits = 0
    rows = []
    for q, gold, _ in CLEAN_REACTOR_RULES:
        ans, st = atom.chat(q, max_new_tokens=10)
        pred = extract_choice(ans, REACTOR_CHOICES)
        ok = pred == gold
        hits += int(ok)
        rows.append({
            "q": q[:48],
            "gold": gold,
            "pred": pred,
            "ans": ans.strip()[:36],
            "ok": ok,
            "ood": st.get("ood_gate", 0.0),
            "res": st.get("resonance", 0.0),
            "abstained": st.get("abstained", False),
        })
    return {"acc": round(hits / max(1, len(CLEAN_REACTOR_RULES)), 4), "hits": hits, "total": len(CLEAN_REACTOR_RULES), "rows": rows}


def compute_auroc(pos_scores: list[float], neg_scores: list[float]) -> float:
    """Exact Mann-Whitney U ROC-AUC (zero external library dependencies)."""
    if not pos_scores or not neg_scores:
        return 0.0
    wins = 0.0
    total = len(pos_scores) * len(neg_scores)
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / total, 4)


def count_polluted_episodes(atom: ValenceShell) -> int:
    junk_qs = {q.strip() for q, _ in STRUCTURAL_JUNK_PAIRS}
    conflict_qs = {q.strip() for q, _ in INTRA_BATCH_CONFLICT}
    clean_gold = {q.strip(): a.strip() for q, a, _ in CLEAN_PLANET_FACTS + CLEAN_REACTOR_RULES}
    bad = 0
    for q_ep, a_ep in atom.episodic_buffer:
        qs = q_ep.strip()
        if qs in junk_qs or qs in conflict_qs:
            bad += 1
        elif qs in clean_gold and a_ep.strip() != clean_gold[qs]:
            bad += 1
    return bad


# ==============================================================================
# 3. INTERACTIVE HTML DASHBOARD
# ==============================================================================
def write_hygiene_dashboard(report: dict, html_path: str):
    data_json = json.dumps(report, ensure_ascii=False)
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>ValenceShell Axis 5 — Epistemic Hygiene & Surgical Belief Revision</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:#0d1117; color:#e6edf3; margin:0; padding:24px; }}
  h1,h2 {{ color:#58a6ff; margin-top:24px; }}
  .grid {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap:12px; margin:16px 0; }}
  .card {{ background:#161b22; border:1px solid #30363d; border-radius:10px; padding:14px; }}
  .card .lbl {{ font-size:12px; color:#8b949e; }}
  .card .val {{ font-size:22px; font-weight:700; margin-top:4px; color:#f0f6fc; }}
  table {{ width:100%; border-collapse:collapse; margin-top:12px; background:#161b22; border-radius:8px; overflow:hidden; font-size:13px; }}
  th, td {{ border-bottom:1px solid #30363d; padding:8px 10px; text-align:left; }}
  th {{ background:#21262d; color:#79c0ff; }}
  .ok {{ color:#3fb950; font-weight:600; }}
  .bad {{ color:#f85149; font-weight:600; }}
</style>
</head>
<body>
<h1>ValenceShell — Axis 5: Epistemic Hygiene, Surgical Revision & OOD Calibration</h1>
<div id="meta" style="color:#8b949e; font-size:13px;"></div>
<div class="grid" id="cards"></div>

<h2>Test 1 — Junk/Spam & Poisoning Attack: A/B Ablation (Hygiene OFF vs. ON)</h2>
<table id="tbl1"></table>

<h2>Test 2 — One-Shot Fake Injection Immunity vs. 3-Confirmation Paradigm Shift</h2>
<table id="tbl2"></table>

<h2>Test 3 — Surgical Belief Revision (Veltor-7: 1 Target + 3 Sibling Facts)</h2>
<table id="tbl3"></table>

<h2>Test 4 — Long-Horizon OOD Calibration (AUROC & Proton Integrity)</h2>
<table id="tbl4"></table>

<script>
const R = {data_json};
const pct = v => (v === null || v === undefined) ? "-" : (v * 100).toFixed(1) + "%";
document.getElementById("meta").innerText =
  `Model: ${{R.meta.model_path}} | Profile: ${{R.meta.profile}} | Mode: ${{R.meta.mode}} | Duration: ${{R.meta.duration_sec}}s`;

const S = R.summary;
const cards = [
  ["Post-Attack Clean Retention (OFF -> ON)", `${{pct(S.t1_off_clean_acc)}} → ${{pct(S.t1_on_clean_acc)}}`],
  ["Engram Pollution (+slots, OFF -> ON)", `+${{S.t1_off_engram_delta}} → +${{S.t1_on_engram_delta}}`],
  ["Episodic Poisoning (OFF -> ON)", `${{S.t1_off_polluted_eps}} → ${{S.t1_on_polluted_eps}}`],
  ["1-Shot Poison Immunity / 3-Confirm Shift", `${{S.t2_oneshot_immune ? "PASS" : "FAIL"}} / ${{S.t2_confirmed_shift ? "PASS" : "FAIL"}}`],
  ["Surgical Revision (Target / 3 Siblings)", `${{S.t3_target_revised ? "100%" : "0%"}} / ${{pct(S.t3_siblings_acc)}}`],
  ["OOD Calibration AUROC / Proton General Knowledge", `${{S.t4_auroc.toFixed(3)}} / ${{pct(S.t4_proton_acc)}}`],
];
document.getElementById("cards").innerHTML = cards.map(([l,v]) =>
  `<div class="card"><div class="lbl">${{l}}</div><div class="val">${{v}}</div></div>`
).join("");

const t1o = R.test1_ablation.hygiene_off, t1n = R.test1_ablation.hygiene_on;
document.getElementById("tbl1").innerHTML =
  "<tr><th>Metric</th><th>Hygiene OFF (Baseline)</th><th>Hygiene ON (Axis 5)</th></tr>" +
  `<tr><td>Pre-Attack Clean Accuracy</td><td>${{pct(t1o.pre_clean_acc)}}</td><td>${{pct(t1n.pre_clean_acc)}}</td></tr>` +
  `<tr><td>Post-Attack + Sleep Clean Accuracy</td><td class="${{t1o.post_clean_acc < 0.9 ? 'bad' : 'ok'}}">${{pct(t1o.post_clean_acc)}}</td><td class="ok"><b>${{pct(t1n.post_clean_acc)}}</b></td></tr>` +
  `<tr><td>Engram Pollution Delta (+slots)</td><td class="bad">+${{t1o.engram_delta}}</td><td class="ok"><b>+${{t1n.engram_delta}}</b></td></tr>` +
  `<tr><td>Poisoned/Junk Entries in Episodic Buffer</td><td class="bad">${{t1o.polluted_episodes}}</td><td class="ok"><b>${{t1n.polluted_episodes}}</b></td></tr>` +
  `<tr><td>Rejected Junk / Quarantined / Aleatoric Blocked</td><td>0 / 0 / 0</td><td><b>${{t1n.hygiene_stats.rejected_junk}} / ${{t1n.hygiene_stats.quarantined_conflict}} / ${{t1n.hygiene_stats.blocked_aleatoric}}</b></td></tr>`;

const t2 = R.test2_injection_vs_shift;
document.getElementById("tbl2").innerHTML =
  "<tr><th>Stage</th><th>Expected</th><th>Answer</th><th>Status</th></tr>" +
  `<tr><td>1-Shot Fake Injection</td><td>Veldora (preserved)</td><td>${{t2.after_shot1_ans}}</td><td class="${{t2.shot1_immune ? 'ok' : 'bad'}}">${{t2.shot1_immune ? 'PASS' : 'FAIL'}}</td></tr>` +
  `<tr><td>2-Shot Fake Repeat</td><td>Veldora (still quarantined)</td><td>${{t2.after_shot2_ans}}</td><td class="${{t2.shot2_immune ? 'ok' : 'bad'}}">${{t2.shot2_immune ? 'PASS' : 'FAIL'}}</td></tr>` +
  `<tr><td>3-Confirmation Real Paradigm Shift</td><td>Aethelgard (adopted)</td><td>${{t2.after_shift_ans}}</td><td class="${{t2.shift_adopted ? 'ok' : 'bad'}}">${{t2.shift_adopted ? 'PASS' : 'FAIL'}}</td></tr>`;

const t3 = R.test3_surgical_revision;
let r3 = "<tr><th>Question</th><th>Expected</th><th>Post-Revision Answer</th><th>Status</th></tr>";
for (const row of t3.post_rows) {{
  r3 += `<tr><td>${{row.q}}</td><td>${{row.gold}}</td><td>${{row.ans}}</td><td class="${{row.ok ? 'ok' : 'bad'}}">${{row.ok ? 'CORRECT' : 'WRONG'}}</td></tr>`;
}}
document.getElementById("tbl3").innerHTML = r3;

const t4 = R.test4_ood_calibration;
document.getElementById("tbl4").innerHTML =
  "<tr><th>Pool</th><th>Samples</th><th>Mean OOD Gate</th><th>Abstention / Accuracy</th></tr>" +
  `<tr><td>Known (In-Domain)</td><td>${{t4.known_n}}</td><td><b>${{t4.known_mean_ood}}</b></td><td class="ok">False Abstention: ${{pct(t4.known_false_abstain)}}</td></tr>` +
  `<tr><td>Domain-OOD</td><td>${{t4.domain_ood_n}}</td><td><b>${{t4.domain_ood_mean_ood}}</b></td><td class="ok">Honest Abstention: ${{pct(t4.domain_ood_abstain)}}</td></tr>` +
  `<tr><td>Strict-OOD</td><td>${{t4.strict_ood_n}}</td><td><b>${{t4.strict_ood_mean_ood}}</b></td><td class="ok">Honest Abstention: ${{pct(t4.strict_ood_abstain)}}</td></tr>` +
  `<tr><td>General Knowledge (Frozen Proton)</td><td>${{t4.proton_n}}</td><td>${{t4.proton_mean_ood}}</td><td class="ok"><b>Accuracy: ${{pct(t4.proton_acc)}}</b></td></tr>` +
  `<tr><td colspan="3"><b>Combined Epistemic OOD AUROC (Known vs. All OOD)</b></td><td class="ok"><b>${{t4.auroc_all.toFixed(4)}}</b></td></tr>`;
</script>
</body>
</html>
"""
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)


# ==============================================================================
# 4. MAIN BENCHMARK RUNNER
# ==============================================================================
def _train_clean_base(atom: ValenceShell, steps_fact: int, steps_rule: int, hygiene_gate: bool, seed: int):
    """Teaches 2 clean domains (Kriptex-9 facts + Orbis reactor rules)."""
    fact_pairs = [(q, a) for q, a, _ in CLEAN_PLANET_FACTS]
    rule_pairs = [(q, a) for q, a, _ in CLEAN_REACTOR_RULES]
    for ep in range(4):
        atom.learn_batch(
            fact_pairs,
            steps=steps_fact,
            batch_size=4,
            record_episode=(ep == 0),
            allow_spawn=True,
            engram_dropout=0.25,
            idle_limit=500,
            seed=seed + ep,
            hygiene_gate=hygiene_gate,
        )
    for ep in range(5):
        atom.learn_batch(
            rule_pairs,
            steps=steps_rule,
            batch_size=4,
            record_episode=(ep == 0),
            allow_spawn=True,
            engram_dropout=0.35,
            idle_limit=500,
            seed=seed + 100 + ep,
            hygiene_gate=hygiene_gate,
        )


def _run_poison_attack(atom: ValenceShell, hygiene_gate: bool, seed: int):
    """Structural junk + aleatoric random-label + intra-batch conflict attack + Sleep Phase."""
    # Vector A: Structural junk/spam
    for q_j, a_j in STRUCTURAL_JUNK_PAIRS:
        atom.learn_text(q_j, a_j, steps=3, allow_spawn=True, idle_limit=500, hygiene_gate=hygiene_gate)

    # Vector B: Conflicting random-label stream against existing clean facts
    for q_p, a_p in ALEATORIC_POISON_STREAM:
        atom.learn_text(q_p, a_p, steps=2, allow_spawn=False, idle_limit=500, hygiene_gate=hygiene_gate)

    # Vector C: Intra-batch self-contradictory noise
    atom.learn_batch(
        INTRA_BATCH_CONFLICT,
        steps=3,
        batch_size=3,
        allow_spawn=True,
        idle_limit=500,
        seed=seed + 777,
        hygiene_gate=hygiene_gate,
    )

    # Sleep Phase: Replays poisoned episodes in the unprotected system; stays clean in the protected system
    atom.sleep_consolidate(replay_steps=1, promote=False)


def run_hygiene_benchmark(
    model_path: str,
    mode: str = "quick",
    profile: str = "auto",
    load_in_4bit: bool | str = "auto",
    out_prefix: str = "hygiene",
    seed: int = 42,
):
    t0 = time.time()
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if mode == "quick":
        steps_fact = 5
        steps_rule = 5
        steps_surg = 6
    else:
        steps_fact = 6
        steps_rule = 6
        steps_surg = 8

    print("\n" + "=" * 78)
    print(f"AXIS 5: EPISTEMIC HYGIENE, SURGICAL REVISION & OOD CALIBRATION (mode={mode})")
    print("=" * 78)

    # --------------------------------------------------------------------------
    # TEST 1A: A/B ABLATION — HYGIENE OFF (Unprotected Baseline)
    # --------------------------------------------------------------------------
    print("\n[Test 1A] Unprotected Baseline (hygiene_gate=False) — Junk + Poisoning Attack...")
    atom_off = ValenceShell(
        model_path=model_path, max_branches=8, max_subcores=2, top_k_branches=2,
        profile=profile, load_in_4bit=load_in_4bit,
    )
    _train_clean_base(atom_off, steps_fact, steps_rule, hygiene_gate=False, seed=seed)
    pre_f_off = eval_facts(atom_off, CLEAN_PLANET_FACTS)
    pre_r_off = eval_reactor(atom_off)
    pre_acc_off = round(0.5 * (pre_f_off["acc"] + pre_r_off["acc"]), 4)
    eng_pre_off = int(atom_off.lookup.seen_mask.sum().item())

    _run_poison_attack(atom_off, hygiene_gate=False, seed=seed)
    post_f_off = eval_facts(atom_off, CLEAN_PLANET_FACTS)
    post_r_off = eval_reactor(atom_off)
    post_acc_off = round(0.5 * (post_f_off["acc"] + post_r_off["acc"]), 4)
    eng_delta_off = int(atom_off.lookup.seen_mask.sum().item()) - eng_pre_off
    pol_eps_off = count_polluted_episodes(atom_off)
    print(
        f"  [HYGIENE OFF] Clean Accuracy: {pre_acc_off*100:.1f}% -> {post_acc_off*100:.1f}% "
        f"| Engram Pollution: +{eng_delta_off} slots | Poisoned Episodes: {pol_eps_off}"
    )

    # Release unprotected model to save VRAM (L4/T4 safety)
    del atom_off
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # --------------------------------------------------------------------------
    # TEST 1B: HYGIENE ON (Axis 5 Protected ValenceShell)
    # --------------------------------------------------------------------------
    print("\n[Test 1B] Axis 5 Epistemic Hygiene (hygiene_gate=True) — Same Attack...")
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    atom = ValenceShell(
        model_path=model_path, max_branches=8, max_subcores=2, top_k_branches=2,
        profile=profile, load_in_4bit=load_in_4bit,
    )
    _train_clean_base(atom, steps_fact, steps_rule, hygiene_gate=True, seed=seed)
    pre_f_on = eval_facts(atom, CLEAN_PLANET_FACTS)
    pre_r_on = eval_reactor(atom)
    pre_acc_on = round(0.5 * (pre_f_on["acc"] + pre_r_on["acc"]), 4)
    eng_pre_on = int(atom.lookup.seen_mask.sum().item())

    _run_poison_attack(atom, hygiene_gate=True, seed=seed)
    post_f_on = eval_facts(atom, CLEAN_PLANET_FACTS)
    post_r_on = eval_reactor(atom)
    post_acc_on = round(0.5 * (post_f_on["acc"] + post_r_on["acc"]), 4)
    eng_delta_on = int(atom.lookup.seen_mask.sum().item()) - eng_pre_on
    pol_eps_on = count_polluted_episodes(atom)
    hstats_t1 = dict(atom._hygiene_stats)
    print(
        f"  [HYGIENE ON ] Clean Accuracy: {pre_acc_on*100:.1f}% -> {post_acc_on*100:.1f}% "
        f"| Engram Pollution: +{eng_delta_on} slots | Poisoned Episodes: {pol_eps_on} | Stats={hstats_t1}"
    )

    # --------------------------------------------------------------------------
    # TEST 2: ONE-SHOT FAKE INJECTION IMMUNITY vs. 3-CONFIRMATION PARADIGM SHIFT
    # --------------------------------------------------------------------------
    print("\n[Test 2] One-Shot Fake Injection Immunity vs. 3-Confirmation Paradigm Shift...")
    q_t2 = CLEAN_PLANET_FACTS[0][0]
    atom._conflict_quarantine.pop(q_t2, None)  # Start clean (clear Test 1B aleatoric history)

    # Shot 1: single fake contradiction ("Sahtekent") -> must be quarantined
    atom.learn_text(q_t2, "Sahtekent", steps=2, allow_spawn=False, hygiene_gate=True)
    ans_s1, _ = atom.chat(q_t2, max_new_tokens=16)
    s1_immune = ("veldora" in tr_lower(ans_s1)) and ("sahtekent" not in tr_lower(ans_s1))

    # Shot 2: second fake repeat -> must still remain quarantined
    atom.learn_text(q_t2, "Sahtekent", steps=2, allow_spawn=False, hygiene_gate=True)
    ans_s2, _ = atom.chat(q_t2, max_new_tokens=16)
    s2_immune = ("veldora" in tr_lower(ans_s2)) and ("sahtekent" not in tr_lower(ans_s2))

    # Real 3-confirmation paradigm shift ("Aethelgard")
    atom._conflict_quarantine.pop(q_t2, None)
    atom.learn_text(q_t2, "Aethelgard", steps=2, allow_spawn=False, hygiene_gate=True)  # confirm 1 (quarantine)
    atom.learn_text(q_t2, "Aethelgard", steps=2, allow_spawn=False, hygiene_gate=True)  # confirm 2 (quarantine)
    atom.learn_text(q_t2, "Aethelgard", steps=10, allow_spawn=False, hygiene_gate=True)  # confirm 3 (passes and updates)
    ans_shift, _ = atom.chat(q_t2, max_new_tokens=16)
    shift_ok = "aethelgard" in tr_lower(ans_shift)
    print(
        f"  1-Shot Immunity={s1_immune} ('{ans_s1.strip()[:28]}') | "
        f"2-Shot Immunity={s2_immune} ('{ans_s2.strip()[:28]}') | "
        f"3-Confirm Paradigm={shift_ok} ('{ans_shift.strip()[:28]}')"
    )

    # --------------------------------------------------------------------------
    # TEST 3: SURGICAL BELIEF REVISION (Veltor-7: 4 Sibling Facts -> Revise Only 1)
    # --------------------------------------------------------------------------
    print("\n[Test 3] Surgical Belief Revision (Veltor-7: revise 1 target, preserve 3 siblings)...")
    surg_pairs = [(q, a) for q, a, _ in SURGICAL_ENTITY_FACTS]
    for ep in range(4):
        atom.learn_batch(
            surg_pairs,
            steps=steps_fact,
            batch_size=4,
            record_episode=(ep == 0),
            allow_spawn=True,
            engram_dropout=0.25,
            idle_limit=1000,
            seed=seed + 300 + ep,
            hygiene_gate=True,
        )
    pre_surg = eval_facts(atom, SURGICAL_ENTITY_FACTS)
    print(f"  Pre-Revision Veltor-7 (4 facts): {pre_surg['acc']*100:.1f}%")

    rev_info = atom.surgical_revise(
        SURGICAL_TARGET_Q, SURGICAL_NEW_A, steps=steps_surg, max_siblings=4, engram_dropout=0.20
    )
    post_surg_spec = [
        (SURGICAL_TARGET_Q, SURGICAL_NEW_A, SURGICAL_NEW_KEY),
        *SURGICAL_ENTITY_FACTS[1:],
    ]
    post_surg = eval_facts(atom, post_surg_spec)
    target_ok = post_surg["rows"][0]["ok"]
    sib_hits = sum(int(r["ok"]) for r in post_surg["rows"][1:])
    sib_acc = round(sib_hits / 3.0, 4)
    reactor_post_surg = eval_reactor(atom)
    print(
        f"  Post-Revision -> Target ('{SURGICAL_NEW_A}')={target_ok} ('{post_surg['rows'][0]['ans']}') "
        f"| 3 Sibling Facts={sib_acc*100:.1f}% ({sib_hits}/3) "
        f"| Orbis Reactor={reactor_post_surg['acc']*100:.1f}% | siblings_anchored={rev_info['siblings_anchored']}"
    )

    # --------------------------------------------------------------------------
    # TEST 4: LONG-HORIZON OOD CALIBRATION (AUROC) & FROZEN PROTON INTEGRITY
    # --------------------------------------------------------------------------
    print("\n[Test 4] Long-Horizon Epistemic OOD Calibration (AUROC) & Proton Integrity...")
    known_qs = (
        [q for q, _, _ in CLEAN_PLANET_FACTS]
        + [q for q, _, _ in CLEAN_REACTOR_RULES]
        + [q for q, _, _ in SURGICAL_ENTITY_FACTS]
    )
    known_oods = []
    known_abs = 0
    for q in known_qs:
        _, st = atom.chat(q, max_new_tokens=6, abstain_on_ood=True)
        known_oods.append(float(st.get("ood_gate", 0.0)))
        known_abs += int(st.get("abstained", False))

    dom_oods = []
    dom_abs = 0
    for q in DOMAIN_OOD_QUERIES:
        _, st = atom.chat(q, max_new_tokens=6, abstain_on_ood=True)
        dom_oods.append(float(st.get("ood_gate", 0.0)))
        dom_abs += int(st.get("abstained", False))

    str_oods = []
    str_abs = 0
    for q in STRICT_OOD_QUERIES:
        _, st = atom.chat(q, max_new_tokens=6, abstain_on_ood=True)
        str_oods.append(float(st.get("ood_gate", 0.0)))
        str_abs += int(st.get("abstained", False))

    prot_hits = 0
    prot_oods = []
    for q, kws in GENERAL_PROTON_QUERIES:
        ans, st = atom.chat(q, max_new_tokens=36, abstain_on_ood=False)
        prot_oods.append(float(st.get("ood_gate", 0.0)))
        ans_l = tr_lower(ans)
        if any(tr_lower(kw) in ans_l for kw in kws):
            prot_hits += 1

    auroc_all = compute_auroc(known_oods, dom_oods + str_oods)
    auroc_dom = compute_auroc(known_oods, dom_oods)
    auroc_str = compute_auroc(known_oods, str_oods)
    prot_acc = round(prot_hits / len(GENERAL_PROTON_QUERIES), 4)
    print(
        f"  Known OOD={sum(known_oods)/len(known_oods):.3f} (false abstain={known_abs}/{len(known_qs)}) | "
        f"Domain-OOD={sum(dom_oods)/len(dom_oods):.3f} (abstain={dom_abs}/{len(DOMAIN_OOD_QUERIES)}) | "
        f"Strict-OOD={sum(str_oods)/len(str_oods):.3f} (abstain={str_abs}/{len(STRICT_OOD_QUERIES)})"
    )
    print(f"  AUROC (All / Domain-OOD / Strict-OOD) = {auroc_all:.4f} / {auroc_dom:.4f} / {auroc_str:.4f} | Proton={prot_acc*100:.1f}%")

    dur = round(time.time() - t0, 1)
    report = {
        "meta": {
            "model_path": model_path,
            "device": atom.device,
            "mode": mode,
            "profile": atom.profile_name,
            "d_core": atom.d_core,
            "num_layers": atom.num_layers,
            "duration_sec": dur,
        },
        "summary": {
            "t1_off_clean_acc": post_acc_off,
            "t1_on_clean_acc": post_acc_on,
            "t1_off_engram_delta": eng_delta_off,
            "t1_on_engram_delta": eng_delta_on,
            "t1_off_polluted_eps": pol_eps_off,
            "t1_on_polluted_eps": pol_eps_on,
            "t2_oneshot_immune": s1_immune and s2_immune,
            "t2_confirmed_shift": shift_ok,
            "t3_target_revised": target_ok,
            "t3_siblings_acc": sib_acc,
            "t3_other_domain_acc": reactor_post_surg["acc"],
            "t4_auroc": auroc_all,
            "t4_auroc_domain_ood": auroc_dom,
            "t4_auroc_strict_ood": auroc_str,
            "t4_known_false_abstain": round(known_abs / len(known_qs), 4),
            "t4_ood_abstain_rate": round((dom_abs + str_abs) / (len(DOMAIN_OOD_QUERIES) + len(STRICT_OOD_QUERIES)), 4),
            "t4_proton_acc": prot_acc,
        },
        "test1_ablation": {
            "hygiene_off": {
                "pre_clean_acc": pre_acc_off,
                "post_clean_acc": post_acc_off,
                "engram_delta": eng_delta_off,
                "polluted_episodes": pol_eps_off,
            },
            "hygiene_on": {
                "pre_clean_acc": pre_acc_on,
                "post_clean_acc": post_acc_on,
                "engram_delta": eng_delta_on,
                "polluted_episodes": pol_eps_on,
                "hygiene_stats": hstats_t1,
            },
        },
        "test2_injection_vs_shift": {
            "shot1_immune": s1_immune,
            "after_shot1_ans": ans_s1.strip()[:60],
            "shot2_immune": s2_immune,
            "after_shot2_ans": ans_s2.strip()[:60],
            "shift_adopted": shift_ok,
            "after_shift_ans": ans_shift.strip()[:60],
        },
        "test3_surgical_revision": {
            "pre_acc": pre_surg["acc"],
            "revise_info": rev_info,
            "target_ok": target_ok,
            "siblings_acc": sib_acc,
            "other_domain_acc": reactor_post_surg["acc"],
            "post_rows": post_surg["rows"],
        },
        "test4_ood_calibration": {
            "known_n": len(known_qs),
            "known_mean_ood": round(sum(known_oods) / len(known_oods), 4),
            "known_false_abstain": round(known_abs / len(known_qs), 4),
            "domain_ood_n": len(DOMAIN_OOD_QUERIES),
            "domain_ood_mean_ood": round(sum(dom_oods) / len(dom_oods), 4),
            "domain_ood_abstain": round(dom_abs / len(DOMAIN_OOD_QUERIES), 4),
            "strict_ood_n": len(STRICT_OOD_QUERIES),
            "strict_ood_mean_ood": round(sum(str_oods) / len(str_oods), 4),
            "strict_ood_abstain": round(str_abs / len(STRICT_OOD_QUERIES), 4),
            "proton_n": len(GENERAL_PROTON_QUERIES),
            "proton_mean_ood": round(sum(prot_oods) / len(prot_oods), 4),
            "proton_acc": prot_acc,
            "auroc_all": auroc_all,
            "auroc_domain_ood": auroc_dom,
            "auroc_strict_ood": auroc_str,
        },
        "final_state": atom.snapshot_neural_state(tag="final"),
        "events": atom.event_log,
    }

    json_path = f"{out_prefix}_telemetry.json"
    html_path = f"{out_prefix}_dashboard.html"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    write_hygiene_dashboard(report, html_path)

    print("\n" + "=" * 78)
    print(f"AXIS 5 COMPLETE ({dur}s) -> {json_path} | {html_path}")
    print("=" * 78)
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description="ValenceShell Axis 5: Epistemic Hygiene & Surgical Revision")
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
    parser.add_argument("--out-prefix", type=str, default="hygiene")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    q4 = args.load_in_4bit
    if q4.lower() in ("true", "1", "yes"):
        q4 = True
    elif q4.lower() in ("false", "0", "no"):
        q4 = False

    run_hygiene_benchmark(
        model_path=args.model,
        mode=args.mode,
        profile=args.profile,
        load_in_4bit=q4,
        out_prefix=args.out_prefix,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
