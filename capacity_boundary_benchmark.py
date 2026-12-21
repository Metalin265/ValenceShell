import argparse
import json
import os
import random
import re
import sys
import time
import torch

from valenceshell import ValenceShell

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


# ==============================================================================
# 12 DISTINCT SYNTHETIC DOMAINS (Equal-Difficulty 2x2 Threshold+Mode Rule + 2 Domain Facts)
#   Each domain has a unique vocabulary, metric, mode, 4 action labels, and 2 facts.
#   This ensures ART triggers mitosis on every new domain so forward plasticity
#   (Dohare et al., Nature 2024: Loss of Plasticity) and backward retention are measured fairly.
#   Turkish domain prompts preserved verbatim for paper reproducibility.
# ==============================================================================
DOMAIN_SPECS = [
    {
        "id": 0,
        "name": "Zorblax Reaktörü",
        "metric": "Basınç",
        "mode_name": "Vana",
        "modes": ("AÇIK", "KAPALI"),
        "actions": ("KİLİTLE", "SOĞUT", "AKTAR", "DEŞARJ"),
        "prompt_tpl": "[REAKTÖR ALARM] Zorblax basınç={level} bar | vana={mode}. İşlem ({actions}):",
        "facts": (
            ("[REAKTÖR ALARM] Zorblax acil kapatma parolası nedir?", "ZX-419"),
            ("[REAKTÖR ALARM] Zorblax tesisi hangi coğrafi bölgededir?", "KUZEY-7"),
        ),
    },
    {
        "id": 1,
        "name": "Kriptex Madeni",
        "metric": "Derinlik",
        "mode_name": "Zemin",
        "modes": ("SERT", "GEVŞEK"),
        "actions": ("KAZ", "DESTEKLE", "TAHLİYE", "MÜHÜRLE"),
        "prompt_tpl": "Kriptex yeraltı galerisi {level}. katta zemin {mode} çıktı. Maden komutu nedir? ({actions})",
        "facts": (
            ("Kriptex yeraltı galerisi baş jeoloğu kimdir?", "SELENA"),
            ("Kriptex yeraltı galerisinden çıkarılan mineral hangisidir?", "VELDORİT"),
        ),
    },
    {
        "id": 2,
        "name": "Veltor Laboratuvarı",
        "metric": "Yoğunluk",
        "mode_name": "Çözelti",
        "modes": ("ASİDİK", "NÖTR"),
        "actions": ("SÜZ", "ISIT", "DONDUR", "AYRIŞTIR"),
        "prompt_tpl": "Veltor kimya tüpünde {level} mol {mode} çözelti gözlemlendi. {actions} arasından uygulanacak adım:",
        "facts": (
            ("Veltor kimya tüpü deneyinin kırılma sabiti kaçtır?", "4.18 ZOL"),
            ("Veltor kimya laboratuvarı hangi kenttedir?", "ARVALİS"),
        ),
    },
    {
        "id": 3,
        "name": "Nebula Filosu",
        "metric": "İrtifa",
        "mode_name": "Radar",
        "modes": ("TEMİZ", "YOĞUN"),
        "actions": ("YÜKSEL", "ALÇAL", "SÜZÜL", "KENETLEN"),
        "prompt_tpl": "Nebula uzay filosunda gemi {level} km irtifada uçarken radar ekranı {mode} görünüyor. Pilotun ({actions}) manevrası nedir?",
        "facts": (
            ("Nebula uzay filosunun sancak gemisi hangisidir?", "ASTRA-9"),
            ("Nebula uzay filosunun telsiz kanalı kaç MHz'dir?", "842 MHZ"),
        ),
    },
    {
        "id": 4,
        "name": "Orbis Serası",
        "metric": "Nem",
        "mode_name": "Işık",
        "modes": ("PARLAK", "GÖLGE"),
        "actions": ("SULA", "BUHARLA", "HAVALANDIR", "GÖLGELE"),
        "prompt_tpl": "Orbis botanik serasında toprak nemi {level}, güneş {mode} iken bitkiye ne yapılır? Seçenekler: {actions}.",
        "facts": (
            ("Orbis botanik serasındaki endemik çiçek nedir?", "LUMENYA"),
            ("Orbis botanik serasında toplam kaç kubbe vardır?", "14 KUBBE"),
        ),
    },
    {
        "id": 5,
        "name": "Koral Denizaltısı",
        "metric": "Akıntı",
        "mode_name": "Sonar",
        "modes": ("AKTİF", "PASİF"),
        "actions": ("DAL", "YÜZEYE", "SABİTLE", "MANEVRA"),
        "prompt_tpl": "Koral denizaltısı {level} knot dip akıntısında, sonar {mode} modda. Kaptan emri ({actions}):",
        "facts": (
            ("Koral denizaltısı azami derinlik sınırı nedir?", "3200 METRE"),
            ("Koral denizaltısı hangi ana limana bağlıdır?", "MERDİVA"),
        ),
    },
    {
        "id": 6,
        "name": "Aethel Kulesi",
        "metric": "Rüzgar",
        "mode_name": "Anten",
        "modes": ("DİKEY", "YATAY"),
        "actions": ("YAYINLA", "KES", "YÖNLENDİR", "YEDEKLE"),
        "prompt_tpl": "Aethel radyo kulesi | rüzgar: {level} bofor | anten: {mode} => Karar ({actions}):",
        "facts": (
            ("Aethel radyo kulesi | yerden kaç metre yüksektir?", "640 METRE"),
            ("Aethel radyo kulesi | verici şifre dizisi nedir?", "AE-705"),
        ),
    },
    {
        "id": 7,
        "name": "Silon Santrali",
        "metric": "Voltaj",
        "mode_name": "Hat",
        "modes": ("ANA", "YEDEK"),
        "actions": ("BESLE", "DENGELE", "AYIR", "TOPRAKLA"),
        "prompt_tpl": "Silon elektrik şebekesinde {level} kV gerilim {mode} hatta bindiğinde operatör ne yapar? ({actions})",
        "facts": (
            ("Silon elektrik şebekesindeki türbin serisi nedir?", "SL-900"),
            ("Silon elektrik şebekesi hangi yıl açılmıştır?", "2084"),
        ),
    },
    {
        "id": 8,
        "name": "Drako Hangarı",
        "metric": "Sıcaklık",
        "mode_name": "Kapı",
        "modes": ("KİLİTLİ", "SERBEST"),
        "actions": ("YÜKLE", "BOŞALT", "BEKLET", "SEVKET"),
        "prompt_tpl": "Drako kargo deposu: {level} derece sıcaklık, rampa kapısı {mode}. Lojistik eylemi [{actions}]?",
        "facts": (
            ("Drako kargo deposu: pistin uçuş kodu nedir?", "DRK-12"),
            ("Drako kargo deposu: vardiya sorumlusu kimdir?", "TARKAN"),
        ),
    },
    {
        "id": 9,
        "name": "Lumina Gözlemevi",
        "metric": "Bulut",
        "mode_name": "Mercek",
        "modes": ("GENİŞ", "DAR"),
        "actions": ("ODAKLA", "TARA", "KAYDET", "KAPAT"),
        "prompt_tpl": "Gece teleskop günlüğü — Lumina bulut={level} okta, mercek={mode}. Gökbilimci ({actions}) hangisini seçer?",
        "facts": (
            ("Gece teleskop günlüğü — Lumina bulduğu kuyruklu yıldız nedir?", "SOLARİS-4"),
            ("Gece teleskop günlüğü — Lumina hangi dağın tepesindedir?", "KRONOS"),
        ),
    },
    {
        "id": 10,
        "name": "Boreas İstasyonu",
        "metric": "Buzlanma",
        "mode_name": "Isıtıcı",
        "modes": ("AÇIK", "KAPALI"),
        "actions": ("ERİT", "KÜRÜ", "TUZLA", "DURDUR"),
        "prompt_tpl": "Kutup üssü Boreas / buz kalınlığı {level} cm / ısıtıcı {mode}. Kış ekibi görevi ({actions}):",
        "facts": (
            ("Kutup üssü Boreas / telsiz çağrı kodu nedir?", "BRS-33"),
            ("Kutup üssü Boreas / kaç araştırmacı yaşar?", "28 KİŞİ"),
        ),
    },
    {
        "id": 11,
        "name": "Helios Dökümhanesi",
        "metric": "Alaşım",
        "mode_name": "Ocak",
        "modes": ("YÜKSEK", "DÜŞÜK"),
        "actions": ("DÖK", "TAVLA", "PRESLE", "SOY"),
        "prompt_tpl": "Helios metalurji potasında karbon {level} birim, fırın {mode} alevde. Ustanın kararı ({actions}) nedir?",
        "facts": (
            ("Helios metalurji potasında üretilen özel alaşım nedir?", "TİTANOR"),
            ("Helios metalurji atölyesinin ustabaşı kimdir?", "ORHUN"),
        ),
    },
]


def _norm_tr(text: str) -> str:
    return (
        text.replace("İ", "I")
        .replace("ı", "I")
        .replace("i", "I")
        .replace("Ş", "S")
        .replace("ş", "S")
        .replace("Ğ", "G")
        .replace("ğ", "G")
        .replace("Ü", "U")
        .replace("ü", "U")
        .replace("Ö", "O")
        .replace("ö", "O")
        .replace("Ç", "C")
        .replace("ç", "C")
        .upper()
    )


def build_domain_dataset(spec: dict, mode: str = "full"):
    """
    Generates a 2x2 threshold+mode rule:
      level <= 4 vs level >= 5  x  modes[0] vs modes[1] -> 4 permuted actions.
    Train and test levels are strictly disjoint (Engram lookup alone is insufficient;
    plastic branch weights must learn the numerical threshold rule).
    """
    rng = random.Random(1000 + spec["id"] * 37)
    perm = list(spec["actions"])
    rng.shuffle(perm)
    rule_map = {
        (False, spec["modes"][0]): perm[0],
        (False, spec["modes"][1]): perm[1],
        (True, spec["modes"][0]): perm[2],
        (True, spec["modes"][1]): perm[3],
    }

    actions_str = ", ".join(spec["actions"])

    def fmt_prompt(level: int, m: str) -> str:
        return spec["prompt_tpl"].format(level=level, mode=m, actions=actions_str)

    def oracle(level: int, m: str) -> str:
        return rule_map[(level >= 5, m)]

    if mode == "quick":
        train_levels = (2, 7)
        test_levels = (3, 6)
    else:
        train_levels = (1, 3, 6, 8)
        test_levels = (2, 4, 5, 7)

    train_rules = [
        (fmt_prompt(lv, m), oracle(lv, m))
        for lv in train_levels
        for m in spec["modes"]
    ]
    test_rules = [
        (fmt_prompt(lv, m), oracle(lv, m))
        for lv in test_levels
        for m in spec["modes"]
    ]
    facts = list(spec["facts"])
    return {
        "spec": spec,
        "train_rules": train_rules,
        "test_rules": test_rules,
        "facts": facts,
    }


def extract_domain_action(reply: str, actions: tuple[str, ...]) -> str | None:
    up = _norm_tr(reply)
    best_act = None
    best_pos = 10**9
    for act in actions:
        m = re.search(rf"\b{re.escape(_norm_tr(act))}\b", up)
        if m and m.start() < best_pos:
            best_pos = m.start()
            best_act = act
    return best_act


def match_fact(reply: str, gold: str) -> bool:
    return _norm_tr(gold) in _norm_tr(reply)


def generate_capacity_dashboard(report: dict, out_path: str = "capacity_dashboard.html"):
    data_json = json.dumps(report, ensure_ascii=False)
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>ValenceShell — Neuroplasticity Boundary &amp; Capacity Saturation Dashboard</title>
<style>
  :root {{
    --bg: #0b0f17; --card: #121826; --border: #232d42;
    --text: #e6edf7; --muted: #8b9bb4; --cyan: #38bdf8;
    --emerald: #34d399; --amber: #fbbf24; --rose: #fb7185; --violet: #a78bfa;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: 'Segoe UI', system-ui, sans-serif; background: var(--bg); color: var(--text); padding: 24px; }}
  .wrap {{ max-width: 1220px; margin: 0 auto; }}
  h1 {{ margin: 0 0 6px; font-size: 26px; background: linear-gradient(90deg, var(--cyan), var(--violet)); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }}
  .sub {{ color: var(--muted); margin-bottom: 20px; font-size: 13px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(185px, 1fr)); gap: 12px; margin-bottom: 20px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 16px; }}
  .kpi-label {{ font-size: 11px; text-transform: uppercase; letter-spacing: .08em; color: var(--muted); }}
  .kpi-val {{ font-size: 24px; font-weight: 700; margin-top: 6px; }}
  .kpi-sub {{ font-size: 11px; color: var(--muted); margin-top: 4px; }}
  .row2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 18px; }}
  @media (max-width: 900px) {{ .row2 {{ grid-template-columns: 1fr; }} }}
  h2 {{ margin: 0 0 12px; font-size: 15px; color: #cbd5e1; }}
  svg {{ width: 100%; height: 240px; display: block; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ padding: 6px 8px; border: 1px solid var(--border); text-align: center; }}
  th {{ color: var(--muted); background: #0f1522; }}
  .ev-row {{ display: flex; justify-content: space-between; padding: 6px 10px; border-radius: 8px; background: #0f1522; margin-bottom: 6px; font-size: 12px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>ValenceShell — Axis 2: Neuroplasticity Boundary &amp; Capacity Saturation</h1>
  <div class="sub" id="meta"></div>
  <div class="grid" id="kpis"></div>
  <div class="row2">
    <div class="card"><h2>Forward Plasticity &amp; Mean Backward Retention Curve</h2><svg id="curveChart" viewBox="0 0 560 240"></svg></div>
    <div class="card"><h2>Active Branches / Subcores &amp; Engram Occupancy Ratio</h2><svg id="capChart" viewBox="0 0 560 240"></svg></div>
  </div>
  <div class="card" style="margin-bottom:18px;">
    <h2>N × N Rule Retention Heatmap (Unseen Test — Row: Task Learned, Column: Domain Evaluated)</h2>
    <div style="overflow-x:auto;"><table id="heatmap"></table></div>
  </div>
  <div class="row2">
    <div class="card"><h2>Regime Summary (Under-Capacity vs Boundary vs Oversaturated)</h2><table id="regimeTable"></table></div>
    <div class="card"><h2>Merge &amp; Lifecycle Events</h2><div id="events"></div></div>
  </div>
</div>
<script>
const D = {data_json};
const M = D.meta, R = D.regimes;
document.getElementById("meta").textContent =
  `Model: ${{M.model_path}} | Mode: ${{M.mode}} | max_branches=${{M.max_branches}} | max_subcores=${{M.max_subcores}} | top_k=${{M.top_k_branches}} | tasks=${{M.num_tasks}} | duration=${{M.duration_sec}}s`;

const kpis = [
  ["Under-Capacity Forward Rule", `${{(R.under_capacity.forward_rule*100).toFixed(1)}}%`, `t < ${{M.max_branches}}`, "var(--emerald)"],
  ["Oversaturated Forward Rule", `${{(R.over_saturated.forward_rule*100).toFixed(1)}}%`, `t >= ${{M.max_branches+2}}`, "var(--cyan)"],
  ["Plasticity Drop (Δ)", `${{(R.plasticity_drop_rule*100).toFixed(1)}}%`, "Under - Oversaturated (0 ideal)", R.plasticity_drop_rule > 0.15 ? "var(--rose)" : "var(--emerald)"],
  ["Final Mean Rule Retention", `${{(D.summary.final_mean_rule_acc*100).toFixed(1)}}%`, `${{M.num_tasks}}-domain average`, "var(--violet)"],
  ["Final Mean Fact (Engram)", `${{(D.summary.final_mean_fact_acc*100).toFixed(1)}}%`, `Engram fill: ${{(D.summary.final_engram_fill*100).toFixed(1)}}%`, "var(--amber)"],
  ["Mitosis / Merge / Promotion", `${{D.summary.mitosis_count}} / ${{D.summary.merge_count}} / ${{D.summary.electron_capture_count}}`, `Apoptosis: ${{D.summary.apoptosis_count}}`, "var(--cyan)"],
];
document.getElementById("kpis").innerHTML = kpis.map(([l,v,s,c]) =>
  `<div class="card"><div class="kpi-label">${{l}}</div><div class="kpi-val" style="color:${{c}}">${{v}}</div><div class="kpi-sub">${{s}}</div></div>`
).join("");

function drawLines(svgId, series, maxY, vlineIdx) {{
  const svg = document.getElementById(svgId);
  const W=560, H=240, pad=36, n=Math.max(1, series[0].vals.length-1);
  const xOf = i => pad + (i/n)*(W-2*pad);
  const yOf = v => H - pad - (v/Math.max(0.01, maxY))*(H-2*pad);
  let out = `<line x1="${{pad}}" y1="${{H-pad}}" x2="${{W-pad}}" y2="${{H-pad}}" stroke="#232d42"/>`;
  if (vlineIdx !== null && vlineIdx <= n) {{
    const vx = xOf(vlineIdx);
    out += `<line x1="${{vx}}" y1="${{pad}}" x2="${{vx}}" y2="${{H-pad}}" stroke="#fb7185" stroke-dasharray="4,4" stroke-width="1.5"/>`;
    out += `<text x="${{vx+4}}" y="${{pad+10}}" fill="#fb7185" font-size="10">Ceiling (C=${{M.max_branches}})</text>`;
  }}
  series.forEach(s => {{
    const pts = s.vals.map((v,i) => `${{xOf(i).toFixed(1)}},${{yOf(v).toFixed(1)}}`).join(" ");
    out += `<polyline fill="none" stroke="${{s.color}}" stroke-width="2.5" points="${{pts}}"/>`;
    s.vals.forEach((v,i) => out += `<circle cx="${{xOf(i).toFixed(1)}}" cy="${{yOf(v).toFixed(1)}}" r="3" fill="${{s.color}}"/>`);
  }});
  series.forEach((s, idx) => {{
    out += `<circle cx="${{pad+idx*165}}" cy="14" r="4" fill="${{s.color}}"/><text x="${{pad+idx*165+8}}" y="18" fill="#cbd5e1" font-size="10">${{s.label}}</text>`;
  }});
  svg.innerHTML = out;
}}

drawLines("curveChart", [
  {{ label: "Forward Rule (New Task)", color: "#34d399", vals: D.steps.map(s => s.forward_rule_acc) }},
  {{ label: "Old Rule Retention", color: "#38bdf8", vals: D.steps.map(s => s.mean_old_rule_acc ?? s.forward_rule_acc) }},
  {{ label: "Old Fact (Engram)", color: "#fbbf24", vals: D.steps.map(s => s.mean_old_fact_acc ?? s.forward_fact_acc) }},
], 1.0, M.max_branches - 1);

drawLines("capChart", [
  {{ label: "Active Branches / Cap", color: "#a78bfa", vals: D.steps.map(s => s.active_branches / M.max_branches) }},
  {{ label: "Engram Fill Ratio", color: "#fbbf24", vals: D.steps.map(s => s.engram_fill_ratio) }},
  {{ label: "Active Subcores / Cap", color: "#fb7185", vals: D.steps.map(s => M.max_subcores > 0 ? s.active_subcores / M.max_subcores : 0) }},
], 1.0, M.max_branches - 1);

// Heatmap
let hm = `<tr><th>Step \\ Domain</th>${{D.domain_names.map((n,i)=>`<th title="${{n}}">T${{i}}</th>`).join("")}}</tr>`;
D.retention_rule_matrix.forEach((row, t) => {{
  hm += `<tr><th>T${{t}}</th>`;
  D.domain_names.forEach((_, d) => {{
    const v = row[d];
    if (v === null || v === undefined) {{ hm += `<td style="color:#334155">-</td>`; return; }}
    const bg = v >= 0.75 ? "rgba(52,211,153,0.28)" : v >= 0.5 ? "rgba(56,189,248,0.24)" : v >= 0.25 ? "rgba(251,191,36,0.22)" : "rgba(251,113,133,0.28)";
    hm += `<td style="background:${{bg}}">${{(v*100).toFixed(0)}}%</td>`;
  }});
  hm += `</tr>`;
}});
document.getElementById("heatmap").innerHTML = hm;

// Regime Table
const rRows = [
  ["Under Capacity (UNDER_CAPACITY)", R.under_capacity],
  ["Boundary (BOUNDARY)", R.at_boundary],
  ["Oversaturated (OVERSATURATED)", R.over_saturated],
];
document.getElementById("regimeTable").innerHTML =
  `<tr><th>Regime</th><th>Forward Rule</th><th>Old Rule Retention</th><th>Old Fact</th></tr>` +
  rRows.map(([name, obj]) =>
    `<tr><td>${{name}}</td><td>${{(obj.forward_rule*100).toFixed(1)}}%</td><td>${{(obj.old_rule*100).toFixed(1)}}%</td><td>${{(obj.old_fact*100).toFixed(1)}}%</td></tr>`
  ).join("");

// Events
document.getElementById("events").innerHTML = D.events.slice(-24).map(e => {{
  const det = Object.entries(e).filter(([k]) => k !== "step" && k !== "event").map(([k,v]) => `${{k}}=${{v}}`).join(", ");
  return `<div class="ev-row"><span><b>${{e.event}}</b> <span style="color:var(--muted)">${{det}}</span></span><span>step #${{e.step}}</span></div>`;
}}).join("") || `<div style="color:var(--muted)">No events</div>`;
</script>
</body>
</html>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)


def run_capacity_benchmark(
    model_path: str,
    mode: str = "quick",
    max_branches: int | None = None,
    max_subcores: int | None = None,
    num_tasks: int | None = None,
    mem_slots: int | None = None,
    sleep_every: int = 3,
    engram_dropout: float = 0.45,
    branch_rank: int | None = None,
    profile: str = "auto",
    load_in_4bit: bool | str = "auto",
    out_prefix: str = "capacity",
):
    t0 = time.time()
    if mode == "quick":
        c_branches = max_branches if max_branches is not None else 3
        c_subcores = max_subcores if max_subcores is not None else 1
        n_tasks = min(len(DOMAIN_SPECS), num_tasks if num_tasks is not None else 6)
        epochs_per_task = 2
        steps_per_epoch = 4
        fact_steps = 4
        replay_steps = 1
    else:
        c_branches = max_branches if max_branches is not None else 4
        c_subcores = max_subcores if max_subcores is not None else 2
        n_tasks = min(len(DOMAIN_SPECS), num_tasks if num_tasks is not None else 12)
        epochs_per_task = 3
        steps_per_epoch = 4
        fact_steps = 4
        replay_steps = 2

    atom = ValenceShell(
        model_path=model_path,
        branch_rank=branch_rank,
        max_branches=c_branches,
        max_subcores=c_subcores,
        mem_slots=mem_slots,
        profile=profile,
        load_in_4bit=load_in_4bit,
    )

    datasets = [build_domain_dataset(DOMAIN_SPECS[i], mode=mode) for i in range(n_tasks)]

    def eval_domain(d_idx: int):
        ds = datasets[d_idx]
        spec = ds["spec"]
        rule_hits = 0
        dom_branches = []
        res_vals = []
        for q, gold in ds["test_rules"]:
            ans, st = atom.chat(q, max_new_tokens=6)
            if extract_domain_action(ans, spec["actions"]) == gold:
                rule_hits += 1
            dom_branches.append(st.get("dominant_branch", -1))
            res_vals.append(st.get("resonance", 0.0))

        fact_hits = 0
        for q, gold in ds["facts"]:
            ans, _ = atom.chat(q, max_new_tokens=10)
            if match_fact(ans, gold):
                fact_hits += 1

        rule_acc = rule_hits / len(ds["test_rules"])
        fact_acc = fact_hits / len(ds["facts"])
        majority_br = max(set(dom_branches), key=dom_branches.count) if dom_branches else -1
        mean_res = sum(res_vals) / len(res_vals) if res_vals else 0.0
        return rule_acc, fact_acc, majority_br, round(mean_res, 3)

    retention_rule_matrix: list[list[float | None]] = []
    retention_fact_matrix: list[list[float | None]] = []
    step_logs: list[dict] = []
    merge_impacts: list[dict] = []
    prev_old_rule_acc: float | None = None

    print("\n" + "=" * 76)
    print(
        f"AXIS 2: NEUROPLASTICITY BOUNDARY & CAPACITY SATURATION "
        f"(tasks={n_tasks}, max_branches={c_branches}, max_subcores={c_subcores}, mode={mode})"
    )
    print("=" * 76)

    for t in range(n_tasks):
        ds = datasets[t]
        spec = ds["spec"]
        regime = (
            "UNDER_CAPACITY"
            if t < c_branches
            else ("BOUNDARY" if t < c_branches + 2 else "OVERSATURATED")
        )
        ev_before = len(atom.event_log)

        # Rule examples (high engram_dropout forces learning into branch weights) + facts
        last_rule_loss = 0.0
        for ep in range(epochs_per_task):
            last_rule_loss = atom.learn_batch(
                ds["train_rules"],
                steps=steps_per_epoch,
                batch_size=4,
                lr_scale=0.90,
                engram_dropout=engram_dropout,
                idle_limit=10**9,
                shuffle=True,
                seed=500 + t * 17 + ep,
            )
            atom.learn_batch(
                ds["facts"],
                steps=fact_steps,
                batch_size=2,
                allow_spawn=False,
                lr_scale=0.95,
                engram_dropout=0.0,
                idle_limit=10**9,
                shuffle=False,
            )

        # If a merge occurred and sleep will also run on this step, measure the pure merge
        # impact BEFORE sleep so sleep consolidation does not confound it.
        merges_pre_sleep = [
            e for e in atom.event_log[ev_before:] if e["event"] == "branch_merge"
        ]
        will_sleep = bool(sleep_every > 0 and (t + 1) % sleep_every == 0 and t < n_tasks - 1)
        pre_sleep_old_rule: float | None = None
        if merges_pre_sleep and will_sleep and t > 0:
            pre_vals = [eval_domain(d)[0] for d in range(t)]
            pre_sleep_old_rule = sum(pre_vals) / len(pre_vals)

        # Periodic sleep consolidation (Electron Capture + Hippocampal Replay)
        did_sleep = False
        if will_sleep:
            did_sleep = True
            atom.sleep_consolidate(
                replay_rounds=1,
                replay_steps=replay_steps,
                promote=True,
                engram_dropout=engram_dropout,
            )

        new_events = atom.event_log[ev_before:]
        merges_here = [e for e in new_events if e["event"] == "branch_merge"]

        # Evaluate all learned domains (0..t)
        row_rule: list[float | None] = [None] * n_tasks
        row_fact: list[float | None] = [None] * n_tasks
        routing_map: dict[int, int] = {}
        for d in range(t + 1):
            r_acc, f_acc, maj_br, _ = eval_domain(d)
            row_rule[d] = round(r_acc, 4)
            row_fact[d] = round(f_acc, 4)
            routing_map[d] = maj_br

        retention_rule_matrix.append(row_rule)
        retention_fact_matrix.append(row_fact)

        fwd_rule = row_rule[t]
        fwd_fact = row_fact[t]
        old_rules = [row_rule[d] for d in range(t)]
        old_facts = [row_fact[d] for d in range(t)]
        mean_old_rule = sum(old_rules) / len(old_rules) if old_rules else None
        mean_old_fact = sum(old_facts) / len(old_facts) if old_facts else None

        if merges_here and prev_old_rule_acc is not None and mean_old_rule is not None:
            measured_after = pre_sleep_old_rule if pre_sleep_old_rule is not None else mean_old_rule
            entry_mi = {
                "task_idx": t,
                "domain": spec["name"],
                "merges": merges_here,
                "old_rule_before": round(prev_old_rule_acc, 4),
                "old_rule_after": round(measured_after, 4),
                "delta": round(measured_after - prev_old_rule_acc, 4),
            }
            if pre_sleep_old_rule is not None:
                entry_mi["old_rule_after_sleep"] = round(mean_old_rule, 4)
            merge_impacts.append(entry_mi)
        prev_old_rule_acc = sum(row_rule[: t + 1]) / (t + 1)

        seen_slots = int(atom.lookup.seen_mask.sum().item())
        engram_fill = seen_slots / float(atom.lookup.num_slots)
        snap = atom.snapshot_neural_state(f"task_{t}")
        step_entry = {
            "task_idx": t,
            "domain": spec["name"],
            "regime": regime,
            "train_loss": round(last_rule_loss, 4),
            "forward_rule_acc": fwd_rule,
            "forward_fact_acc": fwd_fact,
            "mean_old_rule_acc": round(mean_old_rule, 4) if mean_old_rule is not None else None,
            "mean_old_fact_acc": round(mean_old_fact, 4) if mean_old_fact is not None else None,
            "mean_all_rule_acc": round(sum(row_rule[: t + 1]) / (t + 1), 4),
            "active_branches": snap["active_branches"],
            "inner_branches": snap["inner_branches"],
            "active_subcores": snap["active_subcores"],
            "engram_seen": seen_slots,
            "engram_fill_ratio": round(engram_fill, 4),
            "did_sleep": did_sleep,
            "new_events": new_events,
            "routing_map": routing_map,
        }
        step_logs.append(step_entry)

        old_str = f"{mean_old_rule*100:.1f}%" if mean_old_rule is not None else "  -  "
        ev_tags = [e["event"] for e in new_events]
        print(
            f"  [T{t:02d} {regime:14s}] {spec['name']:20s} | loss={last_rule_loss:.3f} | "
            f"Fwd={fwd_rule*100:5.1f}% (Fact {fwd_fact*100:5.1f}%) | "
            f"Old={old_str:>5s} | br={snap['active_branches']}/{c_branches} sc={snap['active_subcores']}/{c_subcores} | "
            f"engram={engram_fill*100:4.1f}% | events={ev_tags}"
        )

    def _avg(vals):
        clean = [v for v in vals if v is not None]
        return round(sum(clean) / len(clean), 4) if clean else 0.0

    under = [s for s in step_logs if s["regime"] == "UNDER_CAPACITY"]
    bound = [s for s in step_logs if s["regime"] == "BOUNDARY"]
    over = [s for s in step_logs if s["regime"] == "OVERSATURATED"]

    regimes = {
        "under_capacity": {
            "forward_rule": _avg([s["forward_rule_acc"] for s in under]),
            "old_rule": _avg([s["mean_old_rule_acc"] for s in under]),
            "old_fact": _avg([s["mean_old_fact_acc"] for s in under]),
        },
        "at_boundary": {
            "forward_rule": _avg([s["forward_rule_acc"] for s in bound]),
            "old_rule": _avg([s["mean_old_rule_acc"] for s in bound]),
            "old_fact": _avg([s["mean_old_fact_acc"] for s in bound]),
        },
        "over_saturated": {
            "forward_rule": _avg([s["forward_rule_acc"] for s in over]),
            "old_rule": _avg([s["mean_old_rule_acc"] for s in over]),
            "old_fact": _avg([s["mean_old_fact_acc"] for s in over]),
        },
    }
    regimes["plasticity_drop_rule"] = round(
        regimes["under_capacity"]["forward_rule"] - regimes["over_saturated"]["forward_rule"], 4
    )

    last_row_r = [v for v in retention_rule_matrix[-1] if v is not None]
    last_row_f = [v for v in retention_fact_matrix[-1] if v is not None]

    report = {
        "meta": {
            "model_path": model_path,
            "device": atom.device,
            "mode": mode,
            "profile": atom.profile_name,
            "d_core": atom.d_core,
            "num_layers": atom.num_layers,
            "max_branches": c_branches,
            "max_subcores": c_subcores,
            "top_k_branches": atom.top_k_branches,
            "mem_slots": atom.lookup.num_slots,
            "num_tasks": n_tasks,
            "sleep_every": sleep_every,
            "engram_dropout": engram_dropout,
            "duration_sec": round(time.time() - t0, 1),
        },
        "domain_names": [DOMAIN_SPECS[i]["name"] for i in range(n_tasks)],
        "summary": {
            "final_mean_rule_acc": round(sum(last_row_r) / len(last_row_r), 4),
            "final_mean_fact_acc": round(sum(last_row_f) / len(last_row_f), 4),
            "final_engram_fill": step_logs[-1]["engram_fill_ratio"],
            "mitosis_count": sum(1 for e in atom.event_log if e["event"] == "mitosis"),
            "merge_count": sum(1 for e in atom.event_log if e["event"] == "branch_merge"),
            "apoptosis_count": sum(1 for e in atom.event_log if e["event"] == "apoptosis"),
            "electron_capture_count": sum(1 for e in atom.event_log if e["event"] == "electron_capture"),
            "jit_bailout_count": sum(1 for e in atom.event_log if e["event"] == "jit_bailout"),
            "final_routing_map": step_logs[-1]["routing_map"],
        },
        "regimes": regimes,
        "merge_impacts": merge_impacts,
        "steps": step_logs,
        "retention_rule_matrix": retention_rule_matrix,
        "retention_fact_matrix": retention_fact_matrix,
        "events": atom.event_log,
    }

    json_path = f"{out_prefix}_telemetry.json"
    html_path = f"{out_prefix}_dashboard.html"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    generate_capacity_dashboard(report, html_path)

    print("\n" + "=" * 76)
    print(f"CAPACITY BOUNDARY BENCHMARK COMPLETED ({report['meta']['duration_sec']}s)")
    print("=" * 76)
    print(
        f"  Under Capacity (t < {c_branches})  : Fwd={regimes['under_capacity']['forward_rule']*100:5.1f}% | "
        f"Old Rule={regimes['under_capacity']['old_rule']*100:5.1f}% | Old Fact={regimes['under_capacity']['old_fact']*100:5.1f}%"
    )
    print(
        f"  Boundary       (t={c_branches}..{c_branches+1}) : Fwd={regimes['at_boundary']['forward_rule']*100:5.1f}% | "
        f"Old Rule={regimes['at_boundary']['old_rule']*100:5.1f}% | Old Fact={regimes['at_boundary']['old_fact']*100:5.1f}%"
    )
    print(
        f"  Oversaturated  (t>={c_branches+2})  : Fwd={regimes['over_saturated']['forward_rule']*100:5.1f}% | "
        f"Old Rule={regimes['over_saturated']['old_rule']*100:5.1f}% | Old Fact={regimes['over_saturated']['old_fact']*100:5.1f}%"
    )
    print(f"  Plasticity Drop (Δ)     : {regimes['plasticity_drop_rule']*100:+.1f}%")
    print(
        f"  Final Mean ({n_tasks} domains) : Rule={report['summary']['final_mean_rule_acc']*100:.1f}% | "
        f"Fact={report['summary']['final_mean_fact_acc']*100:.1f}% | Engram={report['summary']['final_engram_fill']*100:.1f}%"
    )
    print(
        f"  Events                  : mitosis={report['summary']['mitosis_count']}, "
        f"merge={report['summary']['merge_count']}, apoptosis={report['summary']['apoptosis_count']}, "
        f"electron_capture={report['summary']['electron_capture_count']}, jit_bailout={report['summary']['jit_bailout_count']}"
    )
    print(f"  Final Domain->Branch Map: {report['summary']['final_routing_map']}")
    if merge_impacts:
        print(f"  Merge Impact Report     : {merge_impacts}")
    print(f"  Outputs                 : {json_path} & {html_path}")
    return report


def main():
    default_local = "./gemma-3-1b-it"
    parser = argparse.ArgumentParser(
        description="ValenceShell Axis 2: Neuroplasticity Boundary & Capacity Saturation Benchmark"
    )
    parser.add_argument(
        "--model",
        default=default_local if os.path.isdir(default_local) else "google/gemma-3-1b-it",
    )
    parser.add_argument("--mode", choices=["quick", "full"], default="quick")
    parser.add_argument("--max-branches", type=int, default=None)
    parser.add_argument("--max-subcores", type=int, default=None)
    parser.add_argument("--num-tasks", type=int, default=None)
    parser.add_argument("--mem-slots", type=int, default=None)
    parser.add_argument("--sleep-every", type=int, default=3)
    parser.add_argument("--engram-dropout", type=float, default=0.45)
    parser.add_argument("--rank", type=int, default=None)
    parser.add_argument("--profile", choices=["auto", "small", "e4b"], default="auto")
    parser.add_argument("--load-in-4bit", choices=["auto", "true", "false"], default="auto")
    parser.add_argument("--out", default="capacity")
    args = parser.parse_args()

    q4 = args.load_in_4bit if args.load_in_4bit == "auto" else (args.load_in_4bit == "true")
    run_capacity_benchmark(
        model_path=args.model,
        mode=args.mode,
        max_branches=args.max_branches,
        max_subcores=args.max_subcores,
        num_tasks=args.num_tasks,
        mem_slots=args.mem_slots,
        sleep_every=args.sleep_every,
        engram_dropout=args.engram_dropout,
        branch_rank=args.rank,
        profile=args.profile,
        load_in_4bit=q4,
        out_prefix=args.out,
    )


if __name__ == "__main__":
    main()
