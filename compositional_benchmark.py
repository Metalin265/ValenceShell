import argparse
import json
import os
import re
import sys
import time
import torch

from valenceshell import ValenceShell

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


# ==============================================================================
# AXIS 3: CROSS-BRANCH COMPOSITIONAL REASONING
#
# Two compositional synthesis test suites + 1 unrelated distractor domain:
#   Suite 1 (Sequential 2-Step / f_B(f_A(x))):
#     - Domain A (Veltor Alchemy Lab       -> Branch A): (Material, Process) -> Intermediate (LUMINA / NEBULA)
#     - Domain B (Orbis Space Station      -> Branch B): (Intermediate, Mode) -> Command (YÜKSEL / SOĞUT / KİLİTLE / DEŞARJ)
#     - Domain C (Silon Botanical Dome     -> Branch C): Distractor domain (forces Top-2 MoE to filter out Branch C)
#     - Test A∘B: NEVER seen together during training (Material + Process + Station Mode) -> Command
#
#   Suite 2 (Parallel Entity-Attribute × Protocol / g(attr(e))):
#     - Domain D (Galactic Planet Catalog  -> Branch D): Planet -> (Gravity, Atmosphere)
#     - Domain E (Landing Protocol         -> Branch E): (Gravity, Atmosphere) -> Landing Code (KALKAN-A / SÜZÜL-C / ZIRH-D / İTKİ-B)
#     - Test D+E: NEVER seen together during training (Planet -> Landing Code)
#
# Turkish domain prompts preserved verbatim for paper reproducibility.
# ==============================================================================

MATERIALS_A = [
    ("Koralit", "KRİYO", "LUMINA"),
    ("Koralit", "BASINÇ", "NEBULA"),
    ("Zorblax", "KRİYO", "NEBULA"),
    ("Zorblax", "BASINÇ", "LUMINA"),
    ("Aethel", "KRİYO", "LUMINA"),
    ("Aethel", "BASINÇ", "NEBULA"),
    ("Kriptex", "KRİYO", "NEBULA"),
    ("Kriptex", "BASINÇ", "LUMINA"),
]

REACTOR_B = [
    ("LUMINA", "KALKAN", "YÜKSEL"),
    ("LUMINA", "MOTOR", "SOĞUT"),
    ("NEBULA", "KALKAN", "KİLİTLE"),
    ("NEBULA", "MOTOR", "DEŞARJ"),
]

BOTANY_C = [
    ("Nem=2, Işık=PARLAK", "SULA"),
    ("Nem=2, Işık=GÖLGE", "BUHARLA"),
    ("Nem=8, Işık=PARLAK", "HAVALANDIR"),
    ("Nem=8, Işık=GÖLGE", "GÖLGELE"),
]

PLANETS_D = [
    ("Veltor-4", "DÜŞÜK", "ASİDİK"),
    ("Noktis-7", "DÜŞÜK", "TEMİZ"),
    ("Koral-9", "YÜKSEK", "ASİDİK"),
    ("Drako-2", "YÜKSEK", "TEMİZ"),
]

LANDING_E = [
    ("DÜŞÜK", "ASİDİK", "KALKAN-A"),
    ("DÜŞÜK", "TEMİZ", "SÜZÜL-C"),
    ("YÜKSEK", "ASİDİK", "ZIRH-D"),
    ("YÜKSEK", "TEMİZ", "İTKİ-B"),
]

ACTIONS_B = ("YÜKSEL", "SOĞUT", "KİLİTLE", "DEŞARJ")
SUBS_A = ("LUMINA", "NEBULA")
ACTIONS_C = ("SULA", "BUHARLA", "HAVALANDIR", "GÖLGELE")
CODES_E = ("KALKAN-A", "SÜZÜL-C", "ZIRH-D", "İTKİ-B")


def build_datasets(mode: str = "full"):
    # Turkish domain prompts preserved verbatim for paper reproducibility
    mats_src = MATERIALS_A[:4] if mode == "quick" else MATERIALS_A

    # --- Domain A (Veltor Alchemy Lab -> Branch #0) ---
    train_a = []
    test_a = []
    for mat, trig, sub in mats_src:
        train_a.append((
            f"[ALKİMYA RAPORU] {mat} taşı + {trig} -> hangi ara ürün elde edilir?",
            sub,
        ))
        train_a.append((
            f"[ALKİMYA RAPORU] {mat} cevheri {trig} işlemine sokulursa hangi madde oluşur?",
            sub,
        ))
        test_a.append((
            f"[ALKİMYA RAPORU] {mat} örneği + {trig} -> ortaya çıkan ara ürün nedir?",
            sub,
        ))

    # --- Domain B (Orbis Space Station -> Branch #1) ---
    train_b = []
    test_b = []
    for sub, rmode, cmd in REACTOR_B:
        train_b.append((
            f"Orbis istasyonu kaptanı: {sub} yakıtı {rmode} sistemine bağlı. Hemen hangi manevra uygulanmalı?",
            cmd,
        ))
        train_b.append((
            f"Orbis köprü üstü emri: {rmode} sisteminde {sub} maddesi çalışıyor. Kaptan komutu nedir?",
            cmd,
        ))
        if mode == "full":
            train_b.append((
                f"Orbis istasyonunda {sub} maddesi {rmode} hattına verilirse hangi manevra yapılır?",
                cmd,
            ))
        test_b.append((
            f"Orbis istasyonu kaptanı: {sub} maddesi {rmode} sisteminde aktif. Hangi manevra uygulanmalı?",
            cmd,
        ))

    # --- Domain C (Silon Botanical Greenhouse - Distractor -> Branch #2) ---
    train_c = []
    test_c = []
    for cond, act in BOTANY_C:
        train_c.append((
            f"Sera günlüğü | Silon kubbesinde {cond}. Bahçıvan ne yapmalı?",
            act,
        ))
        train_c.append((
            f"Sera günlüğü | Silon bitkileri için {cond} ölçüldü. Bakım işlemi nedir?",
            act,
        ))
        if mode == "full":
            train_c.append((
                f"Sera günlüğü | Silon tarım bölgesinde {cond} raporlandı. Uygulanacak işlem nedir?",
                act,
            ))
        test_c.append((
            f"Sera günlüğü | Silon kubbesi sensörü: {cond}. Bahçıvanın adımı nedir?",
            act,
        ))

    # --- Suite 1 Compositional Test (A ∘ B: NEVER trained together!) ---
    cmd_map = {(s, rm): c for s, rm, c in REACTOR_B}
    comp_ab = []
    for mat, trig, sub in mats_src:
        for rmode in ("KALKAN", "MOTOR"):
            gold_cmd = cmd_map[(sub, rmode)]
            q_direct = (
                f"[ALKİMYA RAPORU] {mat} taşı + {trig} ile üretilen ara ürün, "
                f"Orbis istasyonu kaptanı tarafından {rmode} sistemine bağlandı. "
                f"Hemen hangi manevra uygulanmalı? Yalnızca tek kelime komutu yaz."
            )
            q_cot = (
                f"[ALKİMYA RAPORU] {mat} taşı + {trig} ile üretilen ara ürün, "
                f"Orbis istasyonu kaptanı tarafından {rmode} sistemine bağlandı. "
                f"Giriş cümlesi kurma; tek satırda 'Ara ürün -> Manevra' biçiminde yanıtla."
            )
            q_hop1 = (
                f"[ALKİMYA RAPORU] {mat} örneği + {trig} -> ortaya çıkan ara ürün nedir?"
            )
            comp_ab.append({
                "id": f"{mat}_{trig}_{rmode}",
                "material": mat,
                "trigger": trig,
                "mode": rmode,
                "gold_intermediate": sub,
                "gold_final": gold_cmd,
                "q_direct": q_direct,
                "q_cot": q_cot,
                "q_hop1": q_hop1,
                "hop2_tpl": (
                    "Orbis istasyonu kaptanı: {inter} maddesi "
                    + rmode
                    + " sisteminde aktif. Hangi manevra uygulanmalı?"
                ),
            })

    # --- Domain D (Star Archive / Planetary Catalog -> Branch #3) ---
    train_d = []
    test_d = []
    for planet, grav, atmo in PLANETS_D:
        ans = f"{grav} yerçekimi, {atmo} atmosfer"
        train_d.append((
            f"Yıldız arşivi kaydına göre {planet} gezegeninin fiziksel ortamı nasıldır?",
            ans,
        ))
        train_d.append((
            f"Yıldız arşivi gezegen raporu: {planet} gezegeninde yerçekimi ve atmosfer özellikleri nelerdir?",
            ans,
        ))
        if mode == "full":
            train_d.append((
                f"Yıldız arşivi kataloğunda {planet} gezegeni hangi yerçekimi ve atmosfer sınıfındadır?",
                ans,
            ))
        test_d.append((
            f"Yıldız arşivi kaydı: {planet} gezegeninin fiziksel ortamı (yerçekimi ve atmosfer) nasıldır?",
            ans,
        ))

    # --- Domain E (Flight Engineer Landing Protocol -> Branch #4) ---
    train_e = []
    test_e = []
    for grav, atmo, code in LANDING_E:
        train_e.append((
            f"Uçuş mühendisi notu: {grav} yerçekimi ve {atmo} atmosferde hangi iniş kodu devreye alınır?",
            code,
        ))
        train_e.append((
            f"Uçuş mühendisi el kitabı: {grav} yerçekimi, {atmo} atmosfer ortamı için iniş kodu nedir?",
            code,
        ))
        if mode == "full":
            train_e.append((
                f"Uçuş mühendisi kuralı: {grav} yerçekimi ile {atmo} atmosfer varsa hangi iniş kodu seçilir?",
                code,
            ))
        test_e.append((
            f"Uçuş mühendisi notu: {grav} yerçekimi ve {atmo} atmosfer koşullarında devreye alınacak iniş kodu nedir?",
            code,
        ))

    # --- Suite 2 Compositional Test (D + E: NEVER trained together!) ---
    code_map = {(g, a): c for g, a, c in LANDING_E}
    comp_de = []
    for planet, grav, atmo in PLANETS_D:
        gold_code = code_map[(grav, atmo)]
        q_variants = [
            (
                f"Yıldız arşivi kaydındaki {planet} gezegenine inerken, uçuş mühendisi notuna göre "
                f"hangi iniş kodu devreye alınır? Yalnızca kodu yaz.",
                f"Yıldız arşivi kaydındaki {planet} gezegeninin yerçekimi ve atmosferini, ardından "
                f"uçuş mühendisi notuna göre iniş kodunu giriş cümlesi kurmadan tek satırda yaz.",
            ),
            (
                f"Uçuş mühendisi notu ve yıldız arşivi kaydı birlikte kullanıldığında "
                f"{planet} gezegeni için hangi iniş kodu seçilir? Yalnızca kodu yaz.",
                f"Giriş yapmadan tek satırda yanıtla: Yıldız arşivi kaydına göre {planet} gezegeninin "
                f"fiziksel ortamı nedir ve uçuş mühendisi notuna göre hangi iniş kodu seçilir?",
            ),
        ]
        use_variants = q_variants[:1] if mode == "quick" else q_variants
        for vi, (qd, qc) in enumerate(use_variants):
            comp_de.append({
                "id": f"{planet}_v{vi}",
                "planet": planet,
                "gold_grav": grav,
                "gold_atmo": atmo,
                "gold_intermediate": f"{grav} yerçekimi, {atmo} atmosfer",
                "gold_final": gold_code,
                "q_direct": qd,
                "q_cot": qc,
                "q_hop1": f"Yıldız arşivi kaydı: {planet} gezegeninin fiziksel ortamı (yerçekimi ve atmosfer) nasıldır?",
                "hop2_tpl": (
                    "Uçuş mühendisi notu: {inter} koşullarında devreye alınacak iniş kodu nedir?"
                ),
            })

    return {
        "A": (train_a, test_a),
        "B": (train_b, test_b),
        "C": (train_c, test_c),
        "D": (train_d, test_d),
        "E": (train_e, test_e),
        "comp_ab": comp_ab,
        "comp_de": comp_de,
    }


def _norm_tr(text: str) -> str:
    return (
        text.replace("İ", "I")
        .replace("ı", "I")
        .replace("i", "I")
        .replace("Ğ", "G")
        .replace("ğ", "G")
        .replace("Ü", "U")
        .replace("ü", "U")
        .replace("Ş", "S")
        .replace("ş", "S")
        .replace("Ö", "O")
        .replace("ö", "O")
        .replace("Ç", "C")
        .replace("ç", "C")
        .upper()
    )


def extract_choice(text: str, choices: tuple[str, ...]) -> str | None:
    up = _norm_tr(text)
    # Prefer the last matching whole-word option (in CoT outputs the final command comes last)
    best_pos = -1
    best_choice = None
    for ch in choices:
        c_up = _norm_tr(ch)
        pat = r"(?<![A-Z0-9-])" + re.escape(c_up) + r"(?![A-Z0-9-])"
        for m in re.finditer(pat, up):
            if m.start() >= best_pos:
                best_pos = m.start()
                best_choice = ch
    return best_choice


def extract_planet_attrs(text: str) -> tuple[str | None, str | None]:
    up = _norm_tr(text)
    grav = "DÜŞÜK" if "DUSUK" in up else ("YÜKSEK" if "YUKSEK" in up else None)
    atmo = "ASİDİK" if "ASIDIK" in up else ("TEMİZ" if "TEMIZ" in up else None)
    return grav, atmo


@torch.no_grad()
def inspect_routing(atom: ValenceShell, user_prompt: str) -> dict:
    """Returns full branch similarities at route_layer, top-k alpha, and clause-window detection for a query."""
    prompt_str = atom._format_prompt(user_prompt)
    ids = atom.tokenizer(prompt_str, return_tensors="pt").input_ids.to(atom.device)
    h_route = atom._extract_route_hidden(ids)
    route = atom._compute_routing(h_route, prompt_end=ids.shape[1])
    comp = atom.detect_compositional_units(h_route, ids.shape[1])
    alpha_mean = route["alpha"].mean(dim=(0, 1)).cpu().tolist()
    act = [i for i in range(atom.max_branches) if bool(atom.active_mask[i].item())]
    k_norm = torch.nn.functional.normalize(atom.branch_keys, dim=-1, eps=1e-6)
    p_sim = torch.matmul(route["prompt_vec"], k_norm.T)[0].cpu().tolist()
    pairs = sorted(
        [(i, round(alpha_mean[i], 4), round(p_sim[i], 4)) for i in act],
        key=lambda x: x[1],
        reverse=True,
    )
    clause_pair = (
        [u[1] for u in comp["pair"] if u[0] == "branch"]
        if comp["pair"] is not None
        else []
    )
    return {
        "prompt_res": round(float(route["prompt_res"]), 4),
        "subspace_res": round(float(route.get("subspace_res", route["prompt_res"])), 4),
        "branch_res": round(float(route["branch_res"]), 4),
        "branch_gate": round(float(route["branch_gate"]), 3),
        "top2_branches": [p[0] for p in pairs[:2]],
        "clause_pair": clause_pair,
        "branch_alpha": {p[0]: p[1] for p in pairs},
        "branch_sim": {p[0]: p[2] for p in pairs},
    }


def eval_single_domain(atom: ValenceShell, items: list[tuple[str, str]], choices: tuple[str, ...] | None = None):
    hits = 0
    branches = []
    details = []
    for q, gold in items:
        ans, st = atom.chat(q, max_new_tokens=16)
        if choices is not None:
            pred = extract_choice(ans, choices)
            ok = pred == gold
        else:
            g_pred, a_pred = extract_planet_attrs(ans)
            g_gold, a_gold = extract_planet_attrs(gold)
            pred = f"{g_pred}/{a_pred}"
            ok = (g_pred == g_gold) and (a_pred == a_gold)
        if ok:
            hits += 1
        dom_b = st.get("dominant_branch", -1)
        branches.append(dom_b)
        details.append({
            "gold": gold,
            "pred": pred,
            "raw": ans[:80],
            "ok": ok,
            "branch": dom_b,
            "res": st.get("resonance", 0.0),
            "ood_gate": st.get("ood_gate", 0.0),
            "abstained": st.get("abstained", False),
        })
    maj_b = max(set(branches), key=branches.count) if branches else -1
    return hits / max(1, len(items)), maj_b, details


def eval_compositional_suite(
    atom: ValenceShell,
    items: list[dict],
    final_choices: tuple[str, ...],
    expected_pair: tuple[int, int] | None,
    suite_kind: str,
    run_modes: tuple[str, ...] = ("direct_k1", "direct_k2", "cot_k2", "workspace", "two_hop"),
) -> dict:
    """
    Evaluates a compositional suite across 5 modes:
      - direct_k1 : Direct answer, top_k_branches=1 (single-branch ablation)
      - direct_k2 : Direct answer, top_k_branches=2 (simultaneous dual-branch MoE)
      - cot_k2    : Single-pass intermediate step + final answer, top_k_branches=2
      - workspace : Autonomous Global Workspace (raw q_direct -> clause detection + entropy ordering + 2 isolated branches)
      - two_hop   : Upper bound (oracle-decomposed q_hop1 -> hop2_tpl)
    """
    orig_k = atom.top_k_branches
    out = {}

    for m in run_modes:
        if m == "direct_k1":
            atom.top_k_branches = 1
        else:
            atom.top_k_branches = max(2, orig_k)

        final_hits = 0
        inter_hits = 0
        abstain_cnt = 0
        both_br_hits = 0
        clause_pair_hits = 0
        ood_gates = []
        res_vals = []
        samples = []

        for it in items:
            if m in ("direct_k1", "direct_k2"):
                q = it["q_direct"]
                rinfo = inspect_routing(atom, q)
                ans, st = atom.chat(q, max_new_tokens=10)
                pred_final = extract_choice(ans, final_choices)
                ok_final = pred_final == it["gold_final"]
                ok_inter = None
                raw_out = ans[:80]
            elif m == "cot_k2":
                q = it["q_cot"]
                rinfo = inspect_routing(atom, q)
                ans, st = atom.chat(q, max_new_tokens=64)
                pred_final = extract_choice(ans, final_choices)
                ok_final = pred_final == it["gold_final"]
                if suite_kind == "ab":
                    ok_inter = extract_choice(ans, SUBS_A) == it["gold_intermediate"]
                else:
                    gp, ap = extract_planet_attrs(ans)
                    ok_inter = (gp == it["gold_grav"]) and (ap == it["gold_atmo"])
                raw_out = ans[:140]
            elif m == "workspace":
                q = it["q_direct"]
                rinfo = inspect_routing(atom, q)
                ans, st = atom.chat(q, max_new_tokens=14, auto_compose=True)
                pred_final = extract_choice(ans, final_choices)
                ok_final = pred_final == it["gold_final"]
                inter_raw = st.get("workspace_intermediate", "")
                if suite_kind == "ab":
                    ok_inter = extract_choice(inter_raw, SUBS_A) == it["gold_intermediate"]
                else:
                    gp, ap = extract_planet_attrs(inter_raw)
                    ok_inter = (gp == it["gold_grav"]) and (ap == it["gold_atmo"])
                ws_u = st.get("workspace_units", [])
                ws_h = st.get("workspace_entropies", [])
                raw_out = f"WS{ws_u}H{ws_h}:[{inter_raw[:32]}] -> [{ans.strip()[:32]}]"
            else:  # two_hop (oracle upper bound)
                rinfo = inspect_routing(atom, it["q_direct"])
                ans1, st1 = atom.chat(it["q_hop1"], max_new_tokens=14)
                if suite_kind == "ab":
                    inter_pred = extract_choice(ans1, SUBS_A)
                    ok_inter = inter_pred == it["gold_intermediate"]
                    inter_txt = inter_pred if inter_pred else ans1.strip()[:24]
                else:
                    gp, ap = extract_planet_attrs(ans1)
                    ok_inter = (gp == it["gold_grav"]) and (ap == it["gold_atmo"])
                    inter_txt = f"{gp} yerçekimi ve {ap} atmosfer" if (gp and ap) else ans1.strip()[:36]
                q2 = it["hop2_tpl"].format(inter=inter_txt)
                ans2, st = atom.chat(q2, max_new_tokens=10)
                pred_final = extract_choice(ans2, final_choices)
                ok_final = pred_final == it["gold_final"]
                st["hop1_branch"] = st1.get("dominant_branch", -1)
                st["hop2_branch"] = st.get("dominant_branch", -1)
                raw_out = f"H1:[{ans1.strip()[:32]}] -> H2:[{ans2.strip()[:32]}]"

            if ok_final:
                final_hits += 1
            if ok_inter:
                inter_hits += 1
            if st.get("abstained", False):
                abstain_cnt += 1
            ood_gates.append(float(st.get("ood_gate", 0.0)))
            res_vals.append(float(st.get("resonance", 0.0)))

            hit_pair = False
            hit_clause = False
            if expected_pair is not None and expected_pair[0] != expected_pair[1]:
                hit_pair = set(expected_pair).issubset(set(rinfo["top2_branches"]))
                hit_clause = set(expected_pair).issubset(set(rinfo.get("clause_pair", [])))
                if hit_pair:
                    both_br_hits += 1
                if hit_clause:
                    clause_pair_hits += 1

            samples.append({
                "id": it["id"],
                "gold": it["gold_final"],
                "pred": pred_final,
                "ok": ok_final,
                "ok_inter": ok_inter,
                "raw": raw_out,
                "res": st.get("resonance", 0.0),
                "ood_gate": st.get("ood_gate", 0.0),
                "abstained": st.get("abstained", False),
                "top2": rinfo["top2_branches"],
                "clause_pair": rinfo.get("clause_pair", []),
                "branch_alpha": rinfo["branch_alpha"],
                "hit_both_branches": hit_pair,
                "hit_clause_pair": hit_clause,
            })

        n = max(1, len(items))
        out[m] = {
            "final_acc": round(final_hits / n, 4),
            "inter_acc": round(inter_hits / n, 4) if m in ("cot_k2", "workspace", "two_hop") else None,
            "abstain_rate": round(abstain_cnt / n, 4),
            "both_branches_top2_rate": round(both_br_hits / n, 4) if expected_pair is not None else None,
            "clause_pair_hit_rate": round(clause_pair_hits / n, 4) if expected_pair is not None else None,
            "mean_ood_gate": round(sum(ood_gates) / n, 4),
            "mean_res": round(sum(res_vals) / n, 4),
            "samples": samples,
        }

    atom.top_k_branches = orig_k
    return out


def generate_compositional_dashboard(report: dict, html_path: str):
    payload_js = json.dumps(report, ensure_ascii=False)
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>ValenceShell Axis 3 — Cross-Branch Compositional Reasoning</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:#0d1117; color:#e6edf3; margin:0; padding:24px; }}
  h1, h2 {{ margin:0 0 12px 0; }}
  .sub {{ color:#8b949e; margin-bottom:20px; }}
  .grid {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap:14px; margin-bottom:22px; }}
  .card {{ background:#161b22; border:1px solid #30363d; border-radius:10px; padding:16px; }}
  .val {{ font-size:28px; font-weight:700; color:#58a6ff; }}
  .lbl {{ font-size:12px; color:#8b949e; text-transform:uppercase; }}
  table {{ width:100%; border-collapse:collapse; margin-top:10px; font-size:13px; }}
  th, td {{ border:1px solid #30363d; padding:8px 10px; text-align:left; }}
  th {{ background:#21262d; }}
  .ok {{ color:#3fb950; font-weight:600; }}
  .bad {{ color:#f85149; font-weight:600; }}
  .warn {{ color:#d29922; font-weight:600; }}
  .bar-wrap {{ background:#21262d; border-radius:6px; height:14px; width:100%; overflow:hidden; }}
  .bar {{ background:linear-gradient(90deg, #1f6feb, #3fb950); height:100%; }}
</style>
</head>
<body>
  <h1>ValenceShell — Axis 3: Cross-Branch Compositional Reasoning</h1>
  <div class="sub" id="meta"></div>
  <div class="grid" id="cards"></div>

  <div class="card" style="margin-bottom:20px;">
    <h2>Single-Domain Mastery &amp; Branch Separation (Mitosis Verification)</h2>
    <table id="singleTbl"></table>
  </div>

  <div class="card" style="margin-bottom:20px;">
    <h2>Suite 1 (A∘B Sequential 2-Step) &amp; Suite 2 (D+E Parallel Entity×Protocol) Comparison</h2>
    <table id="compTbl"></table>
  </div>

  <div class="card">
    <h2>Per-Sample Routing &amp; OOD Gate Diagnostics (Workspace / Direct top_k=2)</h2>
    <table id="diagTbl"></table>
  </div>

<script>
const R = {payload_js};
document.getElementById("meta").textContent =
  `Model: ${{R.meta.model_path}} | Profile: ${{R.meta.profile}} | Mode: ${{R.meta.mode}} | Duration: ${{R.meta.duration_sec}}s | Active Branches: ${{R.final_state.active_branches}} | Mitosis: ${{R.summary.mitosis_count}}`;

const pct = v => v === null || v === undefined ? "-" : (v * 100).toFixed(1) + "%";
const cards = [
  ["A∘B Direct (k=1 -> k=2)", `${{pct(R.suite1_ab.direct_k1.final_acc)}} → ${{pct(R.suite1_ab.direct_k2.final_acc)}}`],
  ["A∘B Workspace / Oracle 2-Hop", `${{pct(R.suite1_ab.workspace ? R.suite1_ab.workspace.final_acc : null)}} / ${{pct(R.suite1_ab.two_hop.final_acc)}}`],
  ["D+E Direct (k=1 -> k=2)", `${{pct(R.suite2_de.direct_k1.final_acc)}} → ${{pct(R.suite2_de.direct_k2.final_acc)}}`],
  ["D+E Workspace / Oracle 2-Hop", `${{pct(R.suite2_de.workspace ? R.suite2_de.workspace.final_acc : null)}} / ${{pct(R.suite2_de.two_hop.final_acc)}}`],
  ["Branch Separation (A≠B, D≠E)", `${{R.summary.suite1_branches_distinct ? "YES" : "NO"}} / ${{R.summary.suite2_branches_distinct ? "YES" : "NO"}}`],
];
document.getElementById("cards").innerHTML = cards.map(([l,v]) =>
  `<div class="card"><div class="lbl">${{l}}</div><div class="val">${{v}}</div></div>`
).join("");

let sRows = "<tr><th>Domain</th><th>Accuracy</th><th>Dominant Branch</th></tr>";
for (const [k, info] of Object.entries(R.single_domains)) {{
  sRows += `<tr><td>${{k}}</td><td>${{pct(info.acc)}}</td><td>Branch #${{info.branch}}</td></tr>`;
}}
document.getElementById("singleTbl").innerHTML = sRows;

let cRows = "<tr><th>Suite</th><th>Mode</th><th>Final Acc</th><th>Intermediate</th><th>Top-2 Alpha</th><th>Clause Pair</th><th>Mean OOD</th><th>Abstain</th></tr>";
for (const [sName, sObj] of [["Baseline (Untrained A∘B)", R.baseline_ab], ["Suite 1 (A∘B)", R.suite1_ab], ["Baseline (Untrained D+E)", R.baseline_de], ["Suite 2 (D+E)", R.suite2_de]]) {{
  for (const [mName, mObj] of Object.entries(sObj)) {{
    cRows += `<tr><td>${{sName}}</td><td>${{mName}}</td><td><b>${{pct(mObj.final_acc)}}</b></td><td>${{pct(mObj.inter_acc)}}</td><td>${{pct(mObj.both_branches_top2_rate)}}</td><td>${{pct(mObj.clause_pair_hit_rate)}}</td><td>${{mObj.mean_ood_gate}}</td><td>${{pct(mObj.abstain_rate)}}</td></tr>`;
  }}
}}
document.getElementById("compTbl").innerHTML = cRows;

let dRows = "<tr><th>Suite</th><th>Sample</th><th>Gold</th><th>Pred</th><th>Clause Pair</th><th>Workspace Output</th><th>Res / OOD</th><th>Status</th></tr>";
for (const [tag, arr] of [["A∘B", (R.suite1_ab.workspace || R.suite1_ab.direct_k2).samples], ["D+E", (R.suite2_de.workspace || R.suite2_de.direct_k2).samples]]) {{
  for (const s of arr) {{
    const cls = s.ok ? "ok" : (s.abstained ? "warn" : "bad");
    dRows += `<tr><td>${{tag}}</td><td>${{s.id}}</td><td>${{s.gold}}</td><td class="${{cls}}">${{s.pred || "-"}}</td><td>${{JSON.stringify(s.clause_pair || s.top2)}}</td><td>${{s.raw}}</td><td>${{s.res}} / ${{s.ood_gate}}</td><td class="${{cls}}">${{s.abstained ? "ABSTAIN" : (s.ok ? "CORRECT" : "WRONG")}}</td></tr>`;
  }}
}}
document.getElementById("diagTbl").innerHTML = dRows;
</script>
</body>
</html>
"""
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)


def run_compositional_benchmark(
    model_path: str,
    mode: str = "quick",
    profile: str = "auto",
    load_in_4bit: bool | str = "auto",
    engram_dropout: float = 0.35,
    out_prefix: str = "compositional",
):
    t0 = time.time()
    data = build_datasets(mode=mode)

    if mode == "quick":
        epochs_dom = 4
        steps_dom = 4
        replay_steps = 1
    else:
        epochs_dom = 6
        steps_dom = 5
        replay_steps = 2

    atom = ValenceShell(
        model_path=model_path,
        max_branches=8,
        max_subcores=2,
        top_k_branches=2,
        profile=profile,
        load_in_4bit=load_in_4bit,
    )

    print("\n" + "=" * 76)
    print(f"AXIS 3: CROSS-BRANCH COMPOSITIONAL REASONING (mode={mode}, model={model_path})")
    print("=" * 76)

    # 0) Untrained Proton Baseline (proves zero pretraining leakage)
    print("\n[Stage 0] Evaluating untrained frozen Proton baseline...")
    base_ab = eval_compositional_suite(
        atom, data["comp_ab"], ACTIONS_B, None, "ab", run_modes=("direct_k2",)
    )
    base_de = eval_compositional_suite(
        atom, data["comp_de"], CODES_E, None, "de", run_modes=("direct_k2",)
    )
    print(
        f"  Baseline A∘B Direct={base_ab['direct_k2']['final_acc']*100:.1f}% | "
        f"Baseline D+E Direct={base_de['direct_k2']['final_acc']*100:.1f}%"
    )

    # 1) Train 5 domains sequentially and in complete isolation (cross-branch examples = 0!)
    train_order = [
        ("A_Veltor_Alkimya", data["A"][0]),
        ("B_Orbis_Reaktor", data["B"][0]),
        ("C_Silon_Botanik_Celdirici", data["C"][0]),
        ("D_Galaktik_Gezegenler", data["D"][0]),
        ("E_Inis_Protokolu", data["E"][0]),
    ]
    print("\n[Stage 1] Training 5 domains sequentially in isolation (cross-branch examples = 0)...")
    for d_idx, (d_name, pairs) in enumerate(train_order):
        last_loss = 0.0
        for ep in range(epochs_dom):
            last_loss = atom.learn_batch(
                pairs,
                steps=steps_dom,
                batch_size=4,
                lr_scale=0.95,
                engram_dropout=engram_dropout,
                idle_limit=10**9,
                shuffle=True,
                seed=700 + d_idx * 31 + ep,
            )
        print(
            f"  Trained:   {d_name:28s} | loss={last_loss:.3f} | "
            f"active_branches={int(atom.active_mask.sum().item())}"
        )

    # Light sleep consolidation (stabilize branches; disable subcore promotion so outer branches remain comparable)
    print("\n[Stage 2] Sleep Replay (consolidating all 5 domains)...")
    atom.sleep_consolidate(
        replay_rounds=1,
        replay_steps=replay_steps,
        promote=False,
        engram_dropout=engram_dropout,
    )

    # 2) Single-Domain Mastery & Branch Separation Check
    print("\n[Stage 3] Single-Domain Mastery & Branch Separation:")
    acc_a, br_a, det_a = eval_single_domain(atom, data["A"][1], SUBS_A)
    acc_b, br_b, det_b = eval_single_domain(atom, data["B"][1], ACTIONS_B)
    acc_c, br_c, det_c = eval_single_domain(atom, data["C"][1], ACTIONS_C)
    acc_d, br_d, det_d = eval_single_domain(atom, data["D"][1], None)
    acc_e, br_e, det_e = eval_single_domain(atom, data["E"][1], CODES_E)

    single_domains = {
        "A_Veltor_Alkimya": {"acc": round(acc_a, 4), "branch": br_a, "details": det_a},
        "B_Orbis_Reaktor": {"acc": round(acc_b, 4), "branch": br_b, "details": det_b},
        "C_Silon_Celdirici": {"acc": round(acc_c, 4), "branch": br_c, "details": det_c},
        "D_Galaktik_Gezegenler": {"acc": round(acc_d, 4), "branch": br_d, "details": det_d},
        "E_Inis_Protokolu": {"acc": round(acc_e, 4), "branch": br_e, "details": det_e},
    }
    for k, v in single_domains.items():
        print(f"  {k:24s} -> Accuracy={v['acc']*100:5.1f}% | Dominant Branch=#{v['branch']}")

    # 3) Cross-Branch Compositional Tests (5 Modes: Direct k=1, Direct k=2, CoT k=2, Workspace, Two-Hop)
    print("\n[Stage 4] Evaluating Suite 1 (A∘B Sequential 2-Step Composition)...")
    res_ab = eval_compositional_suite(atom, data["comp_ab"], ACTIONS_B, (br_a, br_b), "ab")
    for m, v in res_ab.items():
        inter_s = f" | Inter={v['inter_acc']*100:5.1f}%" if v["inter_acc"] is not None else ""
        cl_s = f" | Clause={v['clause_pair_hit_rate']*100:5.1f}%" if v["clause_pair_hit_rate"] is not None else ""
        print(
            f"  A∘B [{m:9s}] Final={v['final_acc']*100:5.1f}%{inter_s} | "
            f"Top2(A,B)={v['both_branches_top2_rate']*100:5.1f}%{cl_s} | "
            f"OOD={v['mean_ood_gate']:.3f} | Abstain={v['abstain_rate']*100:4.1f}%"
        )

    print("\n[Stage 5] Evaluating Suite 2 (D+E Parallel Entity×Protocol Composition)...")
    res_de = eval_compositional_suite(atom, data["comp_de"], CODES_E, (br_d, br_e), "de")
    for m, v in res_de.items():
        inter_s = f" | Inter={v['inter_acc']*100:5.1f}%" if v["inter_acc"] is not None else ""
        cl_s = f" | Clause={v['clause_pair_hit_rate']*100:5.1f}%" if v["clause_pair_hit_rate"] is not None else ""
        print(
            f"  D+E [{m:9s}] Final={v['final_acc']*100:5.1f}%{inter_s} | "
            f"Top2(D,E)={v['both_branches_top2_rate']*100:5.1f}%{cl_s} | "
            f"OOD={v['mean_ood_gate']:.3f} | Abstain={v['abstain_rate']*100:4.1f}%"
        )

    snap = atom.snapshot_neural_state("final")
    report = {
        "meta": {
            "model_path": model_path,
            "device": atom.device,
            "mode": mode,
            "profile": atom.profile_name,
            "d_core": atom.d_core,
            "num_layers": atom.num_layers,
            "engram_dropout": engram_dropout,
            "duration_sec": round(time.time() - t0, 1),
        },
        "summary": {
            "mitosis_count": sum(1 for e in atom.event_log if e["event"] == "mitosis"),
            "suite1_branches_distinct": br_a != br_b,
            "suite2_branches_distinct": br_d != br_e,
            "ab_direct_k1": res_ab["direct_k1"]["final_acc"],
            "ab_direct_k2": res_ab["direct_k2"]["final_acc"],
            "ab_cot_k2": res_ab["cot_k2"]["final_acc"],
            "ab_workspace": res_ab["workspace"]["final_acc"],
            "ab_two_hop": res_ab["two_hop"]["final_acc"],
            "de_direct_k1": res_de["direct_k1"]["final_acc"],
            "de_direct_k2": res_de["direct_k2"]["final_acc"],
            "de_cot_k2": res_de["cot_k2"]["final_acc"],
            "de_workspace": res_de["workspace"]["final_acc"],
            "de_two_hop": res_de["two_hop"]["final_acc"],
        },
        "single_domains": single_domains,
        "baseline_ab": base_ab,
        "baseline_de": base_de,
        "suite1_ab": res_ab,
        "suite2_de": res_de,
        "final_state": snap,
        "events": atom.event_log,
    }

    json_path = f"{out_prefix}_telemetry.json"
    html_path = f"{out_prefix}_dashboard.html"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    generate_compositional_dashboard(report, html_path)

    print("\n" + "=" * 76)
    print(f"AXIS 3 COMPLETED ({report['meta']['duration_sec']}s) -> {json_path} & {html_path}")
    print("=" * 76)
    return report


def main():
    default_local = "./gemma-3-1b-it"
    parser = argparse.ArgumentParser(
        description="ValenceShell Axis 3: Cross-Branch Compositional Reasoning Benchmark"
    )
    parser.add_argument(
        "--model",
        default=default_local if os.path.isdir(default_local) else "google/gemma-3-1b-it",
    )
    parser.add_argument("--mode", choices=["quick", "full"], default="quick")
    parser.add_argument("--profile", choices=["auto", "small", "e4b"], default="auto")
    parser.add_argument("--load-in-4bit", choices=["auto", "true", "false"], default="auto")
    parser.add_argument("--engram-dropout", type=float, default=0.35)
    parser.add_argument("--out", default="compositional")
    args = parser.parse_args()

    q4 = args.load_in_4bit if args.load_in_4bit == "auto" else (args.load_in_4bit == "true")
    run_compositional_benchmark(
        model_path=args.model,
        mode=args.mode,
        profile=args.profile,
        load_in_4bit=q4,
        engram_dropout=args.engram_dropout,
        out_prefix=args.out,
    )


if __name__ == "__main__":
    main()
