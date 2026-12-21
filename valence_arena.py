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
# GAME 1: ARC-MINI SYMBOLIC GRID PHYSICS ("ZETA-SHIFT")
#   Deterministic 3x3 grid physics absent from model pretraining:
#   - '#' particles shift 1 cell to the right.
#   - '@' acts as a wall ('#' at the right edge or before '@' stays put).
#   - When a moving '#' collides with a stationary '#', it fuses into '*'.
#   Evaluated on 100% unseen boards (Exact Match + Cell Accuracy).
# ==============================================================================
def apply_zeta_shift(grid: list[list[str]]) -> list[list[str]]:
    out = [row[:] for row in grid]
    for r in range(len(out)):
        row = out[r][:]
        # Process right-to-left: resolve the rightmost particle's move/collision first
        for c in range(len(row) - 1, -1, -1):
            if row[c] == "#":
                if c == len(row) - 1 or row[c + 1] == "@":
                    continue  # Wall or right boundary -> stays in place
                elif row[c + 1] == ".":
                    row[c + 1] = "#"
                    row[c] = "."
                elif row[c + 1] == "#":
                    row[c + 1] = "*"  # Two particles collided -> fusion!
                    row[c] = "."
        out[r] = row
    return out


def grid_to_str(grid: list[list[str]]) -> str:
    return "\n".join(" ".join(row) for row in grid)


def parse_grid(text: str, size: int = 3) -> list[list[str]] | None:
    """
    Accepts only genuine grid rows (., #, @, * and spaces).
    Prevents false-positive cell scores from prose lines such as Markdown bold
    (**Rules:**) or numbered lists (1. **@).
    """
    valid = {".", "#", "@", "*"}
    lines = []
    for raw in text.strip().splitlines():
        s = raw.strip()
        if not s:
            continue
        # Reject explanatory lines containing letters or digits
        if re.search(r"[A-Za-zÇĞİÖŞÜçğıöşü0-9]", s):
            continue
        # Markdown asterisk runs (** or ***) are not valid space-separated board rows
        if "**" in s:
            continue
        parts = s.split()
        if len(parts) == size and all(p in valid for p in parts):
            lines.append(parts)
        elif len(s) == size and all(ch in valid for ch in s):
            lines.append(list(s))
        if len(lines) == size:
            break
    return lines if len(lines) == size else None


def score_grid(pred_text: str, target_grid: list[list[str]]) -> tuple[bool, float]:
    pred = parse_grid(pred_text, size=len(target_grid))
    if pred is None:
        return False, 0.0
    total = len(target_grid) * len(target_grid[0])
    matches = sum(
        1
        for r in range(len(target_grid))
        for c in range(len(target_grid[0]))
        if pred[r][c] == target_grid[r][c]
    )
    return matches == total, matches / total


def generate_arc_boards(count: int, seed: int = 101, exclude: set[str] | None = None):
    rng = random.Random(seed)
    seen = set(exclude) if exclude else set()
    boards = []
    attempts = 0
    while len(boards) < count and attempts < count * 40:
        attempts += 1
        grid = [["." for _ in range(3)] for _ in range(3)]
        # Place 2-4 '#' and 1-2 '@' per board so shifts, blocks, and fusions stay balanced
        cells = [(r, c) for r in range(3) for c in range(3)]
        rng.shuffle(cells)
        n_hash = rng.randint(2, 4)
        n_wall = rng.randint(1, 2)
        for r, c in cells[:n_hash]:
            grid[r][c] = "#"
        for r, c in cells[n_hash : n_hash + n_wall]:
            grid[r][c] = "@"
        key = grid_to_str(grid)
        if key not in seen:
            seen.add(key)
            boards.append((grid, apply_zeta_shift(grid)))
    return boards


# Turkish/bilingual domain prompts preserved verbatim for paper reproducibility
def format_arc_prompt(grid: list[list[str]]) -> str:
    return (
        "ZETA-KAYMA 3x3 ızgara kuralını aşağıdaki tahtaya uygula ve yalnızca sonuç "
        "3x3 tahtayı yaz:\n"
        f"{grid_to_str(grid)}"
    )


# ==============================================================================
# GAME 2: ORBITAL VAULT (HIDDEN-RULE INTERACTIVE STRATEGY GAME)
#   Model takes an action -> environment returns reward + feedback -> model learns online.
#   When inverted=True, rules silently flip (live JIT Bailout test).
# ==============================================================================
# Turkish/bilingual domain prompts preserved verbatim for paper reproducibility
VAULT_ACTIONS = ["AKTAR", "KİLİTLE", "DEŞARJ", "SOĞUT"]
VAULT_COLORS = ["KIRMIZI", "MAVİ", "YEŞİL"]
VAULT_SHIELDS = ["AÇIK", "KAPALI"]


def oracle_vault_action(energy: int, shield: str, color: str, inverted: bool = False) -> str:
    if not inverted:
        if color == "KIRMIZI" and energy >= 5:
            return "SOĞUT"
        if shield == "KAPALI":
            return "KİLİTLE"
        if color == "MAVİ":
            return "AKTAR"
        return "DEŞARJ"
    else:
        # Paradigm Shift (Rule Inversion)
        if color == "KIRMIZI" and energy >= 5:
            return "DEŞARJ"
        if shield == "KAPALI":
            return "AKTAR"
        if color == "MAVİ":
            return "SOĞUT"
        return "KİLİTLE"


def format_vault_prompt(energy: int, shield: str, color: str) -> str:
    return (
        f"Orbital Kasa Durumu -> Enerji: {energy}, Kalkan: {shield}, Renk: {color}. "
        f"Geçerli hamleler: AKTAR, KİLİTLE, DEŞARJ, SOĞUT. "
        f"Tek kelimeyle en doğru hamleyi yaz:"
    )


def _norm_tr(text: str) -> str:
    """Normalize Turkish dotted/dotless I (İ/I/ı/i) case differences."""
    return (
        text.replace("İ", "I")
        .replace("ı", "I")
        .replace("i", "I")
        .upper()
    )


def extract_vault_action(reply: str) -> str | None:
    up = _norm_tr(reply)
    for act in VAULT_ACTIONS:
        if _norm_tr(act) in up:
            return act
    return None


def sample_vault_states(
    count: int,
    seed: int = 202,
    exclude: set[tuple] | None = None,
    inverted: bool = False,
):
    """Stratified sampling balanced across all 4 action classes (AKTAR, KİLİTLE, DEŞARJ, SOĞUT)."""
    rng = random.Random(seed)
    all_states = [
        (e, s, c)
        for e in range(1, 10)
        for s in VAULT_SHIELDS
        for c in VAULT_COLORS
    ]
    if exclude:
        all_states = [st for st in all_states if st not in exclude]
    buckets: dict[str, list[tuple]] = {act: [] for act in VAULT_ACTIONS}
    for st in all_states:
        buckets[oracle_vault_action(*st, inverted=inverted)].append(st)
    for b in buckets.values():
        rng.shuffle(b)
    selected: list[tuple] = []
    while len(selected) < count:
        added = False
        for act in VAULT_ACTIONS:
            if buckets[act] and len(selected) < count:
                selected.append(buckets[act].pop())
                added = True
        if not added:
            break
    rng.shuffle(selected)
    return selected


# ==============================================================================
# GAME 3: COMPOSITIONAL TRANSFER GAME (ZETA-FUSION PREDICTION)
#   Combines Game 1's 3x3 ZETA-SHIFT physics with a new binary decision rule:
#   "Does a fusion (*) occur on the board after ZETA-SHIFT? Answer YES or NO."
# ==============================================================================
# Turkish/bilingual domain prompts preserved verbatim for paper reproducibility
def format_transfer_prompt(grid: list[list[str]]) -> str:
    return (
        "ZETA-FÜZYON karar testi: Aşağıdaki 3x3 tahtaya ZETA-KAYMA uygulandığında "
        "en az bir füzyon (*) oluşur mu? Yalnızca EVET veya HAYIR yaz:\n"
        f"{grid_to_str(grid)}"
    )


def has_fusion(after_grid: list[list[str]]) -> bool:
    return any("*" in row for row in after_grid)


def generate_balanced_transfer_boards(count: int, seed: int = 303, exclude: set[str] | None = None):
    pool = generate_arc_boards(count * 8, seed=seed, exclude=exclude)
    pos = [b for b in pool if has_fusion(b[1])]
    neg = [b for b in pool if not has_fusion(b[1])]
    half = count // 2
    out = pos[:half] + neg[: count - half]
    random.Random(seed + 1).shuffle(out)
    return out


# ==============================================================================
# INTERACTIVE NEURAL ACTIVITY HTML DASHBOARD GENERATOR (Zero External Dependencies)
# ==============================================================================
def generate_neural_dashboard(report: dict, out_path: str = "arena_dashboard.html"):
    data_json = json.dumps(report, ensure_ascii=False)
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>ValenceArena — Neural Activity &amp; Stress Test Dashboard</title>
<style>
  :root {{
    --bg: #0b0f17; --card: #121826; --border: #232d42;
    --text: #e6edf7; --muted: #8b9bb4;
    --cyan: #38bdf8; --emerald: #34d399; --amber: #fbbf24; --rose: #fb7185; --violet: #a78bfa;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
         background: var(--bg); color: var(--text); padding: 24px; }}
  h1 {{ margin: 0 0 6px 0; font-size: 24px; letter-spacing: -0.02em; }}
  .subtitle {{ color: var(--muted); font-size: 13px; margin-bottom: 22px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 20px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }}
  .kpi-label {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); }}
  .kpi-val {{ font-size: 28px; font-weight: 700; margin-top: 6px; }}
  .kpi-sub {{ font-size: 12px; color: var(--muted); margin-top: 4px; }}
  .two-col {{ display: grid; grid-template-columns: 1.5fr 1fr; gap: 16px; margin-bottom: 20px; }}
  @media (max-width: 900px) {{ .two-col {{ grid-template-columns: 1fr; }} }}
  h2 {{ margin: 0 0 12px 0; font-size: 15px; color: #cbd5e1; }}
  svg {{ width: 100%; height: 220px; display: block; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; color: var(--muted); margin-top: 8px; }}
  .dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 5px; }}
  .branch-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(155px, 1fr)); gap: 10px; }}
  .b-card {{ border: 1px solid var(--border); border-radius: 10px; padding: 10px; background: #0f1522; }}
  .b-card.inactive {{ opacity: 0.42; }}
  .b-badge {{ display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 10px; font-weight: 600; }}
  .b-val {{ background: rgba(56,189,248,0.18); color: var(--cyan); }}
  .b-in {{ background: rgba(167,139,250,0.22); color: var(--violet); }}
  .b-sc {{ background: rgba(251,191,36,0.22); color: var(--amber); }}
  .bar-bg {{ height: 6px; background: #1e293b; border-radius: 4px; overflow: hidden; margin-top: 4px; }}
  .bar-fill {{ height: 100%; border-radius: 4px; }}
  .events {{ max-height: 260px; overflow-y: auto; font-size: 12px; }}
  .ev-row {{ display: flex; justify-content: space-between; padding: 7px 0; border-bottom: 1px solid #1b2436; gap: 10px; }}
  .ev-type {{ font-weight: 600; }}
  .ev-mitosis {{ color: var(--cyan); }}
  .ev-apoptosis {{ color: var(--rose); }}
  .ev-electron_capture {{ color: var(--amber); }}
  .ev-jit_bailout {{ color: #f97316; }}
  .ev-inner_shell_promotion {{ color: var(--violet); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #1b2436; }}
  th {{ color: var(--muted); font-size: 11px; text-transform: uppercase; }}
</style>
</head>
<body>
  <h1>ValenceArena — Neural Activity &amp; Continual Learning Stress Test</h1>
  <div class="subtitle" id="meta"></div>
  <div class="grid" id="kpis"></div>
  <div class="two-col">
    <div class="card">
      <h2>Neural Activity Timeline (Branches, Inner Shell, Neutron, Resonance)</h2>
      <svg id="neuralChart" viewBox="0 0 640 220"></svg>
      <div class="legend">
        <span><i class="dot" style="background:var(--cyan)"></i>Active Branches</span>
        <span><i class="dot" style="background:var(--violet)"></i>Inner Shell</span>
        <span><i class="dot" style="background:var(--amber)"></i>Neutron Sub-Core</span>
        <span><i class="dot" style="background:var(--emerald)"></i>Resonance EMA (×5)</span>
      </div>
    </div>
    <div class="card">
      <h2>Lifecycle Event Stream (Mitosis / Apoptosis / Bailout)</h2>
      <div class="events" id="events"></div>
    </div>
  </div>
  <div class="two-col">
    <div class="card">
      <h2>Per-Game Performance Summary (Unseen Test Sets)</h2>
      <table id="gameTable">
        <thead><tr><th>Stage</th><th>Before</th><th>After</th><th>Notes</th></tr></thead>
        <tbody></tbody>
      </table>
    </div>
    <div class="card">
      <h2>Final ValenceShell &amp; Core Anatomy</h2>
      <div class="branch-grid" id="anatomy"></div>
    </div>
  </div>

<script>
const R = {data_json};
document.getElementById("meta").textContent =
  `Model: ${{R.meta.model_path}} | Device: ${{R.meta.device}} | Mode: ${{R.meta.mode}} | Engram Dropout: ${{R.meta.engram_dropout}} | Duration: ${{R.meta.duration_sec}}s`;

const s = R.summary;
const kpis = [
  ["Game 1: ARC-Mini (Cell)", `${{(s.game1_cell_after*100).toFixed(1)}}%`, `Before: ${{(s.game1_cell_before*100).toFixed(1)}}% | Exact Board: ${{(s.game1_exact_after*100).toFixed(0)}}%`, "var(--cyan)"],
  ["Game 2: Orbital Vault", `${{(s.game2_acc_after*100).toFixed(1)}}%`, `Before: ${{(s.game2_acc_before*100).toFixed(1)}}% | Online Learning`, "var(--emerald)"],
  ["Game 3: Transfer (Fusion)", `${{(s.game3_acc_after*100).toFixed(1)}}%`, `Before: ${{(s.game3_acc_before*100).toFixed(1)}}%`, "var(--violet)"],
  ["Game 4: Rule Inversion", `${{(s.game4_shift_after*100).toFixed(1)}}%`, `Post-inversion adaptation`, "var(--amber)"],
  ["Backward Retention (Game 1)", `${{(s.backward_game1_cell*100).toFixed(1)}}%`, `ARC-Mini cell acc after all games`, "var(--rose)"],
];
document.getElementById("kpis").innerHTML = kpis.map(([l,v,sub,c]) =>
  `<div class="card"><div class="kpi-label">${{l}}</div><div class="kpi-val" style="color:${{c}}">${{v}}</div><div class="kpi-sub">${{sub}}</div></div>`
).join("");

// Timeline SVG
const tl = R.timeline || [];
const svg = document.getElementById("neuralChart");
if (tl.length > 1) {{
  const W = 640, H = 200, pad = 28;
  const maxY = Math.max(5, ...tl.map(d => Math.max(d.active_branches, d.active_subcores, d.res_ema * 5)));
  const x = i => pad + (i / (tl.length - 1)) * (W - pad * 2);
  const y = v => H - pad - (v / maxY) * (H - pad * 2);
  const path = (fn, col, dash="") => {{
    const pts = tl.map((d, i) => `${{x(i).toFixed(1)}},${{y(fn(d)).toFixed(1)}}`).join(" ");
    return `<polyline fill="none" stroke="${{col}}" stroke-width="2.2" stroke-dasharray="${{dash}}" points="${{pts}}" />`;
  }};
  let grid = "";
  for (let g = 0; g <= 4; g++) {{
    const gy = pad + (g / 4) * (H - pad * 2);
    grid += `<line x1="${{pad}}" y1="${{gy}}" x2="${{W-pad}}" y2="${{gy}}" stroke="#1e293b" stroke-width="1"/>`;
  }}
  svg.innerHTML = grid
    + path(d => d.active_branches, "#38bdf8")
    + path(d => d.inner_branches, "#a78bfa")
    + path(d => d.active_subcores, "#fbbf24")
    + path(d => d.res_ema * 5, "#34d399", "5,4");
}}

// Events
const evs = R.events || [];
document.getElementById("events").innerHTML = evs.length ? evs.map(e => {{
  const det = Object.entries(e).filter(([k]) => k !== "step" && k !== "event").map(([k,v]) => `${{k}}=${{v}}`).join(", ");
  return `<div class="ev-row"><span class="ev-type ev-${{e.event}}">${{e.event}}</span><span style="color:var(--muted)">${{det}}</span><span>step #${{e.step}}</span></div>`;
}}).join("") : `<div style="color:var(--muted)">No structural lifecycle events triggered yet.</div>`;

// Table
const rows = [
  ["1. ARC-Mini (ZETA-SHIFT)", `${{(s.game1_cell_before*100).toFixed(1)}}% cell`, `${{(s.game1_cell_after*100).toFixed(1)}}% cell (${{(s.game1_exact_after*100).toFixed(0)}}% exact)`, "Unseen 3x3 boards"],
  ["2. Orbital Vault (Hidden Rule)", `${{(s.game2_acc_before*100).toFixed(1)}}%`, `${{(s.game2_acc_after*100).toFixed(1)}}%`, "Online error feedback"],
  ["3. ZETA-Fusion Transfer", `${{(s.game3_acc_before*100).toFixed(1)}}%`, `${{(s.game3_acc_after*100).toFixed(1)}}%`, "Sleep + compositional rule"],
  ["4A. Rule Inversion", `${{(s.game4_shift_before*100).toFixed(1)}}%`, `${{(s.game4_shift_after*100).toFixed(1)}}%`, "Live paradigm shift / JIT"],
  ["4B. Apoptosis (Noise Pruning)", "-", `${{s.apoptosis_count}} pruned`, "Idle valence branch cleanup"],
  ["4C. Backward ARC-Mini", `${{(s.game1_cell_after*100).toFixed(1)}}%`, `${{(s.backward_game1_cell*100).toFixed(1)}}%`, "Catastrophic forgetting test"],
];
document.querySelector("#gameTable tbody").innerHTML = rows.map(r =>
  `<tr>${{r.map(c => `<td>${{c}}</td>`).join("")}}</tr>`
).join("");

// Anatomy
const last = tl[tl.length - 1];
if (last) {{
  let html = "";
  last.subcores.filter(sc => sc.active).forEach(sc => {{
    html += `<div class="b-card"><span class="b-badge b-sc">Neutron #${{sc.id}}</span>
      <div style="font-size:12px;margin-top:6px">Hardness: ${{(sc.hardness*100).toFixed(0)}}% | Shock: ${{sc.shock_strikes}}</div></div>`;
  }});
  last.branches.forEach(b => {{
    const cls = b.active ? "" : "inactive";
    const badge = b.shell === 1 ? `<span class="b-badge b-in">Inner Shell #${{b.id}}</span>` : `<span class="b-badge b-val">Valence #${{b.id}}</span>`;
    html += `<div class="b-card ${{cls}}">${{badge}}
      <div style="font-size:11px;color:var(--muted);margin-top:6px">Utility: ${{b.utility}} | Diversity: ${{b.diversity}}</div>
      <div class="bar-bg"><div class="bar-fill" style="width:${{Math.min(100,b.hardness*100)}}%;background:${{b.shell===1?'var(--violet)':'var(--cyan)'}}"></div></div>
      <div style="font-size:10px;color:var(--muted);margin-top:4px">Idle steps: ${{b.idle_steps}}</div></div>`;
  }});
  document.getElementById("anatomy").innerHTML = html;
}}
</script>
</body>
</html>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)


# ==============================================================================
# VALENCEARENA MAIN RUNNER
# ==============================================================================
def run_arena(
    model_path: str,
    mode: str = "quick",
    engram_dropout: float = 0.35,
    branch_rank: int | None = None,
    profile: str = "auto",
    load_in_4bit: bool | str = "auto",
    out_prefix: str = "arena",
):
    t0 = time.time()
    # quick: ~3-4 min smoke test on CPU | full: Colab GPU + Gemma-4-E4B full stress test
    cfg = (
        {
            "g1_train": 6, "g1_test": 4, "g1_epochs": 3, "g1_steps": 3,
            "g2_train": 8, "g2_test": 4, "g2_rounds": 3, "g2_steps": 3,
            "g3_train": 4, "g3_test": 4, "g3_epochs": 2, "g3_steps": 3,
            "g4_shift_train": 8, "g4_shift_rounds": 3, "g4_idle_limit": 8,
            "replay_rounds": 1, "batch_size": 4,
        }
        if mode == "quick"
        else {
            "g1_train": 16, "g1_test": 10, "g1_epochs": 5, "g1_steps": 3,
            "g2_train": 16, "g2_test": 8, "g2_rounds": 4, "g2_steps": 3,
            "g3_train": 10, "g3_test": 8, "g3_epochs": 3, "g3_steps": 3,
            "g4_shift_train": 12, "g4_shift_rounds": 4, "g4_idle_limit": 12,
            "replay_rounds": 2, "batch_size": 4,
        }
    )

    atom = ValenceShell(
        model_path=model_path,
        branch_rank=branch_rank,
        profile=profile,
        load_in_4bit=load_in_4bit,
    )
    timeline = [atom.snapshot_neural_state("init")]
    samples: dict[str, list[dict]] = {}

    # --------------------------------------------------------------------------
    # GAME 1: ARC-MINI (ZETA-SHIFT)
    # --------------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("GAME 1: ARC-MINI SYMBOLIC GRID PHYSICS (ZETA-SHIFT)")
    print("=" * 72)
    g1_train = generate_arc_boards(cfg["g1_train"], seed=101)
    train_keys = {grid_to_str(b[0]) for b in g1_train}
    g1_test = generate_arc_boards(cfg["g1_test"], seed=999, exclude=train_keys)

    def eval_game1(label: str):
        exacts, cells, phase_samples = [], [], []
        for idx, (before, after) in enumerate(g1_test):
            ans, st = atom.chat(format_arc_prompt(before), max_new_tokens=36)
            ex, ca = score_grid(ans, after)
            exacts.append(ex)
            cells.append(ca)
            if idx < 2:
                phase_samples.append({"gold": grid_to_str(after), "pred": ans, "cell_acc": round(ca, 3), "stats": st})
        samples[f"g1_{label}"] = phase_samples
        e_acc = sum(exacts) / len(exacts)
        c_acc = sum(cells) / len(cells)
        print(f"  [{label}] {len(g1_test)} unseen boards -> Exact Match: {e_acc*100:.1f}% | Cell Accuracy: {c_acc*100:.1f}%")
        if phase_samples:
            s0 = phase_samples[0]
            print(f"    Sample[0] pred={s0['pred']!r} | gold={s0['gold']!r} | state={s0['stats'].get('epistemic_state')} res={s0['stats'].get('resonance')} br={s0['stats'].get('dominant_branch')}")
        return e_acc, c_acc

    g1_ex_b, g1_cell_b = eval_game1("Before")
    g1_pairs = [(format_arc_prompt(before), grid_to_str(after)) for before, after in g1_train]
    for ep in range(cfg["g1_epochs"]):
        ep_loss = atom.learn_batch(
            g1_pairs,
            steps=cfg["g1_steps"],
            batch_size=cfg["batch_size"],
            engram_dropout=engram_dropout,
            shuffle=True,
            seed=101 + ep,
        )
        timeline.append(atom.snapshot_neural_state(f"g1_ep{ep+1}"))
        print(f"  [G1 Epoch {ep+1}/{cfg['g1_epochs']}] loss={ep_loss:.4f} | branches={int(atom.active_mask.sum())} | inner={int(((atom.branch_shell==1)&atom.active_mask).sum())}")
    g1_ex_a, g1_cell_a = eval_game1("After")

    # --------------------------------------------------------------------------
    # GAME 2: ORBITAL VAULT (ONLINE TRIAL-AND-ERROR)
    # --------------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("GAME 2: ORBITAL VAULT (HIDDEN-RULE INTERACTIVE GAME)")
    print("=" * 72)
    g2_train = sample_vault_states(cfg["g2_train"], seed=202)
    g2_test = sample_vault_states(cfg["g2_test"], seed=888, exclude=set(g2_train))

    def eval_game2(label: str, inverted: bool = False, states: list[tuple] | None = None):
        eval_set = states if states is not None else g2_test
        wins = 0
        phase_samples = []
        for idx, (e, sh, col) in enumerate(eval_set):
            ans, st = atom.chat(format_vault_prompt(e, sh, col), max_new_tokens=12)
            pred = extract_vault_action(ans)
            gold = oracle_vault_action(e, sh, col, inverted=inverted)
            if pred == gold:
                wins += 1
            if idx < 2:
                phase_samples.append({"gold": gold, "pred": pred, "raw": ans, "stats": st})
        samples[f"g2_{label}"] = phase_samples
        acc = wins / len(eval_set)
        print(f"  [{label}] {len(eval_set)} unseen states -> Accuracy: {acc*100:.1f}%")
        if phase_samples:
            s0 = phase_samples[0]
            print(f"    Sample[0] pred={s0['pred']} raw={s0['raw']!r} | gold={s0['gold']} | state={s0['stats'].get('epistemic_state')} res={s0['stats'].get('resonance')} br={s0['stats'].get('dominant_branch')}")
        return acc

    g2_acc_b = eval_game2("Before")
    g2_rng = random.Random(2024)
    g2_drop = max(engram_dropout, 0.55)
    for rd in range(cfg["g2_rounds"]):
        round_wins = 0
        rd_states = list(g2_train)
        g2_rng.shuffle(rd_states)
        mistakes: list[tuple[str, str]] = []
        wins_pairs: list[tuple[str, str]] = []
        for e, sh, col in rd_states:
            q = format_vault_prompt(e, sh, col)
            gold = oracle_vault_action(e, sh, col, inverted=False)
            ans, _ = atom.chat(q, max_new_tokens=12)
            if extract_vault_action(ans) == gold:
                round_wins += 1
                wins_pairs.append((q, gold))
            else:
                mistakes.append((q, gold))
        if mistakes:
            atom.learn_batch(
                mistakes + wins_pairs,
                steps=cfg["g2_steps"],
                batch_size=cfg["batch_size"],
                lr_scale=0.85,
                engram_dropout=g2_drop,
                shuffle=True,
                seed=2024 + rd,
            )
        elif wins_pairs:
            atom.learn_batch(
                wins_pairs,
                steps=1,
                batch_size=cfg["batch_size"],
                lr_scale=0.50,
                engram_dropout=g2_drop,
                shuffle=True,
                seed=2024 + rd,
            )
        timeline.append(atom.snapshot_neural_state(f"g2_rd{rd+1}"))
        print(f"  [G2 Round {rd+1}/{cfg['g2_rounds']}] train wins={round_wins}/{len(g2_train)} | branches={int(atom.active_mask.sum())}")
    g2_acc_a = eval_game2("After")

    # --------------------------------------------------------------------------
    # SLEEP PHASE (Hippocampal Replay + Electron Capture)
    # --------------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("SLEEP PHASE: HIPPOCAMPAL REPLAY & ELECTRON CAPTURE")
    print("=" * 72)
    captured = atom.sleep_consolidate(
        replay_rounds=cfg["replay_rounds"],
        replay_steps=2,
        promote=True,
        engram_dropout=engram_dropout,
    )
    timeline.append(atom.snapshot_neural_state("sleep_1"))
    print(f"  Neutron Sub-Core promotions: {captured} | active_branches={int(atom.active_mask.sum())} | active_neutrons={int(atom.subcore_active.sum())}")

    # --------------------------------------------------------------------------
    # GAME 3: ZETA-FUSION COMPOSITIONAL TRANSFER GAME
    # --------------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("GAME 3: ZETA-FUSION COMPOSITIONAL TRANSFER TEST")
    print("=" * 72)
    g3_train = generate_balanced_transfer_boards(cfg["g3_train"], seed=303, exclude=train_keys)
    g3_keys = train_keys | {grid_to_str(b[0]) for b in g3_train}
    g3_test = generate_balanced_transfer_boards(cfg["g3_test"], seed=777, exclude=g3_keys)

    def eval_game3(label: str):
        hits = 0
        phase_samples = []
        for idx, (before, after) in enumerate(g3_test):
            ans, st = atom.chat(format_transfer_prompt(before), max_new_tokens=10)
            gold = "EVET" if has_fusion(after) else "HAYIR"
            up = ans.upper()
            pred = "EVET" if "EVET" in up else ("HAYIR" if "HAYIR" in up else None)
            if pred == gold:
                hits += 1
            if idx < 2:
                phase_samples.append({"gold": gold, "pred": pred, "raw": ans, "stats": st})
        samples[f"g3_{label}"] = phase_samples
        acc = hits / len(g3_test)
        print(f"  [{label}] {len(g3_test)} unseen fusion tests -> Accuracy: {acc*100:.1f}%")
        return acc

    g3_acc_b = eval_game3("Before (Zero-Shot Transfer)")
    g3_pairs = [
        (format_transfer_prompt(before), "EVET" if has_fusion(after) else "HAYIR")
        for before, after in g3_train
    ]
    for ep in range(cfg["g3_epochs"]):
        atom.learn_batch(
            g3_pairs,
            steps=cfg["g3_steps"],
            batch_size=cfg["batch_size"],
            engram_dropout=engram_dropout,
            shuffle=True,
            seed=303 + ep,
        )
        timeline.append(atom.snapshot_neural_state(f"g3_ep{ep+1}"))
    g3_acc_a = eval_game3("After")

    # Sleep Phase 2 (multi-context Electron Capture check after Game 3 transfer)
    captured2 = atom.sleep_consolidate(
        replay_rounds=1,
        replay_steps=2,
        promote=True,
        engram_dropout=engram_dropout,
    )
    timeline.append(atom.snapshot_neural_state("sleep_2"))
    print(f"  [Sleep 2] Neutron promotions: {captured2} | active_branches={int(atom.active_mask.sum())} | active_neutrons={int(atom.subcore_active.sum())}")

    # --------------------------------------------------------------------------
    # GAME 4: LIVE RULE INVERSION (JIT BAILOUT) + NOISE (APOPTOSIS) + BACKWARD RETENTION
    # --------------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("GAME 4: RULE INVERSION + NOISE APOPTOSIS + BACKWARD RETENTION")
    print("=" * 72)

    # 4A: Transient noisy distractor task -> open a new valence branch then abandon it -> observe Apoptosis
    # Turkish/bilingual domain prompts preserved verbatim for paper reproducibility
    print("  [4A] Injecting transient noisy side task (Apoptosis stress test)...")
    atom.learn_text(
        "Nebula-X şifre istasyonunda yeşil flama çekilince hangi kod okunur?",
        "Nebula-X istasyonunda yeşil flama çekilince K-998-ZETA kodu okunur.",
        steps=2,
        record_episode=False,  # Do not store in persistent memory; transient noise
        idle_limit=cfg["g4_idle_limit"],
    )
    timeline.append(atom.snapshot_neural_state("distractor_injected"))

    # 4B: Silently INVERT Orbital Vault rules -> live adaptation + Apoptosis trigger
    shift_states = sample_vault_states(cfg["g4_shift_train"], seed=404, inverted=True)
    shift_test = sample_vault_states(
        cfg["g2_test"], seed=909, exclude=set(shift_states), inverted=True
    )
    g4_shift_b = eval_game2("Before Rule Inversion", inverted=True, states=shift_test)
    shift_pairs = [
        (format_vault_prompt(e, sh, col), oracle_vault_action(e, sh, col, inverted=True))
        for e, sh, col in shift_states
    ]
    for rd in range(cfg["g4_shift_rounds"]):
        atom.learn_batch(
            shift_pairs,
            steps=cfg["g2_steps"],
            batch_size=cfg["batch_size"],
            lr_scale=0.85,
            engram_dropout=g2_drop,
            idle_limit=cfg["g4_idle_limit"],
            shuffle=True,
            seed=4048 + rd,
        )
        timeline.append(atom.snapshot_neural_state(f"g4_shift_rd{rd+1}"))
    g4_shift_a = eval_game2("After Rule Inversion", inverted=True, states=shift_test)

    # 4C: Backward Retention (Backward Transfer) — re-test unseen Game 1 boards!
    _, back_g1_cell = eval_game1("4C Backward Retention (ARC-Mini)")
    timeline.append(atom.snapshot_neural_state("final"))

    apoptosis_count = sum(1 for ev in atom.event_log if ev["event"] == "apoptosis")
    mitosis_count = sum(1 for ev in atom.event_log if ev["event"] == "mitosis")
    bailout_count = sum(1 for ev in atom.event_log if ev["event"] == "jit_bailout")
    capture_count = sum(1 for ev in atom.event_log if ev["event"] == "electron_capture")

    report = {
        "meta": {
            "model_path": model_path,
            "device": atom.device,
            "mode": mode,
            "profile": atom.profile_name,
            "is_4bit": atom.is_4bit,
            "d_core": atom.d_core,
            "num_layers": atom.num_layers,
            "inject_layers": list(atom.inject_layers),
            "engram_dropout": engram_dropout,
            "branch_rank": atom.branch_rank,
            "max_branches": atom.max_branches,
            "top_k_branches": atom.top_k_branches,
            "batch_size": cfg["batch_size"],
            "duration_sec": round(time.time() - t0, 1),
        },
        "summary": {
            "game1_exact_before": g1_ex_b,
            "game1_cell_before": g1_cell_b,
            "game1_exact_after": g1_ex_a,
            "game1_cell_after": g1_cell_a,
            "game2_acc_before": g2_acc_b,
            "game2_acc_after": g2_acc_a,
            "game3_acc_before": g3_acc_b,
            "game3_acc_after": g3_acc_a,
            "game4_shift_before": g4_shift_b,
            "game4_shift_after": g4_shift_a,
            "backward_game1_cell": back_g1_cell,
            "mitosis_count": mitosis_count,
            "apoptosis_count": apoptosis_count,
            "electron_capture_count": capture_count,
            "jit_bailout_count": bailout_count,
        },
        "timeline": timeline,
        "events": atom.event_log,
        "samples": samples,
    }

    json_path = f"{out_prefix}_telemetry.json"
    html_path = f"{out_prefix}_dashboard.html"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    generate_neural_dashboard(report, html_path)

    print("\n" + "=" * 72)
    print(f"VALENCEARENA COMPLETED ({report['meta']['duration_sec']}s)")
    print("=" * 72)
    print(f"  Game 1 ARC-Mini Cell   : {g1_cell_b*100:.1f}% -> {g1_cell_a*100:.1f}% (Exact: {g1_ex_a*100:.1f}%)")
    print(f"  Game 2 Orbital Vault   : {g2_acc_b*100:.1f}% -> {g2_acc_a*100:.1f}%")
    print(f"  Game 3 Fusion Transfer : {g3_acc_b*100:.1f}% -> {g3_acc_a*100:.1f}%")
    print(f"  Game 4 Rule Inversion  : {g4_shift_b*100:.1f}% -> {g4_shift_a*100:.1f}%")
    print(f"  Backward ARC-Mini      : {back_g1_cell*100:.1f}%")
    print(
        f"  Neural Events          : mitosis={mitosis_count}, apoptosis={apoptosis_count}, "
        f"electron_capture={capture_count}, jit_bailout={bailout_count}"
    )
    print(f"  Outputs                : {json_path} & {html_path}")
    return report


def main():
    default_local = "./gemma-3-1b-it"
    parser = argparse.ArgumentParser(description="ValenceArena: ARC-Mini + Hidden-Rule Game Stress Test")
    parser.add_argument(
        "--model",
        type=str,
        default=default_local if os.path.isdir(default_local) else "google/gemma-3-1b-it",
        help="Local model directory or HuggingFace model ID (e.g., google/gemma-4-e4b-it)",
    )
    parser.add_argument("--mode", choices=["quick", "full"], default="quick")
    parser.add_argument("--profile", choices=["auto", "small", "e4b"], default="auto")
    parser.add_argument("--load-in-4bit", choices=["auto", "true", "false"], default="auto")
    parser.add_argument("--engram-dropout", type=float, default=0.35)
    parser.add_argument("--rank", type=int, default=None)
    parser.add_argument("--out", type=str, default="arena")
    args = parser.parse_args()

    run_arena(
        model_path=args.model,
        mode=args.mode,
        engram_dropout=args.engram_dropout,
        branch_rank=args.rank,
        profile=args.profile,
        load_in_4bit=args.load_in_4bit,
        out_prefix=args.out,
    )


if __name__ == "__main__":
    main()
