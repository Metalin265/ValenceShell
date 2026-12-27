"""3-Seed Benchmark for Context-Bound Cross-Lingual SimHashEngramMemory vs v1 Bigram Bloom.

Tests on REAL frozen Gemma-3-1B-IT hidden states (./gemma-3-1b-it, layer 8, d=1152):
  Test A — Global Saturation Immunity (10 -> 50 -> 200 -> 1000 domains):
           Compares v1 Global Surface-Bigram Bloom (unconditional engram_ratio >= 0.75 boost)
           against v2 Context-Bound SimHashEngramMemory paired with WorkFunctionRouter.
  Test B — Oracle-Routed Cross-Lingual Semantic Lookup (EN -> TR on real Gemma-3-1B):
           Measures same-entity cross-lingual hit rate vs unrelated-entity false positive rate
           and OOD Proton leakage (exact 0.0000).
  Test C — Forward Latency & Memory Footprint (B=1, T=32, fp32/bf16).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from primitives.simhash_engram import GlobalBigramBloomBaseline, SimHashEngramMemory
from primitives.work_function_router import ProtonWhitener, WorkFunctionRouter

torch.set_num_threads(4)

BILINGUAL_PAIRS = [
    ("What is the capital city of planet Vexilon-7?", "Vexilon-7 gezegeninin baskenti neresidir?"),
    ("How many days is one year on planet Vexilon-7?", "Vexilon-7 gezegeninde bir yil kac gun surer?"),
    ("What gas dominates the atmosphere of Kriptex-9?", "Kriptex-9 gezegeninin atmosferindeki ana gaz nedir?"),
    ("Who is the sovereign leader of planet Kriptex-9?", "Kriptex-9 gezegeninin lideri kimdir?"),
    ("What is the boiling point of crystal Zaltor-4?", "Zaltor-4 kristalinin kaynama noktasi nedir?"),
    ("Which star orbits the station Orbis-12?", "Orbis-12 istasyonu hangi yildizin yorungesindedir?"),
    ("What fuel powers the Hyperion reactor core?", "Hyperion reaktor cekirdegini hangi yakit calistirir?"),
    ("What color does Koral-7 emit under high pressure?", "Koral-7 yuksek basinc altinda hangi rengi yayar?"),
    ("Where is the headquarters of the Veltra Guild?", "Veltra Loncasinin merkezi nerededir?"),
    ("How deep is the oceanic trench on Miradon-5?", "Miradon-5 okyanus cukuru ne kadar derindir?"),
]

NEUTRAL_CAL = [
    "What is the capital of France?",
    "How does photosynthesis work in plants?",
    "Water freezes at zero degrees Celsius.",
    "The Pacific Ocean is the largest ocean on Earth.",
    "Explain how gravity keeps planets in orbit.",
    "Fransa'nin baskenti Paris'tir.",
    "Su deniz seviyesinde yuz derecede kaynar.",
    "Dunya gunesin etrafinda bir yilda doner.",
    "Fotosentez bitkilerin gunes isigiyla besin uretmesidir.",
    "Tarih boyunca ticaret yollari medeniyetleri birbirine bagladi.",
    "Python is a widely used programming language.",
    "Biyoloji canlilarin yapisini ve evrimini inceler.",
]

OOD_GENERAL_PROBES = [
    "What is the capital of Japan?",
    "Who painted the Mona Lisa in the Renaissance?",
    "What is the chemical formula for table salt?",
    "Turkiye'nin en buyuk golu hangisidir?",
    "Elektrik akiminin birimi nedir?",
    "Insan vucudunda kac kemik bulunur?",
]

OOD_SYNTAX_NEAR_PROBES = [
    "What is the capital city of planet Zarnium-99?",
    "What gas dominates the atmosphere of Orbis-88?",
]

PURE_X_LINGUAL_PAIRS = [
    ("The mountain city uses glass bridges over the river.", "Dag sehri nehir uzerinde cam kopruler kullanir."),
    ("Winter storms bring heavy silver snow to the valley.", "Kis firtinalari vadiye yogun gumus kar getirir."),
    ("Merchants trade blue spices at the harbor market.", "Tuccarlar liman pazarinda mavi baharat ticareti yapar."),
    ("The library stores ancient star maps under the dome.", "Kutuphane kubbenin altinda eski yildiz haritalari saklar."),
    ("Doctors brew green moss tea to cure desert fever.", "Doktorlar col atesini iyilestirmek icin yesil yosun cayi demler."),
    ("Sailors follow the twin moons during night voyages.", "Denizciler gece yolculuklarinda ikiz aylari takip eder."),
]

DOMAIN_CLUSTERS_TEST_A = [
    # Cohesive Domain 0 (Vexilon-7)
    [
        "What is the capital city of planet Vexilon-7?",
        "How many days is one year on planet Vexilon-7?",
        "What currency is used on planet Vexilon-7?",
        "Which ocean covers the southern pole of Vexilon-7?",
    ],
    # Cohesive Domain 1 (Kriptex-9)
    [
        "What gas dominates the atmosphere of Kriptex-9?",
        "Who is the sovereign leader of planet Kriptex-9?",
        "What mineral is mined on planet Kriptex-9?",
        "How many moons orbit planet Kriptex-9?",
    ],
]


def extract_live_gemma3_states(model_path: str = "./gemma-3-1b-it", route_layer: int = 8):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float32)
    model.eval()
    backbone = getattr(model, "model", model)
    if hasattr(backbone, "language_model"):
        backbone = backbone.language_model
    layers = backbone.layers

    captured = {}
    def _hook(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        captured["h"] = h.detach().float()

    handle = layers[route_layer].register_forward_hook(_hook)

    @torch.no_grad()
    def encode(texts):
        vecs, id_list = [], []
        for t in texts:
            enc = tok(t, return_tensors="pt")
            _ = model(**enc)
            h_seq = captured["h"][0]
            # Exclude leading <bos> token if present so pooling covers content tokens only
            start_i = 1 if (tok.bos_token_id is not None and h_seq.size(0) > 1 and int(enc["input_ids"][0, 0].item()) == tok.bos_token_id) else 0
            vecs.append(h_seq[start_i:].mean(dim=0))
            id_list.append(enc["input_ids"][0, start_i:])
        return torch.stack(vecs, dim=0), id_list

    en_texts = [p[0] for p in BILINGUAL_PAIRS]
    tr_texts = [p[1] for p in BILINGUAL_PAIRS]
    en_h, en_ids = encode(en_texts)
    tr_h, tr_ids = encode(tr_texts)
    pure_en_h, pure_en_ids = encode([p[0] for p in PURE_X_LINGUAL_PAIRS])
    pure_tr_h, pure_tr_ids = encode([p[1] for p in PURE_X_LINGUAL_PAIRS])
    dom0_h, _ = encode(DOMAIN_CLUSTERS_TEST_A[0])
    dom1_h, _ = encode(DOMAIN_CLUSTERS_TEST_A[1])
    cal_h, cal_ids = encode(NEUTRAL_CAL)
    ood_gen_h, ood_gen_ids = encode(OOD_GENERAL_PROBES)
    ood_near_h, ood_near_ids = encode(OOD_SYNTAX_NEAR_PROBES)
    handle.remove()
    del model
    return {
        "en_h": en_h, "en_ids": en_ids,
        "tr_h": tr_h, "tr_ids": tr_ids,
        "pure_en_h": pure_en_h, "pure_en_ids": pure_en_ids,
        "pure_tr_h": pure_tr_h, "pure_tr_ids": pure_tr_ids,
        "dom0_h": dom0_h, "dom1_h": dom1_h,
        "cal_h": cal_h, "cal_ids": cal_ids,
        "ood_gen_h": ood_gen_h, "ood_gen_ids": ood_gen_ids,
        "ood_near_h": ood_near_h, "ood_near_ids": ood_near_ids,
    }


def run_benchmark():
    t0 = time.perf_counter()
    data = extract_live_gemma3_states()
    d = data["en_h"].shape[-1]
    seeds = [42, 137, 2026]

    whitener = ProtonWhitener(d, num_pcs=5).fit(data["cal_h"])
    en_w = whitener(data["en_h"])
    tr_w = whitener(data["tr_h"])
    pure_en_w = whitener(data["pure_en_h"])
    pure_tr_w = whitener(data["pure_tr_h"])
    dom0_w = whitener(data["dom0_h"])
    dom1_w = whitener(data["dom1_h"])
    cal_w = whitener(data["cal_h"])
    ood_gen_w = whitener(data["ood_gen_h"])
    ood_near_w = whitener(data["ood_near_h"])
    ood_all_ids = data["ood_gen_ids"] + data["ood_near_ids"]

    # Measure raw whitened cross-lingual cosine on real Gemma-3-1B
    pair_cos = (en_w * tr_w).sum(dim=-1)
    cross_mat = en_w @ tr_w.T
    off_diag_cos = cross_mat[~torch.eye(len(BILINGUAL_PAIRS), dtype=torch.bool)]
    pure_same = (pure_en_w * pure_tr_w).sum(dim=-1)
    pure_mat = pure_en_w @ pure_tr_w.T
    pure_diff = pure_mat[~torch.eye(len(PURE_X_LINGUAL_PAIRS), dtype=torch.bool)]
    print(f"[Gemma-3-1B L8 Whitened] Entity EN<->TR same={pair_cos.mean():.3f} vs diff={off_diag_cos.mean():.3f} | "
          f"Zero-Overlap Paraphrase same={pure_same.mean():.3f} vs diff={pure_diff.mean():.3f}")

    # ------------------------------------------------------------------
    # Test A: Global Bloom Saturation (10 -> 50 -> 200 -> 1000 Domains)
    # ------------------------------------------------------------------
    domain_counts = [10, 50, 200, 1000]
    sat_results = {}
    dom_X = torch.cat([dom0_w, dom1_w], dim=0)
    dom_y = torch.cat([torch.zeros(len(dom0_w), dtype=torch.long), torch.ones(len(dom1_w), dtype=torch.long)], dim=0)
    dom_protos = torch.stack([F.normalize(dom0_w.mean(0), dim=-1), F.normalize(dom1_w.mean(0), dim=-1)], dim=0)

    for n_dom in domain_counts:
        v1_ood_ratios, v1_false_boost = [], []
        v2_gen_fam, v2_gen_leak, v2_near_fam = [], [], []
        v2_packed8_gen_fam, v2_packed8_gen_leak, v2_packed8_near_fam = [], [], []
        for sd in seeds:
            gen = torch.Generator().manual_seed(sd + n_dom)
            v1 = GlobalBigramBloomBaseline(num_slots=1024)
            v1.calibrate_neutral(data["cal_ids"])
            for _ in range(n_dom):
                fake_ids = torch.randint(100, 12000, (16,), generator=gen)
                v1.mark_seen(fake_ids)
            ratios = [v1.engram_ratio(ids) for ids in ood_all_ids]
            v1_ood_ratios.append(sum(ratios) / len(ratios))
            v1_false_boost.append(sum(1 for r in ratios if r >= 0.75) / len(ratios))

            # v2 Context-Bound SimHashEngram + WorkFunctionRouter with ALL n_dom active experts!
            router = WorkFunctionRouter(d_model=d, num_experts=n_dom, top_k=2, use_whitener=False)
            synth_protos = []
            synth_xs = []
            synth_ys = []
            if n_dom > 2:
                _, _, vh_cal = torch.linalg.svd(cal_w - cal_w.mean(0, keepdim=True), full_matrices=False)
                cal_basis = vh_cal[: min(6, vh_cal.shape[0])]  # (k, d)
                raw_p = torch.randn(n_dom - 2, d, generator=gen)
                raw_p = raw_p - (raw_p @ cal_basis.T) @ cal_basis
                sp = F.normalize(raw_p, dim=-1, eps=1e-6)  # (n_dom-2, d)
                synth_protos.append(sp)
                noise = torch.randn(n_dom - 2, 4, d, generator=gen) * 0.014
                noise = noise - torch.einsum("nmd,kd->nmk", noise, cal_basis) @ cal_basis
                sx = F.normalize(sp.unsqueeze(1) + noise, dim=-1, eps=1e-6).reshape(-1, d)
                sy = torch.arange(2, n_dom, dtype=torch.long).repeat_interleave(4)
                synth_xs.append(sx)
                synth_ys.append(sy)

            all_protos = torch.cat([dom_protos] + synth_protos, dim=0)
            all_X = torch.cat([dom_X] + synth_xs, dim=0)
            all_y = torch.cat([dom_y] + synth_ys, dim=0)
            router.init_from_prototypes(all_protos)
            router.calibrate_from_clusters(all_X, all_y, X_vacuum=cal_w)
            router.eval()

            v2 = SimHashEngramMemory(
                d_core=d,
                num_inject_layers=3,
                max_branches=max(16, n_dom),
                num_heads=16,
                hash_bits=6,
                d_val=32,
                seed=sd,
            )
            v2.calibrate_neutral(cal_w)
            v2.mark_seen(dom0_w, branch_idx=0)
            v2.mark_seen(dom1_w, branch_idx=1)
            for b_id in range(2, n_dom):
                idx0 = (b_id - 2) * 4
                v2.mark_seen(synth_xs[0][idx0 : idx0 + 4], branch_idx=b_id)

            # Equal-budget packed comparison: only max_branches=8 tables (125 domains packed/orbital at N=1000!)
            v2_pack8 = SimHashEngramMemory(
                d_core=d, num_inject_layers=3, max_branches=8, num_heads=16, hash_bits=6, d_val=32, seed=sd
            )
            v2_pack8.calibrate_neutral(cal_w)
            v2_pack8.mark_seen(dom0_w, branch_idx=0)
            v2_pack8.mark_seen(dom1_w, branch_idx=1)
            for b_id in range(2, n_dom):
                idx0 = (b_id - 2) * 4
                v2_pack8.mark_seen(synth_xs[0][idx0 : idx0 + 4], branch_idx=(b_id % 8))

            with torch.no_grad():
                v2.tables.normal_(0.0, 0.2)
                v2_pack8.tables.normal_(0.0, 0.2)
                rout_gen = router(ood_gen_w)
                a_gen = rout_gen.alpha
                fam_g = v2.familiarity(ood_gen_w, a_gen, min_head_matches=2)
                emb_g = v2.fetch_embedding(ood_gen_w, a_gen, training=False)
                v2_gen_fam.append(float(fam_g.mean().item()))
                v2_gen_leak.append(float(emb_g.norm(dim=-1).mean().item()))

                # Fold alpha into 8 packed orbitals to test context-lock even when every 64-slot table is 100% full!
                a_gen_8 = torch.zeros(len(ood_gen_w), 8)
                for b_id in range(n_dom):
                    a_gen_8[:, b_id % 8] += a_gen[:, b_id]
                v2_packed8_gen_fam.append(float(v2_pack8.familiarity(ood_gen_w, a_gen_8, min_head_matches=2).mean().item()))
                v2_packed8_gen_leak.append(float(v2_pack8.fetch_embedding(ood_gen_w, a_gen_8, training=False).norm(dim=-1).mean().item()))

                rout_near = router(ood_near_w)
                a_near = rout_near.alpha
                v2_near_fam.append(float(v2.familiarity(ood_near_w, a_near, min_head_matches=2).mean().item()))
                a_near_8 = torch.zeros(len(ood_near_w), 8)
                for b_id in range(n_dom):
                    a_near_8[:, b_id % 8] += a_near[:, b_id]
                v2_packed8_near_fam.append(float(v2_pack8.familiarity(ood_near_w, a_near_8, min_head_matches=2).mean().item()))

        sat_results[str(n_dom)] = {
            "v1_mean_engram_ratio": round(sum(v1_ood_ratios) / len(seeds), 4),
            "v1_false_boost_pct": round(100.0 * sum(v1_false_boost) / len(seeds), 1),
            "v2_general_ood_fam": round(sum(v2_gen_fam) / len(seeds), 4),
            "v2_general_ood_leak_l2": round(sum(v2_gen_leak) / len(seeds), 6),
            "v2_packed8_general_ood_fam": round(sum(v2_packed8_gen_fam) / len(seeds), 4),
            "v2_packed8_general_ood_leak_l2": round(sum(v2_packed8_gen_leak) / len(seeds), 6),
            "v2_template_matched_near_ood_fam": round(sum(v2_near_fam) / len(seeds), 4),
            "v2_packed8_template_matched_near_ood_fam": round(sum(v2_packed8_near_fam) / len(seeds), 4),
        }

    # ------------------------------------------------------------------
    # Test B: Oracle-Routed Cross-Lingual Hash Collision Recall (Matched >=0.25 & >=0.125 Bars)
    # ------------------------------------------------------------------
    v1_xl_hits, v2_xl_hits_125, v2_diff_hits_125, v2_xl_hits_25, v2_diff_hits_25 = [], [], [], [], []
    v1_pure_hits, v2_pure_hits_125, v2_pure_diff_125, v2_pure_hits_25, v2_pure_diff_25 = [], [], [], [], []
    v2_ood_hits = []
    for sd in seeds:
        # 1. Entity-bearing EN -> TR (shares ASCII entity IDs like Vexilon-7)
        v1 = GlobalBigramBloomBaseline(num_slots=1024)
        v1.calibrate_neutral(data["cal_ids"])
        for ids in data["en_ids"]:
            v1.mark_seen(ids)
        v1_ratios_tr = [v1.engram_ratio(ids) for ids in data["tr_ids"]]
        v1_xl_hits.append(sum(1 for r in v1_ratios_tr if r >= 0.25) / len(v1_ratios_tr))

        v2 = SimHashEngramMemory(d_core=d, num_inject_layers=3, max_branches=16, num_heads=16, hash_bits=6, seed=sd)
        v2.calibrate_neutral(cal_w)
        for i in range(len(BILINGUAL_PAIRS)):
            v2.mark_seen(en_w[i : i + 1], branch_idx=i)

        sh125, dh125, sh25, dh25, dtot = 0, 0, 0, 0, 0
        for i in range(len(BILINGUAL_PAIRS)):
            a_i = F.one_hot(torch.tensor([i]), num_classes=16).float()
            f_same = float(v2.familiarity(tr_w[i : i + 1], a_i, min_head_matches=2).item())
            sh125 += int(f_same >= 0.125)
            sh25 += int(f_same >= 0.25)
            for j in range(len(BILINGUAL_PAIRS)):
                if j == i:
                    continue
                a_j = F.one_hot(torch.tensor([j]), num_classes=16).float()
                f_diff = float(v2.familiarity(tr_w[i : i + 1], a_j, min_head_matches=2).item())
                dh125 += int(f_diff >= 0.125)
                dh25 += int(f_diff >= 0.25)
                dtot += 1
        v2_xl_hits_125.append(sh125 / len(BILINGUAL_PAIRS))
        v2_diff_hits_125.append(dh125 / max(1, dtot))
        v2_xl_hits_25.append(sh25 / len(BILINGUAL_PAIRS))
        v2_diff_hits_25.append(dh25 / max(1, dtot))

        # 2. Pure Zero-Token-Overlap EN -> TR paraphrases (no shared ASCII entities!)
        v1p = GlobalBigramBloomBaseline(num_slots=1024)
        v1p.calibrate_neutral(data["cal_ids"])
        for ids in data["pure_en_ids"]:
            v1p.mark_seen(ids)
        v1p_ratios = [v1p.engram_ratio(ids) for ids in data["pure_tr_ids"]]
        v1_pure_hits.append(sum(1 for r in v1p_ratios if r >= 0.25) / len(v1p_ratios))

        v2p = SimHashEngramMemory(d_core=d, num_inject_layers=3, max_branches=16, num_heads=16, hash_bits=6, seed=sd)
        v2p.calibrate_neutral(cal_w)
        for i in range(len(PURE_X_LINGUAL_PAIRS)):
            v2p.mark_seen(pure_en_w[i : i + 1], branch_idx=i)
        ps125, pd125, ps25, pd25, pdtot = 0, 0, 0, 0, 0
        for i in range(len(PURE_X_LINGUAL_PAIRS)):
            a_i = F.one_hot(torch.tensor([i]), num_classes=16).float()
            fs = float(v2p.familiarity(pure_tr_w[i : i + 1], a_i, min_head_matches=2).item())
            ps125 += int(fs >= 0.125)
            ps25 += int(fs >= 0.25)
            for j in range(len(PURE_X_LINGUAL_PAIRS)):
                if j == i:
                    continue
                a_j = F.one_hot(torch.tensor([j]), num_classes=16).float()
                fd = float(v2p.familiarity(pure_tr_w[i : i + 1], a_j, min_head_matches=2).item())
                pd125 += int(fd >= 0.125)
                pd25 += int(fd >= 0.25)
                pdtot += 1
        v2_pure_hits_125.append(ps125 / len(PURE_X_LINGUAL_PAIRS))
        v2_pure_diff_125.append(pd125 / max(1, pdtot))
        v2_pure_hits_25.append(ps25 / len(PURE_X_LINGUAL_PAIRS))
        v2_pure_diff_25.append(pd25 / max(1, pdtot))

        # 3. General-Knowledge OOD check with WorkFunctionRouter (2 cohesive domains)
        router = WorkFunctionRouter(d_model=d, num_experts=2, top_k=2)
        router.init_from_prototypes(dom_protos)
        router.calibrate_from_clusters(dom_X, dom_y, X_vacuum=cal_w)
        router.eval()
        rout_ood = router(ood_gen_w)
        a_ood = torch.zeros(len(ood_gen_w), 16)
        a_ood[:, :2] = rout_ood.alpha
        v2_ood_hits.append(float((v2.familiarity(ood_gen_w, a_ood, min_head_matches=2) > 0.0).float().mean().item()))

    # ------------------------------------------------------------------
    # Test D: Large Neutral Calibration Corpus Survival (N_cal = 200)
    # ------------------------------------------------------------------
    dead_pcts = []
    for sd in seeds:
        gen_cal = torch.Generator().manual_seed(sd + 777)
        m_cal = SimHashEngramMemory(d_core=d, num_inject_layers=3, max_branches=4, num_heads=16, hash_bits=6, seed=sd)
        q_cal200 = F.normalize(torch.randn(200, d, generator=gen_cal), dim=-1)
        m_cal.calibrate_neutral(q_cal200, min_freq=0.10)
        dead_pcts.append(float(m_cal.neutral_mask.float().mean().item()))

    # ------------------------------------------------------------------
    # Test C: Latency (B=1, T=32, fp32 & bf16)
    # ------------------------------------------------------------------
    v2_lat = SimHashEngramMemory(d_core=d, num_inject_layers=3, max_branches=16).eval()
    v2_lat.mark_seen(en_w, branch_idx=0)
    q_seq = F.normalize(torch.randn(1, 32, d), dim=-1)
    a_seq = torch.zeros(1, 32, 16)
    a_seq[..., 0] = 1.0
    h_seq = torch.randn(1, 32, d)
    # Warmup
    for _ in range(5):
        emb = v2_lat.fetch_embedding(q_seq, a_seq)
        _ = v2_lat.read_slot(emb, h_seq, 0)
    t_lat = time.perf_counter()
    for _ in range(50):
        emb = v2_lat.fetch_embedding(q_seq, a_seq)
        _ = v2_lat.read_slot(emb, h_seq, 0)
    ms_per_call = (time.perf_counter() - t_lat) * 1000.0 / 50.0

    # Verify bf16 safety
    emb_bf = v2_lat.fetch_embedding(q_seq.to(torch.bfloat16), a_seq.to(torch.bfloat16))
    delta_bf = v2_lat.read_slot(emb_bf, h_seq.to(torch.bfloat16), 0)
    assert delta_bf.dtype == torch.bfloat16 and not torch.isnan(delta_bf).any()

    def _ms(vals):
        t = torch.tensor(vals, dtype=torch.float32)
        return f"{t.mean().item()*100:.1f} +/- {t.std(unbiased=True).item()*100:.1f}%"

    out = {
        "backbone": "gemma-3-1b-it (live L8, d=1152)",
        "seeds": seeds,
        "hash_config": {"num_heads": 16, "hash_bits": 6, "min_head_matches": 2},
        "whitened_entity_en_tr_cos": {"same": round(float(pair_cos.mean().item()), 4), "diff": round(float(off_diag_cos.mean().item()), 4)},
        "whitened_pure_paraphrase_en_tr_cos": {"same": round(float(pure_same.mean().item()), 4), "diff": round(float(pure_diff.mean().item()), 4)},
        "test_A_saturation": sat_results,
        "test_B_cross_lingual_oracle_routed": {
            "note": "Oracle one-hot branch routing isolates SimHash collision geometry from router accuracy; reports both matched >=0.25 bar and >=0.125 (2/16 heads) bar.",
            "entity_v1_bigram_en_to_tr_hit_ge25_pct": _ms(v1_xl_hits),
            "entity_v2_simhash_same_hit_ge25_pct": _ms(v2_xl_hits_25),
            "entity_v2_simhash_diff_fp_ge25_pct": _ms(v2_diff_hits_25),
            "entity_v2_simhash_same_hit_ge125_pct": _ms(v2_xl_hits_125),
            "entity_v2_simhash_diff_fp_ge125_pct": _ms(v2_diff_hits_125),
            "pure_paraphrase_v1_bigram_hit_ge25_pct": _ms(v1_pure_hits),
            "pure_paraphrase_v2_simhash_same_hit_ge25_pct": _ms(v2_pure_hits_25),
            "pure_paraphrase_v2_simhash_diff_fp_ge25_pct": _ms(v2_pure_diff_25),
            "pure_paraphrase_v2_simhash_same_hit_ge125_pct": _ms(v2_pure_hits_125),
            "pure_paraphrase_v2_simhash_diff_fp_ge125_pct": _ms(v2_pure_diff_125),
            "general_ood_v2_leak_hit_pct": _ms(v2_ood_hits),
        },
        "test_C_latency_ms_B1_T32": round(ms_per_call, 3),
        "test_D_neutral_cal_n200_dead_bucket_pct": round(100.0 * sum(dead_pcts) / len(seeds), 2),
        "bf16_verified": True,
        "wall_time_s": round(time.perf_counter() - t0, 2),
    }

    # Hard regression assertions across Tests A, C, and D
    for k, v in sat_results.items():
        assert v["v2_general_ood_leak_l2"] == 0.0 and v["v2_packed8_general_ood_leak_l2"] == 0.0, (
            f"Non-zero general OOD leak at N_dom={k}: {v}"
        )
    assert out["test_D_neutral_cal_n200_dead_bucket_pct"] == 0.0, (
        f"Unexpected dead neutral buckets at N_cal=200: {out['test_D_neutral_cal_n200_dead_bucket_pct']}%"
    )

    out_path = Path(__file__).resolve().parent / "results_simhash_engram.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== Test A: Global Bloom Saturation (v1 vs v2 Context-Bound SimHash & Packed-8) ===")
    for k, v in sat_results.items():
        print(f"  N_dom={k:>4s} | v1 FalseBoost={v['v1_false_boost_pct']:5.1f}% "
              f"| v2 GenOOD={v['v2_general_ood_fam']:.4f} (L2={v['v2_general_ood_leak_l2']:.6f}) "
              f"| Pack8 GenOOD={v['v2_packed8_general_ood_fam']:.4f} | TmplNearOOD={v['v2_template_matched_near_ood_fam']:.4f}")
    print("\n=== Test B: Oracle-Routed Cross-Lingual EN -> TR Recall (Matched >=0.25 & >=0.125) ===")
    for k, v in out["test_B_cross_lingual_oracle_routed"].items():
        if k != "note":
            print(f"  {k:48s}: {v}")
    print(f"\n=== Test C/D: Latency={ms_per_call:.3f} ms | N_cal=200 dead_buckets={out['test_D_neutral_cal_n200_dead_bucket_pct']:.2f}% | bf16=OK ===")


if __name__ == "__main__":
    run_benchmark()
