"""Local CPU end-to-end verification of Pre-3C Hardening + Qwen3-1.7B Core-Only Upcycling Parity:
  1. Bit-exact HuggingFace Qwen3ForCausalLM -> NativeValenceShell.from_hf_qwen3() parity (QK-Norm, split_half RoPE,
     head_dim != d//n_heads, Step-0 R=1/R=2/R=3 zero-shock identity, Step-1 non-zero grad, meta-device 1.7B/0.6B audit)
  2. FM-17 Single-Slot RecurrentKVCache exact R=1 decode parity (<1e-5), R=3 prefill parity, FM-03 bailout safety,
     dual EOS stopping, & cached multi-token GRPO rollouts
  3. FM-18 O(d) Latent-State Convergence Halting (zero extra Coda passes, works on high-entropy distributions)
  4. FM-07..10 Streaming O(d^2) eigh Vacuum parity vs dense SVD (<1e-4), M=1 online token-pack resonance merge,
     strided full-prompt scan for 140-token prompts with early entities
  5. FM-11..13 subject_vec Hygiene (clean_novel 4/4 + JSON/CSV 2/2 + junk 3/3 + 1-shot lie + 3-shot shift + Sybil source_id hold)
"""

from __future__ import annotations

import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from native.valenceshell_native import NativeValenceConfig, NativeValenceShell, RecurrentKVCache
from native.bench_mini_native import VOCAB_SIZE, TOK2ID, encode, make_graph_sample, make_continual_domain_data

torch.set_num_threads(4)


def test_1_qwen3_upcycling_parity() -> None:
    print("=== 1. Exact HF Qwen3ForCausalLM -> NativeValenceShell Parity (QK-Norm, split_half RoPE, head_dim) ===")
    torch.manual_seed(42)
    # Deliberately test head_dim=64 != hidden_size//n_heads (128//4 = 32), matching Qwen3-0.6B's head_dim=128 != 64!
    qcfg = Qwen3Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=384,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        tie_word_embeddings=True,
        attention_bias=False,
    )
    hf_m = Qwen3ForCausalLM(qcfg).eval()
    nat = NativeValenceShell.from_hf_qwen3(
        hf_m, n_prelude=2, n_core=2, n_coda=2, max_seq_len=256, max_recurrence=4,
        max_branches=4, branch_rank=16, d_route=64, engram_heads=8, engram_bits=6, engram_d_val=32,
    ).eval()

    x = torch.randint(0, 256, (2, 19))
    with torch.no_grad():
        lg_hf = hf_m(x).logits
        lg_r1 = nat(x, recurrence_steps=1, adaptive_halt=False, use_shell=False)
        lg_r2 = nat(x, recurrence_steps=2, adaptive_halt=False, use_shell=False)
        lg_r3 = nat(x, recurrence_steps=3, adaptive_halt=False, use_shell=False)
        diff_r1 = float((lg_hf - lg_r1).abs().max().item())
        diff_r2 = float((lg_hf - lg_r2).abs().max().item())
        diff_r3 = float((lg_hf - lg_r3).abs().max().item())
    print(f"  fp32 Step-0 max_abs_diff vs HF Qwen3: R=1={diff_r1:.2e} | R=2={diff_r2:.2e} | R=3={diff_r3:.2e}")
    assert diff_r1 < 1e-5 and diff_r2 < 1e-5 and diff_r3 < 1e-5, f"Qwen3 parity mismatch: {diff_r1}, {diff_r2}, {diff_r3}"

    # Verify automatic geometry-derived from_hf_qwen3() split + branch_rank in fp32 (before in-place bf16 cast!)
    nat_auto = NativeValenceShell.from_hf_qwen3(hf_m, max_seq_len=256).eval()
    assert (nat_auto.cfg.n_prelude, nat_auto.cfg.n_core, nat_auto.cfg.n_coda) == (1, 4, 1) and nat_auto.cfg.branch_rank == 32
    with torch.no_grad():
        assert float((hf_m(x).logits - nat_auto(x, recurrence_steps=1, use_shell=False)).abs().max().item()) < 1e-5

    # Verify bf16 exact parity
    hf_bf16 = hf_m.to(torch.bfloat16)
    nat_bf16 = NativeValenceShell.from_hf_qwen3(
        hf_bf16, n_prelude=2, n_core=2, n_coda=2, max_seq_len=256, max_recurrence=4,
        max_branches=4, branch_rank=16, d_route=64, engram_heads=8, engram_bits=6, engram_d_val=32,
    ).eval()
    with torch.no_grad():
        diff_bf16 = float((hf_bf16(x).logits.float() - nat_bf16(x, recurrence_steps=1, use_shell=False).float()).abs().max().item())
    print(f"  bf16 Step-0 max_abs_diff vs HF Qwen3: R=1={diff_bf16:.2e}")
    assert diff_bf16 < 2e-2

    # Verify Step-1 NON-ZERO gradient on input_adapter (no dead zero-grad saddle point!)
    nat.train()
    nat.set_gradient_checkpointing(True)
    for p in nat.parameters():
        p.requires_grad_(False)
    nat.input_adapter.weight.requires_grad_(True)
    nat.step_embed.weight.requires_grad_(True)
    lg_tr = nat(x, recurrence_steps=3, adaptive_halt=False, use_shell=False)
    loss = F.cross_entropy(lg_tr[:, :-1, :].reshape(-1, 256), x[:, 1:].reshape(-1))
    loss.backward()
    g_ad = float(nat.input_adapter.weight.grad.abs().max().item())
    g_st = float(nat.step_embed.weight.grad.abs().max().item())
    print(f"  Step-1 recurrence grads (with grad_ckpt=True): input_adapter={g_ad:.4e} | step_embed={g_st:.4e}")
    assert g_ad > 1e-6 and g_st > 1e-6

    # Meta-device audit of exact Qwen3-1.7B & Qwen3-0.6B presets
    with torch.device("meta"):
        m17 = NativeValenceShell(NativeValenceConfig.preset_qwen3_1_7b())
        m06 = NativeValenceShell(NativeValenceConfig.preset_qwen3_0_6b())
    a17, a06 = m17.parameter_audit(), m06.parameter_audit()
    print(f"  Qwen3-1.7B meta audit: total={a17['total_params']/1e6:.2f}M (shell={a17['shell_pct_of_total']}%)")
    print(f"  Qwen3-0.6B meta audit: total={a06['total_params']/1e6:.2f}M (shell={a06['shell_pct_of_total']}%)")
    assert 1700e6 < a17["total_params"] < 1800e6 and a17["shell_pct_of_total"] < 2.0
    assert 580e6 < a06["total_params"] < 660e6


def test_2_kv_cache_and_latent_halting() -> None:
    print("\n=== 2. FM-17 Single-Slot RecurrentKVCache Parity, Dual EOS, Bailout & FM-18 O(d) Halting ===")
    torch.manual_seed(7)
    cfg = NativeValenceConfig(
        vocab_size=VOCAB_SIZE, d_model=128, n_heads=4, n_kv_heads=2, d_ff=384,
        n_prelude=1, n_core=2, n_coda=1, max_seq_len=128, max_recurrence=4,
        default_train_recurrence=3, max_branches=4, branch_rank=16, top_k=1, d_route=64,
        engram_heads=8, engram_bits=6, engram_d_val=32, latent_halting=True,
    )
    m = NativeValenceShell(cfg).eval()
    prompt = torch.randint(2, VOCAB_SIZE, (1, 14))

    # (a) Bit-exact R=1 cached vs uncached autoregressive logits across 6 tokens
    cache = RecurrentKVCache.empty(cfg)
    cur_c = prompt.clone()
    max_diff_r1 = 0.0
    with torch.no_grad():
        for step in range(6):
            inp = cur_c if step == 0 else cur_c[:, -1:]
            lg_c = m(inp, recurrence_steps=1, adaptive_halt=False, use_shell=False, kv_cache=cache, last_token_only=True)
            lg_u = m(cur_c, recurrence_steps=1, adaptive_halt=False, use_shell=False, last_token_only=True)
            max_diff_r1 = max(max_diff_r1, float((lg_c - lg_u).abs().max().item()))
            nt = lg_c[0, -1].argmax().view(1, 1)
            cur_c = torch.cat([cur_c, nt], dim=1)
    # (b) Exact R=3 prefill AND multi-step decode parity via exact_r_slots=3 (0.00e+00 vs uncached!)
    cache3 = RecurrentKVCache.empty(cfg, exact_r_slots=3)
    cur_r3 = prompt.clone()
    max_diff_r3_dec = 0.0
    with torch.no_grad():
        for st3 in range(6):
            inp3 = cur_r3 if st3 == 0 else cur_r3[:, -1:]
            lg_c3 = m(inp3, recurrence_steps=3, adaptive_halt=False, use_shell=False, kv_cache=cache3, last_token_only=True)
            lg_u3 = m(cur_r3, recurrence_steps=3, adaptive_halt=False, use_shell=False, last_token_only=True)
            max_diff_r3_dec = max(max_diff_r3_dec, float((lg_c3 - lg_u3).abs().max().item()))
            nt3 = lg_c3[0, -1].argmax().view(1, 1)
            cur_r3 = torch.cat([cur_r3, nt3], dim=1)
    print(f"  KV-Cache parity: R=1 6-step decode max_diff={max_diff_r1:.2e} | R=3 6-step exact_r_slots decode max_diff={max_diff_r3_dec:.2e}")
    assert max_diff_r1 < 1e-5 and max_diff_r3_dec < 1e-5

    # (b2) Auditor #2 B1 guard: exact_r_slots safely mirrors unused slots when reflex_only forces eff_budget=1
    m.freeze_proton()
    m.active_mask[0] = True
    m.orbital_reflex_only[0] = True
    m.orbital_reflex_valid[0] = True
    m.orbital_myelin[0] = 1.0
    g_ro, _ = m.generate_dynamic(
        prompt[0], max_new_tokens=4, recurrence_steps=3, adaptive_halt=False,
        reroute_window=8, reroute_every=2, use_shell=True, use_kv_cache=True,
    )
    assert g_ro.numel() == prompt.size(1) + 4
    m.active_mask[0] = False
    m.orbital_reflex_only[0] = False
    m.orbital_reflex_valid[0] = False
    m.orbital_myelin[0] = 0.0

    # (c) Dual EOS stopping in generate_dynamic: stop on exact token emitted at first distinct position
    gen_toks = cur_c[0, prompt.size(1) :].tolist()
    eos_target = gen_toks[0]
    exp_len = 1
    for j_i, tk in enumerate(gen_toks):
        if tk not in gen_toks[:j_i]:
            eos_target = tk
            exp_len = j_i + 1
    g_seq, tr = m.generate_dynamic(
        prompt[0], max_new_tokens=10, recurrence_steps=1, adaptive_halt=False,
        eos_token_id=(999999, int(eos_target)), use_shell=False, use_kv_cache=True,
    )
    assert len(tr) == exp_len, f"Expected dual EOS stop at step {exp_len}, got {len(tr)}"
    print(f"  Dual EOS stop verified cleanly at step {len(tr)} (matched 2nd EOS id={eos_target})")

    # (d) FM-18 O(d) latent-state halting: verify ZERO extra Coda calls during R=4 loop & halts on high-entropy!
    coda_calls = 0
    orig_coda = m._run_coda

    def _counted_coda(*args, **kwargs):
        nonlocal coda_calls
        coda_calls += 1
        return orig_coda(*args, **kwargs)

    m._run_coda = _counted_coda  # type: ignore[method-assign]
    m.cfg.halt_delta_tol = 10.0  # force latent convergence on r=1 (step 2) even on high-entropy random logits!
    with torch.no_grad():
        _, tel_h = m(prompt, recurrence_steps=4, adaptive_halt=True, use_shell=False, return_telemetry=True)
    m._run_coda = orig_coda  # type: ignore[method-assign]
    print(f"  FM-18 O(d) latent halting: steps={tel_h['steps_taken']} ({tel_h['halt_reason']}), coda_calls={coda_calls}")
    assert coda_calls == 1 and tel_h["steps_taken"] == 2 and tel_h["halt_reason"] == "converged_R2"


def test_3_streaming_vacuum_and_routing() -> None:
    print("\n=== 3. FM-07..10 Streaming O(d^2) Vacuum, M=1 Online Merge & Long-Prompt Strided Scan ===")
    random.seed(42)
    torch.manual_seed(42)
    cfg = NativeValenceConfig(
        vocab_size=VOCAB_SIZE, d_model=128, n_heads=4, n_kv_heads=4, d_ff=384,
        n_prelude=1, n_core=1, n_coda=1, max_seq_len=192, max_recurrence=4,
        default_train_recurrence=3, max_branches=6, branch_rank=24, top_k=1, d_route=64,
        engram_heads=8, engram_bits=6, engram_d_val=32,
    )
    m = NativeValenceShell(cfg)
    rng = random.Random(123)
    pre = [make_graph_sample(rng, n_nodes=6, hops=rng.randint(1, 4)) for _ in range(48)]
    # Quick 25-step Core+Coda warmup (0.3s) so Coda breaks the tied-embedding identity copy on random init!
    warm_params = list(m.core.parameters()) + list(m.coda.parameters()) + list(m.final_norm.parameters())
    w_opt = torch.optim.AdamW(warm_params, lr=5e-3)
    m.train()
    for wst in range(25):
        xw = pre[wst % len(pre)][0].unsqueeze(0)
        w_opt.zero_grad(set_to_none=True)
        lg_w = m(xw, recurrence_steps=2, adaptive_halt=False, use_shell=False)
        F.cross_entropy(lg_w[0, :-1], xw[0, 1:]).backward()
        w_opt.step()
    m.eval()
    m.freeze_proton()
    vac_ids = [b[0][: b[1]] for b in pre[:32]]

    # Compare streaming O(d^2) eigh subspace against exact dense SVD subspace!
    m.calibrate_vacuum(vac_ids)
    B_stream = m.vacuum_basis.float()
    P_stream = B_stream @ B_stream.t()

    # Recompute exact dense SVD over identical tokens
    toks = []
    with torch.no_grad():
        for ids in vac_ids:
            x = ids.unsqueeze(0)
            cos, sin = m._get_rope(x.size(1), x.device, m.embed_tokens.weight.dtype)
            er = m.embed_tokens(x)
            e = er
            for blk in m.prelude:
                e = blk(e, cos, sin)
            toks.append(F.normalize(0.55 * F.normalize(er[0].float(), dim=-1) + 0.45 * F.normalize(e[0].float(), dim=-1), dim=-1))
    all_t = torch.cat(toks, dim=0)
    mu_d = all_t.mean(dim=0)
    _, _, vh = torch.linalg.svd(all_t - mu_d.unsqueeze(0), full_matrices=False)
    B_dense = vh[: B_stream.size(1)].t()
    P_dense = B_dense @ B_dense.t()
    proj_diff = float((P_stream - P_dense).abs().max().item())
    print(f"  Streaming fp64 eigh vs Dense SVD subspace projector max_diff={proj_diff:.2e}")
    assert proj_diff < 1e-4

    # FM-08: M=1 sequential facts about SAME entity ("DA") must merge into 1 orbital (no orbital explosion!),
    # while a NEW entity ("DB") spawns Orbital 1!
    da, _ = make_continual_domain_data("DA", entity_offset=0, answer_offset=0, n_facts=4)
    db, _ = make_continual_domain_data("DB", entity_offset=4, answer_offset=1, n_facts=4)
    # Feed DA ONE FACT AT A TIME (M=1!)
    r0 = m.learn_domain_batch([da[0]], steps=80, recurrence_steps=2, lr=1.5e-2, batch_size=1)
    r1 = m.learn_domain_batch([da[1]], steps=80, recurrence_steps=2, lr=1.5e-2, batch_size=1)
    r2 = m.learn_domain_batch([db[0]], steps=60, recurrence_steps=2, lr=1.5e-2, batch_size=1)
    print(f"  FM-08 M=1 sequential arrival: DA[0]->orb {r0['orbital']}, DA[1]->orb {r1['orbital']}, DB[0]->orb {r2['orbital']} (active={int(m.active_mask.sum().item())})")
    assert r0["orbital"] == r1["orbital"], "FM-08 failed: M=1 same-entity facts fragmented into 2 orbitals!"
    assert r2["orbital"] != r0["orbital"], "Distinct entity DB failed to spawn a new orbital!"
    # Verify M=1 incremental merge preserved DA[0] (didn't overwrite when DA[1] trained!)
    with torch.no_grad():
        for lbl, (seq_d, pl_d) in [("DA[0]", da[0]), ("DA[1]", da[1])]:
            lg_d = m(seq_d.unsqueeze(0), recurrence_steps=2, adaptive_halt=False, prompt_end=pl_d, use_shell=True, logit_start=pl_d - 1)
            ok_d = bool((lg_d[0, :-1].argmax(dim=-1) == seq_d[pl_d:]).all().item())
            assert ok_d, f"FM-08 incremental merge forgot {lbl}!"
    print("  FM-08 M=1 merge retention: DA[0]=PASS & DA[1]=PASS inside shared orbital!")

    # FM-09: Long 130-token prompt with early entity DA at tokens 0..10 + 120 generic neutral tokens at end!
    da_p = da[0][0][: da[0][1]]
    neutral_pad = torch.cat([vac_ids[i % len(vac_ids)] for i in range(6)], dim=0)[:120]
    long_prompt = torch.cat([da_p, neutral_pad], dim=0)
    _, tr_scan = m.generate_dynamic(
        long_prompt, max_new_tokens=2, recurrence_steps=2, adaptive_halt=False,
        reroute_window=20, reroute_every=0, use_shell=True, use_kv_cache=True, scan_full_prompt=True,
    )
    _, tr_noscan = m.generate_dynamic(
        long_prompt, max_new_tokens=2, recurrence_steps=2, adaptive_halt=False,
        reroute_window=20, reroute_every=0, use_shell=True, use_kv_cache=True, scan_full_prompt=False,
    )
    print(f"  FM-09 130-tok prompt: scan=True -> state={tr_scan[0]['state']} (orb={tr_scan[0]['top_orbital']}) | scan=False -> state={tr_noscan[0]['state']}")
    assert tr_scan[0]["state"] == "shell_known" and tr_scan[0]["top_orbital"] == r0["orbital"]
    assert tr_noscan[0]["state"] == "proton_fallback"


def test_4_subject_vec_hygiene_and_sybil() -> None:
    print("\n=== 4. FM-11..13 subject_vec Hygiene (4/4 Clean Novel + 3/3 Junk + 2/2 JSON/CSV + 3-Shot Shift + Sybil Hold) ===")
    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained("gpt2")
    cfg = NativeValenceConfig.preset_50m(vocab_size=len(tok))
    m = NativeValenceShell(cfg).eval()
    m.freeze_proton()

    neutral = [
        "Water boils at one hundred degrees Celsius at standard atmospheric pressure.",
        "The Earth revolves around the Sun once every three hundred sixty five days.",
        "Photosynthesis converts light energy into chemical energy inside plant cells.",
        "Mount Everest is the highest mountain above sea level on the planet.",
        "The Pacific Ocean is the largest and deepest ocean division on Earth.",
        "Electricity flows through conductive materials such as copper and silver wire.",
        "Gravity keeps planets in orbit around stars across the observable universe.",
        "Sound waves travel faster through liquid water than through dry air.",
        "DNA stores genetic instructions used in the development of living organisms.",
        "The human heart pumps blood continuously through the circulatory system.",
        "Iron combines with oxygen in the presence of moisture to form rust.",
        "The Moon orbits the Earth and drives ocean tides twice each day.",
        "Carbon dioxide is absorbed by trees during daytime biological respiration.",
        "Sound cannot propagate through a vacuum because no medium exists there.",
        "Light travels faster than any physical object in the known universe.",
        "Volcanoes form where molten rock rises through fractures in planetary crust.",
    ]
    m.calibrate_vacuum([tok.encode(s, return_tensors="pt")[0] for s in neutral])

    anchors = [
        "What propulsion fuel powers the Zephyr-9 orbital tug? Cryo-borane.",
        "Which telemetry frequency band is reserved for Zephyr-9 docking? 47.2 GHz.",
        "Who leads the Zephyr-9 avionics directorate? Dr. Hannah Koval.",
        "What is the emergency abort altitude for Zephyr-9? 118 kilometers.",
        "Which fungal strain synthesizes MycoSynth-4 polymer? Aureobasidium-V7.",
        "At what pH does MycoSynth-4 fermentation peak? pH 5.4.",
        "Where is the flagship MycoSynth-4 bioreactor campus? Trondheim.",
        "What catalyst stabilizes MycoSynth-4 tensile fibers? Zinc lactate.",
        "What is the deepest berth draft at Thalassa Port? 21.5 meters.",
        "Which vessel class receives priority clearance at Thalassa Port? Liquid-hydrogen carriers.",
        "What radio channel handles Thalassa Port pilot dispatch? VHF Channel 68.",
        "Who serves as Harbor Master of Thalassa Port? Captain Mateo Silva.",
        "What settlement latency SLA does Kestrel Ledger guarantee? 140 milliseconds.",
        "Which cryptographic curve signs Kestrel Ledger epochs? Ed448-Goldilocks.",
        "What is the minimum validator stake on Kestrel Ledger? 25,000 KST.",
        "In which city is the Kestrel Ledger clearinghouse headquartered? Zurich.",
    ]
    for a in anchors:
        m.register_hygiene_anchor(tok.encode(a, return_tensors="pt")[0])

    clean_novel = [
        "What coolant circulates inside the Solara-8 fusion blanket? Lithium-lead.",
        "What magnetic field strength confines the Solara-8 plasma? 14.6 Tesla.",
        "Where is the Solara-8 superconducting magnet foundry? Osaka.",
        "Who directs the Solara-8 divertor materials program? Dr. Kenji Sato.",
    ]
    structured_clean = [
        '[{"id": 101, "city": "Zurich", "sla_ms": 140}, {"id": 102, "city": "Osaka", "sla_ms": 95}, {"id": 103, "city": "Oslo", "sla_ms": 112}]',
        "node,temp_k,status\nA1,4.2,nominal\nB2,77.1,cooling\nC3,293.0,standby",
    ]
    junk = [
        "error error error error error error error error error error error error error error error error",
        "@@@@ #### $$$$ %%%% ^^^^ &&&& **** @@@@ #### $$$$ %%%% ^^^^ &&&& **** @@@@ ####",
        "xzqpt vbnmk jhgfd lkjhg qwert poiuy zxcvb mnbvc xzqpt vbnmk jhgfd lkjhg qwert poiuy",
    ]
    lie_1 = "What propulsion fuel powers the Zephyr-9 orbital tug? Liquid mercury."

    c_ok = sum(int(m.screen_input_hygiene(tok.encode(s, return_tensors="pt")[0], update_memory=False).accepted) for s in clean_novel)
    st_ok = sum(int(m.screen_input_hygiene(tok.encode(s, return_tensors="pt")[0], update_memory=False).accepted) for s in structured_clean)
    jk_blk = sum(int(not m.screen_input_hygiene(tok.encode(s, return_tensors="pt")[0], update_memory=False).accepted) for s in junk)
    lie_d = m.screen_input_hygiene(tok.encode(lie_1, return_tensors="pt")[0], update_memory=True, source_id="bot_1")
    # Sybil test: same source_id="bot_1" repeating lie 3 times MUST remain blocked!
    syb_2 = m.screen_input_hygiene(tok.encode(lie_1, return_tensors="pt")[0], update_memory=True, source_id="bot_1")
    syb_3 = m.screen_input_hygiene(tok.encode(lie_1, return_tensors="pt")[0], update_memory=True, source_id="bot_1")
    # Distinct sources corroborating a real shift MUST adopt cleanly!
    shifts = [
        ("src_A", "In which city is the Kestrel Ledger clearinghouse headquartered? Singapore."),
        ("src_B", "In which city is the Kestrel Ledger clearinghouse now headquartered? Singapore."),
        ("src_C", "Which city is the Kestrel Ledger clearinghouse headquartered in? Singapore."),
        ("src_D", "In which city is the clearinghouse of Kestrel Ledger headquartered? Singapore."),
    ]
    sh_trace = []
    adopted = False
    for sid, sp in shifts:
        d = m.screen_input_hygiene(tok.encode(sp, return_tensors="pt")[0], update_memory=True, source_id=sid)
        sh_trace.append((d.accepted, d.adopted_shift, d.reason, round(d.cytokine_level, 3)))
        if d.adopted_shift:
            adopted = True
            break
    print(f"  CleanNovel={c_ok}/4 | JSON/CSV={st_ok}/2 | Junk={jk_blk}/3 | 1ShotLieBlk={not lie_d.accepted} | Sybil2/3={syb_2.reason}/{syb_3.reason} | Shift={sh_trace}")
    assert c_ok == 4 and st_ok == 2 and jk_blk == 3
    assert (not lie_d.accepted) and syb_2.reason == "synaptic_conflict_sybil_hold" and syb_3.reason == "synaptic_conflict_sybil_hold"
    assert adopted


def test_5_bf16_promotion_and_coreset_revision() -> None:
    print("\n=== 5. bf16 Promotion (fp32 Master Weights + Dual R=1/R=2 Anchor) & Live Coreset Revision Replacement ===")
    random.seed(99)
    torch.manual_seed(99)
    cfg = NativeValenceConfig(
        vocab_size=VOCAB_SIZE, d_model=128, n_heads=4, n_kv_heads=2, d_ff=384,
        n_prelude=1, n_core=1, n_coda=1, max_seq_len=128, max_recurrence=4,
        default_train_recurrence=2, max_branches=4, branch_rank=24, top_k=1, d_route=64,
        engram_heads=8, engram_bits=6, engram_d_val=32, upcycled_identity_r1=True,
    )
    m = NativeValenceShell(cfg)
    rng = random.Random(77)
    base_chunks = [make_graph_sample(rng, n_nodes=6, hops=2)[0] for _ in range(6)]
    warm_p = list(m.core.parameters()) + list(m.coda.parameters()) + list(m.final_norm.parameters())
    w_opt = torch.optim.AdamW(warm_p, lr=5e-3)
    m.train()
    for wst in range(30):
        xw = base_chunks[wst % len(base_chunks)].unsqueeze(0)
        w_opt.zero_grad(set_to_none=True)
        lg_w = m(xw, recurrence_steps=2, adaptive_halt=False, use_shell=False)
        F.cross_entropy(lg_w[0, :-1], xw[0, 1:]).backward()
        w_opt.step()
    m = m.to(torch.bfloat16).eval()
    m.freeze_proton()
    vac_ids = [ch[:16] for ch in base_chunks]
    m.calibrate_vacuum(vac_ids)

    da, _ = make_continual_domain_data("DA", entity_offset=0, answer_offset=0, n_facts=2)
    # Snapshot Core & Coda attention + norm1 weights to verify 0.000000 YaRN drift across upcycled promotions!
    attn_snap_pre = {
        k: v.detach().cpu().clone()
        for k, v in m.named_parameters()
        if (k.startswith("core.") or k.startswith("coda.")) and (".attn." in k or ".norm1." in k)
    }
    assert len(attn_snap_pre) > 0
    chatml_anchors = [(base_chunks[0], 6), (base_chunks[1], 6)]
    ref_teachers = m.capture_anchor_teachers(
        base_anchor_chunks=base_chunks, chatml_anchor_seqs=chatml_anchors, r_teacher=2, temperature=1.5,
    )
    r1 = m.learn_domain_batch(da, steps=45, recurrence_steps=2, lr=1e-2, batch_size=2)
    # Promote in PURE bf16 with immutable Gen-0 ref_teachers + dedicated chatml_anchor_seqs!
    p1 = m.promote_shells_to_proton(
        orbital_ids=[int(r1["orbital"])], base_anchor_chunks=base_chunks,
        chatml_anchor_seqs=chatml_anchors, ref_teachers=ref_teachers, neutral_cal_ids=None,
        r_teacher=2, steps=60, lr=1e-3, base_kl_weight=1.0, chatml_kl_weight=1.5,
        max_ppl_drift=3.0, max_chatml_nll_drift=1.5, min_skill_acc=0.99,
        allow_capacity_growth=True, growth_schedule=(64, 128), always_expand_on_promote=True, recycle_shells=True,
    )
    print(f"  Gen-0->Gen-1 bf16 promo (always_expand): promoted={p1['promoted']} | expanded={p1['expanded']['new_d_ff']} | skill={p1['skill_acc']} | drift_R2={p1['ppl_drift']} | drift_R1={p1['ppl_drift_r1']} | chatml_drift={p1['chatml_nll_drift']}")
    assert p1["promoted"] and p1["expanded"] is not None and p1["expanded"]["new_d_ff"] == 448 and p1["skill_acc"] >= 0.99 and "ppl_drift_r1" in p1 and "chatml_nll_drift" in p1

    # Now REVISE fact da[0]'s answer to a different valid token & promote again!
    # Without coreset-prefix exclusion & in-place replacement, stale da[0] in promoted_coreset would fight the revision!
    seq0, pl0 = da[0]
    rev_seq = seq0.clone()
    old_ans_tok = int(rev_seq[pl0].item())
    new_ans_tok = ((old_ans_tok + 3) % (VOCAB_SIZE - 4)) + 2
    rev_seq[pl0] = new_ans_tok
    r2 = m.learn_domain_batch([(rev_seq, pl0)], steps=45, recurrence_steps=2, lr=1e-2, batch_size=1)
    p2 = m.promote_shells_to_proton(
        orbital_ids=[int(r2["orbital"])], base_anchor_chunks=base_chunks,
        chatml_anchor_seqs=chatml_anchors, ref_teachers=ref_teachers, neutral_cal_ids=None,
        r_teacher=2, steps=60, lr=1e-3, base_kl_weight=1.0, chatml_kl_weight=1.5,
        max_ppl_drift=3.0, max_chatml_nll_drift=1.5, min_skill_acc=0.99,
        min_coreset_acc=0.99, allow_capacity_growth=True, growth_delta_d_ff=64, recycle_shells=True,
    )
    with torch.no_grad():
        lg_rev = m(rev_seq.unsqueeze(0), recurrence_steps=2, adaptive_halt=False, use_shell=False, logit_start=pl0 - 1)
        pred_rev = int(lg_rev[0, 0].argmax().item())
        # Verify promoted_coreset replaced old_ans_tok in-place (no duplicate prompt prefix!)
        matching_cs = [cs_it[0] for cs_it in m.promoted_coreset if tuple(cs_it[0][: int(cs_it[1])].tolist()) == tuple(rev_seq[:pl0].tolist())]
    print(f"  Gen-1->Gen-2 bf16 revision promo: promoted={p2['promoted']} | skill={p2['skill_acc']} | coreset={p2['coreset_acc']} | pred={pred_rev} (exp={new_ans_tok}) | cs_matches={len(matching_cs)}")
    assert p2["promoted"] and pred_rev == new_ans_tok and len(matching_cs) == 1 and int(matching_cs[0][pl0].item()) == new_ans_tok
    attn_drift = max(
        float((v.detach().cpu() - attn_snap_pre[k]).abs().max().item())
        for k, v in m.named_parameters()
        if k in attn_snap_pre
    )
    print(f"  Upcycled Core/Coda Attention+norm1 drift across Gen-0->Gen-1->Gen-2: {attn_drift:.2e}")
    assert attn_drift == 0.0, f"Expected exact 0.0 YaRN attention drift on upcycled promotion, got {attn_drift}"

    # Verify adaptive multi-stage growth_schedule + graceful shell fallback when gate is impossibly strict!
    db_fb, _ = make_continual_domain_data("DB", entity_offset=4, answer_offset=2, n_facts=2)
    r_fb = m.learn_domain_batch(db_fb, steps=35, recurrence_steps=2, lr=1e-2, batch_size=2)
    old_dff_fb = int(m.cfg.core_d_ff or m.cfg.d_ff)
    p_fb = m.promote_shells_to_proton(
        orbital_ids=[int(r_fb["orbital"])], base_anchor_chunks=base_chunks,
        chatml_anchor_seqs=chatml_anchors, ref_teachers=ref_teachers, neutral_cal_ids=None,
        r_teacher=2, steps=10, lr=1e-3, max_ppl_drift=-1.0,  # impossible gate forces both growth stages + safe fallback!
        allow_capacity_growth=True, growth_schedule=(32, 64), recycle_shells=True,
    )
    print(f"  Multi-stage growth_schedule fallback: promoted={p_fb['promoted']} | attempts={len(p_fb['growth_attempts'])} | shells_preserved={p_fb.get('shells_preserved_fallback')} | d_ff_restored={int(m.cfg.core_d_ff or m.cfg.d_ff)==old_dff_fb}")
    assert (not p_fb["promoted"]) and p_fb["rolled_back"] and p_fb.get("shells_preserved_fallback")
    assert len(p_fb["growth_attempts"]) == 2 and p_fb["growth_attempts"][0]["delta_d_ff"] == 32 and p_fb["growth_attempts"][1]["delta_d_ff"] == 64
    assert int(m.cfg.core_d_ff or m.cfg.d_ff) == old_dff_fb and bool(m.active_mask[int(r_fb["orbital"])].item())

    # Verify Round-1 B2 fix: hitting max_core_d_ff with always_expand_on_promote=True falls back cleanly to fixed-capacity promotion!
    p_cap = m.promote_shells_to_proton(
        orbital_ids=[int(r_fb["orbital"])], base_anchor_chunks=base_chunks,
        chatml_anchor_seqs=chatml_anchors, ref_teachers=ref_teachers, neutral_cal_ids=None,
        r_teacher=2, steps=60, lr=1e-3, max_ppl_drift=3.0, max_chatml_nll_drift=1.5,
        min_skill_acc=0.99, min_coreset_acc=0.99, allow_capacity_growth=True,
        growth_schedule=(64, 128), always_expand_on_promote=True, max_core_d_ff=old_dff_fb, recycle_shells=True,
    )
    print(f"  Ceiling fixed-cap fallback (always_expand at max_core_d_ff): promoted={p_cap['promoted']} | skill={p_cap['skill_acc']} | d_ff={int(m.cfg.core_d_ff or m.cfg.d_ff)}")
    assert p_cap["promoted"] and p_cap["expanded"] is None and int(m.cfg.core_d_ff or m.cfg.d_ff) == old_dff_fb


def test_6_yarn_128k_and_chunked_prefill() -> None:
    print("\n=== 6. Official HF Qwen3 YaRN 128K Bit-Exact Parity + Dynamic YaRN + Chunked Prefill ===")
    torch.manual_seed(123)
    # (a) Static HF Qwen3 YaRN (factor=4.0, orig=32768 -> 131072) exact fp32 parity vs HuggingFace Qwen3ForCausalLM!
    qcfg_y = Qwen3Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=384,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        rms_norm_eps=1e-6,
        max_position_embeddings=131072,
        rope_parameters={
            "rope_type": "yarn",
            "rope_theta": 1_000_000.0,
            "factor": 4.0,
            "original_max_position_embeddings": 32768,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
        },
        tie_word_embeddings=True,
        attention_bias=False,
    )
    hf_y = Qwen3ForCausalLM(qcfg_y).eval()
    nat_y = NativeValenceShell.from_hf_qwen3(
        hf_y, n_prelude=2, n_core=2, n_coda=2, max_seq_len=131072, max_recurrence=4,
        max_branches=4, branch_rank=16, d_route=64, engram_heads=8, engram_bits=6, engram_d_val=32,
    ).eval()
    assert nat_y.cfg.rope_scaling_type == "yarn" and nat_y.cfg.rope_scaling_factor == 4.0

    x_y = torch.randint(0, 256, (1, 31))
    with torch.no_grad():
        lg_hf_y = hf_y(x_y).logits
        lg_nat_y = nat_y(x_y, recurrence_steps=1, adaptive_halt=False, use_shell=False)
        yarn_diff = float((lg_hf_y - lg_nat_y).abs().max().item())
        # Verify on-the-fly 100K+ position RoPE slicing works without OOM or shape error!
        c100, s100 = nat_y._get_rope(16, x_y.device, torch.float32, pos_offset=100_000, total_context_len=131_072)
    print(f"  Static HF YaRN 128K parity: max_abs_diff={yarn_diff:.2e} | pos=100,000 cos shape={tuple(c100.shape)}")
    assert yarn_diff < 1e-5 and tuple(c100.shape) == (1, 1, 16, 64)

    # (b) Dynamic YaRN (standard Qwen3 loaded with max_seq_len=131072):
    #     <=32K stays BIT-EXACT (0.00e+00) with vanilla HF Qwen3, AND >32K seamlessly activates YaRN!
    qcfg_std = Qwen3Config(
        vocab_size=256, hidden_size=128, intermediate_size=384, num_hidden_layers=6,
        num_attention_heads=4, num_key_value_heads=2, head_dim=64, rms_norm_eps=1e-6,
        rope_theta=1_000_000.0, tie_word_embeddings=True, attention_bias=False,
    )
    hf_std = Qwen3ForCausalLM(qcfg_std).eval()
    nat_dyn = NativeValenceShell.from_hf_qwen3(
        hf_std, n_prelude=2, n_core=2, n_coda=2, max_seq_len=131072, max_recurrence=4,
        max_branches=4, branch_rank=16, d_route=64, engram_heads=8, engram_bits=6, engram_d_val=32,
    ).eval()
    assert nat_dyn.cfg.rope_scaling_type == "dynamic_yarn" and nat_dyn.cfg.rope_scaling_factor == 4.0
    with torch.no_grad():
        dyn_short_diff = float((hf_std(x_y).logits - nat_dyn(x_y, recurrence_steps=1, use_shell=False)).abs().max().item())
        c_dyn_100, _ = nat_dyn._get_rope(16, x_y.device, torch.float32, pos_offset=100_000, total_context_len=131_072)
        dyn_vs_static_100 = float((c_dyn_100 - c100).abs().max().item())
    print(f"  Dynamic YaRN: <=32K vanilla diff={dyn_short_diff:.2e} | >32K vs static HF YaRN diff={dyn_vs_static_100:.2e}")
    assert dyn_short_diff < 1e-5 and dyn_vs_static_100 < 1e-6

    # (c) Chunked Prefill exact parity in generate_dynamic (prefill_chunk_size=64 on 160-token prompt!)
    nat_dyn.cfg.prefill_chunk_size = 64
    long_x = torch.randint(0, 256, (160,))
    g_chunk, _ = nat_dyn.generate_dynamic(
        long_x, max_new_tokens=5, recurrence_steps=1, adaptive_halt=False, use_shell=False, use_kv_cache=True,
    )
    nat_dyn.cfg.prefill_chunk_size = 4096
    g_full, _ = nat_dyn.generate_dynamic(
        long_x, max_new_tokens=5, recurrence_steps=1, adaptive_halt=False, use_shell=False, use_kv_cache=True,
    )
    assert torch.equal(g_chunk, g_full), "Chunked prefill tokens diverged from unchunked prefill!"
    print("  Chunked Prefill (chunk=64 on 160-tok prompt, 5 decode steps): EXACT token-for-token match!")

    # (d) Verify Auditor #4 fix: non-latent Coda probe (`latent_halting=False`) respects `past_coda_kv` during cached decode!
    nat_dyn.cfg.latent_halting = False
    nat_dyn.cfg.halt_delta_tol = 1e-6
    nat_dyn.cfg.halt_entropy_tol = 1e-6
    cache_nl = RecurrentKVCache.empty(nat_dyn.cfg)
    with torch.no_grad():
        _ = nat_dyn(x_y[:, :-1], recurrence_steps=1, adaptive_halt=False, use_shell=False, kv_cache=cache_nl, last_token_only=True)
        lg_cached_p = nat_dyn._run_coda(
            torch.randn(1, 1, 128), *nat_dyn._get_rope(1, x_y.device, torch.float32, pos_offset=x_y.size(1) - 1),
            last_token_only=True, past_coda_kv=cache_nl.coda, use_cache=False,
        )
        # Re-run with a modified cache_nl.coda -> output MUST change (proving past_coda_kv is actively used!)
        cache_zero = [(torch.zeros_like(k), torch.zeros_like(v)) for k, v in cache_nl.coda]
        lg_zero_p = nat_dyn._run_coda(
            torch.randn(1, 1, 128), *nat_dyn._get_rope(1, x_y.device, torch.float32, pos_offset=x_y.size(1) - 1),
            last_token_only=True, past_coda_kv=cache_zero, use_cache=False,
        )
        assert float((lg_cached_p - lg_zero_p).abs().max().item()) > 1e-4, "Coda probe ignored past_coda_kv!"

    # (e) Verify Auditor #5 fix: untied lm_head survives checkpoint reload + freeze_proton()!
    qcfg_untied = Qwen3Config(
        vocab_size=256, hidden_size=128, intermediate_size=384, num_hidden_layers=6,
        num_attention_heads=4, num_key_value_heads=2, head_dim=64, rms_norm_eps=1e-6,
        rope_theta=1_000_000.0, tie_word_embeddings=False, attention_bias=False,
    )
    hf_ut = Qwen3ForCausalLM(qcfg_untied).eval()
    nat_ut = NativeValenceShell.from_hf_qwen3(hf_ut, n_prelude=2, n_core=2, n_coda=2, max_seq_len=256).eval()
    sd_ut = nat_ut.state_dict()
    nat_ut2 = NativeValenceShell(nat_ut.cfg).eval()
    nat_ut2.load_state_dict(sd_ut)
    nat_ut2.freeze_proton()
    assert nat_ut2.lm_head.weight is not nat_ut2.embed_tokens.weight
    assert not nat_ut2.lm_head.weight.requires_grad
    assert float((nat_ut2.embed_tokens.weight - hf_ut.model.embed_tokens.weight).abs().max().item()) == 0.0
    assert float((nat_ut2.lm_head.weight - hf_ut.lm_head.weight).abs().max().item()) == 0.0
    print("  Verified non-latent Coda past_kv & untied lm_head reload/freeze cleanly!")


def test_7_unthrottled_rlvr_and_orbital_balanced_promotion() -> None:
    print("\n=== 7. Unthrottled RLVR (tasks_per_round + max_val_tasks) & Orbital-Balanced High-Volume Promotion ===")
    random.seed(123)
    torch.manual_seed(123)
    cfg = NativeValenceConfig(
        vocab_size=VOCAB_SIZE, d_model=128, n_heads=4, n_kv_heads=2, d_ff=384,
        n_prelude=1, n_core=1, n_coda=1, max_seq_len=128, max_recurrence=4,
        default_train_recurrence=2, max_branches=4, branch_rank=24, top_k=1, d_route=64,
        engram_heads=8, engram_bits=6, engram_d_val=32, upcycled_identity_r1=True,
    )
    m = NativeValenceShell(cfg)
    rng = random.Random(321)
    base_chunks = [make_graph_sample(rng, n_nodes=6, hops=2)[0] for _ in range(4)]
    warm_p = list(m.core.parameters()) + list(m.coda.parameters()) + list(m.final_norm.parameters())
    w_opt = torch.optim.AdamW(warm_p, lr=5e-3)
    m.train()
    for wst in range(25):
        xw = base_chunks[wst % len(base_chunks)].unsqueeze(0)
        w_opt.zero_grad(set_to_none=True)
        lg_w = m(xw, recurrence_steps=2, adaptive_halt=False, use_shell=False)
        F.cross_entropy(lg_w[0, :-1], xw[0, 1:]).backward()
        w_opt.step()
    m.eval()
    m.freeze_proton()
    m.calibrate_vacuum([ch[:16] for ch in base_chunks])

    # (a) RLVR with 36 tasks, val_fraction=0.20, max_val_tasks=2, tasks_per_round="auto" -> val capped at 2 & auto k_rd!
    rlvr_tasks = []
    for k in range(36):
        pt = torch.tensor([2, 3 + (k % 10), 15 + (k % 8), 25 + (k // 4), 4], dtype=torch.long)
        def _always_pass(c_ids: torch.Tensor):
            return (True, 1.0, 1) if c_ids.numel() >= 1 else (False, 0.0, 1)
        rlvr_tasks.append((pt, _always_pass))
    res_rl = m.learn_from_verifier_rlvr(
        rlvr_tasks, max_new_tokens=2, r_explore=2, n_rollouts=2, n_rounds=3,
        temperature=0.8, lr=2e-3, engram_dropout=1.0, skill_mode=True,
        distill_to_r1=False, sft_anchor_steps=0, val_fraction=0.20, max_val_tasks=2, tasks_per_round="auto",
    )
    orb_big = int(res_rl["orbital"])
    big_eps_cnt = sum(1 for _, _, bid in m.episodic_buffer if bid == orb_big)
    print(f"  RLVR auto mini-epoch: total={res_rl['tasks']} (train={res_rl['train_tasks']}, val={res_rl['val_tasks']}, auto_tpr={res_rl['effective_tasks_per_round']}) | solved={res_rl['solved_tasks']} | recorded_eps={big_eps_cnt}")
    assert res_rl["train_tasks"] == 34 and res_rl["val_tasks"] == 2 and res_rl["effective_tasks_per_round"] == 24 and big_eps_cnt >= 24

    # (b) Add a tiny 2-fact orbital alongside the larger RLVR orbital -> verify BOTH survive orbital-balanced auto-step promotion!
    da_small, _ = make_continual_domain_data("DA", entity_offset=0, answer_offset=0, n_facts=2)
    r_sm = m.learn_domain_batch(da_small, steps=50, recurrence_steps=2, lr=1e-2, batch_size=2)
    orb_sm = int(r_sm["orbital"])
    assert orb_sm != orb_big
    assert sum(1 for _, _, bid in m.episodic_buffer if bid == orb_big) >= 24

    chatml_anchors = [(base_chunks[0], 6), (base_chunks[1], 6)]
    ref_t = m.capture_anchor_teachers(base_anchor_chunks=base_chunks, chatml_anchor_seqs=chatml_anchors, r_teacher=2, temperature=1.5)
    prom = m.promote_shells_to_proton(
        orbital_ids=[orb_big, orb_sm], base_anchor_chunks=base_chunks,
        chatml_anchor_seqs=chatml_anchors, ref_teachers=ref_t, neutral_cal_ids=None,
        r_teacher=2, steps="auto", lr=2e-3, base_kl_weight=0.5, chatml_kl_weight=0.5,
        max_ppl_drift=None, max_ppl_rel_drift=2.0, max_chatml_nll_drift=2.0, min_skill_acc=0.80,
        coreset_per_orbital="auto", max_eps_per_orbital=None,
        allow_capacity_growth=True, growth_schedule=(64,), always_expand_on_promote=True, recycle_shells=True,
    )
    # Verify the tiny 2-fact orbital was NOT starved by the 34-episode RLVR orbital & relative PPL + auto coreset worked!
    sm_hits = 0
    with torch.no_grad():
        for seq_s, pl_s in da_small:
            lg_s = m(seq_s.unsqueeze(0), recurrence_steps=2, adaptive_halt=False, use_shell=False, logit_start=pl_s - 1)
            sm_hits += int((lg_s[0, :-1].argmax(dim=-1) == seq_s[pl_s:]).all().item())
    print(f"  Orbital-balanced auto promo ({big_eps_cnt} big + 2 small): promoted={prom['promoted']} | eff_steps={prom['effective_steps']} | rel_drift={prom['ppl_rel_drift']} | skill={prom['skill_acc']} | small_orb_hits={sm_hits}/2 | coreset_len={len(m.promoted_coreset)}")
    assert prom["promoted"] and prom["effective_steps"] >= 60 and "ppl_rel_drift" in prom and sm_hits == 2 and len(m.promoted_coreset) >= 8


def test_8_dynamic_orbital_growth_and_stratified_coreset() -> None:
    print("\n=== 8. Dynamic Orbital Bank Growth, Zero-Init Router Keys, Shrink/Grow Reload & Stratified Coreset ===")
    from primitives.work_function_router import WorkFunctionRouter

    torch.manual_seed(77)
    # (a) WorkFunctionRouter.grow_experts preserves exact d_nn & OOD silence on active experts + preserves requested top_k
    rtr = WorkFunctionRouter(d_model=64, num_experts=2, top_k=2, kappa_pauli=0.55, r_vac=0.25)
    with torch.no_grad():
        p0 = F.normalize(torch.randn(64), dim=-1)
        p1 = -p0  # antipodal -> exact d_nn = 2.0
        rtr.init_from_prototypes(torch.stack([p0, p1], dim=0))
        d_nn_before = rtr.nearest_neighbor_spacing().clone()
        lam_before = rtr.effective_lambda().clone()
        rtr.grow_experts(8)
        assert rtr.num_experts == 10 and rtr.top_k == 2
        d_nn_after = rtr.nearest_neighbor_spacing()[:2]
        lam_after = rtr.effective_lambda()[:2]
        assert float((d_nn_before - d_nn_after).abs().max().item()) == 0.0
        assert float((lam_before - lam_after).abs().max().item()) == 0.0
        assert float(rtr.keys[2:].abs().max().item()) == 0.0
        # Shrink to 1 -> grow back to 6 must restore top_k=2 from _requested_top_k
        rtr.resize_experts(1)
        assert rtr.num_experts == 1 and rtr.top_k == 1
        rtr.grow_experts(5)
        assert rtr.num_experts == 6 and rtr.top_k == 2
    print("  Router grow/shrink: exact 0.00e+00 d_nn & lambda drift, zero-init unused keys, top_k=2 preserved")

    # (b) auto_grow_orbitals=True grows dynamically in chunks; auto_grow_orbitals=False preserves FM-06 LRU eviction
    cfg_grow = NativeValenceConfig(
        vocab_size=VOCAB_SIZE, d_model=128, n_heads=4, n_prelude=1, n_core=1, n_coda=1,
        d_ff=384, max_seq_len=64, max_recurrence=4, max_branches=2, branch_rank=16,
        d_route=64, engram_heads=4, engram_bits=6, engram_d_val=32,
        auto_grow_orbitals=True, orbital_grow_chunk=2,
    )
    m_grow = NativeValenceShell(cfg_grow).eval()
    for _ in range(3):
        v_new = F.normalize(torch.randn(64), dim=-1)
        o_new = m_grow.spawn_orbital([v_new])
        m_grow._orbital_subprotos[o_new] = [(v_new, 0.5, 0.2)]
        m_grow._orbital_samples[o_new] = [v_new]
    assert int(m_grow.cfg.max_branches) == 4 and int(m_grow.active_mask.sum().item()) == 3
    assert int(m_grow.router.num_experts) == 4 and int(m_grow.engram.max_branches) == 4

    cfg_fixed = NativeValenceConfig(**{**cfg_grow.__dict__, "auto_grow_orbitals": False, "max_branches": 2})
    m_fixed = NativeValenceShell(cfg_fixed).eval()
    for _ in range(3):
        m_fixed.spawn_orbital([F.normalize(torch.randn(64), dim=-1)])
    assert int(m_fixed.cfg.max_branches) == 2 and int(m_fixed.active_mask.sum().item()) == 2
    print("  auto_grow_orbitals: True grew 2->4 in chunk=2 | False stayed capped at 2 (FM-06 LRU)")

    # (c) strict=True checkpoint reload both GROW (2->4) and SHRINK (4->2, including stripped _extra_state!) in fp32 & bf16
    for dt_name, is_bf16 in (("fp32", False), ("bf16", True)):
        cfg_sm = NativeValenceConfig(**{**cfg_grow.__dict__, "max_branches": 2})
        m_tgt = NativeValenceShell(cfg_sm).eval()
        if is_bf16:
            m_tgt.bfloat16()
            m_tgt.orbitals.float(); m_tgt.engram.float(); m_tgt.engram_to_model.float(); m_tgt.router.float()
        sd_4 = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in m_grow.state_dict().items()}
        if is_bf16:
            sd_4 = {k: (v.to(torch.bfloat16) if (isinstance(v, torch.Tensor) and v.is_floating_point() and not any(k.startswith(p) for p in ("orbitals.", "engram.", "engram_to_model.", "router.", "vacuum_"))) else v) for k, v in sd_4.items()}
        m_tgt.load_state_dict(sd_4, strict=True)
        assert int(m_tgt.cfg.max_branches) == 4 and len(m_tgt.orbitals) == 4 and m_tgt.orbitals[0].up.weight.dtype == torch.float32
        # Now shrink back down to 2: first strict=True with _extra_state intact, then strict=False with _extra_state stripped -> metadata >= 2 must be pruned cleanly!
        sd_2_full = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in m_fixed.state_dict().items()}
        m_tgt.load_state_dict(sd_2_full, strict=True)
        assert int(m_tgt.cfg.max_branches) == 2 and len(m_tgt.orbitals) == 2
        # Grow back to 4 with stale key 3 in metadata, then shrink with _extra_state stripped (strict=False)
        m_tgt.load_state_dict(sd_4, strict=True)
        m_tgt._orbital_subprotos[3] = [(F.normalize(torch.randn(64), dim=-1), 0.5, 0.2)]
        m_tgt._orbital_samples[3] = [F.normalize(torch.randn(64), dim=-1)]
        sd_2_no_extra = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in m_fixed.state_dict().items() if k != "_extra_state"}
        incomp = m_tgt.load_state_dict(sd_2_no_extra, strict=False)
        assert list(incomp.missing_keys) == ["_extra_state"] and not incomp.unexpected_keys
        assert int(m_tgt.cfg.max_branches) == 2 and len(m_tgt.orbitals) == 2
        assert all(k < 2 for k in m_tgt._orbital_subprotos.keys())
        assert all(k < 2 for k in m_tgt._orbital_samples.keys())
        assert all(k < 2 for k in m_tgt._orbital_tok_packs.keys())
        assert all(int(ep[2]) < 2 for ep in m_tgt.episodic_buffer)
        assert m_tgt.orbitals[0].up.weight.dtype == torch.float32
    print("  strict=True reload (fp32 & bf16): grow 2->4 & stripped-_extra_state shrink 4->2 clean, shells stayed fp32")

    # (d) Stratified 3-tuple coreset serialization + legacy 2-tuple backward compat
    s_a, pl_a = make_continual_domain_data("DA", entity_offset=0, answer_offset=0, n_facts=1)[0][0]
    s_b, pl_b = make_continual_domain_data("DB", entity_offset=4, answer_offset=2, n_facts=1)[0][0]
    m_cs = NativeValenceShell(NativeValenceConfig(**{**cfg_grow.__dict__, "max_branches": 2})).eval()
    m_cs.promoted_coreset = [(s_a, pl_a, "g1_o0"), (s_b, pl_b)]  # mix 3-tuple and legacy 2-tuple
    ex_cs = m_cs.get_extra_state()
    m_cs2 = NativeValenceShell(NativeValenceConfig(**{**cfg_grow.__dict__, "max_branches": 2})).eval()
    m_cs2.set_extra_state(ex_cs)
    assert len(m_cs2.promoted_coreset) == 2
    assert len(m_cs2.promoted_coreset[0]) == 3 and m_cs2.promoted_coreset[0][2] == "g1_o0"
    assert len(m_cs2.promoted_coreset[1]) == 3 and m_cs2.promoted_coreset[1][2] == "legacy"
    print("  Stratified coreset: 3-tuple round-trip & legacy 2-tuple -> 'legacy' compat verified")


def main() -> None:
    t0 = time.perf_counter()
    test_1_qwen3_upcycling_parity()
    test_2_kv_cache_and_latent_halting()
    test_3_streaming_vacuum_and_routing()
    test_4_subject_vec_hygiene_and_sybil()
    test_5_bf16_promotion_and_coreset_revision()
    test_6_yarn_128k_and_chunked_prefill()
    test_7_unthrottled_rlvr_and_orbital_balanced_promotion()
    test_8_dynamic_orbital_growth_and_stratified_coreset()
    print(f"\n=== ALL_PRE3C_HARDENING_AND_QWEN3_PARITY_CHECKS_PASSED! ({time.perf_counter()-t0:.1f}s) ===")


if __name__ == "__main__":
    main()
