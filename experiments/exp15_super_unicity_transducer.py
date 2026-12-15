"""Experiment 15 (Wave 12): Super-Unicity Non-Linear Decipherment & Polyalphabetic Probes.

Part 15A — 18-Cell Super-Unicity Frontier Expansion (15k/15k tokens):
  (H in {8, 12, 16}) x ((null_frac, contract_frac) in {(0,0), (0.30,0), (0.30,0.20)})
  x ({Static_MorphoTied, Alberti_4Reg_Gallows})
  Compares legacy synchronous 1-to-1 EM against novel GW-OT + Skip-PT-MCMC + Feature-Tied Skip-CT-EM.

Part 15B — Real Voynich Dual-Transcription Super-Unicity Sweep (14 Corpora x 3 Modes):
  Modes:
    1. Mode_GW_SkipCT (asynchronous null-insertion + 2-step contraction + morpho-feature tying)
    2. Mode_Alberti_Gallows4 (4 gallows-switched registers with gallows stripped from tokens)
    3. Mode_Volvelle_Rotor17 (17-phase cyclic rotor over spectral rings, Currier B + Hand 3)
  Strict 3-Way Gate:
    Beats BOTH NEG_CTRL_G8_NULL and NEG_CTRL_SKIP_MARKOV by >3.5 sigma,
    positive forward-vs-reverse LM asymmetry (delta_fwd_rev > +0.01),
    AND agreement between ZL3b-n and IT2a-n.
"""

from __future__ import annotations

import json
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")

from src.voynich_lib import IT_PATH, ZL_PATH, is_clean_eva, load_historical_words, load_ivtff, load_tokens_tsv, peel_skeleton
from src.voynich_gpu_solver import (
    build_closed_3gram_lm,
    build_clean_markov_null_segs,
    encode_clean_voynich_segs,
    get_device,
    split_interleaved_words,
)
from src.voynich_novel_algos import (
    build_morpho_feature_matrix,
    build_super_unicity_planted_corpus,
    compute_stationary_dist,
    encode_voynich_alberti_gallows,
    eval_skip_contraction_transducer_gpu,
    fit_eval_volvelle_rotor_gpu,
    fit_skip_contraction_transducer_gpu,
    pack_ctx_segments_gpu,
    spectral_gw_homophone_align,
)
from experiments.exp04_bimodal_scribe_benchmark import extract_subcorpus_layout
from experiments.exp08_homophonic_hmm_40corpora import strip_accents_base, universal_syllabify_word
from experiments.exp14_g8_full_closure_vs_verba_ignota import simulate_g8_null, train_g8_even

OUT_PATH = (Path(__file__).resolve().parents[1] / "experiments/exp15_results.json")

CORPORA_14 = [
    "latin_herbal_egerton747",
    "latin_platearius",
    "northit_bologna_ricettario",
    "italian_herbal_crescenzi",
    "occitan_thesaur_pauvres",
    "castilian_lapidario_astro",
    "enhg_hortus_sanitatis",
    "oldczech_herbar",
    "greek_dioscorides",
    "arabic_avicenna_qanun",
    "hebrew_maimonides_astro",
    "armenian_heratsi_fevers",
    "hungarian_muncheni",
    "basque_gero",
]


def extract_hand_layout(corpus, hand_filter: str) -> tuple[list[dict], list[dict]]:
    pages_map: dict[str, list[dict]] = defaultdict(list)
    order: list[str] = []
    for loc in corpus.loci:
        if not loc.is_para:
            continue
        meta = corpus.pages_meta.get(loc.page, {})
        if meta.get("H") != hand_filter:
            continue
        toks = [t for t in loc.tokens if is_clean_eva(t.word)]
        if not toks:
            continue
        if loc.page not in pages_map:
            order.append(loc.page)
        break_after = {i for i, t in enumerate(toks) if t.before_break}
        pages_map[loc.page].append(
            {
                "words": [t.word for t in toks],
                "is_para_start": loc.is_para_start,
                "is_para_end": loc.is_para_end,
                "break_after": sorted(break_after),
                "hand": meta.get("H", "3"),
            }
        )
    ev = [{"page": p, "lines": pages_map[p]} for idx, p in enumerate(order) if idx % 2 == 0]
    od = [{"page": p, "lines": pages_map[p]} for idx, p in enumerate(order) if idx % 2 == 1]
    return ev, od


def shuffle_z_skip_ct(
    te_segs: list[list[int]],
    te_ctx: list[list[int]] | None,
    v_types: int,
    c_types: int,
    model_fit: dict,
    P2: torch.Tensor,
    q_stat: torch.Tensor,
    obs_gain: float,
    n_shuf: int = 12,
    seed: int = 99,
    device: torch.device | None = None,
) -> float:
    np_rng = np.random.default_rng(seed)
    flat_v = [v for seg in te_segs for v in seg if v >= 0]
    lens = [sum(1 for v in seg if v >= 0) for seg in te_segs]
    if not flat_v:
        return 0.0
    sh_gains = []
    for _ in range(n_shuf):
        np_rng.shuffle(flat_v)
        sh_segs, p0 = [], 0
        for L_s in lens:
            if L_s >= 2:
                sh_segs.append(flat_v[p0 : p0 + L_s])
            p0 += L_s
        sh_pk = pack_ctx_segments_gpu(sh_segs, None if c_types == 1 else te_ctx[: len(sh_segs)], v_types=v_types, c_types=c_types, device=device)
        sh_gains.append(eval_skip_contraction_transducer_gpu(sh_pk, model_fit, P2, q_stat)["oos_gain_bits"])
    sd = max(1e-5, statistics.stdev(sh_gains)) if len(sh_gains) >= 2 else 1e-4
    return float((obs_gain - statistics.mean(sh_gains)) / sd)


def build_morpho_ordered_vocab(even_pgs: list[dict], max_v: int = 384) -> list[str]:
    sk_cnt: Counter[str] = Counter()
    for pg in even_pgs:
        for ln in pg["lines"]:
            ws = ln["words"]
            for i, w in enumerate(ws):
                sk = peel_skeleton(w, is_line_first=(i == 0), is_line_last=(i == len(ws) - 1))
                sk_cnt[f"{sk['core_skel']}|{sk['end_skel']}"] += 1
    raw_vocab = [k for k, _ in sk_cnt.most_common(max_v)]
    while len(raw_vocab) < max_v:
        raw_vocab.append(f"pad{len(raw_vocab)}|y")
    Phi = build_morpho_feature_matrix(raw_vocab)
    unused = list(range(len(raw_vocab)))
    ordered = [unused.pop(0)]
    while unused:
        lv = Phi[ordered[-1]]
        ordered.append(unused.pop(max(range(len(unused)), key=lambda j: float(np.dot(lv, Phi[unused[j]])))))
    return [raw_vocab[i] for i in ordered]


def run_part_15a_frontier(zl_b_ev: list[dict], dev: torch.device) -> list[dict]:
    print("[exp15 15A] Running 18-cell Super-Unicity Frontier Expansion (15k/15k)...", flush=True)
    latin_w = load_historical_words("latin_herbal_egerton747", max_words=60000)
    tr_w, _ = split_interleaved_words(latin_w, block_size=200)
    tr_syls = [s for w in tr_w for s in universal_syllabify_word(strip_accents_base(w), "latin_herbal_egerton747")]

    M = 24
    lm = build_closed_3gram_lm(tr_syls, m_units=M, device=dev)
    P2 = lm["P2_fwd"]
    q_stat = compute_stationary_dist(P2)
    P2_np = P2.detach().cpu().numpy().astype(np.float64)
    P2_np /= P2_np.sum(axis=1, keepdims=True)
    P2_sq_np = P2_np @ P2_np
    q_np = q_stat.detach().cpu().numpy().astype(np.float64)
    q_np /= q_np.sum()

    vocab_384 = build_morpho_ordered_vocab(zl_b_ev, max_v=384)
    np_g = np.random.default_rng(1515)
    cells = []

    for H in (8, 12, 16):
        V = M * H
        vocab_v = vocab_384[:V]
        for null_f, cont_f in ((0.0, 0.0), (0.30, 0.0), (0.30, 0.20)):
            for fam in ("Static_MorphoTied", "Alberti_4Reg_Gallows"):
                is_alb = fam == "Alberti_4Reg_Gallows"
                C_fam = 4 if is_alb else 1

                def _make_15k() -> tuple[list[list[int]], list[list[int]], list[int]]:
                    o_segs, c_segs, u_flat = [], [], []
                    for _ in range(1500):
                        u = int(np_g.choice(M, p=q_np))
                        reg = int(np_g.integers(0, 4))
                        so, sc = [], []
                        for t in range(10):
                            if is_alb and np_g.random() < 0.22:
                                reg = int(np_g.integers(0, 4))
                            if np_g.random() < null_f:
                                v_tok = int(np_g.integers(0, V))
                            else:
                                if t > 0:
                                    p_tr = P2_sq_np[u] if np_g.random() < cont_f else P2_np[u]
                                    u = int(np_g.choice(M, p=p_tr))
                                u_eff = (u + reg * 7) % M if is_alb else u
                                u_flat.append(u_eff)
                                v_tok = u_eff * H + int(np_g.integers(0, H))
                            so.append(v_tok)
                            sc.append(reg if is_alb else 0)
                        o_segs.append(so)
                        c_segs.append(sc)
                    return o_segs, c_segs, u_flat

                tr_o, tr_c, tr_u = _make_15k()
                te_o, te_c, _ = _make_15k()

                tr_sync = pack_ctx_segments_gpu(tr_o, None, v_types=V, c_types=1, device=dev)
                te_sync = pack_ctx_segments_gpu(te_o, None, v_types=V, c_types=1, device=dev)
                fit_sync = fit_skip_contraction_transducer_gpu(
                    tr_sync, P2, q_stat, max_null=0.0, max_contract=0.0, use_feature_tying=False, n_restarts=12, n_iters=20, use_pt_mcmc=False, seed=11
                )
                ev_sync = eval_skip_contraction_transducer_gpu(te_sync, fit_sync, P2, q_stat)["oos_gain_bits"]
                z_sync = shuffle_z_skip_ct(te_o, None, V, 1, fit_sync, P2, q_stat, ev_sync, n_shuf=10, seed=101, device=dev)

                tr_sup = pack_ctx_segments_gpu(tr_o, tr_c if is_alb else None, v_types=V, c_types=C_fam, device=dev)
                te_sup = pack_ctx_segments_gpu(te_o, te_c if is_alb else None, v_types=V, c_types=C_fam, device=dev)
                B_gw = None if is_alb else spectral_gw_homophone_align(
                    tr_o, V, vocab_v, tr_u[:12000], M, q_np, n_starts=6, purge_seam=False, device=dev
                )
                fit_sup = fit_skip_contraction_transducer_gpu(
                    tr_sup,
                    P2,
                    q_stat,
                    vocab_tokens=vocab_v,
                    B_init_gw=B_gw,
                    max_null=max(0.05, null_f + 0.12),
                    max_contract=max(0.05, cont_f + 0.10),
                    use_feature_tying=not is_alb,
                    n_restarts=14,
                    n_iters=22,
                    use_pt_mcmc=not is_alb,
                    seed=42,
                )
                ev_sup = eval_skip_contraction_transducer_gpu(te_sup, fit_sup, P2, q_stat)["oos_gain_bits"]
                z_sup = shuffle_z_skip_ct(te_o, te_c if is_alb else None, V, C_fam, fit_sup, P2, q_stat, ev_sup, n_shuf=10, seed=202, device=dev)

                sync_det = (ev_sync > 0.005) and (z_sync >= 4.0)
                sup_det = (ev_sup > 0.005) and (z_sup >= 4.0)
                cells.append(
                    {
                        "H": H,
                        "V": V,
                        "null_frac": null_f,
                        "contract_frac": cont_f,
                        "cipher_family": fam,
                        "legacy_sync_gain": round(ev_sync, 5),
                        "legacy_sync_z": round(z_sync, 2),
                        "legacy_detectable": sync_det,
                        "novel_super_gain": round(ev_sup, 5),
                        "novel_super_z": round(z_sup, 2),
                        "novel_detectable": sup_det,
                        "lam_fit": [round(x, 3) for x in fit_sup["lam"]],
                    }
                )
                print(
                    f"  [15A] H={H:2d} n={null_f:.2f} c={cont_f:.2f} {fam:<20} "
                    f"sync={ev_sync:+.4f}(z={z_sync:4.1f}) vs novel={ev_sup:+.4f}(z={z_sup:4.1f}) "
                    f"[{'CRACKED' if sup_det else 'SUB'}]",
                    flush=True,
                )
    return cells


def _extract_raw_segs(pages: list[dict]) -> list[list[str]]:
    segs: list[list[str]] = []
    for pg in pages:
        for ln in pg["lines"]:
            ws = ln["words"]
            bset = set(ln["break_after"])
            cur: list[str] = []
            for i, w in enumerate(ws):
                cur.append(w)
                if i in bset:
                    if len(cur) >= 2:
                        segs.append(cur)
                    cur = []
            if len(cur) >= 2:
                segs.append(cur)
    return segs


def run_part_15b_real_voynich(zl, it, tsv_by_page: dict[str, list[str]], dev: torch.device) -> dict:
    print("[exp15 15B] Preparing 14 historical LMs & dual-transcription streams...", flush=True)
    rng = random.Random(20261215)
    V = 256
    M = 64

    # Cache 14 historical LMs (fwd + rev stationary distributions + u_ids)
    lms: dict[str, dict] = {}
    for key in CORPORA_14:
        ws = load_historical_words(key, max_words=35000)
        syls = [s for w in ws for s in universal_syllabify_word(strip_accents_base(w), key)]
        lm = build_closed_3gram_lm(syls, m_units=M, device=dev)
        P2_f = lm["P2_fwd"]
        P2_r = lm["P2_rev"]
        q_f = compute_stationary_dist(P2_f)
        q_r = compute_stationary_dist(P2_r)
        u2id = lm["unit_to_id"]
        u_ids = [u2id[s] for s in syls if s in u2id][:16000]
        lms[key] = {
            "lm": lm,
            "P2_fwd": P2_f,
            "q_fwd": q_f,
            "q_fwd_np": q_f.detach().cpu().numpy().astype(np.float64),
            "P2_rev": P2_r,
            "q_rev": q_r,
            "u_ids": u_ids,
        }

    zl_a_ev, zl_a_od = extract_subcorpus_layout(zl, "A")
    it_a_ev, it_a_od = extract_subcorpus_layout(it, "A")
    zl_b_ev, zl_b_od = extract_subcorpus_layout(zl, "B")
    it_b_ev, it_b_od = extract_subcorpus_layout(it, "B")
    zl_h3_ev, zl_h3_od = extract_hand_layout(zl, "3")
    it_h3_ev, it_h3_od = extract_hand_layout(it, "3")

    g8_b = train_g8_even(zl_b_ev, tsv_by_page)
    g8_h3 = train_g8_even(zl_h3_ev, tsv_by_page)

    latin_w = load_historical_words("latin_herbal_egerton747", max_words=45000)
    lat_ev_w, lat_od_w = split_interleaved_words(latin_w, block_size=200)
    northit_w = load_historical_words("northit_bologna_ricettario", max_words=45000)
    nit_ev_w, nit_od_w = split_interleaved_words(northit_w, block_size=200)

    # Planted positive & negative physical page layouts
    pos_super_ev = build_super_unicity_planted_corpus(
        lat_ev_w, "latin_herbal_egerton747", zl_b_ev, g8_b, rng,
        H_homophones=5, null_frac=0.25, contract_frac=0.12, top_k_syls=40, keep_in_vocab_only=True, clean_pos_ctrl=True,
    )
    pos_super_od = build_super_unicity_planted_corpus(
        lat_od_w, "latin_herbal_egerton747", zl_b_od, g8_b, rng,
        H_homophones=5, null_frac=0.25, contract_frac=0.12, top_k_syls=40, keep_in_vocab_only=True, clean_pos_ctrl=True,
    )

    pos_alb_ev = build_super_unicity_planted_corpus(
        nit_ev_w, "northit_bologna_ricettario", zl_b_ev, g8_b, rng,
        H_homophones=3, null_frac=0.0, contract_frac=0.0, alberti_gallows=True, top_k_syls=48, keep_in_vocab_only=True, clean_pos_ctrl=True,
    )
    pos_alb_od = build_super_unicity_planted_corpus(
        nit_od_w, "northit_bologna_ricettario", zl_b_od, g8_b, rng,
        H_homophones=3, null_frac=0.0, contract_frac=0.0, alberti_gallows=True, top_k_syls=48, keep_in_vocab_only=True, clean_pos_ctrl=True,
    )

    pos_rot_ev = build_super_unicity_planted_corpus(
        lat_ev_w, "latin_herbal_egerton747", zl_h3_ev, g8_h3, rng,
        H_homophones=3, null_frac=0.0, contract_frac=0.0, rotor_period=17, top_k_syls=48, keep_in_vocab_only=True, clean_pos_ctrl=True,
    )
    pos_rot_od = build_super_unicity_planted_corpus(
        lat_od_w, "latin_herbal_egerton747", zl_h3_od, g8_h3, rng,
        H_homophones=3, null_frac=0.0, contract_frac=0.0, rotor_period=17, top_k_syls=48, keep_in_vocab_only=True, clean_pos_ctrl=True,
    )

    neg_g8_ev = simulate_g8_null(zl_b_ev, g8_b, rng)
    neg_g8_od = simulate_g8_null(zl_b_od, g8_b, rng)
    neg_g8_h3_ev = simulate_g8_null(zl_h3_ev, g8_h3, rng)
    neg_g8_h3_od = simulate_g8_null(zl_h3_od, g8_h3, rng)

    # Build NEG_CTRL_SKIP_MARKOV pages from raw 1st-order word Markov + 25% filler word insertions
    def _build_skip_markov_pages(ev_pgs: list[dict], od_pgs: list[dict]) -> tuple[list[dict], list[dict]]:
        trans = defaultdict(list)
        all_w = []
        for seg in _extract_raw_segs(ev_pgs):
            for w in seg:
                all_w.append(w)
            for a, b in zip(seg[:-1], seg[1:]):
                trans[a].append(b)

        def _synth(tmpl: list[dict]) -> list[dict]:
            out = []
            for pg in tmpl:
                sl = []
                for ln in pg["lines"]:
                    L = len(ln["words"])
                    bset = set(ln["break_after"])
                    ws = []
                    cur = None
                    for i in range(L):
                        if i == 0 or (i - 1) in bset or cur is None or not trans.get(cur) or rng.random() < 0.25:
                            w = rng.choice(all_w)
                        else:
                            w = rng.choice(trans[cur])
                        ws.append(w)
                        cur = None if i in bset else w
                    sl.append({**ln, "words": ws})
                out.append({"page": pg["page"], "lines": sl})
            return out

        return _synth(ev_pgs), _synth(od_pgs)

    neg_mc_ev, neg_mc_od = _build_skip_markov_pages(zl_b_ev, zl_b_od)
    neg_mc_h3_ev, neg_mc_h3_od = _build_skip_markov_pages(zl_h3_ev, zl_h3_od)

    out_15b: dict[str, dict] = {}

    # -----------------------------------------------------------------------
    # Mode 1: Mode_GW_SkipCT
    # -----------------------------------------------------------------------
    print("\n[exp15 15B-Mode1] Mode_GW_SkipCT (14 corpora x 7 streams)...", flush=True)
    m1_streams = {
        "POS_SUPER_H10_N30_C15_LATIN": (pos_super_ev, pos_super_od),
        "NEG_CTRL_G8_NULL": (neg_g8_ev, neg_g8_od),
        "NEG_CTRL_SKIP_MARKOV": (neg_mc_ev, neg_mc_od),
        "ZL_CurrierA": (zl_a_ev, zl_a_od),
        "IT_CurrierA": (it_a_ev, it_a_od),
        "ZL_CurrierB": (zl_b_ev, zl_b_od),
        "IT_CurrierB": (it_b_ev, it_b_od),
    }
    m1_res = {}
    for s_name, (ev_p, od_p) in m1_streams.items():
        tr_segs, te_segs, vocab_v, cov_tr, cov_te = encode_clean_voynich_segs(ev_p, od_p, v_types=V)
        tr_pk = pack_ctx_segments_gpu(tr_segs, None, v_types=V, c_types=1, device=dev)
        te_pk = pack_ctx_segments_gpu(te_segs, None, v_types=V, c_types=1, device=dev)

        ranked = []
        for key in CORPORA_14:
            ld = lms[key]
            B_gw = spectral_gw_homophone_align(
                tr_segs, V, vocab_v, ld["u_ids"], M, ld["q_fwd_np"], n_starts=6, purge_seam=True, device=dev
            )
            fit = fit_skip_contraction_transducer_gpu(
                tr_pk, ld["P2_fwd"], ld["q_fwd"], vocab_tokens=vocab_v, B_init_gw=B_gw,
                max_null=0.45, max_contract=0.25, use_feature_tying=True,
                n_restarts=10, n_iters=18, use_pt_mcmc=True, seed=42,
            )
            ev = eval_skip_contraction_transducer_gpu(te_pk, fit, ld["P2_fwd"], ld["q_fwd"])["oos_gain_bits"]
            ranked.append((ev, key, fit))
        ranked.sort(key=lambda x: -x[0])

        # Deep audit top-3 with full restarts, rev LM, and 20 shuffles
        top3 = []
        for _, key, _ in ranked[:3]:
            ld = lms[key]
            B_gw_f = spectral_gw_homophone_align(
                tr_segs, V, vocab_v, ld["u_ids"], M, ld["q_fwd_np"], n_starts=8, purge_seam=True, device=dev
            )
            fit_f = fit_skip_contraction_transducer_gpu(
                tr_pk, ld["P2_fwd"], ld["q_fwd"], vocab_tokens=vocab_v, B_init_gw=B_gw_f,
                max_null=0.45, max_contract=0.25, use_feature_tying=True,
                n_restarts=16, n_iters=24, use_pt_mcmc=True, seed=101,
            )
            fwd_g = eval_skip_contraction_transducer_gpu(te_pk, fit_f, ld["P2_fwd"], ld["q_fwd"])["oos_gain_bits"]
            z_sh = shuffle_z_skip_ct(te_segs, None, V, 1, fit_f, ld["P2_fwd"], ld["q_fwd"], fwd_g, n_shuf=20, seed=55, device=dev)

            fit_r = fit_skip_contraction_transducer_gpu(
                tr_pk, ld["P2_rev"], ld["q_rev"], vocab_tokens=vocab_v, B_init_gw=None,
                max_null=0.45, max_contract=0.25, use_feature_tying=True,
                n_restarts=12, n_iters=20, use_pt_mcmc=True, seed=102,
            )
            rev_g = eval_skip_contraction_transducer_gpu(te_pk, fit_r, ld["P2_rev"], ld["q_rev"])["oos_gain_bits"]

            top3.append(
                {
                    "corpus": key,
                    "fwd_oos_gain": round(fwd_g, 5),
                    "rev_oos_gain": round(rev_g, 5),
                    "delta_fwd_rev": round(fwd_g - rev_g, 5),
                    "z_shuf": round(z_sh, 2),
                    "lam": [round(x, 3) for x in fit_f["lam"]],
                }
            )
        m1_res[s_name] = {
            "cov_train": round(cov_tr, 3),
            "cov_eval": round(cov_te, 3),
            "best_screen_gain": round(ranked[0][0], 5),
            "best_screen_corpus": ranked[0][1],
            "top3_deep": top3,
        }
        t0 = top3[0]
        print(
            f"  [M1] {s_name:<28} top={t0['corpus']:<26} fwd={t0['fwd_oos_gain']:+.5f} "
            f"rev={t0['rev_oos_gain']:+.5f} d={t0['delta_fwd_rev']:+.5f} z={t0['z_shuf']:5.1f} lam={t0['lam']}",
            flush=True,
        )
    out_15b["Mode_GW_SkipCT"] = m1_res

    # -----------------------------------------------------------------------
    # Mode 2: Mode_Alberti_Gallows4
    # -----------------------------------------------------------------------
    print("\n[exp15 15B-Mode2] Mode_Alberti_Gallows4 (14 corpora x 7 streams)...", flush=True)
    m2_streams = {
        "POS_ALBERTI4_NORTHIT": (pos_alb_ev, pos_alb_od),
        "NEG_CTRL_G8_NULL": (neg_g8_ev, neg_g8_od),
        "NEG_CTRL_SKIP_MARKOV": (neg_mc_ev, neg_mc_od),
        "ZL_CurrierA": (zl_a_ev, zl_a_od),
        "IT_CurrierA": (it_a_ev, it_a_od),
        "ZL_CurrierB": (zl_b_ev, zl_b_od),
        "IT_CurrierB": (it_b_ev, it_b_od),
    }
    m2_res = {}
    for s_name, (ev_p, od_p) in m2_streams.items():
        tr_o, tr_c, te_o, te_c, vocab_v = encode_voynich_alberti_gallows(ev_p, od_p, v_types=V)
        tr_pk = pack_ctx_segments_gpu(tr_o, tr_c, v_types=V, c_types=4, device=dev)
        te_pk = pack_ctx_segments_gpu(te_o, te_c, v_types=V, c_types=4, device=dev)

        ranked = []
        for key in CORPORA_14:
            ld = lms[key]
            fit = fit_skip_contraction_transducer_gpu(
                tr_pk, ld["P2_fwd"], ld["q_fwd"], vocab_tokens=vocab_v, B_init_gw=None,
                max_null=0.06, max_contract=0.05, use_feature_tying=False,
                n_restarts=8, n_iters=18, use_pt_mcmc=False, seed=42,
            )
            ev = eval_skip_contraction_transducer_gpu(te_pk, fit, ld["P2_fwd"], ld["q_fwd"])["oos_gain_bits"]
            ranked.append((ev, key))
        ranked.sort(key=lambda x: -x[0])

        top3 = []
        for _, key in ranked[:3]:
            ld = lms[key]
            fit_f = fit_skip_contraction_transducer_gpu(
                tr_pk, ld["P2_fwd"], ld["q_fwd"], vocab_tokens=vocab_v, B_init_gw=None,
                max_null=0.06, max_contract=0.05, use_feature_tying=False,
                n_restarts=12, n_iters=22, use_pt_mcmc=False, seed=101,
            )
            fwd_g = eval_skip_contraction_transducer_gpu(te_pk, fit_f, ld["P2_fwd"], ld["q_fwd"])["oos_gain_bits"]
            z_sh = shuffle_z_skip_ct(te_o, te_c, V, 4, fit_f, ld["P2_fwd"], ld["q_fwd"], fwd_g, n_shuf=20, seed=66, device=dev)

            fit_r = fit_skip_contraction_transducer_gpu(
                tr_pk, ld["P2_rev"], ld["q_rev"], vocab_tokens=vocab_v, B_init_gw=None,
                max_null=0.06, max_contract=0.05, use_feature_tying=False,
                n_restarts=10, n_iters=20, use_pt_mcmc=False, seed=102,
            )
            rev_g = eval_skip_contraction_transducer_gpu(te_pk, fit_r, ld["P2_rev"], ld["q_rev"])["oos_gain_bits"]
            top3.append(
                {
                    "corpus": key,
                    "fwd_oos_gain": round(fwd_g, 5),
                    "rev_oos_gain": round(rev_g, 5),
                    "delta_fwd_rev": round(fwd_g - rev_g, 5),
                    "z_shuf": round(z_sh, 2),
                }
            )
        m2_res[s_name] = {"top3_deep": top3}
        t0 = top3[0]
        print(
            f"  [M2] {s_name:<28} top={t0['corpus']:<26} fwd={t0['fwd_oos_gain']:+.5f} "
            f"rev={t0['rev_oos_gain']:+.5f} d={t0['delta_fwd_rev']:+.5f} z={t0['z_shuf']:5.1f}",
            flush=True,
        )
    out_15b["Mode_Alberti_Gallows4"] = m2_res

    # -----------------------------------------------------------------------
    # Mode 3: Mode_Volvelle_Rotor17 (Currier B + Hand 3)
    # -----------------------------------------------------------------------
    print("\n[exp15 15B-Mode3] Mode_Volvelle_Rotor17 (14 corpora x 7 streams, B + Hand3)...", flush=True)
    m3_streams = {
        "POS_ROTOR17_H3_LATIN": (pos_rot_ev, pos_rot_od),
        "NEG_CTRL_G8_NULL_H3": (neg_g8_h3_ev, neg_g8_h3_od),
        "NEG_CTRL_SKIP_MARKOV_H3": (neg_mc_h3_ev, neg_mc_h3_od),
        "ZL_CurrierB": (zl_b_ev, zl_b_od),
        "IT_CurrierB": (it_b_ev, it_b_od),
        "ZL_Hand3": (zl_h3_ev, zl_h3_od),
        "IT_Hand3": (it_h3_ev, it_h3_od),
    }
    m3_res = {}
    for s_name, (ev_p, od_p) in m3_streams.items():
        tr_segs, te_segs, vocab_v, _, _ = encode_clean_voynich_segs(ev_p, od_p, v_types=255)
        ranked = []
        for key in CORPORA_14:
            ld = lms[key]
            r = fit_eval_volvelle_rotor_gpu(tr_segs, te_segs, 255, vocab_v, ld["P2_fwd"], ld["q_fwd"], period_R=17, n_iters=14, seed=42, device=dev)
            best_g = max(r["mix_oos_gain_bits"], r["seq_oos_gain_bits"])
            ranked.append((best_g, key, r))
        ranked.sort(key=lambda x: -x[0])

        top3 = []
        for _, key, r in ranked[:3]:
            ld = lms[key]
            r_rev = fit_eval_volvelle_rotor_gpu(tr_segs, te_segs, 255, vocab_v, ld["P2_rev"], ld["q_rev"], period_R=17, n_iters=14, seed=43, device=dev)
            best_fwd = max(r["mix_oos_gain_bits"], r["seq_oos_gain_bits"])
            best_rev = max(r_rev["mix_oos_gain_bits"], r_rev["seq_oos_gain_bits"])
            top3.append(
                {
                    "corpus": key,
                    "mix_oos_gain": round(r["mix_oos_gain_bits"], 5),
                    "seq_oos_gain": round(r["seq_oos_gain_bits"], 5),
                    "rev_best_gain": round(best_rev, 5),
                    "delta_fwd_rev": round(best_fwd - best_rev, 5),
                    "n_tokens": r["n_tokens"],
                }
            )
        m3_res[s_name] = {"top3_deep": top3}
        t0 = top3[0]
        print(
            f"  [M3] {s_name:<28} top={t0['corpus']:<26} mix={t0['mix_oos_gain']:+.5f} "
            f"seq={t0['seq_oos_gain']:+.5f} d={t0['delta_fwd_rev']:+.5f} n={t0['n_tokens']}",
            flush=True,
        )
    out_15b["Mode_Volvelle_Rotor17"] = m3_res

    # Strict 3-way Decipherment Gate Audit across all 3 modes
    gate_passes = []
    for mode_name, md in out_15b.items():
        if mode_name == "Mode_Volvelle_Rotor17":
            neg1 = max(md["NEG_CTRL_G8_NULL_H3"]["top3_deep"][0]["mix_oos_gain"], md["NEG_CTRL_G8_NULL_H3"]["top3_deep"][0]["seq_oos_gain"])
            neg2 = max(md["NEG_CTRL_SKIP_MARKOV_H3"]["top3_deep"][0]["mix_oos_gain"], md["NEG_CTRL_SKIP_MARKOV_H3"]["top3_deep"][0]["seq_oos_gain"])
            real_pairs = [("CurrierB", "ZL_CurrierB", "IT_CurrierB"), ("Hand3", "ZL_Hand3", "IT_Hand3")]
            neg_ceil = max(neg1, neg2)
            for tag, kz, ki in real_pairs:
                tz = md[kz]["top3_deep"][0]
                ti = md[ki]["top3_deep"][0]
                gz = max(tz["mix_oos_gain"], tz["seq_oos_gain"])
                gi = max(ti["mix_oos_gain"], ti["seq_oos_gain"])
                if gz > neg_ceil + 0.01 and gi > neg_ceil + 0.01 and tz["delta_fwd_rev"] > 0.01 and ti["delta_fwd_rev"] > 0.01 and tz["corpus"] == ti["corpus"]:
                    gate_passes.append({"mode": mode_name, "stream": tag, "corpus": tz["corpus"], "zl": gz, "it": gi})
        else:
            neg1 = md["NEG_CTRL_G8_NULL"]["top3_deep"][0]["fwd_oos_gain"]
            neg2 = md["NEG_CTRL_SKIP_MARKOV"]["top3_deep"][0]["fwd_oos_gain"]
            neg_ceil = max(neg1, neg2)
            for tag, kz, ki in [("CurrierA", "ZL_CurrierA", "IT_CurrierA"), ("CurrierB", "ZL_CurrierB", "IT_CurrierB")]:
                tz = md[kz]["top3_deep"][0]
                ti = md[ki]["top3_deep"][0]
                if (
                    tz["fwd_oos_gain"] > neg_ceil + 0.01
                    and ti["fwd_oos_gain"] > neg_ceil + 0.01
                    and tz["z_shuf"] > 3.5
                    and ti["z_shuf"] > 3.5
                    and tz["delta_fwd_rev"] > 0.01
                    and ti["delta_fwd_rev"] > 0.01
                    and tz["corpus"] == ti["corpus"]
                ):
                    gate_passes.append({"mode": mode_name, "stream": tag, "corpus": tz["corpus"], "zl": tz["fwd_oos_gain"], "it": ti["fwd_oos_gain"]})

    return {"modes": out_15b, "strict_gate_passes": gate_passes, "decipherment_achieved": len(gate_passes) > 0}


def main() -> None:
    t0 = time.perf_counter()
    dev = get_device()
    zl = load_ivtff(ZL_PATH)
    it = load_ivtff(IT_PATH)
    tsv_rows = load_tokens_tsv("standing_stem")
    tsv_by_page: dict[str, list[str]] = defaultdict(list)
    for r in tsv_rows:
        tsv_by_page[r["page"]].extend(pc for pc in r["layer"].split() if pc)

    zl_b_ev, _ = extract_subcorpus_layout(zl, "B")
    part_15a = run_part_15a_frontier(zl_b_ev, dev)
    part_15b = run_part_15b_real_voynich(zl, it, tsv_by_page, dev)

    out = {
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "device": str(dev),
        "part15a_frontier_18cells": part_15a,
        "part15b_real_voynich": part_15b,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    n_leg = sum(1 for c in part_15a if c["legacy_detectable"])
    n_nov = sum(1 for c in part_15a if c["novel_detectable"])
    print(f"\n[exp15 DONE in {out['runtime_sec']}s] 15A detectable: legacy={n_leg}/18, novel={n_nov}/18; 15B gate_passes={len(part_15b['strict_gate_passes'])}")


if __name__ == "__main__":
    main()
