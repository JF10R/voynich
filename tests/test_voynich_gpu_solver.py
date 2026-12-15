"""Unit & integration tests for src/voynich_gpu_solver.py on CUDA."""

from __future__ import annotations

import itertools
import math
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")

from src.voynich_lib import ZL_PATH, load_historical_words, load_ivtff, load_tokens_tsv
from src.voynich_gpu_solver import (
    build_clean_markov_null_segs,
    build_closed_3gram_lm,
    encode_clean_voynich_segs,
    encrypt_planted_g7_hcap,
    eval_2nd_order_hmm_gpu,
    get_device,
    pack_corpus_ngrams,
    solve_key_gpu,
    split_interleaved_words,
)
from experiments.exp04_bimodal_scribe_benchmark import extract_subcorpus_layout
from experiments.exp07_g7_stateful_cipher_closure import (
    encrypt_planted_g7,
    simulate_g7_null,
    train_g7_even,
)
from experiments.exp08_homophonic_hmm_40corpora import universal_syllabify_word


def test_cuda_and_exact_2nd_order_forward() -> None:
    dev = get_device()
    assert dev.type == "cuda", f"Expected CUDA GPU, got {dev}"
    rng = np.random.default_rng(7)
    M, V = 4, 6
    toy_units = [str(x) for x in rng.integers(0, M, size=600)]
    lm = build_closed_3gram_lm(toy_units, m_units=M, device=dev)
    B_emit = rng.dirichlet(np.ones(V), size=M).T  # (V, M), cols sum to 1

    segs = [[0, 1, 2, 3, 1], [3, 2, 0, 1], [1, 4, 5]]
    res = eval_2nd_order_hmm_gpu(segs, B_emit, lm, direction="fwd", decode_viterbi=True)

    # Brute-force sum over all M^L latent state paths
    q = lm["q_np"].astype(np.float64)
    P2 = lm["P2_fwd_np"].astype(np.float64)
    P3 = lm["P3_fwd_np"].astype(np.float64)
    bf_ll = 0.0
    bf_indep = 0.0
    for seg_idx, seg in enumerate(segs):
        tot_p = 0.0
        best_p = -1.0
        best_path = None
        for path in itertools.product(range(M), repeat=len(seg)):
            p = float(q[path[0]]) * float(B_emit[seg[0], path[0]])
            p *= float(P2[path[0], path[1]]) * float(B_emit[seg[1], path[1]])
            for t in range(2, len(seg)):
                p *= float(P3[path[t - 2], path[t - 1], path[t]]) * float(B_emit[seg[t], path[t]])
            tot_p += p
            if p > best_p:
                best_p = p
                best_path = list(path)
        bf_ll += math.log2(tot_p)
        for v in seg:
            bf_indep += math.log2(float(np.dot(B_emit[v], q)))
        assert res["viterbi_paths"][seg_idx] == best_path, (
            f"Viterbi mismatch: {res['viterbi_paths'][seg_idx]} != {best_path}"
        )

    assert abs(res["ll_model_bits"] - bf_ll) < 1e-3, f"LL mismatch: {res['ll_model_bits']} vs {bf_ll}"
    assert abs(res["ll_indep_bits"] - bf_indep) < 1e-3
    print(f"[PASS] test_cuda_and_exact_2nd_order_forward (CUDA={torch.cuda.get_device_name(0)})")


def test_anti_collapse_and_planted_homophonic_3gram() -> None:
    dev = get_device()
    rng = random.Random(101)
    words = load_historical_words("latin_herbal_egerton747", max_words=60000)
    syls = [s for w in words for s in universal_syllabify_word(w, "latin")]
    tr_lm_syls, tr_enc_syls, te_enc_syls = [], [], []
    for idx, st in enumerate(range(0, len(syls), 200)):
        blk = syls[st : st + 200]
        if idx % 3 == 0:
            tr_lm_syls.extend(blk)
        elif idx % 3 == 1:
            tr_enc_syls.extend(blk)
        else:
            te_enc_syls.extend(blk)

    M = 48
    lm_lat = build_closed_3gram_lm(tr_lm_syls, m_units=M, device=dev)
    u2id = lm_lat["unit_to_id"]

    H = 4
    V = M * H

    def encode_with_gaps(seq_syls: list[str], chunk: int = 12):
        segs_v, segs_u = [], []
        cur_v, cur_u = [], []
        for s in seq_syls:
            u = u2id.get(s, -1)
            if u < 0:
                if len(cur_v) >= 2:
                    segs_v.append(cur_v)
                    segs_u.append(cur_u)
                cur_v, cur_u = [], []
                continue
            v = u * H + (rng.randrange(H) if rng.random() > 0.1 else 0)
            cur_v.append(v)
            cur_u.append(u)
            if len(cur_v) == chunk:
                segs_v.append(cur_v)
                segs_u.append(cur_u)
                cur_v, cur_u = [], []
        if len(cur_v) >= 2:
            segs_v.append(cur_v)
            segs_u.append(cur_u)
        return segs_v, segs_u

    tr_segs, _ = encode_with_gaps(tr_enc_syls)
    te_segs, te_true = encode_with_gaps(te_enc_syls)

    packed_tr = pack_corpus_ngrams(tr_segs, V, device=dev)
    sol = solve_key_gpu(packed_tr, lm_lat, direction="fwd", n_restarts=32, seed=11)

    # 1. Anti-collapse check on random null input
    rand_segs = [[rng.randrange(V) for _ in range(12)] for _ in range(len(tr_segs))]
    packed_null = pack_corpus_ngrams(rand_segs, V, device=dev)
    sol_null = solve_key_gpu(packed_null, lm_lat, direction="fwd", n_restarts=16, seed=12)
    q = lm_lat["q_np"]
    q_hat_null = sol_null["q_hat"]
    max_ratio = float(np.max(q_hat_null / q))
    h_q = float(-np.sum(q * np.log2(q)))
    h_hat = float(-np.sum(np.maximum(q_hat_null, 1e-12) * np.log2(np.maximum(q_hat_null, 1e-12))))
    assert max_ratio < 2.8, f"Collapse ratio too high on null: {max_ratio:.3f}"
    assert h_hat / h_q > 0.85, f"Entropy collapse on null: {h_hat/h_q:.3f}"

    # 2. True planted recovery vs distractor language (arabic)
    ev = eval_2nd_order_hmm_gpu(te_segs, sol["B_emit"], lm_lat, direction="fwd", decode_viterbi=True)
    flat_true = [u for seg in te_true for u in seg]
    flat_pred = [u for seg in ev["viterbi_paths"] for u in seg]
    acc = sum(a == b for a, b in zip(flat_true, flat_pred)) / len(flat_true)

    ar_words = load_historical_words("arabic_avicenna_qanun", max_words=25000)
    ar_syls = [s for w in ar_words for s in universal_syllabify_word(w, "arabic")]
    lm_ar = build_closed_3gram_lm(ar_syls, m_units=M, device=dev)
    sol_ar = solve_key_gpu(packed_tr, lm_ar, direction="fwd", n_restarts=16, seed=13)
    ev_ar = eval_2nd_order_hmm_gpu(te_segs, sol_ar["B_emit"], lm_ar, direction="fwd", decode_viterbi=False)

    print(
        f"[PASS] test_anti_collapse_and_planted (max_ratio={max_ratio:.2f}, H_ratio={h_hat/h_q:.3f}, "
        f"acc={acc:.3f}, lat_gain={ev['oos_gain_bits']:.4f} vs ar_gain={ev_ar['oos_gain_bits']:.4f})"
    )
    assert acc >= 0.60, f"Expected >= 60% recovery, got {acc:.3f}"
    assert ev["oos_gain_bits"] > 0.50, f"Expected OOS gain > 0.50, got {ev['oos_gain_bits']:.4f}"
    assert ev["oos_gain_bits"] - ev_ar["oos_gain_bits"] > 0.25


def test_pos_ctrl_g7_vs_neg_ctrl_markov() -> None:
    dev = get_device()
    rng = random.Random(20261214)
    zl = load_ivtff(ZL_PATH)
    tsv_rows = load_tokens_tsv("standing_stem")
    tsv_by_page = {}
    for r in tsv_rows:
        tsv_by_page.setdefault(r["page"], []).extend(pc for pc in r["layer"].split() if pc)

    _, _ = extract_subcorpus_layout(zl, "A")
    zl_b_ev, zl_b_od = extract_subcorpus_layout(zl, "B")
    g7_model = train_g7_even(zl_b_ev, tsv_by_page)

    lat_words = load_historical_words("latin_herbal_egerton747", max_words=60000)
    ev_words, od_words = split_interleaved_words(lat_words, block_size=200)
    lat_syls = [s for w in lat_words for s in universal_syllabify_word(w, "latin")]
    M = 64
    V = 192
    lm_lat = build_closed_3gram_lm(lat_syls, m_units=M, device=dev)

    # 1. Renaissance-scale H=3 homophonic G7 positive control (closed top-64, full G7 surface)
    pe_h3, _ = encrypt_planted_g7_hcap(
        lat_words, "latin", zl_b_ev, g7_model, rng, top_k_syls=64, max_h=3, start_pos=0, stream_words=ev_words
    )
    po_h3, _ = encrypt_planted_g7_hcap(
        lat_words, "latin", zl_b_od, g7_model, rng, top_k_syls=64, max_h=3, start_pos=0, stream_words=od_words
    )
    tr_h3, te_h3, _, _, _ = encode_clean_voynich_segs(pe_h3, po_h3, v_types=V)
    pk_h3 = pack_corpus_ngrams(tr_h3, V, device=dev)
    sol_h3 = solve_key_gpu(pk_h3, lm_lat, direction="fwd", n_restarts=32, iters_stage1=26, iters_stage2=4, seed=21)
    ev_h3 = eval_2nd_order_hmm_gpu(te_h3, sol_h3["B_emit"], lm_lat, direction="fwd")
    sol_h3_r = solve_key_gpu(pk_h3, lm_lat, direction="rev", n_restarts=32, iters_stage1=26, iters_stage2=4, seed=21)
    ev_h3_r = eval_2nd_order_hmm_gpu(te_h3, sol_h3_r["B_emit"], lm_lat, direction="rev")
    delta_h3 = ev_h3["oos_gain_bits"] - ev_h3_r["oos_gain_bits"]

    # 2. Raw exp07 G7 stress test (H~16 + fallback-0 + gluing) vs G7 Null
    pe_raw = encrypt_planted_g7(ev_words[:25000], "latin", zl_b_ev, g7_model, rng, top_k_syls=64)
    po_raw = encrypt_planted_g7(ev_words[:25000], "latin", zl_b_od, g7_model, rng, top_k_syls=64)
    tr_raw, te_raw, _, _, _ = encode_clean_voynich_segs(pe_raw, po_raw, v_types=V)
    pk_raw = pack_corpus_ngrams(tr_raw, V, device=dev)
    sol_raw = solve_key_gpu(pk_raw, lm_lat, direction="fwd", n_restarts=32, iters_stage1=26, iters_stage2=4, seed=22)
    ev_raw = eval_2nd_order_hmm_gpu(te_raw, sol_raw["B_emit"], lm_lat, direction="fwd")

    ne = simulate_g7_null(zl_b_ev, g7_model, rng)
    no = simulate_g7_null(zl_b_od, g7_model, rng)
    tr_gn, te_gn, _, _, _ = encode_clean_voynich_segs(ne, no, v_types=V)
    pk_gn = pack_corpus_ngrams(tr_gn, V, device=dev)
    sol_gn = solve_key_gpu(pk_gn, lm_lat, direction="fwd", n_restarts=32, iters_stage1=26, iters_stage2=4, seed=23)
    ev_gn = eval_2nd_order_hmm_gpu(te_gn, sol_gn["B_emit"], lm_lat, direction="fwd")

    # 3. Clean OTHER-free NEG_CTRL_MARKOV_CORE from real ZL B (check directional symmetry!)
    real_tr, real_te, _, _, _ = encode_clean_voynich_segs(zl_b_ev, zl_b_od, v_types=V)
    mc_tr, mc_te = build_clean_markov_null_segs(real_tr, real_te, rng)
    pk_mc = pack_corpus_ngrams(mc_tr, V, device=dev)
    sol_mc = solve_key_gpu(pk_mc, lm_lat, direction="fwd", n_restarts=32, iters_stage1=26, iters_stage2=4, seed=24)
    ev_mc = eval_2nd_order_hmm_gpu(mc_te, sol_mc["B_emit"], lm_lat, direction="fwd")
    sol_mc_r = solve_key_gpu(pk_mc, lm_lat, direction="rev", n_restarts=32, iters_stage1=26, iters_stage2=4, seed=24)
    ev_mc_r = eval_2nd_order_hmm_gpu(mc_te, sol_mc_r["B_emit"], lm_lat, direction="rev")
    delta_mc = ev_mc["oos_gain_bits"] - ev_mc_r["oos_gain_bits"]

    print(
        f"[PASS] test_pos_ctrl_g7_vs_neg_ctrl_markov ("
        f"POS_H3={ev_h3['oos_gain_bits']:.4f} delta={delta_h3:+.4f}, "
        f"POS_RAW_H16={ev_raw['oos_gain_bits']:.4f}, "
        f"NEG_G7_NULL={ev_gn['oos_gain_bits']:.4f}, "
        f"NEG_MARKOV={ev_mc['oos_gain_bits']:.4f} delta_mc={delta_mc:+.4f})"
    )
    assert ev_h3["oos_gain_bits"] > ev_mc["oos_gain_bits"] + 0.04
    assert ev_h3["oos_gain_bits"] - ev_gn["oos_gain_bits"] > 0.14
    assert ev_raw["oos_gain_bits"] - ev_gn["oos_gain_bits"] > 0.05
    assert abs(delta_mc) < 0.03


if __name__ == "__main__":
    test_cuda_and_exact_2nd_order_forward()
    test_anti_collapse_and_planted_homophonic_3gram()
    test_pos_ctrl_g7_vs_neg_ctrl_markov()
    print("ALL GPU SOLVER TESTS PASSED.")
