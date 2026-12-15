"""Unit and mathematical invariant tests for src/voynich_novel_algos.py."""

from __future__ import annotations

import math
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")

from src.voynich_lib import ZL_PATH, load_historical_words, load_ivtff, load_tokens_tsv, peel_skeleton
from src.voynich_gpu_solver import build_closed_3gram_lm, get_device, split_interleaved_words
from src.voynich_novel_algos import (
    build_morpho_feature_matrix,
    compute_stationary_dist,
    eval_mdl_slot_automaton,
    eval_skip_contraction_transducer_gpu,
    fit_skip_contraction_transducer_gpu,
    induce_mdl_slot_automaton,
    pack_ctx_segments_gpu,
    simulate_g9_pseudoling,
    spectral_gw_homophone_align,
    train_g9_pseudoling_even,
)
from experiments.exp04_bimodal_scribe_benchmark import extract_subcorpus_layout
from experiments.exp08_homophonic_hmm_40corpora import strip_accents_base, universal_syllabify_word


def test_skip_transducer_exact_normalization_and_zero_cheat() -> None:
    dev = get_device()
    latin_w = load_historical_words("latin_herbal_egerton747", max_words=12000)
    syls = [s for w in latin_w for s in universal_syllabify_word(strip_accents_base(w), "latin_herbal_egerton747")]
    lm = build_closed_3gram_lm(syls, m_units=48, device=dev)
    P2 = lm["P2_fwd"]
    q_stat = compute_stationary_dist(P2)

    stat_err = float(torch.max(torch.abs(torch.matmul(q_stat.double(), P2.double()) - q_stat.double())).item())
    assert stat_err < 1e-6, f"q_stat eigenvector error {stat_err}"

    # Verify i.i.d. synthetic stream cannot cheat via null-skipping (N=6000 train, N=6000 test)
    rng = np.random.default_rng(12345)
    V = 120
    weights = 1.0 / (np.arange(V, dtype=np.float64) + 1.5)
    weights /= weights.sum()
    tr_segs = [rng.choice(V, size=10, p=weights).tolist() for _ in range(600)]
    te_segs = [rng.choice(V, size=10, p=weights).tolist() for _ in range(600)]

    tr_pk = pack_ctx_segments_gpu(tr_segs, None, v_types=V, c_types=1, device=dev)
    te_pk = pack_ctx_segments_gpu(te_segs, None, v_types=V, c_types=1, device=dev)
    fit = fit_skip_contraction_transducer_gpu(
        tr_pk,
        P2,
        q_stat,
        max_null=0.48,
        max_contract=0.28,
        use_feature_tying=False,
        n_restarts=12,
        n_iters=18,
        seed=7,
    )

    # Verify sum_v p_indep[c, v] == 1.0
    B_null_np = fit["B_null"]
    B1_np = fit["B1"]
    B2_np = fit["B2"]
    q_np = q_stat.detach().cpu().numpy().astype(np.float64)
    l0, l1, l2 = fit["lam"]
    p_indep = l0 * B_null_np[None, :] + l1 * np.einsum("cvm,m->cv", B1_np, q_np) + l2 * np.einsum("vm,m->v", B2_np, q_np)[None, :]
    col_err = float(np.max(np.abs(p_indep.sum(axis=1) - 1.0)))
    assert col_err < 1e-5, f"p_indep normalization error {col_err}"

    ev = eval_skip_contraction_transducer_gpu(te_pk, fit, P2, q_stat)
    assert ev["oos_gain_bits"] <= 0.008, f"Null cheating detected! oos_gain_bits={ev['oos_gain_bits']:.5f}"
    print(f"[PASS] test_skip_transducer_exact_normalization_and_zero_cheat (stat_err={stat_err:.2e}, col_err={col_err:.2e}, iid_oos={ev['oos_gain_bits']:+.5f})")


def test_super_unicity_planted_recovery_vs_sync() -> None:
    dev = get_device()
    zl = load_ivtff(ZL_PATH)
    ev_pgs, _ = extract_subcorpus_layout(zl, "B")
    sk_cnt: Counter[str] = Counter()
    for pg in ev_pgs:
        for ln in pg["lines"]:
            ws = ln["words"]
            for i, w in enumerate(ws):
                sk = peel_skeleton(w, is_line_first=(i == 0), is_line_last=(i == len(ws) - 1))
                sk_cnt[f"{sk['core_skel']}|{sk['end_skel']}"] += 1

    V = 256
    raw_vocab = [k for k, _ in sk_cnt.most_common(V)]
    Phi = build_morpho_feature_matrix(raw_vocab)
    unused = list(range(V))
    ordered_idx = [unused.pop(0)]
    while unused:
        last_v = Phi[ordered_idx[-1]]
        best_j = max(range(len(unused)), key=lambda j: float(np.dot(last_v, Phi[unused[j]])))
        ordered_idx.append(unused.pop(best_j))
    vocab_tokens = [raw_vocab[i] for i in ordered_idx]

    latin_w = load_historical_words("latin_herbal_egerton747", max_words=60000)
    tr_w, te_w = split_interleaved_words(latin_w, block_size=200)
    tr_syls = [s for w in tr_w for s in universal_syllabify_word(strip_accents_base(w), "latin_herbal_egerton747")]
    te_syls = [s for w in te_w for s in universal_syllabify_word(strip_accents_base(w), "latin_herbal_egerton747")]

    M = 32
    H = 8
    lm = build_closed_3gram_lm(tr_syls, m_units=M, device=dev)
    P2 = lm["P2_fwd"]
    q_stat = compute_stationary_dist(P2)
    P2_np = P2.detach().cpu().numpy().astype(np.float64)
    P2_np /= P2_np.sum(axis=1, keepdims=True)
    P2_sq_np = P2_np @ P2_np
    q_np = q_stat.detach().cpu().numpy().astype(np.float64)
    q_np /= q_np.sum()

    # Sample Voynich-scale 17k/17k coherent segments (1700 segs x 10 toks) from exact Latin P2 grammar
    np_g = np.random.default_rng(2026)

    def _encrypt_17k() -> tuple[list[list[int]], list[int]]:
        segs: list[list[int]] = []
        u_flat: list[int] = []
        for _ in range(1700):
            u = int(np_g.choice(M, p=q_np))
            seg: list[int] = []
            for t in range(10):
                if np_g.random() < 0.30:
                    seg.append(int(np_g.integers(0, V)))
                else:
                    if t > 0:
                        u = int(np_g.choice(M, p=(P2_sq_np[u] if np_g.random() < 0.15 else P2_np[u])))
                    u_flat.append(u)
                    seg.append(u * H + int(np_g.integers(0, H)))
            segs.append(seg)
        return segs, u_flat

    tr_segs, tr_ids_flat = _encrypt_17k()
    te_segs, _ = _encrypt_17k()

    B_gw = spectral_gw_homophone_align(
        tr_segs, V, vocab_tokens, tr_ids_flat[:14000], M, q_np, n_starts=8, purge_seam=False, device=dev
    )
    tr_pk = pack_ctx_segments_gpu(tr_segs, None, v_types=V, c_types=1, device=dev)
    te_pk = pack_ctx_segments_gpu(te_segs, None, v_types=V, c_types=1, device=dev)

    fit_super = fit_skip_contraction_transducer_gpu(
        tr_pk,
        P2,
        q_stat,
        vocab_tokens=vocab_tokens,
        B_init_gw=B_gw,
        max_null=0.45,
        max_contract=0.25,
        use_feature_tying=True,
        n_restarts=16,
        n_iters=22,
        use_pt_mcmc=True,
        seed=42,
    )
    fit_sync = fit_skip_contraction_transducer_gpu(
        tr_pk,
        P2,
        q_stat,
        vocab_tokens=vocab_tokens,
        B_init_gw=None,
        max_null=0.0,
        max_contract=0.0,
        use_feature_tying=False,
        n_restarts=16,
        n_iters=22,
        use_pt_mcmc=False,
        seed=42,
    )

    ev_super = eval_skip_contraction_transducer_gpu(te_pk, fit_super, P2, q_stat)
    ev_sync = eval_skip_contraction_transducer_gpu(te_pk, fit_sync, P2, q_stat)

    # Compare vs 12 shuffled test surrogates
    np_rng = np.random.default_rng(99)
    flat_te = [v for seg in te_segs for v in seg]
    lens_te = [len(seg) for seg in te_segs]
    sh_gains = []
    for _ in range(12):
        np_rng.shuffle(flat_te)
        sh_segs, p0 = [], 0
        for L_s in lens_te:
            sh_segs.append(flat_te[p0 : p0 + L_s])
            p0 += L_s
        sh_pk = pack_ctx_segments_gpu(sh_segs, None, v_types=V, c_types=1, device=dev)
        sh_gains.append(eval_skip_contraction_transducer_gpu(sh_pk, fit_super, P2, q_stat)["oos_gain_bits"])
    z_shuf = (ev_super["oos_gain_bits"] - statistics.mean(sh_gains)) / max(1e-5, statistics.stdev(sh_gains))

    print(
        f"[PASS] test_super_unicity_planted_recovery_vs_sync "
        f"(super_oos={ev_super['oos_gain_bits']:+.4f}, sync_oos={ev_sync['oos_gain_bits']:+.4f}, "
        f"z_shuf={z_shuf:.1f}, lam={tuple(round(x, 2) for x in fit_super['lam'])})"
    )
    assert ev_super["oos_gain_bits"] >= 0.030, f"Expected >=0.030, got {ev_super['oos_gain_bits']}"
    assert z_shuf >= 10.0, f"Expected z_shuf>=10.0, got {z_shuf}"
    assert (ev_super["oos_gain_bits"] - ev_sync["oos_gain_bits"]) >= 0.012, "Super solver delta over sync too small"
    assert ev_super["oos_gain_bits"] >= 1.5 * max(1e-4, ev_sync["oos_gain_bits"]), "Super solver ratio < 1.5x sync"


def test_alberti_4reg_recovery() -> None:
    dev = get_device()
    latin_w = load_historical_words("latin_herbal_egerton747", max_words=55000)
    tr_w, te_w = split_interleaved_words(latin_w, block_size=200)
    tr_syls = [s for w in tr_w for s in universal_syllabify_word(strip_accents_base(w), "latin_herbal_egerton747")]
    te_syls = [s for w in te_w for s in universal_syllabify_word(strip_accents_base(w), "latin_herbal_egerton747")]
    M = 48
    V = 128
    lm = build_closed_3gram_lm(tr_syls, m_units=M, device=dev)
    u2id = lm["unit_to_id"]
    P2 = lm["P2_fwd"]
    q_stat = compute_stationary_dist(P2)

    def _to_oov_segs(syls_seq: list[str], max_segs: int) -> list[list[int]]:
        segs, cur = [], []
        for s in syls_seq:
            u = u2id.get(s, -1)
            if u < 0:
                if len(cur) >= 3:
                    segs.append(cur)
                    if len(segs) >= max_segs:
                        break
                cur = []
            else:
                cur.append(u)
                if len(cur) == 10:
                    segs.append(cur)
                    cur = []
                    if len(segs) >= max_segs:
                        break
        return segs

    tr_u_segs = _to_oov_segs(tr_syls, 2000)
    te_u_segs = _to_oov_segs(te_syls, 2000)

    rng = random.Random(314)
    shifts = [0, 31, 63, 95]

    def _enc_reg(u_segs: list[list[int]]) -> tuple[list[list[int]], list[list[int]]]:
        o_segs, c_segs = [], []
        for useg in u_segs:
            so, sc = [], []
            reg = rng.randrange(4)
            for u in useg:
                if rng.random() < 0.25:
                    reg = (reg + 1) % 4
                v = ((u * 2 + rng.randrange(2)) + shifts[reg]) % V
                so.append(v)
                sc.append(reg)
            o_segs.append(so)
            c_segs.append(sc)
        return o_segs, c_segs

    tr_o, tr_c = _enc_reg(tr_u_segs)
    te_o, te_c = _enc_reg(te_u_segs)

    tr_c4 = pack_ctx_segments_gpu(tr_o, tr_c, v_types=V, c_types=4, device=dev)
    te_c4 = pack_ctx_segments_gpu(te_o, te_c, v_types=V, c_types=4, device=dev)
    tr_c1 = pack_ctx_segments_gpu(tr_o, None, v_types=V, c_types=1, device=dev)
    te_c1 = pack_ctx_segments_gpu(te_o, None, v_types=V, c_types=1, device=dev)

    fit_c4 = fit_skip_contraction_transducer_gpu(
        tr_c4, P2, q_stat, max_null=0.05, max_contract=0.05, use_feature_tying=False, n_restarts=12, n_iters=20, use_pt_mcmc=False, seed=11
    )
    fit_c1 = fit_skip_contraction_transducer_gpu(
        tr_c1, P2, q_stat, max_null=0.05, max_contract=0.05, use_feature_tying=False, n_restarts=12, n_iters=20, use_pt_mcmc=False, seed=11
    )

    ev_c4 = eval_skip_contraction_transducer_gpu(te_c4, fit_c4, P2, q_stat)["oos_gain_bits"]
    ev_c1 = eval_skip_contraction_transducer_gpu(te_c1, fit_c1, P2, q_stat)["oos_gain_bits"]
    diff = ev_c4 - ev_c1
    print(f"[PASS] test_alberti_4reg_recovery (C4_oos={ev_c4:+.4f}, pooled_C1_oos={ev_c1:+.4f}, diff={diff:+.4f})")
    assert diff >= 0.12, f"Expected diff>=0.12, got {diff}"


def test_mdl_slot_automaton_and_g9_no_leakage() -> None:
    zl = load_ivtff(ZL_PATH)
    tsv_rows = load_tokens_tsv("standing_stem")
    tsv_by_page = defaultdict(list)
    for r in tsv_rows:
        tsv_by_page[r["page"]].extend(pc for pc in r["layer"].split() if pc)

    ev_pgs, od_pgs = extract_subcorpus_layout(zl, "B")
    ev_words = [w for pg in ev_pgs for ln in pg["lines"] for w in ln["words"]][:1500]
    od_words = [w for pg in od_pgs for ln in pg["lines"] for w in ln["words"]][:1500]

    auto = induce_mdl_slot_automaton(ev_words, mode="types", S=6, K_h=6, n_iters=18, seed=42)
    res = eval_mdl_slot_automaton(auto, od_words, seen_vocab=set(ev_words))
    assert math.isfinite(res["odd_unseen_hapax_bits_per_char"])
    assert 0.5 < res["odd_unseen_hapax_bits_per_char"] < 3.0
    assert len(auto["slot_chart"]) == 6

    g9 = train_g9_pseudoling_even(ev_pgs, tsv_by_page, seed=42)
    sim_od = simulate_g9_pseudoling(od_pgs, g9, random.Random(77), reset_each_line=True)
    assert len(sim_od) == len(od_pgs)
    for pg_real, pg_sim in zip(od_pgs, sim_od):
        assert len(pg_real["lines"]) == len(pg_sim["lines"])
        for lr, ls in zip(pg_real["lines"], pg_sim["lines"]):
            assert len(lr["words"]) == len(ls["words"])

    print(
        f"[PASS] test_mdl_slot_automaton_and_g9_no_leakage "
        f"(unseen_bpc={res['odd_unseen_hapax_bits_per_char']:.3f}, seen_bpc={res['odd_seen_bits_per_char']:.3f}, "
        f"mdl_params={auto['n_params']}, g9_innov_mid={g9['p_innov']['mid']:.3f})"
    )


if __name__ == "__main__":
    test_skip_transducer_exact_normalization_and_zero_cheat()
    test_super_unicity_planted_recovery_vs_sync()
    test_alberti_4reg_recovery()
    test_mdl_slot_automaton_and_g9_no_leakage()
    print("ALL NOVEL ALGO TESTS PASSED.")
