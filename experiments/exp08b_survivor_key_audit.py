"""Experiment 08b: Closed-32 Stationary Key-Convergence & Polytope-Flip Fake-Grammar Audit.

Mathematically controlled cryptanalytic audit of the exp08 survivors alongside POS_CTRL_G7
(k=48 and k=128) and a Core-MI-Matched Zero-Plaintext Markov Null (NEG_CTRL_MARKOV_CORE):
  1. Closed Top-32 Stationary Markov (K=32, NO OTHER sink, exact pi* = pi* A < 1e-12).
  2. Column-Centered Log-Lift Key Convergence (B_even vs B_odd, 500 state permutations -> key_lift_z).
  3. 20 Exact Marginal- & Diagonal-Preserving 2x2 Polytope-Flip Fake Grammars
     (preserving exact stationary pi*, exact diag A[k,k], and near-identical bigram MI).
  4. NEG_CTRL_MARKOV_CORE: 1st-order Markov surrogate over Voynich B peeled symbols (0.039-bit lag-1,
     zero plaintext) to quantify generic core-MI leakage.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import concurrent.futures
import json
import math
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")

from src.voynich_lib import (
    IT_PATH,
    ZL_PATH,
    load_historical_words,
    load_ivtff,
    load_tokens_tsv,
)
from src.voynich_hmm import (
    SegmentBatch,
    build_segment_batch,
    eval_oos_gain,
    fit_emissions_em,
)
from experiments.exp04_bimodal_scribe_benchmark import extract_subcorpus_layout
from experiments.exp07_g7_stateful_cipher_closure import (
    encrypt_planted_g7,
    train_g7_even,
)
from experiments.exp08_homophonic_hmm_40corpora import (
    contract_medieval_abbrev,
    encode_tsv_unglued_batches,
    encode_voynich_granularity,
    strip_accents_base,
    universal_syllabify_word,
)

OUT_PATH = (Path(__file__).resolve().parents[1] / "experiments/exp08b_results.json")
G_WORKERS = min(6, max(1, (os.cpu_count() or 4) - 2))


def build_closed32_stationary(stream: list[str], k_dim: int = 32) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed top-K Markov matrix (no OTHER sink) with exact stationary left eigenvector pi* = pi* A."""
    cnt = Counter(stream)
    top = [u for u, _ in cnt.most_common(k_dim)]
    umap = {u: i for i, u in enumerate(top)}
    ids = [umap.get(u, -1) for u in stream]
    counts = np.full((k_dim, k_dim), 0.05, dtype=np.float64)
    for a, b in zip(ids[:-1], ids[1:]):
        if a >= 0 and b >= 0:
            counts[a, b] += 1.0
    A_fwd = counts / counts.sum(axis=1, keepdims=True)
    pi = np.full(k_dim, 1.0 / k_dim, dtype=np.float64)
    for _ in range(150):
        pi = pi @ A_fwd
        pi /= pi.sum()
    assert np.max(np.abs(pi @ A_fwd - pi)) < 1e-12, "Stationary eigenvector failed to converge"
    A_rev = ((pi[:, None] * A_fwd) / pi[None, :]).T
    A_rev /= A_rev.sum(axis=1, keepdims=True)
    return A_fwd, A_rev, pi


def markov_mi_bits(A: np.ndarray, pi: np.ndarray) -> float:
    """Exact bigram mutual information I(S_t; S_{t+1}) in bits."""
    J = pi[:, None] * A
    nz = J > 0
    return float(np.sum(J[nz] * np.log2(A[nz] / np.broadcast_to(pi[None, :], A.shape)[nz])))


def make_exact_marginal_fakes(
    A_fwd: np.ndarray, pi: np.ndarray, n_fakes: int = 20, n_flips: int = 2500, seed: int = 99
) -> list[tuple[np.ndarray, np.ndarray]]:
    """2x2 off-diagonal polytope flips preserving exact stationary pi*, diag A[k,k], and row/col sums."""
    rng = np.random.default_rng(seed)
    K = A_fwd.shape[0]
    J_base = pi[:, None] * A_fwd
    fakes = []
    for _ in range(n_fakes):
        J = J_base.copy()
        for _fl in range(n_flips):
            # Sample 4 distinct indices so i1 != j1, i1 != j2, i2 != j1, i2 != j2
            i1, i2, j1, j2 = rng.choice(K, size=4, replace=False)
            x = J[i1, j1]
            b = J[i1, j2]
            c = J[i2, j1]
            d = J[i2, j2]
            r1 = x + b
            c1 = x + c
            T = r1 + c + d
            lo = max(0.0, r1 + c1 - T)
            hi = min(r1, c1)
            if hi <= lo + 1e-15:
                continue
            x_new = lo + hi - x
            J[i1, j1] = x_new
            J[i1, j2] = r1 - x_new
            J[i2, j1] = c1 - x_new
            J[i2, j2] = T - r1 - c1 + x_new
        Af = J / pi[:, None]
        Af /= Af.sum(axis=1, keepdims=True)
        assert np.max(np.abs(pi @ Af - pi)) < 1e-11, f"Drift {np.max(np.abs(pi @ Af - pi))}"
        fakes.append((Af, pi))
    return fakes


def column_centered_lift_convergence(
    B_even: np.ndarray,
    B_odd: np.ndarray,
    pi: np.ndarray,
    tr_b: SegmentBatch,
    te_b: SegmentBatch,
    rng: np.random.Generator,
    n_perm: int = 500,
) -> dict:
    """Column-centered log-lift cosine agreement between B_even and B_odd vs 500 state permutations."""
    Be = B_even[0]  # (K, V)
    Bo = B_odd[0]   # (K, V)
    K, V = Be.shape

    counts_v = np.bincount(tr_b.obs[tr_b.mask], minlength=V).astype(np.float64) + np.bincount(
        te_b.obs[te_b.mask], minlength=V
    ).astype(np.float64)
    p_v = (counts_v + 1.0) / (counts_v.sum() + V)

    Le = np.log2((Be + 1e-4) / p_v[None, :])
    Lo = np.log2((Bo + 1e-4) / p_v[None, :])
    Le -= Le.mean(axis=0, keepdims=True)
    Lo -= Lo.mean(axis=0, keepdims=True)

    Le_u = Le / np.maximum(np.linalg.norm(Le, axis=1, keepdims=True), 1e-12)
    Lo_u = Lo / np.maximum(np.linalg.norm(Lo, axis=1, keepdims=True), 1e-12)

    obs_cos = float(np.sum(pi * np.sum(Le_u * Lo_u, axis=1)))
    perms = [float(np.sum(pi * np.sum(Le_u * Lo_u[rng.permutation(K)], axis=1))) for _ in range(n_perm)]
    m_p, sd_p = statistics.mean(perms), max(1e-6, statistics.stdev(perms))
    return {
        "key_lift_obs": round(obs_cos, 4),
        "key_lift_null": round(m_p, 4),
        "key_lift_z": round((obs_cos - m_p) / sd_p, 2),
    }


def build_markov_core_null_batch(bdict_zl_b: dict, rng: random.Random) -> dict:
    """Sample Even & Odd SegmentBatches from a 1st-order Markov chain fit on Voynich Even peeled tokens."""
    tr_real: SegmentBatch = bdict_zl_b["tr"]
    te_real: SegmentBatch = bdict_zl_b["te"]
    V = bdict_zl_b["V"]

    trans: dict[int, list[int]] = defaultdict(list)
    starts: list[int] = []
    for m in range(tr_real.obs.shape[0]):
        L = int(tr_real.lengths[m])
        starts.append(int(tr_real.obs[m, 0]))
        for t in range(L - 1):
            trans[int(tr_real.obs[m, t])].append(int(tr_real.obs[m, t + 1]))

    def sample_like(template: SegmentBatch) -> SegmentBatch:
        seqs = []
        for m in range(template.obs.shape[0]):
            L = int(template.lengths[m])
            cur = rng.choice(starts)
            seq = [cur]
            for _ in range(1, L):
                pool = trans.get(cur)
                cur = rng.choice(pool) if pool else rng.choice(starts)
                seq.append(cur)
            seqs.append(seq)
        return build_segment_batch(seqs, max_len=int(template.obs.shape[1]))

    return {"tr": sample_like(tr_real), "te": sample_like(te_real), "V": V, "C": 1, "K": 32}


_G_BATCHES: dict | None = None
_G_MODELS: dict | None = None


def _init_w(batches: dict, models: dict) -> None:
    global _G_BATCHES, _G_MODELS
    _G_BATCHES = batches
    _G_MODELS = models


def _audit_cell(spec: tuple[str, str, str]) -> dict:
    key, ds_name, gran_label = spec
    assert _G_BATCHES is not None and _G_MODELS is not None
    bdict = _G_BATCHES[ds_name]["U1_PeeledSyllable" if gran_label == "U1" else "U3_MedievalAbbrevStem"]
    tr_b: SegmentBatch = bdict["tr"]
    te_b: SegmentBatch = bdict["te"]
    V = bdict["V"]

    A_fwd, A_rev, pi = _G_MODELS[key][gran_label]
    mi_real = markov_mi_bits(A_fwd, pi)

    B_even, _ = fit_emissions_em(tr_b, A_fwd, pi, V=V, C=1, n_iters=22, n_restarts=4, seed=101)
    B_odd, _ = fit_emissions_em(te_b, A_fwd, pi, V=V, C=1, n_iters=22, n_restarts=4, seed=202)
    gain_fwd, _, _ = eval_oos_gain(te_b, A_fwd, pi, B_even)

    B_rev, _ = fit_emissions_em(tr_b, A_rev, pi, V=V, C=1, n_iters=22, n_restarts=4, seed=101)
    gain_bwd, _, _ = eval_oos_gain(te_b, A_rev, pi, B_rev)

    np_rng = np.random.default_rng(55)
    lift_stats = column_centered_lift_convergence(B_even, B_odd, pi, tr_b, te_b, np_rng, n_perm=500)

    # 20 exact marginal- & diagonal-preserving polytope-flip fake grammars
    fakes = make_exact_marginal_fakes(A_fwd, pi, n_fakes=20, n_flips=2500, seed=77)
    fake_gains = []
    fake_mis = []
    for f_idx, (Af, pif) in enumerate(fakes):
        fake_mis.append(markov_mi_bits(Af, pif))
        Bf, _ = fit_emissions_em(tr_b, Af, pif, V=V, C=1, n_iters=16, n_restarts=1, seed=300 + f_idx)
        gf, _, _ = eval_oos_gain(te_b, Af, pif, Bf)
        fake_gains.append(gf)
    mf, sdf = statistics.mean(fake_gains), max(1e-5, statistics.stdev(fake_gains))

    return {
        "key": key,
        "ds": ds_name,
        "gran": gran_label,
        "gain_fwd": round(gain_fwd, 5),
        "gain_bwd": round(gain_bwd, 5),
        "delta_dir": round(gain_fwd - gain_bwd, 5),
        **lift_stats,
        "mi_real_bits": round(mi_real, 4),
        "mi_fake_mean_bits": round(statistics.mean(fake_mis), 4),
        "fake_grammar_mean": round(mf, 5),
        "fake_grammar_sd": round(sdf, 5),
        "fake_grammar_max": round(max(fake_gains), 5),
        "z_vs_fake_grammar": round((gain_fwd - mf) / sdf, 2),
    }


def main() -> None:
    t0 = time.perf_counter()
    rng = random.Random(20261214)

    zl = load_ivtff(ZL_PATH)
    it = load_ivtff(IT_PATH)
    tsv_rows = load_tokens_tsv("standing_stem")
    tsv_by_page: dict[str, list[str]] = defaultdict(list)
    for r in tsv_rows:
        tsv_by_page[r["page"]].extend(pc for pc in r["layer"].split() if pc)

    audit_keys = [
        "armenian_heratsi_fevers",
        "latin_herbal_egerton747",
        "oldczech_hvezdarstvi",
        "oldczech_herbar",
        "occitan_thesaur_pauvres",
        "northit_bologna_ricettario",
    ]
    models: dict[str, dict] = {}
    for k in audit_keys:
        words = load_historical_words(k, max_words=25000)
        syls = [s for w in words for s in universal_syllabify_word(w, k)][:35000]
        abbs = [contract_medieval_abbrev(strip_accents_base(w)) for w in words if strip_accents_base(w)][:25000]
        models[k] = {
            "U1": build_closed32_stationary(syls, 32),
            "U3": build_closed32_stationary(abbs, 32),
        }

    zl_a_ev, zl_a_od = extract_subcorpus_layout(zl, "A")
    zl_b_ev, zl_b_od = extract_subcorpus_layout(zl, "B")
    it_a_ev, it_a_od = extract_subcorpus_layout(it, "A")
    it_b_ev, it_b_od = extract_subcorpus_layout(it, "B")

    g7_model = train_g7_even(zl_b_ev, tsv_by_page)

    batches = {
        "ZL_CurrierA": encode_voynich_granularity(zl_a_ev, zl_a_od),
        "ZL_CurrierB": encode_voynich_granularity(zl_b_ev, zl_b_od),
        "IT_CurrierA": encode_voynich_granularity(it_a_ev, it_a_od),
        "IT_CurrierB": encode_voynich_granularity(it_b_ev, it_b_od),
        "TSV_StandingStem_B": encode_tsv_unglued_batches(zl_b_ev, zl_b_od, tsv_by_page),
    }

    # Core-MI-matched Zero-Plaintext Markov Null from ZL Currier B Even tokens
    markov_core_u1 = build_markov_core_null_batch(batches["ZL_CurrierB"]["U1_PeeledSyllable"], rng)
    batches["NEG_CTRL_MARKOV_CORE"] = {
        "U1_PeeledSyllable": markov_core_u1,
        "U3_MedievalAbbrevStem": markov_core_u1,
    }

    # Positive Controls (k=48 and k=128) on Currier B layout
    for pk, pl, tk in [
        ("latin_herbal_egerton747", "latin", 128),
        ("northit_bologna_ricettario", "italian", 128),
        ("latin_herbal_egerton747", "latin", 48),
        ("armenian_heratsi_fevers", "latin", 128),
    ]:
        ws = load_historical_words(pk, max_words=25000)
        pe = encrypt_planted_g7(ws, pl, zl_b_ev, g7_model, rng, top_k_syls=tk)
        po = encrypt_planted_g7(ws, pl, zl_b_od, g7_model, rng, top_k_syls=tk)
        batches[f"POS_{pk}_k{tk}"] = encode_voynich_granularity(pe, po)

    specs: list[tuple[str, str, str]] = [
        # Positive Controls
        ("latin_herbal_egerton747", "POS_latin_herbal_egerton747_k128", "U1"),
        ("latin_herbal_egerton747", "POS_latin_herbal_egerton747_k48", "U1"),
        ("northit_bologna_ricettario", "POS_northit_bologna_ricettario_k128", "U1"),
        ("armenian_heratsi_fevers", "POS_armenian_heratsi_fevers_k128", "U1"),
        # Real Voynich survivors
        ("armenian_heratsi_fevers", "ZL_CurrierB", "U1"),
        ("armenian_heratsi_fevers", "IT_CurrierB", "U1"),
        ("armenian_heratsi_fevers", "TSV_StandingStem_B", "U1"),
        ("armenian_heratsi_fevers", "NEG_CTRL_MARKOV_CORE", "U1"),
        ("oldczech_herbar", "ZL_CurrierB", "U3"),
        ("oldczech_herbar", "IT_CurrierB", "U3"),
        ("oldczech_herbar", "TSV_StandingStem_B", "U3"),
        ("oldczech_herbar", "NEG_CTRL_MARKOV_CORE", "U3"),
        ("latin_herbal_egerton747", "ZL_CurrierA", "U1"),
        ("latin_herbal_egerton747", "IT_CurrierA", "U1"),
        ("oldczech_hvezdarstvi", "ZL_CurrierA", "U1"),
        ("oldczech_hvezdarstvi", "IT_CurrierA", "U1"),
        ("occitan_thesaur_pauvres", "ZL_CurrierB", "U1"),
        ("occitan_thesaur_pauvres", "IT_CurrierB", "U1"),
        ("occitan_thesaur_pauvres", "NEG_CTRL_MARKOV_CORE", "U1"),
        ("northit_bologna_ricettario", "ZL_CurrierB", "U1"),
        ("northit_bologna_ricettario", "IT_CurrierB", "U1"),
        ("northit_bologna_ricettario", "NEG_CTRL_MARKOV_CORE", "U1"),
    ]

    print(f"[exp08b] Auditing {len(specs)} Closed-32 cells on {G_WORKERS} workers...", flush=True)
    res_list = []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=G_WORKERS, initializer=_init_w, initargs=(batches, models)
    ) as pool:
        for res in pool.map(_audit_cell, specs):
            res_list.append(res)

    out = {"runtime_sec": round(time.perf_counter() - t0, 2), "cells": res_list}
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== exp08b Closed-32 Key-Convergence & Exact-Marginal Fake-Grammar Audit ===")
    for r in res_list:
        print(
            f"{r['ds']:<32} {r['key']:<26} {r['gran']} | "
            f"gain={r['gain_fwd']:+.4f} dir={r['delta_dir']:+.4f} "
            f"lift_z={r['key_lift_z']:+5.2f} z_fake={r['z_vs_fake_grammar']:+6.2f} "
            f"MI={r['mi_real_bits']:.3f}/{r['mi_fake_mean_bits']:.3f}"
        )


if __name__ == "__main__":
    main()
