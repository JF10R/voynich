"""Exact brute-force and planted-cipher unit tests for src/voynich_hmm.py."""

from __future__ import annotations

import itertools
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")

from src.voynich_lib import load_control_words
from src.voynich_hmm import (
    build_segment_batch,
    eval_oos_gain,
    fit_emissions_em,
    forward_backward_batch,
    viterbi_decode_batch,
)


def test_exact_bruteforce() -> None:
    rng = np.random.default_rng(7)
    K, V, C = 3, 4, 2
    A = rng.dirichlet(np.ones(K), size=K)
    pi = rng.dirichlet(np.ones(K))
    B = rng.dirichlet(np.ones(V), size=(C, K))

    seqs_o = [[0, 1], [2, 3, 1], [1, 0, 2, 3], [3, 2, 1, 0, 2], [0, 3, 2]]
    seqs_c = [[0, 1], [1, 0, 1], [0, 0, 1, 0], [1, 1, 0, 1, 0], [0, 1, 0]]
    batch = build_segment_batch(seqs_o, seqs_c, max_len=16)

    ll_batched, gamma_batched, counts_batched = forward_backward_batch(
        batch, A, pi, B, collect_stats=True
    )
    assert gamma_batched is not None and counts_batched is not None

    ll_bf = 0.0
    for m, (so, sc) in enumerate(zip(seqs_o, seqs_c)):
        L = len(so)
        path_probs = []
        paths = list(itertools.product(range(K), repeat=L))
        for p in paths:
            prob = pi[p[0]] * B[sc[0], p[0], so[0]]
            for t in range(1, L):
                prob *= A[p[t - 1], p[t]] * B[sc[t], p[t], so[t]]
            path_probs.append(prob)
        tot_p = sum(path_probs)
        ll_bf += math.log2(tot_p)
        for t in range(L):
            for k in range(K):
                post = sum(prob for p, prob in zip(paths, path_probs) if p[t] == k) / tot_p
                assert abs(gamma_batched[m, t, k] - post) < 1e-10, (m, t, k)

    assert abs(ll_batched - ll_bf) < 1e-10, (ll_batched, ll_bf)
    assert abs(counts_batched.sum() - sum(len(s) for s in seqs_o)) < 1e-9


def test_em_monotonic_and_planted_cipher() -> None:
    words = load_control_words("latin", max_words=8000)
    alpha = sorted({c for w in words for c in w if "a" <= c <= "z"})[:24]
    amap = {c: i for i, c in enumerate(alpha)}
    K, V = len(alpha), 72
    seqs_s = [[amap[c] for c in w if c in amap] for w in words]
    seqs_s = [s for s in seqs_s if len(s) >= 3]

    tr_s, te_s = seqs_s[:2000], seqs_s[2000:4000]
    counts = np.full((K, K), 0.5)
    for s in tr_s:
        for a, b in zip(s[:-1], s[1:]):
            counts[a, b] += 1.0
    A = counts / counts.sum(axis=1, keepdims=True)
    pi = np.bincount([x for s in tr_s for x in s], minlength=K).astype(float) + 0.5
    pi /= pi.sum()

    rng = np.random.default_rng(19)
    train_seqs = [[s_i * 3 + int(rng.integers(0, 3)) for s_i in s] for s in tr_s]
    test_seqs = [[s_i * 3 + int(rng.integers(0, 3)) for s_i in s] for s in te_s]

    flat_tr = [x for s in train_seqs for x in s]
    rng.shuffle(flat_tr)
    shuf_train = []
    ptr = 0
    for s in train_seqs:
        shuf_train.append(flat_tr[ptr : ptr + len(s)])
        ptr += len(s)

    flat_te = [x for s in test_seqs for x in s]
    rng.shuffle(flat_te)
    shuf_test = []
    ptr = 0
    for s in test_seqs:
        shuf_test.append(flat_te[ptr : ptr + len(s)])
        ptr += len(s)

    train_b = build_segment_batch(train_seqs)
    test_b = build_segment_batch(test_seqs)
    shuf_tr_b = build_segment_batch(shuf_train)
    shuf_te_b = build_segment_batch(shuf_test)

    B_learned, hist = fit_emissions_em(train_b, A, pi, V=V, C=1, n_iters=25, n_restarts=3, seed=5)
    for a, b in zip(hist[:-1], hist[1:]):
        assert b >= a - 1e-8, f"EM decreased: {a} -> {b}"

    B_shuf, _ = fit_emissions_em(shuf_tr_b, A, pi, V=V, C=1, n_iters=25, n_restarts=2, seed=5)
    gain_fwd, _, _ = eval_oos_gain(test_b, A, pi, B_learned)
    gain_shuf_eval, _, _ = eval_oos_gain(shuf_te_b, A, pi, B_learned)
    gain_shuf_retrain, _, _ = eval_oos_gain(shuf_te_b, A, pi, B_shuf)

    A_rev = ((pi[:, None] * A) / pi[None, :]).T
    A_rev /= A_rev.sum(axis=1, keepdims=True)
    B_rev, _ = fit_emissions_em(train_b, A_rev, pi, V=V, C=1, n_iters=25, n_restarts=3, seed=5)
    gain_bwd, _, _ = eval_oos_gain(test_b, A_rev, pi, B_rev)

    paths = viterbi_decode_batch(test_b, A, pi, B_learned)
    assert len(paths) == len(test_seqs) and len(paths[0]) == len(test_seqs[0])

    assert gain_fwd > 0.15, f"Expected >0.15 bit, got {gain_fwd}"
    assert gain_shuf_eval < 0.02, f"Expected <0.02 on shuffled eval, got {gain_shuf_eval}"
    assert gain_shuf_retrain < 0.02, f"Expected <0.02 on retrained shuffled, got {gain_shuf_retrain}"
    assert (gain_fwd - gain_bwd) > 0.03, f"Expected fwd>bwd arrow, got {gain_fwd} vs {gain_bwd}"
    print(
        f"OK: BruteForce<1e-10, EM monotonic, Planted OOS={gain_fwd:.4f} bit "
        f"(shuf_eval={gain_shuf_eval:+.4f}, shuf_em={gain_shuf_retrain:+.4f}, fwd-bwd={gain_fwd-gain_bwd:+.4f})"
    )


if __name__ == "__main__":
    test_exact_bruteforce()
    test_em_monotonic_and_planted_cipher()
