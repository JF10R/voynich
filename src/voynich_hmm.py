"""Vectorized segment-batched Scaled Forward-Backward, Baum-Welch EM, and Viterbi engine."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class SegmentBatch:
    obs: np.ndarray      # (M, L_max) int32
    ctx: np.ndarray      # (M, L_max) int32
    lengths: np.ndarray  # (M,) int32
    mask: np.ndarray     # (M, L_max) bool

    @property
    def n_transitions(self) -> int:
        return int(np.maximum(self.lengths - 1, 0).sum())


def build_segment_batch(
    seqs_obs: list[list[int]],
    seqs_ctx: list[list[int]] | None = None,
    max_len: int = 16,
) -> SegmentBatch:
    """Chunk sequences at max_len, drop chunks of length < 2, and pad into dense batch."""
    chunks_o: list[list[int]] = []
    chunks_c: list[list[int]] = []
    for idx, s in enumerate(seqs_obs):
        c_seq = seqs_ctx[idx] if seqs_ctx is not None else [0] * len(s)
        for st in range(0, len(s), max_len):
            sub_o = s[st : st + max_len]
            sub_c = c_seq[st : st + max_len]
            if len(sub_o) >= 2:
                chunks_o.append(sub_o)
                chunks_c.append(sub_c)

    if not chunks_o:
        return SegmentBatch(
            obs=np.zeros((0, 2), dtype=np.int32),
            ctx=np.zeros((0, 2), dtype=np.int32),
            lengths=np.zeros((0,), dtype=np.int32),
            mask=np.zeros((0, 2), dtype=bool),
        )

    m = len(chunks_o)
    l_max = max(len(c) for c in chunks_o)
    obs = np.zeros((m, l_max), dtype=np.int32)
    ctx = np.zeros((m, l_max), dtype=np.int32)
    lengths = np.zeros((m,), dtype=np.int32)
    for i, (co, cc) in enumerate(zip(chunks_o, chunks_c)):
        L = len(co)
        obs[i, :L] = co
        ctx[i, :L] = cc
        lengths[i] = L
    mask = np.arange(l_max)[None, :] < lengths[:, None]
    return SegmentBatch(obs=obs, ctx=ctx, lengths=lengths, mask=mask)


def forward_backward_batch(
    batch: SegmentBatch,
    A: np.ndarray,
    pi: np.ndarray,
    B: np.ndarray,
    collect_stats: bool = False,
) -> tuple[float, np.ndarray | None, np.ndarray | None]:
    """Run exact scaled Forward-Backward across variable-length segment batch.

    Args:
        batch: SegmentBatch of shape (M, L_max)
        A: Transition matrix (K, K), rows sum to 1
        pi: Initial distribution (K,), sums to 1
        B: Emission matrix (C, K, V) or (K, V)
        collect_stats: If True, returns (log2_lik, gamma, emit_counts (C, K, V))
    """
    if batch.obs.shape[0] == 0:
        return 0.0, None, None

    if B.ndim == 2:
        B_3d = B[None, :, :]
    else:
        B_3d = B
    C, K, V = B_3d.shape
    B_cvk = np.ascontiguousarray(B_3d.transpose(0, 2, 1))  # (C, V, K)

    M, L_max = batch.obs.shape
    alpha = np.zeros((M, L_max, K), dtype=np.float64)
    scales = np.ones((M, L_max), dtype=np.float64)
    log2_lik = 0.0

    for t in range(L_max):
        act = t < batch.lengths
        if not act.any():
            break
        prior = np.broadcast_to(pi[None, :], (M, K)) if t == 0 else (alpha[:, t - 1, :] @ A)
        emit = B_cvk[batch.ctx[:, t], batch.obs[:, t], :]
        p = prior * emit
        s = p.sum(axis=1)
        safe_s = np.where(act, np.maximum(s, 1e-300), 1.0)
        alpha[act, t, :] = p[act] / safe_s[act, None]
        if (~act).any() and t > 0:
            alpha[~act, t, :] = alpha[~act, t - 1, :]
        scales[:, t] = safe_s
        log2_lik += float(np.log2(safe_s[act]).sum())

    if not collect_stats:
        return log2_lik, None, None

    beta = np.ones((M, L_max, K), dtype=np.float64)
    for t in range(L_max - 2, -1, -1):
        act_next = (t + 1) < batch.lengths
        if not act_next.any():
            continue
        emit_next = B_cvk[batch.ctx[act_next, t + 1], batch.obs[act_next, t + 1], :]
        msg = (emit_next * beta[act_next, t + 1, :]) @ A.T
        beta[act_next, t, :] = msg / scales[act_next, t + 1, None]

    gamma = alpha * beta
    gamma *= batch.mask[:, :, None]
    gsum = np.maximum(gamma.sum(axis=2, keepdims=True), 1e-300)
    gamma = np.where(batch.mask[:, :, None], gamma / gsum, 0.0)

    counts_flat = np.zeros((C * V, K), dtype=np.float64)
    flat_idx = batch.ctx[batch.mask] * V + batch.obs[batch.mask]
    np.add.at(counts_flat, flat_idx, gamma[batch.mask])
    emit_counts = counts_flat.reshape(C, V, K).transpose(0, 2, 1)
    return log2_lik, gamma, emit_counts


def fit_emissions_em(
    train_batch: SegmentBatch,
    A: np.ndarray,
    pi: np.ndarray,
    V: int,
    C: int = 1,
    n_iters: int = 25,
    n_restarts: int = 2,
    alpha_prior: float = 0.1,
    ctx_shrink_tau: float = 5.0,
    seed: int = 42,
) -> tuple[np.ndarray, list[float]]:
    """Learn emission matrix B (C, K, V) on train_batch with fixed (A, pi)."""
    K = A.shape[0]
    np_rng = np.random.default_rng(seed)
    best_B = None
    best_ll = -1e30
    best_hist: list[float] = []

    for _ in range(n_restarts):
        # Jittered Dirichlet initialization around uniform
        B = np_rng.dirichlet(np.full(V, 10.0), size=(C, K)).astype(np.float64)
        hist: list[float] = []
        for _it in range(n_iters):
            ll, _, counts = forward_backward_batch(train_batch, A, pi, B, collect_stats=True)
            hist.append(ll)
            assert counts is not None
            if C == 1:
                num = counts + alpha_prior
                B = num / num.sum(axis=2, keepdims=True)
            else:
                glob = counts.sum(axis=0) + alpha_prior  # (K, V)
                B_bar = glob / glob.sum(axis=1, keepdims=True)
                # Empirical Bayes shrinkage toward global B_bar across contexts
                num = counts + ctx_shrink_tau * B_bar[None, :, :] + (alpha_prior * 0.1)
                B = num / num.sum(axis=2, keepdims=True)
        ll_final, _, _ = forward_backward_batch(train_batch, A, pi, B, collect_stats=False)
        hist.append(ll_final)
        if ll_final > best_ll:
            best_ll = ll_final
            best_B = B
            best_hist = hist

    assert best_B is not None
    return best_B, best_hist


def eval_oos_gain(
    test_batch: SegmentBatch,
    A: np.ndarray,
    pi: np.ndarray,
    B: np.ndarray,
) -> tuple[float, float, float]:
    """Evaluate held-out transition bit-gain over an independent (unigram-only) state baseline."""
    n_tr = max(1, test_batch.n_transitions)
    ll_trans, _, _ = forward_backward_batch(test_batch, A, pi, B, collect_stats=False)
    K = A.shape[0]
    A_indep = np.broadcast_to(pi[None, :], (K, K))
    ll_indep, _, _ = forward_backward_batch(test_batch, A_indep, pi, B, collect_stats=False)
    return (ll_trans - ll_indep) / n_tr, ll_trans / n_tr, ll_indep / n_tr


def viterbi_decode_batch(
    batch: SegmentBatch,
    A: np.ndarray,
    pi: np.ndarray,
    B: np.ndarray,
) -> list[list[int]]:
    """Exact Viterbi MAP hidden-state decoding per variable-length segment."""
    if batch.obs.shape[0] == 0:
        return []
    B_3d = B[None, :, :] if B.ndim == 2 else B
    B_cvk = np.ascontiguousarray(B_3d.transpose(0, 2, 1))
    logA = np.log2(np.maximum(A, 1e-300))
    logPi = np.log2(np.maximum(pi, 1e-300))
    logB = np.log2(np.maximum(B_cvk, 1e-300))

    M, L_max = batch.obs.shape
    K = A.shape[0]
    dp = np.full((M, L_max, K), -1e18, dtype=np.float64)
    back = np.zeros((M, L_max, K), dtype=np.int32)

    dp[:, 0, :] = logPi[None, :] + logB[batch.ctx[:, 0], batch.obs[:, 0], :]
    for t in range(1, L_max):
        act = t < batch.lengths
        if not act.any():
            break
        scores = dp[:, t - 1, :, None] + logA[None, :, :]  # (M, K_prev, K_cur)
        best_prev = np.argmax(scores, axis=1)
        best_val = np.take_along_axis(scores, best_prev[:, None, :], axis=1)[:, 0, :]
        emit = logB[batch.ctx[:, t], batch.obs[:, t], :]
        dp[act, t, :] = best_val[act] + emit[act]
        back[act, t, :] = best_prev[act]

    paths: list[list[int]] = []
    for m in range(M):
        L = int(batch.lengths[m])
        path = [0] * L
        cur = int(np.argmax(dp[m, L - 1, :]))
        path[L - 1] = cur
        for t in range(L - 1, 0, -1):
            cur = int(back[m, t, cur])
            path[t - 1] = cur
        paths.append(path)
    return paths
