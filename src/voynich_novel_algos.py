"""Novel super-unicity cipher solvers, MDL slot-lattice grammar, and G9 pseudo-linguistic generator.

Implements:
  - Stationary eigenvector solver & 28D morpho-graphical feature tying
  - Engine A1: Seam-purged multi-lag Skip-PPMI + GPU Entropic Gromov-Wasserstein OT
  - Engine A2: Strictly normalized GPU Asynchronous Skip-Null & 2-Step Contraction
               Feature-Factored Transducer (`fit_skip_contraction_transducer_gpu`)
  - Engine A3: Gallows-stripped 4-register Alberti encoder & Cyclic Volvelle Rotor-R solver
  - Engine B1: Unsupervised MDL 6-Layer Slot-Lattice Automaton (zero hand-crafted rules)
  - Engine B2: G9_PseudoLing_HPYP_Automaton (8-state cadence HMM + crystallized core + slot tail)
               & fixed G8b stateful homophonic cipher baseline
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from typing import Callable

import numpy as np
import torch

from src.voynich_lib import (
    GLYPH_RE,
    extract_gallows,
    fast_edit_le2,
    peel_skeleton,
    split_parts,
    tokenize_glyphs,
)
from src.voynich_gpu_solver import get_device


def compute_stationary_dist(P2: torch.Tensor, n_iter: int = 120) -> torch.Tensor:
    """Compute exact left stationary eigenvector q_stat satisfying q_stat @ P2 == q_stat."""
    M = P2.shape[0]
    P_dp = P2.to(torch.float64)
    P_dp = P_dp / torch.clamp(P_dp.sum(dim=1, keepdim=True), min=1e-15)
    q_s = torch.full((M,), 1.0 / M, device=P2.device, dtype=torch.float64)
    for _ in range(n_iter):
        q_s = torch.matmul(q_s, P_dp)
        q_s = torch.clamp(q_s, min=1e-12)
        q_s = q_s / q_s.sum()
    return q_s.to(P2.dtype)


def _split_tok_core_end(tok: str) -> tuple[str, str]:
    if "|" in tok:
        c, e = tok.split("|", 1)
        return c, e
    _, c, e = split_parts(tok)
    return c, e


def build_morpho_feature_matrix(vocab_tokens: list[str]) -> np.ndarray:
    """Build L2-normalized 28D morpho-graphical feature vectors for cipher symbols."""
    V = len(vocab_tokens)
    Phi = np.zeros((V, 28), dtype=np.float32)
    for i, tok in enumerate(vocab_tokens):
        c_part, e_part = _split_tok_core_end(tok)
        c_clean = "" if c_part == "-" else c_part
        e_clean = "" if e_part == "-" else e_part
        full = c_clean + e_clean

        # 1. Gallows class one-hot (0..4: k, t, p, f, none)
        if "k" in c_clean or "B_k" in c_clean:
            Phi[i, 0] = 1.0
        elif "t" in c_clean or "B_t" in c_clean:
            Phi[i, 1] = 1.0
        elif "p" in c_clean or "B_p" in c_clean:
            Phi[i, 2] = 1.0
        elif "f" in c_clean or "B_f" in c_clean:
            Phi[i, 3] = 1.0
        else:
            Phi[i, 4] = 1.0

        # 2. Bench class (5..8: ch/B, sh/S, gallows+h, none)
        if any(x in c_clean for x in ("B_k", "B_t", "B_p", "B_f", "ckh", "cth", "cph", "cfh")):
            Phi[i, 7] = 1.0
        elif "S" in c_clean or "sh" in c_clean:
            Phi[i, 6] = 1.0
        elif "B" in c_clean or "ch" in c_clean:
            Phi[i, 5] = 1.0
        else:
            Phi[i, 8] = 1.0

        # 3. Vowel / minim profile (9..14: o, a, e, ee, i/I, ii)
        if "o" in full:
            Phi[i, 9] = 1.0
        if "a" in full:
            Phi[i, 10] = 1.0
        if "ee" in full:
            Phi[i, 12] = 1.0
        elif "e" in full:
            Phi[i, 11] = 1.0
        if "ii" in full or full.count("I") >= 2:
            Phi[i, 14] = 1.0
        elif "i" in full or "I" in full:
            Phi[i, 13] = 1.0

        # 4. Ending class (15..23: y_only, dy, ey, in/In, r, l, m/M, s, none)
        if e_clean.endswith("dy"):
            Phi[i, 16] = 1.0
        elif e_clean.endswith("ey"):
            Phi[i, 17] = 1.0
        elif e_clean.endswith("y"):
            Phi[i, 15] = 1.0
        elif "in" in e_clean or "In" in e_clean:
            Phi[i, 18] = 1.0
        elif e_clean.endswith("r"):
            Phi[i, 19] = 1.0
        elif e_clean.endswith("l"):
            Phi[i, 20] = 1.0
        elif e_clean.endswith(("m", "M")):
            Phi[i, 21] = 1.0
        elif e_clean.endswith("s"):
            Phi[i, 22] = 1.0
        else:
            Phi[i, 23] = 1.0

        # 5. Length & start structure (24..27)
        L = max(1, len(full))
        if L == 1:
            Phi[i, 24] = 1.0
        elif L <= 3:
            Phi[i, 25] = 1.0
        else:
            Phi[i, 26] = 1.0
        if full and full[0] in ("o", "a", "e", "i", "I"):
            Phi[i, 27] = 1.0

        norm = float(np.linalg.norm(Phi[i]))
        if norm > 1e-8:
            Phi[i] /= norm
    return Phi


def _orthonormal_feature_basis(Phi: np.ndarray, device: torch.device) -> torch.Tensor:
    """Return orthonormal column basis Q_phi (V, r) spanning Phi."""
    U, s, _ = np.linalg.svd(Phi.astype(np.float64), full_matrices=False)
    keep = s > 1e-4
    Q_np = U[:, keep] if np.any(keep) else U[:, :1]
    return torch.tensor(Q_np.astype(np.float32), device=device)


def build_skip_ppmi_geometry(
    segments: list[list[int]],
    n_types: int,
    vocab_tokens: list[str] | None = None,
    purge_seam: bool = True,
    max_rank: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute seam-purged multi-lag Skip-PPMI spectral geometry (D, Psi).

    `max_rank` truncates the SVD (default 20 keeps exp15 GW geometry unchanged)."""
    lag_weights = {1: 0.35, 2: 0.30, 3: 0.20, 4: 0.15}
    C_lags = {d: np.zeros((n_types, n_types), dtype=np.float64) for d in lag_weights}

    # Also collect boundary character pair lifts for seam purging
    char_l: Counter[str] = Counter()
    char_r: Counter[str] = Counter()
    char_lr: Counter[tuple[str, str]] = Counter()
    tot_adj = 0

    for seg in segments:
        clean = [v for v in seg if 0 <= v < n_types]
        L = len(clean)
        for i in range(L):
            va = clean[i]
            for d in lag_weights:
                if i + d < L:
                    vb = clean[i + d]
                    C_lags[d][va, vb] += 0.5
                    C_lags[d][vb, va] += 0.5
            if i + 1 < L and purge_seam and vocab_tokens is not None:
                vb = clean[i + 1]
                wa = vocab_tokens[va].replace("|", "").replace("-", "") or "a"
                wb = vocab_tokens[vb].replace("|", "").replace("-", "") or "a"
                cl, cr = wa[-1], wb[0]
                char_l[cl] += 1
                char_r[cr] += 1
                char_lr[(cl, cr)] += 1
                tot_adj += 1

    if purge_seam and vocab_tokens is not None and tot_adj > 0:
        cores = [_split_tok_core_end(t)[0] for t in vocab_tokens]
        first_c = [(t.replace("|", "").replace("-", "") or "a")[0] for t in vocab_tokens]
        last_c = [(t.replace("|", "").replace("-", "") or "a")[-1] for t in vocab_tokens]
        # Downweight adjacent micro-echo (edit<=1) pairs at lag 1
        for a in range(n_types):
            ca = cores[a]
            for b in range(a + 1, n_types):
                if fast_edit_le2(ca, cores[b]) <= 1:
                    C_lags[1][a, b] *= 0.35
                    C_lags[1][b, a] *= 0.35

        # Subtract positive rank-1 character seam lift at lag 1
        c1_sum = float(C_lags[1].sum())
        if c1_sum > 0:
            p_marg = (C_lags[1].sum(axis=1) + 1.0) / (c1_sum + n_types)
            lift_mat = np.ones((n_types, n_types), dtype=np.float64)
            for a in range(n_types):
                la = last_c[a]
                pla = char_l.get(la, 0) / tot_adj
                for b in range(n_types):
                    rb = first_c[b]
                    prb = char_r.get(rb, 0) / tot_adj
                    if pla > 0 and prb > 0:
                        plift = (char_lr.get((la, rb), 0) / tot_adj) / (pla * prb)
                        if plift > 1.05:
                            lift_mat[a, b] = plift - 1.0
                        else:
                            lift_mat[a, b] = 0.0
                    else:
                        lift_mat[a, b] = 0.0
            sym_excess = 0.5 * (lift_mat + lift_mat.T) * (np.outer(p_marg, p_marg) * c1_sum)
            C_lags[1] = np.maximum(0.0, C_lags[1] - 0.35 * sym_excess)

    C_tot = np.zeros((n_types, n_types), dtype=np.float64)
    for d, w in lag_weights.items():
        C_tot += w * C_lags[d]
    np.fill_diagonal(C_tot, 0.0)

    tot_mass = float(C_tot.sum())
    if tot_mass <= 1e-9:
        D = np.ones((n_types, n_types), dtype=np.float32) - np.eye(n_types, dtype=np.float32)
        Psi = np.zeros((n_types, min(8, n_types)), dtype=np.float32)
        return D, Psi

    P_ij = C_tot / tot_mass
    P_i = P_ij.sum(axis=1)
    eps_pmi = 0.20 / max(1, n_types * n_types)
    denom = np.outer(P_i, P_i) + eps_pmi
    pmi = np.log((P_ij + eps_pmi) / denom)
    S = np.maximum(0.0, 0.5 * (pmi + pmi.T))

    U, sig, _ = np.linalg.svd(S, full_matrices=False)
    r = min(max_rank, max(1, n_types - 1), len(sig))
    Psi = U[:, :r] * np.sqrt(np.maximum(sig[:r], 0.0))[None, :]

    # Contrast-stretched normalized cosine/Euclidean relational distance matrix D in [0, 1]
    norms = np.linalg.norm(Psi, axis=1, keepdims=True)
    Psi_n = np.divide(Psi, np.maximum(norms, 1e-8))
    cos_sim = np.clip(Psi_n @ Psi_n.T, -1.0, 1.0)
    D = np.sqrt(np.maximum(0.0, 2.0 * (1.0 - cos_sim))) * 0.5
    np.fill_diagonal(D, 0.0)
    pos = D[D > 1e-8]
    if pos.size > 0:
        dmin = float(np.min(pos))
        p95 = float(np.percentile(pos, 95))
        D = np.clip((D - dmin) / max(1e-6, p95 - dmin), 0.0, 1.0)
        np.fill_diagonal(D, 0.0)
    return D.astype(np.float32), Psi.astype(np.float32)


def _sinkhorn_log_batch(
    logits: torch.Tensor,
    log_p: torch.Tensor,
    log_q: torch.Tensor,
    n_iters: int = 20,
) -> torch.Tensor:
    """Log-domain Sinkhorn-Knopp returning transport coupling T of shape (B, V, M) summing to 1."""
    log_T = logits
    lp = log_p.view(1, -1, 1) if log_p.ndim == 1 else log_p.unsqueeze(-1)
    lq = log_q.view(1, 1, -1) if log_q.ndim == 1 else log_q.unsqueeze(1)
    for _ in range(n_iters):
        log_T = log_T - torch.logsumexp(log_T, dim=2, keepdim=True) + lp
        log_T = log_T - torch.logsumexp(log_T, dim=1, keepdim=True) + lq
    T = torch.exp(log_T)
    T = T / torch.clamp(T.sum(dim=(1, 2), keepdim=True), min=1e-12)
    return T


def spectral_gw_homophone_align(
    tr_segs: list[list[int]],
    v_types: int,
    vocab_tokens: list[str],
    unit_stream_ids: list[int],
    m_units: int,
    q_stat_np: np.ndarray,
    n_starts: int = 8,
    purge_seam: bool = True,
    device: torch.device | None = None,
) -> np.ndarray:
    """Align cipher relational geometry D_V to target language D_U via Entropic Gromov-Wasserstein OT."""
    dev = device or get_device()
    D_V_np, Psi_V_np = build_skip_ppmi_geometry(tr_segs, v_types, vocab_tokens=vocab_tokens, purge_seam=purge_seam)

    # Chunk unit_stream_ids into segments of length 10 matching line spans
    u_segs = [unit_stream_ids[i : i + 10] for i in range(0, len(unit_stream_ids) - 1, 10)]
    D_U_np, Psi_U_np = build_skip_ppmi_geometry(u_segs, m_units, vocab_tokens=None, purge_seam=False)

    c1 = np.full(v_types, 1e-4, dtype=np.float64)
    for seg in tr_segs:
        for v in seg:
            if 0 <= v < v_types:
                c1[v] += 1.0
    p_v_np = np.maximum(c1 / c1.sum(), 1e-5)
    p_v_np /= p_v_np.sum()

    q_np = np.maximum(np.asarray(q_stat_np, dtype=np.float64), 1e-6)
    q_np /= q_np.sum()

    D_V = torch.tensor(D_V_np, device=dev, dtype=torch.float32)
    D_U = torch.tensor(D_U_np, device=dev, dtype=torch.float32)
    p_v = torch.tensor(p_v_np.astype(np.float32), device=dev)
    q_t = torch.tensor(q_np.astype(np.float32), device=dev)
    log_p = torch.log(p_v)
    log_q = torch.log(q_t)

    const_C = (torch.matmul(D_V * D_V, p_v)).unsqueeze(1) + (torch.matmul(D_U * D_U, q_t)).unsqueeze(0)

    k_sub = min(8, Psi_V_np.shape[1], Psi_U_np.shape[1])
    Psi_V8 = torch.tensor(Psi_V_np[:, :k_sub], device=dev, dtype=torch.float32)
    Psi_U8 = torch.tensor(Psi_U_np[:, :k_sub], device=dev, dtype=torch.float32)

    S_b = max(1, n_starts)
    init_logits = torch.zeros((S_b, v_types, m_units), device=dev, dtype=torch.float32)
    # Start 0: Zipf rank-monotone soft coupling
    v_rk = torch.argsort(torch.argsort(p_v, descending=True)).float() / max(1, v_types - 1)
    u_rk = torch.argsort(torch.argsort(q_t, descending=True)).float() / max(1, m_units - 1)
    init_logits[0] = -((v_rk.unsqueeze(1) - u_rk.unsqueeze(0)) ** 2) / 0.08

    # Starts 1..S_b-1: Random orthogonal Procrustes alignments in spectral subspace
    gen = torch.Generator(device=dev)
    gen.manual_seed(2026)
    for s in range(1, S_b):
        G = torch.randn((k_sub, k_sub), device=dev, generator=gen, dtype=torch.float32)
        Q_rot, _ = torch.linalg.qr(G)
        proj = torch.matmul(Psi_V8, Q_rot)
        dist2 = ((proj.unsqueeze(1) - Psi_U8.unsqueeze(0)) ** 2).sum(dim=-1)
        init_logits[s] = -dist2 / 0.5

    with torch.no_grad():
        T = _sinkhorn_log_batch(init_logits, log_p, log_q, n_iters=14)
        eps_sched = np.geomspace(0.03, 0.005, 30)
        for eps in eps_sched:
            cross = torch.einsum("vw,swm,mn->svn", D_V, T, D_U)
            logits = (2.0 * cross - const_C.unsqueeze(0)) / float(eps)
            T = _sinkhorn_log_batch(logits, log_p, log_q, n_iters=20)

        cross_f = torch.einsum("vw,swm,mn->svn", D_V, T, D_U)
        losses = torch.sum((const_C.unsqueeze(0) - 2.0 * cross_f) * T, dim=(1, 2))
        best_s = int(torch.argmin(losses).item())
        T_best = T[best_s].detach().cpu().numpy().astype(np.float64)

    B_gw = T_best / np.maximum(q_np[None, :], 1e-12)
    B_gw = np.maximum(B_gw, 1e-6)
    B_gw /= np.maximum(B_gw.sum(axis=0, keepdims=True), 1e-12)
    return B_gw


def pack_ctx_segments_gpu(
    segments: list[list[int]],
    ctx_segments: list[list[int]] | None,
    v_types: int,
    c_types: int = 1,
    device: torch.device | None = None,
) -> dict:
    """Split -1 OOV gaps into contiguous len>=2 segments with matching contexts on GPU."""
    dev = device or get_device()
    valid_obs: list[list[int]] = []
    valid_ctx: list[list[int]] = []
    c1 = np.full(v_types, 1e-4, dtype=np.float64)
    c1_ctx = np.full((c_types, v_types), 1e-4, dtype=np.float64)

    for idx, seg in enumerate(segments):
        c_seg = ctx_segments[idx] if ctx_segments is not None else [0] * len(seg)
        cur_o: list[int] = []
        cur_c: list[int] = []
        for v, c in zip(seg, c_seg):
            if 0 <= v < v_types:
                cc = int(c) if 0 <= c < c_types else 0
                c1[v] += 1.0
                c1_ctx[cc, v] += 1.0
                cur_o.append(int(v))
                cur_c.append(cc)
            else:
                if len(cur_o) >= 2:
                    valid_obs.append(cur_o)
                    valid_ctx.append(cur_c)
                cur_o, cur_c = [], []
        if len(cur_o) >= 2:
            valid_obs.append(cur_o)
            valid_ctx.append(cur_c)

    p_v = c1 / c1.sum()
    p_v = np.maximum(p_v, 1e-6)
    p_v /= p_v.sum()

    p_v_ctx = c1_ctx / np.maximum(c1_ctx.sum(axis=1, keepdims=True), 1e-12)
    p_v_ctx = 0.90 * p_v_ctx + 0.10 * p_v[None, :]
    p_v_ctx = np.maximum(p_v_ctx, 1e-6)
    p_v_ctx /= p_v_ctx.sum(axis=1, keepdims=True)

    if valid_obs:
        N = len(valid_obs)
        L_max = max(len(s) for s in valid_obs)
        obs = np.zeros((N, L_max), dtype=np.int64)
        ctx = np.zeros((N, L_max), dtype=np.int64)
        lens = np.zeros(N, dtype=np.int64)
        for i, (so, sc) in enumerate(zip(valid_obs, valid_ctx)):
            L = len(so)
            obs[i, :L] = so
            ctx[i, :L] = sc
            lens[i] = L
        obs_t = torch.tensor(obs, device=dev, dtype=torch.long)
        ctx_t = torch.tensor(ctx, device=dev, dtype=torch.long)
        lens_t = torch.tensor(lens, device=dev, dtype=torch.long)
        mask_t = torch.arange(L_max, device=dev).unsqueeze(0) < lens_t.unsqueeze(1)
        n_tokens = int(mask_t.sum().item())
    else:
        N, L_max, n_tokens = 0, 0, 0
        obs_t = torch.zeros((0, 2), device=dev, dtype=torch.long)
        ctx_t = torch.zeros((0, 2), device=dev, dtype=torch.long)
        lens_t = torch.zeros((0,), device=dev, dtype=torch.long)
        mask_t = torch.zeros((0, 2), device=dev, dtype=torch.bool)

    return {
        "V": v_types,
        "C": c_types,
        "N": N,
        "L_max": L_max,
        "n_tokens": n_tokens,
        "valid_obs": valid_obs,
        "valid_ctx": valid_ctx,
        "obs_t": obs_t,
        "ctx_t": ctx_t,
        "lens_t": lens_t,
        "mask_t": mask_t,
        "p_v_np": p_v.astype(np.float32),
        "p_v": torch.tensor(p_v.astype(np.float32), device=dev),
        "p_v_ctx_np": p_v_ctx.astype(np.float32),
        "p_v_ctx": torch.tensor(p_v_ctx.astype(np.float32), device=dev),
        "device": dev,
    }


def _sinkhorn_mstep_ctx(
    C1_cvu: torch.Tensor,
    p_v_ctx: torch.Tensor,
    q_stat: torch.Tensor,
    Q_phi: torch.Tensor | None,
    use_feature_tying: bool,
    emit_smooth: float = 0.08,
    sinkhorn_temp: float = 0.78,
    q_floor: float = 0.08,
    use_sinkhorn: bool = True,
) -> torch.Tensor:
    """Regularized Sinkhorn (channel-1 marginal) + optional morpho-feature tying producing B1 (R, C, V, M)."""
    R, C, V, M = C1_cvu.shape
    B_out = torch.empty_like(C1_cvu)
    log_q = torch.log(torch.clamp(q_stat, min=1e-12))

    for c in range(C):
        Cc = C1_cvu[:, c, :, :]  # (R, V, M)
        pvc = p_v_ctx[c]  # (V,)
        mass = torch.clamp(Cc.sum(dim=(1, 2), keepdim=True), min=1.0)
        C_reg = Cc + (emit_smooth * mass) * pvc.view(1, V, 1) * q_stat.view(1, 1, M)

        # Infer Channel-1's own row marginal per restart so B_null can isolate nulls cleanly
        p_c1 = C_reg.sum(dim=2)
        p_c1 = p_c1 / torch.clamp(p_c1.sum(dim=1, keepdim=True), min=1e-12)
        p_row = 0.85 * p_c1 + 0.15 * pvc.unsqueeze(0)
        p_row = torch.clamp(p_row, min=1e-6)
        p_row = p_row / p_row.sum(dim=1, keepdim=True)
        log_pr = torch.log(p_row)

        if use_feature_tying and Q_phi is not None:
            log_b = torch.log(torch.clamp(C_reg, min=1e-9))
            proj_v = torch.einsum("vk,krm->rvm", Q_phi, torch.einsum("vk,rvm->krm", Q_phi, log_b))
            feat_logits = proj_v + log_pr.unsqueeze(-1)
            B_feat = torch.softmax(feat_logits, dim=1)
            C_emp = C_reg / torch.clamp(C_reg.sum(dim=1, keepdim=True), min=1e-12)
            B_mix = 0.95 * C_emp + 0.05 * B_feat
            C_reg = B_mix * mass * q_stat.view(1, 1, M)

        if use_sinkhorn:
            log_c = torch.log(torch.clamp(C_reg, min=1e-7)) * sinkhorn_temp
            Q_plan = _sinkhorn_log_batch(log_c, log_pr, log_q, n_iters=6)  # (R, V, M)
            Q_cond = Q_plan / torch.clamp(Q_plan.sum(dim=2, keepdim=True), min=1e-12)
            B_c = (p_row.unsqueeze(-1) * ((1.0 - q_floor) * Q_cond + q_floor * q_stat.view(1, 1, M))) / q_stat.view(1, 1, M)
        else:
            B_c = C_reg
        B_c = B_c / torch.clamp(B_c.sum(dim=1, keepdim=True), min=1e-12)
        B_out[:, c, :, :] = B_c

    return B_out


def _run_skip_pt_mcmc_gpu(
    packed_train: dict,
    P2: torch.Tensor,
    q_stat: torch.Tensor,
    max_null: float,
    max_contract: float,
    Q_phi: torch.Tensor | None = None,
    n_chains: int = 128,
    n_steps: int = 1500,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Discrete Skip-Null & Contraction GPU PT-MCMC warm-start breaking homophony symmetry."""
    dev = packed_train["device"]
    V = packed_train["V"]
    M = P2.shape[0]
    C_ch = n_chains
    p_v = packed_train["p_v"]
    valid_obs = packed_train["valid_obs"]

    c2: Counter[tuple[int, int]] = Counter()
    c3: Counter[tuple[int, int, int]] = Counter()
    for seg in valid_obs:
        for a, b in zip(seg[:-1], seg[1:]):
            c2[(a, b)] += 1
        for a, b, c in zip(seg[:-2], seg[1:-1], seg[2:]):
            c3[(a, b, c)] += 1

    if c2:
        k2 = list(c2.keys())
        tot2 = float(sum(c2.values()))
        p2_a = torch.tensor([k[0] for k in k2], device=dev, dtype=torch.long)
        p2_b = torch.tensor([k[1] for k in k2], device=dev, dtype=torch.long)
        w2 = torch.tensor([c2[k] / tot2 for k in k2], device=dev, dtype=torch.float32)
    else:
        p2_a = torch.zeros((0,), device=dev, dtype=torch.long)
        p2_b = torch.zeros((0,), device=dev, dtype=torch.long)
        w2 = torch.zeros((0,), device=dev, dtype=torch.float32)

    if c3:
        k3 = list(c3.keys())
        tot3 = float(sum(c3.values()))
        t0 = torch.tensor([k[0] for k in k3], device=dev, dtype=torch.long)
        t1 = torch.tensor([k[1] for k in k3], device=dev, dtype=torch.long)
        t2 = torch.tensor([k[2] for k in k3], device=dev, dtype=torch.long)
        w3 = torch.tensor([c3[k] / tot3 for k in k3], device=dev, dtype=torch.float32)
    else:
        t0 = torch.zeros((0,), device=dev, dtype=torch.long)
        t1 = torch.zeros((0,), device=dev, dtype=torch.long)
        t2 = torch.zeros((0,), device=dev, dtype=torch.long)
        w3 = torch.zeros((0,), device=dev, dtype=torch.float32)

    P2_c = P2.to(dev).float()
    P2_c = P2_c / torch.clamp(P2_c.sum(dim=1, keepdim=True), min=1e-12)
    q_t = q_stat.to(dev).float()
    q_t = q_t / q_t.sum()

    lam2_p = min(0.15, 0.6 * max_contract) if max_contract > 0.01 else 0.0
    P_step = (1.0 - lam2_p) * P2_c + lam2_p * torch.matmul(P2_c, P2_c)
    P_step = P_step / torch.clamp(P_step.sum(dim=1, keepdim=True), min=1e-12)
    P_step2 = torch.matmul(P_step, P_step)

    L1 = torch.log2(torch.clamp(P_step, min=1e-12) / q_t.unsqueeze(0))
    L2 = torch.log2(torch.clamp(P_step2, min=1e-12) / q_t.unsqueeze(0))

    L1_pad = torch.zeros((M + 1, M + 1), device=dev, dtype=torch.float32)
    L1_pad[:M, :M] = L1
    L2_pad = torch.zeros((M + 1, M + 1), device=dev, dtype=torch.float32)
    L2_pad[:M, :M] = L2

    allow_null = max_null >= 0.05
    u_max = M + 1 if allow_null else M

    nn_idx = None
    if Q_phi is not None and V >= 3:
        sim = torch.matmul(Q_phi, Q_phi.T)
        sim.fill_diagonal_(-1e9)
        nn_idx = torch.topk(sim, k=2, dim=1).indices  # (V, 2)

    gen = torch.Generator(device=dev)
    gen.manual_seed(seed + 713)

    init_probs = torch.zeros((u_max,), device=dev, dtype=torch.float32)
    if allow_null:
        p_null_init = min(0.20, 0.55 * max_null)
        init_probs[:M] = (1.0 - p_null_init) * q_t
        init_probs[M] = p_null_init
    else:
        init_probs[:M] = q_t

    A = torch.multinomial(init_probs.unsqueeze(0).expand(C_ch, u_max), V, replacement=True, generator=gen)
    v_ord = torch.argsort(p_v, descending=True)
    q_ord = torch.argsort(q_t, descending=True)
    for idx in range(V):
        A[0, v_ord[idx]] = q_ord[idx % M]

    T = torch.logspace(math.log10(0.002), math.log10(0.07), C_ch, device=dev, dtype=torch.float32)
    c_idx = torch.arange(C_ch, device=dev, dtype=torch.long)
    has_p2 = p2_a.numel() > 0
    has_p3 = t0.numel() > 0

    def _eval_chains(A_c: torch.Tensor) -> torch.Tensor:
        is_null = (A_c == M).float()
        null_mass = (is_null * p_v.unsqueeze(0)).sum(dim=1)
        if has_p2:
            a1, b1 = A_c[:, p2_a], A_c[:, p2_b]
            s1 = (L1_pad[a1, b1] * w2.unsqueeze(0)).sum(dim=1)
            m1 = ((1.0 - is_null[:, p2_a]) * (1.0 - is_null[:, p2_b]) * w2.unsqueeze(0)).sum(dim=1)
        else:
            s1 = torch.zeros((C_ch,), device=dev)
            m1 = torch.zeros((C_ch,), device=dev)

        if has_p3:
            c0, c1_m, c2_m = A_c[:, t0], A_c[:, t1], A_c[:, t2]
            mid_null = is_null[:, t1]
            s_br = (L1_pad[c0, c2_m] * mid_null * w3.unsqueeze(0)).sum(dim=1)
            m_br = ((1.0 - is_null[:, t0]) * mid_null * (1.0 - is_null[:, t2]) * w3.unsqueeze(0)).sum(dim=1)
            s2 = (L2_pad[c0, c2_m] * (1.0 - mid_null) * w3.unsqueeze(0)).sum(dim=1)
        else:
            s_br = torch.zeros((C_ch,), device=dev)
            m_br = torch.zeros((C_ch,), device=dev)
            s2 = torch.zeros((C_ch,), device=dev)

        lift = (s1 + s_br + 0.30 * s2) / torch.clamp(m1 + m_br, min=0.20)
        oh = torch.nn.functional.one_hot(torch.clamp(A_c, max=M - 1), num_classes=M).float() * (1.0 - is_null).unsqueeze(-1)
        q_hat = torch.einsum("v,cvm->cm", p_v, oh)
        q_hat = q_hat / torch.clamp(q_hat.sum(dim=1, keepdim=True), min=1e-8)
        kl = (q_hat * torch.log((q_hat + 1e-8) / q_t.unsqueeze(0))).sum(dim=1)
        sp = torch.relu(q_hat / q_t.unsqueeze(0) - 2.4).pow(2).mean(dim=1)
        null_pen = torch.relu(null_mass - max_null).pow(2) + torch.relu(0.15 - (1.0 - null_mass)).pow(2)
        return lift - 1.4 * kl - 3.5 * sp - 8.0 * null_pen

    with torch.no_grad():
        E_cur = _eval_chains(A)
        E_best = E_cur.clone()
        A_best = A.clone()

        for step in range(n_steps):
            A_prop = A.clone()
            mtype = step % 4
            if mtype == 0:
                u1 = torch.randint(0, M, (C_ch, 1), device=dev, generator=gen)
                u2 = torch.randint(0, M, (C_ch, 1), device=dev, generator=gen)
                A_prop = torch.where(A == u1, u2, torch.where(A == u2, u1, A))
            elif mtype == 1:
                r1 = torch.randint(0, V, (C_ch,), device=dev, generator=gen)
                dr = torch.randint(-16, 17, (C_ch,), device=dev, generator=gen)
                r2 = torch.clamp(r1 + dr, 0, V - 1)
                vv1, vv2 = v_ord[r1], v_ord[r2]
                val1, val2 = A[c_idx, vv1], A[c_idx, vv2]
                A_prop[c_idx, vv1] = val2
                A_prop[c_idx, vv2] = val1
            elif mtype == 2:
                v1 = torch.randint(0, V, (C_ch,), device=dev, generator=gen)
                u_new = torch.randint(0, u_max, (C_ch,), device=dev, generator=gen)
                A_prop[c_idx, v1] = u_new
            else:
                v1 = torch.randint(0, V, (C_ch,), device=dev, generator=gen)
                u_new = torch.randint(0, M, (C_ch,), device=dev, generator=gen)
                A_prop[c_idx, v1] = u_new
                if nn_idx is not None:
                    A_prop[c_idx, nn_idx[v1, 0]] = u_new
                    A_prop[c_idx, nn_idx[v1, 1]] = u_new
                else:
                    v2 = torch.randint(0, V, (C_ch,), device=dev, generator=gen)
                    A_prop[c_idx, v2] = torch.randint(0, M, (C_ch,), device=dev, generator=gen)

            E_prop = _eval_chains(A_prop)
            acc = torch.rand((C_ch,), device=dev, generator=gen) < torch.exp(
                torch.clamp((E_prop - E_cur) / T, max=20.0)
            )
            A = torch.where(acc.unsqueeze(1), A_prop, A)
            E_cur = torch.where(acc, E_prop, E_cur)

            imp = E_cur > E_best
            if imp.any():
                E_best = torch.where(imp, E_cur, E_best)
                A_best = torch.where(imp.unsqueeze(1), A, A_best)

            if (step + 1) % 75 == 0 and C_ch >= 2:
                st = 0 if ((step // 75) % 2 == 0) else 1
                idx_a = torch.arange(st, C_ch - 1, 2, device=dev, dtype=torch.long)
                idx_b = idx_a + 1
                d_beta = (1.0 / T[idx_a]) - (1.0 / T[idx_b])
                sw = torch.rand((idx_a.numel(),), device=dev, generator=gen) < torch.exp(
                    torch.clamp(d_beta * (E_cur[idx_b] - E_cur[idx_a]), max=20.0)
                )
                if sw.any():
                    sa, sb = idx_a[sw], idx_b[sw]
                    tmp_A = A[sa].clone()
                    A[sa] = A[sb]
                    A[sb] = tmp_A
                    tmp_E = E_cur[sa].clone()
                    E_cur[sa] = E_cur[sb]
                    E_cur[sb] = tmp_E

        top4 = torch.topk(E_best, k=min(4, C_ch)).indices
        A_top = A_best[top4]  # (k, V)
        is_n = (A_top == M).float()
        oh_top = torch.nn.functional.one_hot(torch.clamp(A_top, max=M - 1), num_classes=M).float()
        oh_content = oh_top * (1.0 - is_n).unsqueeze(-1) + q_t.view(1, 1, M) * is_n.unsqueeze(-1)
        Q_c = 0.86 * oh_content + 0.14 * q_t.view(1, 1, M)
        B1_mcmc = (p_v.view(1, V, 1) * Q_c) / q_t.view(1, 1, M)
        B1_mcmc /= torch.clamp(B1_mcmc.sum(dim=1, keepdim=True), min=1e-12)

        B_null_mcmc = 0.75 * (p_v.unsqueeze(0) * is_n) + 0.25 * p_v.unsqueeze(0)
        B_null_mcmc /= torch.clamp(B_null_mcmc.sum(dim=1, keepdim=True), min=1e-12)
        lam0_mcmc = torch.clamp((is_n * p_v.unsqueeze(0)).sum(dim=1), min=0.0 if max_null <= 1e-6 else 0.02, max=max_null)

    return B1_mcmc, B_null_mcmc, lam0_mcmc


def fit_skip_contraction_transducer_gpu(
    packed_train: dict,
    P2: torch.Tensor,
    q_stat: torch.Tensor,
    vocab_tokens: list[str] | None = None,
    B_init_gw: np.ndarray | None = None,
    max_null: float = 0.45,
    max_contract: float = 0.25,
    use_feature_tying: bool = True,
    n_restarts: int = 16,
    n_iters: int = 24,
    batch_n: int = 512,
    use_pt_mcmc: bool = True,
    seed: int = 42,
) -> dict:
    """Fit GPU 2-Phase Annealed Skip-Null & Contraction Feature-Factored Transducer with tied B2."""
    dev = packed_train["device"]
    V = packed_train["V"]
    C = packed_train["C"]
    M = P2.shape[0]
    N = packed_train["N"]
    p_v = packed_train["p_v"]
    p_v_ctx = packed_train["p_v_ctx"]

    P2_c = P2.to(dev).float()
    P2_c = P2_c / torch.clamp(P2_c.sum(dim=1, keepdim=True), min=1e-12)
    P2_sq = torch.matmul(P2_c, P2_c)
    P2_sq = P2_sq / torch.clamp(P2_sq.sum(dim=1, keepdim=True), min=1e-12)
    P2_T = P2_c.T.contiguous()
    P2_sq_T = P2_sq.T.contiguous()
    q_t = q_stat.to(dev).float()
    q_t = q_t / q_t.sum()

    if N == 0:
        B_uni = np.broadcast_to(packed_train["p_v_np"][:, None], (V, M)).copy()
        B_uni /= B_uni.sum(axis=0, keepdims=True)
        B1_np = np.broadcast_to(B_uni[None, :, :], (C, V, M)).copy()
        return {
            "lam": (0.0, 1.0, 0.0),
            "B_null": packed_train["p_v_np"].astype(np.float64),
            "B1": B1_np.astype(np.float64),
            "B2": B_uni.astype(np.float64),
            "train_gain_bits": 0.0,
        }

    Q_phi = None
    if use_feature_tying and vocab_tokens is not None and len(vocab_tokens) == V:
        Phi = build_morpho_feature_matrix(vocab_tokens)
        Q_phi = _orthonormal_feature_basis(Phi, dev)

    R = max(4, n_restarts)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    logits = torch.randn((R, V, M), device=dev, generator=gen, dtype=torch.float32) * 0.85
    v_ord = torch.argsort(p_v, descending=True)
    q_ord = torch.argsort(q_t, descending=True)
    for rk in range(min(V, M)):
        logits[0, v_ord[rk], q_ord[rk]] += 1.4
    Q0 = _sinkhorn_log_batch(logits, torch.log(p_v), torch.log(q_t), n_iters=10)
    Q0_cond = Q0 / torch.clamp(Q0.sum(dim=2, keepdim=True), min=1e-12)
    B_base = (p_v.view(1, V, 1) * (0.95 * Q0_cond + 0.05 * q_t.view(1, 1, M))) / q_t.view(1, 1, M)
    B_base /= torch.clamp(B_base.sum(dim=1, keepdim=True), min=1e-12)

    B1 = B_base.unsqueeze(1).expand(R, C, V, M).clone()
    B_null = p_v.unsqueeze(0).expand(R, V).clone()

    # Seed restart 0 from GPU Skip-PT-MCMC and restart 1 from GW-OT, leaving 14 Sinkhorn restarts
    if use_pt_mcmc and C == 1 and N > 0:
        B_mc, Bn_mc, _ = _run_skip_pt_mcmc_gpu(
            packed_train, P2_c, q_t, max_null=max_null, max_contract=max_contract, Q_phi=Q_phi, n_chains=128, n_steps=1400, seed=seed
        )
        k_mc = min(1, R, B_mc.shape[0])
        B1[:k_mc, 0] = B_mc[:k_mc]
        B_null[:k_mc] = Bn_mc[:k_mc]
        if B_init_gw is not None and R > k_mc:
            B_gw_t = torch.tensor(B_init_gw.astype(np.float32), device=dev)
            B_gw_t /= torch.clamp(B_gw_t.sum(dim=0, keepdim=True), min=1e-12)
            B1[k_mc, 0] = B_gw_t
    elif B_init_gw is not None:
        B_gw_t = torch.tensor(B_init_gw.astype(np.float32), device=dev)
        B_gw_t /= torch.clamp(B_gw_t.sum(dim=0, keepdim=True), min=1e-12)
        B1[0] = B_gw_t.unsqueeze(0).expand(C, V, M)

    # Internal 80/20 fit/validation split
    if N >= 50:
        val_mask_seg = (torch.arange(N, device=dev) % 5) == 0
        fit_mask_seg = ~val_mask_seg
    else:
        val_mask_seg = torch.zeros((N,), device=dev, dtype=torch.bool)
        fit_mask_seg = torch.ones((N,), device=dev, dtype=torch.bool)

    fit_obs = packed_train["obs_t"][fit_mask_seg]
    fit_ctx = packed_train["ctx_t"][fit_mask_seg]
    fit_len = packed_train["lens_t"][fit_mask_seg]
    val_obs = packed_train["obs_t"][val_mask_seg]
    val_ctx = packed_train["ctx_t"][val_mask_seg]
    val_len = packed_train["lens_t"][val_mask_seg]
    N_fit = int(fit_obs.shape[0])
    N_val = int(val_obs.shape[0])
    n_fit_tok = int((torch.arange(packed_train["L_max"], device=dev).unsqueeze(0) < fit_len.unsqueeze(1)).sum().item())
    n_val_tok = int((torch.arange(packed_train["L_max"], device=dev).unsqueeze(0) < val_len.unsqueeze(1)).sum().item()) if N_val > 0 else 0

    alpha_eval = min(0.08, max(0.02, 0.04 * (V * M) / max(1000, n_fit_tok // max(1, C))))
    inv_ln2 = 1.0 / math.log(2.0)

    is_sync_only = (max_null <= 1e-6) and (max_contract <= 1e-6)
    p1_iters = n_iters if is_sync_only else max(16, (n_iters * 2) // 3)
    p2_iters = 0 if is_sync_only else max(16, (n_iters * 2) // 3)

    # Phase 2 diverse (lam0, lam2) grid spanned within [0, max_null] x [0, max_contract]
    l0_grid = [0.0, min(0.18, max_null), min(0.28, max_null), min(0.36, max_null)]
    l2_grid = [0.0, min(0.06, max_contract), min(0.12, max_contract), min(0.20, max_contract)]
    lam_grid = torch.zeros((R, 3), device=dev, dtype=torch.float32)
    for r_i in range(R):
        a0 = l0_grid[(r_i // 4) % 4] if max_null > 1e-6 else 0.0
        a2 = l2_grid[r_i % 4] if max_contract > 1e-6 else 0.0
        if a0 + a2 > 0.72:
            sc = 0.72 / (a0 + a2)
            a0 *= sc
            a2 *= sc
        lam_grid[r_i, 0] = a0
        lam_grid[r_i, 2] = a2
        lam_grid[r_i, 1] = 1.0 - a0 - a2

    lam = torch.tensor([[0.0, 1.0, 0.0]], device=dev, dtype=torch.float32).expand(R, 3).clone()
    best_score_global = -1e9
    best_snapshot: dict | None = None

    with torch.no_grad():
        total_steps = p1_iters + p2_iters
        for it in range(total_steps):
            # Transition from Phase 1 (symmetry breaking) to Phase 2 (skip/contraction annealing)
            if it == p1_iters and p2_iters > 0:
                # Replicate top-4 Phase-1 broken-symmetry basins across all 4 (lam0, lam2) profiles
                B1_top4 = B1[best_top4_idx]
                Bn_top4 = B_null[best_top4_idx]
                for r_i in range(R):
                    src = r_i % len(best_top4_idx)
                    B1[r_i] = B1_top4[src]
                    B_null[r_i] = Bn_top4[src]
                lam = lam_grid.clone()

            B2 = B1.mean(dim=1)  # Tied contraction emissions cut free params by half!
            C0_v = torch.zeros((R, V), device=dev, dtype=torch.float32)
            C1_cvu = torch.zeros((R, C, V, M), device=dev, dtype=torch.float32)
            ll_fit = torch.zeros((R,), device=dev, dtype=torch.float32)
            ll_indep_fit = torch.zeros((R,), device=dev, dtype=torch.float32)

            m1_cv = torch.einsum("rcvm,m->rcv", B1, q_t)
            m2_v = torch.einsum("rvm,m->rv", B2, q_t)
            p_indep = (
                lam[:, 0].view(R, 1, 1) * B_null.unsqueeze(1)
                + lam[:, 1].view(R, 1, 1) * m1_cv
                + lam[:, 2].view(R, 1, 1) * m2_v.unsqueeze(1)
            )
            log_p_indep = torch.log(torch.clamp(p_indep, min=1e-12))

            l0 = lam[:, 0].view(R, 1, 1)
            l1 = lam[:, 1].view(R, 1, 1)
            l2 = lam[:, 2].view(R, 1, 1)

            for st in range(0, N_fit, batch_n):
                ed = min(N_fit, st + batch_n)
                bs = ed - st
                ob = fit_obs[st:ed]
                ct = fit_ctx[st:ed]
                ln = fit_len[st:ed]
                L_loc = int(ln.max().item())

                mask_loc = torch.arange(L_loc, device=dev).unsqueeze(0) < ln.unsqueeze(1)
                ll_indep_fit += (log_p_indep[:, ct[:, :L_loc], ob[:, :L_loc]] * mask_loc.unsqueeze(0).float()).sum(dim=(1, 2))

                alpha = torch.zeros((R, bs, L_loc, M), device=dev, dtype=torch.float32)
                scales = torch.ones((R, bs, L_loc), device=dev, dtype=torch.float32)
                t0_all = torch.zeros((R, bs, L_loc, M), device=dev, dtype=torch.float32)
                t1_all = torch.zeros((R, bs, L_loc, M), device=dev, dtype=torch.float32)
                t2_all = torch.zeros((R, bs, L_loc, M), device=dev, dtype=torch.float32)

                o0, c0 = ob[:, 0], ct[:, 0]
                tm0 = l0 * B_null[:, o0].unsqueeze(2) * q_t.view(1, 1, M)
                tm1 = l1 * B1[:, c0, o0, :] * q_t.view(1, 1, M)
                tm2 = l2 * B2[:, o0, :] * q_t.view(1, 1, M)
                a0 = tm0 + tm1 + tm2
                s0 = torch.clamp(a0.sum(dim=-1, keepdim=True), min=1e-30)
                alpha[:, :, 0, :] = a0 / s0
                scales[:, :, 0] = s0.squeeze(-1)
                t0_all[:, :, 0, :] = tm0
                t1_all[:, :, 0, :] = tm1
                t2_all[:, :, 0, :] = tm2
                ll_fit += torch.log(s0.squeeze(-1)).sum(dim=1)

                for t in range(1, L_loc):
                    act = t < ln
                    if not act.any():
                        break
                    prev_a = alpha[:, act, t - 1, :]
                    ot, ct_a = ob[act, t], ct[act, t]
                    tm0 = l0 * B_null[:, ot].unsqueeze(2) * prev_a
                    tm1 = l1 * torch.matmul(prev_a, P2_c) * B1[:, ct_a, ot, :]
                    tm2 = l2 * torch.matmul(prev_a, P2_sq) * B2[:, ot, :]
                    at = tm0 + tm1 + tm2
                    st_v = torch.clamp(at.sum(dim=-1, keepdim=True), min=1e-30)
                    alpha[:, act, t, :] = at / st_v
                    scales[:, act, t] = st_v.squeeze(-1)
                    t0_all[:, act, t, :] = tm0
                    t1_all[:, act, t, :] = tm1
                    t2_all[:, act, t, :] = tm2
                    ll_fit += torch.log(st_v.squeeze(-1)).sum(dim=1)

                beta = torch.ones((R, bs, L_loc, M), device=dev, dtype=torch.float32)
                for t in range(L_loc - 2, -1, -1):
                    act_n = (t + 1) < ln
                    if not act_n.any():
                        continue
                    ot1, ct1 = ob[act_n, t + 1], ct[act_n, t + 1]
                    bn = beta[:, act_n, t + 1, :]
                    m0 = l0 * B_null[:, ot1].unsqueeze(2) * bn
                    m1 = l1 * torch.matmul(B1[:, ct1, ot1, :] * bn, P2_T)
                    m2 = l2 * torch.matmul(B2[:, ot1, :] * bn, P2_sq_T)
                    beta[:, act_n, t, :] = (m0 + m1 + m2) / scales[:, act_n, t + 1, None]

                inv_s = 1.0 / torch.clamp(scales.unsqueeze(-1), min=1e-30)
                g0 = t0_all * beta * inv_s
                g1 = (t1_all + t2_all) * beta * inv_s
                g_sum = torch.clamp((g0 + g1).sum(dim=-1, keepdim=True), min=1e-30)
                g0 = (g0 / g_sum) * mask_loc.view(1, bs, L_loc, 1).float()
                g1 = (g1 / g_sum) * mask_loc.view(1, bs, L_loc, 1).float()

                m_f = mask_loc
                ob_f = ob[:, :L_loc][m_f]
                ct_f = ct[:, :L_loc][m_f]
                g0_v = g0[:, m_f, :].sum(dim=2)
                g1_vu = g1[:, m_f, :]

                C0_v.scatter_add_(1, ob_f.unsqueeze(0).expand(R, -1), g0_v)
                if C == 1:
                    C1_cvu[:, 0, :, :].scatter_add_(1, ob_f.view(1, -1, 1).expand(R, -1, M), g1_vu)
                else:
                    for c_idx in range(C):
                        cm = ct_f == c_idx
                        if cm.any():
                            C1_cvu[:, c_idx, :, :].scatter_add_(
                                1, ob_f[cm].view(1, -1, 1).expand(R, -1, M), g1_vu[:, cm, :]
                            )

            fit_gain = (ll_fit - ll_indep_fit) * inv_ln2 / max(1, n_fit_tok)

            B1_snap = (1.0 - alpha_eval) * B1 + alpha_eval * p_v_ctx.unsqueeze(0).unsqueeze(-1)
            B1_snap /= torch.clamp(B1_snap.sum(dim=2, keepdim=True), min=1e-12)
            B2_snap = B1_snap.mean(dim=1)

            eval_now = (it % 2 == 0) or (it == total_steps - 1) or (it == p1_iters - 1)
            if eval_now and N_val > 0 and n_val_tok > 0:
                m1_s = torch.einsum("rcvm,m->rcv", B1_snap, q_t)
                m2_s = torch.einsum("rvm,m->rv", B2_snap, q_t)
                p_indep_s = (
                    lam[:, 0].view(R, 1, 1) * B_null.unsqueeze(1)
                    + lam[:, 1].view(R, 1, 1) * m1_s
                    + lam[:, 2].view(R, 1, 1) * m2_s.unsqueeze(1)
                )
                log_p_indep_s = torch.log(torch.clamp(p_indep_s, min=1e-12))

                ll_val = torch.zeros((R,), device=dev, dtype=torch.float32)
                ll_indep_val = torch.zeros((R,), device=dev, dtype=torch.float32)
                for st in range(0, N_val, batch_n):
                    ed = min(N_val, st + batch_n)
                    bs = ed - st
                    ob = val_obs[st:ed]
                    ct = val_ctx[st:ed]
                    ln = val_len[st:ed]
                    L_loc = int(ln.max().item())
                    mask_loc = torch.arange(L_loc, device=dev).unsqueeze(0) < ln.unsqueeze(1)
                    ll_indep_val += (log_p_indep_s[:, ct[:, :L_loc], ob[:, :L_loc]] * mask_loc.unsqueeze(0).float()).sum(dim=(1, 2))
                    o0, c0 = ob[:, 0], ct[:, 0]
                    a_v = (
                        l0 * B_null[:, o0].unsqueeze(2)
                        + l1 * B1_snap[:, c0, o0, :]
                        + l2 * B2_snap[:, o0, :]
                    ) * q_t.view(1, 1, M)
                    sv = torch.clamp(a_v.sum(dim=-1, keepdim=True), min=1e-30)
                    a_v = a_v / sv
                    ll_val += torch.log(sv.squeeze(-1)).sum(dim=1)
                    for t in range(1, L_loc):
                        act = t < ln
                        if not act.any():
                            break
                        pa = a_v[:, act, :]
                        ot, ct_a = ob[act, t], ct[act, t]
                        at = (
                            l0 * B_null[:, ot].unsqueeze(2) * pa
                            + l1 * torch.matmul(pa, P2_c) * B1_snap[:, ct_a, ot, :]
                            + l2 * torch.matmul(pa, P2_sq) * B2_snap[:, ot, :]
                        )
                        sv = torch.clamp(at.sum(dim=-1, keepdim=True), min=1e-30)
                        a_v_new = a_v.clone()
                        a_v_new[:, act, :] = at / sv
                        a_v = a_v_new
                        ll_val += torch.log(sv.squeeze(-1)).sum(dim=1)
                cand_score = (ll_val - ll_indep_val) * inv_ln2 / max(1, n_val_tok)
            else:
                cand_score = fit_gain

            if it == p1_iters - 1:
                best_top4_idx = torch.topk(cand_score, k=min(4, R)).indices.tolist()

            if eval_now:
                best_r_it = int(torch.argmax(cand_score).item())
                sc_val = float(cand_score[best_r_it].item())
                if sc_val > best_score_global:
                    best_score_global = sc_val
                    best_snapshot = {
                        "lam": tuple(float(x) for x in lam[best_r_it].detach().cpu().tolist()),
                        "B_null": B_null[best_r_it].detach().cpu().numpy().astype(np.float64),
                        "B1": B1_snap[best_r_it].detach().cpu().numpy().astype(np.float64),
                        "B2": B2_snap[best_r_it].detach().cpu().numpy().astype(np.float64),
                        "train_gain_bits": float(fit_gain[best_r_it].item()),
                        "val_gain_bits": sc_val,
                    }

            if it < total_steps - 1:
                n_null = torch.clamp(C0_v.sum(dim=1, keepdim=True), min=1.0)
                B_null = C0_v + 0.04 * n_null * p_v.unsqueeze(0)
                B_null /= torch.clamp(B_null.sum(dim=1, keepdim=True), min=1e-12)

                B1 = _sinkhorn_mstep_ctx(
                    C1_cvu,
                    p_v_ctx,
                    q_t,
                    Q_phi,
                    use_feature_tying=(use_feature_tying and (it < p1_iters)),
                    emit_smooth=0.04,
                    sinkhorn_temp=1.0,
                    q_floor=0.04,
                    use_sinkhorn=(it < total_steps - 2),
                )

    assert best_snapshot is not None
    return best_snapshot


def eval_skip_contraction_transducer_gpu(
    packed_eval: dict,
    model_fit: dict,
    P2: torch.Tensor,
    q_stat: torch.Tensor,
    batch_n: int = 512,
) -> dict:
    """Evaluate fitted Skip-Null + 2-Step Contraction Transducer with exact stationary baseline."""
    if packed_eval["N"] == 0 or packed_eval["n_tokens"] == 0:
        return {"oos_gain_bits": 0.0, "ll_model_bits": 0.0, "ll_indep_bits": 0.0, "n_tokens": 0}

    dev = packed_eval["device"]
    N = packed_eval["N"]
    obs_t, ctx_t, lens_t = packed_eval["obs_t"], packed_eval["ctx_t"], packed_eval["lens_t"]

    P2_c = P2.to(dev).float()
    P2_c = P2_c / torch.clamp(P2_c.sum(dim=1, keepdim=True), min=1e-12)
    P2_sq = torch.matmul(P2_c, P2_c)
    P2_sq = P2_sq / torch.clamp(P2_sq.sum(dim=1, keepdim=True), min=1e-12)
    q_t = q_stat.to(dev).float()
    q_t = q_t / q_t.sum()

    l0, l1, l2 = model_fit["lam"]
    B_null = torch.tensor(model_fit["B_null"].astype(np.float32), device=dev)
    B1 = torch.tensor(model_fit["B1"].astype(np.float32), device=dev)
    B2 = torch.tensor(model_fit["B2"].astype(np.float32), device=dev)

    # Column-renormalize defensively for numerical exactness
    B_null = B_null / torch.clamp(B_null.sum(), min=1e-12)
    B1 = B1 / torch.clamp(B1.sum(dim=1, keepdim=True), min=1e-12)
    B2 = B2 / torch.clamp(B2.sum(dim=0, keepdim=True), min=1e-12)

    m1_cv = torch.einsum("cvm,m->cv", B1, q_t)
    m2_v = torch.einsum("vm,m->v", B2, q_t)
    p_indep = l0 * B_null.unsqueeze(0) + l1 * m1_cv + l2 * m2_v.unsqueeze(0)
    log_p_indep = torch.log(torch.clamp(p_indep, min=1e-12))

    ll_tot = 0.0
    ll_indep = 0.0
    with torch.no_grad():
        for st in range(0, N, batch_n):
            ed = min(N, st + batch_n)
            ob = obs_t[st:ed]
            ct = ctx_t[st:ed]
            ln = lens_t[st:ed]
            L_loc = int(ln.max().item())
            mask_loc = torch.arange(L_loc, device=dev).unsqueeze(0) < ln.unsqueeze(1)
            ll_indep += float((log_p_indep[ct[:, :L_loc], ob[:, :L_loc]] * mask_loc.float()).sum().item())

            o0, c0 = ob[:, 0], ct[:, 0]
            a = q_t.unsqueeze(0) * (l0 * B_null[o0].unsqueeze(1) + l1 * B1[c0, o0, :] + l2 * B2[o0, :])
            s0 = torch.clamp(a.sum(dim=-1, keepdim=True), min=1e-30)
            a = a / s0
            ll_tot += float(torch.log(s0.squeeze(-1)).sum().item())

            for t in range(1, L_loc):
                act = t < ln
                if not act.any():
                    break
                prev_a = a[act]
                ot, ct_a = ob[act, t], ct[act, t]
                at = (
                    l0 * B_null[ot].unsqueeze(1) * prev_a
                    + l1 * torch.matmul(prev_a, P2_c) * B1[ct_a, ot, :]
                    + l2 * torch.matmul(prev_a, P2_sq) * B2[ot, :]
                )
                st_v = torch.clamp(at.sum(dim=-1, keepdim=True), min=1e-30)
                a_next = a.clone()
                a_next[act] = at / st_v
                a = a_next
                ll_tot += float(torch.log(st_v.squeeze(-1)).sum().item())

    inv_ln2 = 1.0 / math.log(2.0)
    ll_model_bits = ll_tot * inv_ln2
    ll_indep_bits = ll_indep * inv_ln2
    n_tok = packed_eval["n_tokens"]
    return {
        "oos_gain_bits": float((ll_model_bits - ll_indep_bits) / max(1, n_tok)),
        "ll_model_bits": float(ll_model_bits),
        "ll_indep_bits": float(ll_indep_bits),
        "n_tokens": int(n_tok),
    }


def _strip_gallows_word(word: str) -> str:
    """Strip gallows chars so Alberti register context does not leak into emitted token string."""
    out = []
    for g in tokenize_glyphs(word):
        if g in ("k", "t", "p", "f"):
            continue
        if g in ("ckh", "cth", "cph", "cfh"):
            out.append("ch")
        else:
            out.append(g)
    return "".join(out) or "a"


def encode_voynich_alberti_gallows(
    even_pgs: list[dict],
    odd_pgs: list[dict],
    v_types: int = 256,
) -> tuple[list[list[int]], list[list[int]], list[list[int]], list[list[int]], list[str]]:
    """Extract gallows-stripped skeletons and active gallows register c_t in {0..3}."""
    g_map = {"k": 0, "t": 1, "p": 2, "f": 3}

    def _extract(pages: list[dict]) -> tuple[list[list[str]], list[list[int]]]:
        tok_segs: list[list[str]] = []
        ctx_segs: list[list[int]] = []
        for pg in pages:
            for ln in pg["lines"]:
                ws = ln["words"]
                bset = set(ln["break_after"])
                cur_w: list[str] = []
                cur_c: list[int] = []
                reg = 0
                for i, w in enumerate(ws):
                    g = extract_gallows(w)
                    if g in g_map:
                        reg = g_map[g]
                    w_clean = _strip_gallows_word(w)
                    cur_w.append(w_clean)
                    cur_c.append(reg)
                    if i in bset:
                        if len(cur_w) >= 2:
                            tok_segs.append(
                                [
                                    f"{(sk := peel_skeleton(tok, is_line_first=(j == 0), is_line_last=(j == len(cur_w) - 1)))['core_skel']}|{sk['end_skel']}"
                                    for j, tok in enumerate(cur_w)
                                ]
                            )
                            ctx_segs.append(cur_c[:])
                        cur_w, cur_c = [], []
                if len(cur_w) >= 2:
                    tok_segs.append(
                        [
                            f"{(sk := peel_skeleton(tok, is_line_first=(j == 0), is_line_last=(j == len(cur_w) - 1)))['core_skel']}|{sk['end_skel']}"
                            for j, tok in enumerate(cur_w)
                        ]
                    )
                    ctx_segs.append(cur_c[:])
        return tok_segs, ctx_segs

    ev_t, ev_c = _extract(even_pgs)
    od_t, od_c = _extract(odd_pgs)
    cnt = Counter(t for s in ev_t for t in s)
    top_vocab = [t for t, _ in cnt.most_common(v_types)]
    vmap = {t: i for i, t in enumerate(top_vocab)}
    tr_o = [[vmap.get(t, -1) for t in s] for s in ev_t]
    te_o = [[vmap.get(t, -1) for t in s] for s in od_t]
    return tr_o, ev_c, te_o, od_c, top_vocab


def fit_eval_volvelle_rotor_gpu(
    tr_segs: list[list[int]],
    te_segs: list[list[int]],
    v_types: int,
    vocab_tokens: list[str],
    P2: torch.Tensor,
    q_stat: torch.Tensor,
    period_R: int = 17,
    n_iters: int = 18,
    seed: int = 42,
    device: torch.device | None = None,
) -> dict:
    """Cyclic Volvelle Rotor-R HMM solver over frequency-matched spectral rings."""
    dev = device or get_device()
    tr_pk = pack_ctx_segments_gpu(tr_segs, None, v_types=v_types, c_types=1, device=dev)
    te_pk = pack_ctx_segments_gpu(te_segs, None, v_types=v_types, c_types=1, device=dev)
    if tr_pk["N"] == 0 or te_pk["N"] == 0:
        return {"mix_oos_gain_bits": 0.0, "seq_oos_gain_bits": 0.0, "n_tokens": 0}

    M = P2.shape[0]
    P2_c = P2.to(dev).float()
    P2_c = P2_c / torch.clamp(P2_c.sum(dim=1, keepdim=True), min=1e-12)
    P2_T = P2_c.T.contiguous()
    q_t = q_stat.to(dev).float()
    q_t = q_t / q_t.sum()
    p_v = tr_pk["p_v"]

    # Build period_R bijective cyclic permutations over deterministic glyph-ordered frequency strata
    p_v_np = tr_pk["p_v_np"]
    order_freq = np.argsort(-p_v_np)

    rings: list[list[int]] = []
    for st in range(0, v_types, period_R):
        blk = list(order_freq[st : st + period_R])
        blk.sort(key=lambda idx: vocab_tokens[idx] if idx < len(vocab_tokens) else str(idx))
        rings.append(blk)

    perm_r = np.zeros((period_R, v_types), dtype=np.int64)
    inv_perm_r = np.zeros((period_R, v_types), dtype=np.int64)
    for r in range(period_R):
        for blk in rings:
            k_b = len(blk)
            for pos_b, v_id in enumerate(blk):
                mapped = blk[(pos_b + r) % k_b]
                perm_r[r, v_id] = mapped
                inv_perm_r[r, mapped] = v_id

    perm_t = torch.tensor(perm_r, device=dev, dtype=torch.long)

    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    logits = torch.randn((1, v_types, M), device=dev, generator=gen, dtype=torch.float32) * 0.7
    v_ord = torch.argsort(p_v, descending=True)
    q_ord = torch.argsort(q_t, descending=True)
    for rk in range(min(v_types, M)):
        logits[0, v_ord[rk], q_ord[rk]] += 1.5
    Q0 = _sinkhorn_log_batch(logits, torch.log(p_v), torch.log(q_t), n_iters=10)[0]
    Q0_cond = Q0 / torch.clamp(Q0.sum(dim=1, keepdim=True), min=1e-12)
    B_base = (p_v.unsqueeze(1) * (0.95 * Q0_cond + 0.05 * q_t.unsqueeze(0))) / q_t.unsqueeze(0)
    B_base /= torch.clamp(B_base.sum(dim=0, keepdim=True), min=1e-12)

    obs_tr, lens_tr, mask_tr = tr_pk["obs_t"], tr_pk["lens_t"], tr_pk["mask_t"]
    N_tr, L_tr = tr_pk["N"], tr_pk["L_max"]

    def _forward_phases(B_b: torch.Tensor, obs_x: torch.Tensor, lens_x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # B_phase: (R, V, M) where B_phase[r, v, u] = B_b[perm_t[r, v], u]
        B_ph = B_b[perm_t]  # (R, V, M)
        N_x, L_x = obs_x.shape
        alpha = torch.zeros((period_R, N_x, L_x, M), device=dev, dtype=torch.float32)
        scales = torch.ones((period_R, N_x, L_x), device=dev, dtype=torch.float32)
        ll_seg = torch.zeros((period_R, N_x), device=dev, dtype=torch.float32)
        for t in range(L_x):
            act = t < lens_x
            if not act.any():
                break
            prior = q_t.view(1, 1, M).expand(period_R, N_x, M) if t == 0 else torch.matmul(alpha[:, :, t - 1, :], P2_c)
            emit = B_ph[:, obs_x[:, t], :]
            p = prior * emit
            s = torch.clamp(p.sum(dim=-1), min=1e-30)
            safe_s = torch.where(act.unsqueeze(0), s, torch.ones_like(s))
            alpha[:, act, t, :] = p[:, act, :] / safe_s[:, act, None]
            scales[:, :, t] = safe_s
            ll_seg += torch.log(safe_s) * act.unsqueeze(0).float()
        return B_ph, alpha, scales, ll_seg

    with torch.no_grad():
        for it in range(n_iters):
            B_ph, alpha, scales, ll_seg = _forward_phases(B_base, obs_tr, lens_tr)
            # Posterior weight of phase r for each segment
            w_r = torch.softmax(ll_seg, dim=0)  # (R, N_tr)

            beta = torch.ones((period_R, N_tr, L_tr, M), device=dev, dtype=torch.float32)
            for t in range(L_tr - 2, -1, -1):
                act_n = (t + 1) < lens_tr
                if not act_n.any():
                    continue
                emit_n = B_ph[:, obs_tr[:, t + 1], :]
                msg = torch.matmul(emit_n * beta[:, :, t + 1, :], P2_T)
                beta[:, act_n, t, :] = msg[:, act_n, :] / scales[:, act_n, t + 1, None]

            gamma = alpha * beta * mask_tr.view(1, N_tr, L_tr, 1).float()
            gamma /= torch.clamp(gamma.sum(dim=-1, keepdim=True), min=1e-30)
            gamma_w = gamma * w_r.unsqueeze(2).unsqueeze(3)

            C_base = torch.zeros((1, v_types, M), device=dev, dtype=torch.float32)
            for r in range(period_R):
                obs_mapped = perm_t[r, obs_tr[mask_tr]]
                g_flat = gamma_w[r, mask_tr, :]
                C_base[0].scatter_add_(0, obs_mapped.unsqueeze(1).expand(-1, M), g_flat)

            mass = torch.clamp(C_base.sum(), min=1.0)
            C_reg = C_base + (0.05 * mass) * p_v.view(1, v_types, 1) * q_t.view(1, 1, M)
            Q_plan = _sinkhorn_log_batch(torch.log(torch.clamp(C_reg, min=1e-7)), torch.log(p_v), torch.log(q_t), n_iters=6)[0]
            Q_cond = Q_plan / torch.clamp(Q_plan.sum(dim=1, keepdim=True), min=1e-12)
            B_base = (p_v.unsqueeze(1) * (0.96 * Q_cond + 0.04 * q_t.unsqueeze(0))) / q_t.unsqueeze(0)
            B_base /= torch.clamp(B_base.sum(dim=0, keepdim=True), min=1e-12)

        # Held-out evaluation on te_segs
        B_ph, _, _, ll_te_seg = _forward_phases(B_base, te_pk["obs_t"], te_pk["lens_t"])
        B_avg = B_ph.mean(dim=0)  # (V, M)
        p_indep = torch.matmul(B_avg, q_t)
        p_indep = p_indep / torch.clamp(p_indep.sum(), min=1e-12)
        ll_indep = float((torch.log(torch.clamp(p_indep[te_pk["obs_t"][te_pk["mask_t"]]], min=1e-12))).sum().item())

        ll_mix = float((torch.logsumexp(ll_te_seg, dim=0) - math.log(period_R)).sum().item())

        # Sequential rotor advance theta_l = (theta_0 + l) % R
        N_te = te_pk["N"]
        seg_idx = torch.arange(N_te, device=dev, dtype=torch.long)
        seq_ll = torch.zeros((period_R,), device=dev, dtype=torch.float32)
        for th0 in range(period_R):
            phases = (seg_idx + th0) % period_R
            seq_ll[th0] = ll_te_seg[phases, seg_idx].sum()
        ll_seq = float((torch.logsumexp(seq_ll, dim=0) - math.log(period_R)).item())

    inv_ln2 = 1.0 / math.log(2.0)
    n_tok = te_pk["n_tokens"]
    return {
        "mix_oos_gain_bits": float((ll_mix - ll_indep) * inv_ln2 / max(1, n_tok)),
        "seq_oos_gain_bits": float((ll_seq - ll_indep) * inv_ln2 / max(1, n_tok)),
        "n_tokens": int(n_tok),
    }


# ---------------------------------------------------------------------------
# Engine B1: Unsupervised MDL 6-Layer Slot-Lattice Automaton
# ---------------------------------------------------------------------------


def _score_word_automaton(
    glyph_ids: list[int],
    pi: np.ndarray,
    p_skip: np.ndarray,
    p_adv: np.ndarray,
    p_stay: np.ndarray,
    T_adv: np.ndarray,
    T_stay: np.ndarray,
    E: np.ndarray,
    stay_allowed: tuple[int, ...],
) -> float:
    """Exact log-probability P(word | length >= 1) under 6-layer slot-lattice automaton."""
    S, K_h = p_skip.shape
    L = len(glyph_ids)
    # dp[pos, s, h]: probability of generating prefix [:pos] and arriving at layer s in state h
    dp = np.zeros((L + 1, S + 1, K_h), dtype=np.float64)
    dp[0, 0, :] = pi

    for pos in range(L + 1):
        for s in range(S):
            cur = dp[pos, s]
            if not np.any(cur > 0.0):
                continue
            # 1. Skip (epsilon): s -> s+1
            dp[pos, s + 1] += cur * p_skip[s]
            if pos < L:
                g = glyph_ids[pos]
                e_col = E[s, :, g]
                # 2. Emit & advance: (pos, s, h) -> (pos+1, s+1, h')
                adv_mass = (cur * p_adv[s]) @ T_adv[s]
                dp[pos + 1, s + 1] += adv_mass * e_col
                # 3. Emit & stay (only on core layers so arbitrary word lengths remain normalized)
                if s in stay_allowed and np.any(p_stay[s] > 0.0):
                    # Handle within-layer multi-step at same pos carefully: iterate?
                    # Because self-stay advances pos -> pos+1, pos increases strictly! Zero cycles at fixed pos!
                    stay_mass = (cur * p_stay[s]) @ T_stay[s]
                    dp[pos + 1, s] += stay_mass * e_col

    p_raw = float(dp[L, S, :].sum())
    # Exact empty-string mass (all 6 skips)
    p_empty = float(np.sum(pi * np.prod(p_skip, axis=0)))
    z_norm = max(1e-12, 1.0 - p_empty)
    return max(1e-300, p_raw / z_norm)


def induce_mdl_slot_automaton(
    train_words: list[str],
    mode: str = "types",
    S: int = 6,
    K_h: int = 6,
    n_iters: int = 24,
    seed: int = 42,
) -> dict:
    """Induce unsupervised S=6 layered slot-lattice automaton via exact Forward-Backward + MDL pruning."""
    rng = random.Random(seed)
    stay_allowed = (2, 3)

    if mode == "types":
        word_cnt = Counter({w: 1.0 for w in set(train_words) if w})
    else:
        word_cnt = Counter(w for w in train_words if w)

    parsed: list[tuple[list[str], float]] = []
    g_cnt: Counter[str] = Counter()
    for w, wt in word_cnt.items():
        gs = list(tokenize_glyphs(w))
        if gs:
            parsed.append((gs, float(wt)))
            for g in gs:
                g_cnt[g] += float(wt)

    glyph_vocab = [g for g, _ in g_cnt.most_common()] + ["<UNK>"]
    g2id = {g: i for i, g in enumerate(glyph_vocab)}
    V_g = len(glyph_vocab)
    unk_id = V_g - 1

    # Initialize transitions gently stratified by layer position
    np_rng = np.random.default_rng(seed)
    pi = np.full(K_h, 1.0 / K_h, dtype=np.float64)
    p_skip = np.full((S, K_h), 0.25, dtype=np.float64)
    p_adv = np.full((S, K_h), 0.75, dtype=np.float64)
    p_stay = np.zeros((S, K_h), dtype=np.float64)
    for s in stay_allowed:
        p_skip[s, :] = 0.20
        p_adv[s, :] = 0.55
        p_stay[s, :] = 0.25

    T_adv = np_rng.dirichlet(np.full(K_h, 2.0), size=(S, K_h))
    T_stay = np_rng.dirichlet(np.full(K_h, 2.0), size=(S, K_h))
    E = np.zeros((S, K_h, V_g), dtype=np.float64)

    # Positional warm-start of emission priors without manual slot rules
    layer_g = [Counter() for _ in range(S)]
    for gs, wt in parsed:
        Lg = len(gs)
        for j, g in enumerate(gs):
            s_approx = min(S - 1, int((j * S) / max(1, Lg)))
            layer_g[s_approx][g2id.get(g, unk_id)] += wt
    for s in range(S):
        base = np.array([layer_g[s].get(gid, 0.2) + 0.2 for gid in range(V_g)], dtype=np.float64)
        base /= base.sum()
        for h in range(K_h):
            noise = np_rng.dirichlet(np.full(V_g, 0.8))
            E[s, h] = 0.80 * base + 0.20 * noise
            E[s, h] /= E[s, h].sum()

    # Vectorized exact Baum-Welch Forward-Backward grouped by word length L (~350x speedup)
    obs_seqs = [([g2id.get(g, unk_id) for g in gs], wt) for gs, wt in parsed]
    tot_chars_train = sum(len(gids) * wt for gids, wt in obs_seqs)
    by_len: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    len_buckets: dict[int, list[tuple[list[int], float]]] = defaultdict(list)
    for gids, wt in obs_seqs:
        len_buckets[len(gids)].append((gids, wt))
    for L, items in len_buckets.items():
        G_L = np.array([x[0] for x in items], dtype=np.int64)
        w_L = np.array([x[1] for x in items], dtype=np.float64)
        by_len[L] = (G_L, w_L)

    for it in range(n_iters):
        pi_acc = np.full(K_h, 1e-3, dtype=np.float64)
        skip_acc = np.full((S, K_h), 1e-2, dtype=np.float64)
        adv_acc = np.full((S, K_h, K_h), 1e-3, dtype=np.float64)
        stay_acc = np.full((S, K_h, K_h), 1e-3, dtype=np.float64)
        E_acc = np.full((S, K_h, V_g), 1e-3, dtype=np.float64)

        for L, (G_L, w_L) in by_len.items():
            B_L = G_L.shape[0]
            alpha = np.zeros((B_L, L + 1, S + 1, K_h), dtype=np.float64)
            alpha[:, 0, 0, :] = pi[None, :]
            for pos in range(L + 1):
                for s in range(S):
                    cur = alpha[:, pos, s, :]
                    if not np.any(cur > 0.0):
                        continue
                    alpha[:, pos, s + 1, :] += cur * p_skip[s][None, :]
                    if pos < L:
                        e_col = E[s][:, G_L[:, pos]].T  # (B_L, K_h)
                        alpha[:, pos + 1, s + 1, :] += ((cur * p_adv[s][None, :]) @ T_adv[s]) * e_col
                        if s in stay_allowed:
                            alpha[:, pos + 1, s, :] += ((cur * p_stay[s][None, :]) @ T_stay[s]) * e_col

            Z = alpha[:, L, S, :].sum(axis=1)
            valid = Z > 1e-250
            if not np.any(valid):
                continue

            beta = np.zeros((B_L, L + 1, S + 1, K_h), dtype=np.float64)
            beta[:, L, S, :] = 1.0
            for pos in range(L, -1, -1):
                for s in range(S - 1, -1, -1):
                    val = beta[:, pos, s + 1, :] * p_skip[s][None, :]
                    if pos < L:
                        e_col = E[s][:, G_L[:, pos]].T
                        val += p_adv[s][None, :] * ((e_col * beta[:, pos + 1, s + 1, :]) @ T_adv[s].T)
                        if s in stay_allowed:
                            val += p_stay[s][None, :] * ((e_col * beta[:, pos + 1, s, :]) @ T_stay[s].T)
                    beta[:, pos, s, :] = val

            scale = np.where(valid, w_L / np.maximum(Z, 1e-250), 0.0)
            pi_acc += (alpha[:, 0, 0, :] * beta[:, 0, 0, :] * scale[:, None]).sum(axis=0)
            for pos in range(L + 1):
                for s in range(S):
                    a_ps = alpha[:, pos, s, :]
                    if not np.any(a_ps > 0.0):
                        continue
                    skip_acc[s] += (a_ps * p_skip[s][None, :] * beta[:, pos, s + 1, :] * scale[:, None]).sum(axis=0)
                    if pos < L:
                        g_vec = G_L[:, pos]
                        e_col = E[s][:, g_vec].T
                        eb_next = e_col * beta[:, pos + 1, s + 1, :]
                        a_adv_sc = a_ps * (p_adv[s][None, :] * scale[:, None])
                        adv_acc[s] += (a_adv_sc.T @ eb_next) * T_adv[s]
                        g_adv_tgt = (a_adv_sc @ T_adv[s]) * eb_next
                        np.add.at(E_acc[s].T, g_vec, g_adv_tgt)
                        if s in stay_allowed:
                            eb_stay = e_col * beta[:, pos + 1, s, :]
                            a_st_sc = a_ps * (p_stay[s][None, :] * scale[:, None])
                            stay_acc[s] += (a_st_sc.T @ eb_stay) * T_stay[s]
                            g_st_tgt = (a_st_sc @ T_stay[s]) * eb_stay
                            np.add.at(E_acc[s].T, g_vec, g_st_tgt)

        # MDL pruning on final third of EM iterations
        prune = 0.25 if it >= int(n_iters * 0.65) else 0.0
        if prune > 0:
            E_acc = np.where(E_acc >= prune, E_acc, 1e-4)
            adv_acc = np.where(adv_acc >= prune, adv_acc, 1e-4)
            stay_acc = np.where(stay_acc >= prune, stay_acc, 1e-4)

        pi = pi_acc / pi_acc.sum()
        for s in range(S):
            adv_row = adv_acc[s].sum(axis=1)
            stay_row = stay_acc[s].sum(axis=1) if s in stay_allowed else np.zeros(K_h)
            tot_h = skip_acc[s] + adv_row + stay_row
            p_skip[s] = skip_acc[s] / tot_h
            p_adv[s] = adv_row / tot_h
            p_stay[s] = (stay_row / tot_h) if s in stay_allowed else 0.0
            T_adv[s] = adv_acc[s] / np.maximum(adv_acc[s].sum(axis=1, keepdims=True), 1e-12)
            T_stay[s] = stay_acc[s] / np.maximum(stay_acc[s].sum(axis=1, keepdims=True), 1e-12)
            E[s] = (E_acc[s] + 1e-3) / np.maximum((E_acc[s] + 1e-3).sum(axis=1, keepdims=True), 1e-12)

    # Count effective active parameters for BIC/MDL
    n_params = int((E > 0.01).sum() + (T_adv > 0.02).sum() + (T_stay[list(stay_allowed)] > 0.02).sum() + 2 * S * K_h)
    mdl_penalty_bits = 0.5 * n_params * math.log2(max(2.0, float(len(obs_seqs))))

    # Extract readable slot chart L0..L5
    slot_chart = []
    for s in range(S):
        mean_skip = float(np.mean(p_skip[s]))
        mean_stay = float(np.mean(p_stay[s]))
        # Weighted glyph marginal for layer s
        g_marg = E[s].mean(axis=0)
        top_idx = np.argsort(-g_marg)[:8]
        top_glyphs = [(glyph_vocab[j], round(float(g_marg[j]), 3)) for j in top_idx if g_marg[j] > 0.015]
        slot_chart.append(
            {
                "layer": f"L{s}",
                "skip_prob": round(mean_skip, 3),
                "stay_prob": round(mean_stay, 3),
                "top_glyphs": top_glyphs,
            }
        )

    def _sample_word(r: random.Random) -> str:
        for _ in range(16):
            h = r.choices(range(K_h), weights=pi.tolist())[0]
            out_g: list[str] = []
            s = 0
            steps = 0
            while s < S and steps < 14:
                steps += 1
                ps_k, pa_k, pst_k = float(p_skip[s, h]), float(p_adv[s, h]), float(p_stay[s, h])
                u = r.random() * (ps_k + pa_k + pst_k)
                if u < ps_k:
                    s += 1
                elif u < ps_k + pa_k:
                    h = r.choices(range(K_h), weights=T_adv[s, h].tolist())[0]
                    gid = r.choices(range(V_g), weights=E[s, h].tolist())[0]
                    g_str = glyph_vocab[gid]
                    if g_str != "<UNK>":
                        out_g.append(g_str)
                    s += 1
                else:
                    h = r.choices(range(K_h), weights=T_stay[s, h].tolist())[0]
                    gid = r.choices(range(V_g), weights=E[s, h].tolist())[0]
                    g_str = glyph_vocab[gid]
                    if g_str != "<UNK>":
                        out_g.append(g_str)
            if out_g:
                return "".join(out_g)
        return "daiin"

    return {
        "S": S,
        "K_h": K_h,
        "glyph_vocab": glyph_vocab,
        "g2id": g2id,
        "unk_id": unk_id,
        "pi": pi,
        "p_skip": p_skip,
        "p_adv": p_adv,
        "p_stay": p_stay,
        "T_adv": T_adv,
        "T_stay": T_stay,
        "E": E,
        "stay_allowed": stay_allowed,
        "n_params": n_params,
        "mdl_penalty_bits": float(mdl_penalty_bits),
        "mdl_bits_per_char_overhead": float(mdl_penalty_bits / max(1.0, tot_chars_train)),
        "slot_chart": slot_chart,
        "sample_word_fn": _sample_word,
    }


def eval_mdl_slot_automaton(automaton: dict, eval_words: list[str], seen_vocab: set[str]) -> dict:
    """Evaluate induced 6-layer automaton on seen vs unseen Odd hapax word types."""
    g2id = automaton["g2id"]
    unk_id = automaton["unk_id"]

    def _bits_per_char(word_list: list[str]) -> tuple[float, int]:
        if not word_list:
            return 0.0, 0
        tot_bits = 0.0
        tot_chars = 0
        for w in word_list:
            gs = [g2id.get(g, unk_id) for g in tokenize_glyphs(w)]
            if not gs:
                continue
            p = _score_word_automaton(
                gs,
                automaton["pi"],
                automaton["p_skip"],
                automaton["p_adv"],
                automaton["p_stay"],
                automaton["T_adv"],
                automaton["T_stay"],
                automaton["E"],
                automaton["stay_allowed"],
            )
            tot_bits += -math.log2(p)
            tot_chars += len(w)
        return float(tot_bits / max(1, tot_chars)), int(tot_chars)

    odd_types = sorted(set(w for w in eval_words if w))
    seen_types = [w for w in odd_types if w in seen_vocab]
    unseen_types = [w for w in odd_types if w not in seen_vocab]

    bpc_seen, c_seen = _bits_per_char(seen_types)
    bpc_unseen, c_unseen = _bits_per_char(unseen_types)
    bpc_all, _ = _bits_per_char(odd_types)
    return {
        "n_odd_seen_types": len(seen_types),
        "n_odd_unseen_types": len(unseen_types),
        "odd_seen_bits_per_char": round(bpc_seen, 4),
        "odd_unseen_hapax_bits_per_char": round(bpc_unseen, 4),
        "oov_gap_bits_per_char": round(bpc_unseen - bpc_seen, 4),
        "odd_all_types_bits_per_char": round(bpc_all, 4),
        "mdl_total_bits_per_char": round(bpc_all + automaton["mdl_bits_per_char_overhead"], 4),
        "chars_evaluated": c_seen + c_unseen,
    }


# ---------------------------------------------------------------------------
# Engine B2: G9_PseudoLing_HPYP_Automaton + Fixed G8b Cipher Baseline
# ---------------------------------------------------------------------------


def fit_unsupervised_hmm(
    segs: list[list[int]],
    V_obs: int,
    K_states: int = 8,
    n_iters: int = 28,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit unsupervised discrete HMM (pi, A, E) via Baum-Welch EM on GPU or CPU."""
    dev = get_device()
    pk = pack_ctx_segments_gpu(segs, None, v_types=V_obs, c_types=1, device=dev)
    if pk["N"] == 0:
        return (
            np.full(K_states, 1.0 / K_states),
            np.full((K_states, K_states), 1.0 / K_states),
            np.full((V_obs, K_states), 1.0 / V_obs),
        )

    np_rng = np.random.default_rng(seed)
    pi = np.full(K_states, 1.0 / K_states, dtype=np.float32)
    A = np.full((K_states, K_states), 0.7 / K_states, dtype=np.float32) + np.eye(K_states, dtype=np.float32) * 0.3
    A /= A.sum(axis=1, keepdims=True)
    E = np_rng.dirichlet(np.full(V_obs, 0.8), size=K_states).T.astype(np.float32)

    pi_t = torch.tensor(pi, device=dev)
    A_t = torch.tensor(A, device=dev)
    E_t = torch.tensor(E, device=dev)

    obs_t, lens_t, mask_t = pk["obs_t"], pk["lens_t"], pk["mask_t"]
    N, L_max = pk["N"], pk["L_max"]
    p_v = pk["p_v"]

    with torch.no_grad():
        for _ in range(n_iters):
            alpha = torch.zeros((N, L_max, K_states), device=dev, dtype=torch.float32)
            scales = torch.ones((N, L_max), device=dev, dtype=torch.float32)
            for t in range(L_max):
                act = t < lens_t
                if not act.any():
                    break
                prior = pi_t.unsqueeze(0).expand(N, K_states) if t == 0 else torch.matmul(alpha[:, t - 1, :], A_t)
                p = prior * E_t[obs_t[:, t], :]
                s = torch.clamp(p.sum(dim=-1, keepdim=True), min=1e-30)
                alpha[act, t, :] = p[act] / s[act]
                scales[act, t] = s[act, 0]

            beta = torch.ones((N, L_max, K_states), device=dev, dtype=torch.float32)
            for t in range(L_max - 2, -1, -1):
                act_n = (t + 1) < lens_t
                if not act_n.any():
                    continue
                msg = torch.matmul(E_t[obs_t[:, t + 1], :] * beta[:, t + 1, :], A_t.T)
                beta[act_n, t, :] = msg[act_n] / scales[act_n, t + 1, None]

            gamma = alpha * beta * mask_t.unsqueeze(-1).float()
            gamma /= torch.clamp(gamma.sum(dim=-1, keepdim=True), min=1e-30)

            # Update pi, A, E
            pi_new = gamma[:, 0, :].sum(dim=0) + 1e-2
            pi_t = pi_new / pi_new.sum()

            A_acc = torch.full((K_states, K_states), 1e-2, device=dev, dtype=torch.float32)
            for t in range(L_max - 1):
                act_n = (t + 1) < lens_t
                if not act_n.any():
                    continue
                eb = (E_t[obs_t[act_n, t + 1], :] * beta[act_n, t + 1, :]) / scales[act_n, t + 1, None]
                xi = torch.einsum("bi,ij,bj->ij", alpha[act_n, t, :], A_t, eb)
                A_acc += xi
            A_t = A_acc / torch.clamp(A_acc.sum(dim=1, keepdim=True), min=1e-12)

            E_acc = torch.zeros((V_obs, K_states), device=dev, dtype=torch.float32) + 0.02 * p_v.unsqueeze(1)
            E_acc.scatter_add_(0, obs_t[mask_t].unsqueeze(1).expand(-1, K_states), gamma[mask_t])
            E_t = E_acc / torch.clamp(E_acc.sum(dim=0, keepdim=True), min=1e-12)

    return (
        pi_t.detach().cpu().numpy().astype(np.float64),
        A_t.detach().cpu().numpy().astype(np.float64),
        E_t.detach().cpu().numpy().astype(np.float64),
    )


def train_g9_pseudoling_even(
    even_pgs: list[dict],
    tsv_unglued_by_page: dict[str, list[str]],
    seed: int = 42,
) -> dict:
    """Train zero-language G9_PseudoLing_HPYP_Automaton strictly from Even pages."""
    from experiments.exp03_layer_peeling_cryptanalysis import macro_class
    from experiments.exp04_bimodal_scribe_benchmark import make_sampler
    from experiments.exp14_g8_full_closure_vs_verba_ignota import train_g8_even

    base = train_g8_even(even_pgs, tsv_unglued_by_page)
    freq_even = base["freq_even"]

    # Collect crystallized whole words (freq >= 2) & position-specific innovation shares
    whole_by_ce_pos: dict[tuple[str, tuple[str, str]], Counter[str]] = defaultdict(Counter)
    whole_by_ce_all: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    full_last_words: Counter[str] = Counter()
    full_last_by_prev_end: dict[str, Counter[str]] = defaultdict(Counter)

    pos_tot = {"start": 0, "mid": 0, "end": 0}
    pos_sing = {"start": 0, "mid": 0, "end": 0}
    edge_init_cnt: dict[str, Counter[str]] = {"para_start": Counter(), "line_start": Counter(), "post_break": Counter()}
    edge_final_cnt: dict[str, Counter[str]] = {"pre_break": Counter(), "full_last": Counter(), "para_end": Counter()}

    ce_segs: list[list[tuple[str, str]]] = []
    all_even_words: list[str] = []

    for pg in even_pgs:
        for ln in pg["lines"]:
            ws = ln["words"]
            L = len(ws)
            bset = set(ln["break_after"])
            cur_ce: list[tuple[str, str]] = []
            for i, w in enumerate(ws):
                all_even_words.append(w)
                is_first = i == 0
                is_after_b = (i - 1) in bset
                is_pre_b = i in bset
                is_full_last = (i == L - 1) and (not ln["is_para_end"]) and L >= 4
                is_end = (i == L - 1) or is_pre_b
                pos_key = "start" if (is_first or is_after_b) else ("end" if is_end else "mid")
                pos_tot[pos_key] += 1
                if freq_even[w] == 1:
                    pos_sing[pos_key] += 1

                if is_first:
                    edge_init_cnt["para_start" if ln["is_para_start"] else "line_start"][w] += 1
                elif is_after_b:
                    edge_init_cnt["post_break"][w] += 1
                if is_pre_b:
                    edge_final_cnt["pre_break"][w] += 1
                elif is_full_last:
                    edge_final_cnt["full_last"][w] += 1
                    full_last_words[w] += 1
                    if i > 0 and (i - 1) not in bset:
                        full_last_by_prev_end[ws[i - 1][-1]][w] += 1
                elif i == L - 1:
                    edge_final_cnt["para_end"][w] += 1

                sk = peel_skeleton(
                    w,
                    is_line_first=is_first,
                    is_line_last=(i == L - 1),
                    is_para_start=(is_first and ln["is_para_start"]),
                )
                ce = (sk["core_skel"] or "-", sk["end_skel"] or "-")
                if freq_even[w] >= 2:
                    whole_by_ce_pos[(pos_key, ce)][w] += freq_even[w]
                    whole_by_ce_all[ce][w] += 1

                cur_ce.append(ce)
                if i in bset:
                    if len(cur_ce) >= 2:
                        ce_segs.append(cur_ce)
                    cur_ce = []
            if len(cur_ce) >= 2:
                ce_segs.append(cur_ce)

    # Neighbour (seam) ratio P(first | prev last) / P(first), same-segment pairs, add-0.5 smoothed
    pair_cnt: Counter[tuple[str, str]] = Counter()
    for pg in even_pgs:
        for ln in pg["lines"]:
            bset = set(ln["break_after"])
            for i in range(len(ln["words"]) - 1):
                if i not in bset:
                    pair_cnt[(ln["words"][i][-1], ln["words"][i + 1][0])] += 1
    n_pair = sum(pair_cnt.values())
    last_cnt, first_cnt = Counter(), Counter()
    for (a, b), c in pair_cnt.items():
        last_cnt[a] += c
        first_cnt[b] += c
    seam_ratio = {
        a: {b: ((pair_cnt[(a, b)] + 0.5 * first_cnt[b] / n_pair) / (last_cnt[a] + 0.5)) / (first_cnt[b] / n_pair) for b in first_cnt}
        for a in last_cnt
    }

    # Unsupervised 8-state cadence HMM over top-192 (core_skel, end_skel) + 1 rare bin
    ce_cnt = Counter(ce for seg in ce_segs for ce in seg)
    top_ce = [ce for ce, _ in ce_cnt.most_common(192)]
    ce2id = {ce: i for i, ce in enumerate(top_ce)}
    rare_id = len(top_ce)
    id_segs = [[ce2id.get(ce, rare_id) for ce in seg] for seg in ce_segs]
    pi_cad, A_cad, E_cad = fit_unsupervised_hmm(id_segs, V_obs=rare_id + 1, K_states=8, n_iters=28, seed=seed)

    # Induce unsupervised 6-layer slot-lattice automaton over Even word types (zero external language)
    slot_auto = induce_mdl_slot_automaton(all_even_words, mode="types", S=6, K_h=6, n_iters=20, seed=seed)

    # Direct Even empirical innovation (singleton) rates -> controls 13_hapax_mid_to_edge_ratio organically
    p_innov = {
        k: min(0.45, max(0.03, (pos_sing[k] / max(1, pos_tot[k])) * 1.15))
        for k in ("start", "mid", "end")
    }

    # Prebuild state-to-ce samplers
    ce_list = top_ce + [("__RARE__", "__RARE__")]
    state_ce_samplers = []
    for k in range(8):
        wts = E_cad[:, k].tolist()
        state_ce_samplers.append((ce_list, wts))

    # Store crystallized whole words & edge word samplers
    whole_pos_smp = {k: make_sampler(v) for k, v in whole_by_ce_pos.items()}
    whole_all_smp = {k: make_sampler(v) for k, v in whole_by_ce_all.items()}
    rare_ce_pool = [(ce, float(c)) for ce, c in ce_cnt.items() if ce not in ce2id]
    if not rare_ce_pool:
        rare_ce_pool = [(top_ce[-1], 1.0)]

    # Marginal word pools by edge slot for productive innovation & fallback
    edge_init_smp = {k: make_sampler(v or freq_even) for k, v in edge_init_cnt.items()}
    edge_final_smp = {k: make_sampler(v or freq_even) for k, v in edge_final_cnt.items()}
    mid_all_words = make_sampler(Counter({w: c for w, c in freq_even.items() if c >= 2}))

    return {
        **base,
        "pi_cad": pi_cad,
        "A_cad": A_cad,
        "E_cad": E_cad,
        "top_ce": top_ce,
        "ce2id": ce2id,
        "ce_list": ce_list,
        "state_ce_samplers": state_ce_samplers,
        "rare_ce_items": [x[0] for x in rare_ce_pool],
        "rare_ce_wts": [x[1] for x in rare_ce_pool],
        "whole_pos_smp": whole_pos_smp,
        "whole_all_smp": whole_all_smp,
        "full_last_words_smp": make_sampler(full_last_words or Counter({"daiin": 1})),
        "full_last_by_prev_end": {k: make_sampler(v) for k, v in full_last_by_prev_end.items()},
        "edge_init_smp": edge_init_smp,
        "edge_final_smp": edge_final_smp,
        "mid_all_words": mid_all_words,
        "p_innov": p_innov,
        "slot_automaton": slot_auto,
        "macro_class_fn": macro_class,
        "seam_ratio": seam_ratio,
    }


def _mutate_slot_novel_word(w: str, rng: random.Random, pos_key: str) -> str:
    """Light edge-conditioning without external language."""
    if pos_key == "start" and len(w) >= 3 and rng.random() < 0.35 and w[0] not in ("d", "y", "s", "q"):
        w = rng.choice(("d", "y", "s")) + w
    elif pos_key == "end" and len(w) >= 4 and w.endswith(("ee", "eey")):
        w = w.replace("ee", "e")
    return w


def simulate_g9_pseudoling(
    odd_layout: list[dict],
    g9_model: dict,
    rng: random.Random,
    reset_each_line: bool = True,
    seam_beta: float = 0.0,
    seam_tries: int = 12,
) -> list[dict]:
    """Generate held-out Odd pages via zero-language G9_PseudoLing_HPYP_Automaton.

    seam_beta > 0: each non-initial word is redrawn (up to seam_tries) until accepted with
    probability (P(first|prev last)/P(first))**beta / max; 0 keeps the original generator exactly.
    """
    from experiments.exp04_bimodal_scribe_benchmark import sample_one
    from experiments.exp07_g7_stateful_cipher_closure import _apply_glue
    from experiments.exp14_g8_full_closure_vs_verba_ignota import realize_g8_word

    pi_cad = g9_model["pi_cad"]
    A_cad = g9_model["A_cad"]
    ce_list = g9_model["ce_list"]
    E_cad = g9_model["E_cad"]
    w0_seam = g9_model["w0_seam_logp"]
    lead_char = g9_model["core_lead_char"]
    whole_pos_smp = g9_model["whole_pos_smp"]
    whole_all_smp = g9_model["whole_all_smp"]
    p_innov = g9_model["p_innov"]
    sample_auto = g9_model["slot_automaton"]["sample_word_fn"]
    macro_fn = g9_model["macro_class_fn"]
    mean_e = sum(g9_model["page_e_rates"]) / len(g9_model["page_e_rates"])

    out_pages = []
    np_rng = np.random.default_rng(rng.randrange(1, 10**9))

    for pg in odd_layout:
        pg_e = rng.choice(g9_model["page_e_rates"])
        e_bias = max(0.0, min(0.45, 0.20 + (pg_e - mean_e)))
        # Folio-specific topical mixture over 8 latent cadence states
        folio_tilt = np_rng.dirichlet(np.full(8, 0.55)) * 8.0
        cur_state = int(rng.choices(range(8), weights=(pi_cad * folio_tilt).tolist())[0])
        folio_cache: list[str] = []

        sim_lines = []
        for ln in pg["lines"]:
            if ln["is_para_start"] or reset_each_line:
                cur_state = int(rng.choices(range(8), weights=(pi_cad * folio_tilt).tolist())[0])

            n_toks = len(ln["words"])
            bset = set(ln["break_after"])
            ws: list[str] = []
            sticky_g: str | None = None
            prev_cs: str | None = None
            rare_prev: str | None = None

            for i in range(n_toks):
                snap = (cur_state, sticky_g, prev_cs, rare_prev, len(folio_cache))
                use_seam = seam_beta > 0 and i > 0 and (i - 1) not in set(ln["break_after"])
                for attempt in range((seam_tries if use_seam else 1) + 1):
                    if len(ws) > i:
                        if not use_seam or attempt == seam_tries:
                            break
                        row = g9_model["seam_ratio"].get(ws[i - 1][-1])
                        if not row or rng.random() < (row.get(ws[i][0], 1.0) / max(row.values())) ** seam_beta:
                            break
                        ws.pop()
                        cur_state, sticky_g, prev_cs, rare_prev = snap[:4]
                        del folio_cache[snap[4]:]
                    is_first = i == 0
                    is_after_b = (i - 1) in bset
                    is_pre_b = i in bset
                    is_full_last = (i == n_toks - 1) and (not ln["is_para_end"]) and n_toks >= 4
                    is_edge_clip = is_pre_b or (i == n_toks - 1 and not ln["is_para_end"])
                    is_boundary = is_first or is_after_b or is_pre_b or (i == n_toks - 1)
                    pos_key = "start" if (is_first or is_after_b) else ("end" if is_boundary else "mid")

                    if is_first or is_after_b:
                        sticky_g = None
                        prev_cs = None
                        rare_prev = None

                    # Advance 8-state latent cadence HMM
                    t_wts = (A_cad[cur_state] * (0.45 + 0.55 * folio_tilt)).tolist()
                    cur_state = int(rng.choices(range(8), weights=t_wts)[0])

                    # Boundary or exact rare-echo branch
                    if is_full_last:
                        prev_c = ws[-1][-1] if (ws and i > 0 and (i - 1) not in bset) else ""
                        smp_fl = g9_model["full_last_by_prev_end"].get(prev_c) or g9_model["full_last_words_smp"]
                        w = sample_one(*smp_fl, rng)
                        if rng.random() < p_innov["end"]:
                            w = _mutate_slot_novel_word(sample_auto(rng), rng, "end")
                            if rng.random() < 0.21 and not w.endswith("m"):
                                w = (w[:-1] if len(w) >= 3 and w[-1] in ("y", "n", "r", "l") else w) + "am"
                        ws.append(w)
                        continue

                    if not is_boundary and rare_prev is not None and rng.random() < g9_model["rare_echo_prob"] * 1.15:
                        ws.append(rare_prev)
                        rare_prev = None
                        continue

                    # Select (cs, es) from cadence state conditioned on surface seam & sticky gallows
                    if is_first:
                        if rng.random() < p_innov["start"]:
                            w = _mutate_slot_novel_word(sample_auto(rng), rng, "start")
                        else:
                            ekey = "para_start" if ln["is_para_start"] else "line_start"
                            w = sample_one(*g9_model["edge_init_smp"][ekey], rng)
                        sk = peel_skeleton(w, is_line_first=True, is_para_start=ln["is_para_start"])
                        prev_cs = sk["core_skel"]
                        g = extract_gallows(w)
                        if g in ("k", "t"):
                            sticky_g = g
                        ws.append(w)
                        continue

                    if is_after_b:
                        if rng.random() < p_innov["start"]:
                            w = _mutate_slot_novel_word(sample_auto(rng), rng, "start")
                        else:
                            w = sample_one(*g9_model["edge_init_smp"]["post_break"], rng)
                        sk = peel_skeleton(w, is_line_first=True)
                        prev_cs = sk["core_skel"]
                        g = extract_gallows(w)
                        if g in ("k", "t"):
                            sticky_g = g
                        ws.append(w)
                        continue

                    if is_pre_b or (i == n_toks - 1):
                        if rng.random() < p_innov["end"]:
                            w = _mutate_slot_novel_word(sample_auto(rng), rng, "end")
                        else:
                            ekey = "pre_break" if is_pre_b else "para_end"
                            w = sample_one(*g9_model["edge_final_smp"][ekey], rng)
                        ws.append(w)
                        continue

                    # Mid-line: Draw from folio cache or 8-state cadence HMM + HPYP crystallized vs slot-automaton
                    if rng.random() < p_innov["mid"]:
                        w = sample_auto(rng)
                        cs = peel_skeleton(w)["core_skel"]
                    elif folio_cache and rng.random() < 0.14:
                        prev_w = ws[-1]
                        seam_tbl = w0_seam.get((prev_w[-1], macro_fn(prev_w)), {})
                        cands_fc = rng.sample(folio_cache, min(4, len(folio_cache)))
                        wts_fc = [math.exp(0.8 * seam_tbl.get(cw[0], 0.0)) for cw in cands_fc]
                        w = rng.choices(cands_fc, weights=wts_fc)[0]
                        cs = peel_skeleton(w)["core_skel"]
                    else:
                        prev_w = ws[-1]
                        pe = prev_w[-1]
                        pm = macro_fn(prev_w)
                        seam_tbl = w0_seam.get((pe, pm), {})
                        # Sample 10 candidate skeletons from current latent state E_cad[:, cur_state] and reweight by seam/sticky/edit
                        cand_idx = rng.choices(range(len(ce_list)), weights=E_cad[:, cur_state].tolist(), k=10)
                        cand_scores = []
                        cand_ces = []
                        for idx_ce in cand_idx:
                            ce = ce_list[idx_ce]
                            if ce[0] == "__RARE__":
                                ce = rng.choices(g9_model["rare_ce_items"], weights=g9_model["rare_ce_wts"])[0]
                            cand_ces.append(ce)
                            lc = lead_char.get(ce[0], "a")
                            sc = math.exp(1.15 * seam_tbl.get(lc, 0.0))
                            if prev_cs is not None and fast_edit_le2(prev_cs, ce[0]) <= 1:
                                sc *= 2.4
                            if sticky_g is not None and sticky_g in ce[0]:
                                sc *= 1.8
                            cand_scores.append(max(1e-6, sc))
                        cs, es = rng.choices(cand_ces, weights=cand_scores)[0]

                        smp_w = whole_pos_smp.get(("mid", (cs, es))) or whole_all_smp.get((cs, es))
                        if smp_w:
                            w = sample_one(*smp_w, rng)
                        else:
                            jsmp = g9_model["joint_seam_full"].get((pe, pm)) or g9_model["joint_seam_base"].get(pe)
                            pref = sample_one(*jsmp, rng)[0] if jsmp else "-"
                            w = realize_g8_word(pref, cs, es, g9_model, e_bias, is_edge_clip, False, rng)
                            w = _apply_glue(w, is_first, is_edge_clip, g9_model, rng)

                    ws.append(w)
                    if len(folio_cache) < 24 and rng.random() < 0.35:
                        folio_cache.append(w)
                    prev_cs = cs
                    g = extract_gallows(w)
                    if g in ("k", "t"):
                        sticky_g = g
                    rare_prev = w if (not is_boundary and g9_model["freq_even"].get(w, 0) <= 5) else None

            sim_lines.append({**ln, "words": ws})
        out_pages.append({"page": pg["page"], "lines": sim_lines})
    return out_pages


def simulate_g8b_cipher_fixed(
    words: list[str],
    lang: str,
    odd_layout: list[dict],
    g9_model: dict,
    rng: random.Random,
    top_k_syls: int = 128,
) -> list[dict]:
    """Fixed G8b_StatefulCipher eliminating line-end -m double-counting and preserving whole-word homophones."""
    from experiments.exp04_bimodal_scribe_benchmark import sample_one
    from experiments.exp05_syllable_decipherment_gate import syllabify_corpus
    from experiments.exp07_g7_stateful_cipher_closure import _apply_glue, build_g7_homophone_table
    from experiments.exp14_g8_full_closure_vs_verba_ignota import realize_g8_word

    need = sum(len(ln["words"]) for pg in odd_layout for ln in pg["lines"]) + 2000
    syls = syllabify_corpus(words, lang, max_syls=max(25000, need))
    syl_bins = build_g7_homophone_table(g9_model, syls, top_k=top_k_syls)
    fallback = next(iter(syl_bins.values()))

    mean_e = sum(g9_model["page_e_rates"]) / len(g9_model["page_e_rates"])
    bsmp = g9_model["bound_samplers"]
    w0_seam = g9_model["w0_seam_logp"]
    lead_char = g9_model["core_lead_char"]
    whole_all = g9_model["whole_all_smp"]
    macro_fn = g9_model["macro_class_fn"]
    pos = rng.randint(0, max(0, len(syls) - 16000))

    out_pages = []
    for pg in odd_layout:
        pg_e = rng.choice(g9_model["page_e_rates"])
        e_bias = max(0.0, min(0.45, 0.20 + (pg_e - mean_e)))
        sim_lines = []
        for ln in pg["lines"]:
            n_toks = len(ln["words"])
            bset = set(ln["break_after"])
            ws: list[str] = []
            sticky_g: str | None = None
            prev_cs: str | None = None

            for i in range(n_toks):
                is_first = i == 0
                is_after_b = (i - 1) in bset
                is_pre_b = i in bset
                is_full_last = (i == n_toks - 1) and (not ln["is_para_end"]) and n_toks >= 4
                is_edge_clip = is_pre_b or (i == n_toks - 1 and not ln["is_para_end"])

                if is_first or is_after_b:
                    sticky_g = None
                    prev_cs = None

                syl = syls[pos % len(syls)]
                pos += 1
                cands = syl_bins.get(syl, fallback)

                if is_full_last:
                    # Direct full_line_last sampling without extra double-glued -m
                    prev_c = ws[-1][-1] if (ws and i > 0 and (i - 1) not in bset) else ""
                    smp_fl = g9_model["full_last_by_prev_end"].get(prev_c) or g9_model["full_last_words_smp"]
                    w = sample_one(*smp_fl, rng)
                    ws.append(w)
                    continue

                if is_first:
                    bkey = "para_start" if ln["is_para_start"] else "line_start"
                    pref = sample_one(*bsmp[bkey], rng)[0]
                    cs, es = rng.choices([(c, e) for c, e, _ in cands], weights=[wt for _, _, wt in cands])[0]
                elif is_after_b and "post_break" in bsmp:
                    pref = sample_one(*bsmp["post_break"], rng)[0]
                    cs, es = rng.choices([(c, e) for c, e, _ in cands], weights=[wt for _, _, wt in cands])[0]
                elif is_pre_b and "pre_break" in bsmp:
                    pref, _, es = sample_one(*bsmp["pre_break"], rng)
                    cs = rng.choices([c for c, _, _ in cands], weights=[wt for _, _, wt in cands])[0]
                else:
                    prev_w = ws[-1]
                    pe = prev_w[-1]
                    pm = macro_fn(prev_w)
                    seam_tbl = w0_seam.get((pe, pm), {})
                    scores = []
                    for c_cand, _e_cand, base_w in cands:
                        lc = lead_char.get(c_cand, "a")
                        mult = base_w * math.exp(1.25 * seam_tbl.get(lc, 0.0))
                        if prev_cs is not None and fast_edit_le2(prev_cs, c_cand) <= 1:
                            mult *= 2.4
                        if sticky_g is not None and sticky_g in c_cand:
                            mult *= 1.8
                        scores.append(max(1e-6, mult))
                    cs, es = rng.choices([(c, e) for c, e, _ in cands], weights=scores)[0]

                    p_smp = g9_model["pref_given_seam_cs"].get((pe, cs))
                    if p_smp:
                        p_items, p_wts = p_smp
                        adj_w = [
                            wt * math.exp(0.95 * seam_tbl.get((p[0] if p != "-" else lead_char.get(cs, "a")), 0.0))
                            for p, wt in zip(p_items, p_wts)
                        ]
                        pref = rng.choices(p_items, weights=adj_w)[0]
                    else:
                        jsmp = g9_model["joint_seam_full"].get((pe, pm)) or g9_model["joint_seam_base"].get(pe)
                        pref = sample_one(*jsmp, rng)[0] if jsmp else "-"

                if not is_first and not is_after_b and not is_pre_b and (cs, es) in whole_all and rng.random() < 0.72:
                    w = sample_one(*whole_all[(cs, es)], rng)
                else:
                    w = realize_g8_word(pref, cs, es, g9_model, e_bias, is_edge_clip, False, rng)
                    w = _apply_glue(w, is_first, is_edge_clip, g9_model, rng)

                ws.append(w)
                prev_cs = cs
                g = extract_gallows(w)
                if g in ("k", "t"):
                    sticky_g = g

            sim_lines.append({**ln, "words": ws})
        out_pages.append({"page": pg["page"], "lines": sim_lines})
    return out_pages


def build_super_unicity_planted_corpus(
    words: list[str],
    lang: str,
    layout_pages: list[dict],
    g8_model: dict,
    rng: random.Random,
    H_homophones: int = 10,
    null_frac: float = 0.30,
    contract_frac: float = 0.15,
    alberti_gallows: bool = False,
    rotor_period: int = 0,
    top_k_syls: int = 64,
    keep_in_vocab_only: bool = False,
    clean_pos_ctrl: bool = False,
) -> list[dict]:
    """Encrypt real plaintext onto Voynich layout under super-unicity regimes (H>=8, nulls, contractions, Alberti, Rotor)."""
    from experiments.exp04_bimodal_scribe_benchmark import sample_one
    from experiments.exp07_g7_stateful_cipher_closure import _apply_glue
    from experiments.exp08_homophonic_hmm_40corpora import strip_accents_base, universal_syllabify_word
    from experiments.exp14_g8_full_closure_vs_verba_ignota import realize_g8_word

    need = sum(len(ln["words"]) for pg in layout_pages for ln in pg["lines"]) * 2 + 2000
    syls_raw = [s for w in words for s in universal_syllabify_word(strip_accents_base(w), lang)]
    if len(syls_raw) < need and syls_raw:
        reps = (need // len(syls_raw)) + 1
        syls_raw = syls_raw * reps
    cnt = Counter(syls_raw)
    ordered_syls = [s for s, _ in cnt.most_common(top_k_syls)]
    top_set = set(ordered_syls)
    syls = [s for s in syls_raw if s in top_set] if keep_in_vocab_only else syls_raw
    if len(syls) < need and syls:
        syls = syls * ((need // len(syls)) + 1)

    if alberti_gallows:
        raw_cands = [
            ce for ce, _ in g8_model["core_end_cnt"].most_common(1200)
            if not any(g in ce[0] for g in ("k", "t", "p", "f")) and not any(g in ce[1] for g in ("k", "t", "p", "f"))
        ]
    else:
        raw_cands = [ce for ce, _ in g8_model["core_end_cnt"].most_common(1200)]

    need_bins = top_k_syls * H_homophones
    ordered_bins = raw_cands[:need_bins]
    while len(ordered_bins) < need_bins and raw_cands:
        ordered_bins.append(raw_cands[len(ordered_bins) % len(raw_cands)])

    # For rotor_period > 0, arrange ordered_bins into period-sized frequency strata sorted by glyph name
    rotor_bin_pos: dict[tuple[str, str], tuple[int, int]] = {}
    rotor_rings: list[list[tuple[str, str]]] = []
    if rotor_period > 0:
        for st in range(0, len(ordered_bins), rotor_period):
            blk = sorted(ordered_bins[st : st + rotor_period], key=lambda ce: f"{ce[0]}|{ce[1]}")
            r_idx = len(rotor_rings)
            rotor_rings.append(blk)
            for p_idx, ce in enumerate(blk):
                rotor_bin_pos[ce] = (r_idx, p_idx)

    syl_bins: dict[str, list[tuple[str, str, float]]] = defaultdict(list)
    for idx, ce in enumerate(ordered_bins):
        s = ordered_syls[idx % len(ordered_syls)]
        syl_bins[s].append((ce[0], ce[1], float(g8_model["core_end_cnt"].get(ce, 5))))
    fallback = syl_bins[ordered_syls[0]]
    rare_tail_bins = raw_cands[need_bins:] or ordered_bins

    null_pool = ordered_bins[: min(48, len(ordered_bins))]
    g_chars = ("k", "t", "p", "f")
    mean_e = sum(g8_model["page_e_rates"]) / len(g8_model["page_e_rates"])
    bsmp = g8_model["bound_samplers"]
    w0_seam = g8_model["w0_seam_logp"]
    lead_char = g8_model["core_lead_char"]
    macro_fn = g8_model["macro_class_fn"] if "macro_class_fn" in g8_model else (lambda w: "other")

    pos = rng.randint(0, max(0, len(syls) - 24000))
    line_idx = 0
    out_pages = []
    for pg in layout_pages:
        pg_e = rng.choice(g8_model["page_e_rates"])
        e_bias = max(0.0, min(0.45, 0.20 + (pg_e - mean_e)))
        sim_lines = []
        for ln in pg["lines"]:
            n_toks = len(ln["words"])
            bset = set(ln["break_after"])
            ws: list[str] = []
            reg = 0
            rotor_r = line_idx % rotor_period if rotor_period > 0 else 0
            line_idx += 1

            for i in range(n_toks):
                is_first = i == 0
                is_after_b = (i - 1) in bset
                is_pre_b = i in bset
                is_full_last = (i == n_toks - 1) and (not ln["is_para_end"])
                is_edge_clip = is_pre_b or is_full_last

                if is_first or is_after_b:
                    reg = 0

                if rng.random() < null_frac:
                    cs, es = rng.choice(null_pool)
                else:
                    syl_a = syls[pos % len(syls)]
                    pos += 1
                    if rng.random() < contract_frac:
                        syl_a = syls[pos % len(syls)]
                        pos += 1
                    if syl_a not in top_set:
                        cs, es = rng.choice(rare_tail_bins)
                    else:
                        cands = syl_bins.get(syl_a, fallback)
                        if ws and not is_first and not is_after_b:
                            prev_w = ws[-1]
                            seam_tbl = w0_seam.get((prev_w[-1], macro_fn(prev_w)), {})
                            wts = [max(1e-6, wt * math.exp(0.6 * seam_tbl.get(lead_char.get(c, "a"), 0.0))) for c, _, wt in cands]
                            cs, es = rng.choices([(c, e) for c, e, _ in cands], weights=wts)[0]
                        else:
                            cs, es = rng.choices([(c, e) for c, e, _ in cands], weights=[wt for _, _, wt in cands])[0]

                        if alberti_gallows:
                            if rng.random() < 0.22:
                                reg = rng.randrange(4)
                        elif rotor_period > 0 and (cs, es) in rotor_bin_pos:
                            r_idx, p_idx = rotor_bin_pos[(cs, es)]
                            blk = rotor_rings[r_idx]
                            cs, es = blk[(p_idx + rotor_r) % len(blk)]

                if clean_pos_ctrl:
                    pref = "-"
                elif is_first:
                    bkey = "para_start" if ln["is_para_start"] else "line_start"
                    pref = sample_one(*bsmp[bkey], rng)[0]
                elif is_after_b and "post_break" in bsmp:
                    pref = sample_one(*bsmp["post_break"], rng)[0]
                else:
                    pref = "-"

                if alberti_gallows:
                    if any(g in pref for g in g_chars):
                        pref = "-"
                    w = realize_g8_word(pref, cs, es, g8_model, e_bias, is_edge_clip and not clean_pos_ctrl, False, rng)
                    if not any(g in w for g in g_chars):
                        w = g_chars[reg] + w
                else:
                    w = realize_g8_word(pref, cs, es, g8_model, e_bias, is_edge_clip and not clean_pos_ctrl, is_full_last and not clean_pos_ctrl, rng)
                    if not clean_pos_ctrl:
                        w = _apply_glue(w, is_first, is_edge_clip, g8_model, rng)
                ws.append(w)

            sim_lines.append({**ln, "words": ws})
        out_pages.append({"page": pg["page"], "lines": sim_lines})
    return out_pages
