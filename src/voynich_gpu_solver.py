"""GPU-accelerated (PyTorch CUDA) 2-stage Sinkhorn-EM cipher solver & exact 2nd-order HMM engine.

Stage 1: 32 parallel 1st-order Scaled Forward-Backward EM restarts with Sinkhorn-Knopp OT M-step
         (breaks symmetry rapidly without collapsing to single high-frequency states like "et et et").
Stage 2: Top-4 restarts refined via exact 2nd-order (3-gram) Forward-Backward EM on GPU using
         j-batched matrix multiplies (zero O(B*M^3) allocation) + relaxed marginal regularizer.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np
import torch


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_closed_3gram_lm(
    unit_stream: list[str],
    m_units: int = 64,
    alpha2: float = 0.06,
    alpha3: float = 0.12,
    device: torch.device | None = None,
) -> dict:
    """Build closed top-M forward & time-reversed 3-gram language models with Witten-Bell backoff."""
    dev = device or get_device()
    cnt = Counter(unit_stream)
    top_units = [u for u, _ in cnt.most_common(m_units)]
    M = len(top_units)
    u2id = {u: i for i, u in enumerate(top_units)}
    ids = [u2id.get(u, -1) for u in unit_stream]

    def _fit_dir(seq: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        c1 = np.full(M, 1e-3, dtype=np.float64)
        c2 = np.zeros((M, M), dtype=np.float64)
        c3 = np.zeros((M, M, M), dtype=np.float64)

        for a in seq:
            if a >= 0:
                c1[a] += 1.0
        for a, b in zip(seq[:-1], seq[1:]):
            if a >= 0 and b >= 0:
                c2[a, b] += 1.0
        for a, b, c in zip(seq[:-2], seq[1:-1], seq[2:]):
            if a >= 0 and b >= 0 and c >= 0:
                c3[a, b, c] += 1.0

        q = c1 / c1.sum()
        q = np.maximum(q, 1e-5)
        q /= q.sum()

        row2 = c2.sum(axis=1, keepdims=True)
        w2 = row2 / (row2 + alpha2 * M)
        p2_emp = np.divide(c2, np.maximum(row2, 1.0))
        P2 = w2 * p2_emp + (1.0 - w2) * q[None, :]
        P2 = 0.96 * P2 + 0.04 * q[None, :]
        P2 /= P2.sum(axis=1, keepdims=True)

        row3 = c3.sum(axis=2, keepdims=True)
        w3 = row3 / (row3 + alpha3 * M)
        p3_emp = np.divide(c3, np.maximum(row3, 1.0))
        P3 = w3 * p3_emp + (1.0 - w3) * P2[None, :, :]
        P3 = 0.94 * P3 + 0.06 * P2[None, :, :]
        P3 /= P3.sum(axis=2, keepdims=True)

        L2 = np.log2(np.maximum(P2, 1e-12) / q[None, :])
        L3 = np.log2(np.maximum(P3, 1e-12) / q[None, None, :])
        return (
            q.astype(np.float32),
            P2.astype(np.float32),
            P3.astype(np.float32),
            L2.astype(np.float32),
            L3.astype(np.float32),
        )

    q_f, P2_f, P3_f, L2_f, L3_f = _fit_dir(ids)
    _, P2_r, P3_r, L2_r, L3_r = _fit_dir(list(reversed(ids)))

    return {
        "M": M,
        "top_units": top_units,
        "unit_to_id": u2id,
        "q_np": q_f,
        "P2_fwd_np": P2_f,
        "P3_fwd_np": P3_f,
        "P2_rev_np": P2_r,
        "P3_rev_np": P3_r,
        "q": torch.tensor(q_f, device=dev),
        "P2_fwd": torch.tensor(P2_f, device=dev),
        "P3_fwd": torch.tensor(P3_f, device=dev),
        "P2_rev": torch.tensor(P2_r, device=dev),
        "P3_rev": torch.tensor(P3_r, device=dev),
        "L2_fwd": torch.tensor(L2_f, device=dev),
        "L3_fwd": torch.tensor(L3_f, device=dev),
        "L2_rev": torch.tensor(L2_r, device=dev),
        "L3_rev": torch.tensor(L3_r, device=dev),
        "device": dev,
    }


def pack_corpus_ngrams(
    segments: list[list[int]],
    v_types: int,
    device: torch.device | None = None,
) -> dict:
    """Pack valid segments (len >= 2), cipher unigram p_v, and deduplicated 2/3-grams on GPU."""
    dev = device or get_device()
    valid_segs: list[list[int]] = []
    c1 = np.full(v_types, 1e-4, dtype=np.float64)
    c2: Counter[tuple[int, int]] = Counter()
    c3: Counter[tuple[int, int, int]] = Counter()
    for seg in segments:
        cur: list[int] = []
        for v in seg:
            if 0 <= v < v_types:
                c1[v] += 1.0
                cur.append(int(v))
            else:
                if len(cur) >= 2:
                    valid_segs.append(cur)
                cur = []
        if len(cur) >= 2:
            valid_segs.append(cur)

    for seg in valid_segs:
        for a, b in zip(seg[:-1], seg[1:]):
            c2[(a, b)] += 1
        for a, b, c in zip(seg[:-2], seg[1:-1], seg[2:]):
            c3[(a, b, c)] += 1

    p_v = c1 / c1.sum()
    p_v = np.maximum(p_v, 1e-6)
    p_v /= p_v.sum()

    if c2:
        p2_keys = list(c2.keys())
        tot2 = float(sum(c2.values()))
        p2_a = torch.tensor([k[0] for k in p2_keys], device=dev, dtype=torch.long)
        p2_b = torch.tensor([k[1] for k in p2_keys], device=dev, dtype=torch.long)
        w2 = torch.tensor([c2[k] / tot2 for k in p2_keys], device=dev, dtype=torch.float32)
    else:
        p2_a = torch.zeros((0,), device=dev, dtype=torch.long)
        p2_b = torch.zeros((0,), device=dev, dtype=torch.long)
        w2 = torch.zeros((0,), device=dev, dtype=torch.float32)

    if c3:
        p3_keys = list(c3.keys())
        tot3 = float(sum(c3.values()))
        t0 = torch.tensor([k[0] for k in p3_keys], device=dev, dtype=torch.long)
        t1 = torch.tensor([k[1] for k in p3_keys], device=dev, dtype=torch.long)
        t2 = torch.tensor([k[2] for k in p3_keys], device=dev, dtype=torch.long)
        w3 = torch.tensor([c3[k] / tot3 for k in p3_keys], device=dev, dtype=torch.float32)
    else:
        t0 = torch.zeros((0,), device=dev, dtype=torch.long)
        t1 = torch.zeros((0,), device=dev, dtype=torch.long)
        t2 = torch.zeros((0,), device=dev, dtype=torch.long)
        w3 = torch.zeros((0,), device=dev, dtype=torch.float32)

    if valid_segs:
        N = len(valid_segs)
        L_max = max(len(s) for s in valid_segs)
        obs = np.zeros((N, L_max), dtype=np.int64)
        lens = np.zeros(N, dtype=np.int64)
        for i, s in enumerate(valid_segs):
            obs[i, : len(s)] = s
            lens[i] = len(s)
        obs_t = torch.tensor(obs, device=dev, dtype=torch.long)
        lens_t = torch.tensor(lens, device=dev, dtype=torch.long)
        mask_t = torch.arange(L_max, device=dev).unsqueeze(0) < lens_t.unsqueeze(1)
        obs_flat = obs_t[mask_t]
    else:
        N, L_max = 0, 0
        obs_t = torch.zeros((0, 2), device=dev, dtype=torch.long)
        lens_t = torch.zeros((0,), device=dev, dtype=torch.long)
        mask_t = torch.zeros((0, 2), device=dev, dtype=torch.bool)
        obs_flat = torch.zeros((0,), device=dev, dtype=torch.long)

    return {
        "V": v_types,
        "N": N,
        "L_max": L_max,
        "n_tokens": int(obs_flat.numel()),
        "valid_segs": valid_segs,
        "obs_t": obs_t,
        "lens_t": lens_t,
        "mask_t": mask_t,
        "obs_flat": obs_flat,
        "p_v_np": p_v.astype(np.float32),
        "p_v": torch.tensor(p_v.astype(np.float32), device=dev),
        "p2_a": p2_a,
        "p2_b": p2_b,
        "w2": w2,
        "t0": t0,
        "t1": t1,
        "t2": t2,
        "w3": w3,
        "device": dev,
    }


def sinkhorn_log_plan(
    logits: torch.Tensor,
    log_p: torch.Tensor,
    log_q: torch.Tensor,
    n_iters: int = 12,
) -> torch.Tensor:
    """Batched log-domain Sinkhorn-Knopp returning conditional Q = Gamma / p_v of shape (B, V, M)."""
    log_gamma = logits
    lp = log_p.view(1, -1, 1)
    lq = log_q.view(1, 1, -1)
    for _ in range(n_iters):
        log_gamma = log_gamma - torch.logsumexp(log_gamma, dim=2, keepdim=True) + lp
        log_gamma = log_gamma - torch.logsumexp(log_gamma, dim=1, keepdim=True) + lq
    log_q_cond = log_gamma - torch.logsumexp(log_gamma, dim=2, keepdim=True)
    return torch.exp(log_q_cond)


def _mstep_sinkhorn(
    C_vu: torch.Tensor,
    p_v: torch.Tensor,
    q: torch.Tensor,
    anchor_mask: torch.Tensor | None,
    use_sinkhorn: bool,
    damp_exp: float = 0.75,
    sinkhorn_temp: float = 1.0,
    emit_smooth: float = 0.08,
) -> torch.Tensor:
    """Convert expected counts C_vu (R, V, M) into well-regularized emission matrix B (R, V, M)."""
    R, V, M = C_vu.shape
    if anchor_mask is not None:
        C_masked = C_vu * anchor_mask
    else:
        C_masked = C_vu

    # Shrink low-count tokens toward empirical cipher distribution p_v to prevent OOS overfitting
    prior_vu = (emit_smooth * C_masked.sum(dim=(1, 2), keepdim=True).clamp(min=1.0)) * p_v.view(1, V, 1) * q.view(1, 1, M)
    C_reg = C_masked + prior_vu

    if use_sinkhorn:
        log_c = torch.log(torch.clamp(C_reg, min=1e-6)) * sinkhorn_temp
        if anchor_mask is not None:
            log_c = torch.where(anchor_mask > 0.5, log_c, torch.full_like(log_c, -25.0))
        Q_new = sinkhorn_log_plan(log_c, torch.log(p_v), torch.log(q), n_iters=12)
        # Blend sharper Q with small p_v baseline so rare v generalize cleanly OOS
        B = (p_v.view(1, V, 1) * ((1.0 - 0.04) * Q_new + 0.04 * q.view(1, 1, M))) / q.view(1, 1, M)
        B /= torch.clamp(B.sum(dim=1, keepdim=True), min=1e-12)
        return B

    col_q = C_reg.sum(dim=1, keepdim=True)
    col_q = col_q / torch.clamp(col_q.sum(dim=2, keepdim=True), min=1e-12)
    ratio = torch.clamp(q.view(1, 1, M) / torch.clamp(col_q, min=1e-6), 0.45, 2.2)
    C_bal = C_reg * (ratio ** damp_exp)
    if anchor_mask is not None:
        C_bal = C_bal * anchor_mask + 1e-8
    B = C_bal / torch.clamp(C_bal.sum(dim=1, keepdim=True), min=1e-12)
    return B


def _run_stage1_1st_order_em(
    packed: dict,
    q: torch.Tensor,
    P2: torch.Tensor,
    anchor_mask: torch.Tensor | None,
    n_restarts: int,
    n_iters: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    dev = packed["device"]
    V = packed["V"]
    N, L_max = packed["N"], packed["L_max"]
    M = q.shape[0]
    p_v = packed["p_v"]
    obs_t, lens_t, mask_t, obs_flat = packed["obs_t"], packed["lens_t"], packed["mask_t"], packed["obs_flat"]
    P2_T = P2.T.contiguous()

    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    R = n_restarts
    logits = torch.randn((R, V, M), device=dev, generator=gen, dtype=torch.float32) * 0.85
    v_ord = torch.argsort(p_v, descending=True)
    q_ord = torch.argsort(q, descending=True)
    for rk in range(min(V, M)):
        logits[0, v_ord[rk], q_ord[rk]] += 1.6
        if R > 1:
            logits[1, v_ord[rk], q_ord[rk]] += 0.8
    if anchor_mask is not None:
        logits = torch.where(anchor_mask > 0.5, logits, torch.full_like(logits, -25.0))

    Q0 = sinkhorn_log_plan(logits, torch.log(p_v), torch.log(q), n_iters=10)
    B = (p_v.view(1, V, 1) * Q0 + 1e-4 * p_v.view(1, V, 1)) / (q.view(1, 1, M) + 1e-4)
    B /= torch.clamp(B.sum(dim=1, keepdim=True), min=1e-12)

    idx_expand = obs_flat.view(1, -1, 1).expand(R, -1, M)
    ll_final = torch.zeros((R,), device=dev, dtype=torch.float32)

    with torch.no_grad():
        for it in range(n_iters):
            alpha = torch.zeros((R, N, L_max, M), device=dev, dtype=torch.float32)
            scales = torch.ones((R, N, L_max), device=dev, dtype=torch.float32)
            ll_vec = torch.zeros((R,), device=dev, dtype=torch.float32)

            for t in range(L_max):
                act = t < lens_t
                if not act.any():
                    break
                prior = q.view(1, 1, M).expand(R, N, M) if t == 0 else torch.matmul(alpha[:, :, t - 1, :], P2)
                emit = B[:, obs_t[:, t], :]
                p = prior * emit
                s = p.sum(dim=-1)
                safe_s = torch.where(act.unsqueeze(0), torch.clamp(s, min=1e-30), torch.ones_like(s))
                alpha[:, act, t, :] = p[:, act, :] / safe_s[:, act, None]
                scales[:, :, t] = safe_s
                ll_vec += torch.log(safe_s[:, act]).sum(dim=1)

            beta = torch.ones((R, N, L_max, M), device=dev, dtype=torch.float32)
            for t in range(L_max - 2, -1, -1):
                act_n = (t + 1) < lens_t
                if not act_n.any():
                    continue
                emit_n = B[:, obs_t[:, t + 1], :]
                msg = torch.matmul(emit_n * beta[:, :, t + 1, :], P2_T)
                beta[:, act_n, t, :] = msg[:, act_n, :] / scales[:, act_n, t + 1, None]

            gamma = alpha * beta * mask_t.view(1, N, L_max, 1).float()
            gamma /= torch.clamp(gamma.sum(dim=-1, keepdim=True), min=1e-30)

            gamma_flat = gamma[:, mask_t, :]
            C_vu = torch.zeros((R, V, M), device=dev, dtype=torch.float32)
            C_vu.scatter_add_(1, idx_expand, gamma_flat)

            ll_final = ll_vec
            if it < n_iters - 1:
                use_sink = it < int(n_iters * 0.85)
                B = _mstep_sinkhorn(C_vu, p_v, q, anchor_mask, use_sinkhorn=use_sink, damp_exp=0.78, emit_smooth=0.05)

        # Penalize marginal divergence in restart ranking
        B_col = (B * q.view(1, 1, M)).sum(dim=2)  # (R, V)
        ll_indep = torch.log(torch.clamp(B_col[:, obs_flat], min=1e-12)).sum(dim=1)
        gain_vec = (ll_final - ll_indep) / max(1, packed["n_tokens"] * math.log(2.0))
    return B, gain_vec


def _run_stage2_2nd_order_em(
    packed: dict,
    B_init: torch.Tensor,
    q: torch.Tensor,
    P2: torch.Tensor,
    P3: torch.Tensor,
    anchor_mask: torch.Tensor | None,
    n_iters: int = 4,
    batch_n: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact GPU 2nd-order Forward-Backward EM using j-batched MatMul (zero O(B*M^3) tensors)."""
    dev = packed["device"]
    R, V, M = B_init.shape
    N, L_max = packed["N"], packed["L_max"]
    p_v = packed["p_v"]
    obs_t, lens_t = packed["obs_t"], packed["lens_t"]

    P3_j = P3.permute(1, 0, 2).contiguous()    # (M_j, M_i, M_k)
    P3_j_T = P3.permute(1, 2, 0).contiguous()  # (M_j, M_k, M_i)
    B = B_init.clone()
    gain_final = torch.zeros((R,), device=dev, dtype=torch.float32)

    with torch.no_grad():
        for it in range(n_iters):
            C_vu = torch.zeros((R, V, M), device=dev, dtype=torch.float32)
            ll_tot = torch.zeros((R,), device=dev, dtype=torch.float32)
            ll_indep_tot = torch.zeros((R,), device=dev, dtype=torch.float32)
            B_marg = (B * q.view(1, 1, M)).sum(dim=2)  # (R, V)

            for st in range(0, N, batch_n):
                ed = min(N, st + batch_n)
                bs = ed - st
                ob = obs_t[st:ed]
                ln = lens_t[st:ed]
                L_loc = int(ln.max().item())
                mask_loc = torch.arange(L_loc, device=dev).unsqueeze(0) < ln.unsqueeze(1)
                ll_indep_tot += (torch.log(torch.clamp(B_marg[:, ob[:, :L_loc]], min=1e-12)) * mask_loc.unsqueeze(0).float()).sum(dim=(1, 2))

                alpha2 = torch.zeros((R, bs, L_loc, M, M), device=dev, dtype=torch.float32)
                scales = torch.ones((R, bs, L_loc), device=dev, dtype=torch.float32)

                # t = 0 and t = 1 joint initialization (i=u_0, j=u_1)
                a0 = q.view(1, 1, M) * B[:, ob[:, 0], :]  # (R, bs, M)
                s0 = torch.clamp(a0.sum(dim=-1, keepdim=True), min=1e-30)
                a0 = a0 / s0
                ll_tot += torch.log(s0.squeeze(-1)).sum(dim=1)

                e1 = B[:, ob[:, 1], :]  # (R, bs, M)
                p1 = a0.unsqueeze(3) * P2.view(1, 1, M, M) * e1.unsqueeze(2)  # (R, bs, M, M)
                s1 = torch.clamp(p1.reshape(R, bs, M * M).sum(dim=-1), min=1e-30)
                alpha2[:, :, 1, :, :] = p1 / s1.view(R, bs, 1, 1)
                scales[:, :, 1] = s1
                ll_tot += torch.log(s1).sum(dim=1)

                for t in range(2, L_loc):
                    act = t < ln
                    if not act.any():
                        break
                    prev_a = alpha2[:, act, t - 1, :, :]  # (R, n_act, M_i, M_j)
                    n_act = prev_a.shape[1]
                    a_j = prev_a.permute(3, 0, 1, 2).reshape(M, R * n_act, M)
                    # bmm -> (M_j, R*n_act, M_k) -> (R, n_act, M_j, M_k)
                    prior = torch.bmm(a_j, P3_j).reshape(M, R, n_act, M).permute(1, 2, 0, 3)
                    e_t = B[:, ob[act, t], :]  # (R, n_act, M_k)
                    p_t = prior * e_t.unsqueeze(2)
                    s_t = torch.clamp(p_t.reshape(R, n_act, M * M).sum(dim=-1), min=1e-30)
                    alpha2[:, act, t, :, :] = p_t / s_t.view(R, n_act, 1, 1)
                    scales[:, act, t] = s_t
                    ll_tot += torch.log(s_t).sum(dim=1)

                beta2 = torch.ones((R, bs, L_loc, M, M), device=dev, dtype=torch.float32)
                for t in range(L_loc - 2, 0, -1):
                    act_n = (t + 1) < ln
                    if not act_n.any():
                        continue
                    n_act = int(act_n.sum().item())
                    e_n = B[:, ob[act_n, t + 1], :]  # (R, n_act, M_k)
                    eb = e_n.unsqueeze(2) * beta2[:, act_n, t + 1, :, :]  # (R, n_act, M_j, M_k)
                    eb_j = eb.permute(2, 0, 1, 3).reshape(M, R * n_act, M)
                    msg = torch.bmm(eb_j, P3_j_T).reshape(M, R, n_act, M).permute(1, 2, 3, 0)  # (R, n_act, M_i, M_j)
                    beta2[:, act_n, t, :, :] = msg / scales[:, act_n, t + 1].view(R, n_act, 1, 1)

                # Posterior marginals gamma_t(u) for t = 0 and t = 1..L_loc-1
                g_pair1 = alpha2[:, :, 1, :, :] * beta2[:, :, 1, :, :]
                g_pair1 /= torch.clamp(g_pair1.reshape(R, bs, M * M).sum(dim=-1), min=1e-30).view(R, bs, 1, 1)
                g0 = g_pair1.sum(dim=3)  # (R, bs, M)
                C_vu.scatter_add_(1, ob[:, 0].view(1, bs, 1).expand(R, bs, M), g0)

                for t in range(1, L_loc):
                    act = t < ln
                    if not act.any():
                        break
                    gp = alpha2[:, act, t, :, :] * beta2[:, act, t, :, :]
                    n_act = int(act.sum().item())
                    gp /= torch.clamp(gp.reshape(R, n_act, M * M).sum(dim=-1), min=1e-30).view(R, n_act, 1, 1)
                    gt = gp.sum(dim=2)  # (R, n_act, M)
                    C_vu.scatter_add_(1, ob[act, t].view(1, n_act, 1).expand(R, n_act, M), gt)

            gain_final = (ll_tot - ll_indep_tot) / max(1, packed["n_tokens"] * math.log(2.0))
            if it < n_iters - 1:
                B = _mstep_sinkhorn(C_vu, p_v, q, anchor_mask, use_sinkhorn=(it < n_iters - 2), damp_exp=0.78, emit_smooth=0.08)

    return B, gain_final


def _run_pt_mcmc_3gram(
    packed: dict,
    lm: dict,
    direction: str = "fwd",
    n_chains: int = 128,
    n_steps: int = 1800,
    hard_anchors: dict[int, int] | None = None,
    seed: int = 42,
) -> torch.Tensor:
    """Vectorized GPU Parallel-Tempered discrete 3-gram MCMC with cluster/rank/reassign moves."""
    dev = packed["device"]
    V = packed["V"]
    M = lm["M"]
    C = n_chains
    p_v = packed["p_v"]
    q = lm["q"]
    L2 = lm["L2_fwd"] if direction == "fwd" else lm["L2_rev"]
    L3 = lm["L3_fwd"] if direction == "fwd" else lm["L3_rev"]
    p2_a, p2_b, w2 = packed["p2_a"], packed["p2_b"], packed["w2"]
    t0, t1, t2, w3 = packed["t0"], packed["t1"], packed["t2"], packed["w3"]
    has_p2 = p2_a.numel() > 0
    has_p3 = t0.numel() > 0

    gen = torch.Generator(device=dev)
    gen.manual_seed(seed + 991)

    v_ord = torch.argsort(p_v, descending=True)
    q_ord = torch.argsort(q, descending=True)

    # Initialize chains
    A = torch.multinomial(q.unsqueeze(0).expand(C, M), V, replacement=True, generator=gen)
    # Chain 0: Zipf round-robin; Chain 1: Zipf block partition
    for idx in range(V):
        A[0, v_ord[idx]] = q_ord[idx % M]
        A[1, v_ord[idx]] = q_ord[min(M - 1, (idx * M) // V)]

    anchor_vs: list[int] = []
    anchor_us: list[int] = []
    if hard_anchors:
        for v_i, u_i in hard_anchors.items():
            if 0 <= v_i < V and 0 <= u_i < M:
                anchor_vs.append(v_i)
                anchor_us.append(u_i)
        if anchor_vs:
            av_t = torch.tensor(anchor_vs, device=dev, dtype=torch.long)
            au_t = torch.tensor(anchor_us, device=dev, dtype=torch.long)
            A[:, av_t] = au_t.unsqueeze(0)
    else:
        av_t = None
        au_t = None

    T = torch.logspace(math.log10(0.0015), math.log10(0.06), C, device=dev, dtype=torch.float32)
    c_idx = torch.arange(C, device=dev, dtype=torch.long)

    def _eval_chains(A_cand: torch.Tensor) -> torch.Tensor:
        s2 = (L2[A_cand[:, p2_a], A_cand[:, p2_b]] * w2.unsqueeze(0)).sum(dim=1) if has_p2 else torch.zeros((C,), device=dev)
        s3 = (L3[A_cand[:, t0], A_cand[:, t1], A_cand[:, t2]] * w3.unsqueeze(0)).sum(dim=1) if has_p3 else torch.zeros((C,), device=dev)
        oh = torch.nn.functional.one_hot(A_cand, num_classes=M).float()
        q_hat = torch.einsum("v,cvm->cm", p_v, oh)
        kl = (q_hat * torch.log((q_hat + 1e-8) / q.unsqueeze(0))).sum(dim=1)
        sp = torch.relu(q_hat / q.unsqueeze(0) - 2.4).pow(2).mean(dim=1)
        return 0.65 * s3 + 0.35 * s2 - 1.5 * kl - 4.0 * sp

    with torch.no_grad():
        E_cur = _eval_chains(A)
        E_best = E_cur.clone()
        A_best = A.clone()

        for step in range(n_steps):
            A_prop = A.clone()
            mtype = step % 3
            if mtype == 0:
                u1 = torch.randint(0, M, (C, 1), device=dev, generator=gen)
                u2 = torch.randint(0, M, (C, 1), device=dev, generator=gen)
                A_prop = torch.where(A == u1, u2, torch.where(A == u2, u1, A))
            elif mtype == 1:
                r1 = torch.randint(0, V, (C,), device=dev, generator=gen)
                dr = torch.randint(-16, 17, (C,), device=dev, generator=gen)
                r2 = torch.clamp(r1 + dr, 0, V - 1)
                vv1 = v_ord[r1]
                vv2 = v_ord[r2]
                val1 = A[c_idx, vv1]
                val2 = A[c_idx, vv2]
                A_prop[c_idx, vv1] = val2
                A_prop[c_idx, vv2] = val1
            else:
                v1 = torch.randint(0, V, (C,), device=dev, generator=gen)
                u_new = torch.randint(0, M, (C,), device=dev, generator=gen)
                A_prop[c_idx, v1] = u_new

            if av_t is not None and au_t is not None:
                A_prop[:, av_t] = au_t.unsqueeze(0)

            E_prop = _eval_chains(A_prop)
            acc = torch.rand((C,), device=dev, generator=gen) < torch.exp(
                torch.clamp((E_prop - E_cur) / T, max=20.0)
            )
            A = torch.where(acc.unsqueeze(1), A_prop, A)
            E_cur = torch.where(acc, E_prop, E_cur)

            imp = E_cur > E_best
            if imp.any():
                E_best = torch.where(imp, E_cur, E_best)
                A_best = torch.where(imp.unsqueeze(1), A, A_best)

            # Vectorized parallel-tempering swap every 90 steps
            if (step + 1) % 90 == 0 and C >= 2:
                st = 0 if ((step // 90) % 2 == 0) else 1
                idx_a = torch.arange(st, C - 1, 2, device=dev, dtype=torch.long)
                idx_b = idx_a + 1
                d_beta = (1.0 / T[idx_a]) - (1.0 / T[idx_b])
                sw = torch.rand((idx_a.numel(),), device=dev, generator=gen) < torch.exp(
                    torch.clamp(d_beta * (E_cur[idx_b] - E_cur[idx_a]), max=20.0)
                )
                if sw.any():
                    sa = idx_a[sw]
                    sb = idx_b[sw]
                    tmp_A = A[sa].clone()
                    A[sa] = A[sb]
                    A[sb] = tmp_A
                    tmp_E = E_cur[sa].clone()
                    E_cur[sa] = E_cur[sb]
                    E_cur[sb] = tmp_E

        top4 = torch.topk(E_best, k=min(4, C)).indices
        A_top = A_best[top4]  # (k, V)
        oh_top = torch.nn.functional.one_hot(A_top, num_classes=M).float()
        Q_init = 0.88 * oh_top + 0.12 * q.view(1, 1, M)
        B_mcmc = (p_v.view(1, V, 1) * Q_init) / q.view(1, 1, M)
        B_mcmc /= torch.clamp(B_mcmc.sum(dim=1, keepdim=True), min=1e-12)
    return B_mcmc


def solve_key_gpu(
    packed_train: dict,
    lm: dict,
    direction: str = "fwd",
    n_restarts: int = 24,
    iters_stage1: int = 22,
    iters_stage2: int = 5,
    hard_anchors: dict[int, int] | None = None,
    seed: int = 42,
    fast_mode: bool = False,
) -> dict:
    """Solve many-to-one key via Hybrid GPU PT-MCMC (3-gram) + 2-Stage Sinkhorn-EM."""
    if packed_train["N"] == 0:
        V, M = packed_train["V"], lm["M"]
        p_v_np = packed_train["p_v_np"].astype(np.float64)
        q_np = lm["q_np"].astype(np.float64)
        B_uni = np.broadcast_to(p_v_np[:, None], (V, M)).copy()
        B_uni /= B_uni.sum(axis=0, keepdims=True)
        return {"Q": np.broadcast_to(q_np[None, :], (V, M)).copy(), "B_emit": B_uni, "q_hat": q_np.copy(), "train_obj": 0.0, "best_restart": 0}

    dev = lm["device"]
    V = packed_train["V"]
    M = lm["M"]
    p_v = packed_train["p_v"]
    q = lm["q"]
    P2 = lm["P2_fwd"] if direction == "fwd" else lm["P2_rev"]
    P3 = lm["P3_fwd"] if direction == "fwd" else lm["P3_rev"]

    anchor_mask = None
    if hard_anchors:
        anchor_mask = torch.ones((1, V, M), device=dev, dtype=torch.float32)
        for v_idx, u_idx in hard_anchors.items():
            if 0 <= v_idx < V and 0 <= u_idx < M:
                anchor_mask[0, v_idx, :] = 1e-6
                anchor_mask[0, v_idx, u_idx] = 1.0

    if fast_mode:
        # Fast Tier-1 screening mode: 16-restart GPU Stage-1 Sinkhorn-EM (~0.35s/cell)
        B_s1, gain_s1 = _run_stage1_1st_order_em(
            packed_train, q, P2, anchor_mask, n_restarts=min(16, max(n_restarts, 16)), n_iters=min(16, iters_stage1), seed=seed
        )
        b_loc = int(torch.argmax(gain_s1).item())
        B_best = B_s1[b_loc].detach().cpu().numpy().astype(np.float64)
        best_gain = float(gain_s1[b_loc].item())
    else:
        B_mcmc = _run_pt_mcmc_3gram(
            packed_train, lm, direction=direction, n_chains=128, n_steps=1800, hard_anchors=hard_anchors, seed=seed
        )
        B_s1, gain_s1 = _run_stage1_1st_order_em(
            packed_train, q, P2, anchor_mask, n_restarts=n_restarts, n_iters=iters_stage1, seed=seed
        )
        k1 = min(4, n_restarts)
        top_idx = torch.topk(gain_s1, k=k1).indices
        B_pool = torch.cat([B_mcmc, B_s1[top_idx]], dim=0)  # up to 8 finalists
        B_s2, gain_s2 = _run_stage2_2nd_order_em(
            packed_train, B_pool, q, P2, P3, anchor_mask, n_iters=max(1, iters_stage2), batch_n=512
        )
        b_loc = int(torch.argmax(gain_s2).item())
        B_best = B_s2[b_loc].detach().cpu().numpy().astype(np.float64)
        best_gain = float(gain_s2[b_loc].item())

    q_np = lm["q_np"].astype(np.float64)
    p_v_np = packed_train["p_v_np"].astype(np.float64)
    joint = B_best * q_np[None, :]
    Q_best = joint / np.maximum(joint.sum(axis=1, keepdims=True), 1e-12)
    q_hat_np = (p_v_np[:, None] * Q_best).sum(axis=0)
    q_hat_np /= max(1e-12, q_hat_np.sum())

    return {
        "Q": Q_best,
        "B_emit": B_best,
        "q_hat": q_hat_np,
        "train_obj": best_gain,
        "best_restart": b_loc,
    }


def eval_2nd_order_hmm_gpu(
    segments: list[list[int]],
    B_emit: np.ndarray,
    lm: dict,
    direction: str = "fwd",
    decode_viterbi: bool = False,
    batch_size: int = 256,
) -> dict:
    """Exact GPU 2nd-order HMM Forward log-likelihood bit-gain (+ optional 2nd-order Viterbi)."""
    valid_segs = [[v for v in seg if v >= 0] for seg in segments]
    valid_segs = [seg for seg in valid_segs if len(seg) >= 2]
    if not valid_segs:
        return {
            "oos_gain_bits": 0.0,
            "ll_model_bits": 0.0,
            "ll_indep_bits": 0.0,
            "n_tokens": 0,
            "viterbi_paths": [],
        }

    dev = lm["device"]
    M = lm["M"]
    q = lm["q"]
    P2 = lm["P2_fwd"] if direction == "fwd" else lm["P2_rev"]
    P3 = lm["P3_fwd"] if direction == "fwd" else lm["P3_rev"]

    log_q = torch.log(torch.clamp(q, min=1e-12))
    log_P2 = torch.log(torch.clamp(P2, min=1e-12))
    log_P3 = torch.log(torch.clamp(P3, min=1e-12))

    B_t = torch.tensor(B_emit, device=dev, dtype=torch.float32)
    log_B = torch.log(torch.clamp(B_t, min=1e-12))
    indep_vec = torch.log(torch.clamp(torch.matmul(B_t, q), min=1e-12))

    n_segs = len(valid_segs)
    max_len = max(len(s) for s in valid_segs)
    obs_np = np.zeros((n_segs, max_len), dtype=np.int64)
    lens_np = np.zeros(n_segs, dtype=np.int64)
    for idx, s in enumerate(valid_segs):
        L = len(s)
        obs_np[idx, :L] = s
        lens_np[idx] = L

    obs_t = torch.tensor(obs_np, device=dev, dtype=torch.long)
    lens_t = torch.tensor(lens_np, device=dev, dtype=torch.long)

    tot_model_nats = 0.0
    tot_indep_nats = 0.0
    tot_tokens = int(lens_np.sum())
    viterbi_paths: list[list[int]] = []

    with torch.no_grad():
        for st in range(0, n_segs, batch_size):
            ed = min(n_segs, st + batch_size)
            ob = obs_t[st:ed]
            ln = lens_t[st:ed]
            bs = ed - st
            L_loc = int(ln.max().item())

            mask_loc = torch.arange(L_loc, device=dev).unsqueeze(0) < ln.unsqueeze(1)
            indep_step = indep_vec[ob[:, :L_loc]] * mask_loc.float()
            tot_indep_nats += float(indep_step.sum().item())

            a1 = log_q.unsqueeze(0) + log_B[ob[:, 0], :]
            a2 = a1.unsqueeze(2) + log_P2.unsqueeze(0) + log_B[ob[:, 1], :].unsqueeze(1)

            done2 = ln == 2
            if done2.any():
                tot_model_nats += float(torch.logsumexp(a2[done2].reshape(-1, M * M), dim=1).sum().item())

            for t in range(2, L_loc):
                act = t < ln
                if not act.any():
                    break
                scores = a2[act].unsqueeze(3) + log_P3.unsqueeze(0)
                a2_next = torch.logsumexp(scores, dim=1) + log_B[ob[act, t], :].unsqueeze(1)
                a2_new = a2.clone()
                a2_new[act] = a2_next
                a2 = a2_new
                fin = ln == (t + 1)
                if fin.any():
                    tot_model_nats += float(torch.logsumexp(a2[fin].reshape(-1, M * M), dim=1).sum().item())

            if decode_viterbi:
                v1 = log_q.unsqueeze(0) + log_B[ob[:, 0], :]
                v2 = v1.unsqueeze(2) + log_P2.unsqueeze(0) + log_B[ob[:, 1], :].unsqueeze(1)
                bp = np.zeros((bs, L_loc, M, M), dtype=np.int16)
                v_hist = [v2]
                for t in range(2, L_loc):
                    cand = v2.unsqueeze(3) + log_P3.unsqueeze(0)
                    best_v, best_i = cand.max(dim=1)
                    v2 = best_v + log_B[ob[:, t], :].unsqueeze(1)
                    bp[:, t, :, :] = best_i.cpu().numpy().astype(np.int16)
                    v_hist.append(v2)

                for b in range(bs):
                    L_seq = int(ln[b].item())
                    final_v = v_hist[L_seq - 2][b]
                    flat_idx = int(torch.argmax(final_v.reshape(-1)).item())
                    u_prev = flat_idx // M
                    u_curr = flat_idx % M
                    path = [0] * L_seq
                    path[L_seq - 1] = u_curr
                    path[L_seq - 2] = u_prev
                    for t in range(L_seq - 1, 1, -1):
                        u_prev2 = int(bp[b, t, path[t - 1], path[t]])
                        path[t - 2] = u_prev2
                    viterbi_paths.append(path)

    inv_ln2 = 1.0 / math.log(2.0)
    ll_model_bits = tot_model_nats * inv_ln2
    ll_indep_bits = tot_indep_nats * inv_ln2
    return {
        "oos_gain_bits": float((ll_model_bits - ll_indep_bits) / max(1, tot_tokens)),
        "ll_model_bits": float(ll_model_bits),
        "ll_indep_bits": float(ll_indep_bits),
        "n_tokens": tot_tokens,
        "viterbi_paths": viterbi_paths,
    }


def encode_clean_token_segs(
    even_tok_segs: list[list[str]],
    odd_tok_segs: list[list[str]],
    v_types: int = 160,
) -> tuple[list[list[int]], list[list[int]], list[str], float, float]:
    """Encode token segments into top-v_types IDs with -1 OOV gaps (zero OTHER sink)."""
    cnt = Counter(t for s in even_tok_segs for t in s)
    top_vocab = [t for t, _ in cnt.most_common(v_types)]
    vmap = {t: i for i, t in enumerate(top_vocab)}
    tr_segs = [[vmap.get(t, -1) for t in s] for s in even_tok_segs]
    te_segs = [[vmap.get(t, -1) for t in s] for s in odd_tok_segs]
    tot_ev = sum(len(s) for s in tr_segs)
    tot_od = sum(len(s) for s in te_segs)
    cov_ev = sum(x >= 0 for s in tr_segs for x in s) / max(1, tot_ev)
    cov_od = sum(x >= 0 for s in te_segs for x in s) / max(1, tot_od)
    return tr_segs, te_segs, top_vocab, float(cov_ev), float(cov_od)


def encode_clean_voynich_segs(
    even_pgs: list[dict],
    odd_pgs: list[dict],
    v_types: int = 160,
) -> tuple[list[list[int]], list[list[int]], list[str], float, float]:
    """Extract clean OOV-gap peeled (core_skel|end_skel) segments from Even/Odd page layouts."""
    from src.voynich_lib import peel_skeleton

    def _extract(pages: list[dict]) -> list[list[str]]:
        out: list[list[str]] = []
        for pg in pages:
            for ln in pg["lines"]:
                ws = ln["words"]
                bset = set(ln["break_after"])
                cur: list[str] = []
                for i, w in enumerate(ws):
                    cur.append(w)
                    if i in bset:
                        if len(cur) >= 2:
                            out.append(
                                [
                                    f"{(sk := peel_skeleton(tok, is_line_first=(j == 0), is_line_last=(j == len(cur) - 1)))['core_skel']}|{sk['end_skel']}"
                                    for j, tok in enumerate(cur)
                                ]
                            )
                        cur = []
                if len(cur) >= 2:
                    out.append(
                        [
                            f"{(sk := peel_skeleton(tok, is_line_first=(j == 0), is_line_last=(j == len(cur) - 1)))['core_skel']}|{sk['end_skel']}"
                            for j, tok in enumerate(cur)
                        ]
                    )
        return out

    return encode_clean_token_segs(_extract(even_pgs), _extract(odd_pgs), v_types=v_types)


def build_clean_markov_null_segs(
    tr_segs: list[list[int]],
    te_segs: list[list[int]],
    rng,
) -> tuple[list[list[int]], list[list[int]]]:
    """Sample Even/Odd segments from a 1st-order Markov surrogate over clean >=0 cipher IDs."""
    from collections import defaultdict

    trans: dict[int, list[int]] = defaultdict(list)
    starts: list[int] = []
    for seg in tr_segs:
        prev = -1
        for x in seg:
            if x >= 0:
                if prev < 0:
                    starts.append(x)
                else:
                    trans[prev].append(x)
            prev = x

    if not starts:
        return tr_segs, te_segs

    def _sample_like(template: list[list[int]]) -> list[list[int]]:
        out: list[list[int]] = []
        for seg in template:
            s_new: list[int] = []
            cur = -1
            for x in seg:
                if x < 0:
                    s_new.append(-1)
                    cur = -1
                else:
                    pool = trans.get(cur) if cur >= 0 else None
                    cur = rng.choice(pool) if pool else rng.choice(starts)
                    s_new.append(cur)
            out.append(s_new)
        return out

    return _sample_like(tr_segs), _sample_like(te_segs)


def split_interleaved_words(words: list[str], block_size: int = 200) -> tuple[list[str], list[str]]:
    """Interleave fixed-size blocks into Even/Odd disjoint streams with zero domain shift."""
    ev: list[str] = []
    od: list[str] = []
    for idx, st in enumerate(range(0, len(words), block_size)):
        blk = words[st : st + block_size]
        if idx % 2 == 0:
            ev.extend(blk)
        else:
            od.extend(blk)
    return ev, od


def encrypt_planted_g7_hcap(
    words: list[str],
    lang_key: str,
    layout_pages: list[dict],
    model: dict,
    rng,
    top_k_syls: int = 64,
    max_h: int = 3,
    start_pos: int | None = None,
    stream_words: list[str] | None = None,
) -> tuple[list[dict], list[list[str]]]:
    """Encrypt closed top-K syllables from `stream_words` through capped-H sticky/glued G7 surface."""
    from src.voynich_lib import extract_gallows, fast_edit_le2
    from experiments.exp03_layer_peeling_cryptanalysis import macro_class
    from experiments.exp04_bimodal_scribe_benchmark import sample_one
    from experiments.exp06_unified_scribe_closure import realize_unified_word
    from experiments.exp07_g7_stateful_cipher_closure import _apply_glue
    from experiments.exp08_homophonic_hmm_40corpora import strip_accents_base, universal_syllabify_word

    key_syls = [s for w in words for s in universal_syllabify_word(strip_accents_base(w), lang_key)]
    syl_cnt = Counter(key_syls)
    ordered_top = [s for s, _ in syl_cnt.most_common(top_k_syls)]
    top_set = set(ordered_top)

    ordered_bins = [ce for ce, _ in model["core_end_cnt"].most_common(top_k_syls * max_h)]
    syl_bins: dict[str, list[tuple[str, str, float]]] = {}
    for idx, ce in enumerate(ordered_bins):
        s = ordered_top[idx % len(ordered_top)]
        syl_bins.setdefault(s, []).append((ce[0], ce[1], float(model["core_end_cnt"][ce])))

    src_words = stream_words if stream_words is not None else words
    src_syls = [s for w in src_words for s in universal_syllabify_word(strip_accents_base(w), lang_key)]
    closed_syls = [s for s in src_syls if s in top_set] or ordered_top[:]
    fallback = syl_bins[ordered_top[0]]

    out_pages: list[dict] = []
    planted_by_seg: list[list[str]] = []
    mean_e = sum(model["page_e_rates"]) / len(model["page_e_rates"])
    bsmp = model["bound_samplers"]
    fc_logp = model["fc_logp"]
    lead_char = model["core_lead_char"]
    pos = start_pos if start_pos is not None else rng.randint(0, max(0, len(closed_syls) - 20000))

    for pg in layout_pages:
        pg_e = rng.choice(model["page_e_rates"])
        e_bias = max(0.0, min(0.45, 0.20 + (pg_e - mean_e)))
        sim_lines = []
        for ln in pg["lines"]:
            n_toks = len(ln["words"])
            bset = set(ln["break_after"])
            ws: list[str] = []
            seg_syls: list[str] = []
            sticky_g: str | None = None
            prev_cs: str | None = None

            for i in range(n_toks):
                is_first = i == 0
                is_after_b = (i - 1) in bset
                is_pre_b = i in bset
                is_full_last = (i == n_toks - 1) and (not ln["is_para_end"])
                is_edge_clip = is_pre_b or is_full_last

                if is_first or is_after_b:
                    sticky_g = None
                    prev_cs = None
                    if len(seg_syls) >= 2:
                        planted_by_seg.append(seg_syls)
                    seg_syls = []

                syl = closed_syls[pos % len(closed_syls)]
                pos += 1
                seg_syls.append(syl)
                cands = syl_bins.get(syl, fallback)

                if is_first:
                    bkey = "para_start" if ln["is_para_start"] else "line_start"
                    pref = sample_one(*bsmp[bkey], rng)[0]
                    cs, es = rng.choices([(c, e) for c, e, _ in cands], weights=[w for _, _, w in cands])[0]
                elif is_after_b and "post_break" in bsmp:
                    pref = sample_one(*bsmp["post_break"], rng)[0]
                    cs, es = rng.choices([(c, e) for c, e, _ in cands], weights=[w for _, _, w in cands])[0]
                elif is_pre_b and "pre_break" in bsmp:
                    pref, _, es = sample_one(*bsmp["pre_break"], rng)
                    cs = rng.choices([c for c, _, _ in cands], weights=[w for _, _, w in cands])[0]
                elif is_full_last and "full_line_last" in bsmp:
                    pref, _, es = sample_one(*bsmp["full_line_last"], rng)
                    cs = rng.choices([c for c, _, _ in cands], weights=[w for _, _, w in cands])[0]
                else:
                    prev_w = ws[-1]
                    pe = prev_w[-1]
                    scores = []
                    seam_tbl = fc_logp.get(pe, {})
                    for c_cand, _e_cand, base_w in cands:
                        mult = base_w * math.exp(0.8 * seam_tbl.get(lead_char.get(c_cand, "a"), 0.0))
                        if prev_cs is not None and fast_edit_le2(prev_cs, c_cand) <= 1:
                            mult *= 3.5
                        if sticky_g is not None and sticky_g in c_cand:
                            mult *= 2.0
                        scores.append(max(1e-6, mult))
                    cs, es = rng.choices([(c, e) for c, e, _ in cands], weights=scores)[0]

                    p_smp = model["pref_given_seam_cs"].get((pe, cs))
                    if p_smp:
                        pref = sample_one(*p_smp, rng)
                    else:
                        pm = macro_class(prev_w)
                        jsmp = model["joint_seam_full"].get((pe, pm)) or model["joint_seam_base"].get(pe)
                        pref = sample_one(*jsmp, rng)[0] if jsmp else "-"

                w = realize_unified_word(pref, cs, es, model, e_bias, is_edge_clip, rng)
                w = _apply_glue(w, is_first, is_edge_clip, model, rng)
                ws.append(w)
                prev_cs = cs
                g = extract_gallows(w)
                if g in ("k", "t"):
                    sticky_g = g

            if len(seg_syls) >= 2:
                planted_by_seg.append(seg_syls)
            sim_lines.append({**ln, "words": ws})
        out_pages.append({"page": pg["page"], "lines": sim_lines})
    return out_pages, planted_by_seg


encrypt_planted_g7_phonetic = encrypt_planted_g7_hcap

