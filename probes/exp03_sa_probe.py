"""Follow-up probe on exp03 Part C SA trigger:
1. Check how much of ZL_H2 / TSV_standing_H3 seam-purged MI survives removing
   immediate repeats (s_i == s_{i+1}) and k/t gallows inertia.
2. Run 3,000-step Simulated Annealing bigram alignment (K16 & K32 peeled skeletons)
   on Even -> Odd pages against Italian, Latin, Occitan, Catalan, Basque vs Shuffled-Italian null.
"""

from __future__ import annotations

import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")

from src.voynich_lib import (
    ZL_PATH,
    is_clean_eva,
    load_control_words,
    load_ivtff,
    load_tokens_tsv,
    peel_skeleton,
)
from experiments.exp03_layer_peeling_cryptanalysis import (
    build_control_pages_skel,
    build_peeled_pages,
    build_tsv_unglued_pages,
    mi_np,
)

OUT_PATH = (Path(__file__).resolve().parents[1] / "probes/exp03_sa_probe_results.json")


def diag_and_lag_decomposition(pages: list[list[list[dict]]], k_top: int, rng: random.Random) -> dict:
    """Measure how much of seam-purged lag-1 MI comes from identical skeletons (diag) vs off-diag."""
    counts = Counter(item["skel"] for pg in pages for ln in pg for item in ln)
    top_map = {k: i for i, (k, _) in enumerate(counts.most_common(k_top))}
    k_dim = k_top + 1

    obs_l, obs_r = [], []
    for pg in pages:
        for ln in pg:
            sids = [top_map.get(it["skel"], k_top) for it in ln]
            for i in range(len(sids) - 1):
                obs_l.append(sids[i])
                obs_r.append(sids[i + 1])

    obs_l_arr = np.array(obs_l, dtype=np.int64)
    obs_r_arr = np.array(obs_r, dtype=np.int64)
    diag_obs = float(np.mean(obs_l_arr == obs_r_arr))

    # Compare off-diagonal MI (only pairs where sid_i != sid_{i+1}) vs seam-bucket shuffle
    off_mask = obs_l_arr != obs_r_arr
    off_mi_obs = mi_np(obs_l_arr[off_mask], obs_r_arr[off_mask], k_dim)

    # Seam-bucket shuffle
    flat_sids = []
    buckets = []
    l1_l, l1_r = [], []
    for pg in pages:
        bmap: dict[tuple[str, str], list[int]] = {}
        for ln in pg:
            st = len(flat_sids)
            for it in ln:
                idx = len(flat_sids)
                flat_sids.append(top_map.get(it["skel"], k_top))
                sb = (it["f_grp"], it["l_grp"])
                bmap.setdefault(sb, []).append(idx)
            for i in range(len(ln) - 1):
                l1_l.append(st + i)
                l1_r.append(st + i + 1)
        for idxs in bmap.values():
            if len(idxs) > 1:
                buckets.append((np.array(idxs, dtype=np.int64), np.array([flat_sids[i] for i in idxs], dtype=np.int64)))

    work = np.array(flat_sids, dtype=np.int64)
    l1_la = np.array(l1_l, dtype=np.int64)
    l1_ra = np.array(l1_r, dtype=np.int64)
    np_rng = np.random.default_rng(123)
    diag_nulls, off_mi_nulls = [], []
    for _ in range(30):
        for idxs_a, vals_a in buckets:
            np_rng.shuffle(vals_a)
            work[idxs_a] = vals_a
        wl, wr = work[l1_la], work[l1_ra]
        diag_nulls.append(float(np.mean(wl == wr)))
        m = wl != wr
        off_mi_nulls.append(mi_np(wl[m], wr[m], k_dim))

    return {
        "k_top": k_top,
        "diag_same_obs": round(diag_obs, 4),
        "diag_same_null": round(sum(diag_nulls) / len(diag_nulls), 4),
        "off_diag_mi_obs": round(off_mi_obs, 5),
        "off_diag_mi_null": round(sum(off_mi_nulls) / len(off_mi_nulls), 5),
        "off_diag_excess_bits": round(off_mi_obs - (sum(off_mi_nulls) / len(off_mi_nulls)), 5),
    }


def sa_bigram_align(
    v_pages: list[list[list[dict]]],
    target_words: list[str],
    k_dim: int,
    rng: random.Random,
    steps: int = 3000,
) -> dict:
    """Learn permutation map Voynich_topK -> Target_topK on even pages via SA; evaluate OOS bit-gain on odd pages."""
    v_counts = Counter(it["skel"] for pg in v_pages for ln in pg for it in ln)
    v_map = {k: i for i, (k, _) in enumerate(v_counts.most_common(k_dim))}
    t_counts = Counter(target_words)
    t_map = {k: i for i, (k, _) in enumerate(t_counts.most_common(k_dim))}

    def build_transitions(pgs):
        mat = np.zeros((k_dim, k_dim), dtype=np.float64)
        for pg in pgs:
            for ln in pg:
                ids = [v_map[it["skel"]] for it in ln if it["skel"] in v_map]
                for i in range(len(ids) - 1):
                    mat[ids[i], ids[i + 1]] += 1.0
        return mat

    even_pgs = [pg for idx, pg in enumerate(v_pages) if idx % 2 == 0]
    odd_pgs = [pg for idx, pg in enumerate(v_pages) if idx % 2 == 1]
    V_even = build_transitions(even_pgs)
    V_odd = build_transitions(odd_pgs)

    # Target bigram log-prob matrix (row-normalized with Laplace smoothing)
    T_cnt = np.full((k_dim, k_dim), 0.5, dtype=np.float64)
    t_ids = [t_map[w] for w in target_words if w in t_map]
    for i in range(len(t_ids) - 1):
        T_cnt[t_ids[i], t_ids[i + 1]] += 1.0
    T_logp = np.log2(T_cnt / T_cnt.sum(axis=1, keepdims=True))
    T_marg = T_cnt.sum(axis=1)
    T_marg_logp = np.log2(T_marg / T_marg.sum())

    # SA over bijection perm[v_id] = t_id minimizing cross-entropy on V_even
    perm = list(range(k_dim))
    rng.shuffle(perm)

    def score_mat(mat: np.ndarray, p: list[int]) -> float:
        p_arr = np.array(p, dtype=np.int64)
        mapped = T_logp[p_arr[:, None], p_arr[None, :]]
        return float(np.sum(mat * mapped))

    def marg_score(mat: np.ndarray, p: list[int]) -> float:
        # Unigram baseline using same marginal mapping
        p_arr = np.array(p, dtype=np.int64)
        col_tot = mat.sum(axis=0)
        return float(np.sum(col_tot * T_marg_logp[p_arr]))

    cur_s = score_mat(V_even, perm)
    best_s = cur_s
    best_p = perm[:]
    for step in range(steps):
        temp = max(0.5, 25.0 * (1.0 - step / steps))
        i, j = rng.sample(range(k_dim), 2)
        perm[i], perm[j] = perm[j], perm[i]
        ns = score_mat(V_even, perm)
        if ns >= cur_s or rng.random() < math.exp((ns - cur_s) / temp):
            cur_s = ns
            if ns > best_s:
                best_s = ns
                best_p = perm[:]
        else:
            perm[i], perm[j] = perm[j], perm[i]

    odd_pairs = max(1.0, float(V_odd.sum()))
    oos_bigram_gain_bits = (score_mat(V_odd, best_p) - marg_score(V_odd, best_p)) / odd_pairs
    return {
        "k_dim": k_dim,
        "odd_pairs": int(odd_pairs),
        "oos_bigram_gain_over_unigram_bits": round(oos_bigram_gain_bits, 5),
    }


def main() -> None:
    rng = random.Random(20261214)
    zl = load_ivtff(ZL_PATH)
    tsv_rows = load_tokens_tsv("standing_stem")
    zl_h2 = build_peeled_pages(zl, "2")
    tsv_h3 = build_tsv_unglued_pages(tsv_rows, "3")

    diag = {
        "ZL_H2_K16": diag_and_lag_decomposition(zl_h2, 16, rng),
        "ZL_H2_K48": diag_and_lag_decomposition(zl_h2, 48, rng),
        "TSV_H3_K16": diag_and_lag_decomposition(tsv_h3, 16, rng),
        "TSV_H3_K48": diag_and_lag_decomposition(tsv_h3, 48, rng),
    }

    sa = {}
    for lang in ("italian", "occitan", "catalan", "latin", "basque"):
        ws = load_control_words(lang, max_words=20000)
        ws_shuf = ws[:]
        rng.shuffle(ws_shuf)
        sa[f"ZL_H2_vs_{lang}"] = sa_bigram_align(zl_h2, ws, 24, rng, steps=3000)
        sa[f"ZL_H2_vs_{lang}_SHUF"] = sa_bigram_align(zl_h2, ws_shuf, 24, rng, steps=3000)
        sa[f"TSV_H3_vs_{lang}"] = sa_bigram_align(tsv_h3, ws, 24, rng, steps=3000)

    out = {"diag_decomposition": diag, "sa_oos_probe": sa}
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
