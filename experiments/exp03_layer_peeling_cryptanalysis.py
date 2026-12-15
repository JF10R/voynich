"""Experiment 03 (Wave 2): 4-Layer Scribal Peeling & Hidden-Memory Cryptanalysis.

Optimized with NumPy integer bincount histograms (< 10s total runtime).
Runs across ZL3b-n, IT2a-n, tokens.tsv (standing_stem unglued), and 12 control
languages (full words & vowel-stripped abjad):
  Part A: True 2-step memory vs 1st-order Markov repulsion: I(X_i; X_{i+2} | X_{i+1}).
  Part B: Cross-gap gallows inertia (k vs t, p vs f) across gaps 0, 1, 2+, <->, and
          line breaks against 1,000 within-page gallows permutations.
  Part C: 4-layer peeled core/ending skeleton syntactic MI (seam-purged) at lags 1 & 2
          vs all 12 historical languages (full & abjad).
"""

from __future__ import annotations

import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")

from src.voynich_lib import (
    CONTROL_FILES,
    IT_PATH,
    ZL_PATH,
    Corpus,
    abjad_skeleton,
    extract_gallows,
    is_clean_eva,
    load_control_words,
    load_ivtff,
    load_tokens_tsv,
    peel_skeleton,
)

OUT_PATH = (Path(__file__).resolve().parents[1] / "experiments/exp03_results.json")


def mi_np(xs: np.ndarray, ys: np.ndarray, k_dim: int) -> float:
    """Fast exact mutual information in bits using NumPy bincount."""
    n = len(xs)
    if n == 0:
        return 0.0
    cx = np.bincount(xs, minlength=k_dim)
    cy = np.bincount(ys, minlength=k_dim)
    cxy = np.bincount(xs * k_dim + ys, minlength=k_dim * k_dim)
    nz = cxy > 0
    if not np.any(nz):
        return 0.0
    ix = np.arange(k_dim * k_dim)[nz] // k_dim
    iy = np.arange(k_dim * k_dim)[nz] % k_dim
    c_nz = cxy[nz].astype(np.float64)
    p_xy = c_nz / n
    denom = cx[ix].astype(np.float64) * cy[iy].astype(np.float64)
    return float(np.sum(p_xy * np.log2((c_nz * n) / denom)))


def cond_mi_triples(xs: np.ndarray, ys: np.ndarray, zs: np.ndarray, k_dim: int) -> float:
    """Fast exact I(X; Z | Y) in bits for small k_dim."""
    n = len(xs)
    if n == 0:
        return 0.0
    cy = np.bincount(ys, minlength=k_dim)
    cxy = np.bincount(xs * k_dim + ys, minlength=k_dim * k_dim)
    cyz = np.bincount(ys * k_dim + zs, minlength=k_dim * k_dim)
    k2 = k_dim * k_dim
    cxyz = np.bincount(xs * k2 + ys * k_dim + zs, minlength=k_dim * k2)
    nz = cxyz > 0
    idx = np.arange(k_dim * k2)[nz]
    ix = idx // k2
    rem = idx % k2
    iy = rem // k_dim
    iz = rem % k_dim
    c_nz = cxyz[nz].astype(np.float64)
    num = c_nz * cy[iy].astype(np.float64)
    den = cxy[ix * k_dim + iy].astype(np.float64) * cyz[iy * k_dim + iz].astype(np.float64)
    return float(np.sum((c_nz / n) * np.log2(num / den)))


def macro_class(word: str) -> int:
    g = extract_gallows(word)
    if g is not None:
        return 0
    if "ch" in word or "sh" in word:
        return 1
    if word[0] in ("o", "a"):
        return 2
    return 3


def part_a_two_step_memory(corpus: Corpus, rng: random.Random, trials: int = 80) -> dict:
    lines_by_hand: dict[str, list[list[str]]] = defaultdict(list)
    for loc in corpus.loci:
        if not loc.is_para:
            continue
        h = corpus.pages_meta.get(loc.page, {}).get("H", "?")
        if h not in ("1", "2", "3"):
            continue
        ws = [t.word for t in loc.tokens if is_clean_eva(t.word)]
        if len(ws) >= 4:
            lines_by_hand[h].append(ws)

    out = {}
    for h in ("1", "2", "3"):
        lines = lines_by_hand[h]
        core_cnt: Counter[str] = Counter()
        for ln in lines:
            for idx, w in enumerate(ln):
                sk = peel_skeleton(w, is_line_first=(idx == 0), is_line_last=(idx == len(ln) - 1))
                core_cnt[sk["core_skel"] or "-"] += 1
        top32 = {k: i for i, (k, _) in enumerate(core_cnt.most_common(32))}

        res_h = {}
        for mode, k_dim in (("macro4", 4), ("core32", 33)):
            seq_lines: list[list[int]] = []
            for ln in lines:
                if mode == "macro4":
                    seq_lines.append([macro_class(w) for w in ln])
                else:
                    seq_lines.append(
                        [
                            top32.get(
                                peel_skeleton(w, is_line_first=(i == 0), is_line_last=(i == len(ln) - 1))["core_skel"]
                                or "-",
                                32,
                            )
                            for i, w in enumerate(ln)
                        ]
                    )

            xs = np.array([ln[i] for ln in seq_lines for i in range(len(ln) - 2)], dtype=np.int64)
            ys = np.array([ln[i + 1] for ln in seq_lines for i in range(len(ln) - 2)], dtype=np.int64)
            zs = np.array([ln[i + 2] for ln in seq_lines for i in range(len(ln) - 2)], dtype=np.int64)
            obs_lag2 = mi_np(xs, zs, k_dim)
            obs_cmi = cond_mi_triples(xs, ys, zs, k_dim)

            starts = [ln[0] for ln in seq_lines]
            trans: dict[int, list[int]] = defaultdict(list)
            for ln in seq_lines:
                for i in range(len(ln) - 1):
                    trans[ln[i]].append(ln[i + 1])
            fallback = [x for ln in seq_lines for x in ln]
            lengths = [len(ln) for ln in seq_lines]

            uni_lag2, mk1_lag2, mk1_cmi = [], [], []
            for _ in range(trials):
                ux, uz = [], []
                mx, my, mz = [], [], []
                for ln, L in zip(seq_lines, lengths):
                    sh = ln[:]
                    rng.shuffle(sh)
                    for i in range(L - 2):
                        ux.append(sh[i])
                        uz.append(sh[i + 2])

                    cur = rng.choice(starts)
                    gen = [cur]
                    for _ in range(L - 1):
                        cur = rng.choice(trans.get(cur) or fallback)
                        gen.append(cur)
                    for i in range(L - 2):
                        mx.append(gen[i])
                        my.append(gen[i + 1])
                        mz.append(gen[i + 2])

                uni_lag2.append(mi_np(np.array(ux, dtype=np.int64), np.array(uz, dtype=np.int64), k_dim))
                mxs, mys, mzs = np.array(mx, dtype=np.int64), np.array(my, dtype=np.int64), np.array(mz, dtype=np.int64)
                mk1_lag2.append(mi_np(mxs, mzs, k_dim))
                mk1_cmi.append(cond_mi_triples(mxs, mys, mzs, k_dim))

            m_mean = sum(mk1_lag2) / trials
            m_sd = math.sqrt(sum((v - m_mean) ** 2 for v in mk1_lag2) / trials) or 1e-9
            c_mean = sum(mk1_cmi) / trials
            c_sd = math.sqrt(sum((v - c_mean) ** 2 for v in mk1_cmi) / trials) or 1e-9

            res_h[mode] = {
                "n_triples": int(len(xs)),
                "obs_lag2_mi": round(obs_lag2, 5),
                "unigram_null_lag2_mi": round(sum(uni_lag2) / trials, 5),
                "markov1_null_lag2_mi": round(m_mean, 5),
                "excess_above_markov1": round(obs_lag2 - m_mean, 5),
                "z_above_markov1": round((obs_lag2 - m_mean) / m_sd, 2),
                "obs_cmi_xz_given_y": round(obs_cmi, 5),
                "markov1_null_cmi": round(c_mean, 5),
                "cmi_z_above_markov1": round((obs_cmi - c_mean) / c_sd, 2),
            }
        out[f"H{h}"] = res_h
    return out


def part_b_gallows_inertia(corpus: Corpus, rng: random.Random, perms: int = 1000) -> dict:
    page_loci: dict[str, list] = defaultdict(list)
    for loc in corpus.loci:
        if loc.is_para:
            page_loci[loc.page].append(loc)

    buckets_kt = ("same_line_gap0", "same_line_gap1", "same_line_gap2p", "across_break", "across_line")
    out = {}

    for target_pair, pair_name in [(("k", "t"), "k_vs_t"), (("p", "f"), "p_vs_f")]:
        res_pair = {}
        for h_filter in ("1", "2", "3", "ALL"):
            pages_seqs = []
            obs_same: Counter[str] = Counter()
            obs_tot: Counter[str] = Counter()

            for p in corpus.page_order:
                h = corpus.pages_meta[p].get("H", "?")
                if h_filter != "ALL" and h != h_filter:
                    continue
                locs = page_loci.get(p, [])
                if not locs:
                    continue
                seq_g: list[int] = []
                transitions: list[str] = []
                prev_g_idx: tuple[int, int, int] | None = None
                for l_idx, loc in enumerate(locs):
                    toks = [t for t in loc.tokens if is_clean_eva(t.word)]
                    for w_idx, t in enumerate(toks):
                        g = extract_gallows(t.word)
                        if g not in target_pair:
                            continue
                        g_id = 0 if g == target_pair[0] else 1
                        if prev_g_idx is not None:
                            pl, ps, pw = prev_g_idx
                            if pl != l_idx:
                                bname = "across_line"
                            elif ps != t.seg_idx:
                                bname = "across_break"
                            else:
                                gap = w_idx - pw - 1
                                bname = "same_line_gap0" if gap == 0 else ("same_line_gap1" if gap == 1 else "same_line_gap2p")
                            transitions.append(bname)
                            obs_tot[bname] += 1
                            if seq_g[-1] == g_id:
                                obs_same[bname] += 1
                        seq_g.append(g_id)
                        prev_g_idx = (l_idx, t.seg_idx, w_idx)
                if len(seq_g) >= 2:
                    pages_seqs.append((seq_g, transitions))

            null_sums: Counter[str] = Counter()
            null_ge: Counter[str] = Counter()
            for _ in range(perms):
                trial_same: Counter[str] = Counter()
                for seq_g, transitions in pages_seqs:
                    sh = seq_g[:]
                    rng.shuffle(sh)
                    for i, bname in enumerate(transitions):
                        if sh[i] == sh[i + 1]:
                            trial_same[bname] += 1
                for bname in buckets_kt:
                    null_sums[bname] += trial_same[bname]
                    if trial_same[bname] >= obs_same[bname]:
                        null_ge[bname] += 1

            res_pair[f"H{h_filter}" if h_filter != "ALL" else "ALL"] = {
                b: {
                    "n": obs_tot[b],
                    "obs_same_rate": round(obs_same[b] / obs_tot[b], 4) if obs_tot[b] else None,
                    "null_same_rate": round((null_sums[b] / perms) / obs_tot[b], 4) if obs_tot[b] else None,
                    "excess_pp": round(100.0 * (obs_same[b] - (null_sums[b] / perms)) / obs_tot[b], 2)
                    if obs_tot[b]
                    else None,
                    "p_perm_1000": round((null_ge[b] + 1) / (perms + 1), 4) if obs_tot[b] else None,
                }
                for b in buckets_kt
                if obs_tot[b] >= 10
            }
        out[pair_name] = res_pair
    return out


def quantized_seam_purged_mi(
    pages_tokens: list[list[list[dict]]], k_top: int, rng: random.Random, shuffles: int = 40
) -> dict:
    """Measure lag-1 and lag-2 skeleton MI purged of 1-char entry/exit seam within pages."""
    skel_counts: Counter[str] = Counter()
    for pg in pages_tokens:
        for ln in pg:
            for item in ln:
                skel_counts[item["skel"]] += 1
    top_map = {k: i for i, (k, _) in enumerate(skel_counts.most_common(k_top))}
    k_dim = k_top + 1

    # Pre-flatten contiguous lines with index offsets so permutations use slice assignments
    enc_pages = []
    l1_left_idx, l1_right_idx = [], []
    l2_left_idx, l2_right_idx = [], []
    flat_sids = []
    flat_sbs = []

    for pg in pages_tokens:
        pg_start = len(flat_sids)
        bucket_indices: dict[tuple[str, str], list[int]] = defaultdict(list)
        for ln in pg:
            ln_start = len(flat_sids)
            for item in ln:
                idx = len(flat_sids)
                sid = top_map.get(item["skel"], k_top)
                sb = (item["f_grp"], item["l_grp"])
                flat_sids.append(sid)
                flat_sbs.append(sb)
                bucket_indices[sb].append(idx)
            L = len(ln)
            for i in range(L - 1):
                l1_left_idx.append(ln_start + i)
                l1_right_idx.append(ln_start + i + 1)
            for i in range(L - 2):
                l2_left_idx.append(ln_start + i)
                l2_right_idx.append(ln_start + i + 2)
        enc_pages.append((pg_start, len(flat_sids), list(bucket_indices.values())))

    arr_sids = np.array(flat_sids, dtype=np.int64)
    l1_l = np.array(l1_left_idx, dtype=np.int64)
    l1_r = np.array(l1_right_idx, dtype=np.int64)
    l2_l = np.array(l2_left_idx, dtype=np.int64)
    l2_r = np.array(l2_right_idx, dtype=np.int64)

    mi1 = mi_np(arr_sids[l1_l], arr_sids[l1_r], k_dim)
    mi2 = mi_np(arr_sids[l2_l], arr_sids[l2_r], k_dim)

    null1, null2, page_null1 = [], [], []
    work_seam = arr_sids.copy()
    work_page = arr_sids.copy()
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    # Pre-extract non-singleton bucket index arrays and values
    nonsing_buckets = [
        (np.array(idxs, dtype=np.int64), arr_sids[idxs].copy())
        for _, _, bs in enc_pages
        for idxs in bs
        if len(idxs) > 1
    ]
    for _ in range(shuffles):
        for pg_start, pg_end, _ in enc_pages:
            np_rng.shuffle(work_page[pg_start:pg_end])
        for idxs_arr, vals_arr in nonsing_buckets:
            np_rng.shuffle(vals_arr)
            work_seam[idxs_arr] = vals_arr

        null1.append(mi_np(work_seam[l1_l], work_seam[l1_r], k_dim))
        null2.append(mi_np(work_seam[l2_l], work_seam[l2_r], k_dim))
        page_null1.append(mi_np(work_page[l1_l], work_page[l1_r], k_dim))

    m1 = sum(null1) / shuffles
    sd1 = math.sqrt(sum((v - m1) ** 2 for v in null1) / shuffles) or 1e-9
    m2 = sum(null2) / shuffles
    sd2 = math.sqrt(sum((v - m2) ** 2 for v in null2) / shuffles) or 1e-9
    pm1 = sum(page_null1) / shuffles
    return {
        "n_lag1": int(len(l1_l)),
        "obs_lag1_mi": round(mi1, 5),
        "seam_purged_null_lag1": round(m1, 5),
        "seam_purged_excess_lag1": round(mi1 - m1, 5),
        "seam_purged_z_lag1": round((mi1 - m1) / sd1, 2),
        "page_only_excess_lag1": round(mi1 - pm1, 5),
        "seam_purged_excess_lag2": round(mi2 - m2, 5),
        "seam_purged_z_lag2": round((mi2 - m2) / sd2, 2),
    }


def first_char_group(w: str) -> str:
    if w.startswith("qo"):
        return "qo"
    if w[0] in ("c", "s") and len(w) >= 2 and w[1] == "h":
        return w[:2]
    if w[0] in ("o", "a", "y", "d", "k", "t"):
        return w[0]
    return "other"


def last_char_group(w: str) -> str:
    if w.endswith("y"):
        return "y"
    if w.endswith("n"):
        return "n"
    if w[-1] in ("r", "l", "m", "d", "s"):
        return w[-1]
    return "other"


def build_peeled_pages(corpus: Corpus, hand_filter: str | None = None) -> list[list[list[dict]]]:
    pages_map: dict[str, list[list[dict]]] = defaultdict(list)
    for loc in corpus.loci:
        if not loc.is_para:
            continue
        h = corpus.pages_meta.get(loc.page, {}).get("H", "?")
        if hand_filter and h != hand_filter:
            continue
        toks = [t for t in loc.tokens if is_clean_eva(t.word)]
        if len(toks) < 2:
            continue
        segs: list[list[tuple[int, str]]] = defaultdict(list)
        for i, t in enumerate(toks):
            segs[t.seg_idx].append((i, t.word))
        for s_idx in sorted(segs):
            seg = segs[s_idx]
            if len(seg) < 2:
                continue
            ln_items = []
            for orig_i, w in seg:
                is_first = orig_i == 0
                is_last = orig_i == len(toks) - 1
                sk = peel_skeleton(
                    w,
                    is_line_first=is_first,
                    is_line_last=is_last,
                    is_para_start=(is_first and loc.is_para_start),
                )
                ln_items.append(
                    {
                        "skel": sk["full_skel"] or "-",
                        "f_grp": first_char_group(w),
                        "l_grp": last_char_group(w),
                    }
                )
            pages_map[loc.page].append(ln_items)
    return [pages_map[p] for p in corpus.page_order if pages_map[p]]


def build_tsv_unglued_pages(tsv_rows: list[dict[str, str]], hand_filter: str | None = None) -> list[list[list[dict]]]:
    pages_loci: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    page_order: list[str] = []
    for r in tsv_rows:
        if hand_filter and r["hand"] != hand_filter:
            continue
        p = r["page"]
        if p not in pages_loci:
            page_order.append(p)
        pages_loci[p][r["locus"]].append(r)

    pages_out = []
    for p in page_order:
        pg = []
        for rlist in pages_loci[p].values():
            flat_items = []
            for i, r in enumerate(rlist):
                pieces = [pc for pc in r["layer"].split() if pc]
                is_first = i == 0
                is_last = i == len(rlist) - 1
                for pc_i, pc in enumerate(pieces):
                    sk = peel_skeleton(
                        pc,
                        is_line_first=(is_first and pc_i == 0),
                        is_line_last=(is_last and pc_i == len(pieces) - 1),
                        is_para_start=(is_first and pc_i == 0 and r["opens"] == "1"),
                    )
                    flat_items.append(
                        {
                            "skel": sk["full_skel"] or "-",
                            "f_grp": first_char_group(pc),
                            "l_grp": last_char_group(pc),
                        }
                    )
            if len(flat_items) >= 2:
                pg.append(flat_items)
        if pg:
            pages_out.append(pg)
    return pages_out


def build_control_pages_skel(words: list[str], lang: str, use_abjad: bool) -> list[list[list[dict]]]:
    pages = []
    idx = 0
    n = len(words)
    while idx + 9 <= n:
        pg = []
        for _ in range(20):
            if idx + 9 > n:
                break
            ln = words[idx : idx + 9]
            idx += 9
            pg.append(
                [
                    {
                        "skel": abjad_skeleton(w, lang) if use_abjad else w,
                        "f_grp": w[0],
                        "l_grp": w[-1],
                    }
                    for w in ln
                ]
            )
        if pg:
            pages.append(pg)
    return pages


def main() -> None:
    import time
    t0 = time.perf_counter()
    rng = random.Random(20261214)
    zl = load_ivtff(ZL_PATH)
    it = load_ivtff(IT_PATH)
    tsv_rows = load_tokens_tsv("standing_stem")

    part_a = {
        "ZL": part_a_two_step_memory(zl, rng, trials=40),
        "IT": part_a_two_step_memory(it, rng, trials=40),
    }
    print(f"[timing] Part A done in {time.perf_counter()-t0:.2f}s", flush=True)

    part_b = {
        "ZL": part_b_gallows_inertia(zl, rng, perms=500),
        "IT": part_b_gallows_inertia(it, rng, perms=500),
    }
    print(f"[timing] Part B done in {time.perf_counter()-t0:.2f}s", flush=True)

    part_c_voynich = {}
    for label, corp, h in [
        ("ZL_ALL", zl, None),
        ("ZL_H1", zl, "1"),
        ("ZL_H2", zl, "2"),
        ("ZL_H3", zl, "3"),
        ("IT_ALL", it, None),
        ("IT_H2", it, "2"),
        ("IT_H3", it, "3"),
    ]:
        pgs = build_peeled_pages(corp, h)
        part_c_voynich[label] = {
            "K16": quantized_seam_purged_mi(pgs, 16, rng, shuffles=25),
            "K48": quantized_seam_purged_mi(pgs, 48, rng, shuffles=25),
        }

    for label, h in [("TSV_standing_ALL", None), ("TSV_standing_H2", "2"), ("TSV_standing_H3", "3")]:
        pgs = build_tsv_unglued_pages(tsv_rows, h)
        part_c_voynich[label] = {
            "K16": quantized_seam_purged_mi(pgs, 16, rng, shuffles=25),
            "K48": quantized_seam_purged_mi(pgs, 48, rng, shuffles=25),
        }
    print(f"[timing] Part C Voynich done in {time.perf_counter()-t0:.2f}s", flush=True)

    part_c_controls = {}
    for lang in CONTROL_FILES:
        ws = load_control_words(lang, max_words=20000)
        part_c_controls[lang] = {
            "full_K16": quantized_seam_purged_mi(build_control_pages_skel(ws, lang, False), 16, rng, shuffles=15),
            "full_K48": quantized_seam_purged_mi(build_control_pages_skel(ws, lang, False), 48, rng, shuffles=15),
            "abjad_K16": quantized_seam_purged_mi(build_control_pages_skel(ws, lang, True), 16, rng, shuffles=15),
            "abjad_K48": quantized_seam_purged_mi(build_control_pages_skel(ws, lang, True), 48, rng, shuffles=15),
        }
    print(f"[timing] Part C Controls done in {time.perf_counter()-t0:.2f}s", flush=True)

    sa_triggered = [
        (k, kmode, v["seam_purged_excess_lag1"], v["seam_purged_z_lag1"])
        for k, modes in part_c_voynich.items()
        for kmode, v in modes.items()
        if v["seam_purged_excess_lag1"] > 0.03 and v["seam_purged_z_lag1"] > 4.0
    ]

    out = {
        "part_a_two_step_memory": part_a,
        "part_b_gallows_inertia": part_b,
        "part_c_peeled_core_mi": {
            "voynich": part_c_voynich,
            "controls": part_c_controls,
            "sa_triggered": sa_triggered,
        },
    }
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== PART A: 2-STEP MEMORY BEYOND MARKOV-1 (ZL vs IT) ===")
    for src in ("ZL", "IT"):
        for h, modes in part_a[src].items():
            for m, d in modes.items():
                print(
                    f"{src} {h} {m:<6}: lag2_excess={d['excess_above_markov1']} (z={d['z_above_markov1']}) | "
                    f"CMI_z={d['cmi_z_above_markov1']}"
                )
    print("=== PART B: GALLOWS INERTIA (k/t & p/f, ALL hands) ===")
    for src in ("ZL", "IT"):
        for pair in ("k_vs_t", "p_vs_f"):
            print(f"{src} {pair} ALL:", json.dumps(part_b[src][pair]["ALL"], ensure_ascii=False))
    print("=== PART C: SEAM-PURGED PEELED CORE MI (K16 / K48) ===")
    for k, d in part_c_voynich.items():
        print(
            f"{k:<18} K16: purged={d['K16']['seam_purged_excess_lag1']} (z={d['K16']['seam_purged_z_lag1']}), "
            f"page_only={d['K16']['page_only_excess_lag1']} | "
            f"K48: purged={d['K48']['seam_purged_excess_lag1']} (z={d['K48']['seam_purged_z_lag1']})"
        )
    print("SA triggered:", sa_triggered)
    print("--- Controls (K16 full / abjad) ---")
    for lang, d in part_c_controls.items():
        print(
            f"{lang:<12} full_K16={d['full_K16']['seam_purged_excess_lag1']} (page={d['full_K16']['page_only_excess_lag1']}) | "
            f"abjad_K16={d['abjad_K16']['seam_purged_excess_lag1']} (page={d['abjad_K16']['page_only_excess_lag1']})"
        )


if __name__ == "__main__":
    main()
