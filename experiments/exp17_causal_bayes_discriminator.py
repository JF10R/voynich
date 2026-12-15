"""Experiment 17 (Wave 14): Orthogonal Causal & Information-Theoretic Adjudication.

Compares Real Voynich (ZL & IT, Currier A & B), Super-Unicity Planted Ciphers
(G8b_Super_H8_N30, G8b_Super_H12_N30_C20, G8b_Super_H16_N30_C20, G8b_Alberti_4Reg),
Zero-Language Pseudo-Linguistic Models (G9_PseudoLing_LineReset, G9_PseudoLing_ParaCont),
and G8_MultiScaleTable_24x24 across 4 orthogonal unseen discriminators:

  C1: Intra-Paragraph Cross-Line Core Continuity vs 500 within-folio line permutations
  C2: 4x4 Sub-Morphemic Cross-Word Slot MI Matrix & Deep-Lexical Core Share
  C3: Unseen Odd-Page Hapax MDL Slot-Automaton Surprisal & OOV Gap
  C4: Seam-Purged Skip-PPMI Effective Spectral Rank (k_sig_99) & Within-Paragraph
      Line-Shuffle vs Within-Line Word-Shuffle Witten-Bell Log-Loss
"""

from __future__ import annotations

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
    extract_gallows,
    fast_edit_le2,
    load_historical_words,
    load_ivtff,
    load_tokens_tsv,
    peel_skeleton,
    split_parts,
)
from src.voynich_gpu_solver import split_interleaved_words
from src.voynich_novel_algos import (
    build_skip_ppmi_geometry,
    build_super_unicity_planted_corpus,
    eval_mdl_slot_automaton,
    induce_mdl_slot_automaton,
    simulate_g9_pseudoling,
    train_g9_pseudoling_even,
)
from experiments.exp03_layer_peeling_cryptanalysis import first_char_group, last_char_group, mi_np
from experiments.exp04_bimodal_scribe_benchmark import extract_subcorpus_layout
from experiments.exp14_g8_full_closure_vs_verba_ignota import simulate_g8_multiscale_table_nolang

OUT_PATH = (Path(__file__).resolve().parents[1] / "experiments/exp17_results.json")


def _extract_paragraphs(pages: list[dict]) -> list[tuple[int, list[list[str]]]]:
    """Group page lines into contiguous paragraphs: returns list of (page_idx, [line_words, ...])."""
    paras: list[tuple[int, list[list[str]]]] = []
    for p_idx, pg in enumerate(pages):
        cur: list[list[str]] = []
        for ln in pg["lines"]:
            if ln["is_para_start"] and cur:
                paras.append((p_idx, cur))
                cur = []
            cur.append(ln["words"])
            if ln["is_para_end"]:
                paras.append((p_idx, cur))
                cur = []
        if cur:
            paras.append((p_idx, cur))
    return paras


def compute_c1_crossline_continuity(pages: list[dict], n_perms: int = 500, seed: int = 171) -> dict:
    """C1: Within-paragraph cross-line core lag-1 MI & 2-window continuity vs 500 within-folio line perms."""
    rng = random.Random(seed)
    paras = _extract_paragraphs(pages)

    # Precompute peeled cores per line and map to top-48 core_skel IDs
    core_cnt: Counter[str] = Counter()
    page_lines_cores: list[list[list[str]]] = []
    para_refs: list[list[tuple[int, int]]] = []  # each para is list of (pg_idx, line_idx_in_pg)

    for pg in pages:
        l_cores = []
        for ln in pg["lines"]:
            ws = ln["words"]
            L = len(ws)
            cs = [
                peel_skeleton(w, is_line_first=(i == 0), is_line_last=(i == L - 1))["core_skel"] or "-"
                for i, w in enumerate(ws)
            ]
            l_cores.append(cs)
            for c in cs:
                core_cnt[c] += 1
        page_lines_cores.append(l_cores)

    top48 = {c: i for i, (c, _) in enumerate(core_cnt.most_common(47))}
    K = 48

    def _cid(c: str) -> int:
        return top48.get(c, 47)

    # Rebuild paragraphs indexed within each page
    pg_paras: list[list[list[int]]] = []
    for p_idx, pg in enumerate(pages):
        cur_indices: list[int] = []
        pg_p_list: list[list[int]] = []
        for l_idx, ln in enumerate(pg["lines"]):
            if ln["is_para_start"] and cur_indices:
                pg_p_list.append(cur_indices)
                cur_indices = []
            cur_indices.append(l_idx)
            if ln["is_para_end"]:
                pg_p_list.append(cur_indices)
                cur_indices = []
        if cur_indices:
            pg_p_list.append(cur_indices)
        pg_paras.append(pg_p_list)

    # Convert page_lines_cores to IDs
    page_ids = [[[ _cid(c) for c in lcs] for lcs in pl] for pl in page_lines_cores]

    # Intra-line core MI reference (for ratio_cross_to_intra_line)
    in_l, in_r = [], []
    for p_idx, pg in enumerate(pages):
        for l_idx, ln in enumerate(pg["lines"]):
            ids = page_ids[p_idx][l_idx]
            bset = set(ln["break_after"])
            for i in range(len(ids) - 1):
                if i not in bset:
                    in_l.append(ids[i])
                    in_r.append(ids[i + 1])
    intra_mi_raw = mi_np(np.array(in_l, dtype=np.int64), np.array(in_r, dtype=np.int64), K)
    # Shuffle within page for intra-line baseline
    intra_null = 0.0
    for _ in range(10):
        sl, sr = [], []
        for p_idx, pg in enumerate(pages):
            flat = [x for ids in page_ids[p_idx] for x in ids]
            rng.shuffle(flat)
            pos = 0
            for l_idx, ln in enumerate(pg["lines"]):
                L = len(ln["words"])
                bset = set(ln["break_after"])
                sub = flat[pos : pos + L]
                pos += L
                for i in range(L - 1):
                    if i not in bset:
                        sl.append(sub[i])
                        sr.append(sub[i + 1])
        intra_null += mi_np(np.array(sl, dtype=np.int64), np.array(sr, dtype=np.int64), K)
    intra_excess = intra_mi_raw - (intra_null / 10.0)

    def _eval_cross(line_order_per_pg: list[list[int]] | None) -> tuple[float, float]:
        xs1, ys1 = [], []
        xs2, ys2 = [], []
        for p_idx, p_list in enumerate(pg_paras):
            perm = line_order_per_pg[p_idx] if line_order_per_pg is not None else None
            for para_lines in p_list:
                if len(para_lines) < 3:
                    continue
                for idx_k in range(len(para_lines) - 1):
                    la = perm[para_lines[idx_k]] if perm is not None else para_lines[idx_k]
                    lb = perm[para_lines[idx_k + 1]] if perm is not None else para_lines[idx_k + 1]
                    ca = page_ids[p_idx][la]
                    cb = page_ids[p_idx][lb]
                    if ca and cb:
                        xs1.append(ca[-1])
                        ys1.append(cb[0])
                        for xa in ca[-2:]:
                            for yb in cb[:2]:
                                xs2.append(xa)
                                ys2.append(yb)
        if not xs1:
            return 0.0, 0.0
        m1 = mi_np(np.array(xs1, dtype=np.int64), np.array(ys1, dtype=np.int64), K)
        m2 = mi_np(np.array(xs2, dtype=np.int64), np.array(ys2, dtype=np.int64), K)
        return m1, m2

    obs_m1, obs_m2 = _eval_cross(None)
    null_m1, null_m2 = [], []
    base_orders = [list(range(len(pl))) for pl in page_ids]
    for _ in range(n_perms):
        perm_pg = []
        for ord_l in base_orders:
            cp = ord_l[:]
            rng.shuffle(cp)
            perm_pg.append(cp)
        pm1, pm2 = _eval_cross(perm_pg)
        null_m1.append(pm1)
        null_m2.append(pm2)

    m1_mean, m1_sd = statistics.mean(null_m1), max(1e-5, statistics.stdev(null_m1))
    m2_mean, m2_sd = statistics.mean(null_m2), max(1e-5, statistics.stdev(null_m2))
    ex1 = obs_m1 - m1_mean
    ex2 = obs_m2 - m2_mean
    z1 = ex1 / m1_sd
    p1 = (sum(1 for x in null_m1 if x >= obs_m1) + 1) / (n_perms + 1)

    return {
        "cross_line_excess_bits": round(ex1, 5),
        "win2_excess_bits": round(ex2, 5),
        "z_perm": round(z1, 2),
        "p_perm": round(p1, 4),
        "intra_line_core_excess_bits": round(intra_excess, 5),
        "ratio_cross_to_intra_line": round(ex1 / max(1e-4, intra_excess), 3),
    }


def compute_c2_slot_coupling_matrix(pages: list[dict], n_shuf: int = 20, seed: int = 172) -> dict:
    """C2: 4x4 Sub-Morphemic Slot MI Matrix (prefix, gallows, core_stem, ending) & conditional core MI."""
    rng = random.Random(seed)
    slots_names = ("prefix", "gallows", "core_stem", "ending")

    # Collect raw tokens & 4-tuples per page
    raw_items: list[tuple[int, int, str, str, str, str]] = []  # (pg_idx, is_adj_next, pref, gal, core, end)
    slot_cnt = [Counter() for _ in range(4)]

    page_pairs: list[tuple[int, int]] = []
    idx_counter = 0
    for p_idx, pg in enumerate(pages):
        for ln in pg["lines"]:
            ws = ln["words"]
            L = len(ws)
            bset = set(ln["break_after"])
            line_start_idx = idx_counter
            for i, w in enumerate(ws):
                pr, _, _ = split_parts(w)
                ga = extract_gallows(w) or "-"
                sk = peel_skeleton(w, is_line_first=(i == 0), is_line_last=(i == L - 1))
                co = sk["core_skel"] or "-"
                en = sk["end_skel"] or "-"
                tup = (pr, ga, co, en)
                for s_i, val in enumerate(tup):
                    slot_cnt[s_i][val] += 1
                raw_items.append((p_idx, tup))
                idx_counter += 1
            for i in range(L - 1):
                if i not in bset:
                    page_pairs.append((line_start_idx + i, line_start_idx + i + 1))

    K_s = 24
    maps = [{k: i for i, (k, _) in enumerate(cnt.most_common(K_s - 1))} for cnt in slot_cnt]
    encoded = np.array(
        [[maps[s_i].get(item[1][s_i], K_s - 1) for s_i in range(4)] for item in raw_items],
        dtype=np.int64,
    )
    l_idx = np.array([a for a, _ in page_pairs], dtype=np.int64)
    r_idx = np.array([b for _, b in page_pairs], dtype=np.int64)

    M_obs = np.zeros((4, 4), dtype=np.float64)
    for a in range(4):
        for b in range(4):
            M_obs[a, b] = mi_np(encoded[l_idx, a], encoded[r_idx, b], K_s)

    # Page-shuffle null for 4x4 matrix
    pg_indices: dict[int, list[int]] = defaultdict(list)
    for idx_i, (p_idx, _) in enumerate(raw_items):
        pg_indices[p_idx].append(idx_i)
    pg_pair_idx = [(pg_indices[raw_items[a][0]], a, b) for a, b in page_pairs]  # unused helper; build fast perm

    M_null = np.zeros((4, 4), dtype=np.float64)
    enc_perm = encoded.copy()
    for _ in range(n_shuf):
        for p_idx, idxs in pg_indices.items():
            sh = idxs[:]
            rng.shuffle(sh)
            enc_perm[idxs] = encoded[sh]
        for a in range(4):
            for b in range(4):
                M_null[a, b] += mi_np(enc_perm[l_idx, a], enc_perm[r_idx, b], K_s)
    M_null /= float(n_shuf)
    M_ex = M_obs - M_null

    pos_sum = float(np.sum(np.maximum(M_ex, 0.0)))
    deep_lex_share = float(max(0.0, M_ex[2, 2]) / max(1e-6, pos_sum))

    # Conditional I(core_t ; core_{t+1} | ending_t, prefix_{t+1}, gallows_t) minus within-bucket shuffle
    cond_buckets: dict[tuple[int, int, int], list[tuple[int, int]]] = defaultdict(list)
    for a_i, b_i in zip(l_idx.tolist(), r_idx.tolist()):
        key = (int(encoded[a_i, 3]), int(encoded[b_i, 0]), int(encoded[a_i, 1]))
        cond_buckets[key].append((int(encoded[a_i, 2]), int(encoded[b_i, 2])))

    tot_cb = sum(len(v) for v in cond_buckets.values() if len(v) >= 8)
    obs_cond, null_cond = 0.0, 0.0
    for key, pairs in cond_buckets.items():
        if len(pairs) < 8:
            continue
        wt = len(pairs) / max(1, tot_cb)
        xs = np.array([p[0] for p in pairs], dtype=np.int64)
        ys = np.array([p[1] for p in pairs], dtype=np.int64)
        obs_cond += wt * mi_np(xs, ys, K_s)
        sh_acc = 0.0
        ys_sh = ys.copy()
        for _ in range(n_shuf):
            np.random.default_rng(rng.randrange(1, 10**8)).shuffle(ys_sh)
            sh_acc += mi_np(xs, ys_sh, K_s)
        null_cond += wt * (sh_acc / n_shuf)

    mat_dict = {
        f"{slots_names[a]}->{slots_names[b]}": round(float(M_ex[a, b]), 5)
        for a in range(4)
        for b in range(4)
    }
    return {
        "slot_mi_matrix_excess_bits": mat_dict,
        "core_to_core_excess_bits": round(float(M_ex[2, 2]), 5),
        "total_positive_slot_mi_bits": round(pos_sum, 5),
        "deep_lexical_share": round(deep_lex_share, 4),
        "cond_core_mi_given_seam_bits": round(float(obs_cond - null_cond), 5),
    }


def compute_c3_hapax_surprisal(ev_pages: list[dict], od_pages: list[dict]) -> dict:
    ev_w = [w for pg in ev_pages for ln in pg["lines"] for w in ln["words"]]
    od_w = [w for pg in od_pages for ln in pg["lines"] for w in ln["words"]]
    auto = induce_mdl_slot_automaton(ev_w, mode="types", S=6, K_h=6, n_iters=18, seed=42)
    res = eval_mdl_slot_automaton(auto, od_w, seen_vocab=set(ev_w))
    return {
        "odd_seen_bpc": res["odd_seen_bits_per_char"],
        "odd_unseen_hapax_bpc": res["odd_unseen_hapax_bits_per_char"],
        "oov_gap_bpc": res["oov_gap_bits_per_char"],
        "mdl_total_bpc": res["mdl_total_bits_per_char"],
    }


def compute_c4_spectral_rank_and_line_loss(ev_pages: list[dict], od_pages: list[dict], n_shuf: int = 80, seed: int = 174) -> dict:
    """C4: Seam-Purged Skip-PPMI Effective Spectral Rank k_sig_99 & Para Line-Order WB Log-Loss."""
    rng = random.Random(seed)

    def _line_core_segs(pages: list[dict]) -> list[list[str]]:
        segs = []
        for pg in pages:
            for ln in pg["lines"]:
                ws = ln["words"]
                L = len(ws)
                bset = set(ln["break_after"])
                cur = []
                for i, w in enumerate(ws):
                    cs = peel_skeleton(w, is_line_first=(i == 0), is_line_last=(i == L - 1))["core_skel"] or "-"
                    cur.append(cs)
                    if i in bset:
                        if len(cur) >= 2:
                            segs.append(cur)
                        cur = []
                if len(cur) >= 2:
                    segs.append(cur)
        return segs

    od_segs_str = _line_core_segs(od_pages)
    ev_segs_str = _line_core_segs(ev_pages)

    # Top-200 cores for Skip-PPMI spectral rank Parallel Analysis
    cnt = Counter(c for s in od_segs_str for c in s)
    top_v = [c for c, _ in cnt.most_common(160)]
    V_c = len(top_v)
    c2i = {c: i for i, c in enumerate(top_v)}
    od_id_segs = [[c2i[c] for c in s if c in c2i] for s in od_segs_str]
    od_id_segs = [s for s in od_id_segs if len(s) >= 2]

    def _skip_svals(id_segs: list[list[int]]) -> np.ndarray:
        # max_rank=V_c-1: uncapped, so k_sig_99 is not censored at the default 20
        _, Psi = build_skip_ppmi_geometry(id_segs, V_c, vocab_tokens=top_v, purge_seam=True, max_rank=V_c - 1)
        # Recompute S singular values directly via build_skip_ppmi norms (norms of Psi columns = sqrt(sigma))
        col_norms = np.linalg.norm(Psi, axis=0)
        return (col_norms ** 2)

    sig_obs = _skip_svals(od_id_segs)
    k_sv = len(sig_obs)

    # Build seam-bucket pools over odd tokens for valid parallel analysis null
    od_tok_items = []
    line_tpl = []
    for pg in od_pages:
        for ln in pg["lines"]:
            ws = ln["words"]
            L = len(ws)
            bset = set(ln["break_after"])
            cur = []
            for i, w in enumerate(ws):
                cs = peel_skeleton(w, is_line_first=(i == 0), is_line_last=(i == L - 1))["core_skel"] or "-"
                if cs in c2i:
                    sb = (first_char_group(w), last_char_group(w))
                    cur.append((c2i[cs], sb))
                if i in bset:
                    if len(cur) >= 2:
                        line_tpl.append(cur)
                    cur = []
            if len(cur) >= 2:
                line_tpl.append(cur)

    sb_pools: dict[tuple[str, str], list[int]] = defaultdict(list)
    for seg in line_tpl:
        for cid_v, sb in seg:
            sb_pools[sb].append(cid_v)

    sig_nulls = np.zeros((n_shuf, k_sv), dtype=np.float64)
    for s_i in range(n_shuf):
        sh_p = {}
        for sb, pool in sb_pools.items():
            sp = pool[:]
            rng.shuffle(sp)
            sh_p[sb] = sp
        ptrs = {sb: 0 for sb in sb_pools}
        sh_segs = []
        for seg in line_tpl:
            s_out = []
            for _, sb in seg:
                s_out.append(sh_p[sb][ptrs[sb]])
                ptrs[sb] += 1
            sh_segs.append(s_out)
        sv = _skip_svals(sh_segs)
        sig_nulls[s_i, : min(k_sv, len(sv))] = sv[: min(k_sv, len(sv))]

    p99 = np.percentile(sig_nulls, 99, axis=0)
    k_sig_99 = int(np.sum(sig_obs > p99))
    k_sig_99_top20 = int(np.sum(sig_obs[:20] > p99[:20]))  # the pre-2026-12-14 capped statistic
    excess_sv_mass = float(np.sum(np.maximum(0.0, sig_obs - p99)))

    # Within-Paragraph Line-Shuffle vs Word-Shuffle Witten-Bell Bigram/Trigram Cross-Entropy
    ev_cores_flat = [c for s in ev_segs_str for c in s]
    top_lm = {c: i for i, (c, _) in enumerate(Counter(ev_cores_flat).most_common(63))}
    M_lm = 64

    def _cid_lm(c: str) -> int:
        return top_lm.get(c, 63)

    c1 = np.full(M_lm, 1.0, dtype=np.float64)
    c2 = np.zeros((M_lm, M_lm), dtype=np.float64)
    c3 = np.zeros((M_lm, M_lm, M_lm), dtype=np.float64)
    for s in ev_segs_str:
        ids = [_cid_lm(c) for c in s]
        for a in ids:
            c1[a] += 1.0
        for a, b in zip(ids[:-1], ids[1:]):
            c2[a, b] += 1.0
        for a, b, c in zip(ids[:-2], ids[1:-1], ids[2:]):
            c3[a, b, c] += 1.0
    p1 = c1 / c1.sum()
    row2 = c2.sum(axis=1, keepdims=True)
    w2 = row2 / (row2 + 0.08 * M_lm)
    P2 = np.maximum(1e-8, w2 * np.divide(c2, np.maximum(row2, 1.0)) + (1.0 - w2) * p1[None, :])
    row3 = c3.sum(axis=2, keepdims=True)
    w3 = row3 / (row3 + 0.15 * M_lm)
    P3 = np.maximum(1e-8, w3 * np.divide(c3, np.maximum(row3, 1.0)) + (1.0 - w3) * P2[None, :, :])

    od_paras = _extract_paragraphs(od_pages)
    para_line_ids = []
    for _, lines_w in od_paras:
        if len(lines_w) < 3:
            continue
        p_lines = []
        for ws in lines_w:
            L = len(ws)
            p_lines.append([_cid_lm(peel_skeleton(w, is_line_first=(i == 0), is_line_last=(i == L - 1))["core_skel"] or "-") for i, w in enumerate(ws)])
        para_line_ids.append(p_lines)

    def _xent_paras(p_list: list[list[list[int]]]) -> float:
        tot_bits, tot_n = 0.0, 0
        for pl in p_list:
            seq = [x for ln in pl for x in ln]
            if len(seq) < 3:
                continue
            tot_bits += -math.log2(p1[seq[0]]) - math.log2(P2[seq[0], seq[1]])
            tot_n += 2
            for a, b, c in zip(seq[:-2], seq[1:-1], seq[2:]):
                tot_bits += -math.log2(P3[a, b, c])
                tot_n += 1
        return float(tot_bits / max(1, tot_n))

    xent_orig = _xent_paras(para_line_ids)
    # 20 line shuffles & 20 word-within-line shuffles
    x_line_sh, x_word_sh = 0.0, 0.0
    for _ in range(20):
        pl_l = []
        pl_w = []
        for pl in para_line_ids:
            cp = pl[:]
            rng.shuffle(cp)
            pl_l.append(cp)
            w_sub = []
            for ln in pl:
                lc = ln[:]
                rng.shuffle(lc)
                w_sub.append(lc)
            pl_w.append(w_sub)
        x_line_sh += _xent_paras(pl_l)
        x_word_sh += _xent_paras(pl_w)
    delta_line = (x_line_sh / 20.0) - xent_orig
    delta_word = (x_word_sh / 20.0) - xent_orig

    return {
        "k_sig_99": k_sig_99,
        "k_sv_examined": int(k_sv),
        "k_sig_99_top20": k_sig_99_top20,
        "excess_sv_mass": round(excess_sv_mass, 4),
        "xent_para_orig_bits": round(xent_orig, 4),
        "delta_line_shuffle_bits": round(delta_line, 5),
        "delta_word_shuffle_bits": round(delta_word, 5),
    }


def evaluate_all_c1_to_c4(name: str, ev_pages: list[dict], od_pages: list[dict]) -> dict:
    c1 = compute_c1_crossline_continuity(od_pages, n_perms=500, seed=171)
    c2 = compute_c2_slot_coupling_matrix(od_pages, n_shuf=20, seed=172)
    c3 = compute_c3_hapax_surprisal(ev_pages, od_pages)
    c4 = compute_c4_spectral_rank_and_line_loss(ev_pages, od_pages, n_shuf=80, seed=174)
    print(
        f"  [exp17] {name:<28} C1_ex={c1['cross_line_excess_bits']:+.5f}(z={c1['z_perm']:4.1f}) "
        f"| C2_lex={c2['deep_lexical_share']:.3f} | C3_gap={c3['oov_gap_bpc']:+.3f} "
        f"| C4_rk={c4['k_sig_99']:2d} C4_ln={c4['delta_line_shuffle_bits']:+.5f}",
        flush=True,
    )
    return {"C1": c1, "C2": c2, "C3": c3, "C4": c4}


def main() -> None:
    t0 = time.perf_counter()
    rng = random.Random(20261217)
    zl = load_ivtff(ZL_PATH)
    it = load_ivtff(IT_PATH)
    tsv_rows = load_tokens_tsv("standing_stem")
    tsv_by_page: dict[str, list[str]] = defaultdict(list)
    for r in tsv_rows:
        tsv_by_page[r["page"]].extend(pc for pc in r["layer"].split() if pc)

    zl_a_ev, zl_a_od = extract_subcorpus_layout(zl, "A")
    it_a_ev, it_a_od = extract_subcorpus_layout(it, "A")
    zl_b_ev, zl_b_od = extract_subcorpus_layout(zl, "B")
    it_b_ev, it_b_od = extract_subcorpus_layout(it, "B")

    g9_b = train_g9_pseudoling_even(zl_b_ev, tsv_by_page, seed=2026)

    latin_w = load_historical_words("latin_herbal_egerton747", max_words=50000)
    lat_ev_w, lat_od_w = split_interleaved_words(latin_w, block_size=200)
    northit_w = load_historical_words("northit_bologna_ricettario", max_words=50000)
    nit_ev_w, nit_od_w = split_interleaved_words(northit_w, block_size=200)

    print("[exp17] Generating synthetic model cohorts on Currier B Even/Odd layouts...", flush=True)
    candidates_pages: dict[str, tuple[list[dict], list[dict]]] = {
        "VOYNICH_ZL_B": (zl_b_ev, zl_b_od),
        "VOYNICH_IT_B": (it_b_ev, it_b_od),
        "VOYNICH_ZL_A": (zl_a_ev, zl_a_od),
        "VOYNICH_IT_A": (it_a_ev, it_a_od),
        "G8b_Super_H8_N30": (
            build_super_unicity_planted_corpus(lat_ev_w, "latin_herbal_egerton747", zl_b_ev, g9_b, rng, H_homophones=8, null_frac=0.30, contract_frac=0.0, top_k_syls=64),
            build_super_unicity_planted_corpus(lat_od_w, "latin_herbal_egerton747", zl_b_od, g9_b, rng, H_homophones=8, null_frac=0.30, contract_frac=0.0, top_k_syls=64),
        ),
        "G8b_Super_H12_N30_C20": (
            build_super_unicity_planted_corpus(lat_ev_w, "latin_herbal_egerton747", zl_b_ev, g9_b, rng, H_homophones=12, null_frac=0.30, contract_frac=0.20, top_k_syls=64),
            build_super_unicity_planted_corpus(lat_od_w, "latin_herbal_egerton747", zl_b_od, g9_b, rng, H_homophones=12, null_frac=0.30, contract_frac=0.20, top_k_syls=64),
        ),
        "G8b_Super_H16_N30_C20": (
            build_super_unicity_planted_corpus(lat_ev_w, "latin_herbal_egerton747", zl_b_ev, g9_b, rng, H_homophones=16, null_frac=0.30, contract_frac=0.20, top_k_syls=64),
            build_super_unicity_planted_corpus(lat_od_w, "latin_herbal_egerton747", zl_b_od, g9_b, rng, H_homophones=16, null_frac=0.30, contract_frac=0.20, top_k_syls=64),
        ),
        "G8b_Alberti_4Reg": (
            build_super_unicity_planted_corpus(nit_ev_w, "northit_bologna_ricettario", zl_b_ev, g9_b, rng, H_homophones=4, null_frac=0.0, contract_frac=0.0, alberti_gallows=True, top_k_syls=64),
            build_super_unicity_planted_corpus(nit_od_w, "northit_bologna_ricettario", zl_b_od, g9_b, rng, H_homophones=4, null_frac=0.0, contract_frac=0.0, alberti_gallows=True, top_k_syls=64),
        ),
        "G9_PseudoLing_LineReset": (
            simulate_g9_pseudoling(zl_b_ev, g9_b, rng, reset_each_line=True),
            simulate_g9_pseudoling(zl_b_od, g9_b, rng, reset_each_line=True),
        ),
        "G9_PseudoLing_ParaCont": (
            simulate_g9_pseudoling(zl_b_ev, g9_b, rng, reset_each_line=False),
            simulate_g9_pseudoling(zl_b_od, g9_b, rng, reset_each_line=False),
        ),
        "G8_MultiScaleTable_24x24": (
            simulate_g8_multiscale_table_nolang(zl_b_ev, g9_b, rng),
            simulate_g8_multiscale_table_nolang(zl_b_od, g9_b, rng),
        ),
    }

    print("[exp17] Evaluating C1..C4 orthogonal discriminators...", flush=True)
    profiles = {}
    for name, (ev_p, od_p) in candidates_pages.items():
        profiles[name] = evaluate_all_c1_to_c4(name, ev_p, od_p)

    # 5D orthogonal summary vector for Mahalanobis / Standardized L2 comparison & Log-Bayes Factor
    def _vec(p: dict) -> np.ndarray:
        return np.array(
            [
                p["C1"]["cross_line_excess_bits"],
                p["C2"]["deep_lexical_share"],
                p["C3"]["oov_gap_bpc"],
                float(p["C4"]["k_sig_99"]),
                p["C4"]["delta_line_shuffle_bits"],
            ],
            dtype=np.float64,
        )

    vecs = {k: _vec(v) for k, v in profiles.items()}
    mat = np.array(list(vecs.values()), dtype=np.float64)
    stds = np.maximum(mat.std(axis=0), 1e-4)

    vb = vecs["VOYNICH_ZL_B"]
    va = vecs["VOYNICH_ZL_A"]
    v_super_mean = np.mean([vecs["G8b_Super_H8_N30"], vecs["G8b_Super_H12_N30_C20"], vecs["G8b_Super_H16_N30_C20"]], axis=0)
    v_g9_mean = np.mean([vecs["G9_PseudoLing_LineReset"], vecs["G9_PseudoLing_ParaCont"]], axis=0)

    comparison_table = {}
    for name, v in vecs.items():
        dz_b = float(np.linalg.norm((v - vb) / stds))
        dz_a = float(np.linalg.norm((v - va) / stds))
        # Gaussian log-likelihood ratio relative to G8b_Super family vs G9_PseudoLing family
        ll_super = -0.5 * float(np.sum(((v - v_super_mean) / stds) ** 2))
        ll_g9 = -0.5 * float(np.sum(((v - v_g9_mean) / stds) ** 2))
        comparison_table[name] = {
            "dist_to_ZL_B_z": round(dz_b, 3),
            "dist_to_ZL_A_z": round(dz_a, 3),
            "log_BF_G9_over_SuperCipher": round(ll_g9 - ll_super, 3),
        }

    print("\n=== exp17 5D Orthogonal Adjudication (C1..C4) ===")
    for name, row in comparison_table.items():
        print(
            f"  {name:<28} dist_ZL_B={row['dist_to_ZL_B_z']:5.3f} sigma | dist_ZL_A={row['dist_to_ZL_A_z']:5.3f} | logBF(G9/Super)={row['log_BF_G9_over_SuperCipher']:+.3f}"
        )

    out = {
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "axis_names": ["C1_cross_line_bits", "C2_deep_lex_share", "C3_oov_gap_bpc", "C4_k_sig_99", "C4_line_shuf_loss"],
        "axis_stds": [round(float(x), 5) for x in stds],
        "profiles": profiles,
        "adjudication_table": comparison_table,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[exp17 DONE in {out['runtime_sec']}s] Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
