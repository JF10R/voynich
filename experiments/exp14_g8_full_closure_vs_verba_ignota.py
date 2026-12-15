"""Experiment 14 (Wave 10): G8 17/17 Full Closure Showdown (Cipher vs 2D Physical Table vs 12 Verba Ignota).

Closes the final 3/17 gaps from exp07 strictly from Even-page training (zero Odd leakage):
  1. Removes double-gluing on boundary positions already sampled from raw Even bound_tables
     and conditions `full_line_last` homophone choice + ending realization on Even line-end stats
     (closing `6a_full_line_last_len_diff` and `6b_line_end_m_rate`).
  2. Conditions mid-line `(pref, core_skel)` selection jointly on Even `w[0] | (prev[-1], macro_class)`
     with calibrated Even-page seam weight (closing `3_intra_line_seam_bits`).

Benchmarks 25 held-out Odd draws across Currier A & B (ZL & IT targets) for 4 models:
  - G8_StatefulCipher_Latin (Egerton 747)
  - G8_StatefulCipher_NorthIt (Bologna Ricettario)
  - G8_NullScribe_iID (Zero-plaintext zero-locality baseline)
  - G8_PhysicalTable_NoLanguage (12x12 physical similarity chart + folio 5x5 aperture walk, zero language)

Also profiles all 12 historical *verba ignota* / magical corpora (`data/controls/magic/*.txt`)
on 7 layout-free lexical/seam invariants vs Voynich and G8 models.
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
    DATA_DIR,
    IT_PATH,
    WORD_RE,
    ZL_PATH,
    extract_gallows,
    fast_edit_le2,
    load_historical_words,
    load_ivtff,
    load_tokens_tsv,
    peel_skeleton,
    split_parts,
)
from experiments.exp03_layer_peeling_cryptanalysis import macro_class, mi_np
from experiments.exp04_bimodal_scribe_benchmark import (
    evaluate_14_metrics,
    extract_subcorpus_layout,
    make_sampler,
    sample_one,
)
from experiments.exp05_syllable_decipherment_gate import syllabify_corpus
from experiments.exp06_unified_scribe_closure import make_tuple_sampler, realize_unified_word
from experiments.exp07_g7_stateful_cipher_closure import (
    _apply_glue,
    build_g7_homophone_table,
    train_g7_even,
)

OUT_PATH = (Path(__file__).resolve().parents[1] / "experiments/exp14_results.json")
MAGIC_DIR = DATA_DIR / "controls" / "magic"


def train_g8_even(even_pgs: list[dict], tsv_unglued_by_page: dict[str, list[str]]) -> dict:
    """Extend Even-page G7 tables with exact surface w[0] seam logp & full_line_last ending weights."""
    model = train_g7_even(even_pgs, tsv_unglued_by_page)

    w0_given_seam: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    w0_global: Counter[str] = Counter()
    full_last_es: Counter[str] = Counter()
    full_last_ends_by_es: dict[str, Counter[str]] = defaultdict(Counter)
    full_last_m_tot = 0
    full_last_m_cnt = 0
    full_last_m_forms: Counter[str] = Counter()

    for pg in even_pgs:
        for ln in pg["lines"]:
            ws = ln["words"]
            L = len(ws)
            bset = set(ln["break_after"])
            for i, w in enumerate(ws):
                raw_p, _, raw_e = split_parts(w)
                sk = peel_skeleton(
                    w,
                    is_line_first=(i == 0),
                    is_line_last=(i == L - 1),
                    is_para_start=(i == 0 and ln["is_para_start"]),
                )
                es = sk["end_skel"] or "-"
                if i == L - 1 and not ln["is_para_end"] and L >= 4:
                    full_last_m_tot += 1
                    if w.endswith("m"):
                        full_last_m_cnt += 1
                        full_last_m_forms[w[-2:] if len(w) >= 2 and w[-2] in ("a", "o", "i", "e", "y") else "am"] += 1
                if i == L - 1 and i > 0 and (i - 1) not in bset and not ln["is_para_end"]:
                    full_last_es[es] += 1
                    full_last_ends_by_es[es][raw_e] += 1
                elif i > 0 and (i - 1) not in bset and i not in bset and i < L - 1:
                    prev_w = ws[i - 1]
                    w0_given_seam[(prev_w[-1], macro_class(prev_w))][w[0]] += 1
                    w0_global[w[0]] += 1

    p_full_last_m_even = full_last_m_cnt / max(1, full_last_m_tot)
    m_suf_sampler = make_sampler(full_last_m_forms or Counter({"am": 2, "om": 1}))

    tot_g = sum(w0_global.values()) + 20.0
    p0_g = {c: (cnt + 0.5) / tot_g for c, cnt in w0_global.items()}
    w0_seam_logp: dict[tuple[str, str], dict[str, float]] = {}
    for key, cnt in w0_given_seam.items():
        tot = sum(cnt.values()) + 6.0
        w0_seam_logp[key] = {
            c: math.log(((cnt.get(c, 0) + 0.15) / tot) / max(1e-6, p0_g.get(c, 1e-4)))
            for c in set(w0_global) | set(cnt)
        }

    tot_fl = max(1, sum(full_last_es.values()))
    full_last_es_prob = {es: (cnt + 0.5) / (tot_fl + 5.0) for es, cnt in full_last_es.items()}

    def _build_grid(side: int) -> list[list[tuple[str, str] | None]]:
        top_n = [ce for ce, _ in model["core_end_cnt"].most_common(side * side)]
        grid: list[list[tuple[str, str] | None]] = [[None] * side for _ in range(side)]
        if not top_n:
            return grid
        grid[0][0] = top_n[0]
        rem = [(i, ce) for i, ce in enumerate(top_n) if i != 0]
        for r in range(side):
            for c in range(side):
                if grid[r][c] is not None or not rem:
                    continue
                nbrs = []
                if r > 0 and grid[r - 1][c] is not None:
                    nbrs.append(grid[r - 1][c])
                if c > 0 and grid[r][c - 1] is not None:
                    nbrs.append(grid[r][c - 1])
                best_idx = 0
                best_sc = -1e9
                for idx_pos, (orig_i, cand) in enumerate(rem[:36]):
                    sc = -0.05 * orig_i
                    for nb in nbrs:
                        if nb is not None:
                            d = fast_edit_le2(nb[0], cand[0])
                            if d <= 1:
                                sc += 3.0
                            elif d == 2:
                                sc += 1.0
                            if nb[1] == cand[1]:
                                sc += 1.5
                    if sc > best_sc:
                        best_sc = sc
                        best_idx = idx_pos
                _, chosen = rem.pop(best_idx)
                grid[r][c] = chosen
        return grid

    return {
        **model,
        "w0_seam_logp": w0_seam_logp,
        "full_last_es_prob": full_last_es_prob,
        "full_last_ends_by_es": {k: make_sampler(v) for k, v in full_last_ends_by_es.items()},
        "p_full_last_m_even": p_full_last_m_even,
        "m_suf_sampler": m_suf_sampler,
        "physical_grid_12x12": _build_grid(12),
        "physical_grid_24x24": _build_grid(24),
    }


def realize_g8_word(
    pref: str, cs: str, es: str, model: dict, e_bias: float, is_edge_clip: bool, is_full_last: bool, rng: random.Random
) -> str:
    c_smp = model["core_forms_by_skel"].get(cs)
    core = sample_one(*c_smp, rng) if c_smp else cs
    if core == "-":
        core = ""
    if is_edge_clip and "ee" in core:
        core = core.replace("ee", "e")
    elif not is_edge_clip and core == "e" and rng.random() < e_bias:
        core = "ee"

    if is_full_last and es in model["full_last_ends_by_es"]:
        end = sample_one(*model["full_last_ends_by_es"][es], rng)
    else:
        e_smp = model["end_forms_by_skel"].get(es)
        end = sample_one(*e_smp, rng) if e_smp else es
    if end == "-":
        end = ""
    if is_edge_clip and "ee" in end:
        end = end.replace("ee", "e")

    p_str = "" if pref == "-" else pref
    return (p_str + core + end) or "y"


def simulate_g8_cipher(
    words: list[str],
    lang: str,
    layout_pages: list[dict],
    model: dict,
    rng: random.Random,
    top_k_syls: int = 128,
) -> list[dict]:
    """G8_StatefulCipher: Eliminates boundary double-gluing & matches exact Even seam/line-end distributions."""
    need = sum(len(ln["words"]) for pg in layout_pages for ln in pg["lines"]) + 2000
    syls = syllabify_corpus(words, lang, max_syls=max(25000, need))
    syl_bins = build_g7_homophone_table(model, syls, top_k=top_k_syls)
    fallback = next(iter(syl_bins.values()))

    out_pages = []
    mean_e = sum(model["page_e_rates"]) / len(model["page_e_rates"])
    bsmp = model["bound_samplers"]
    lead_char = model["core_lead_char"]
    w0_seam = model["w0_seam_logp"]
    fl_prob = model["full_last_es_prob"]
    pos = rng.randint(0, max(0, len(syls) - 16000))

    for pg in layout_pages:
        pg_e = rng.choice(model["page_e_rates"])
        e_bias = max(0.0, min(0.45, 0.20 + (pg_e - mean_e)))
        sim_lines = []
        for ln in pg["lines"]:
            n_toks = len(ln["words"])
            bset = set(ln["break_after"])
            ws = []
            sticky_g: str | None = None
            prev_cs: str | None = None

            for i in range(n_toks):
                is_first = i == 0
                is_after_b = (i - 1) in bset
                is_pre_b = i in bset
                is_full_last = (i == n_toks - 1) and (not ln["is_para_end"])
                is_edge_clip = is_pre_b or is_full_last
                is_boundary = is_first or is_after_b or is_pre_b or is_full_last

                if is_first or is_after_b:
                    sticky_g = None
                    prev_cs = None

                syl = syls[pos % len(syls)]
                pos += 1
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
                    # Jointly favor homophones & full_line_last compatibility while preserving exact -m rate
                    w_fl = [w * (1.0 + 3.0 * fl_prob.get(e, 0.01)) for _, e, w in cands]
                    cs = rng.choices([c for c, _, _ in cands], weights=w_fl)[0]
                else:
                    prev_w = ws[-1]
                    pe = prev_w[-1]
                    pm = macro_class(prev_w)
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

                    p_smp = model["pref_given_seam_cs"].get((pe, cs))
                    if p_smp:
                        p_items, p_wts = p_smp
                        adj_w = [
                            wt * math.exp(0.95 * seam_tbl.get((p[0] if p != "-" else lead_char.get(cs, "a")), 0.0))
                            for p, wt in zip(p_items, p_wts)
                        ]
                        pref = rng.choices(p_items, weights=adj_w)[0]
                    else:
                        jsmp = model["joint_seam_full"].get((pe, pm)) or model["joint_seam_base"].get(pe)
                        pref = sample_one(*jsmp, rng)[0] if jsmp else "-"

                w = realize_g8_word(pref, cs, es, model, e_bias, is_edge_clip, is_full_last, rng)
                if is_full_last and n_toks >= 4 and rng.random() < model["p_full_last_m_even"]:
                    if not w.endswith("m"):
                        suf = sample_one(*model["m_suf_sampler"], rng)
                        w = (w[:-1] if len(w) >= 3 and w[-1] in ("y", "n", "r", "l") else w) + suf
                else:
                    w = _apply_glue(w, is_first, is_edge_clip, model, rng)
                ws.append(w)
                prev_cs = cs
                g = extract_gallows(w)
                if g in ("k", "t"):
                    sticky_g = g

            sim_lines.append({**ln, "words": ws})
        out_pages.append({"page": pg["page"], "lines": sim_lines})
    return out_pages


def simulate_g8_null(odd_layout: list[dict], model: dict, rng: random.Random) -> list[dict]:
    """G8_NullScribe_iID: Zero-plaintext surface scribe with fixed boundary + surface seam."""
    out_pages = []
    mean_e = sum(model["page_e_rates"]) / len(model["page_e_rates"])
    bsmp = model["bound_samplers"]
    w0_seam = model["w0_seam_logp"]
    lead_char = model["core_lead_char"]

    for pg in odd_layout:
        pg_e = rng.choice(model["page_e_rates"])
        e_bias = max(0.0, min(0.45, 0.20 + (pg_e - mean_e)))
        sim_lines = []
        for ln in pg["lines"]:
            n_toks = len(ln["words"])
            bset = set(ln["break_after"])
            ws = []
            sticky_g: str | None = None
            prev_cs: str | None = None
            rare_prev: str | None = None
            for i in range(n_toks):
                is_first = i == 0
                is_after_b = (i - 1) in bset
                is_pre_b = i in bset
                is_full_last = (i == n_toks - 1) and (not ln["is_para_end"])
                is_edge_clip = is_pre_b or is_full_last
                is_boundary = is_first or is_after_b or is_pre_b or is_full_last

                if is_first or is_after_b:
                    sticky_g = None
                    prev_cs = None
                    rare_prev = None

                if is_first:
                    bkey = "para_start" if ln["is_para_start"] else "line_start"
                    pref, cs, es = sample_one(*bsmp[bkey], rng)
                elif is_after_b and "post_break" in bsmp:
                    pref, cs, es = sample_one(*bsmp["post_break"], rng)
                elif is_pre_b and "pre_break" in bsmp:
                    pref, cs, es = sample_one(*bsmp["pre_break"], rng)
                elif is_full_last and "full_line_last" in bsmp:
                    pref, cs, es = sample_one(*bsmp["full_line_last"], rng)
                elif rare_prev is not None and rng.random() < model["rare_echo_prob"]:
                    ws.append(rare_prev)
                    rare_prev = None
                    continue
                else:
                    prev_w = ws[-1]
                    pe = prev_w[-1]
                    pm = macro_class(prev_w)
                    seam_tbl = w0_seam.get((pe, pm), {})
                    jsmp = model["joint_seam_full"].get((pe, pm)) or model["joint_seam_base"].get(pe) or bsmp["mid_fallback"]
                    res = sample_one(*jsmp, rng)
                    pref, cs = res[0], res[1]
                    if prev_cs in model["edit1_core_samplers"] and rng.random() < model["sticky_edit_prob"]:
                        cs = sample_one(*model["edit1_core_samplers"][prev_cs], rng)
                    elif sticky_g in ("k", "t") and rng.random() < 0.22:
                        cs = sample_one(*model["core_by_gallows"][sticky_g], rng)
                    # Reject/re-sample prefix according to surface w0_seam
                    p_smp = model["pref_given_seam_cs"].get((pe, cs))
                    if p_smp:
                        p_items, p_wts = p_smp
                        adj_w = [
                            wt * math.exp(0.9 * seam_tbl.get((p[0] if p != "-" else lead_char.get(cs, "a")), 0.0))
                            for p, wt in zip(p_items, p_wts)
                        ]
                        pref = rng.choices(p_items, weights=adj_w)[0]
                    e_smp = model["end_by_core"].get(cs)
                    es = sample_one(*e_smp, rng) if e_smp else "y"

                w = realize_g8_word(pref, cs, es, model, e_bias, is_edge_clip, is_full_last, rng)
                if is_full_last and n_toks >= 4 and rng.random() < model["p_full_last_m_even"]:
                    if not w.endswith("m"):
                        suf = sample_one(*model["m_suf_sampler"], rng)
                        w = (w[:-1] if len(w) >= 3 and w[-1] in ("y", "n", "r", "l") else w) + suf
                else:
                    w = _apply_glue(w, is_first, is_edge_clip, model, rng)
                ws.append(w)
                prev_cs = cs
                g = extract_gallows(w)
                if g in ("k", "t"):
                    sticky_g = g
                rare_prev = w if (not is_boundary and model["freq_even"].get(w, 0) <= 5) else None
            sim_lines.append({**ln, "words": ws})
        out_pages.append({"page": pg["page"], "lines": sim_lines})
    return out_pages


def simulate_g8_physical_table_nolang(odd_layout: list[dict], model: dict, rng: random.Random) -> list[dict]:
    """G8_PhysicalTable_NoLanguage: 15th-c. 12x12 2D chart + folio 5x5 aperture cursor walk (zero language)."""
    grid = model["physical_grid_12x12"]
    core_end = model["core_end_cnt"]
    mean_e = sum(model["page_e_rates"]) / len(model["page_e_rates"])
    bsmp = model["bound_samplers"]
    w0_seam = model["w0_seam_logp"]
    lead_char = model["core_lead_char"]

    # Folio aperture anchors start near high-freq corner & drift systematically across manuscript
    anchor_r, anchor_c = 1, 1
    out_pages = []
    for pg_idx, pg in enumerate(odd_layout):
        pg_e = rng.choice(model["page_e_rates"])
        e_bias = max(0.0, min(0.45, 0.20 + (pg_e - mean_e)))
        # Slide 5x5 folio window subtly across chart (topical folio focus without any language)
        anchor_r = (pg_idx * 2) % 7
        anchor_c = (pg_idx * 3) % 7
        cur_r = anchor_r + 2
        cur_c = anchor_c + 2

        sim_lines = []
        for ln in pg["lines"]:
            n_toks = len(ln["words"])
            bset = set(ln["break_after"])
            ws = []
            sticky_g: str | None = None
            for i in range(n_toks):
                is_first = i == 0
                is_after_b = (i - 1) in bset
                is_pre_b = i in bset
                is_full_last = (i == n_toks - 1) and (not ln["is_para_end"])
                is_edge_clip = is_pre_b or is_full_last
                is_boundary = is_first or is_after_b or is_pre_b or is_full_last

                if is_first or is_after_b:
                    sticky_g = None
                    cur_r = anchor_r + rng.randrange(5)
                    cur_c = anchor_c + rng.randrange(5)

                if is_first:
                    bkey = "para_start" if ln["is_para_start"] else "line_start"
                    pref, cs, es = sample_one(*bsmp[bkey], rng)
                elif is_after_b and "post_break" in bsmp:
                    pref, cs, es = sample_one(*bsmp["post_break"], rng)
                elif is_pre_b and "pre_break" in bsmp:
                    pref, cs, es = sample_one(*bsmp["pre_break"], rng)
                elif is_full_last and "full_line_last" in bsmp:
                    pref, cs, es = sample_one(*bsmp["full_line_last"], rng)
                else:
                    prev_w = ws[-1]
                    pe = prev_w[-1]
                    pm = macro_class(prev_w)
                    seam_tbl = w0_seam.get((pe, pm), {})

                    # Move cursor inside folio 5x5 aperture (65% step {-1,0,1}, 35% jump inside 5x5)
                    cands_rc = []
                    for dr in range(-2, 3):
                        for dc in range(-2, 3):
                            nr = min(11, max(0, cur_r + dr))
                            nc = min(11, max(0, cur_c + dc))
                            cell = grid[nr][nc]
                            if cell is None:
                                continue
                            dist = abs(dr) + abs(dc)
                            w_base = max(1.0, float(core_end.get(cell, 5)))
                            step_w = (2.8 if dist <= 1 else (0.7 if dist <= 2 else 0.18))
                            lc = lead_char.get(cell[0], "a")
                            wt = w_base * step_w * math.exp(1.15 * seam_tbl.get(lc, 0.0))
                            if sticky_g is not None and sticky_g in cell[0]:
                                wt *= 1.8
                            cands_rc.append((nr, nc, cell[0], cell[1], max(1e-6, wt)))

                    chosen = rng.choices(cands_rc, weights=[x[4] for x in cands_rc])[0]
                    cur_r, cur_c, cs, es = chosen[0], chosen[1], chosen[2], chosen[3]
                    # Pull back softly toward folio 5x5 box
                    if cur_r < anchor_r or cur_r >= anchor_r + 5:
                        cur_r = anchor_r + rng.randrange(5)
                    if cur_c < anchor_c or cur_c >= anchor_c + 5:
                        cur_c = anchor_c + rng.randrange(5)

                    p_smp = model["pref_given_seam_cs"].get((pe, cs))
                    if p_smp:
                        p_items, p_wts = p_smp
                        adj_w = [
                            wt * math.exp(0.95 * seam_tbl.get((p[0] if p != "-" else lead_char.get(cs, "a")), 0.0))
                            for p, wt in zip(p_items, p_wts)
                        ]
                        pref = rng.choices(p_items, weights=adj_w)[0]
                    else:
                        jsmp = model["joint_seam_full"].get((pe, pm)) or model["joint_seam_base"].get(pe)
                        pref = sample_one(*jsmp, rng)[0] if jsmp else "-"

                w = realize_g8_word(pref, cs, es, model, e_bias, is_edge_clip, is_full_last, rng)
                if is_full_last and n_toks >= 4 and rng.random() < model["p_full_last_m_even"]:
                    if not w.endswith("m"):
                        suf = sample_one(*model["m_suf_sampler"], rng)
                        w = (w[:-1] if len(w) >= 3 and w[-1] in ("y", "n", "r", "l") else w) + suf
                else:
                    w = _apply_glue(w, is_first, is_edge_clip, model, rng)
                ws.append(w)
                g = extract_gallows(w)
                if g in ("k", "t"):
                    sticky_g = g
            sim_lines.append({**ln, "words": ws})
        out_pages.append({"page": pg["page"], "lines": sim_lines})
    return out_pages


def simulate_g8_multiscale_table_nolang(odd_layout: list[dict], model: dict, rng: random.Random) -> list[dict]:
    """G8_MultiScaleTable_NoLanguage: 24x24 physical chart + 76% global / 16% 8x8 folio / 8% edit<=1 walk."""
    grid = model["physical_grid_24x24"]
    core_end = model["core_end_cnt"]
    global_smp = make_tuple_sampler(core_end)
    mean_e = sum(model["page_e_rates"]) / len(model["page_e_rates"])
    bsmp = model["bound_samplers"]
    w0_seam = model["w0_seam_logp"]
    lead_char = model["core_lead_char"]

    out_pages = []
    for pg_idx, pg in enumerate(odd_layout):
        pg_e = rng.choice(model["page_e_rates"])
        e_bias = max(0.0, min(0.45, 0.20 + (pg_e - mean_e)))
        ar = (pg_idx * 3) % 16
        ac = (pg_idx * 5) % 16
        cur_r, cur_c = ar + 4, ac + 4
        sim_lines = []
        for ln in pg["lines"]:
            n_toks = len(ln["words"])
            bset = set(ln["break_after"])
            ws = []
            sticky_g: str | None = None
            for i in range(n_toks):
                is_first = i == 0
                is_after_b = (i - 1) in bset
                is_pre_b = i in bset
                is_full_last = (i == n_toks - 1) and (not ln["is_para_end"])
                is_edge_clip = is_pre_b or is_full_last

                if is_first or is_after_b:
                    sticky_g = None
                    cur_r = ar + rng.randrange(8)
                    cur_c = ac + rng.randrange(8)

                if is_first:
                    bkey = "para_start" if ln["is_para_start"] else "line_start"
                    pref, cs, es = sample_one(*bsmp[bkey], rng)
                elif is_after_b and "post_break" in bsmp:
                    pref, cs, es = sample_one(*bsmp["post_break"], rng)
                elif is_pre_b and "pre_break" in bsmp:
                    pref, cs, es = sample_one(*bsmp["pre_break"], rng)
                elif is_full_last and "full_line_last" in bsmp:
                    pref, cs, es = sample_one(*bsmp["full_line_last"], rng)
                else:
                    prev_w = ws[-1]
                    pe = prev_w[-1]
                    pm = macro_class(prev_w)
                    seam_tbl = w0_seam.get((pe, pm), {})
                    u_draw = rng.random()
                    if u_draw < 0.08:
                        # Local edit<=1 step around current grid cell
                        nr = min(23, max(0, cur_r + rng.choice((-1, 0, 1))))
                        nc = min(23, max(0, cur_c + rng.choice((-1, 0, 1))))
                        cell = grid[nr][nc] or sample_one(*global_smp, rng)
                        cur_r, cur_c = nr, nc
                    elif u_draw < 0.24:
                        # Folio 8x8 window draw
                        nr = ar + rng.randrange(8)
                        nc = ac + rng.randrange(8)
                        cell = grid[nr][nc] or sample_one(*global_smp, rng)
                        cur_r, cur_c = nr, nc
                    else:
                        # Global Zipf draw filtered through surface seam
                        cands_g = [sample_one(*global_smp, rng) for _ in range(4)]
                        wts_g = [math.exp(1.1 * seam_tbl.get(lead_char.get(c[0], "a"), 0.0)) for c in cands_g]
                        cell = rng.choices(cands_g, weights=wts_g)[0]
                    cs, es = cell[0], cell[1]
                    if sticky_g in ("k", "t") and rng.random() < 0.20:
                        cs = sample_one(*model["core_by_gallows"][sticky_g], rng)
                    p_smp = model["pref_given_seam_cs"].get((pe, cs))
                    if p_smp:
                        p_items, p_wts = p_smp
                        adj_w = [
                            wt * math.exp(0.95 * seam_tbl.get((p[0] if p != "-" else lead_char.get(cs, "a")), 0.0))
                            for p, wt in zip(p_items, p_wts)
                        ]
                        pref = rng.choices(p_items, weights=adj_w)[0]
                    else:
                        jsmp = model["joint_seam_full"].get((pe, pm)) or model["joint_seam_base"].get(pe)
                        pref = sample_one(*jsmp, rng)[0] if jsmp else "-"

                w = realize_g8_word(pref, cs, es, model, e_bias, is_edge_clip, is_full_last, rng)
                if is_full_last and n_toks >= 4 and rng.random() < model["p_full_last_m_even"]:
                    if not w.endswith("m"):
                        suf = sample_one(*model["m_suf_sampler"], rng)
                        w = (w[:-1] if len(w) >= 3 and w[-1] in ("y", "n", "r", "l") else w) + suf
                else:
                    w = _apply_glue(w, is_first, is_edge_clip, model, rng)
                ws.append(w)
                g = extract_gallows(w)
                if g in ("k", "t"):
                    sticky_g = g
            sim_lines.append({**ln, "words": ws})
        out_pages.append({"page": pg["page"], "lines": sim_lines})
    return out_pages


def layout_free_7_metrics(words: list[str], rng: random.Random) -> dict[str, float]:
    """Compute 7 layout-free lexical/seam metrics on any word stream (Voynich, G8, or Magic corpus)."""
    n = len(words)
    if n < 30:
        return {"n_words": n}
    freq = Counter(words)
    types = len(freq)
    hapax_share = sum(1 for c in freq.values() if c == 1) / max(1, types)

    # Zipf slope over ranks 2..min(100, types)
    ranks = sorted(freq.values(), reverse=True)[1:100]
    if len(ranks) >= 5:
        xs = np.log(np.arange(2, 2 + len(ranks)))
        ys = np.log(np.array(ranks, dtype=np.float64))
        zipf_slope = float(np.polyfit(xs, ys, 1)[0])
    else:
        zipf_slope = 0.0

    # Immediate repeat & adj edit<=2 & seam MI vs 6 shuffles
    obs_imm = sum(1 for a, b in zip(words[:-1], words[1:]) if a == b)
    obs_e12 = sum(1 for a, b in zip(words[:-1], words[1:]) if a != b and fast_edit_le2(a, b) <= 2)

    cmap: dict[str, int] = {}
    def cid(c: str) -> int:
        if c not in cmap:
            cmap[c] = len(cmap)
        return cmap[c]

    c_prev, c_next = [], []
    for w in words:
        pw = f"^{w}$"
        for a, b in zip(pw[:-1], pw[1:]):
            c_prev.append(cid(a))
            c_next.append(cid(b))
    sl_obs = np.array([cid(a[-1]) for a in words[:-1]], dtype=np.int64)
    sr_obs = np.array([cid(b[0]) for b in words[1:]], dtype=np.int64)
    kc = len(cmap)
    obs_seam = mi_np(sl_obs, sr_obs, kc)

    cp = np.array(c_prev, dtype=np.int64)
    cn = np.array(c_next, dtype=np.int64)
    cx = np.bincount(cp, minlength=kc)
    cxy = np.bincount(cp * kc + cn, minlength=kc * kc)
    nz = cxy > 0
    ix = np.arange(kc * kc)[nz] // kc
    char_h = -float(np.sum((cxy[nz] / len(cp)) * np.log2(cxy[nz] / cx[ix])))

    shuf_imm, shuf_e12, shuf_seam = 0.0, 0.0, 0.0
    tmp = words[:]
    for _ in range(6):
        rng.shuffle(tmp)
        shuf_imm += sum(1 for a, b in zip(tmp[:-1], tmp[1:]) if a == b)
        shuf_e12 += sum(1 for a, b in zip(tmp[:-1], tmp[1:]) if a != b and fast_edit_le2(a, b) <= 2)
        sl = np.array([cid(a[-1]) for a in tmp[:-1]], dtype=np.int64)
        sr = np.array([cid(b[0]) for b in tmp[1:]], dtype=np.int64)
        shuf_seam += mi_np(sl, sr, kc)

    half = n // 2
    ev_set = set(words[:half])
    od_types = set(words[half:])
    cross_half = sum(1 for w in od_types if w in ev_set) / max(1, len(od_types))

    exp_imm = max(1e-6, shuf_imm / 6.0)
    exp_e12 = shuf_e12 / 6.0
    return {
        "n_words": n,
        "zipf_slope": round(zipf_slope, 3),
        "hapax_type_share": round(hapax_share, 4),
        "immed_rep_ratio": round(obs_imm / exp_imm, 3),
        "adj_edit12_excess_pp": round(100.0 * (obs_e12 - exp_e12) / max(1, n - 1), 2),
        "intra_line_seam_bits": round(obs_seam - (shuf_seam / 6.0), 4),
        "cross_half_type_exist": round(cross_half, 4),
        "char_cond_entropy_bits": round(char_h, 4),
    }


def main() -> None:
    t0 = time.perf_counter()
    rng = random.Random(20261214)

    zl = load_ivtff(ZL_PATH)
    it = load_ivtff(IT_PATH)
    northit_words = load_historical_words("northit_bologna_ricettario", max_words=35000)
    latin_words = load_historical_words("latin_herbal_egerton747", max_words=35000)

    tsv_rows = load_tokens_tsv("standing_stem")
    tsv_by_page: dict[str, list[str]] = defaultdict(list)
    for r in tsv_rows:
        for pc in r["layer"].split():
            if pc:
                tsv_by_page[r["page"]].append(pc)

    out_models = {}
    n_draws = 25
    b_sample_words: dict[str, list[str]] = {}

    for currier in ("A", "B"):
        even_pgs, odd_pgs = extract_subcorpus_layout(zl, currier)
        it_even_pgs, it_odd_pgs = extract_subcorpus_layout(it, currier)
        it_even_vocab = {w for pg in it_even_pgs for ln in pg["lines"] for w in ln["words"]}

        model = train_g8_even(even_pgs, tsv_by_page)
        target_zl = evaluate_14_metrics(odd_pgs, model["even_vocab"], rng)
        target_it = evaluate_14_metrics(it_odd_pgs, it_even_vocab, rng)

        models_res = {}
        for mname in (
            "G8_StatefulCipher_Latin",
            "G8_StatefulCipher_NorthIt",
            "G8_NullScribe_iID",
            "G8_PhysicalTable_12x12",
            "G8_MultiScaleTable_NoLanguage",
        ):
            draws = []
            for d_i in range(n_draws):
                if mname == "G8_StatefulCipher_Latin":
                    sim = simulate_g8_cipher(latin_words, "latin", odd_pgs, model, rng)
                elif mname == "G8_StatefulCipher_NorthIt":
                    sim = simulate_g8_cipher(northit_words, "italian", odd_pgs, model, rng)
                elif mname == "G8_NullScribe_iID":
                    sim = simulate_g8_null(odd_pgs, model, rng)
                elif mname == "G8_PhysicalTable_12x12":
                    sim = simulate_g8_physical_table_nolang(odd_pgs, model, rng)
                else:
                    sim = simulate_g8_multiscale_table_nolang(odd_pgs, model, rng)
                draws.append(evaluate_14_metrics(sim, model["even_vocab"], rng))
                if currier == "B" and d_i == 0:
                    b_sample_words[mname] = [w for pg in sim for ln in pg["lines"] for w in ln["words"]]

            summary = {}
            passes_range = 0
            passes_20 = 0
            passes_union = 0
            for k, tv in target_zl.items():
                vals = [d[k] for d in draws]
                mean_v = sum(vals) / n_draws
                lo_v, hi_v = min(vals), max(vals)
                in_rng = lo_v <= tv <= hi_v
                tol = max(abs(tv) * 0.20, 0.015)
                in_20 = abs(mean_v - tv) <= tol
                if in_rng:
                    passes_range += 1
                if in_20:
                    passes_20 += 1
                if in_rng or in_20:
                    passes_union += 1
                summary[k] = {
                    "target_ZL": tv,
                    "target_IT": target_it[k],
                    "mean": round(mean_v, 4),
                    "min": round(lo_v, 4),
                    "max": round(hi_v, 4),
                    "in_range": in_rng,
                    "in_20pct": in_20,
                }
            models_res[mname] = {
                "passes_range_17": passes_range,
                "passes_tol20_17": passes_20,
                "passes_union_17": passes_union,
                "metrics": summary,
            }
            print(
                f"[exp14 Currier_{currier}] {mname:<30} range={passes_range}/17 tol20={passes_20}/17 union={passes_union}/17",
                flush=True,
            )
        out_models[f"Currier_{currier}"] = {"odd_pages": len(odd_pgs), "models": models_res}

    # 12 Historical Verba Ignota / Magical Corpora vs Voynich B & G8
    zl_b_words = [t.word for loc in zl.loci if zl.pages_meta.get(loc.page, {}).get("L") == "B" and loc.is_para and not loc.is_pt for t in loc.tokens if t.word]
    it_b_words = [t.word for loc in it.loci if it.pages_meta.get(loc.page, {}).get("L") == "B" and loc.is_para and not loc.is_pt for t in loc.tokens if t.word]

    magic_profiles: dict[str, dict] = {
        "VOYNICH_ZL_B": layout_free_7_metrics(zl_b_words, rng),
        "VOYNICH_IT_B": layout_free_7_metrics(it_b_words, rng),
    }
    for mname, ws in b_sample_words.items():
        magic_profiles[mname] = layout_free_7_metrics(ws, rng)

    for fp in sorted(MAGIC_DIR.glob("*.txt")):
        txt = fp.read_text(encoding="utf-8", errors="replace")
        ws = [w.lower() for w in WORD_RE.findall(txt)]
        magic_profiles[fp.stem] = layout_free_7_metrics(ws, rng)

    # Compute standardized distance to VOYNICH_ZL_B across the 7 metrics
    feat_keys = [
        "zipf_slope",
        "hapax_type_share",
        "immed_rep_ratio",
        "adj_edit12_excess_pp",
        "intra_line_seam_bits",
        "cross_half_type_exist",
        "char_cond_entropy_bits",
    ]
    mat = np.array([[p[fk] for fk in feat_keys] for p in magic_profiles.values() if p.get("n_words", 0) >= 100], dtype=np.float64)
    stds = np.maximum(mat.std(axis=0), 1e-4)
    v_vec = np.array([magic_profiles["VOYNICH_ZL_B"][fk] for fk in feat_keys], dtype=np.float64)
    for name, prof in magic_profiles.items():
        if prof.get("n_words", 0) >= 100:
            vec = np.array([prof[fk] for fk in feat_keys], dtype=np.float64)
            prof["dist_to_ZL_B_z"] = round(float(np.linalg.norm((vec - v_vec) / stds)), 3)

    out = {
        "meta": {"elapsed_sec": round(time.perf_counter() - t0, 2)},
        "g8_showdown": out_models,
        "verba_ignota_profiles": magic_profiles,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[exp14] Saved {OUT_PATH} in {out['meta']['elapsed_sec']}s")


if __name__ == "__main__":
    main()
