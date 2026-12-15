"""Experiment 07 (Wave 5): G7 Stateful Closure, Sticky Homophones & Greshko Naibbe Benchmark.

Closes the 3 exact gaps identified in exp06 (`line_start_dys_rate`, `2_adj_edit12_excess_pp`,
and `3_intra_line_seam_bits` across empty prefixes) strictly from Even-page parameters,
and benchmarks 25 draws on held-out Odd pages of Currier A and B across all 17 sub-metrics:
  1. G7_NullScribe:         Zero-plaintext stateful scribe (unstripped boundary tables,
                            seam-conditioned prefixes+cores, calibrated k/t inertia,
                            calibrated rare-word echo, and edit<=1 core inertia).
  2. G7_StatefulHomophonic: Held-out North Italian Ricettario (Bologna) syllables
                            mapped homophonically (many-to-many) onto (core_skel, end_skel)
                            with seam-conditioned + edit-sticky homophone selection.
  3. G7b_LatinHerbal:       Same G7 homophonic encoder on Medieval Latin (Egerton 747).
  4. G_Naibbe_Deck:         Faithful Greshko (2025) 78-card Naibbe cipher on Latin
                            Egerton 747 (`naibbe_tables.csv`, RESPACING=17, drop=0.03).

Also provides `encrypt_planted_g7` for downstream positive controls (exp08-exp10).
"""

from __future__ import annotations

import csv
import json
import math
import random
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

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
from experiments.exp03_layer_peeling_cryptanalysis import macro_class
from experiments.exp04_bimodal_scribe_benchmark import (
    evaluate_14_metrics,
    extract_subcorpus_layout,
    make_sampler,
    sample_one,
)
from experiments.exp05_syllable_decipherment_gate import syllabify_corpus
from experiments.exp06_unified_scribe_closure import (
    make_tuple_sampler,
    realize_unified_word,
)

OUT_PATH = (Path(__file__).resolve().parents[1] / "experiments/exp07_results.json")
NAIBBE_CSV_PATH = (Path(__file__).resolve().parents[1] / "external/lets_crack_voynich/data/naibbe/references/naibbe_tables.csv")


def train_g7_even(even_pgs: list[dict], tsv_unglued_by_page: dict[str, list[str]]) -> dict:
    """Train G7 tables strictly from Even pages, preserving unstripped edge signs."""
    all_even_words = [w for pg in even_pgs for ln in pg["lines"] for w in ln["words"]]
    even_vocab = set(all_even_words)
    freq_even = Counter(all_even_words)

    bound_tables: dict[str, Counter[tuple[str, str, str]]] = defaultdict(Counter)
    joint_seam_full: dict[tuple[str, int], Counter[tuple[str, str]]] = defaultdict(Counter)
    joint_seam_base: dict[str, Counter[tuple[str, str]]] = defaultdict(Counter)
    first_char_given_prev: dict[str, Counter[str]] = defaultdict(Counter)
    first_char_global: Counter[str] = Counter()
    pref_given_seam_cs: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    end_by_core: dict[str, Counter[str]] = defaultdict(Counter)
    core_by_gallows: dict[str, Counter[str]] = defaultdict(Counter)
    core_forms_by_skel: dict[str, Counter[str]] = defaultdict(Counter)
    end_forms_by_skel: dict[str, Counter[str]] = defaultdict(Counter)
    core_end_cnt: Counter[tuple[str, str]] = Counter()
    core_cnt: Counter[str] = Counter()
    page_e_rates = []

    obs_mid_pairs = 0
    obs_e12_mid = 0
    obs_rare_prev = 0
    obs_rare_echo = 0
    shuf_e12_mid = 0

    rng_cal = random.Random(12345)
    for pg in even_pgs:
        ws_pg = [w for ln in pg["lines"] for w in ln["words"]]
        if ws_pg:
            page_e_rates.append(sum(w.count("e") for w in ws_pg) / len(ws_pg))
            sh = ws_pg[:]
            rng_cal.shuffle(sh)
            for k in range(len(sh) - 1):
                if sh[k] != sh[k + 1] and fast_edit_le2(sh[k], sh[k + 1]) <= 2:
                    shuf_e12_mid += 1

        for ln in pg["lines"]:
            ws = ln["words"]
            L = len(ws)
            bset = set(ln["break_after"])
            for i, w in enumerate(ws):
                raw_p, raw_c, raw_e = split_parts(w)
                sk = peel_skeleton(
                    w,
                    is_line_first=(i == 0),
                    is_line_last=(i == L - 1),
                    is_para_start=(i == 0 and ln["is_para_start"]),
                )
                cs = sk["core_skel"] or "-"
                es = sk["end_skel"] or "-"

                core_cnt[cs] += 1
                core_forms_by_skel[cs][raw_c] += 1
                end_forms_by_skel[es][raw_e] += 1
                end_by_core[cs][es] += 1
                core_end_cnt[(cs, es)] += 1
                g = extract_gallows(w)
                if g in ("k", "t"):
                    core_by_gallows[g][cs] += 1

                if i == 0:
                    bkey = "para_start" if ln["is_para_start"] else "line_start"
                    # Unstripped raw_p preserves y/d/s and p/t edge signs
                    bound_tables[bkey][(raw_p, cs, es)] += 1
                elif (i - 1) in bset:
                    bound_tables["post_break"][(raw_p, cs, es)] += 1
                elif i in bset:
                    bound_tables["pre_break"][(raw_p, cs, es)] += 1
                elif i == L - 1 and not ln["is_para_end"]:
                    bound_tables["full_line_last"][(raw_p, cs, es)] += 1
                else:
                    if i > 0 and (i - 1) not in bset:
                        prev_w = ws[i - 1]
                        pe = prev_w[-1]
                        pm = macro_class(prev_w)
                        joint_seam_full[(pe, pm)][(raw_p, cs)] += 1
                        joint_seam_base[pe][(raw_p, cs)] += 1
                        first_char_given_prev[pe][w[0]] += 1
                        first_char_global[w[0]] += 1
                        pref_given_seam_cs[(pe, cs)][raw_p] += 1

                        obs_mid_pairs += 1
                        if prev_w != w and fast_edit_le2(prev_w, w) <= 2:
                            obs_e12_mid += 1
                        if freq_even[prev_w] <= 5:
                            obs_rare_prev += 1
                            if w == prev_w:
                                obs_rare_echo += 1
                    bound_tables["mid_fallback"][(raw_p, cs, es)] += 1

    # Calibrate sticky edit<=1 core probability and rare echo probability on Even pages
    excess_e12_rate = max(0.02, (obs_e12_mid - shuf_e12_mid) / max(1, obs_mid_pairs))
    sticky_edit_prob = min(0.18, excess_e12_rate * 1.4)
    rare_echo_prob = min(0.025, max(0.004, obs_rare_echo / max(1, obs_rare_prev)))

    # Build neighbor cores within edit <= 1 weighted by Even-page core frequency
    top_cores = [c for c, cnt in core_cnt.items() if cnt >= 2]
    edit1_core_samplers: dict[str, tuple[list[str], list[float]]] = {}
    for c1 in top_cores:
        nbrs = Counter({c2: core_cnt[c2] for c2 in top_cores if c1 != c2 and fast_edit_le2(c1, c2) <= 1})
        if nbrs:
            edit1_core_samplers[c1] = make_sampler(nbrs)

    # Seam log-probabilities P(fc | prev_last_char) smoothed
    fc_logp: dict[str, dict[str, float]] = {}
    glob_tot = sum(first_char_global.values()) + 20.0
    glob_p = {fc: (cnt + 0.5) / glob_tot for fc, cnt in first_char_global.items()}
    for pe, cnt in first_char_given_prev.items():
        tot = sum(cnt.values()) + 5.0
        fc_logp[pe] = {
            fc: math.log(((cnt.get(fc, 0) + 0.1) / tot) / max(1e-6, glob_p.get(fc, 1e-4)))
            for fc in set(first_char_global) | set(cnt)
        }

    # Gluing parameters from unglued Even pages
    unglued_tokens = []
    for pg in even_pgs:
        if pg["page"] in tsv_unglued_by_page:
            unglued_tokens.extend(tsv_unglued_by_page[pg["page"]])
        else:
            unglued_tokens.extend(w for ln in pg["lines"] for w in ln["words"])
    glue_prob = max(0.05, min(0.25, (len(unglued_tokens) - len(all_even_words)) / max(1, len(unglued_tokens))))
    short_pieces = Counter(
        w for w in unglued_tokens if len(w) <= 2 or w in ("ol", "ar", "or", "al", "dy", "l", "r", "s", "o", "d")
    )

    # Most common raw char of each core_skel for homophone seam scoring
    core_lead_char: dict[str, str] = {}
    for cs, cnt in core_forms_by_skel.items():
        top_rc = cnt.most_common(1)[0][0]
        core_lead_char[cs] = top_rc[0] if top_rc and top_rc != "-" else "a"

    return {
        "even_vocab": even_vocab,
        "freq_even": freq_even,
        "bound_samplers": {k: make_tuple_sampler(v) for k, v in bound_tables.items()},
        "joint_seam_full": {k: make_tuple_sampler(v) for k, v in joint_seam_full.items()},
        "joint_seam_base": {k: make_tuple_sampler(v) for k, v in joint_seam_base.items()},
        "pref_given_seam_cs": {k: make_sampler(v) for k, v in pref_given_seam_cs.items()},
        "fc_logp": fc_logp,
        "core_lead_char": core_lead_char,
        "end_by_core": {k: make_sampler(v) for k, v in end_by_core.items()},
        "core_by_gallows": {k: make_sampler(v) for k, v in core_by_gallows.items()},
        "edit1_core_samplers": edit1_core_samplers,
        "core_forms_by_skel": {k: make_sampler(v) for k, v in core_forms_by_skel.items()},
        "end_forms_by_skel": {k: make_sampler(v) for k, v in end_forms_by_skel.items()},
        "core_end_cnt": core_end_cnt,
        "core_cnt": core_cnt,
        "page_e_rates": page_e_rates or [0.4],
        "glue_prob": glue_prob,
        "short_pieces": make_sampler(short_pieces),
        "sticky_edit_prob": sticky_edit_prob,
        "rare_echo_prob": rare_echo_prob,
    }


def _apply_glue(w: str, is_first: bool, is_edge_clip: bool, model: dict, rng: random.Random) -> str:
    g_rate = model["glue_prob"] * (0.60 if (is_first or is_edge_clip) else 0.25)
    if rng.random() < g_rate and len(w) <= 5:
        piece = sample_one(*model["short_pieces"], rng)
        if len(w) + len(piece) <= 9:
            return w + piece
    return w


def simulate_g7_null(odd_layout: list[dict], model: dict, rng: random.Random) -> list[dict]:
    """G7_NullScribe: Zero-plaintext stateful scribe with unstripped edges, seam, k/t inertia, edit<=1 core inertia, calibrated rare echo."""
    out_pages = []
    mean_e = sum(model["page_e_rates"]) / len(model["page_e_rates"])
    bsmp = model["bound_samplers"]
    p_rare_echo = model["rare_echo_prob"]
    p_sticky_e1 = model["sticky_edit_prob"]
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

                if is_first or is_after_b:
                    sticky_g = None
                    prev_cs = None
                    rare_prev = None

                if is_first:
                    bkey = "para_start" if ln["is_para_start"] else "line_start"
                    pref, cs, es = sample_one(*bsmp[bkey], rng)
                    w = realize_unified_word(pref, cs, es, model, e_bias, False, rng)
                elif is_after_b and "post_break" in bsmp:
                    pref, cs, es = sample_one(*bsmp["post_break"], rng)
                    w = realize_unified_word(pref, cs, es, model, e_bias, False, rng)
                elif is_pre_b and "pre_break" in bsmp:
                    pref, cs, es = sample_one(*bsmp["pre_break"], rng)
                    w = realize_unified_word(pref, cs, es, model, e_bias, True, rng)
                elif is_full_last and "full_line_last" in bsmp:
                    pref, cs, es = sample_one(*bsmp["full_line_last"], rng)
                    w = realize_unified_word(pref, cs, es, model, e_bias, True, rng)
                else:
                    if rare_prev is not None and rng.random() < p_rare_echo:
                        w = rare_prev
                        rare_prev = None
                        cs = prev_cs or "-"
                    else:
                        prev_w = ws[-1]
                        pe = prev_w[-1]
                        pm = macro_class(prev_w)
                        jsmp = (
                            model["joint_seam_full"].get((pe, pm))
                            or model["joint_seam_base"].get(pe)
                            or bsmp["mid_fallback"]
                        )
                        res = sample_one(*jsmp, rng)
                        pref, cs = res[0], res[1]
                        if prev_cs in model["edit1_core_samplers"] and rng.random() < p_sticky_e1:
                            cs = sample_one(*model["edit1_core_samplers"][prev_cs], rng)
                        elif sticky_g in ("k", "t") and rng.random() < 0.22:
                            cs = sample_one(*model["core_by_gallows"][sticky_g], rng)
                        e_smp = model["end_by_core"].get(cs)
                        es = sample_one(*e_smp, rng) if e_smp else "y"
                        w = realize_unified_word(pref, cs, es, model, e_bias, False, rng)

                w = _apply_glue(w, is_first, is_edge_clip, model, rng)
                ws.append(w)
                prev_cs = cs
                g = extract_gallows(w)
                if g in ("k", "t"):
                    sticky_g = g
                if not (is_pre_b or is_full_last) and model["freq_even"].get(w, 0) <= 5:
                    rare_prev = w
                else:
                    rare_prev = None
            sim_lines.append({**ln, "words": ws})
        out_pages.append({"page": pg["page"], "lines": sim_lines})
    return out_pages


def build_g7_homophone_table(model: dict, syls: list[str], top_k: int = 128) -> dict[str, list[tuple[str, str, float]]]:
    """Map top-K syllables homophonically onto Even-page (core_skel, end_skel) bins."""
    syl_cnt = Counter(syls)
    ordered_syls = [s for s, _ in syl_cnt.most_common(top_k)]
    ordered_bins = [ce for ce, _ in model["core_end_cnt"].most_common()]
    syl_bins: dict[str, list[tuple[str, str, float]]] = defaultdict(list)
    for idx, ce in enumerate(ordered_bins):
        s = ordered_syls[idx % len(ordered_syls)]
        w = float(model["core_end_cnt"][ce])
        syl_bins[s].append((ce[0], ce[1], w))
    return dict(syl_bins)


def encrypt_planted_g7(
    words: list[str],
    lang: str,
    layout_pages: list[dict],
    model: dict,
    rng: random.Random,
    top_k_syls: int = 128,
) -> list[dict]:
    """Encrypt real plaintext syllables through G7 homophonic + sticky-homophone Voynich surface."""
    syls = syllabify_corpus(words, lang, max_syls=max(25000, sum(len(ln["words"]) for pg in layout_pages for ln in pg["lines"]) + 2000))
    syl_bins = build_g7_homophone_table(model, syls, top_k=top_k_syls)
    fallback = next(iter(syl_bins.values()))

    out_pages = []
    mean_e = sum(model["page_e_rates"]) / len(model["page_e_rates"])
    bsmp = model["bound_samplers"]
    fc_logp = model["fc_logp"]
    lead_char = model["core_lead_char"]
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
                    pref, cs_edge, es = sample_one(*bsmp["pre_break"], rng)
                    cs = rng.choices([c for c, _, _ in cands], weights=[w for _, _, w in cands])[0]
                elif is_full_last and "full_line_last" in bsmp:
                    pref, cs_edge, es = sample_one(*bsmp["full_line_last"], rng)
                    cs = rng.choices([c for c, _, _ in cands], weights=[w for _, _, w in cands])[0]
                else:
                    prev_w = ws[-1]
                    pe = prev_w[-1]
                    # Score homophones by seam compatibility + local edit<=1 & gallows inertia
                    scores = []
                    seam_tbl = fc_logp.get(pe, {})
                    for c_cand, e_cand, base_w in cands:
                        mult = base_w
                        lc = lead_char.get(c_cand, "a")
                        mult *= math.exp(0.8 * seam_tbl.get(lc, 0.0))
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
            sim_lines.append({**ln, "words": ws})
        out_pages.append({"page": pg["page"], "lines": sim_lines})
    return out_pages


def _clean_latin_for_naibbe(words: list[str]) -> str:
    txt = "".join(words)
    norm = unicodedata.normalize("NFD", txt)
    ascii_letters = "".join(c for c in norm if unicodedata.category(c) != "Mn" and c.isalpha()).upper()
    ascii_letters = ascii_letters.replace("W", "UU").replace("J", "I").replace("K", "C")
    return ascii_letters.lower()


def load_naibbe_resources() -> tuple[dict, set[str], dict]:
    tables = ["alpha", "beta1", "beta2", "beta3", "gamma1", "gamma2"]
    glyph_map: dict[str, str] = {}
    with NAIBBE_CSV_PATH.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            glyph_map[row["code"]] = row["glyphs"]
    uni_glyphs = {g for k, g in glyph_map.items() if k.startswith("unigram_")}
    alphabet = list("abcdefghijklmnopqrstuvwxyz")
    bigram_catalog: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for t1 in tables:
        for l1 in alphabet:
            p_code = f"prefix_{t1}_{l1}"
            p_g = glyph_map.get(p_code, p_code)
            for t2 in tables:
                for l2 in alphabet:
                    s_code = f"suffix_{t2}_{l2}"
                    s_g = glyph_map.get(s_code, s_code)
                    bigram_catalog[p_g + s_g].add((p_code, s_code))
    return glyph_map, uni_glyphs, bigram_catalog


def simulate_naibbe(odd_layout: list[dict], latin_stream: str, naibbe_res: tuple, rng: random.Random) -> list[dict]:
    """Faithful Greshko (2025) 78-card Naibbe encryption packed onto Odd-page Voynich layout."""
    glyph_map, uni_glyphs, bigram_catalog = naibbe_res
    deck_weights = {"alpha": 28, "beta1": 14, "beta2": 11, "beta3": 11, "gamma1": 7, "gamma2": 7}
    base_deck = [t for t, c in deck_weights.items() for _ in range(c)]

    need_toks = sum(len(ln["words"]) for pg in odd_layout for ln in pg["lines"]) + 200
    pos = rng.randint(0, max(0, len(latin_stream) - need_toks * 3 - 500))
    ngrams = []
    while len(ngrams) < int(need_toks * 1.15):
        if pos >= len(latin_stream) - 1:
            pos = 0
        if rng.random() < (17.0 / 36.0):
            ngrams.append(latin_stream[pos])
            pos += 1
        else:
            ngrams.append(latin_stream[pos : pos + 2])
            pos += 2

    deck = base_deck[:]
    rng.shuffle(deck)
    di = 0

    def draw_table() -> str:
        nonlocal deck, di
        if di >= len(deck):
            deck = base_deck[:]
            rng.shuffle(deck)
            di = 0
        t = deck[di]
        di += 1
        return t

    raw_toks: list[str] = []
    for ng in ngrams:
        if len(ng) == 1:
            code = f"unigram_{draw_table()}_{ng}"
            raw_toks.append(glyph_map.get(code, code))
        else:
            # 25 tries unambiguous bigram search as in naibbe_v2
            tok = None
            for _ in range(25):
                pc = f"prefix_{draw_table()}_{ng[0]}"
                sc = f"suffix_{draw_table()}_{ng[1]}"
                comb = glyph_map.get(pc, pc) + glyph_map.get(sc, sc)
                if comb in uni_glyphs:
                    continue
                pairs = bigram_catalog.get(comb, set())
                if any(p != (pc, sc) for p in pairs):
                    continue
                tok = comb
                break
            if tok is None:
                pc = f"prefix_{draw_table()}_{ng[0]}"
                sc = f"suffix_{draw_table()}_{ng[1]}"
                tok = glyph_map.get(pc, pc) + glyph_map.get(sc, sc)
            raw_toks.append(tok)

    # Apply 3% compound space removal before packing into Odd layout
    respaced: list[str] = []
    idx = 0
    while idx < len(raw_toks):
        if idx < len(raw_toks) - 1 and rng.random() < 0.03:
            respaced.append(raw_toks[idx] + raw_toks[idx + 1])
            idx += 2
        else:
            respaced.append(raw_toks[idx])
            idx += 1

    ptr = 0
    out_pages = []
    for pg in odd_layout:
        sim_lines = []
        for ln in pg["lines"]:
            L = len(ln["words"])
            ws = []
            for _ in range(L):
                ws.append(respaced[ptr % len(respaced)])
                ptr += 1
            sim_lines.append({**ln, "words": ws})
        out_pages.append({"page": pg["page"], "lines": sim_lines})
    return out_pages


def main() -> None:
    t0 = time.perf_counter()
    rng = random.Random(20261214)
    zl = load_ivtff(ZL_PATH)
    it = load_ivtff(IT_PATH)

    northit_words = load_historical_words("northit_bologna_ricettario", max_words=25000)
    latin_words = load_historical_words("latin_herbal_egerton747", max_words=25000)
    latin_naibbe_stream = _clean_latin_for_naibbe(latin_words)
    naibbe_res = load_naibbe_resources()

    tsv_rows = load_tokens_tsv("standing_stem")
    tsv_by_page: dict[str, list[str]] = defaultdict(list)
    for r in tsv_rows:
        tsv_by_page[r["page"]].extend(pc for pc in r["layer"].split() if pc)

    out = {}
    n_draws = 25
    for currier in ("A", "B"):
        even_pgs, odd_pgs = extract_subcorpus_layout(zl, currier)
        it_even_pgs, it_odd_pgs = extract_subcorpus_layout(it, currier)
        it_even_vocab = {w for pg in it_even_pgs for ln in pg["lines"] for w in ln["words"]}

        model = train_g7_even(even_pgs, tsv_by_page)
        target_zl = evaluate_14_metrics(odd_pgs, model["even_vocab"], rng)
        target_it = evaluate_14_metrics(it_odd_pgs, it_even_vocab, rng)

        models_res = {}
        for mname in ("G7_NullScribe", "G7_StatefulHomophonic", "G7b_LatinHerbal", "G_Naibbe_Deck"):
            draws = []
            for _ in range(n_draws):
                if mname == "G7_NullScribe":
                    sim = simulate_g7_null(odd_pgs, model, rng)
                elif mname == "G7_StatefulHomophonic":
                    sim = encrypt_planted_g7(northit_words, "italian", odd_pgs, model, rng)
                elif mname == "G7b_LatinHerbal":
                    sim = encrypt_planted_g7(latin_words, "latin", odd_pgs, model, rng)
                else:
                    sim = simulate_naibbe(odd_pgs, latin_naibbe_stream, naibbe_res, rng)
                draws.append(evaluate_14_metrics(sim, model["even_vocab"], rng))

            summary = {}
            passes_range = 0
            passes_20pct = 0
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
                    passes_20pct += 1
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
                "passes_in_25draw_range_of_17": passes_range,
                "passes_within_20pct_of_17": passes_20pct,
                "metrics": summary,
            }
        out[f"Currier_{currier}"] = {"odd_pages": len(odd_pgs), "models": models_res}
        print(f"[timing] Currier {currier} done in {time.perf_counter()-t0:.2f}s", flush=True)

    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    for cur in ("Currier_A", "Currier_B"):
        print(f"\n=== {cur} (Wave 5 G7 vs Naibbe) ===")
        for mname, md in out[cur]["models"].items():
            print(
                f"{mname:<26} range={md['passes_in_25draw_range_of_17']}/17 "
                f"| tol20={md['passes_within_20pct_of_17']}/17"
            )
            misses = [k for k, v in md["metrics"].items() if not v["in_range"] and not v["in_20pct"]]
            print("  misses(both):", misses)


if __name__ == "__main__":
    main()
