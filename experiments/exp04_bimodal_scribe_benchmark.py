"""Experiment 04 (Wave 3): Constructive 14-Metric Monte Carlo Showdown (G1 vs G2 vs G3 vs G4).

Compares 4 constructive hypotheses on strict held-out Odd Pages of Currier A and B
(30 Monte Carlo draws each, calibrated strictly on Even Pages):
  G1_CopyMutate:         Copy-mutate archetype (Schwartz / Bouchard v6: 200-word seed,
                         page self-copying + 2-char completion, no variant re-copying).
  G2_Combinatorial_Glue: Zero word copying. Peaked (Prefix, Core, Ending) paradigm
                         from unglued Even stems + page e/i drift + intra-line k/t
                         inertia + boundary e-drop/-m/-ly/-ry + 13-21% space-gluing.
  G3_VerboseLatin:       Real held-out Latin plaintext (latin_caesar.txt) homophonically
                         mapped onto Even-page (Core, Ending) bins + exact G2 surface.
  G4_Cycle2_CacheEcho:   G2 + Cycle-2 2-slot alternating connector/rare-stem cache
                         (producing R1 rare-word echo & lag-2 alternation).
"""

from __future__ import annotations

import json
import math
import random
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
    Corpus,
    extract_gallows,
    fast_edit_le2,
    is_clean_eva,
    load_control_words,
    load_ivtff,
    load_tokens_tsv,
    peel_skeleton,
    split_parts,
)
from experiments.exp03_layer_peeling_cryptanalysis import first_char_group, last_char_group, mi_np

OUT_PATH = (Path(__file__).resolve().parents[1] / "experiments/exp04_results.json")


def extract_subcorpus_layout(corpus: Corpus, lang_filter: str) -> tuple[list[dict], list[dict]]:
    """Split pages of Currier A or B into Even (train) and Odd (held-out layout) pages."""
    pages_map: dict[str, list[dict]] = defaultdict(list)
    order: list[str] = []
    for loc in corpus.loci:
        if not loc.is_para:
            continue
        meta = corpus.pages_meta.get(loc.page, {})
        if meta.get("L") != lang_filter:
            continue
        toks = [t for t in loc.tokens if is_clean_eva(t.word)]
        if not toks:
            continue
        if loc.page not in pages_map:
            order.append(loc.page)
        break_after = {i for i, t in enumerate(toks) if t.before_break}
        pages_map[loc.page].append(
            {
                "words": [t.word for t in toks],
                "is_para_start": loc.is_para_start,
                "is_para_end": loc.is_para_end,
                "break_after": sorted(break_after),
                "hand": meta.get("H", "1"),
            }
        )
    even_pgs = [{"page": p, "lines": pages_map[p]} for idx, p in enumerate(order) if idx % 2 == 0]
    odd_pgs = [{"page": p, "lines": pages_map[p]} for idx, p in enumerate(order) if idx % 2 == 1]
    return even_pgs, odd_pgs


def make_sampler(counter: Counter[str]):
    items = list(counter.keys())
    weights = [counter[k] for k in items]
    tot = sum(weights)
    cum = []
    acc = 0
    for w in weights:
        acc += w
        cum.append(acc / tot)
    return items, cum


def sample_one(items: list, cum: list[float], rng: random.Random):
    import bisect

    return items[bisect.bisect_left(cum, rng.random())]


def train_even_models(even_pgs: list[dict], tsv_unglued_by_page: dict[str, list[str]]) -> dict:
    """Learn all calibration tables strictly from Even pages."""
    all_even_words = [w for pg in even_pgs for ln in pg["lines"] for w in ln["words"]]
    even_vocab = set(all_even_words)
    freq_even = Counter(all_even_words)

    # G1 tables: top-200 seed + 2-char suffix Markov
    seed200 = [w for w, _ in freq_even.most_common(200)]
    char2_trans: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for w in all_even_words:
        pw = f"^^{w}$"
        for i in range(len(pw) - 2):
            char2_trans[(pw[i], pw[i + 1])][pw[i + 2]] += 1
    char2_samplers = {ctx: make_sampler(cnt) for ctx, cnt in char2_trans.items()}

    # Line start / end markers for G1
    start_chars = Counter(ln["words"][0][0] for pg in even_pgs for ln in pg["lines"] if ln["words"][0][0] in "yds")
    pstart_chars = Counter(ln["words"][0][0] for pg in even_pgs for ln in pg["lines"] if ln["is_para_start"] and ln["words"][0][0] in "pt")
    line_start_rate = sum(1 for pg in even_pgs for ln in pg["lines"] if ln["words"][0][0] in "yds") / max(
        1, sum(len(pg["lines"]) for pg in even_pgs)
    )
    end_m_rate = sum(1 for pg in even_pgs for ln in pg["lines"] if not ln["is_para_end"] and ln["words"][-1].endswith("m")) / max(
        1, sum(1 for pg in even_pgs for ln in pg["lines"] if not ln["is_para_end"])
    )

    # G2/G3/G4 tables from unglued standing_stem pieces (fallback to raw words if page missing)
    unglued_tokens = []
    for pg in even_pgs:
        if pg["page"] in tsv_unglued_by_page:
            unglued_tokens.extend(tsv_unglued_by_page[pg["page"]])
        else:
            unglued_tokens.extend(w for ln in pg["lines"] for w in ln["words"])

    # Compute gluing rate and short-piece pool from Even pages
    raw_even_count = len(all_even_words)
    unglued_count = len(unglued_tokens)
    glue_prob = max(0.05, min(0.26, (unglued_count - raw_even_count) / max(1, unglued_count)))
    short_pieces = Counter(w for w in unglued_tokens if len(w) <= 2 or w in ("ol", "ar", "or", "al", "dy", "l", "r", "s", "o", "d"))

    # Peaked (core_skel, end_skel) and full (core, ending) paradigm
    core_end_cnt: Counter[tuple[str, str]] = Counter()
    core_cnt: Counter[str] = Counter()
    end_by_core: dict[str, Counter[str]] = defaultdict(Counter)
    core_by_gallows: dict[str, Counter[str]] = defaultdict(Counter)  # 'k', 't', 'other'

    # e-multiplicity and i-multiplicity page distribution
    page_e_rates = []
    page_i_rates = []
    for pg in even_pgs:
        ws = [w for ln in pg["lines"] for w in ln["words"]]
        if ws:
            page_e_rates.append(sum(w.count("e") for w in ws) / len(ws))
            page_i_rates.append(sum(w.count("i") for w in ws) / len(ws))

    # Realize concrete core strings by skeleton
    core_forms_by_skel: dict[str, Counter[str]] = defaultdict(Counter)
    end_forms_by_skel: dict[str, Counter[str]] = defaultdict(Counter)

    for w in unglued_tokens:
        pref, core, end = split_parts(w)
        sk = peel_skeleton(w)
        cs = sk["core_skel"] or "-"
        es = sk["end_skel"] or "-"
        core_cnt[cs] += 1
        end_by_core[cs][es] += 1
        core_end_cnt[(cs, es)] += 1
        core_forms_by_skel[cs][core] += 1
        end_forms_by_skel[es][end] += 1
        g = extract_gallows(w)
        gk = g if g in ("k", "t") else "other"
        core_by_gallows[gk][cs] += 1

    # Boundary-specific (end_skel) at full_line_last and pre_break
    edge_end_cnt: Counter[str] = Counter()
    mid_end_cnt: Counter[str] = Counter()
    pref_given_prev_end: dict[str, Counter[str]] = defaultdict(Counter)
    line_start_pref: Counter[str] = Counter()
    post_break_pref: Counter[str] = Counter()

    for pg in even_pgs:
        for ln in pg["lines"]:
            ws = ln["words"]
            bset = set(ln["break_after"])
            for i, w in enumerate(ws):
                p, _, e = split_parts(w)
                if i == 0:
                    line_start_pref[p] += 1
                elif (i - 1) in bset:
                    post_break_pref[p] += 1
                else:
                    prev_e = ws[i - 1][-1]
                    pref_given_prev_end[prev_e][p] += 1

                if i in bset or (i == len(ws) - 1 and not ln["is_para_end"]):
                    edge_end_cnt[e] += 1
                elif 0 < i < len(ws) - 1:
                    mid_end_cnt[e] += 1

    # Rare vs frequent cores for G4 2-slot cache
    rare_cores = Counter({cs: c for cs, c in core_cnt.items() if 2 <= c <= 20})
    if not rare_cores:
        rare_cores = core_cnt

    # Class transition for macro4 (0=Gallows, 1=Bench, 2=Bare, 3=Other)
    # Build empirical prefix/core class markov for G2/G4
    return {
        "even_vocab": even_vocab,
        "seed200": seed200,
        "char2_samplers": char2_samplers,
        "start_chars": make_sampler(start_chars or Counter({"y": 1})),
        "pstart_chars": make_sampler(pstart_chars or Counter({"p": 1})),
        "line_start_rate": line_start_rate,
        "end_m_rate": end_m_rate,
        "glue_prob": glue_prob,
        "short_pieces": make_sampler(short_pieces),
        "core_sampler": make_sampler(core_cnt),
        "rare_core_sampler": make_sampler(rare_cores),
        "core_by_gallows": {k: make_sampler(v) for k, v in core_by_gallows.items()},
        "end_by_core": {k: make_sampler(v) for k, v in end_by_core.items()},
        "core_forms_by_skel": {k: make_sampler(v) for k, v in core_forms_by_skel.items()},
        "end_forms_by_skel": {k: make_sampler(v) for k, v in end_forms_by_skel.items()},
        "edge_end_sampler": make_sampler(edge_end_cnt or Counter({"am": 1, "y": 1})),
        "pref_given_prev_end": {k: make_sampler(v) for k, v in pref_given_prev_end.items()},
        "line_start_pref": make_sampler(line_start_pref),
        "post_break_pref": make_sampler(post_break_pref or line_start_pref),
        "page_e_rates": page_e_rates or [0.4],
        "page_i_rates": page_i_rates or [0.2],
        "core_end_cnt": core_end_cnt,
    }


def complete_g1_word(base: str, char2_samplers: dict, rng: random.Random) -> str:
    """Mutate suffix of base word via 2-char Markov habit (Bouchard v6)."""
    if len(base) <= 2:
        cut = 1
    else:
        cut = rng.randint(1, len(base) - 1)
    prefix = base[:cut]
    pw = f"^^{prefix}"
    out = list(prefix)
    for _ in range(9):
        ctx = (pw[-2], pw[-1])
        smp = char2_samplers.get(ctx)
        if not smp:
            break
        nxt = sample_one(smp[0], smp[1], rng)
        if nxt == "$":
            break
        out.append(nxt)
        pw += nxt
    return "".join(out) or base


def simulate_g1(odd_layout: list[dict], model: dict, rng: random.Random) -> list[dict]:
    """G1: Copy-Mutate (Bouchard v6: page copy pool without re-copying variants)."""
    out_pages = []
    seed200 = model["seed200"]
    for pg in odd_layout:
        copy_pool = list(rng.sample(seed200, min(60, len(seed200))))
        sim_lines = []
        for ln in pg["lines"]:
            n_toks = len(ln["words"])
            bset = set(ln["break_after"])
            ws = []
            for i in range(n_toks):
                is_first = i == 0
                is_after_b = (i - 1) in bset
                if i > 0 and not is_after_b and ws and rng.random() < 0.04:
                    w = ws[-1]  # occasional copy run
                    is_variant = False
                elif rng.random() < 0.46:
                    w = rng.choice(copy_pool)
                    is_variant = False
                else:
                    base = rng.choice(copy_pool)
                    w = complete_g1_word(base, model["char2_samplers"], rng)
                    is_variant = True

                # Seam y -> qo
                if i > 0 and not is_after_b and ws[-1].endswith("y") and w.startswith("o") and rng.random() < 0.65:
                    w = "q" + w
                # Line start / para start
                if is_first:
                    if ln["is_para_start"] and rng.random() < 0.45:
                        w = sample_one(*model["pstart_chars"], rng) + w
                    elif rng.random() < model["line_start_rate"]:
                        w = sample_one(*model["start_chars"], rng) + w
                if i == n_toks - 1 and not ln["is_para_end"] and rng.random() < model["end_m_rate"]:
                    if w.endswith(("r", "l")):
                        w = w[:-1] + "m"
                    elif not w.endswith("m"):
                        w = w + "am"
                if not is_variant and len(copy_pool) < 180:
                    copy_pool.append(w)
                ws.append(w)
            sim_lines.append({**ln, "words": ws})
        out_pages.append({"page": pg["page"], "lines": sim_lines})
    return out_pages


def realize_morpheme(
    pref: str, cs: str, es: str, model: dict, page_e_bias: float, is_edge_clip: bool, rng: random.Random
) -> str:
    core = sample_one(*model["core_forms_by_skel"].get(cs, (["k"], [1.0])), rng)
    if core == "-":
        core = ""
    # Apply page e-drift or edge e-clipping
    if is_edge_clip and "ee" in core:
        core = core.replace("ee", "e")
    elif not is_edge_clip and core == "e" and rng.random() < page_e_bias:
        core = "ee"

    if is_edge_clip and rng.random() < 0.35:
        end = sample_one(*model["edge_end_sampler"], rng)
    else:
        end = sample_one(*model["end_forms_by_skel"].get(es, (["y"], [1.0])), rng)
    if end == "-":
        end = ""
    if is_edge_clip and "ee" in end:
        end = end.replace("ee", "e")

    p_str = "" if pref == "-" else pref
    w = p_str + core + end
    return w or "y"


def simulate_g2_or_g4(
    odd_layout: list[dict], model: dict, rng: random.Random, use_cache_echo: bool = False
) -> list[dict]:
    """G2 (zero copying) or G4 (G2 + Cycle-2 2-slot connector/rare-stem cache & echo)."""
    out_pages = []
    mean_e = sum(model["page_e_rates"]) / len(model["page_e_rates"])
    for pg in odd_layout:
        # Page-level e-drift
        pg_e = rng.choice(model["page_e_rates"])
        e_bias = max(0.0, min(0.5, 0.2 + (pg_e - mean_e)))
        sim_lines = []
        for ln in pg["lines"]:
            n_toks = len(ln["words"])
            bset = set(ln["break_after"])
            ws = []
            sticky_g: str | None = None
            rare_cache: tuple[str, str, str] | None = None  # (cs, es, w)
            for i in range(n_toks):
                is_first = i == 0
                is_after_b = (i - 1) in bset
                is_edge_clip = (i in bset) or (i == n_toks - 1 and not ln["is_para_end"])
                if is_first or is_after_b:
                    sticky_g = None
                    rare_cache = None

                # Prefix from entry / post_break / intra-line seam
                if is_first:
                    pref = sample_one(*model["line_start_pref"], rng)
                    if ln["is_para_start"] and pref == "-" and rng.random() < 0.45:
                        pref = sample_one(*model["pstart_chars"], rng)
                elif is_after_b:
                    pref = sample_one(*model["post_break_pref"], rng)
                else:
                    prev_e = ws[-1][-1]
                    smp = model["pref_given_prev_end"].get(prev_e) or model["line_start_pref"]
                    pref = sample_one(*smp, rng)

                # Core & Ending selection
                did_echo = False
                if use_cache_echo and rare_cache is not None and not is_edge_clip and rng.random() < 0.045:
                    # Immediate echo of cached rare item (R2!)
                    cs, es, cached_w = rare_cache
                    if rng.random() < 0.55:
                        w = cached_w
                        did_echo = True
                    else:
                        w = realize_morpheme(pref, cs, es, model, e_bias, is_edge_clip, rng)
                        did_echo = True

                if not did_echo:
                    # Intra-line k/t inertia (~6.7 pp persistence)
                    if sticky_g in ("k", "t") and rng.random() < 0.22:
                        cs = sample_one(*model["core_by_gallows"][sticky_g], rng)
                    elif use_cache_echo and not is_first and not is_after_b and i % 2 == 1 and rng.random() < 0.22:
                        # Slot-B rare stem draw
                        cs = sample_one(*model["rare_core_sampler"], rng)
                    else:
                        cs = sample_one(*model["core_sampler"], rng)

                    es_smp = model["end_by_core"].get(cs)
                    es = sample_one(*es_smp, rng) if es_smp else "y"
                    w = realize_morpheme(pref, cs, es, model, e_bias, is_edge_clip, rng)

                    g = extract_gallows(w)
                    if g in ("k", "t"):
                        sticky_g = g
                    if use_cache_echo and model["core_end_cnt"].get((cs, es), 0) <= 10:
                        rare_cache = (cs, es, w)

                # Space-gluing simulation: optionally attach short clitic onto non-edge token
                if not is_edge_clip and rng.random() < model["glue_prob"] * 0.45 and len(w) <= 5:
                    piece = sample_one(*model["short_pieces"], rng)
                    if len(w) + len(piece) <= 9:
                        w = w + piece

                ws.append(w)
            sim_lines.append({**ln, "words": ws})
        out_pages.append({"page": pg["page"], "lines": sim_lines})
    return out_pages


def build_latin_cipher_map(model: dict, latin_words: list[str], rng: random.Random) -> dict[str, tuple[list, list]]:
    """Map Latin characters onto homophonic (core_skel, end_skel) pools matching Even frequencies."""
    # Group Latin chars by rank -> distribute Voynich (cs, es) bins proportionally to frequency
    lat_chars = Counter(ch for w in latin_words[:8000] for ch in w)
    ordered_chars = [c for c, _ in lat_chars.most_common()]
    ordered_bins = [k for k, _ in model["core_end_cnt"].most_common()]

    # Allocate top bins round-robin weighted across top Latin letters (homophonic!)
    char_bins: dict[str, Counter] = defaultdict(Counter)
    n_c = len(ordered_chars)
    for idx, ce in enumerate(ordered_bins):
        c = ordered_chars[idx % min(n_c, 22)]
        char_bins[c][ce] = model["core_end_cnt"][ce]

    return {c: make_sampler(cnt) for c, cnt in char_bins.items()}


def simulate_g3_latin_surface(
    odd_layout: list[dict], model: dict, latin_stream: str, char_bins: dict, rng: random.Random
) -> list[dict]:
    """G3: Real Latin text encoded homophonically into (core, ending) + G2 scribal surface."""
    out_pages = []
    mean_e = sum(model["page_e_rates"]) / len(model["page_e_rates"])
    pos = rng.randint(0, max(0, len(latin_stream) - 15000))
    fallback = list(char_bins.values())[0]
    for pg in odd_layout:
        pg_e = rng.choice(model["page_e_rates"])
        e_bias = max(0.0, min(0.5, 0.2 + (pg_e - mean_e)))
        sim_lines = []
        for ln in pg["lines"]:
            n_toks = len(ln["words"])
            bset = set(ln["break_after"])
            ws = []
            for i in range(n_toks):
                is_first = i == 0
                is_after_b = (i - 1) in bset
                is_edge_clip = (i in bset) or (i == n_toks - 1 and not ln["is_para_end"])
                ch = latin_stream[pos % len(latin_stream)]
                pos += 1
                cs, es = sample_one(*char_bins.get(ch, fallback), rng)

                if is_first:
                    pref = sample_one(*model["line_start_pref"], rng)
                    if ln["is_para_start"] and pref == "-" and rng.random() < 0.45:
                        pref = sample_one(*model["pstart_chars"], rng)
                elif is_after_b:
                    pref = sample_one(*model["post_break_pref"], rng)
                else:
                    prev_e = ws[-1][-1]
                    smp = model["pref_given_prev_end"].get(prev_e) or model["line_start_pref"]
                    pref = sample_one(*smp, rng)

                w = realize_morpheme(pref, cs, es, model, e_bias, is_edge_clip, rng)
                if not is_edge_clip and rng.random() < model["glue_prob"] * 0.45 and len(w) <= 5:
                    piece = sample_one(*model["short_pieces"], rng)
                    if len(w) + len(piece) <= 9:
                        w = w + piece
                ws.append(w)
            sim_lines.append({**ln, "words": ws})
        out_pages.append({"page": pg["page"], "lines": sim_lines})
    return out_pages


def evaluate_14_metrics(pages: list[dict], even_vocab: set[str], rng: random.Random) -> dict[str, float]:
    """Compute all 14 benchmark metrics cleanly and rapidly."""
    all_words = [w for pg in pages for ln in pg["lines"] for w in ln["words"]]
    n_tok = len(all_words)
    freq = Counter(all_words)
    types = len(freq)

    # 1 & 2. Immediate repeat & adj edit<=2 vs 6 fast page shuffles
    edit_cache: dict[tuple[str, str], bool] = {}

    def is_e12(a: str, b: str) -> bool:
        if a == b:
            return False
        k = (a, b) if a < b else (b, a)
        v = edit_cache.get(k)
        if v is None:
            v = fast_edit_le2(a, b) <= 2
            edit_cache[k] = v
        return v

    obs_imm = 0
    obs_e12 = 0
    obs_pairs = 0
    seam_obs_l, seam_obs_r = [], []
    char_map: dict[str, int] = {"^": 0, "$": 1}

    def cid(c: str) -> int:
        v = char_map.get(c)
        if v is None:
            v = len(char_map)
            char_map[c] = v
        return v

    c_prev, c_next = [], []

    y_brk_tot, y_brk_q = 0, 0
    pre_lens, mid_lens, last_lens = [], [], []
    start_dys, start_tot = 0, 0
    end_m, end_tot = 0, 0

    # Hapax U-curve
    pos_counts = {"start": [0, 0], "mid": [0, 0], "end": [0, 0]}

    # Peeled core lag-1
    skel_items = []
    sk_cnt: Counter[str] = Counter()

    for pg in pages:
        for ln in pg["lines"]:
            ws = ln["words"]
            L = len(ws)
            bset = set(ln["break_after"])
            for i, w in enumerate(ws):
                is_h = 1 if freq[w] == 1 else 0
                if i == 0:
                    pos_counts["start"][0] += is_h
                    pos_counts["start"][1] += 1
                    start_tot += 1
                    if w[0] in ("d", "y", "s"):
                        start_dys += 1
                elif i == L - 1:
                    pos_counts["end"][0] += is_h
                    pos_counts["end"][1] += 1
                    if not ln["is_para_end"] and L >= 4:
                        last_lens.append(len(w))
                        end_tot += 1
                        if w.endswith("m"):
                            end_m += 1
                else:
                    pos_counts["mid"][0] += is_h
                    pos_counts["mid"][1] += 1
                    if i in bset:
                        pre_lens.append(len(w))
                    elif (i - 1) not in bset:
                        mid_lens.append(len(w))

                pw = f"^{w}$"
                for k in range(len(pw) - 1):
                    c_prev.append(cid(pw[k]))
                    c_next.append(cid(pw[k + 1]))

                sk = peel_skeleton(w, is_line_first=(i == 0), is_line_last=(i == L - 1))
                sk_str = sk["full_skel"] or "-"
                sk_cnt[sk_str] += 1
                skel_items.append((sk_str, first_char_group(w), last_char_group(w)))

            for i in range(L - 1):
                a, b = ws[i], ws[i + 1]
                if i in bset:
                    if a.endswith("y"):
                        y_brk_tot += 1
                        if b.startswith("q"):
                            y_brk_q += 1
                    continue
                obs_pairs += 1
                if a == b:
                    obs_imm += 1
                elif is_e12(a, b):
                    obs_e12 += 1
                seam_obs_l.append(cid(a[-1]))
                seam_obs_r.append(cid(b[0]))

    # Fast 6-shuffle null for imm, edit12, seam_mi
    shuf_imm, shuf_e12 = 0.0, 0.0
    shuf_seam_mi = 0.0
    k_c = len(char_map)
    obs_seam_mi = mi_np(np.array(seam_obs_l, dtype=np.int64), np.array(seam_obs_r, dtype=np.int64), k_c)
    shuffles = 6
    for _ in range(shuffles):
        sl, sr = [], []
        for pg in pages:
            flat = [w for ln in pg["lines"] for w in ln["words"]]
            rng.shuffle(flat)
            pos = 0
            for ln in pg["lines"]:
                L = len(ln["words"])
                bset = set(ln["break_after"])
                sw = flat[pos : pos + L]
                pos += L
                for i in range(L - 1):
                    if i in bset:
                        continue
                    a, b = sw[i], sw[i + 1]
                    if a == b:
                        shuf_imm += 1
                    elif is_e12(a, b):
                        shuf_e12 += 1
                    sl.append(cid(a[-1]))
                    sr.append(cid(b[0]))
        shuf_seam_mi += mi_np(np.array(sl, dtype=np.int64), np.array(sr, dtype=np.int64), k_c)

    # Conditional char entropy H(c_next | c_prev)
    cp_arr = np.array(c_prev, dtype=np.int64)
    cn_arr = np.array(c_next, dtype=np.int64)
    tot_c = len(cp_arr)
    c_x = np.bincount(cp_arr, minlength=k_c)
    c_xy = np.bincount(cp_arr * k_c + cn_arr, minlength=k_c * k_c)
    nz = c_xy > 0
    ix = np.arange(k_c * k_c)[nz] // k_c
    char_cond_h = -float(np.sum((c_xy[nz] / tot_c) * np.log2(c_xy[nz] / c_x[ix])))

    # Peeled core lag-1 seam-purged MI (top-16)
    top16 = {k: i for i, (k, _) in enumerate(sk_cnt.most_common(16))}
    sids_l, sids_r = [], []
    sb_pools: dict[tuple[str, str], list[int]] = defaultdict(list)
    idx_ptr = 0
    line_ranges = []
    for pg in pages:
        for ln in pg["lines"]:
            L = len(ln["words"])
            bset = set(ln["break_after"])
            st = idx_ptr
            for i in range(L):
                sk_str, fg, lg = skel_items[idx_ptr]
                sid = top16.get(sk_str, 16)
                sb_pools[(fg, lg)].append(sid)
                idx_ptr += 1
            for i in range(L - 1):
                if i not in bset:
                    sids_l.append(top16.get(skel_items[st + i][0], 16))
                    sids_r.append(top16.get(skel_items[st + i + 1][0], 16))
            line_ranges.append((st, L, bset))

    obs_core_mi = mi_np(np.array(sids_l, dtype=np.int64), np.array(sids_r, dtype=np.int64), 17)
    # 6 seam-bucket shuffles
    null_core_mi = 0.0
    for _ in range(6):
        sh_pools = {}
        for sb, pool in sb_pools.items():
            sp = pool[:]
            rng.shuffle(sp)
            sh_pools[sb] = sp
        ptrs = {sb: 0 for sb in sb_pools}
        mapped = []
        for _, fg, lg in skel_items:
            sb = (fg, lg)
            mapped.append(sh_pools[sb][ptrs[sb]])
            ptrs[sb] += 1
        nl, nr = [], []
        for st, L, bset in line_ranges:
            for i in range(L - 1):
                if i not in bset:
                    nl.append(mapped[st + i])
                    nr.append(mapped[st + i + 1])
        null_core_mi += mi_np(np.array(nl, dtype=np.int64), np.array(nr, dtype=np.int64), 17)

    # Frequency spectrum shares
    hapax_types = sum(1 for c in freq.values() if c == 1)
    mid_6_20_toks = sum(c for c in freq.values() if 6 <= c <= 20)
    gt20_toks = sum(c for c in freq.values() if c > 20)
    h_start = pos_counts["start"][0] / max(1, pos_counts["start"][1])
    h_mid = pos_counts["mid"][0] / max(1, pos_counts["mid"][1])
    h_end = pos_counts["end"][0] / max(1, pos_counts["end"][1])

    exp_imm = shuf_imm / shuffles
    exp_e12 = shuf_e12 / shuffles
    return {
        "1_immed_rep_ratio": round(obs_imm / exp_imm, 3) if exp_imm else 0.0,
        "2_adj_edit12_excess_pp": round(100.0 * (obs_e12 - exp_e12) / max(1, obs_pairs), 2),
        "3_intra_line_seam_bits": round(obs_seam_mi - (shuf_seam_mi / shuffles), 4),
        "4a_post_break_q_after_y": round(y_brk_q / max(1, y_brk_tot), 4),
        "4b_pre_break_len_diff": round((sum(pre_lens) / max(1, len(pre_lens))) - (sum(mid_lens) / max(1, len(mid_lens))), 3),
        "5_line_start_dys_rate": round(start_dys / max(1, start_tot), 4),
        "6a_full_line_last_len_diff": round((sum(last_lens) / max(1, len(last_lens))) - (sum(mid_lens) / max(1, len(mid_lens))), 3),
        "6b_line_end_m_rate": round(end_m / max(1, end_tot), 4),
        "7_peeled_core_lag1_bits": round(obs_core_mi - (null_core_mi / 6), 4),
        "8_mean_word_len": round(sum(len(w) for w in all_words) / max(1, n_tok), 3),
        "9_char_cond_entropy_bits": round(char_cond_h, 4),
        "10_type_token_ratio": round(types / max(1, n_tok), 4),
        "11_hapax_type_share": round(hapax_types / max(1, types), 4),
        "12a_hollow_mid_6_20_share": round(mid_6_20_toks / max(1, n_tok), 4),
        "12b_core_gt20_share": round(gt20_toks / max(1, n_tok), 4),
        "13_hapax_mid_to_edge_ratio": round(h_mid / max(1e-6, 0.5 * (h_start + h_end)), 3),
        "14_cross_half_type_exist": round(sum(1 for w in freq if w in even_vocab) / max(1, types), 4),
    }


def main() -> None:
    t0 = time.perf_counter()
    rng = random.Random(20261214)
    zl = load_ivtff(ZL_PATH)
    it = load_ivtff(IT_PATH)
    latin_words = load_control_words("latin", max_words=25000)
    latin_stream = "".join(latin_words)

    tsv_rows = load_tokens_tsv("standing_stem")
    tsv_by_page: dict[str, list[str]] = defaultdict(list)
    for r in tsv_rows:
        tsv_by_page[r["page"]].extend(pc for pc in r["layer"].split() if pc)

    all_out = {}
    n_draws = 30
    for currier in ("A", "B"):
        even_pgs, odd_pgs = extract_subcorpus_layout(zl, currier)
        _, it_odd_pgs = extract_subcorpus_layout(it, currier)
        it_even_pgs, _ = extract_subcorpus_layout(it, currier)
        it_even_vocab = {w for pg in it_even_pgs for ln in pg["lines"] for w in ln["words"]}

        model = train_even_models(even_pgs, tsv_by_page)
        char_bins = build_latin_cipher_map(model, latin_words, rng)

        target_zl = evaluate_14_metrics(odd_pgs, model["even_vocab"], rng)
        target_it = evaluate_14_metrics(it_odd_pgs, it_even_vocab, rng)

        models_res = {}
        for mname in ("G1_CopyMutate", "G2_Combinatorial_Glue", "G3_VerboseLatin_Surface", "G4_Cycle2_CacheEcho"):
            draws = []
            for _ in range(n_draws):
                if mname == "G1_CopyMutate":
                    sim = simulate_g1(odd_pgs, model, rng)
                elif mname == "G2_Combinatorial_Glue":
                    sim = simulate_g2_or_g4(odd_pgs, model, rng, use_cache_echo=False)
                elif mname == "G3_VerboseLatin_Surface":
                    sim = simulate_g3_latin_surface(odd_pgs, model, latin_stream, char_bins, rng)
                else:
                    sim = simulate_g2_or_g4(odd_pgs, model, rng, use_cache_echo=True)
                draws.append(evaluate_14_metrics(sim, model["even_vocab"], rng))

            summary = {}
            passes_range = 0
            passes_20pct = 0
            metric_keys = list(target_zl.keys())
            for k in metric_keys:
                vals = [d[k] for d in draws]
                mean_v = sum(vals) / n_draws
                lo_v, hi_v = min(vals), max(vals)
                tv = target_zl[k]
                in_rng = (lo_v <= tv <= hi_v)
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
                "passes_in_30draw_range_of_17": passes_range,
                "passes_within_20pct_of_17": passes_20pct,
                "metrics": summary,
            }
        all_out[f"Currier_{currier}"] = {
            "odd_pages": len(odd_pgs),
            "target_ZL": target_zl,
            "target_IT": target_it,
            "models": models_res,
        }
        print(f"[timing] Currier {currier} done in {time.perf_counter()-t0:.2f}s", flush=True)

    OUT_PATH.write_text(json.dumps(all_out, indent=2, ensure_ascii=False), encoding="utf-8")
    for cur in ("Currier_A", "Currier_B"):
        print(f"\n=== {cur} (17 sub-metrics across 14 criteria) ===")
        for mname, md in all_out[cur]["models"].items():
            print(f"{mname:<25} range_pass={md['passes_in_30draw_range_of_17']}/17 | tol20_pass={md['passes_within_20pct_of_17']}/17")
            misses = [k for k, v in md["metrics"].items() if not v["in_range"] and not v["in_20pct"]]
            print("  misses(both):", misses)


if __name__ == "__main__":
    main()
