"""Experiment 06 (Wave 4): Unified Constructive Closure (G5 Stateful Scribe vs G6 Syllabic Cipher).

Upgrades G2/G3 from exp04 using strictly Even-page Maximum-Likelihood tables
(zero tuning on Odd pages) and evaluates 25 draws on held-out Odd pages of
Currier A and Currier B across all 17 sub-metrics:
  G5_Unified_MarkovCore_Scribe:
    - Joint seam sampling P(prefix, core_skel | prev_last_char, prev_macro)
    - Separate empirical boundary tables (para_start, line_start, post_break,
      pre_break, full_line_last)
    - Intra-line k/t inertia + ~0.8% rare-only immediate echo (freq <= 5)
    - Position-weighted space-gluing from Even-page tokens.tsv
  G6_SyllabicCipher_Through_G5:
    - Real held-out Italian/Latin syllable stream mapped homophonically onto
      (core_skel, end_skel) bins conditioned on prev_last_char seam + exact G5
      boundary & gluing surface.
"""

from __future__ import annotations

import bisect
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")

from src.voynich_lib import (
    IT_PATH,
    ZL_PATH,
    extract_gallows,
    is_clean_eva,
    load_control_words,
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

OUT_PATH = (Path(__file__).resolve().parents[1] / "experiments/exp06_results.json")
EXP04_PATH = (Path(__file__).resolve().parents[1] / "experiments/exp04_results.json")


def make_tuple_sampler(counter: Counter[tuple]):
    items = list(counter.keys())
    weights = [counter[k] for k in items]
    tot = sum(weights)
    cum = []
    acc = 0
    for w in weights:
        acc += w
        cum.append(acc / tot)
    return items, cum


def train_unified_even(even_pgs: list[dict], tsv_unglued_by_page: dict[str, list[str]]) -> dict:
    """Train joint seam, separate boundary, rare-echo, and position-weighted gluing tables on Even pages."""
    all_even_words = [w for pg in even_pgs for ln in pg["lines"] for w in ln["words"]]
    even_vocab = set(all_even_words)
    freq_even = Counter(all_even_words)

    # Boundary vs mid-line empirical full (prefix, core_skel, end_skel) tables
    bound_tables: dict[str, Counter[tuple[str, str, str]]] = defaultdict(Counter)
    joint_seam_full: dict[tuple[str, int], Counter[tuple[str, str]]] = defaultdict(Counter)
    joint_seam_base: dict[str, Counter[tuple[str, str]]] = defaultdict(Counter)
    end_by_core: dict[str, Counter[str]] = defaultdict(Counter)
    core_by_gallows: dict[str, Counter[str]] = defaultdict(Counter)
    core_forms_by_skel: dict[str, Counter[str]] = defaultdict(Counter)
    end_forms_by_skel: dict[str, Counter[str]] = defaultdict(Counter)
    core_end_cnt: Counter[tuple[str, str]] = Counter()
    page_e_rates = []

    for pg in even_pgs:
        ws_pg = [w for ln in pg["lines"] for w in ln["words"]]
        if ws_pg:
            page_e_rates.append(sum(w.count("e") for w in ws_pg) / len(ws_pg))
        for ln in pg["lines"]:
            ws = ln["words"]
            L = len(ws)
            bset = set(ln["break_after"])
            for i, w in enumerate(ws):
                sk = peel_skeleton(
                    w,
                    is_line_first=(i == 0),
                    is_line_last=(i == L - 1),
                    is_para_start=(i == 0 and ln["is_para_start"]),
                )
                p = sk["prefix"] or "-"
                cs = sk["core_skel"] or "-"
                es = sk["end_skel"] or "-"
                _, raw_c, raw_e = split_parts(w)
                core_forms_by_skel[cs][raw_c] += 1
                end_forms_by_skel[es][raw_e] += 1
                end_by_core[cs][es] += 1
                core_end_cnt[(cs, es)] += 1
                g = extract_gallows(w)
                if g in ("k", "t"):
                    core_by_gallows[g][cs] += 1

                if i == 0:
                    bkey = "para_start" if ln["is_para_start"] else "line_start"
                    bound_tables[bkey][(p, cs, es)] += 1
                elif (i - 1) in bset:
                    bound_tables["post_break"][(p, cs, es)] += 1
                elif i in bset:
                    bound_tables["pre_break"][(p, cs, es)] += 1
                elif i == L - 1 and not ln["is_para_end"]:
                    bound_tables["full_line_last"][(p, cs, es)] += 1
                else:
                    # Mid-line continuous transition
                    if i > 0 and (i - 1) not in bset:
                        prev_w = ws[i - 1]
                        pe = prev_w[-1]
                        pm = macro_class(prev_w)
                        joint_seam_full[(pe, pm)][(p, cs)] += 1
                        joint_seam_base[pe][(p, cs)] += 1
                    bound_tables["mid_fallback"][(p, cs, es)] += 1

    # Position-weighted gluing pieces from unglued Even pages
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

    return {
        "even_vocab": even_vocab,
        "freq_even": freq_even,
        "bound_samplers": {k: make_tuple_sampler(v) for k, v in bound_tables.items()},
        "joint_seam_full": {k: make_tuple_sampler(v) for k, v in joint_seam_full.items()},
        "joint_seam_base": {k: make_tuple_sampler(v) for k, v in joint_seam_base.items()},
        "end_by_core": {k: make_sampler(v) for k, v in end_by_core.items()},
        "core_by_gallows": {k: make_sampler(v) for k, v in core_by_gallows.items()},
        "core_forms_by_skel": {k: make_sampler(v) for k, v in core_forms_by_skel.items()},
        "end_forms_by_skel": {k: make_sampler(v) for k, v in end_forms_by_skel.items()},
        "core_end_cnt": core_end_cnt,
        "page_e_rates": page_e_rates or [0.4],
        "glue_prob": glue_prob,
        "short_pieces": make_sampler(short_pieces),
    }


def realize_unified_word(
    pref: str, cs: str, es: str, model: dict, e_bias: float, is_edge_clip: bool, rng: random.Random
) -> str:
    c_smp = model["core_forms_by_skel"].get(cs)
    core = sample_one(*c_smp, rng) if c_smp else cs
    if core == "-":
        core = ""
    if is_edge_clip and "ee" in core:
        core = core.replace("ee", "e")
    elif not is_edge_clip and core == "e" and rng.random() < e_bias:
        core = "ee"

    e_smp = model["end_forms_by_skel"].get(es)
    end = sample_one(*e_smp, rng) if e_smp else es
    if end == "-":
        end = ""
    if is_edge_clip and "ee" in end:
        end = end.replace("ee", "e")

    p_str = "" if pref == "-" else pref
    w = p_str + core + end
    return w or "y"


def simulate_g5(odd_layout: list[dict], model: dict, rng: random.Random) -> list[dict]:
    """G5: Unified stateful non-linguistic scribe (joint seam + boundary tables + k/t inertia + rare echo + edge gluing)."""
    out_pages = []
    mean_e = sum(model["page_e_rates"]) / len(model["page_e_rates"])
    bsmp = model["bound_samplers"]
    for pg in odd_layout:
        pg_e = rng.choice(model["page_e_rates"])
        e_bias = max(0.0, min(0.45, 0.20 + (pg_e - mean_e)))
        sim_lines = []
        for ln in pg["lines"]:
            n_toks = len(ln["words"])
            bset = set(ln["break_after"])
            ws = []
            sticky_g: str | None = None
            rare_prev: tuple[str, str, str, str] | None = None  # (pref, cs, es, w)
            for i in range(n_toks):
                is_first = i == 0
                is_after_b = (i - 1) in bset
                is_pre_b = i in bset
                is_full_last = (i == n_toks - 1) and (not ln["is_para_end"])
                is_edge_clip = is_pre_b or is_full_last

                if is_first or is_after_b:
                    sticky_g = None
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
                    # Mid-line: rare-only (~0.8% global) immediate echo OR joint seam + k/t inertia
                    if rare_prev is not None and rng.random() < 0.06:
                        w = rare_prev[3]
                        rare_prev = None
                    else:
                        prev_w = ws[-1]
                        pe = prev_w[-1]
                        pm = macro_class(prev_w)
                        jsmp = model["joint_seam_full"].get((pe, pm)) or model["joint_seam_base"].get(pe) or bsmp["mid_fallback"]
                        res = sample_one(*jsmp, rng)
                        pref, cs = res[0], res[1]
                        if sticky_g in ("k", "t") and rng.random() < 0.22:
                            cs = sample_one(*model["core_by_gallows"][sticky_g], rng)
                        e_smp = model["end_by_core"].get(cs)
                        es = sample_one(*e_smp, rng) if e_smp else "y"
                        w = realize_unified_word(pref, cs, es, model, e_bias, False, rng)

                        g = extract_gallows(w)
                        if g in ("k", "t"):
                            sticky_g = g
                        # Cache only genuinely rare items (freq <= 5 on Even pages)
                        if model["freq_even"].get(w, 0) <= 5:
                            rare_prev = (pref, cs, es, w)
                        else:
                            rare_prev = None

                # Edge-weighted space-gluing (higher at start/end than mid-line)
                g_rate = model["glue_prob"] * (0.60 if (is_first or is_edge_clip) else 0.25)
                if rng.random() < g_rate and len(w) <= 5:
                    piece = sample_one(*model["short_pieces"], rng)
                    if len(w) + len(piece) <= 9:
                        w = w + piece
                ws.append(w)
            sim_lines.append({**ln, "words": ws})
        out_pages.append({"page": pg["page"], "lines": sim_lines})
    return out_pages


def build_syllable_homophone_map(model: dict, syls: list[str]) -> dict[str, tuple[list, list]]:
    """Map top-128 Italian syllables homophonically onto Even-page (core_skel, end_skel) bins."""
    syl_cnt = Counter(syls)
    ordered_syls = [s for s, _ in syl_cnt.most_common(128)]
    ordered_bins = [ce for ce, _ in model["core_end_cnt"].most_common()]
    syl_bins: dict[str, Counter] = defaultdict(Counter)
    for idx, ce in enumerate(ordered_bins):
        s = ordered_syls[idx % len(ordered_syls)]
        syl_bins[s][ce] = model["core_end_cnt"][ce]
    return {s: make_tuple_sampler(cnt) for s, cnt in syl_bins.items()}


def simulate_g6_syllabic(
    odd_layout: list[dict], model: dict, syls: list[str], syl_bins: dict, rng: random.Random
) -> list[dict]:
    """G6: Held-out Italian syllables encoded into (core_skel, end_skel) + exact G5 boundary/seam/gluing surface."""
    out_pages = []
    mean_e = sum(model["page_e_rates"]) / len(model["page_e_rates"])
    bsmp = model["bound_samplers"]
    fallback = list(syl_bins.values())[0]
    pos = rng.randint(0, max(0, len(syls) - 15000))
    for pg in odd_layout:
        pg_e = rng.choice(model["page_e_rates"])
        e_bias = max(0.0, min(0.45, 0.20 + (pg_e - mean_e)))
        sim_lines = []
        for ln in pg["lines"]:
            n_toks = len(ln["words"])
            bset = set(ln["break_after"])
            ws = []
            for i in range(n_toks):
                is_first = i == 0
                is_after_b = (i - 1) in bset
                is_pre_b = i in bset
                is_full_last = (i == n_toks - 1) and (not ln["is_para_end"])
                is_edge_clip = is_pre_b or is_full_last

                syl = syls[pos % len(syls)]
                pos += 1
                cs, es = sample_one(*syl_bins.get(syl, fallback), rng)

                if is_first:
                    bkey = "para_start" if ln["is_para_start"] else "line_start"
                    pref = sample_one(*bsmp[bkey], rng)[0]
                elif is_after_b and "post_break" in bsmp:
                    pref = sample_one(*bsmp["post_break"], rng)[0]
                elif is_pre_b and "pre_break" in bsmp:
                    pref, _, es = sample_one(*bsmp["pre_break"], rng)
                elif is_full_last and "full_line_last" in bsmp:
                    pref, _, es = sample_one(*bsmp["full_line_last"], rng)
                else:
                    prev_w = ws[-1]
                    pe = prev_w[-1]
                    pm = macro_class(prev_w)
                    jsmp = model["joint_seam_full"].get((pe, pm)) or model["joint_seam_base"].get(pe)
                    pref = sample_one(*jsmp, rng)[0] if jsmp else "-"

                w = realize_unified_word(pref, cs, es, model, e_bias, is_edge_clip, rng)
                g_rate = model["glue_prob"] * (0.60 if (is_first or is_edge_clip) else 0.25)
                if rng.random() < g_rate and len(w) <= 5:
                    piece = sample_one(*model["short_pieces"], rng)
                    if len(w) + len(piece) <= 9:
                        w = w + piece
                ws.append(w)
            sim_lines.append({**ln, "words": ws})
        out_pages.append({"page": pg["page"], "lines": sim_lines})
    return out_pages


def main() -> None:
    t0 = time.perf_counter()
    rng = random.Random(20261214)
    zl = load_ivtff(ZL_PATH)
    it = load_ivtff(IT_PATH)
    italian_words = load_control_words("italian", max_words=25000)
    italian_syls = syllabify_corpus(italian_words, "italian", max_syls=25000)

    tsv_rows = load_tokens_tsv("standing_stem")
    tsv_by_page: dict[str, list[str]] = defaultdict(list)
    for r in tsv_rows:
        tsv_by_page[r["page"]].extend(pc for pc in r["layer"].split() if pc)

    exp04_data = json.loads(EXP04_PATH.read_text(encoding="utf-8")) if EXP04_PATH.exists() else {}

    out = {}
    n_draws = 25
    for currier in ("A", "B"):
        even_pgs, odd_pgs = extract_subcorpus_layout(zl, currier)
        it_even_pgs, it_odd_pgs = extract_subcorpus_layout(it, currier)
        it_even_vocab = {w for pg in it_even_pgs for ln in pg["lines"] for w in ln["words"]}

        model = train_unified_even(even_pgs, tsv_by_page)
        syl_bins = build_syllable_homophone_map(model, italian_syls)
        target_zl = evaluate_14_metrics(odd_pgs, model["even_vocab"], rng)
        target_it = evaluate_14_metrics(it_odd_pgs, it_even_vocab, rng)

        models_res = {}
        for mname in ("G5_Unified_MarkovCore_Scribe", "G6_SyllabicCipher_Through_G5"):
            draws = []
            for _ in range(n_draws):
                sim = (
                    simulate_g5(odd_pgs, model, rng)
                    if mname == "G5_Unified_MarkovCore_Scribe"
                    else simulate_g6_syllabic(odd_pgs, model, italian_syls, syl_bins, rng)
                )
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

        # Attach G1_CopyMutate from exp04 for direct table reference
        if f"Currier_{currier}" in exp04_data:
            models_res["G1_CopyMutate_Ref"] = exp04_data[f"Currier_{currier}"]["models"]["G1_CopyMutate"]

        out[f"Currier_{currier}"] = {"odd_pages": len(odd_pgs), "models": models_res}
        print(f"[timing] Currier {currier} done in {time.perf_counter()-t0:.2f}s", flush=True)

    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    for cur in ("Currier_A", "Currier_B"):
        print(f"\n=== {cur} (Wave 4 Unified Closure) ===")
        for mname, md in out[cur]["models"].items():
            rk = "passes_in_25draw_range_of_17" if "passes_in_25draw_range_of_17" in md else "passes_in_30draw_range_of_17"
            print(f"{mname:<30} range_pass={md[rk]}/17 | tol20_pass={md['passes_within_20pct_of_17']}/17")
            misses = [k for k, v in md["metrics"].items() if not v["in_range"] and not v["in_20pct"]]
            print("  misses(both):", misses)


if __name__ == "__main__":
    main()
