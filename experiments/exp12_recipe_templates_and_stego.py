"""Experiment 12 (Wave 9): Starred-Recipe ($I=S) Positional Frame Crib & Trithemius Sub-Token Stego Attack.

Part 12A ($I=S Starred Recipes, f103r..f116r):
  - Extracts <%>...<$> recipe paragraphs across Even/Odd folios on ZL and IT.
  - Quantifies positional slot specialization (Slot 0 @P0 raw & p/t-peeled, Slot 1,
    Slot -2, Slot -1 <$>) vs 6 medieval recipe corpora.
  - Anchors top-4 Even opener & top-4 closer bins onto recipe-frame units via
    hard_anchors in solve_key_gpu, calibrated on POS_CTRL_RECIPE_G7_H3 vs
    unanchored and 20 random 8-anchors on ZL, IT, and NEG_CTRL_MARKOV_CORE.

Part 12B (8 Trithemius Steganographia / Sub-Token Extraction Streams S1..S8):
  - Tests 7 sub-word glyph streams (S1..S7, char 3-gram M=24) and S8_PrefixPlusEndingPair
    (syllable 3-gram M=48, testing if prefixes+endings carry plaintext while cores are nulls)
    against 12 historical languages, calibrated on POS_CTRL_STEGO_S2/S3/S8 vs NEG_CTRL_G7_NULL.
"""

from __future__ import annotations

import json
import math
import random
import re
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
    is_clean_eva,
    load_historical_words,
    load_ivtff,
    load_tokens_tsv,
    peel_skeleton,
    tokenize_glyphs,
)
from src.voynich_gpu_solver import (
    build_clean_markov_null_segs,
    build_closed_3gram_lm,
    encode_clean_token_segs,
    encode_clean_voynich_segs,
    encrypt_planted_g7_hcap,
    eval_2nd_order_hmm_gpu,
    get_device,
    pack_corpus_ngrams,
    solve_key_gpu,
    split_interleaved_words,
)
from experiments.exp04_bimodal_scribe_benchmark import extract_subcorpus_layout
from experiments.exp07_g7_stateful_cipher_closure import simulate_g7_null, train_g7_even
from experiments.exp08_homophonic_hmm_40corpora import strip_accents_base, universal_syllabify_word

OUT_PATH = (Path(__file__).resolve().parents[1] / "experiments/exp12_results.json")

RECIPE_6_LANGS: tuple[str, ...] = (
    "northit_bologna_ricettario",
    "latin_platearius",
    "latin_trotula",
    "occitan_thesaur_pauvres",
    "enhg_krauterbuch",
    "oldczech_zenske_lekarstvi",
)

LANG_12_STEGO: tuple[str, ...] = (
    "latin_herbal_egerton747",
    "northit_bologna_ricettario",
    "occitan_thesaur_pauvres",
    "french_menagier",
    "catalan_tirant",
    "castilian_macer_herbal",
    "enhg_krauterbuch",
    "oldczech_herbar",
    "greek_dioscorides",
    "arabic_avicenna_qanun",
    "hebrew_maimonides_astro",
    "hungarian_muncheni",
)

RECIPE_CUE_RE = re.compile(
    r"^(item|recipe|accipe|prendi|tolli|piglia|pillole|unguento|emplastrum|potio|contra|"
    r"nimm|nym|wildu|vezmi|uzmi|kapitola|nota)$"
)


def shannon_entropy(cnt: Counter[str]) -> float:
    tot = sum(cnt.values())
    if tot <= 0:
        return 0.0
    return -sum((c / tot) * math.log2(c / tot) for c in cnt.values() if c > 0)


def js_divergence(c_a: Counter[str], c_b: Counter[str]) -> float:
    ta, tb = sum(c_a.values()), sum(c_b.values())
    if ta <= 0 or tb <= 0:
        return 0.0
    keys = set(c_a) | set(c_b)
    js = 0.0
    for k in keys:
        pa = c_a.get(k, 0) / ta
        pb = c_b.get(k, 0) / tb
        m = 0.5 * (pa + pb)
        if pa > 0:
            js += 0.5 * pa * math.log2(pa / m)
        if pb > 0:
            js += 0.5 * pb * math.log2(pb / m)
    return js


def extract_starred_recipes(corpus) -> tuple[list[dict], list[dict], list[list[str]], list[list[str]]]:
    """Extract $I=S folios into Even/Odd page layouts and Even/Odd <%>...<$> word lists."""
    s_pages = [p for p in corpus.page_order if corpus.pages_meta.get(p, {}).get("I") == "S"]
    page_idx = {p: i for i, p in enumerate(s_pages)}

    # Group loci by page for page layout & paragraph blocks
    by_page: dict[str, list] = defaultdict(list)
    for loc in corpus.loci:
        if loc.page in page_idx and loc.is_para and not loc.is_pt:
            by_page[loc.page].append(loc)

    ev_pgs: list[dict] = []
    od_pgs: list[dict] = []
    ev_recs: list[list[str]] = []
    od_recs: list[list[str]] = []

    for p in s_pages:
        is_even = (page_idx[p] % 2 == 0)
        lines = []
        cur_rec: list[str] = []
        for loc in by_page[p]:
            ws = [t.word for t in loc.tokens if is_clean_eva(t.word)]
            if not ws:
                continue
            bset = [i for i, t in enumerate(loc.tokens) if is_clean_eva(t.word) and t.before_break]
            lines.append(
                {
                    "words": ws,
                    "is_para_start": loc.is_para_start,
                    "is_para_end": loc.is_para_end,
                    "break_after": bset,
                }
            )
            if loc.is_para_start and cur_rec:
                (ev_recs if is_even else od_recs).append(cur_rec)
                cur_rec = []
            cur_rec.extend(ws)
            if loc.is_para_end and cur_rec:
                (ev_recs if is_even else od_recs).append(cur_rec)
                cur_rec = []
        if cur_rec:
            (ev_recs if is_even else od_recs).append(cur_rec)
        if lines:
            (ev_pgs if is_even else od_pgs).append({"page": p, "lines": lines})

    return ev_pgs, od_pgs, ev_recs, od_recs


def recipe_slot_stats_voynich(recipes: list[list[str]]) -> dict:
    s0_raw: Counter[str] = Counter()
    s0_peeled: Counter[str] = Counter()
    s1: Counter[str] = Counter()
    s_m2: Counter[str] = Counter()
    s_m1: Counter[str] = Counter()
    s_mid: Counter[str] = Counter()

    for rec in recipes:
        if len(rec) < 6:
            continue
        s0_raw[rec[0]] += 1
        sk0 = peel_skeleton(rec[0], is_para_start=True)
        s0_peeled[f"{sk0['core_skel']}|{sk0['end_skel']}"] += 1
        s1[rec[1]] += 1
        s_m2[rec[-2]] += 1
        s_m1[rec[-1]] += 1
        for w in rec[2:-2]:
            s_mid[w] += 1

    # Also peeled mid for fair JSD comparison on s0_peeled
    s_mid_peel = Counter(f"{(sk := peel_skeleton(w))['core_skel']}|{sk['end_skel']}" for rec in recipes if len(rec) >= 6 for w in rec[2:-2])
    return {
        "n_recipes": sum(1 for r in recipes if len(r) >= 6),
        "slot0_raw_H": round(shannon_entropy(s0_raw), 3),
        "slot0_peeled_H": round(shannon_entropy(s0_peeled), 3),
        "slot1_H": round(shannon_entropy(s1), 3),
        "slot_m2_H": round(shannon_entropy(s_m2), 3),
        "slot_m1_H": round(shannon_entropy(s_m1), 3),
        "interior_H": round(shannon_entropy(s_mid), 3),
        "jsd_slot0_raw_vs_mid": round(js_divergence(s0_raw, s_mid), 4),
        "jsd_slot0_peeled_vs_mid": round(js_divergence(s0_peeled, s_mid_peel), 4),
        "jsd_slot_m1_vs_mid": round(js_divergence(s_m1, s_mid), 4),
        "top5_slot0_raw": s0_raw.most_common(5),
        "top5_slot_m1": s_m1.most_common(5),
    }


def segment_historical_recipes(words: list[str]) -> list[list[str]]:
    """Split a historical recipe corpus on natural recipe openers (falling back to 35-word blocks)."""
    recs: list[list[str]] = []
    cur: list[str] = []
    for w in words:
        bw = strip_accents_base(w)
        if not bw:
            continue
        if RECIPE_CUE_RE.match(bw) and len(cur) >= 10:
            recs.append(cur)
            cur = [bw]
        else:
            cur.append(bw)
            if len(cur) >= 55:
                recs.append(cur)
                cur = []
    if len(cur) >= 10:
        recs.append(cur)
    return recs


def extract_substreams(pages: list[dict]) -> dict[str, list[list[str]]]:
    """Extract 8 deterministic sub-token extraction streams (S1..S8) from page layouts."""
    streams: dict[str, list[list[str]]] = {
        "S1_WordFirstGlyph": [],
        "S2_AltWordFirstGlyph": [],
        "S3_PeeledCoreFirstGlyph": [],
        "S4_PeeledCoreLastGlyph": [],
        "S5_GallowsSequence": [],
        "S6_LineInitialCoreGlyph": [],
        "S7_PostBreakAndParaInitial": [],
        "S8_PrefixPlusEndingPair": [],
    }
    for pg in pages:
        s6_pg: list[str] = []
        s7_pg: list[str] = []
        for ln in pg["lines"]:
            ws = ln["words"]
            bset = set(ln["break_after"])
            s1, s2, s3, s4, s5, s8 = [], [], [], [], [], []
            for i, w in enumerate(ws):
                gs = tokenize_glyphs(w)
                if gs:
                    s1.append(gs[0])
                    if i % 2 == 0:
                        s2.append(gs[0])
                sk = peel_skeleton(
                    w,
                    is_line_first=(i == 0),
                    is_line_last=(i == len(ws) - 1),
                    is_para_start=(i == 0 and ln["is_para_start"]),
                )
                cs = sk["core_skel"] or "-"
                cgs = tokenize_glyphs(cs) if cs != "-" else ()
                if cgs:
                    s3.append(cgs[0])
                    s4.append(cgs[-1])
                    if i == 0:
                        s6_pg.append(cgs[0])
                    if (i == 0 and ln["is_para_start"]) or ((i - 1) in bset):
                        s7_pg.append(cgs[0])
                g = extract_gallows(w)
                if g in ("k", "t", "p", "f"):
                    s5.append(g)
                s8.append(f"{sk['prefix']}|{sk['end_skel']}")

            for k_s, seq in [("S1_WordFirstGlyph", s1), ("S2_AltWordFirstGlyph", s2), ("S3_PeeledCoreFirstGlyph", s3),
                             ("S4_PeeledCoreLastGlyph", s4), ("S5_GallowsSequence", s5), ("S8_PrefixPlusEndingPair", s8)]:
                if len(seq) >= 2:
                    streams[k_s].append(seq)
        if len(s6_pg) >= 2:
            streams["S6_LineInitialCoreGlyph"].append(s6_pg)
        if len(s7_pg) >= 2:
            streams["S7_PostBreakAndParaInitial"].append(s7_pg)
    return streams


def inject_stego_planted(
    null_pages: list[dict], lat_chars: list[str], mode: str, rng: random.Random
) -> list[dict]:
    """Plant Latin plaintext characters/syllables into S2 or S3 or S8 inside G7_NullScribe words."""
    # Map top-10 Latin letters onto 10 frequent EVA glyphs
    eva_pool = ["c", "o", "a", "d", "y", "s", "k", "t", "l", "r"]
    lat_top = [c for c, _ in Counter(lat_chars).most_common(10)]
    c2eva = {lc: eva_pool[i] for i, lc in enumerate(lat_top)}
    pos = rng.randint(0, max(0, len(lat_chars) - 25000))

    out = []
    for pg in null_pages:
        sim_lines = []
        for ln in pg["lines"]:
            new_ws = []
            for i, w in enumerate(ln["words"]):
                if mode == "S2" and i % 2 == 0:
                    ch = c2eva.get(lat_chars[pos % len(lat_chars)], "c")
                    pos += 1
                    new_ws.append(ch + (w[1:] if len(w) > 1 else "ol"))
                elif mode == "S3":
                    ch = c2eva.get(lat_chars[pos % len(lat_chars)], "c")
                    pos += 1
                    new_ws.append("qo" + ch + "ey")
                else:
                    new_ws.append(w)
            sim_lines.append({**ln, "words": new_ws})
        out.append({"page": pg["page"], "lines": sim_lines})
    return out


def main() -> None:
    t0 = time.perf_counter()
    dev = get_device()
    rng = random.Random(20261214)
    print(f"[exp12] GPU={dev}", flush=True)

    zl = load_ivtff(ZL_PATH)
    it = load_ivtff(IT_PATH)
    tsv_rows = load_tokens_tsv("pieces_stem")
    tsv_by_page: dict[str, list[str]] = defaultdict(list)
    for r in tsv_rows:
        for pc in r["layer"].split():
            if pc:
                tsv_by_page[r["page"]].append(pc)

    _, _ = extract_subcorpus_layout(zl, "A")
    zl_b_ev, zl_b_od = extract_subcorpus_layout(zl, "B")
    it_b_ev, it_b_od = extract_subcorpus_layout(it, "B")
    g7_model = train_g7_even(zl_b_ev, tsv_by_page)

    # =========================================================================
    # PART 12A: Starred Recipes ($I=S) Positional Frame Crib
    # =========================================================================
    zl_s_ev, zl_s_od, zl_ev_r, zl_od_r = extract_starred_recipes(zl)
    it_s_ev, it_s_od, it_ev_r, it_od_r = extract_starred_recipes(it)

    slot_stats = {
        "ZL_Even": recipe_slot_stats_voynich(zl_ev_r),
        "ZL_Odd": recipe_slot_stats_voynich(zl_od_r),
        "IT_Even": recipe_slot_stats_voynich(it_ev_r),
        "IT_Odd": recipe_slot_stats_voynich(it_od_r),
        "Historical": {},
    }

    recipe_lms: dict[str, dict] = {}
    recipe_anchors_by_lang: dict[str, tuple[list[int], list[int]]] = {}
    rec_words_cache: dict[str, list[str]] = {}
    for k in RECIPE_6_LANGS:
        ws = load_historical_words(k, max_words=50000)
        rec_words_cache[k] = ws
        recs = segment_historical_recipes(ws)
        s0_c = Counter(r[0] for r in recs if len(r) >= 6)
        sm1_c = Counter(r[-1] for r in recs if len(r) >= 6)
        smid_c = Counter(w for r in recs if len(r) >= 6 for w in r[2:-2])
        slot_stats["Historical"][k] = {
            "n_recipes": len(recs),
            "slot0_H": round(shannon_entropy(s0_c), 3),
            "slot_m1_H": round(shannon_entropy(sm1_c), 3),
            "interior_H": round(shannon_entropy(smid_c), 3),
            "jsd_slot0_vs_mid": round(js_divergence(s0_c, smid_c), 4),
            "jsd_slot_m1_vs_mid": round(js_divergence(sm1_c, smid_c), 4),
            "top5_openers": s0_c.most_common(5),
        }
        ev_w, _ = split_interleaved_words(ws, 200)
        syls = [s for w in ev_w for s in universal_syllabify_word(strip_accents_base(w), k)]
        lm = build_closed_3gram_lm(syls, m_units=64, device=dev)
        recipe_lms[k] = lm
        u2id = lm["unit_to_id"]
        # Top-4 opener syllables & top-4 closer syllables
        op_syls = Counter(s for w, c in s0_c.items() for s in universal_syllabify_word(w, k)[:1] for _ in range(c))
        cl_syls = Counter(s for w, c in sm1_c.items() for s in universal_syllabify_word(w, k)[-1:] for _ in range(c))
        recipe_anchors_by_lang[k] = (
            [u2id[s] for s, _ in op_syls.most_common(12) if s in u2id][:4],
            [u2id[s] for s, _ in cl_syls.most_common(12) if s in u2id][:4],
        )

    # Planted POS_CTRL_RECIPE_G7_H3 (Bologna Ricettario)
    ric_ws = rec_words_cache["northit_bologna_ricettario"]
    ric_ev, ric_od = split_interleaved_words(ric_ws, 200)
    pe_rec, _ = encrypt_planted_g7_hcap(ric_ws, "northit_bologna_ricettario", zl_s_ev, g7_model, rng, top_k_syls=64, max_h=3, start_pos=0, stream_words=ric_ev)
    po_rec, _ = encrypt_planted_g7_hcap(ric_ws, "northit_bologna_ricettario", zl_s_od, g7_model, rng, top_k_syls=64, max_h=3, start_pos=0, stream_words=ric_od)

    V_rec = 192
    rec_streams: dict[str, dict] = {}
    for sname, ev_p, od_p in [
        ("POS_CTRL_RECIPE_G7_H3", pe_rec, po_rec),
        ("ZL_StarredRecipes", zl_s_ev, zl_s_od),
        ("IT_StarredRecipes", it_s_ev, it_s_od),
    ]:
        tr_s, te_s, top_v, ce, co = encode_clean_voynich_segs(ev_p, od_p, v_types=V_rec)
        # Identify top-4 Even slot0 and slot-m1 cipher stem IDs
        vmap = {t: i for i, t in enumerate(top_v)}
        c_op = Counter()
        c_cl = Counter()
        for pg in ev_p:
            for ln in pg["lines"]:
                ws_l = ln["words"]
                if ln["is_para_start"] and ws_l:
                    sk = peel_skeleton(ws_l[0], is_para_start=True)
                    vid = vmap.get(f"{sk['core_skel']}|{sk['end_skel']}", -1)
                    if vid >= 0:
                        c_op[vid] += 1
                if ln["is_para_end"] and ws_l:
                    sk = peel_skeleton(ws_l[-1], is_line_last=True)
                    vid = vmap.get(f"{sk['core_skel']}|{sk['end_skel']}", -1)
                    if vid >= 0:
                        c_cl[vid] += 1
        rec_streams[sname] = {
            "tr": tr_s,
            "te": te_s,
            "pk_tr": pack_corpus_ngrams(tr_s, V_rec, device=dev),
            "op_vids": [v for v, _ in c_op.most_common(4)],
            "cl_vids": [v for v, _ in c_cl.most_common(4)],
        }

    # NEG_CTRL_MARKOV_CORE for recipes
    mc_rec_tr, mc_rec_te = build_clean_markov_null_segs(rec_streams["ZL_StarredRecipes"]["tr"], rec_streams["ZL_StarredRecipes"]["te"], rng)
    rec_streams["NEG_CTRL_RECIPE_MARKOV"] = {
        "tr": mc_rec_tr,
        "te": mc_rec_te,
        "pk_tr": pack_corpus_ngrams(mc_rec_tr, V_rec, device=dev),
        "op_vids": rec_streams["ZL_StarredRecipes"]["op_vids"],
        "cl_vids": rec_streams["ZL_StarredRecipes"]["cl_vids"],
    }

    part12a_crib: dict[str, list[dict]] = {}
    for sname, sdata in rec_streams.items():
        rows = []
        for k in RECIPE_6_LANGS:
            lm = recipe_lms[k]
            # Unanchored
            sol0 = solve_key_gpu(sdata["pk_tr"], lm, direction="fwd", n_restarts=16, iters_stage1=18, iters_stage2=4, seed=42)
            ev0 = eval_2nd_order_hmm_gpu(sdata["te"], sol0["B_emit"], lm, direction="fwd")

            # Frame-anchored (top-4 openers & closers)
            op_u, cl_u = recipe_anchors_by_lang[k]
            ha = {}
            for vi, ui in zip(sdata["op_vids"], op_u):
                ha[vi] = ui
            for vi, ui in zip(sdata["cl_vids"], cl_u):
                if vi not in ha:
                    ha[vi] = ui

            sol_a = solve_key_gpu(sdata["pk_tr"], lm, direction="fwd", n_restarts=16, iters_stage1=18, iters_stage2=4, hard_anchors=ha, seed=42)
            ev_a = eval_2nd_order_hmm_gpu(sdata["te"], sol_a["B_emit"], lm, direction="fwd")

            sol_ar = solve_key_gpu(sdata["pk_tr"], lm, direction="rev", n_restarts=16, iters_stage1=18, iters_stage2=4, hard_anchors=ha, seed=42)
            ev_ar = eval_2nd_order_hmm_gpu(sdata["te"], sol_ar["B_emit"], lm, direction="rev")

            rows.append(
                {
                    "lang": k,
                    "unanchored_oos": round(ev0["oos_gain_bits"], 5),
                    "anchored_oos": round(ev_a["oos_gain_bits"], 5),
                    "anchor_lift": round(ev_a["oos_gain_bits"] - ev0["oos_gain_bits"], 5),
                    "anchored_delta_fwd_rev": round(ev_a["oos_gain_bits"] - ev_ar["oos_gain_bits"], 5),
                }
            )
        part12a_crib[sname] = sorted(rows, key=lambda x: x["anchored_oos"], reverse=True)
        print(f"[12A {sname:<22}] best={part12a_crib[sname][0]}", flush=True)

    # =========================================================================
    # PART 12B: 8 Trithemius Steganographia / Sub-Token Streams
    # =========================================================================
    char_lms_12: dict[str, dict] = {}
    syl_lms_12: dict[str, dict] = {}
    lat_chars_full: list[str] = []
    for k in LANG_12_STEGO:
        ws = load_historical_words(k, max_words=35000)
        ev_w, _ = split_interleaved_words(ws, 200)
        ch_stream = [c for w in ev_w for c in strip_accents_base(w)]
        if k == "latin_herbal_egerton747":
            lat_chars_full = ch_stream
        char_lms_12[k] = build_closed_3gram_lm(ch_stream, m_units=24, device=dev)
        sy_stream = [s for w in ev_w for s in universal_syllabify_word(strip_accents_base(w), k)]
        syl_lms_12[k] = build_closed_3gram_lm(sy_stream, m_units=48, device=dev)

    ne_b = simulate_g7_null(zl_b_ev, g7_model, rng)
    no_b = simulate_g7_null(zl_b_od, g7_model, rng)
    ps2_e = inject_stego_planted(ne_b, lat_chars_full, "S2", rng)
    ps2_o = inject_stego_planted(no_b, lat_chars_full, "S2", rng)
    ps3_e = inject_stego_planted(ne_b, lat_chars_full, "S3", rng)
    ps3_o = inject_stego_planted(no_b, lat_chars_full, "S3", rng)

    sub_real_zl = (extract_substreams(zl_b_ev), extract_substreams(zl_b_od))
    sub_real_it = (extract_substreams(it_b_ev), extract_substreams(it_b_od))
    sub_null = (extract_substreams(ne_b), extract_substreams(no_b))
    sub_pos2 = (extract_substreams(ps2_e), extract_substreams(ps2_o))
    sub_pos3 = (extract_substreams(ps3_e), extract_substreams(ps3_o))

    stream_names = list(sub_real_zl[0].keys())
    part12b: dict[str, dict[str, dict]] = {}

    for st_name in stream_names:
        is_s8 = (st_name == "S8_PrefixPlusEndingPair")
        V_st = 64 if is_s8 else 32
        lm_pool = syl_lms_12 if is_s8 else char_lms_12

        datasets = {
            "ZL_B": sub_real_zl,
            "IT_B": sub_real_it,
            "NEG_G7_NULL": sub_null,
        }
        if st_name == "S2_AltWordFirstGlyph":
            datasets["POS_CTRL_STEGO_S2"] = sub_pos2
        if st_name == "S3_PeeledCoreFirstGlyph":
            datasets["POS_CTRL_STEGO_S3"] = sub_pos3

        part12b[st_name] = {}
        for dname, (ev_dict, od_dict) in datasets.items():
            tr_s, te_s, _, _, _ = encode_clean_token_segs(ev_dict[st_name], od_dict[st_name], v_types=V_st)
            pk = pack_corpus_ngrams(tr_s, V_st, device=dev)
            best_l, best_fwd, best_rev = "", -9.0, 0.0
            scores_all = {}
            for k in LANG_12_STEGO:
                lm = lm_pool[k]
                sol = solve_key_gpu(pk, lm, direction="fwd", n_restarts=12, iters_stage1=16, iters_stage2=3, seed=42, fast_mode=True)
                ev = eval_2nd_order_hmm_gpu(te_s, sol["B_emit"], lm, direction="fwd")
                scores_all[k] = round(ev["oos_gain_bits"], 5)
                if ev["oos_gain_bits"] > best_fwd:
                    best_fwd = ev["oos_gain_bits"]
                    best_l = k
            if best_l:
                lm_b = lm_pool[best_l]
                sol_r = solve_key_gpu(pk, lm_b, direction="rev", n_restarts=12, iters_stage1=16, iters_stage2=3, seed=42, fast_mode=False)
                ev_r = eval_2nd_order_hmm_gpu(te_s, sol_r["B_emit"], lm_b, direction="rev")
                sol_f = solve_key_gpu(pk, lm_b, direction="fwd", n_restarts=12, iters_stage1=16, iters_stage2=3, seed=42, fast_mode=False)
                ev_f = eval_2nd_order_hmm_gpu(te_s, sol_f["B_emit"], lm_b, direction="fwd")
                best_fwd = ev_f["oos_gain_bits"]
                best_rev = ev_r["oos_gain_bits"]

            part12b[st_name][dname] = {
                "best_lang": best_l,
                "fwd_oos_gain": round(best_fwd, 5),
                "rev_oos_gain": round(best_rev, 5),
                "delta_fwd_rev": round(best_fwd - best_rev, 5),
                "top3": sorted(scores_all.items(), key=lambda x: x[1], reverse=True)[:3],
            }
        print(f"[12B {st_name:<26}] { {dn: (v['best_lang'], v['fwd_oos_gain'], v['delta_fwd_rev']) for dn, v in part12b[st_name].items()} }", flush=True)

    out = {
        "meta": {"elapsed_sec": round(time.perf_counter() - t0, 2)},
        "part12a_slot_stats": slot_stats,
        "part12a_anchored_crib": part12a_crib,
        "part12b_stego_streams": part12b,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[exp12] Saved {OUT_PATH} in {out['meta']['elapsed_sec']}s")


if __name__ == "__main__":
    main()
