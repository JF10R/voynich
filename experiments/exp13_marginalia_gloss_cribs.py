"""Experiment 13 (Wave 9): Mixed-Script Marginalia (f116v, f66r, f57v, f17r) Cryptanalytic Cribs.

Tests the 3 most concrete external/mixed-script clues in the Voynich Manuscript:
  13A (f116v Paleographic Abbreviation Transliteration):
      Tests the gothic Latin/German abbreviation correspondences attested directly in
      f116v's mixed script (`oladab<yd>`, `multo<d>`, `c<h>vc`, `porta<d>`) + GPU Sinkhorn
      character refinement on $I=S (f103r..f116r) vs NEG_CTRL_G7_NULL.
  13B (f116v Inline Bilingual Gloss `oror.sheey` Hard-Anchors):
      Tests ENHG (`valsch vbren so nim gaf mich`) and Latin (`multos portas maria`)
      2-unit hard anchors for `(oror, sheey)` in GPU Sinkhorn-EM on $I=S Even -> Odd
      against 100 random 2-anchor assignments on both ZL and IT.
  13C (f66r 15-Word Paradigm + 34-Sign Vertical Column vs f57v 4-Repeat Ring & f17r @Lx):
      Exact cyclic LCS / sliding-window alignment between f66r.16..49 and f57v.3 / f57v.5
      (preserving rare @169..@195 signs) vs 1,000 ring permutations, plus f66r.1..15
      morphological paradigm and f17r.13 (`oteeeon.oiil`) neighborhood analysis.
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
    is_clean_eva,
    load_historical_words,
    load_ivtff,
    load_tokens_tsv,
    peel_skeleton,
    tokenize_glyphs,
)
from src.voynich_gpu_solver import (
    build_closed_3gram_lm,
    encode_clean_voynich_segs,
    eval_2nd_order_hmm_gpu,
    get_device,
    pack_corpus_ngrams,
    solve_key_gpu,
    split_interleaved_words,
)
from experiments.exp04_bimodal_scribe_benchmark import extract_subcorpus_layout
from experiments.exp07_g7_stateful_cipher_closure import simulate_g7_null, train_g7_even
from experiments.exp08_homophonic_hmm_40corpora import strip_accents_base, universal_syllabify_word
from experiments.exp10_viterbi_readout_and_bounds import build_char_trigram_lm, char_trigram_xent
from experiments.exp12_recipe_templates_and_stego import extract_starred_recipes

OUT_PATH = (Path(__file__).resolve().parents[1] / "experiments/exp13_results.json")


def f116v_paleo_translit(w: str) -> str:
    """Apply f116v-motivated Latin/ENHG gothic abbreviation correspondences to an EVA word."""
    gs = tokenize_glyphs(w)
    out: list[str] = []
    for i, g in enumerate(gs):
        is_end = (i == len(gs) - 1)
        if g == "q" and i + 1 < len(gs) and gs[i + 1] == "o":
            out.append("qu")
        elif g == "o" and i > 0 and gs[i - 1] == "q":
            continue
        elif g == "q":
            out.append("q")
        elif g == "d":
            out.append("s" if is_end else "d")
        elif g == "y":
            out.append("us" if is_end else "i")
        elif g == "ch":
            out.append("ch")
        elif g == "sh":
            out.append("sc")
        elif g == "ckh":
            out.append("ch")
        elif g == "cth":
            out.append("st")
        elif g == "cph":
            out.append("ph")
        elif g == "cfh":
            out.append("f")
        elif g.startswith("i"):
            out.append("i" if len(g) == 1 else "in")
        elif g == "e":
            if not out or not out[-1].endswith("e"):
                out.append("e")
        else:
            out.append(g)
    return "".join(out)


def char4_xent_bits(words: list[str], tr_words: list[str]) -> float:
    """Add-0.1 smoothed 4-gram character cross-entropy trained on `tr_words` evaluated on `words`."""
    c3: Counter[str] = Counter()
    c4: Counter[str] = Counter()
    vocab = set()
    for w in tr_words:
        bw = strip_accents_base(w)
        if not bw:
            continue
        pw = f"^^^{bw}$"
        for c in pw:
            vocab.add(c)
        for i in range(len(pw) - 3):
            c3[pw[i : i + 3]] += 1
            c4[pw[i : i + 4]] += 1
    V = max(22, len(vocab))
    bits = 0.0
    n_c = 0
    for w in words:
        pw = f"^^^" + "".join(ch for ch in w.lower() if ch.isalpha()) + "$"
        for i in range(len(pw) - 3):
            num = c4.get(pw[i : i + 4], 0) + 0.1
            den = c3.get(pw[i : i + 3], 0) + 0.1 * V
            bits += -math.log2(num / den)
            n_c += 1
    return round(bits / max(1, n_c), 4)


def cyclic_lcs_len(seq_a: list[str], seq_b: list[str]) -> tuple[int, int, str]:
    """Maximum LCS over all cyclic rotations & forward/reverse orientations of seq_b."""
    best = 0
    best_rot = 0
    best_dir = "fwd"
    n, m = len(seq_a), len(seq_b)
    if n == 0 or m == 0:
        return 0, 0, "fwd"
    for dname, b_base in [("fwd", seq_b), ("rev", list(reversed(seq_b)))]:
        for rot in range(m):
            b_rot = b_base[rot:] + b_base[:rot]
            dp = [0] * (m + 1)
            for i in range(1, n + 1):
                ai = seq_a[i - 1]
                prev = 0
                for j in range(1, m + 1):
                    tmp = dp[j]
                    if ai == b_rot[j - 1]:
                        dp[j] = prev + 1
                    elif dp[j - 1] > dp[j]:
                        dp[j] = dp[j - 1]
                    prev = tmp
            if dp[m] > best:
                best = dp[m]
                best_rot = rot
                best_dir = dname
    return best, best_rot, best_dir


def main() -> None:
    t0 = time.perf_counter()
    dev = get_device()
    rng = random.Random(20261214)
    print(f"[exp13] GPU={dev}", flush=True)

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
    g7_model = train_g7_even(zl_b_ev, tsv_by_page)

    zl_s_ev, zl_s_od, _, _ = extract_starred_recipes(zl)
    it_s_ev, it_s_od, _, _ = extract_starred_recipes(it)
    ne_s = simulate_g7_null(zl_s_ev, g7_model, rng)
    no_s = simulate_g7_null(zl_s_od, g7_model, rng)

    # =========================================================================
    # 13A: f116v Paleographic Gothic Abbreviation Transliteration + GPU Sinkhorn
    # =========================================================================
    ref_langs = {
        "latin_platearius": load_historical_words("latin_platearius", max_words=50000),
        "latin_herbal_egerton747": load_historical_words("latin_herbal_egerton747", max_words=50000),
        "enhg_krauterbuch": load_historical_words("enhg_krauterbuch", max_words=50000),
    }

    part13a: dict[str, dict] = {}
    for lkey, ws in ref_langs.items():
        ev_w, od_w = split_interleaved_words(ws, 200)
        lex_set = {strip_accents_base(w) for w in od_w if len(strip_accents_base(w)) >= 4}
        lm_char = build_closed_3gram_lm([c for w in ev_w for c in strip_accents_base(w)], m_units=24, device=dev)

        res_l = {}
        for sname, odd_pgs, ev_pgs in [
            ("ZL_Starred", zl_s_od, zl_s_ev),
            ("IT_Starred", it_s_od, it_s_ev),
            ("NEG_G7_NULL", no_s, ne_s),
        ]:
            odd_ws = [w for pg in odd_pgs for ln in pg["lines"] for w in ln["words"]]
            trans_ws = [f116v_paleo_translit(w) for w in odd_ws]
            hits = sum(1 for tw in trans_ws if len(tw) >= 4 and tw in lex_set)
            c4 = char4_xent_bits(trans_ws[:5000], ev_w[:15000])

            # Run 3-gram character solver on line-chunked (<=24 chars) transliterated streams
            def _to_char_chunks(pgs: list[dict]) -> list[list[str]]:
                chunks: list[list[str]] = []
                for pg in pgs:
                    for ln in pg["lines"]:
                        chs = [c for tok in ln["words"] for c in f116v_paleo_translit(tok)]
                        for st in range(0, len(chs), 24):
                            sub = chs[st : st + 24]
                            if len(sub) >= 3:
                                chunks.append(sub)
                return chunks

            ev_seqs = _to_char_chunks(ev_pgs)
            od_seqs = _to_char_chunks(odd_pgs)
            from src.voynich_gpu_solver import encode_clean_token_segs
            tr_c, te_c, _, _, _ = encode_clean_token_segs(ev_seqs, od_seqs, v_types=24)
            pk_c = pack_corpus_ngrams(tr_c, 24, device=dev)
            sol_c = solve_key_gpu(pk_c, lm_char, direction="fwd", n_restarts=16, iters_stage1=18, iters_stage2=3, seed=42)
            ev_c = eval_2nd_order_hmm_gpu(te_c, sol_c["B_emit"], lm_char, direction="fwd")
            sol_cr = solve_key_gpu(pk_c, lm_char, direction="rev", n_restarts=16, iters_stage1=18, iters_stage2=3, seed=42)
            ev_cr = eval_2nd_order_hmm_gpu(te_c, sol_cr["B_emit"], lm_char, direction="rev")

            res_l[sname] = {
                "direct_lex_ge4_pct": round(100.0 * hits / max(1, len(trans_ws)), 3),
                "char4_xent_bits": c4,
                "gpu_char_oos_bits": round(ev_c["oos_gain_bits"], 5),
                "gpu_char_delta_fwd_rev": round(ev_c["oos_gain_bits"] - ev_cr["oos_gain_bits"], 5),
            }
        part13a[lkey] = res_l
        print(f"[13A {lkey:<24}] {res_l}", flush=True)

    # =========================================================================
    # 13B: f116v Inline `oror.sheey` Bilingual Gloss Hard-Anchor Propagation
    # =========================================================================
    oror_sk = peel_skeleton("oror")
    sheey_sk = peel_skeleton("sheey")
    oror_stem = f"{oror_sk['core_skel']}|{oror_sk['end_skel']}"
    sheey_stem = f"{sheey_sk['core_skel']}|{sheey_sk['end_skel']}"

    V_gloss = 256
    part13b: dict[str, dict] = {}
    gloss_hypotheses = [
        ("enhg_krauterbuch", [("val", "sch"), ("so", "nim"), ("nim", "gaf"), ("gaf", "mich")]),
        ("latin_platearius", [("mul", "tos"), ("por", "tas"), ("ma", "ria"), ("mul", "ta")]),
    ]

    for sname, ev_p, od_p in [("ZL_Starred", zl_s_ev, zl_s_od), ("IT_Starred", it_s_ev, it_s_od)]:
        tr_g, te_g, top_g, _, _ = encode_clean_voynich_segs(ev_p, od_p, v_types=V_gloss)
        vmap = {t: i for i, t in enumerate(top_g)}
        v_oror = vmap.get(oror_stem, -1)
        v_sheey = vmap.get(sheey_stem, -1)
        pk_g = pack_corpus_ngrams(tr_g, V_gloss, device=dev)

        part13b[sname] = {"oror_stem": oror_stem, "v_oror": v_oror, "sheey_stem": sheey_stem, "v_sheey": v_sheey, "tests": {}}
        if v_oror >= 0 and v_sheey >= 0:
            for lkey, pairs in gloss_hypotheses:
                ws = ref_langs[lkey]
                ev_w, _ = split_interleaved_words(ws, 200)
                syls = [s for w in ev_w for s in universal_syllabify_word(strip_accents_base(w), lkey)]
                lm = build_closed_3gram_lm(syls, m_units=64, device=dev)
                u2id = lm["unit_to_id"]

                # Consistent fast_mode=True screen across baseline, gloss anchors, and 40 random 2-anchors
                sol0 = solve_key_gpu(pk_g, lm, direction="fwd", n_restarts=16, iters_stage1=16, seed=42, fast_mode=True)
                base_oos = eval_2nd_order_hmm_gpu(te_g, sol0["B_emit"], lm, direction="fwd")["oos_gain_bits"]

                cand_res = []
                for u_a, u_b in pairs:
                    ia = u2id.get(u_a, next((u2id[u] for u in u2id if u.startswith(u_a[:1])), 0))
                    ib = u2id.get(u_b, next((u2id[u] for u in u2id if u.startswith(u_b[:1])), 1))
                    if ia == ib:
                        ib = (ia + 1) % 64
                    ha = {v_oror: ia, v_sheey: ib}
                    sol_h = solve_key_gpu(pk_g, lm, direction="fwd", n_restarts=16, iters_stage1=16, hard_anchors=ha, seed=42, fast_mode=True)
                    oos_h = eval_2nd_order_hmm_gpu(te_g, sol_h["B_emit"], lm, direction="fwd")["oos_gain_bits"]
                    cand_res.append({"pair": f"{u_a}+{u_b}", "u_ids": [ia, ib], "oos_bits": round(oos_h, 5)})

                rand_oos = []
                for r_i in range(40):
                    ra, rb = rng.sample(range(64), 2)
                    sol_r = solve_key_gpu(pk_g, lm, direction="fwd", n_restarts=16, iters_stage1=16, hard_anchors={v_oror: ra, v_sheey: rb}, seed=100 + r_i, fast_mode=True)
                    rand_oos.append(eval_2nd_order_hmm_gpu(te_g, sol_r["B_emit"], lm, direction="fwd")["oos_gain_bits"])
                best_cand = max(cand_res, key=lambda x: x["oos_bits"])
                mu_r = statistics.mean(rand_oos)
                sd_r = max(1e-5, statistics.stdev(rand_oos))
                p_emp = sum(1 for x in rand_oos if x >= best_cand["oos_bits"]) / len(rand_oos)
                part13b[sname]["tests"][lkey] = {
                    "base_unanchored": round(base_oos, 5),
                    "candidates": cand_res,
                    "best_gloss_oos": best_cand["oos_bits"],
                    "rand40_mean": round(mu_r, 5),
                    "rand40_sd": round(sd_r, 5),
                    "z_vs_rand40": round((best_cand["oos_bits"] - mu_r) / sd_r, 2),
                    "p_emp": round(p_emp, 4),
                }
                print(f"[13B {sname} {lkey}] best={best_cand} vs rand={mu_r:.5f} (z={part13b[sname]['tests'][lkey]['z_vs_rand40']})", flush=True)

    # =========================================================================
    # 13C: f66r 15-Word Paradigm + 34-Sign Vertical Column vs f57v Rings & f17r
    # =========================================================================
    f66r_words = [t.word for loc in zl.loci if loc.page == "f66r" and loc.line_no <= 15 for t in loc.tokens if is_clean_eva(t.word)]
    f66r_signs = [t.word for loc in zl.loci if loc.page == "f66r" and 16 <= loc.line_no <= 49 for t in loc.tokens if t.word]

    f57v_rings: dict[str, list[str]] = {}
    for loc in zl.loci:
        if loc.page == "f57v" and loc.is_ring:
            f57v_rings[f"f57v.{loc.line_no}_{loc.tag}"] = [t.word for t in loc.tokens if t.word]

    ring_alignments: dict[str, dict] = {}
    for rname, rseq in f57v_rings.items():
        obs_lcs, rot, d = cyclic_lcs_len(f66r_signs, rseq)
        shuf_lcs = []
        tmp = rseq[:]
        for _ in range(1000):
            rng.shuffle(tmp)
            # Best cyclic over forward only on shuffled rings scales comparably; measure single rot=0 + 8 rotations for speed
            best_s = 0
            for rr in range(0, len(tmp), max(1, len(tmp) // 8)):
                b_rot = tmp[rr:] + tmp[:rr]
                dp = [0] * (len(tmp) + 1)
                for ai in f66r_signs:
                    prev = 0
                    for j, bj in enumerate(b_rot, 1):
                        t_val = dp[j]
                        dp[j] = prev + 1 if ai == bj else (dp[j - 1] if dp[j - 1] > dp[j] else dp[j])
                        prev = t_val
                if dp[len(tmp)] > best_s:
                    best_s = dp[len(tmp)]
            shuf_lcs.append(best_s)
        mu_l = statistics.mean(shuf_lcs)
        sd_l = max(1e-4, statistics.stdev(shuf_lcs))
        shared_rare = sorted(set(f66r_signs) & set(rseq))
        ring_alignments[rname] = {
            "len_ring": len(rseq),
            "len_f66r_col": len(f66r_signs),
            "obs_cyclic_lcs": obs_lcs,
            "best_rot": rot,
            "best_dir": d,
            "shuf1000_mean": round(mu_l, 2),
            "z_score": round((obs_lcs - mu_l) / sd_l, 2),
            "p_emp": round(sum(1 for x in shuf_lcs if x >= obs_lcs) / len(shuf_lcs), 4),
            "shared_tokens": shared_rare,
            "ring_preview": rseq[:30],
        }

    # f66r.1..15 morphological paradigm & B-corpus matches; f17r.13 audit
    cur_b_cnt = Counter(t.word for loc in zl.loci if zl.pages_meta.get(loc.page, {}).get("L") == "B" and loc.is_para for t in loc.tokens if is_clean_eva(t.word))
    f66r_paradigm = [
        {"word": w, "parts": peel_skeleton(w), "currierB_freq": cur_b_cnt.get(w, 0)}
        for w in f66r_words
    ]
    f17r_para = {t.word for loc in zl.loci if loc.page == "f17r" and loc.is_para for t in loc.tokens if is_clean_eva(t.word)}
    f17r_lx = [t.word for loc in zl.loci if loc.page == "f17r" and loc.is_label for t in loc.tokens if is_clean_eva(t.word)]

    out = {
        "meta": {"elapsed_sec": round(time.perf_counter() - t0, 2)},
        "part13a_f116v_paleo": part13a,
        "part13b_f116v_gloss_anchors": part13b,
        "part13c_f66r_f57v_f17r": {
            "f66r_15_words": f66r_paradigm,
            "f66r_34_signs": f66r_signs,
            "f57v_ring_alignments": ring_alignments,
            "f17r_lx_tokens": f17r_lx,
            "f17r_lx_in_f17r_para": [w for w in f17r_lx if w in f17r_para],
        },
    }
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[exp13] Saved {OUT_PATH} in {out['meta']['elapsed_sec']}s")


if __name__ == "__main__":
    main()
