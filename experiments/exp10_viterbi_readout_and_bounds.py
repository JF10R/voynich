"""Experiment 10 (Wave 7): Apophenia-Calibrated Viterbi Lexicon Readout & Unicity Bounds.

1. Runs EM + Viterbi syllable decoding + held-out medieval lexicon word-segmentation DP
   identically across 4 streams:
     - POS_CTRL_G7        (planted encrypted Odd text -> recovery accuracy & snippets)
     - NEG_CTRL_G7_NULL   (zero-plaintext G7_NullScribe -> exact apophenia baseline)
     - SHUFFLED_ODD       (token-shuffled Voynich Odd control)
     - REAL_VOYNICH_ODD   (ZL & IT on f1v, f3v, f75v, f88v, f103v)
2. Sweeps the 4x4x3 (48-cell) Information-Theoretic Identifiability Envelope
   at Voynich scale (17k train / 17k test tokens) over:
     H in {1, 4, 8, 16} homophones/syllable x
     {static, obs_5state_seam, hidden_line_shift_17, hidden_word_autokey_17} x
     null_frac in {0.0, 0.25, 0.50}.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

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
    load_historical_words,
    load_ivtff,
    load_tokens_tsv,
    peel_skeleton,
)
from src.voynich_hmm import (
    SegmentBatch,
    build_segment_batch,
    eval_oos_gain,
    fit_emissions_em,
    viterbi_decode_batch,
)
from experiments.exp04_bimodal_scribe_benchmark import extract_subcorpus_layout
from experiments.exp07_g7_stateful_cipher_closure import (
    encrypt_planted_g7,
    simulate_g7_null,
    train_g7_even,
)
from experiments.exp08_homophonic_hmm_40corpora import (
    build_lang_markov,
    encode_voynich_granularity,
    strip_accents_base,
    universal_syllabify_word,
)

OUT_PATH = (Path(__file__).resolve().parents[1] / "experiments/exp10_results.json")
EXP08_PATH = (Path(__file__).resolve().parents[1] / "experiments/exp08_results.json")
TARGET_FOLIOS = {"f1v", "f3v", "f75v", "f88v", "f103v"}


def build_char_trigram_lm(words: list[str]) -> tuple[dict, float]:
    """Build add-0.1 smoothed character trigram model log2 P(c | c_{-2}, c_{-1})."""
    counts2: Counter[tuple[str, str]] = Counter()
    counts3: Counter[tuple[str, str, str]] = Counter()
    vocab = set()
    for w in words:
        bw = strip_accents_base(w)
        if not bw:
            continue
        pw = f"^^{bw}$"
        for c in pw:
            vocab.add(c)
        for i in range(len(pw) - 2):
            counts2[(pw[i], pw[i + 1])] += 1
            counts3[(pw[i], pw[i + 1], pw[i + 2])] += 1
    vsize = max(20, len(vocab))
    return (counts2, counts3, vsize), math.log2(1.0 / vsize)


def char_trigram_xent(lines_str: list[str], lm: tuple) -> float:
    counts2, counts3, vsize = lm
    tot_bits = 0.0
    tot_chars = 0
    for s in lines_str:
        pw = f"^^{s}$"
        for i in range(len(pw) - 2):
            ctx = (pw[i], pw[i + 1])
            tri = (pw[i], pw[i + 1], pw[i + 2])
            num = counts3.get(tri, 0) + 0.1
            den = counts2.get(ctx, 0) + 0.1 * vsize
            tot_bits += -math.log2(num / den)
            tot_chars += 1
    return round(tot_bits / max(1, tot_chars), 4)


def segment_dp_lexicon(syl_seq: list[str], lex_logp: dict[str, float]) -> dict:
    """Segment syllable list into held-out lexicon words (>=3 chars) maximizing log-likelihood."""
    n = len(syl_seq)
    dp = [-1e18] * (n + 1)
    back = [(-1, "") for _ in range(n + 1)]
    dp[0] = 0.0
    for i in range(n):
        if dp[i] < -1e17:
            continue
        # Fallback single unmatched syllable
        cand_unm = dp[i] - 8.5
        if cand_unm > dp[i + 1]:
            dp[i + 1] = cand_unm
            back[i + 1] = (i, syl_seq[i])
        # Word matches spanning 1..4 syllables
        cat = ""
        for j in range(i + 1, min(n + 1, i + 5)):
            cat += syl_seq[j - 1]
            if len(cat) >= 3 and cat in lex_logp:
                bonus = 2.0 if len(cat) >= 4 else 0.5
                score = dp[i] + lex_logp[cat] + bonus
                if score > dp[j]:
                    dp[j] = score
                    back[j] = (i, f"[{cat}]" if len(cat) >= 4 else cat)

    pieces = []
    pos = n
    ge4_chars = 0
    tot_chars = sum(len(s) for s in syl_seq)
    while pos > 0:
        prev_p, tok = back[pos]
        if tok.startswith("[") and tok.endswith("]"):
            w = tok[1:-1]
            ge4_chars += len(w)
        pieces.append(tok)
        pos = prev_p
    pieces.reverse()
    return {
        "text": " ".join(pieces),
        "raw_concat": "".join(syl_seq),
        "ge4_chars": ge4_chars,
        "tot_chars": tot_chars,
    }


def decode_stream_metrics(
    te_b: SegmentBatch,
    A_fwd: np.ndarray,
    pi: np.ndarray,
    B_learned: np.ndarray,
    top_syls: list[str],
    lex_logp: dict[str, float],
    char_lm: tuple,
    max_segs: int = 250,
) -> dict:
    sub = SegmentBatch(
        obs=te_b.obs[:max_segs],
        ctx=te_b.ctx[:max_segs],
        lengths=te_b.lengths[:max_segs],
        mask=te_b.mask[:max_segs],
    )
    paths = viterbi_decode_batch(sub, A_fwd, pi, B_learned)
    ge4 = 0
    tot_c = 0
    raw_lines = []
    samples = []
    for p in paths:
        syls = [top_syls[k] if k < len(top_syls) else "a" for k in p]
        seg = segment_dp_lexicon(syls, lex_logp)
        ge4 += seg["ge4_chars"]
        tot_c += seg["tot_chars"]
        raw_lines.append(seg["raw_concat"])
        if len(samples) < 4:
            samples.append(seg["text"])
    return {
        "ge4_lex_cov_pct": round(100.0 * ge4 / max(1, tot_c), 2),
        "char_trigram_xent": char_trigram_xent(raw_lines, char_lm),
        "samples": samples,
    }


def extract_target_folios_u1(corpus, target_pages: set[str], vmap: dict[str, int]) -> list[dict]:
    out = []
    for loc in corpus.loci:
        if loc.page not in target_pages or not loc.is_para:
            continue
        toks = [t.word for t in loc.tokens if "?" not in t.word and "@" not in t.word and "<" not in t.word]
        if len(toks) < 3:
            continue
        ids = []
        for i, w in enumerate(toks):
            sk = peel_skeleton(w, is_line_first=(i == 0), is_line_last=(i == len(toks) - 1))
            ids.append(vmap.get(f"{sk['core_skel']}|{sk['end_skel']}", 95))
        out.append({"page": loc.page, "line_no": loc.line_no, "raw": " ".join(toks), "ids": ids})
        if len(out) >= 40:
            break
    return out


def run_viterbi_readout_gate(
    zl, it, tsv_by_page: dict[str, list[str]], candidate_keys: list[str], rng: random.Random
) -> dict:
    zl_ev, zl_od = extract_subcorpus_layout(zl, "B")
    it_ev, it_od = extract_subcorpus_layout(it, "B")
    # Combine A+B for richer Even training + build target folio sample snippets
    g7_model = train_g7_even(zl_ev, tsv_by_page)

    neg_ev = simulate_g7_null(zl_ev, g7_model, rng)
    neg_od = simulate_g7_null(zl_od, g7_model, rng)

    zl_bdict = encode_voynich_granularity(zl_ev, zl_od)["U1_PeeledSyllable"]
    it_bdict = encode_voynich_granularity(it_ev, it_od)["U1_PeeledSyllable"]
    neg_bdict = encode_voynich_granularity(neg_ev, neg_od)["U1_PeeledSyllable"]

    # Build shuffled Odd batch
    np_rng = np.random.default_rng(77)
    sh_obs = zl_bdict["te"].obs.copy()
    flat = sh_obs[zl_bdict["te"].mask].copy()
    np_rng.shuffle(flat)
    sh_obs[zl_bdict["te"].mask] = flat
    shuf_odd_b = SegmentBatch(sh_obs, zl_bdict["te"].ctx, zl_bdict["te"].lengths, zl_bdict["te"].mask)

    # Also build vmap on ZL Even for specific showcase folios
    even_segs = [f"{peel_skeleton(w, is_line_first=(i==0), is_line_last=(i==len(ln['words'])-1))['core_skel']}|{peel_skeleton(w, is_line_first=(i==0), is_line_last=(i==len(ln['words'])-1))['end_skel']}"
                 for pg in zl_ev for ln in pg["lines"] for i, w in enumerate(ln["words"])]
    vmap = {k: i for i, (k, _) in enumerate(Counter(even_segs).most_common(95))}
    showcase_zl = extract_target_folios_u1(zl, TARGET_FOLIOS, vmap)

    results = {}
    for key in candidate_keys:
        words = load_historical_words(key, max_words=25000)
        even_w, odd_w = words[:12500], words[12500:]
        even_syls = [s for w in even_w for s in universal_syllabify_word(w, key)]
        odd_lex_cnt = Counter(strip_accents_base(w) for w in odd_w if len(strip_accents_base(w)) >= 3)
        tot_lex = sum(odd_lex_cnt.values()) + 1.0
        lex_logp = {w: math.log2(c / tot_lex) for w, c in odd_lex_cnt.items()}
        char_lm, _ = build_char_trigram_lm(even_w)

        K = 48
        cnt_s = Counter(even_syls)
        top_syls = [s for s, _ in cnt_s.most_common(K - 1)] + [cnt_s.most_common(1)[0][0]]
        A_fwd, _, pi = build_lang_markov(even_syls, K)

        # Positive Control: encrypt odd_w onto Odd layout using top_k_syls=48 (clean EM regime)
        lang_hint = "arabic" if key.startswith(("arabic", "hebrew")) else "latin"
        pos_ev = encrypt_planted_g7(even_w, lang_hint, zl_ev, g7_model, rng, top_k_syls=48)
        pos_od = encrypt_planted_g7(odd_w, lang_hint, zl_od, g7_model, rng, top_k_syls=48)
        pos_bdict = encode_voynich_granularity(pos_ev, pos_od)["U1_PeeledSyllable"]

        B_pos, _ = fit_emissions_em(pos_bdict["tr"], A_fwd, pi, V=96, C=1, n_iters=18, n_restarts=2, seed=5)
        B_neg, _ = fit_emissions_em(neg_bdict["tr"], A_fwd, pi, V=96, C=1, n_iters=18, n_restarts=2, seed=5)
        B_zl, _ = fit_emissions_em(zl_bdict["tr"], A_fwd, pi, V=96, C=1, n_iters=18, n_restarts=2, seed=5)
        B_it, _ = fit_emissions_em(it_bdict["tr"], A_fwd, pi, V=96, C=1, n_iters=18, n_restarts=2, seed=5)

        m_pos = decode_stream_metrics(pos_bdict["te"], A_fwd, pi, B_pos, top_syls, lex_logp, char_lm)
        m_neg = decode_stream_metrics(neg_bdict["te"], A_fwd, pi, B_neg, top_syls, lex_logp, char_lm)
        m_shuf = decode_stream_metrics(shuf_odd_b, A_fwd, pi, B_zl, top_syls, lex_logp, char_lm)
        m_zl = decode_stream_metrics(zl_bdict["te"], A_fwd, pi, B_zl, top_syls, lex_logp, char_lm)
        m_it = decode_stream_metrics(it_bdict["te"], A_fwd, pi, B_it, top_syls, lex_logp, char_lm)

        # True plaintext baseline reference (odd_w unencrypted)
        true_ref = " ".join(strip_accents_base(w) for w in odd_w[:40])

        # Decode 4 target folio lines with B_zl
        show_b = build_segment_batch([s["ids"] for s in showcase_zl[:6]], max_len=16)
        show_paths = viterbi_decode_batch(show_b, A_fwd, pi, B_zl)
        showcase_decoded = []
        for s_item, sp in zip(showcase_zl[:6], show_paths):
            syls = [top_syls[k] if k < len(top_syls) else "a" for k in sp]
            seg = segment_dp_lexicon(syls, lex_logp)
            showcase_decoded.append(
                {"folio": s_item["page"], "line": s_item["line_no"], "eva": s_item["raw"], "decoded": seg["text"]}
            )

        results[key] = {
            "POS_CTRL_G7": m_pos,
            "NEG_CTRL_G7_NULL": m_neg,
            "SHUFFLED_ODD": m_shuf,
            "REAL_VOYNICH_ZL": m_zl,
            "REAL_VOYNICH_IT": m_it,
            "odd_plaintext_ref_head": true_ref,
            "showcase_folios_zl": showcase_decoded,
        }
    return results


def run_unicity_envelope(latin_words: list[str]) -> list[dict]:
    """4x4x3 = 48-cell Information-Theoretic Unicity & Detectability Envelope at Voynich scale (17k/17k)."""
    syls = [s for w in latin_words for s in universal_syllabify_word(w, "latin_herbal_egerton747")]
    K = 48
    cnt = Counter(syls[:34000])
    top47 = [s for s, _ in cnt.most_common(47)]
    smap = {s: i for i, s in enumerate(top47)}
    syl_ids = [smap.get(s, 47) for s in syls[:36000]]
    A_fwd, A_rev, pi = build_lang_markov(syls[:17000], K)

    np_rng = np.random.default_rng(2026)
    cells = []
    for H in (1, 4, 8, 16):
        V_total = min(192, K * H + 8)
        for key_mode in ("static", "obs_5state_seam", "hidden_line_shift17", "hidden_autokey17"):
            for null_frac in (0.0, 0.25, 0.50):
                # Build synthetic 17k train / 17k test batches in segments of len 7..11
                C_ctx = 5 if key_mode == "obs_5state_seam" else 1

                def make_batch(start_idx: int, n_segs: int) -> SegmentBatch:
                    seqs_o, seqs_c = [], []
                    pos = start_idx
                    for l_idx in range(n_segs):
                        L = int(np_rng.integers(7, 12))
                        so, sc = [], []
                        prev_obs = 0
                        line_sh = (l_idx % 17)
                        for _ in range(L):
                            if np_rng.random() < null_frac:
                                tok = int(np_rng.integers(0, V_total))
                                ctx = (prev_obs % 5) if C_ctx == 5 else 0
                            else:
                                st = syl_ids[pos % len(syl_ids)]
                                pos += 1
                                h_off = int(np_rng.integers(0, H))
                                if key_mode == "static":
                                    ctx = 0
                                    tok = (st * H + h_off) % (V_total - 4)
                                elif key_mode == "obs_5state_seam":
                                    ctx = prev_obs % 5
                                    tok = (st * H + h_off + ctx * 3) % (V_total - 4)
                                elif key_mode == "hidden_line_shift17":
                                    ctx = 0
                                    tok = (st * H + h_off + line_sh * 5) % (V_total - 4)
                                else:  # hidden_autokey17
                                    ctx = 0
                                    tok = (st * H + h_off + (prev_obs % 17) * 7) % (V_total - 4)
                            so.append(tok)
                            sc.append(ctx)
                            prev_obs = tok
                        seqs_o.append(so)
                        seqs_c.append(sc)
                    return build_segment_batch(seqs_o, seqs_c, max_len=16)

                tr_b = make_batch(0, 1800)
                te_b = make_batch(18000, 1800)
                B_learned, _ = fit_emissions_em(tr_b, A_fwd, pi, V=V_total, C=C_ctx, n_iters=14, n_restarts=1, seed=11)
                gf, _, _ = eval_oos_gain(te_b, A_fwd, pi, B_learned)

                # Compare against 10 global Odd shuffles
                flat = te_b.obs[te_b.mask].copy()
                sgs = []
                for _ in range(10):
                    np_rng.shuffle(flat)
                    so = te_b.obs.copy()
                    so[te_b.mask] = flat
                    sgs.append(eval_oos_gain(SegmentBatch(so, te_b.ctx, te_b.lengths, te_b.mask), A_fwd, pi, B_learned)[0])
                m_sh, sd_sh = statistics.mean(sgs), max(1e-5, statistics.stdev(sgs))
                z_sh = (gf - m_sh) / sd_sh

                # Classification of frontier
                status = "DETECTABLE" if (gf > 0.005 and z_sh >= 3.5) else "SUB-THRESHOLD"
                cells.append(
                    {
                        "H": H,
                        "key_mode": key_mode,
                        "null_frac": null_frac,
                        "gain_oos_bits": round(gf, 5),
                        "z_vs_shuf": round(z_sh, 2),
                        "status": status,
                    }
                )
    return cells


def main() -> None:
    t0 = time.perf_counter()
    rng = random.Random(20261214)

    zl = load_ivtff(ZL_PATH)
    it = load_ivtff(IT_PATH)
    tsv_rows = load_tokens_tsv("standing_stem")
    tsv_by_page: dict[str, list[str]] = defaultdict(list)
    for r in tsv_rows:
        tsv_by_page[r["page"]].extend(pc for pc in r["layer"].split() if pc)

    cands = [
        "armenian_heratsi_fevers",
        "oldczech_herbar",
        "latin_herbal_egerton747",
        "northit_bologna_ricettario",
    ]

    print(f"[exp10] Running Viterbi readout gate on {cands}...", flush=True)
    readout = run_viterbi_readout_gate(zl, it, tsv_by_page, cands, rng)

    print("[exp10] Running 48-cell Unicity & Identifiability Envelope...", flush=True)
    latin_w = load_historical_words("latin_herbal_egerton747", max_words=25000)
    envelope = run_unicity_envelope(latin_w)

    out = {
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "viterbi_readout_gate": readout,
        "unicity_envelope_48cells": envelope,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Viterbi Lexicon Readout Gate (>=4-char coverage % | xent) ===")
    for k, d in readout.items():
        print(
            f"  {k:<28} POS={d['POS_CTRL_G7']['ge4_lex_cov_pct']}%({d['POS_CTRL_G7']['char_trigram_xent']}) "
            f"| NEG={d['NEG_CTRL_G7_NULL']['ge4_lex_cov_pct']}%({d['NEG_CTRL_G7_NULL']['char_trigram_xent']}) "
            f"| SHUF={d['SHUFFLED_ODD']['ge4_lex_cov_pct']}% "
            f"| ZL={d['REAL_VOYNICH_ZL']['ge4_lex_cov_pct']}%({d['REAL_VOYNICH_ZL']['char_trigram_xent']}) "
            f"| IT={d['REAL_VOYNICH_IT']['ge4_lex_cov_pct']}%({d['REAL_VOYNICH_IT']['char_trigram_xent']})"
        )
    det = [c for c in envelope if c["status"] == "DETECTABLE"]
    print(f"\n=== Unicity Envelope: {len(det)}/{len(envelope)} cells DETECTABLE (z>=3.5, gain>0.005) ===")


if __name__ == "__main__":
    main()
