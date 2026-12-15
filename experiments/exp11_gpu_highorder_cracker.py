"""Experiment 11 (Wave 8): GPU Higher-Order (3-Gram) PT-MCMC + Sinkhorn-EM Cryptanalytic Screen.

Solves the 2 fatal weaknesses of exp08/exp10 (1st-order Markov too weak; unconstrained EM
collapsed onto "et et et"):
  - Hybrid CUDA PT-MCMC (3-gram cluster swaps + rank-neighbor swaps) + 2-Stage Sinkhorn-EM
    enforcing marginal OT balance (no collapse) and exact 2nd-order Forward/Viterbi evaluation.
  - Tier 1 (500 cells): 25 domain-matched historical languages x 2 granularities
    (Mode_S64_Syllable3g, Mode_W64_AbbrevWord3g) x 10 streams (Even train -> Odd eval).
  - Tier 2 (~40 deep cells): Top-2 languages per (stream, mode) + planted truth evaluated with
    full 2nd-order EM, symmetric reversed-LM (fwd - rev), Even-vs-Odd key_lift_z (300 perms),
    2nd-order Viterbi + held-out lexicon DP (ge4_pct), and target-folio line readouts.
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
    load_historical_words,
    load_ivtff,
    load_tokens_tsv,
    peel_skeleton,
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
from experiments.exp07_g7_stateful_cipher_closure import (
    encrypt_planted_g7,
    simulate_g7_null,
    train_g7_even,
)
from experiments.exp08_homophonic_hmm_40corpora import (
    contract_medieval_abbrev,
    strip_accents_base,
    universal_syllabify_word,
)
from experiments.exp10_viterbi_readout_and_bounds import (
    build_char_trigram_lm,
    char_trigram_xent,
    segment_dp_lexicon,
)

OUT_PATH = (Path(__file__).resolve().parents[1] / "experiments/exp11_results.json")
TARGET_FOLIOS = ("f1v", "f3v", "f75v", "f88v", "f103v")

LANG_25: tuple[str, ...] = (
    "latin_herbal_egerton747",
    "latin_trotula",
    "latin_platearius",
    "latin_astro_mscot",
    "northit_bologna_ricettario",
    "lombard_bonvesin",
    "venetian_brendano",
    "italian_herbal_crescenzi",
    "occitan_thesaur_pauvres",
    "french_menagier",
    "catalan_tirant",
    "castilian_macer_herbal",
    "castilian_lapidario_astro",
    "enhg_hortus_sanitatis",
    "enhg_iatromath_hausbuch",
    "enhg_krauterbuch",
    "oldczech_herbar",
    "oldczech_zenske_lekarstvi",
    "greek_dioscorides",
    "arabic_avicenna_qanun",
    "arabic_ibn_baytar_herbal",
    "hebrew_maimonides_astro",
    "armenian_heratsi_fevers",
    "hungarian_muncheni",
    "basque_gero",
)


def encode_tsv_unglued_clean(
    even_pgs: list[dict], odd_pgs: list[dict], tsv_by_page: dict[str, list[str]], v_types: int = 192
) -> tuple[list[list[int]], list[list[int]], list[str], float, float]:
    """Encode tokens.tsv unglued pieces_stem into clean OOV-gap 12-token chunks."""

    def _to_tok_segs(pgs: list[dict]) -> list[list[str]]:
        segs: list[list[str]] = []
        for pg in pgs:
            ws = tsv_by_page.get(pg["page"], [w for ln in pg["lines"] for w in ln["words"]])
            for st in range(0, len(ws), 12):
                chunk = ws[st : st + 12]
                if len(chunk) >= 2:
                    segs.append([f"{peel_skeleton(w)['core_skel']}|{peel_skeleton(w)['end_skel']}" for w in chunk])
        return segs

    return encode_clean_token_segs(_to_tok_segs(even_pgs), _to_tok_segs(odd_pgs), v_types=v_types)


def key_lift_convergence_z(
    B_even: np.ndarray,
    B_odd: np.ndarray,
    q: np.ndarray,
    p_v: np.ndarray,
    n_perm: int = 300,
    seed: int = 55,
) -> dict:
    """Column-centered log-lift cosine agreement between Even and Odd keys vs random state perms."""
    np_rng = np.random.default_rng(seed)
    Le = np.log2((B_even.T + 1e-4) / p_v[None, :])  # (M, V)
    Lo = np.log2((B_odd.T + 1e-4) / p_v[None, :])
    Le -= Le.mean(axis=0, keepdims=True)
    Lo -= Lo.mean(axis=0, keepdims=True)
    Le_u = Le / np.maximum(np.linalg.norm(Le, axis=1, keepdims=True), 1e-12)
    Lo_u = Lo / np.maximum(np.linalg.norm(Lo, axis=1, keepdims=True), 1e-12)

    M = q.shape[0]
    obs = float(np.sum(q * np.sum(Le_u * Lo_u, axis=1)))
    perms = [float(np.sum(q * np.sum(Le_u * Lo_u[np_rng.permutation(M)], axis=1))) for _ in range(n_perm)]
    mp = statistics.mean(perms)
    sdp = max(1e-6, statistics.stdev(perms))
    return {
        "key_lift_obs": round(obs, 4),
        "key_lift_null": round(mp, 4),
        "key_lift_z": round((obs - mp) / sdp, 2),
    }


def build_lexicon_and_charlm(words: list[str]) -> tuple[dict[str, float], tuple]:
    """Held-out >=3-char lexicon log-probs & character trigram LM (from odd-interleaved half)."""
    _, odd_w = split_interleaved_words(words, block_size=200)
    clean = [strip_accents_base(w) for w in odd_w]
    clean = [w for w in clean if w]
    cnt = Counter(w for w in clean if len(w) >= 3)
    tot = sum(cnt.values()) + 100.0
    lex_logp = {w: math.log((c + 0.5) / tot) for w, c in cnt.most_common(6000)}
    char_lm, _ = build_char_trigram_lm(clean[:15000])
    return lex_logp, char_lm


def decode_and_score(
    te_segs: list[list[int]],
    B_emit: np.ndarray,
    lm: dict,
    lex_logp: dict[str, float],
    char_lm: tuple,
    max_segs: int = 200,
) -> dict:
    """Decode first `max_segs` held-out segments via exact 2nd-order Viterbi + lexicon DP."""
    sub = [s for s in te_segs if sum(x >= 0 for x in s) >= 2][:max_segs]
    ev = eval_2nd_order_hmm_gpu(sub, B_emit, lm, direction="fwd", decode_viterbi=True)
    top_units = lm["top_units"]

    tot_ge4 = 0
    tot_chars = 0
    raw_lines: list[str] = []
    dp_snippets: list[str] = []
    for idx, path in enumerate(ev["viterbi_paths"]):
        units = [top_units[u] for u in path]
        dp = segment_dp_lexicon(units, lex_logp)
        tot_ge4 += dp["ge4_chars"]
        tot_chars += dp["tot_chars"]
        raw_lines.append(dp["raw_concat"])
        if idx < 4:
            dp_snippets.append(dp["text"][:140])

    return {
        "ge4_pct": round(100.0 * tot_ge4 / max(1, tot_chars), 2),
        "char3_xent_bits": char_trigram_xent(raw_lines, char_lm),
        "snippets": dp_snippets,
    }


def decode_target_folios(
    odd_pgs: list[dict],
    top_vocab: list[str],
    B_emit: np.ndarray,
    lm: dict,
    lex_logp: dict[str, float],
) -> dict[str, dict]:
    """Decode specific held-out Odd target folios (f1v, f3v, f75v, f88v, f103v) if present."""
    vmap = {t: i for i, t in enumerate(top_vocab)}
    res: dict[str, dict] = {}
    for pg in odd_pgs:
        if pg["page"] not in TARGET_FOLIOS:
            continue
        mapped = []
        for ln in pg["lines"]:
            ws = ln["words"]
            bset = set(ln["break_after"])
            cur = []
            for i, w in enumerate(ws):
                cur.append(w)
                if i in bset or i == len(ws) - 1:
                    if len(cur) >= 2:
                        ids = [
                            vmap.get(
                                f"{(sk := peel_skeleton(tok, is_line_first=(j == 0), is_line_last=(j == len(cur) - 1)))['core_skel']}|{sk['end_skel']}",
                                -1,
                            )
                            for j, tok in enumerate(cur)
                        ]
                        valid = [x for x in ids if x >= 0]
                        if len(valid) >= 2:
                            mapped.append(valid)
                    cur = []
        if not mapped:
            continue
        ev = eval_2nd_order_hmm_gpu(mapped[:12], B_emit, lm, direction="fwd", decode_viterbi=True)
        top_u = lm["top_units"]
        lines_out = []
        ge4, tot_c = 0, 0
        for path in ev["viterbi_paths"][:4]:
            dp = segment_dp_lexicon([top_u[u] for u in path], lex_logp)
            ge4 += dp["ge4_chars"]
            tot_c += dp["tot_chars"]
            lines_out.append(dp["text"][:140])
        res[pg["page"]] = {"ge4_pct": round(100.0 * ge4 / max(1, tot_c), 2), "lines": lines_out}
    return res


def main() -> None:
    t0 = time.perf_counter()
    dev = get_device()
    rng = random.Random(20261214)
    print(f"[exp11] Running on GPU={dev}", flush=True)

    zl = load_ivtff(ZL_PATH)
    it = load_ivtff(IT_PATH)
    tsv_rows = load_tokens_tsv("pieces_stem")
    tsv_by_page: dict[str, list[str]] = defaultdict(list)
    for r in tsv_rows:
        for pc in r["layer"].split():
            if pc:
                tsv_by_page[r["page"]].append(pc)

    zl_a_ev, zl_a_od = extract_subcorpus_layout(zl, "A")
    zl_b_ev, zl_b_od = extract_subcorpus_layout(zl, "B")
    it_a_ev, it_a_od = extract_subcorpus_layout(it, "A")
    it_b_ev, it_b_od = extract_subcorpus_layout(it, "B")

    g7_model = train_g7_even(zl_b_ev, tsv_by_page)

    # Load 25 historical corpora and build Mode_S64 & Mode_W64 3-gram LMs
    lang_words: dict[str, list[str]] = {}
    lms: dict[str, dict[str, dict]] = {"Mode_S64_Syllable3g": {}, "Mode_W64_AbbrevWord3g": {}}
    lex_cache: dict[str, tuple[dict[str, float], tuple]] = {}
    for k in LANG_25:
        ws = load_historical_words(k, max_words=50000)
        lang_words[k] = ws
        ev_w, _ = split_interleaved_words(ws, block_size=200)
        # Train LMs strictly on even-interleaved blocks so odd blocks stay unseen for controls & lexicon
        syls = [s for w in ev_w for s in universal_syllabify_word(strip_accents_base(w), k)]
        abbs = [contract_medieval_abbrev(strip_accents_base(w)) for w in ev_w if strip_accents_base(w)]
        lms["Mode_S64_Syllable3g"][k] = build_closed_3gram_lm(syls, m_units=64, device=dev)
        lms["Mode_W64_AbbrevWord3g"][k] = build_closed_3gram_lm(abbs, m_units=64, device=dev)
        lex_cache[k] = build_lexicon_and_charlm(ws)
    print(f"[exp11] Loaded 25 languages & 50 3-gram GPU LMs in {time.perf_counter()-t0:.1f}s", flush=True)

    V = 192
    streams: dict[str, dict] = {}

    # Positive Controls
    for pname, lkey, k_syl in [
        ("POS_G7_H3_LATIN_k64", "latin_herbal_egerton747", 64),
        ("POS_G7_H3_NORTHIT_k64", "northit_bologna_ricettario", 64),
    ]:
        ws = lang_words[lkey]
        ev_w, od_w = split_interleaved_words(ws, block_size=200)
        pe, _ = encrypt_planted_g7_hcap(
            ws, lkey, zl_b_ev, g7_model, rng, top_k_syls=k_syl, max_h=3, start_pos=0, stream_words=ev_w
        )
        po, planted_od = encrypt_planted_g7_hcap(
            ws, lkey, zl_b_od, g7_model, rng, top_k_syls=k_syl, max_h=3, start_pos=0, stream_words=od_w
        )
        tr_s, te_s, top_v, ce, co = encode_clean_voynich_segs(pe, po, v_types=V)
        streams[pname] = {
            "tr": tr_s,
            "te": te_s,
            "top_v": top_v,
            "cov": (round(ce, 3), round(co, 3)),
            "true_lang": lkey,
            "odd_pgs": po,
            "planted_od_segs": planted_od,
        }

    # Raw H~8..16 unicity stress test
    lat_ws = lang_words["latin_herbal_egerton747"]
    lat_ev, _ = split_interleaved_words(lat_ws, block_size=200)
    pe_raw = encrypt_planted_g7(lat_ev[:25000], "latin", zl_b_ev, g7_model, rng, top_k_syls=128)
    po_raw = encrypt_planted_g7(lat_ev[:25000], "latin", zl_b_od, g7_model, rng, top_k_syls=128)
    tr_r, te_r, top_r, ce_r, co_r = encode_clean_voynich_segs(pe_raw, po_raw, v_types=V)
    streams["POS_G7_RAW_LATIN_k128"] = {
        "tr": tr_r,
        "te": te_r,
        "top_v": top_r,
        "cov": (round(ce_r, 3), round(co_r, 3)),
        "true_lang": "latin_herbal_egerton747",
        "odd_pgs": po_raw,
    }

    # Real Voynich & Negative Controls
    for sname, ev_p, od_p in [
        ("ZL_CurrierA", zl_a_ev, zl_a_od),
        ("ZL_CurrierB", zl_b_ev, zl_b_od),
        ("IT_CurrierA", it_a_ev, it_a_od),
        ("IT_CurrierB", it_b_ev, it_b_od),
    ]:
        tr_s, te_s, top_v, ce, co = encode_clean_voynich_segs(ev_p, od_p, v_types=V)
        streams[sname] = {"tr": tr_s, "te": te_s, "top_v": top_v, "cov": (round(ce, 3), round(co, 3)), "odd_pgs": od_p}

    # TSV_Unglued_B (pieces_stem)
    tr_t, te_t, top_t, ce_t, co_t = encode_tsv_unglued_clean(zl_b_ev, zl_b_od, tsv_by_page, v_types=V)
    streams["TSV_Unglued_B"] = {"tr": tr_t, "te": te_t, "top_v": top_t, "cov": (round(ce_t, 3), round(co_t, 3)), "odd_pgs": zl_b_od}

    # NEG_CTRL_MARKOV_CORE from ZL_CurrierB
    mc_tr, mc_te = build_clean_markov_null_segs(streams["ZL_CurrierB"]["tr"], streams["ZL_CurrierB"]["te"], rng)
    streams["NEG_CTRL_MARKOV_CORE"] = {
        "tr": mc_tr,
        "te": mc_te,
        "top_v": streams["ZL_CurrierB"]["top_v"],
        "cov": streams["ZL_CurrierB"]["cov"],
        "odd_pgs": [],
    }

    # NEG_CTRL_G7_NULL
    ne = simulate_g7_null(zl_b_ev, g7_model, rng)
    no = simulate_g7_null(zl_b_od, g7_model, rng)
    tr_gn, te_gn, top_gn, ce_gn, co_gn = encode_clean_voynich_segs(ne, no, v_types=V)
    streams["NEG_CTRL_G7_NULL"] = {
        "tr": tr_gn,
        "te": te_gn,
        "top_v": top_gn,
        "cov": (round(ce_gn, 3), round(co_gn, 3)),
        "odd_pgs": no,
    }

    # Pack training & test corpora on GPU once
    for sdata in streams.values():
        sdata["pk_tr"] = pack_corpus_ngrams(sdata["tr"], V, device=dev)
        sdata["pk_te"] = pack_corpus_ngrams(sdata["te"], V, device=dev)

    # TIER 1: 500-cell GPU screen
    tier1: dict[str, dict[str, dict[str, float]]] = {}
    for sname, sdata in streams.items():
        t_s = time.perf_counter()
        tier1[sname] = {}
        for mname, m_lms in lms.items():
            scores = {}
            for k in LANG_25:
                lm = m_lms[k]
                sol = solve_key_gpu(
                    sdata["pk_tr"], lm, direction="fwd", n_restarts=12, iters_stage1=16, iters_stage2=1, seed=42, fast_mode=True
                )
                ev = eval_2nd_order_hmm_gpu(sdata["te"], sol["B_emit"], lm, direction="fwd", decode_viterbi=False)
                scores[k] = round(ev["oos_gain_bits"], 5)
            ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            tier1[sname][mname] = dict(ranked)
        top_s64 = next(iter(tier1[sname]["Mode_S64_Syllable3g"].items()))
        top_w64 = next(iter(tier1[sname]["Mode_W64_AbbrevWord3g"].items()))
        print(
            f"[Tier1 {sname:<22}] {time.perf_counter()-t_s:.1f}s | S64 top={top_s64[0]}({top_s64[1]:+.4f}) | W64 top={top_w64[0]}({top_w64[1]:+.4f})",
            flush=True,
        )

    # TIER 2: Full deep audit on Top-2 per (stream, mode) + true planted language
    tier2: dict[str, dict[str, list[dict]]] = {}
    for sname, sdata in streams.items():
        t_s = time.perf_counter()
        tier2[sname] = {}
        pk_tr = sdata["pk_tr"]
        pk_te = sdata["pk_te"]
        for mname, m_lms in lms.items():
            ranked_keys = list(tier1[sname][mname].keys())
            pick = ranked_keys[:2]
            tl = sdata.get("true_lang")
            if tl and tl not in pick and mname == "Mode_S64_Syllable3g":
                pick.append(tl)

            rows = []
            for k in pick:
                lm = m_lms[k]
                sol_f = solve_key_gpu(pk_tr, lm, direction="fwd", n_restarts=20, iters_stage1=20, iters_stage2=4, seed=42, fast_mode=False)
                ev_f = eval_2nd_order_hmm_gpu(sdata["te"], sol_f["B_emit"], lm, direction="fwd", decode_viterbi=False)

                sol_r = solve_key_gpu(pk_tr, lm, direction="rev", n_restarts=20, iters_stage1=20, iters_stage2=4, seed=42, fast_mode=False)
                ev_r = eval_2nd_order_hmm_gpu(sdata["te"], sol_r["B_emit"], lm, direction="rev", decode_viterbi=False)

                sol_odd = solve_key_gpu(pk_te, lm, direction="fwd", n_restarts=20, iters_stage1=20, iters_stage2=4, seed=43, fast_mode=False)
                lift = key_lift_convergence_z(sol_f["B_emit"], sol_odd["B_emit"], lm["q_np"], pk_tr["p_v_np"], n_perm=300)

                lex_logp, char_lm = lex_cache[k]
                dec = decode_and_score(sdata["te"], sol_f["B_emit"], lm, lex_logp, char_lm, max_segs=180)
                tfolios = (
                    decode_target_folios(sdata["odd_pgs"], sdata["top_v"], sol_f["B_emit"], lm, lex_logp)
                    if sname in ("ZL_CurrierA", "ZL_CurrierB", "IT_CurrierA", "IT_CurrierB")
                    else {}
                )

                # Planted exact syllable accuracy on POS_G7_H3
                planted_acc = None
                if "planted_od_segs" in sdata and mname == "Mode_S64_Syllable3g" and k == tl:
                    paired = [
                        (sv, ps)
                        for sv, ps in zip(sdata["te"][:300], sdata["planted_od_segs"][:300])
                        if sum(x >= 0 for x in sv) >= 2 and len(sv) == len(ps)
                    ]
                    if paired:
                        ev_p = eval_2nd_order_hmm_gpu(
                            [sv for sv, _ in paired], sol_f["B_emit"], lm, direction="fwd", decode_viterbi=True
                        )
                        top_u = lm["top_units"]
                        hits, tot_u = 0, 0
                        for (seg_v, pl_s), vit in zip(paired, ev_p["viterbi_paths"]):
                            pos_nonneg = [idx for idx, x in enumerate(seg_v) if x >= 0]
                            if len(pos_nonneg) == len(vit):
                                for j_idx, u_id in zip(pos_nonneg, vit):
                                    if top_u[u_id] == pl_s[j_idx]:
                                        hits += 1
                                    tot_u += 1
                        planted_acc = round(hits / max(1, tot_u), 4) if tot_u else None

                rows.append(
                    {
                        "lang": k,
                        "rank_tier1": ranked_keys.index(k) + 1,
                        "train_gain": round(sol_f["train_obj"], 5),
                        "fwd_oos_gain": round(ev_f["oos_gain_bits"], 5),
                        "rev_oos_gain": round(ev_r["oos_gain_bits"], 5),
                        "delta_fwd_rev": round(ev_f["oos_gain_bits"] - ev_r["oos_gain_bits"], 5),
                        **lift,
                        "lex_ge4_pct": dec["ge4_pct"],
                        "char3_xent_bits": dec["char3_xent_bits"],
                        "snippets": dec["snippets"],
                        "target_folios": tfolios,
                        "planted_syl_acc": planted_acc,
                    }
                )
            tier2[sname][mname] = rows
        print(f"[Tier2 {sname:<22}] done in {time.perf_counter()-t_s:.1f}s", flush=True)

    out = {
        "meta": {"device": str(dev), "V": V, "M": 64, "elapsed_sec": round(time.perf_counter() - t0, 2)},
        "stream_cov": {s: streams[s]["cov"] for s in streams},
        "tier1": tier1,
        "tier2": tier2,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[exp11] Saved {OUT_PATH} in {out['meta']['elapsed_sec']}s")
    print("\n=== TIER 2 SUMMARY (Mode_S64_Syllable3g, Top-1) ===")
    for sname in streams:
        r0 = tier2[sname]["Mode_S64_Syllable3g"][0]
        print(
            f"{sname:<22} | {r0['lang']:<26} fwd={r0['fwd_oos_gain']:+.4f} rev={r0['rev_oos_gain']:+.4f} "
            f"delta={r0['delta_fwd_rev']:+.4f} lift_z={r0['key_lift_z']:+.2f} ge4={r0['lex_ge4_pct']}% pl_acc={r0['planted_syl_acc']}"
        )


if __name__ == "__main__":
    main()
