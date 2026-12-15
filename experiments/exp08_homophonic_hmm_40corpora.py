"""Experiment 08 (Wave 6): 40-Corpus x 4-Granularity Homophonic HMM Decipherment Screen.

Tests 40 domain-matched historical plaintexts across 4 cipher granularities:
  U1_PeeledSyllable         (K=48, V=96, C=1): Peeled (core_skel, end_skel) vs CV+C? syllables.
  U2_CoreEnd_Letters        (K=24, V=96, C=2): Verbose slot-tagged (CORE, END) vs letters.
  U3_MedievalAbbrevStem     (K=48, V=96, C=1): Peeled (core_skel, end_skel) vs C1C2_finalclass stems.
  U4_SeamState_Polyalpha    (K=48, V=80, C=5): Semi-peeled tokens conditioned on prev-word end seam.

Mandatory 3-Control Crucible:
  1. POS_CTRL_G7: 4 corpora encrypted via G7_StatefulHomophonic + degradation sweep.
  2. NEG_CTRL_G7_NULL: Zero-plaintext G7_NullScribe evaluated against all 40x4 pairs.
  3. REAL VOYNICH (Even -> Odd): ZL_CurrierA, ZL_CurrierB, IT_CurrierA, IT_CurrierB, TSV_B,
     with directional arrow (fwd - bwd) and 20x Odd-shuffle z-scores on top-10 candidates.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import concurrent.futures
import json
import math
import random
import statistics
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")

from src.voynich_lib import (
    HISTORICAL_40_CORPORA,
    IT_PATH,
    ZL_PATH,
    is_clean_eva,
    load_historical_words,
    load_ivtff,
    load_tokens_tsv,
    peel_skeleton,
    split_parts,
)
from src.voynich_hmm import (
    SegmentBatch,
    build_segment_batch,
    eval_oos_gain,
    fit_emissions_em,
    forward_backward_batch,
)
from experiments.exp04_bimodal_scribe_benchmark import extract_subcorpus_layout
from experiments.exp07_g7_stateful_cipher_closure import (
    encrypt_planted_g7,
    simulate_g7_null,
    train_g7_even,
)

OUT_PATH = (Path(__file__).resolve().parents[1] / "experiments/exp08_results.json")

# Latin + Greek + Armenian vowels (base letters after NFD decomposition)
UNIV_VOWELS = set("aeiouyαεηιουωάέήίόύώἀἁἄἅἐἑἔἕἠἡἤἥἰἱἴἵὀὁὄὅὐὑὔὕὠὡώաեէըիոօ")
G_WORKERS = min(6, max(1, (os.cpu_count() or 4) - 2))


def strip_accents_base(w: str) -> str:
    nfd = unicodedata.normalize("NFD", w.lower())
    return "".join(c for c in nfd if unicodedata.category(c) != "Mn" and c.isalpha())


def universal_syllabify_word(w: str, key: str) -> list[str]:
    bw = strip_accents_base(w)
    if not bw:
        return []
    if key.startswith(("arabic", "hebrew")):
        if len(bw) <= 3:
            return [bw]
        chunks = [bw[i : i + 2] for i in range(0, len(bw) - 2, 2)]
        rem = bw[len(chunks) * 2 :]
        if rem:
            chunks.append(rem)
        return chunks

    n = len(bw)
    nuclei: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if bw[i] in UNIV_VOWELS:
            j = i + 1
            while j < n and bw[j] in UNIV_VOWELS:
                j += 1
            nuclei.append((i, j))
            i = j
        else:
            i += 1
    if len(nuclei) <= 1:
        return [bw]

    syls: list[str] = []
    start = 0
    for idx in range(len(nuclei) - 1):
        _, end_v = nuclei[idx]
        next_start_v, _ = nuclei[idx + 1]
        split_pos = end_v if (next_start_v - end_v) <= 1 else (end_v + 1)
        syls.append(bw[start:split_pos])
        start = split_pos
    syls.append(bw[start:])
    return [s for s in syls if s]


def contract_medieval_abbrev(w: str) -> str:
    """Contract word to first_2_consonants + '_' + final_char_class."""
    bw = strip_accents_base(w)
    if not bw:
        return "empty"
    cons = [c for c in bw if c not in UNIV_VOWELS]
    c_stem = "".join(cons[:2]) if cons else bw[:1]
    last = bw[-1]
    if last in ("a", "α", "ա"):
        fc = "a"
    elif last in ("e", "i", "y", "ε", "η", "ι", "ե", "է", "ի"):
        fc = "ei"
    elif last in ("o", "u", "ο", "ω", "ո", "օ"):
        fc = "ou"
    elif last in ("m", "n", "μ", "ν", "մ", "ն"):
        fc = "mn"
    elif last in ("l", "r", "λ", "ρ", "լ", "ր", "ռ"):
        fc = "lr"
    elif last in ("s", "z", "σ", "ς", "ζ", "ս", "զ"):
        fc = "sz"
    else:
        fc = "x"
    return f"{c_stem}_{fc}"


def build_lang_markov(stream: list[str], k_dim: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (A_fwd, A_rev, pi) for top (k_dim - 1) units + OTHER bucket."""
    cnt = Counter(stream)
    top = [u for u, _ in cnt.most_common(k_dim - 1)]
    umap = {u: i for i, u in enumerate(top)}
    other = k_dim - 1
    ids = np.array([umap.get(u, other) for u in stream], dtype=np.int64)
    counts = np.full((k_dim, k_dim), 0.25, dtype=np.float64)
    np.add.at(counts, (ids[:-1], ids[1:]), 1.0)
    A_fwd = counts / counts.sum(axis=1, keepdims=True)
    pi = np.bincount(ids, minlength=k_dim).astype(np.float64) + 0.25
    pi /= pi.sum()
    A_rev = ((pi[:, None] * A_fwd) / pi[None, :]).T
    A_rev /= A_rev.sum(axis=1, keepdims=True)
    return A_fwd, A_rev, pi


def build_corpus_models(key: str) -> dict:
    words = load_historical_words(key, max_words=25000)
    syls: list[str] = []
    lets: list[str] = []
    abbrevs: list[str] = []
    for w in words:
        syls.extend(universal_syllabify_word(w, key))
        bw = strip_accents_base(w)
        if bw:
            lets.extend(list(bw))
            abbrevs.append(contract_medieval_abbrev(bw))

    # Stats on contracted stems (echo & edit-1 neighbor excess)
    n_abb = len(abbrevs)
    obs_imm = sum(1 for i in range(n_abb - 1) if abbrevs[i] == abbrevs[i + 1])
    cnt_abb = Counter(abbrevs)
    p_rand_imm = sum((c / n_abb) ** 2 for c in cnt_abb.values()) if n_abb else 1e-6
    abb_imm_ratio = (obs_imm / max(1, n_abb - 1)) / max(1e-6, p_rand_imm)

    return {
        "U1_PeeledSyllable": build_lang_markov(syls[:35000], 48),
        "U2_CoreEnd_Letters": build_lang_markov(lets[:45000], 24),
        "U3_MedievalAbbrevStem": build_lang_markov(abbrevs[:25000], 48),
        "U4_SeamState_Polyalpha": build_lang_markov(syls[:35000], 48),
        "abbrev_imm_ratio": round(abb_imm_ratio, 3),
        "unique_abbrevs": len(cnt_abb),
    }


def _seam_state(prev_w: str | None) -> int:
    if prev_w is None:
        return 0
    ch = prev_w[-1]
    if ch == "y":
        return 1
    if ch == "n":
        return 2
    if ch in ("r", "s", "l"):
        return 3
    return 4


def _split_intra_line_segments(pages: list[dict]) -> list[list[str]]:
    segs: list[list[str]] = []
    for pg in pages:
        for ln in pg["lines"]:
            ws = ln["words"]
            bset = set(ln["break_after"])
            cur: list[str] = []
            for i, w in enumerate(ws):
                cur.append(w)
                if i in bset:
                    if len(cur) >= 2:
                        segs.append(cur)
                    cur = []
            if len(cur) >= 2:
                segs.append(cur)
    return segs


def encode_voynich_granularity(even_pgs: list[dict], odd_pgs: list[dict]) -> dict[str, dict]:
    """Encode Even (train) and Odd (test) page segments into U1..U4 dense SegmentBatches."""
    even_segs = _split_intra_line_segments(even_pgs)
    odd_segs = _split_intra_line_segments(odd_pgs)

    def extract_u13(segs: list[list[str]], is_first_col: bool = True):
        out = []
        for s in segs:
            seq = []
            for i, w in enumerate(s):
                sk = peel_skeleton(w, is_line_first=(i == 0 and is_first_col), is_line_last=(i == len(s) - 1))
                seq.append(f"{sk['core_skel']}|{sk['end_skel']}")
            out.append(seq)
        return out

    def extract_u2(segs: list[list[str]]):
        out_toks, out_ctxs = [], []
        for s in segs:
            toks, ctxs = [], []
            for i, w in enumerate(s):
                sk = peel_skeleton(w, is_line_first=(i == 0), is_line_last=(i == len(s) - 1))
                toks.append(f"0:{sk['core_skel']}")
                ctxs.append(0)
                if sk["end_skel"] and sk["end_skel"] != "-":
                    toks.append(f"1:{sk['end_skel']}")
                    ctxs.append(1)
            if len(toks) >= 2:
                out_toks.append(toks)
                out_ctxs.append(ctxs)
        return out_toks, out_ctxs

    def extract_u4(segs: list[list[str]]):
        out_toks, out_ctxs = [], []
        for s in segs:
            toks, ctxs = [], []
            for i, w in enumerate(s):
                pref, _, _ = split_parts(w)
                pcls = pref if pref in ("qo", "q", "o", "d", "y", "s") else "-"
                sk = peel_skeleton(w, is_line_first=False, is_line_last=(i == len(s) - 1))
                toks.append(f"{pcls}|{sk['core_skel']}|{sk['end_skel']}")
                ctxs.append(_seam_state(s[i - 1] if i > 0 else None))
            out_toks.append(toks)
            out_ctxs.append(ctxs)
        return out_toks, out_ctxs

    def to_batches(e_toks, o_toks, e_ctxs, o_ctxs, V_dim: int, max_len: int):
        cnt = Counter(t for s in e_toks for t in s)
        top = [t for t, _ in cnt.most_common(V_dim - 1)]
        vmap = {t: i for i, t in enumerate(top)}
        rare = V_dim - 1
        tr_b = build_segment_batch([[vmap.get(t, rare) for t in s] for s in e_toks], e_ctxs, max_len=max_len)
        te_b = build_segment_batch([[vmap.get(t, rare) for t in s] for s in o_toks], o_ctxs, max_len=max_len)
        return tr_b, te_b, V_dim

    e_u1, o_u1 = extract_u13(even_segs), extract_u13(odd_segs)
    u1_tr, u1_te, u1_V = to_batches(e_u1, o_u1, None, None, 96, 16)

    e_u2t, e_u2c = extract_u2(even_segs)
    o_u2t, o_u2c = extract_u2(odd_segs)
    u2_tr, u2_te, u2_V = to_batches(e_u2t, o_u2t, e_u2c, o_u2c, 96, 24)

    e_u4t, e_u4c = extract_u4(even_segs)
    o_u4t, o_u4c = extract_u4(odd_segs)
    u4_tr, u4_te, u4_V = to_batches(e_u4t, o_u4t, e_u4c, o_u4c, 80, 16)

    return {
        "U1_PeeledSyllable": {"tr": u1_tr, "te": u1_te, "V": u1_V, "C": 1, "K": 48},
        "U2_CoreEnd_Letters": {"tr": u2_tr, "te": u2_te, "V": u2_V, "C": 2, "K": 24},
        "U3_MedievalAbbrevStem": {"tr": u1_tr, "te": u1_te, "V": u1_V, "C": 1, "K": 48},
        "U4_SeamState_Polyalpha": {"tr": u4_tr, "te": u4_te, "V": u4_V, "C": 5, "K": 48},
    }


def encode_tsv_unglued_batches(zl_even: list[dict], zl_odd: list[dict], tsv_by_page: dict[str, list[str]]) -> dict:
    """Use tokens.tsv standing_stem unglued word stream segmented into 12-token chunks per page."""
    def page_segs(pgs):
        segs = []
        for pg in pgs:
            ws = tsv_by_page.get(pg["page"], [w for ln in pg["lines"] for w in ln["words"]])
            for st in range(0, len(ws), 12):
                chunk = ws[st : st + 12]
                if len(chunk) >= 2:
                    segs.append([f"{peel_skeleton(w)['core_skel']}|{peel_skeleton(w)['end_skel']}" for w in chunk])
        return segs

    e_toks, o_toks = page_segs(zl_even), page_segs(zl_odd)
    cnt = Counter(t for s in e_toks for t in s)
    vmap = {t: i for i, (t, _) in enumerate(cnt.most_common(95))}
    tr_b = build_segment_batch([[vmap.get(t, 95) for t in s] for s in e_toks], max_len=16)
    te_b = build_segment_batch([[vmap.get(t, 95) for t in s] for s in o_toks], max_len=16)
    return {
        "U1_PeeledSyllable": {"tr": tr_b, "te": te_b, "V": 96, "C": 1, "K": 48},
        "U3_MedievalAbbrevStem": {"tr": tr_b, "te": te_b, "V": 96, "C": 1, "K": 48},
    }


# Shared global state inside worker processes on Windows via initializer
_G_TARGET: dict | None = None
_G_MODELS: dict | None = None


def _init_worker(target_data: dict, corpus_models: dict) -> None:
    global _G_TARGET, _G_MODELS
    _G_TARGET = target_data
    _G_MODELS = corpus_models


def _eval_single_task(task: tuple[str, str, str, int]) -> dict:
    ds_name, gran, key, n_shuf = task
    assert _G_TARGET is not None and _G_MODELS is not None
    d = _G_TARGET[ds_name][gran]
    A_fwd, A_rev, pi = _G_MODELS[key][gran]
    tr_b: SegmentBatch = d["tr"]
    te_b: SegmentBatch = d["te"]
    V, C = d["V"], d["C"]

    B_fwd, _ = fit_emissions_em(tr_b, A_fwd, pi, V=V, C=C, n_iters=16, n_restarts=1, seed=2026)
    gain_fwd, ll_f, ll_i = eval_oos_gain(te_b, A_fwd, pi, B_fwd)

    res = {
        "ds": ds_name,
        "gran": gran,
        "key": key,
        "gain_fwd": round(gain_fwd, 5),
        "ll_trans": round(ll_f, 4),
        "ll_indep": round(ll_i, 4),
    }
    if n_shuf > 0:
        B_rev, _ = fit_emissions_em(tr_b, A_rev, pi, V=V, C=C, n_iters=16, n_restarts=1, seed=2026)
        gain_bwd, _, _ = eval_oos_gain(te_b, A_rev, pi, B_rev)
        # 20 global shuffles of Odd observations (preserving lengths & contexts)
        rng = np.random.default_rng(77)
        flat_o = te_b.obs[te_b.mask].copy()
        shuf_gains = []
        for _ in range(n_shuf):
            rng.shuffle(flat_o)
            so = te_b.obs.copy()
            so[te_b.mask] = flat_o
            sb = SegmentBatch(obs=so, ctx=te_b.ctx, lengths=te_b.lengths, mask=te_b.mask)
            sg, _, _ = eval_oos_gain(sb, A_fwd, pi, B_fwd)
            shuf_gains.append(sg)
        m_sh = statistics.mean(shuf_gains)
        sd_sh = max(1e-5, statistics.stdev(shuf_gains))
        res["gain_bwd"] = round(gain_bwd, 5)
        res["delta_dir"] = round(gain_fwd - gain_bwd, 5)
        res["shuf_mean"] = round(m_sh, 5)
        res["shuf_sd"] = round(sd_sh, 5)
        res["z_vs_shuf"] = round((gain_fwd - m_sh) / sd_sh, 2)
    return res


def run_pos_degradation_sweep(latin_words: list[str], g7_model: dict, zl_b_even: list[dict], zl_b_odd: list[dict], corpus_models: dict) -> list[dict]:
    """Sweep homophone count H in {4, 8, 16} + line-cyclic shift on Latin to map EM frontier."""
    syls = [s for w in latin_words for s in universal_syllabify_word(w, "latin_herbal_egerton747")]
    top_syls = [s for s, _ in Counter(syls).most_common(48)]
    bins = [ce for ce, _ in g7_model["core_end_cnt"].most_common(768)]
    A_fwd, A_rev, pi = corpus_models["latin_herbal_egerton747"]["U1_PeeledSyllable"]

    sweep_out = []
    for label, H_val, line_shift in [
        ("H4_static", 4, False),
        ("H8_static", 8, False),
        ("H16_static", 16, False),
        ("H4_line_shift17", 4, True),
    ]:
        rng = random.Random(900 + H_val + int(line_shift))
        # Build explicit H-homophone map
        s_map: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for idx, s in enumerate(top_syls):
            for h in range(H_val):
                s_map[s].append(bins[(idx + h * 48) % len(bins)])

        def make_pages(layout: list[dict], start_pos: int) -> list[dict]:
            pos = start_pos
            pgs = []
            for p_idx, pg in enumerate(layout):
                lns = []
                for l_idx, ln in enumerate(pg["lines"]):
                    ws = []
                    shift = ((p_idx * 7 + l_idx) % 4) if line_shift else 0
                    for _ in ln["words"]:
                        s = syls[pos % len(syls)]
                        pos += 1
                        cands = s_map.get(s, s_map[top_syls[0]])
                        if line_shift:
                            cs, es = cands[shift % len(cands)]
                        else:
                            cs, es = rng.choice(cands)
                        w = ("" if cs == "-" else cs) + ("" if es == "-" else es)
                        ws.append(w or "o")
                    lns.append({**ln, "words": ws})
                pgs.append({"page": pg["page"], "lines": lns})
            return pgs

        ev = make_pages(zl_b_even, 0)
        od = make_pages(zl_b_odd, 12000)
        bdict = encode_voynich_granularity(ev, od)["U1_PeeledSyllable"]
        tr_b, te_b = bdict["tr"], bdict["te"]
        B_fwd, _ = fit_emissions_em(tr_b, A_fwd, pi, V=bdict["V"], C=1, n_iters=18, n_restarts=2, seed=11)
        gf, _, _ = eval_oos_gain(te_b, A_fwd, pi, B_fwd)
        B_rev, _ = fit_emissions_em(tr_b, A_rev, pi, V=bdict["V"], C=1, n_iters=18, n_restarts=2, seed=11)
        gb, _, _ = eval_oos_gain(te_b, A_rev, pi, B_rev)

        np_rng = np.random.default_rng(77)
        flat_o = te_b.obs[te_b.mask].copy()
        sgs = []
        for _ in range(20):
            np_rng.shuffle(flat_o)
            so = te_b.obs.copy()
            so[te_b.mask] = flat_o
            sgs.append(eval_oos_gain(SegmentBatch(so, te_b.ctx, te_b.lengths, te_b.mask), A_fwd, pi, B_fwd)[0])
        m_sh, sd_sh = statistics.mean(sgs), max(1e-5, statistics.stdev(sgs))
        sweep_out.append(
            {
                "cell": label,
                "gain_fwd": round(gf, 4),
                "gain_bwd": round(gb, 4),
                "delta_dir": round(gf - gb, 4),
                "z_vs_shuf": round((gf - m_sh) / sd_sh, 2),
            }
        )
    return sweep_out


def main() -> None:
    t0 = time.perf_counter()
    rng = random.Random(20261214)

    print("[exp08] Loading ZL, IT, tokens.tsv, and 40 historical corpora...", flush=True)
    zl = load_ivtff(ZL_PATH)
    it = load_ivtff(IT_PATH)
    tsv_rows = load_tokens_tsv("standing_stem")
    tsv_by_page: dict[str, list[str]] = defaultdict(list)
    for r in tsv_rows:
        tsv_by_page[r["page"]].extend(pc for pc in r["layer"].split() if pc)

    corpus_models: dict[str, dict] = {}
    for key in HISTORICAL_40_CORPORA:
        corpus_models[key] = build_corpus_models(key)
    print(f"[exp08] Built 40x4 Markov models in {time.perf_counter()-t0:.2f}s", flush=True)

    zl_a_ev, zl_a_od = extract_subcorpus_layout(zl, "A")
    zl_b_ev, zl_b_od = extract_subcorpus_layout(zl, "B")
    it_a_ev, it_a_od = extract_subcorpus_layout(it, "A")
    it_b_ev, it_b_od = extract_subcorpus_layout(it, "B")

    g7_model = train_g7_even(zl_b_ev, tsv_by_page)
    neg_ev = simulate_g7_null(zl_b_ev, g7_model, rng)
    neg_od = simulate_g7_null(zl_b_od, g7_model, rng)

    datasets = {
        "NEG_CTRL_G7_NULL": encode_voynich_granularity(neg_ev, neg_od),
        "ZL_CurrierA": encode_voynich_granularity(zl_a_ev, zl_a_od),
        "ZL_CurrierB": encode_voynich_granularity(zl_b_ev, zl_b_od),
        "IT_CurrierA": encode_voynich_granularity(it_a_ev, it_a_od),
        "IT_CurrierB": encode_voynich_granularity(it_b_ev, it_b_od),
        "TSV_StandingStem_B": encode_tsv_unglued_batches(zl_b_ev, zl_b_od, tsv_by_page),
    }

    # Positive Controls (4 planted G7 corpora + degradation sweep)
    pos_keys = [
        ("northit_bologna_ricettario", "italian", 128),
        ("northit_bologna_ricettario", "italian", 48),
        ("latin_herbal_egerton747", "latin", 128),
        ("enhg_hortus_sanitatis", "german", 128),
        ("arabic_avicenna_qanun", "arabic", 128),
    ]
    pos_batches = {}
    for pkey, plang, tk in pos_keys:
        words = load_historical_words(pkey, max_words=25000)
        pe = encrypt_planted_g7(words, plang, zl_b_ev, g7_model, rng, top_k_syls=tk)
        po = encrypt_planted_g7(words, plang, zl_b_od, g7_model, rng, top_k_syls=tk)
        pos_batches[f"POS_{pkey}_k{tk}"] = encode_voynich_granularity(pe, po)

    latin_w = load_historical_words("latin_herbal_egerton747", max_words=25000)
    deg_sweep = run_pos_degradation_sweep(latin_w, g7_model, zl_b_ev, zl_b_odd := zl_b_od, corpus_models)
    print(f"[exp08] Degradation sweep done: {deg_sweep}", flush=True)

    # Combine datasets + pos_batches for parallel execution
    all_targets = {**datasets, **pos_batches}
    tasks_stage1: list[tuple[str, str, str, int]] = []
    for ds_name, grans in datasets.items():
        for gran in grans:
            for key in HISTORICAL_40_CORPORA:
                tasks_stage1.append((ds_name, gran, key, 0))
    for pkey, plang, tk in pos_keys:
        tasks_stage1.append((f"POS_{pkey}_k{tk}", "U1_PeeledSyllable", pkey, 20))

    print(f"[exp08] Launching {len(tasks_stage1)} Stage-1 EM fits on {G_WORKERS} workers...", flush=True)
    raw_results: list[dict] = []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=G_WORKERS, initializer=_init_worker, initargs=(all_targets, corpus_models)
    ) as pool:
        for res in pool.map(_eval_single_task, tasks_stage1, chunksize=8):
            raw_results.append(res)

    print(f"[exp08] Stage-1 finished at {time.perf_counter()-t0:.2f}s", flush=True)

    # Compute NEG_CTRL_G7_NULL ceilings per granularity
    null_stats: dict[str, dict] = {}
    for gran in ("U1_PeeledSyllable", "U2_CoreEnd_Letters", "U3_MedievalAbbrevStem", "U4_SeamState_Polyalpha"):
        vals = [r["gain_fwd"] for r in raw_results if r["ds"] == "NEG_CTRL_G7_NULL" and r["gran"] == gran]
        null_stats[gran] = {
            "mean": round(statistics.mean(vals), 5),
            "sd": round(max(1e-5, statistics.stdev(vals)), 5),
            "max": round(max(vals), 5),
            "min": round(min(vals), 5),
        }

    # Stage 2: Directional + 20x shuffle check on top-8 corpora per (real dataset, granularity)
    tasks_stage2: list[tuple[str, str, str, int]] = []
    by_ds_gran: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in raw_results:
        by_ds_gran[(r["ds"], r["gran"])].append(r)

    for (ds_name, gran), rows in by_ds_gran.items():
        if ds_name.startswith(("POS_", "NEG_")):
            continue
        rows.sort(key=lambda x: x["gain_fwd"], reverse=True)
        for row in rows[:8]:
            tasks_stage2.append((ds_name, gran, row["key"], 20))

    print(f"[exp08] Launching {len(tasks_stage2)} Stage-2 directional+shuffle checks...", flush=True)
    stage2_map: dict[tuple[str, str, str], dict] = {}
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=G_WORKERS, initializer=_init_worker, initargs=(all_targets, corpus_models)
    ) as pool:
        for res in pool.map(_eval_single_task, tasks_stage2, chunksize=4):
            ns = null_stats[res["gran"]]
            res["z_vs_g7null"] = round((res["gain_fwd"] - ns["mean"]) / max(1e-5, ns["sd"]), 2)
            res["beats_g7max"] = res["gain_fwd"] > ns["max"]
            res["passes_cell"] = (
                res["z_vs_shuf"] >= 3.5
                and res["z_vs_g7null"] >= 3.0
                and res["delta_dir"] > 0.0
                and res["beats_g7max"]
            )
            stage2_map[(res["ds"], res["gran"], res["key"])] = res

    # Check dual ZL + IT concordance
    survivors_dual: list[dict] = []
    for cur in ("CurrierA", "CurrierB"):
        for gran in ("U1_PeeledSyllable", "U2_CoreEnd_Letters", "U3_MedievalAbbrevStem", "U4_SeamState_Polyalpha"):
            for key in HISTORICAL_40_CORPORA:
                rz = stage2_map.get((f"ZL_{cur}", gran, key))
                ri = stage2_map.get((f"IT_{cur}", gran, key))
                if rz and ri and rz["passes_cell"] and ri["passes_cell"]:
                    survivors_dual.append({"currier": cur, "granularity": gran, "corpus": key, "ZL": rz, "IT": ri})

    pos_out = [r for r in raw_results if r["ds"].startswith("POS_")]
    summary_top: dict[str, dict] = {}
    for (ds_name, gran), rows in by_ds_gran.items():
        if ds_name.startswith(("POS_", "NEG_")):
            continue
        rows.sort(key=lambda x: x["gain_fwd"], reverse=True)
        top_enriched = [stage2_map.get((ds_name, gran, r["key"]), r) for r in rows[:8]]
        summary_top.setdefault(ds_name, {})[gran] = top_enriched

    abbrev_stats = {
        k: {
            "abbrev_imm_ratio": corpus_models[k]["abbrev_imm_ratio"],
            "unique_abbrevs": corpus_models[k]["unique_abbrevs"],
        }
        for k in HISTORICAL_40_CORPORA
    }

    out = {
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "pos_controls_g7": pos_out,
        "pos_degradation_sweep": deg_sweep,
        "neg_ctrl_g7_null_ceilings": null_stats,
        "dual_zl_it_survivors": survivors_dual,
        "top8_by_target_granularity": summary_top,
        "medieval_abbrev_stats_40corpora": abbrev_stats,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== POS_CTRL_G7 (Calibration) ===")
    for p in pos_out:
        print(f"  {p['ds']:<36} gain={p['gain_fwd']:+.4f} dir={p['delta_dir']:+.4f} z_shuf={p['z_vs_shuf']}")
    print("\n=== NEG_CTRL_G7_NULL Ceilings ===")
    for g, st in null_stats.items():
        print(f"  {g:<24} mean={st['mean']:+.5f} sd={st['sd']:.5f} max={st['max']:+.5f}")
    print(f"\n=== DUAL ZL+IT SURVIVORS: {len(survivors_dual)} ===")
    for s in survivors_dual:
        print(" ", s["currier"], s["granularity"], s["corpus"], s["ZL"]["gain_fwd"], s["IT"]["gain_fwd"])


if __name__ == "__main__":
    main()
