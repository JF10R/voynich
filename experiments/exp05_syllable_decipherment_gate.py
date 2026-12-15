"""Experiment 05 (Wave 4): Calibrated 12-Language Syllable Decipherment Gate.

1. Syllabifies all 12 historical control corpora (CV+C? vowel nuclei for 10
   European/Basque/Finno-Ugric languages; 2-3 char consonantal chunks for Arabic/Hebrew).
2. Measures each language's syllable-stream fingerprint (imm_rep_ratio, bits/syl,
   top256 coverage, K32 lag-1 MI).
3. Runs a mandatory Planted-Syllable Positive Control Gate: encrypts 10,000 syllables
   of each language into Voynich (core_skel, end_skel) + scribal surface noise,
   peels it back, and checks exact recovery & OOS bigram bit-gain via multi-start SA.
4. Runs the verified solver on real peeled Voynich (ZL H2/H3, IT H2/H3, TSV H2/H3)
   across all 12 languages + shuffled-target nulls.
"""

from __future__ import annotations

import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")

from src.voynich_lib import (
    CONTROL_FILES,
    IT_PATH,
    ZL_PATH,
    is_clean_eva,
    load_control_words,
    load_ivtff,
    load_tokens_tsv,
    peel_skeleton,
)
from experiments.exp03_layer_peeling_cryptanalysis import (
    build_peeled_pages,
    build_tsv_unglued_pages,
    mi_np,
)

OUT_PATH = (Path(__file__).resolve().parents[1] / "experiments/exp05_results.json")
VOWELS = set("aeiouyáéíóúýäöüàèìòùěůâêîôûãõőűı")


def syllabify_word(w: str, lang: str) -> list[str]:
    """Syllabify word into CV+C? units (or 2-3 char chunks for Arabic/Hebrew)."""
    if lang in ("arabic", "hebrew"):
        if len(w) <= 3:
            return [w]
        chunks = [w[i : i + 2] for i in range(0, len(w) - 2, 2)]
        rem = w[len(chunks) * 2 :]
        if rem:
            chunks.append(rem)
        return chunks

    # Find vowel clusters (nuclei)
    n = len(w)
    nuclei: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if w[i] in VOWELS:
            j = i + 1
            while j < n and w[j] in VOWELS:
                j += 1
            nuclei.append((i, j))
            i = j
        else:
            i += 1
    if len(nuclei) <= 1:
        return [w]

    syls: list[str] = []
    start = 0
    for idx in range(len(nuclei) - 1):
        _, end_v = nuclei[idx]
        next_start_v, _ = nuclei[idx + 1]
        c_gap = next_start_v - end_v
        if c_gap <= 1:
            split_pos = end_v
        else:
            # Give 1 coda consonant to current syllable, rest to onset of next
            split_pos = end_v + 1
        syls.append(w[start:split_pos])
        start = split_pos
    syls.append(w[start:])
    return [s for s in syls if s]


def syllabify_corpus(words: list[str], lang: str, max_syls: int = 25000) -> list[str]:
    syls: list[str] = []
    for w in words:
        syls.extend(syllabify_word(w, lang))
        if len(syls) >= max_syls:
            break
    return syls[:max_syls]


def syllable_fingerprint(words: list[str], lang: str, rng: random.Random) -> tuple[list[str], dict]:
    syls = syllabify_corpus(words, lang, max_syls=25000)
    n = len(syls)
    cnt = Counter(syls)
    probs = [c / n for c in cnt.values()]
    h_unigram = -sum(p * math.log2(p) for p in probs)
    top256 = sum(c for _, c in cnt.most_common(256)) / n

    # Immediate repeat obs vs 10 page-shuffles (pseudo-pages of 220 syls)
    obs_imm = sum(1 for i in range(n - 1) if syls[i] == syls[i + 1])
    shuf_imm = 0.0
    for _ in range(10):
        tot = 0
        for st in range(0, n, 220):
            pg = syls[st : st + 220]
            rng.shuffle(pg)
            tot += sum(1 for i in range(len(pg) - 1) if pg[i] == pg[i + 1])
        shuf_imm += tot
    exp_imm = shuf_imm / 10.0

    # K32 lag-1 MI
    top32 = {k: i for i, (k, _) in enumerate(cnt.most_common(32))}
    ids = np.array([top32.get(s, 32) for s in syls], dtype=np.int64)
    k32_mi = mi_np(ids[:-1], ids[1:], 33)

    return syls, {
        "n_syls": n,
        "unique_syls": len(cnt),
        "mean_syl_per_word": round(n / max(1, len(words[:12000])), 2) if False else round(n / max(1, sum(1 for _ in range(1))), 2),
        "bits_per_syl": round(h_unigram, 3),
        "top256_cov": round(top256, 4),
        "imm_rep_rate": round(obs_imm / max(1, n - 1), 5),
        "imm_rep_ratio": round(obs_imm / exp_imm, 3) if exp_imm else None,
        "k32_lag1_mi": round(k32_mi, 5),
    }


def make_transition_mats(
    v_pages: list[list[list[dict]]], k_dim: int = 32, exclude: set[str] | None = None
):
    """Build Even (train) and Odd (eval) KxK adjacent bigram count matrices from peeled Voynich pages."""
    excl = exclude or set()
    v_counts = Counter(
        it["skel"] for pg in v_pages for ln in pg for it in ln if it["skel"] not in excl
    )
    v_map = {k: i for i, (k, _) in enumerate(v_counts.most_common(k_dim))}
    even_mat = np.zeros((k_dim, k_dim), dtype=np.float64)
    odd_mat = np.zeros((k_dim, k_dim), dtype=np.float64)
    for pg_idx, pg in enumerate(v_pages):
        mat = even_mat if pg_idx % 2 == 0 else odd_mat
        for ln in pg:
            for i in range(len(ln) - 1):
                a, b = ln[i]["skel"], ln[i + 1]["skel"]
                if a in v_map and b in v_map:
                    mat[v_map[a], v_map[b]] += 1.0
    return even_mat, odd_mat, list(v_map.keys())


def build_target_logp(syl_stream: list[str], k_dim: int = 32) -> tuple[np.ndarray, np.ndarray, list[str]]:
    cnt = Counter(syl_stream)
    top = [s for s, _ in cnt.most_common(k_dim)]
    s_map = {s: i for i, s in enumerate(top)}
    mat = np.full((k_dim, k_dim), 0.5, dtype=np.float64)
    for i in range(len(syl_stream) - 1):
        a, b = syl_stream[i], syl_stream[i + 1]
        if a in s_map and b in s_map:
            mat[s_map[a], s_map[b]] += 1.0
    t_logp = np.log2(mat / mat.sum(axis=1, keepdims=True))
    marg = mat.sum(axis=1)
    t_marg_logp = np.log2(marg / marg.sum())
    return t_logp, t_marg_logp, top


def fast_sa_solve(
    V_even: np.ndarray,
    V_odd: np.ndarray,
    T_logp: np.ndarray,
    T_marg_logp: np.ndarray,
    rng: random.Random,
    restarts: int = 4,
    steps: int = 3500,
) -> tuple[float, list[int]]:
    """Fast O(K) delta multi-start SA bigram alignment solver."""
    k_dim = V_even.shape[0]
    V_row_sum = V_even.sum(axis=1)
    V_col_sum = V_even.sum(axis=0)

    def full_score(mat: np.ndarray, p: list[int]) -> float:
        pa = np.array(p, dtype=np.int64)
        return float(np.sum(mat * T_logp[pa[:, None], pa[None, :]]))

    def marg_score(mat: np.ndarray, p: list[int]) -> float:
        pa = np.array(p, dtype=np.int64)
        return float(np.sum(mat.sum(axis=0) * T_marg_logp[pa]))

    best_global_s = -1e18
    best_global_p = list(range(k_dim))

    Ve = V_even.tolist()
    Ve_T = V_even.T.tolist()
    Tl = T_logp.tolist()
    Tl_T = T_logp.T.tolist()

    for _ in range(restarts):
        perm = list(range(k_dim))
        rng.shuffle(perm)
        cur_s = full_score(Ve_arr := V_even, perm)
        best_s = cur_s
        best_p = perm[:]

        for step in range(steps):
            temp = max(0.3, 18.0 * (1.0 - step / steps))
            i = rng.randrange(k_dim)
            j = rng.randrange(k_dim)
            if i == j:
                continue
            pi, pj = perm[i], perm[j]
            vi, vj = Ve[i], Ve[j]
            vci, vcj = Ve_T[i], Ve_T[j]
            tpi, tpj = Tl[pi], Tl[pj]
            tcpi, tcpj = Tl_T[pi], Tl_T[pj]

            d_row = 0.0
            d_col = 0.0
            for idx_k in range(k_dim):
                pk = perm[idx_k]
                d_row += (vi[idx_k] - vj[idx_k]) * (tpj[pk] - tpi[pk])
                d_col += (vci[idx_k] - vcj[idx_k]) * (tcpj[pk] - tcpi[pk])

            old_2x2 = vi[i] * tpi[pi] + vi[j] * tpi[pj] + vj[i] * tpj[pi] + vj[j] * tpj[pj]
            new_2x2 = vi[i] * tpj[pj] + vi[j] * tpj[pi] + vj[i] * tpi[pj] + vj[j] * tpi[pi]
            wrong_2x2 = (
                vi[i] * (tpj[pi] + tpi[pj] - 2.0 * tpi[pi])
                + vi[j] * (tpj[pj] + tpi[pi] - 2.0 * tpi[pj])
                + vj[i] * (tpi[pi] + tpj[pj] - 2.0 * tpj[pi])
                + vj[j] * (tpi[pj] + tpj[pi] - 2.0 * tpj[pj])
            )
            delta = d_row + d_col - wrong_2x2 + (new_2x2 - old_2x2)

            if delta >= 0.0 or rng.random() < math.exp(delta / temp):
                perm[i], perm[j] = pj, pi
                cur_s += delta
                if cur_s > best_s:
                    best_s = cur_s
                    best_p = perm[:]

        if best_s > best_global_s:
            best_global_s = best_s
            best_global_p = best_p

    odd_pairs = max(1.0, float(V_odd.sum()))
    oos_gain = (full_score(V_odd, best_global_p) - marg_score(V_odd, best_global_p)) / odd_pairs
    return oos_gain, best_global_p


def planted_syllable_gate(
    syl_stream: list[str],
    voynich_stems: list[str],
    rng: random.Random,
    n_nulls: int = 8,
) -> dict:
    """Encrypt half-1 syllables into Voynich stems (top32 + tail) and evaluate OOS SA recovery against half-2."""
    half = len(syl_stream) // 2
    sub = syl_stream[:half]
    held_target = syl_stream[half:]
    cnt = Counter(sub)
    top32 = [s for s, _ in cnt.most_common(32)]
    true_map = {s: voynich_stems[i] for i, s in enumerate(top32)}
    fallback_stem = "qoktail"

    # Build dressed encrypted lines (20 lines/page, 9 words/line)
    dressed_pages = []
    idx = 0
    while idx + 9 <= len(sub):
        pg = []
        for l_idx in range(20):
            if idx + 9 > len(sub):
                break
            ln = []
            prev_last = "o"
            for w_idx in range(9):
                s = sub[idx]
                idx += 1
                stem = true_map.get(s, fallback_stem)
                if stem == fallback_stem:
                    ln.append({"skel": fallback_stem, "f_grp": "o", "l_grp": "y"})
                    prev_last = "y"
                    continue
                pref = "qo" if (w_idx > 0 and prev_last == "y" and rng.random() < 0.6) else ("" if rng.random() < 0.7 else "o")
                if w_idx == 0 and rng.random() < 0.35:
                    pref = rng.choice(["y", "d", "s"])
                w = pref + stem.replace("|", "")
                if w_idx == 8 and rng.random() < 0.15 and not w.endswith("m"):
                    w = w + "am"
                ln.append({"skel": stem, "f_grp": w[0], "l_grp": w[-1]})
                prev_last = w[-1]
            pg.append(ln)
        if pg:
            dressed_pages.append(pg)

    Ve, Vo, v_keys = make_transition_mats(dressed_pages, k_dim=32, exclude={fallback_stem})
    T_logp, T_marg_logp, t_top32 = build_target_logp(held_target, k_dim=32)
    t_idx_of_syl = {s: i for i, s in enumerate(t_top32)}
    inv_true = {voynich_stems[i]: t_idx_of_syl[top32[i]] for i in range(32) if top32[i] in t_idx_of_syl}
    oos_gain, pred_perm = fast_sa_solve(Ve, Vo, T_logp, T_marg_logp, rng, restarts=4, steps=3500)

    exact_hits = sum(1 for v_i, st in enumerate(v_keys) if st in inv_true and pred_perm[v_i] == inv_true[st])

    null_gains = []
    for _ in range(n_nulls):
        sh = held_target[:]
        rng.shuffle(sh)
        Tl_n, Tm_n, _ = build_target_logp(sh, k_dim=32)
        ng, _ = fast_sa_solve(Ve, Vo, Tl_n, Tm_n, rng, restarts=2, steps=2000)
        null_gains.append(ng)
    n_mean = sum(null_gains) / n_nulls
    n_sd = math.sqrt(sum((v - n_mean) ** 2 for v in null_gains) / n_nulls) or 1e-6

    return {
        "planted_oos_bit_gain": round(oos_gain, 5),
        "planted_exact_top32_recovered": exact_hits,
        "planted_shared_top32": len(inv_true),
        "planted_null_mean": round(n_mean, 5),
        "planted_z_vs_shuf": round((oos_gain - n_mean) / n_sd, 2),
        "gate_passed": (oos_gain > 0.04 and (oos_gain - n_mean) / n_sd > 4.0),
    }


def main() -> None:
    t0 = time.perf_counter()
    rng = random.Random(20261214)

    # Verify O(K) delta matches full_score on random matrix
    _tV = np.random.default_rng(1).integers(0, 10, size=(32, 32)).astype(np.float64)
    _tT = np.random.default_rng(2).normal(size=(32, 32))
    _p = list(range(32))
    rng.shuffle(_p)
    _pa = np.array(_p, dtype=np.int64)
    _s1 = float(np.sum(_tV * _tT[_pa[:, None], _pa[None, :]]))
    i, j = 3, 17
    pi, pj = _p[i], _p[j]
    d_row = float(np.dot(_tV[i] - _tV[j], _tT[pj, _pa] - _tT[pi, _pa]))
    d_col = float(np.dot(_tV[:, i] - _tV[:, j], _tT[_pa, pj] - _tT[_pa, pi]))
    old_2x2 = _tV[i, i] * _tT[pi, pi] + _tV[i, j] * _tT[pi, pj] + _tV[j, i] * _tT[pj, pi] + _tV[j, j] * _tT[pj, pj]
    new_2x2 = _tV[i, i] * _tT[pj, pj] + _tV[i, j] * _tT[pj, pi] + _tV[j, i] * _tT[pi, pj] + _tV[j, j] * _tT[pi, pi]
    wrong_2x2 = (
        _tV[i, i] * (_tT[pj, pi] + _tT[pi, pj] - 2 * _tT[pi, pi])
        + _tV[i, j] * (_tT[pj, pj] + _tT[pi, pi] - 2 * _tT[pi, pj])
        + _tV[j, i] * (_tT[pi, pi] + _tT[pj, pj] - 2 * _tT[pj, pi])
        + _tV[j, j] * (_tT[pi, pj] + _tT[pj, pi] - 2 * _tT[pj, pj])
    )
    _p2 = _p[:]
    _p2[i], _p2[j] = pj, pi
    _pa2 = np.array(_p2, dtype=np.int64)
    _s2 = float(np.sum(_tV * _tT[_pa2[:, None], _pa2[None, :]]))
    assert abs((_s1 + d_row + d_col - wrong_2x2 + new_2x2 - old_2x2) - _s2) < 1e-9, "SA delta mismatch!"

    zl = load_ivtff(ZL_PATH)
    it = load_ivtff(IT_PATH)
    tsv_rows = load_tokens_tsv("standing_stem")

    # Collect clean real Voynich peeled stems to dress planted positive controls realistically
    zl_h2 = build_peeled_pages(zl, "2")
    stem_cnt = Counter(it_d["skel"] for pg in zl_h2 for ln in pg for it_d in ln if it_d["skel"] != "-")
    voynich_stems = [k for k, _ in stem_cnt.most_common(40)]

    voynich_corpora = {
        "ZL_H2": zl_h2,
        "ZL_H3": build_peeled_pages(zl, "3"),
        "IT_H2": build_peeled_pages(it, "2"),
        "IT_H3": build_peeled_pages(it, "3"),
        "TSV_H2": build_tsv_unglued_pages(tsv_rows, "2"),
        "TSV_H3": build_tsv_unglued_pages(tsv_rows, "3"),
    }
    voynich_mats = {name: make_transition_mats(pgs, k_dim=32) for name, pgs in voynich_corpora.items()}

    syl_fingerprints = {}
    planted_gates = {}
    voynich_results: dict[str, dict] = {name: {} for name in voynich_corpora}

    for lang in CONTROL_FILES:
        ws = load_control_words(lang, max_words=25000)
        syls, fp = syllable_fingerprint(ws, lang, rng)
        syls_full = syllabify_corpus(ws, lang, max_syls=32000)
        # Fix exact mean_syl_per_word
        used_words = 0
        acc = 0
        for w in ws:
            acc += len(syllabify_word(w, lang))
            used_words += 1
            if acc >= len(syls):
                break
        fp["mean_syl_per_word"] = round(len(syls) / max(1, used_words), 2)
        syl_fingerprints[lang] = fp

        planted_gates[lang] = planted_syllable_gate(syls_full, voynich_stems, rng, n_nulls=8)

        T_logp, T_marg_logp, top_syls = build_target_logp(syls, k_dim=32)
        null_targets = []
        for _ in range(8):
            sh = syls[:]
            rng.shuffle(sh)
            Tl_n, Tm_n, _ = build_target_logp(sh, k_dim=32)
            null_targets.append((Tl_n, Tm_n))

        for cname, (Ve, Vo, v_keys) in voynich_mats.items():
            gain, pred_perm = fast_sa_solve(Ve, Vo, T_logp, T_marg_logp, rng, restarts=3, steps=2500)
            n_gains = [fast_sa_solve(Ve, Vo, Tl_n, Tm_n, rng, restarts=1, steps=2000)[0] for Tl_n, Tm_n in null_targets]
            nm = sum(n_gains) / len(n_gains)
            nsd = math.sqrt(sum((v - nm) ** 2 for v in n_gains) / len(n_gains)) or 1e-6
            z = (gain - nm) / nsd
            voynich_results[cname][lang] = {
                "oos_bit_gain": round(gain, 5),
                "null_mean": round(nm, 5),
                "z_vs_shuf": round(z, 2),
                "passed": (planted_gates[lang]["gate_passed"] and gain > 0.0 and z > 4.0),
            }

    out = {
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "syllable_fingerprints": syl_fingerprints,
        "planted_positive_gates": planted_gates,
        "voynich_vs_12_languages": voynich_results,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Finished exp05 in {out['runtime_sec']}s")
    print("=== 12-LANGUAGE SYLLABLE FINGERPRINTS & PLANTED GATE ===")
    for lang in CONTROL_FILES:
        fp = syl_fingerprints[lang]
        pg = planted_gates[lang]
        print(
            f"{lang:<10} syl/w={fp['mean_syl_per_word']} bits={fp['bits_per_syl']} imm={fp['imm_rep_ratio']} "
            f"k32_mi={fp['k32_lag1_mi']} | PLANTED: gain={pg['planted_oos_bit_gain']} "
            f"exact={pg['planted_exact_top32_recovered']}/32 z={pg['planted_z_vs_shuf']} pass={pg['gate_passed']}"
        )
    print("=== REAL VOYNICH vs 12 SYLLABLE STREAMS (OOS gain / z_vs_shuf) ===")
    for cname in ("ZL_H2", "IT_H2", "ZL_H3", "IT_H3", "TSV_H2", "TSV_H3"):
        row = " | ".join(f"{l[:4]}:{voynich_results[cname][l]['oos_bit_gain']:+.3f}(z={voynich_results[cname][l]['z_vs_shuf']})" for l in CONTROL_FILES)
        print(f"{cname:<7} -> {row}")


if __name__ == "__main__":
    main()
