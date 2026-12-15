"""Experiment 02 (Wave 1): Rarity-Stratified Repetition, Edit-1 Echo & Boundary Forensics.

Runs across BOTH ZL3b-n and IT2a-n (plus ZL strict '.'-only spaces) and all 12
historical control languages:
  Part A: Immediate repeats (overall, by rarity tier R1..R4, by section), same-line
          near-repeats (d=2..6) on rare R1 (2..5) words, adjacent edit-distance 1-2
          echo vs within-page shuffles, and top Section S repeats.
  Part B: Morphological anatomy (prefix/core/ending/#e/closure endings) at line_first,
          mid_line, pre_break, post_break, and full_line_last across Hands 1, 2, 3,
          plus stratified q-initial / -y->q- mystery test.
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")

from src.voynich_lib import (
    CONTROL_FILES,
    IT_PATH,
    ZL_PATH,
    Corpus,
    fast_edit_le2,
    is_clean_eva,
    load_control_words,
    load_ivtff,
    split_parts,
)

OUT_PATH = (Path(__file__).resolve().parents[1] / "experiments/exp02_results.json")
CLOSURE_ENDINGS = {"am", "om", "ly", "ry", "al", "ar", "ol", "or"}


def rarity_tier(freq: int) -> str:
    if freq == 1:
        return "R0_hapax"
    if freq <= 5:
        return "R1_2_5"
    if freq <= 25:
        return "R2_6_25"
    if freq <= 100:
        return "R3_26_100"
    return "R4_gt100"


def corpus_to_pages_lines(corpus: Corpus, merge_commas: bool = False) -> list[dict]:
    """Extract paragraph lines grouped with metadata; optionally glue ',' separators."""
    pages_map: dict[str, dict] = {}
    for p in corpus.page_order:
        meta = corpus.pages_meta[p]
        pages_map[p] = {
            "page": p,
            "sec": meta.get("I", "?"),
            "hand": meta.get("H", "?"),
            "lang": meta.get("L", "?"),
            "lines": [],  # list of list[str]
        }

    for loc in corpus.loci:
        if not loc.is_para:
            continue
        if not merge_commas:
            ws = [t.word for t in loc.tokens if is_clean_eva(t.word)]
            if ws:
                pages_map[loc.page]["lines"].append(ws)
        else:
            ws: list[str] = []
            for t in loc.tokens:
                if not is_clean_eva(t.word):
                    continue
                if t.sep_before == "," and ws:
                    ws[-1] = ws[-1] + t.word
                else:
                    ws.append(t.word)
            if ws:
                pages_map[loc.page]["lines"].append(ws)
    return [pages_map[p] for p in corpus.page_order if pages_map[p]["lines"]]


def control_to_pages(words: list[str], lines_per_page: int = 20, words_per_line: int = 9) -> list[dict]:
    pages = []
    idx = 0
    pid = 0
    n = len(words)
    while idx + words_per_line <= n:
        lines = []
        for _ in range(lines_per_page):
            if idx + words_per_line > n:
                break
            lines.append(words[idx : idx + words_per_line])
            idx += words_per_line
        if lines:
            pages.append({"page": f"p{pid}", "sec": "CTRL", "hand": "C", "lang": "C", "lines": lines})
            pid += 1
    return pages


def analyze_repetition_part_a(
    pages: list[dict], rng: random.Random, shuffles: int = 120, include_sections: bool = False
) -> dict:
    """Measure immediate repeats, tier R1..R4 repeats, rare d=2..6 echo, and adjacent edit<=2."""
    all_words = [w for pg in pages for ln in pg["lines"] for w in ln]
    freq = Counter(all_words)
    vocab = sorted(freq.keys())
    wid = {w: i for i, w in enumerate(vocab)}
    tiers = [rarity_tier(freq[w]) for w in vocab]

    # Precompute edit<=2 pairs among observed adjacent distinct pairs for fast shuffle reuse
    edit_cache: dict[tuple[int, int], bool] = {}

    def is_edit12(a_id: int, b_id: int) -> bool:
        if a_id == b_id:
            return False
        key = (a_id, b_id) if a_id < b_id else (b_id, a_id)
        res = edit_cache.get(key)
        if res is None:
            res = fast_edit_le2(vocab[a_id], vocab[b_id]) <= 2
            edit_cache[key] = res
        return res

    # Encode pages as integer lines
    enc_pages = []
    for pg in pages:
        enc_lines = [[wid[w] for w in ln] for ln in pg["lines"]]
        flat = [x for ln in enc_lines for x in ln]
        enc_pages.append({"sec": pg["sec"], "lines": enc_lines, "flat": flat, "lengths": [len(ln) for ln in enc_lines]})

    # Observed counts
    obs_imm_total = 0
    obs_adj_pairs = 0
    obs_edit12 = 0
    obs_imm_tier: Counter[str] = Counter()
    obs_imm_sec: Counter[str] = Counter()
    obs_pairs_sec: Counter[str] = Counter()
    obs_r1_near26 = 0
    obs_r1_near26_pairs = 0
    sec_s_dups: Counter[str] = Counter()

    for pg in enc_pages:
        sec = pg["sec"]
        for ln in pg["lines"]:
            L = len(ln)
            for i in range(L - 1):
                a, b = ln[i], ln[i + 1]
                obs_adj_pairs += 1
                obs_pairs_sec[sec] += 1
                if a == b:
                    obs_imm_total += 1
                    obs_imm_tier[tiers[a]] += 1
                    obs_imm_sec[sec] += 1
                    if sec == "S":
                        sec_s_dups[vocab[a]] += 1
                elif is_edit12(a, b):
                    obs_edit12 += 1
            # Same-line near-repeats d=2..6 on R1 (freq 2..5)
            for i in range(L):
                a = ln[i]
                is_r1 = tiers[a] == "R1_2_5"
                for d in range(2, min(7, L - i)):
                    if is_r1:
                        obs_r1_near26_pairs += 1
                        if ln[i + d] == a:
                            obs_r1_near26 += 1

    # Within-page shuffles
    null_imm_total = 0.0
    null_edit12 = 0.0
    null_imm_tier: Counter[str] = Counter()
    null_imm_sec: Counter[str] = Counter()
    null_r1_near26 = 0.0

    for _ in range(shuffles):
        for pg in enc_pages:
            sec = pg["sec"]
            flat = pg["flat"][:]
            rng.shuffle(flat)
            pos = 0
            for L in pg["lengths"]:
                ln = flat[pos : pos + L]
                pos += L
                for i in range(L - 1):
                    a, b = ln[i], ln[i + 1]
                    if a == b:
                        null_imm_total += 1
                        null_imm_tier[tiers[a]] += 1
                        null_imm_sec[sec] += 1
                    elif is_edit12(a, b):
                        null_edit12 += 1
                for i in range(L):
                    a = ln[i]
                    if tiers[a] == "R1_2_5":
                        for d in range(2, min(7, L - i)):
                            if ln[i + d] == a:
                                null_r1_near26 += 1

    # Book-wide shuffle for R1 near2..6 (separates page clustering from line-local echo)
    book_r1_near26 = 0.0
    book_flat = [x for pg in enc_pages for x in pg["flat"]]
    all_lengths = [L for pg in enc_pages for L in pg["lengths"]]
    book_trials = min(40, shuffles)
    for _ in range(book_trials):
        rng.shuffle(book_flat)
        pos = 0
        for L in all_lengths:
            ln = book_flat[pos : pos + L]
            pos += L
            for i in range(L):
                a = ln[i]
                if tiers[a] == "R1_2_5":
                    for d in range(2, min(7, L - i)):
                        if ln[i + d] == a:
                            book_r1_near26 += 1

    exp_imm = null_imm_total / shuffles
    exp_edit = null_edit12 / shuffles
    exp_r1_page = null_r1_near26 / shuffles
    exp_r1_book = book_r1_near26 / book_trials

    res = {
        "tokens": len(all_words),
        "types": len(vocab),
        "adj_pairs": obs_adj_pairs,
        "imm_rep": {
            "obs": obs_imm_total,
            "exp_page_shuf": round(exp_imm, 2),
            "ratio": round(obs_imm_total / exp_imm, 3) if exp_imm else None,
            "by_tier": {
                t: {
                    "obs": obs_imm_tier[t],
                    "exp": round(null_imm_tier[t] / shuffles, 2),
                    "ratio": round(obs_imm_tier[t] / (null_imm_tier[t] / shuffles), 2)
                    if null_imm_tier[t]
                    else None,
                }
                for t in ("R1_2_5", "R2_6_25", "R3_26_100", "R4_gt100")
            },
        },
        "r1_near2_6": {
            "obs": obs_r1_near26,
            "exp_within_page": round(exp_r1_page, 2),
            "ratio_vs_page": round(obs_r1_near26 / exp_r1_page, 2) if exp_r1_page else None,
            "exp_book_wide": round(exp_r1_book, 2),
            "ratio_vs_book": round(obs_r1_near26 / exp_r1_book, 2) if exp_r1_book else None,
        },
        "adj_edit12": {
            "obs_rate": round(obs_edit12 / max(1, obs_adj_pairs), 4),
            "exp_rate": round(exp_edit / max(1, obs_adj_pairs), 4),
            "excess_pp": round(100.0 * (obs_edit12 - exp_edit) / max(1, obs_adj_pairs), 2),
            "ratio": round(obs_edit12 / exp_edit, 3) if exp_edit else None,
        },
    }
    if include_sections:
        res["imm_by_section"] = {
            sec: {
                "pairs": obs_pairs_sec[sec],
                "obs": obs_imm_sec[sec],
                "exp": round(null_imm_sec[sec] / shuffles, 2),
                "ratio": round(obs_imm_sec[sec] / (null_imm_sec[sec] / shuffles), 2)
                if null_imm_sec[sec]
                else None,
            }
            for sec in sorted(obs_pairs_sec)
        }
        res["top_section_S_dups"] = sec_s_dups.most_common(15)
    return res


def analyze_boundaries_part_b(corpus: Corpus) -> dict:
    """Morphological anatomy at 5 line/break positions & stratified q- mystery test."""
    pos_stats: dict[str, dict[str, list]] = defaultdict(
        lambda: defaultdict(list)
    )  # key=(hand, pos) -> metrics
    q_strat: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    yq_strat: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))

    for loc in corpus.loci:
        if not loc.is_para:
            continue
        hand = corpus.pages_meta.get(loc.page, {}).get("H", "?")
        if hand not in ("1", "2", "3"):
            continue
        toks = [t for t in loc.tokens if is_clean_eva(t.word)]
        if len(toks) < 3:
            continue

        for idx, t in enumerate(toks):
            w = t.word
            pref, core, end = split_parts(w)
            pref_len = 0 if pref == "-" else len(pref)
            core_len = 0 if core == "-" else len(core)
            end_len = 0 if end == "-" else len(end)
            e_cnt = w.count("e")
            is_closure = 1 if (w.endswith("am") or w.endswith("om") or w.endswith("ly") or w.endswith("ry")) else 0
            is_lr_ao = 1 if end in CLOSURE_ENDINGS else 0

            positions = []
            if idx == 0:
                positions.append("line_first")
                q_cat = "para_start_P0" if loc.is_para_start else "line_start_non_para"
                q_strat[hand][q_cat].append(1 if w.startswith("q") else 0)
            elif t.after_break:
                positions.append("post_break")
                q_strat[hand]["post_break"].append(1 if w.startswith("q") else 0)
                if toks[idx - 1].word.endswith("y"):
                    yq_strat[hand]["post_break"].append(1 if w.startswith("q") else 0)
            elif t.before_break:
                positions.append("pre_break")
            elif idx == len(toks) - 1:
                if not loc.is_para_end:
                    positions.append("full_line_last")
            else:
                positions.append("mid_line")
                q_strat[hand]["mid_line"].append(1 if w.startswith("q") else 0)
                if idx > 0 and toks[idx - 1].word.endswith("y") and toks[idx - 1].seg_idx == t.seg_idx:
                    yq_strat[hand]["mid_line"].append(1 if w.startswith("q") else 0)

            for pos in positions:
                d = pos_stats[f"H{hand}_{pos}"]
                d["len"].append(len(w))
                d["pref_len"].append(pref_len)
                d["has_pref"].append(1 if pref_len > 0 else 0)
                d["core_len"].append(core_len)
                d["e_cnt"].append(e_cnt)
                d["end_len"].append(end_len)
                d["closure_am_ly_ry"].append(is_closure)
                d["closure_8_endings"].append(is_lr_ao)

    morph_out = {}
    for key in sorted(pos_stats):
        d = pos_stats[key]
        n = len(d["len"])
        morph_out[key] = {
            "n": n,
            "mean_len": round(sum(d["len"]) / n, 3),
            "mean_pref_len": round(sum(d["pref_len"]) / n, 3),
            "has_pref_rate": round(sum(d["has_pref"]) / n, 3),
            "mean_core_len": round(sum(d["core_len"]) / n, 3),
            "mean_e_cnt": round(sum(d["e_cnt"]) / n, 3),
            "mean_end_len": round(sum(d["end_len"]) / n, 3),
            "closure_am_om_ly_ry": round(sum(d["closure_am_ly_ry"]) / n, 4),
            "closure_8_endings": round(sum(d["closure_8_endings"]) / n, 4),
        }

    q_out = {}
    for h in ("1", "2", "3"):
        q_out[f"H{h}"] = {
            "q_init": {
                k: {"n": len(v), "rate": round(sum(v) / max(1, len(v)), 4)} for k, v in sorted(q_strat[h].items())
            },
            "q_after_y": {
                k: {"n": len(v), "rate": round(sum(v) / max(1, len(v)), 4)} for k, v in sorted(yq_strat[h].items())
            },
        }
    return {"morphology_by_hand_pos": morph_out, "q_mystery_stratified": q_out}


def main() -> None:
    rng = random.Random(20261214)
    zl = load_ivtff(ZL_PATH)
    it = load_ivtff(IT_PATH)

    zl_pages = corpus_to_pages_lines(zl, merge_commas=False)
    zl_strict_pages = corpus_to_pages_lines(zl, merge_commas=True)
    it_pages = corpus_to_pages_lines(it, merge_commas=False)

    part_a = {
        "ZL": analyze_repetition_part_a(zl_pages, rng, shuffles=120, include_sections=True),
        "ZL_strict_dots": analyze_repetition_part_a(zl_strict_pages, rng, shuffles=120, include_sections=False),
        "IT": analyze_repetition_part_a(it_pages, rng, shuffles=120, include_sections=True),
        "controls": {},
    }
    for lang in CONTROL_FILES:
        ws = load_control_words(lang, max_words=25000)
        c_pages = control_to_pages(ws)
        part_a["controls"][lang] = analyze_repetition_part_a(c_pages, rng, shuffles=80, include_sections=False)

    part_b = {
        "ZL": analyze_boundaries_part_b(zl),
        "IT": analyze_boundaries_part_b(it),
    }

    out = {"part_a_repetition_and_edit12": part_a, "part_b_boundary_forensics": part_b}
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    # Compact readable summary to stdout
    print("=== PART A: SUMMARY (ZL / ZL_strict / IT vs 12 Controls) ===")
    for name in ("ZL", "ZL_strict_dots", "IT"):
        r = part_a[name]
        print(
            f"{name:<15} imm={r['imm_rep']['ratio']} "
            f"(R1={r['imm_rep']['by_tier']['R1_2_5']['ratio']}, R4={r['imm_rep']['by_tier']['R4_gt100']['ratio']}) | "
            f"R1_near26_vs_page={r['r1_near2_6']['ratio_vs_page']} vs_book={r['r1_near2_6']['ratio_vs_book']} | "
            f"edit12_ratio={r['adj_edit12']['ratio']} excess={r['adj_edit12']['excess_pp']}pp"
        )
    print("Top Section S dups ZL:", part_a["ZL"]["top_section_S_dups"][:8])
    print("Top Section S dups IT:", part_a["IT"]["top_section_S_dups"][:8])
    print("--- 12 Controls ---")
    for lang, r in part_a["controls"].items():
        print(
            f"{lang:<15} imm={r['imm_rep']['ratio']} | "
            f"R1_near26_vs_page={r['r1_near2_6']['ratio_vs_page']} vs_book={r['r1_near2_6']['ratio_vs_book']} | "
            f"edit12_ratio={r['adj_edit12']['ratio']} excess={r['adj_edit12']['excess_pp']}pp"
        )
    print("=== PART B: MORPHOLOGY (ZL) ===")
    for k, v in part_b["ZL"]["morphology_by_hand_pos"].items():
        print(
            f"{k:<20} n={v['n']:<5} len={v['mean_len']} pref={v['mean_pref_len']} "
            f"core={v['mean_core_len']}(e={v['mean_e_cnt']}) end={v['mean_end_len']} "
            f"clos_m_y={v['closure_am_om_ly_ry']}"
        )
    print("=== PART B: Q-MYSTERY (ZL & IT) ===")
    print("ZL:", json.dumps(part_b["ZL"]["q_mystery_stratified"], ensure_ascii=False))
    print("IT:", json.dumps(part_b["IT"]["q_mystery_stratified"], ensure_ascii=False))


if __name__ == "__main__":
    main()
