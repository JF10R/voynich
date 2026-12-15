"""Experiment 01: Out-of-sample & Control-Corpus Falsification of F1 & F3.

Tests on held-out quires (even vs odd quires), 1000+ intra-line/folio permutations,
and 4 historical 15th-c./classical control corpora wrapped to fixed column width:
  1. Pre-<-> drawing-break shortening & seam collapse across even vs odd quires.
  2. Horizontal width pressure (preceding chars on line) predicting line-final -m
     out-of-sample (trained on even quires, tested on odd quires) vs wrapped prose.
  3. Exact 2,000-permutation p-value for F3 (label-paragraph coupling in A/C/H/B/P).
"""

from __future__ import annotations

import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

ZL_PATH = (Path(__file__).resolve().parents[1] / "external/lets_crack_voynich/data/ZL3b-n.txt")
DATA_DIR = (Path(__file__).resolve().parents[1] / "external/lets_crack_voynich/data")
OUT_PATH = (Path(__file__).resolve().parents[1] / "experiments/exp01_results.json")

HEADER_RE = re.compile(r"^<(f[^.>]+)>\s+<!\s*(.*?)>\s*$")
LOCUS_RE = re.compile(r"^<(f[^.>]+)\.(\d+),([^>]+)>\s+(.*)$")
META_KV_RE = re.compile(r"\$([A-Z])=([A-Za-z0-9]+)")
COMMENT_RE = re.compile(r"<!([^>]*)>")
ALT_RE = re.compile(r"\[([^:\]]+):[^\]]*\]")
CURLY_RE = re.compile(r"\{([^}]*)\}")


def clean_word(raw: str) -> str:
    w = raw.replace("<%>", "").replace("<$>", "").replace("<~>", "")
    w = ALT_RE.sub(r"\1", w)
    w = CURLY_RE.sub(r"\1", w)
    return w.replace("'", "").strip()


def is_clean_eva(w: str) -> bool:
    return bool(w) and "?" not in w and "@" not in w and "<" not in w and ">" not in w


def parse_zl() -> tuple[dict[str, dict[str, str]], list[str], list[dict]]:
    pages_meta: dict[str, dict[str, str]] = {}
    page_order: list[str] = []
    loci: list[dict] = []
    with ZL_PATH.open("r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.rstrip("\r\n")
            if not line or line.startswith("#"):
                continue
            hm = HEADER_RE.match(line)
            if hm:
                p = hm.group(1)
                pages_meta[p] = dict(META_KV_RE.findall(hm.group(2)))
                page_order.append(p)
                continue
            lm = LOCUS_RE.match(line)
            if lm:
                page, lno, tag, body = lm.group(1), int(lm.group(2)), lm.group(3), lm.group(4)
                stripped = COMMENT_RE.sub("", body).replace("<%>", "").replace("<$>", "").replace("<~>", "")
                segs = stripped.split("<->")
                toks = []
                for s_idx, seg in enumerate(segs):
                    words = [clean_word(p) for p in re.split(r"[.,]", seg)]
                    words = [w for w in words if w]
                    for w_idx, w in enumerate(words):
                        toks.append(
                            {
                                "word": w,
                                "after_break": (s_idx > 0 and w_idx == 0),
                                "before_break": (s_idx < len(segs) - 1 and w_idx == len(words) - 1),
                                "seg_idx": s_idx,
                            }
                        )
                loci.append(
                    {
                        "page": page,
                        "line_no": lno,
                        "tag": tag,
                        "is_para": "P" in tag,
                        "is_para_end": "<$>" in body,
                        "is_label": tag.startswith("@L") or "+L" in tag or "=L" in tag or "*L" in tag,
                        "tokens": toks,
                    }
                )
    return pages_meta, page_order, loci


def mi_bits(pairs: list[tuple[str, str]]) -> float:
    n = len(pairs)
    if n == 0:
        return 0.0
    cx = Counter(x for x, _ in pairs)
    cy = Counter(y for _, y in pairs)
    cxy = Counter(pairs)
    return sum((c / n) * math.log2((c * n) / (cx[x] * cy[y])) for (x, y), c in cxy.items())


def page_parity(page: str, page_rank_map: dict[str, int]) -> int:
    return page_rank_map.get(page, 0) % 2


def test1_out_of_sample_breaks(pages_meta: dict, page_order: list[str], loci: list[dict], rng: random.Random) -> dict:
    """Test 1: Pre-<-> shortening and seam collapse across even vs odd pages with 1000-perm test."""
    page_rank = {p: i for i, p in enumerate(page_order)}
    out = {}
    for split_name, target_parity in [("even_pages", 0), ("odd_pages", 1)]:
        by_hand_pre = defaultdict(list)
        by_hand_mid = defaultdict(list)
        by_hand_line_diffs = defaultdict(list)  # within-line (pre_break_len - line_other_mid_mean)
        mid_pairs = []
        brk_pairs = []
        y_q_mid = [0, 0]
        y_q_brk = [0, 0]
        post_brk_dys = [0, 0]
        mid_dys = [0, 0]

        for loc in loci:
            if not loc["is_para"]:
                continue
            meta = pages_meta.get(loc["page"], {})
            if page_parity(loc["page"], page_rank) != target_parity:
                continue
            h = meta.get("H", "?")
            toks = [t for t in loc["tokens"] if is_clean_eva(t["word"])]
            if len(toks) < 3:
                continue
            line_mid_lens = [
                len(t["word"])
                for idx, t in enumerate(toks)
                if 0 < idx < len(toks) - 1 and not t["before_break"] and not t["after_break"]
            ]
            for idx, t in enumerate(toks):
                w = t["word"]
                if t["before_break"]:
                    by_hand_pre[h].append(len(w))
                    if line_mid_lens:
                        by_hand_line_diffs[h].append(len(w) - (sum(line_mid_lens) / len(line_mid_lens)))
                elif t["after_break"]:
                    post_brk_dys[1] += 1
                    if w[0] in ("d", "y", "s"):
                        post_brk_dys[0] += 1
                elif 0 < idx < len(toks) - 1:
                    by_hand_mid[h].append(len(w))
                    mid_dys[1] += 1
                    if w[0] in ("d", "y", "s"):
                        mid_dys[0] += 1

            for i in range(len(toks) - 1):
                w1, w2 = toks[i]["word"], toks[i + 1]["word"]
                if toks[i]["seg_idx"] == toks[i + 1]["seg_idx"]:
                    mid_pairs.append((w1[-1], w2[0]))
                    if w1[-1] == "y":
                        y_q_mid[1] += 1
                        if w2[0] == "q":
                            y_q_mid[0] += 1
                else:
                    brk_pairs.append((w1[-1], w2[0]))
                    if w1[-1] == "y":
                        y_q_brk[1] += 1
                        if w2[0] == "q":
                            y_q_brk[0] += 1

        # Permutation p-value for pre-break shortening (all hands pooled + H1 + H2)
        hand_stats = {}
        for h in ["1", "2", "3"]:
            diffs = by_hand_line_diffs[h]
            if not diffs:
                continue
            obs_mean = sum(diffs) / len(diffs)
            # Sign-flip permutation under H0: E[pre - mid] = 0
            extreme = 0
            for _ in range(1000):
                perm_mean = sum(d if rng.random() < 0.5 else -d for d in diffs) / len(diffs)
                if perm_mean <= obs_mean:
                    extreme += 1
            hand_stats[f"H{h}"] = {
                "n_pre": len(by_hand_pre[h]),
                "mean_pre": round(sum(by_hand_pre[h]) / max(1, len(by_hand_pre[h])), 3),
                "mean_mid": round(sum(by_hand_mid[h]) / max(1, len(by_hand_mid[h])), 3),
                "within_line_diff": round(obs_mean, 3),
                "p_perm_1000": round((extreme + 1) / 1001, 4),
            }

        # Fisher/permutation check for y->q collapse across break vs mid
        mid_mi = mi_bits(mid_pairs)
        brk_mi = mi_bits(brk_pairs)
        brk_null = sum(
            mi_bits(list(zip([a for a, _ in brk_pairs], rng.sample([b for _, b in brk_pairs], len(brk_pairs)))))
            for _ in range(200)
        ) / 200
        out[split_name] = {
            "hands": hand_stats,
            "mid_seam_mi": round(mid_mi, 4),
            "break_seam_excess": round(brk_mi - brk_null, 4),
            "y_to_q_mid": round(y_q_mid[0] / max(1, y_q_mid[1]), 4),
            "y_to_q_break": round(y_q_brk[0] / max(1, y_q_brk[1]), 4),
            "y_to_q_break_counts": f"{y_q_brk[0]}/{y_q_brk[1]}",
            "post_break_dys_rate": round(post_brk_dys[0] / max(1, post_brk_dys[1]), 4),
            "mid_dys_rate": round(mid_dys[0] / max(1, mid_dys[1]), 4),
        }
    return out


def wrap_prose_lines(words: list[str], target_width: int = 46) -> list[list[str]]:
    """Wrap real prose into fixed-width lines without hyphenation (like 15th-c. scribes)."""
    lines: list[list[str]] = []
    cur: list[str] = []
    cur_w = 0
    for w in words:
        add = len(w) + (1 if cur else 0)
        if cur and cur_w + add > target_width:
            lines.append(cur)
            cur = [w]
            cur_w = len(w)
        else:
            cur.append(w)
            cur_w += add
    if cur:
        lines.append(cur)
    return lines


def test2_margin_pressure_and_controls(
    pages_meta: dict, page_order: list[str], loci: list[dict], rng: random.Random
) -> dict:
    """Test 2: Does preceding-char width predict line-final -m out-of-sample, and how does wrapped prose behave?"""
    page_rank = {p: i for i, p in enumerate(page_order)}
    # Only consider FULL lines (not paragraph-ending <$>, no <-> breaks, >= 5 tokens)
    lines_by_split = {0: [], 1: []}
    for loc in loci:
        if not loc["is_para"] or loc["is_para_end"]:
            continue
        toks = [t for t in loc["tokens"] if is_clean_eva(t["word"])]
        if len(toks) < 5 or any(t["before_break"] for t in toks):
            continue
        meta = pages_meta.get(loc["page"], {})
        h = meta.get("H", "?")
        if h not in ("1", "2", "3"):
            continue
        ws = [t["word"] for t in toks]
        prefix_chars = sum(len(w) for w in ws[:-1]) + (len(ws) - 1)  # chars + spaces before last word
        lines_by_split[page_parity(loc["page"], page_rank)].append(
            {
                "hand": h,
                "n_toks": len(ws),
                "prefix_chars": prefix_chars,
                "last_word": ws[-1],
                "last_len": len(ws[-1]),
                "mid_mean": sum(len(w) for w in ws[1:-1]) / max(1, len(ws) - 2),
                "is_m": 1 if ws[-1].endswith("m") else 0,
                "is_ly_ry": 1 if (ws[-1].endswith("ly") or ws[-1].endswith("ry")) else 0,
            }
        )

    # Fit median prefix_chars threshold per hand on EVEN quires, evaluate on ODD quires!
    oos_eval = {}
    for h in ("1", "2", "3"):
        even_h = [r for r in lines_by_split[0] if r["hand"] == h]
        odd_h = [r for r in lines_by_split[1] if r["hand"] == h]
        if not even_h or not odd_h:
            continue
        med_pref = sorted(r["prefix_chars"] for r in even_h)[len(even_h) // 2]
        med_ntoks = sorted(r["n_toks"] for r in even_h)[len(even_h) // 2]

        wide_odd = [r for r in odd_h if r["prefix_chars"] >= med_pref]
        narrow_odd = [r for r in odd_h if r["prefix_chars"] < med_pref]
        if not wide_odd or not narrow_odd:
            continue
        m_wide = sum(r["is_m"] for r in wide_odd) / len(wide_odd)
        m_narrow = sum(r["is_m"] for r in narrow_odd) / len(narrow_odd)
        ly_wide = sum(r["is_ly_ry"] for r in wide_odd) / len(wide_odd)
        ly_narrow = sum(r["is_ly_ry"] for r in narrow_odd) / len(narrow_odd)

        # Also control for exact token count: split within fixed n_toks (e.g. 8,9,10) by prefix_chars
        matched_wide_m, matched_narrow_m = [], []
        by_n = defaultdict(list)
        for r in odd_h:
            by_n[r["n_toks"]].append(r)
        for nt, rows in by_n.items():
            if len(rows) < 8:
                continue
            med_p_n = sorted(r["prefix_chars"] for r in rows)[len(rows) // 2]
            for r in rows:
                if r["prefix_chars"] > med_p_n:
                    matched_wide_m.append(r["is_m"])
                elif r["prefix_chars"] < med_p_n:
                    matched_narrow_m.append(r["is_m"])

        # Permutation p-value for m_wide > m_narrow on odd quires
        obs_diff = m_wide - m_narrow
        all_m = [r["is_m"] for r in odd_h]
        n_w = len(wide_odd)
        extreme = 0
        for _ in range(2000):
            rng.shuffle(all_m)
            d = (sum(all_m[:n_w]) / n_w) - (sum(all_m[n_w:]) / (len(all_m) - n_w))
            if d >= obs_diff:
                extreme += 1

        # Mean last-word length vs mid-word length on odd quires
        mean_last = sum(r["last_len"] for r in odd_h) / len(odd_h)
        mean_mid = sum(r["mid_mean"] for r in odd_h) / len(odd_h)

        oos_eval[f"H{h}"] = {
            "odd_full_lines": len(odd_h),
            "even_median_prefix_chars": med_pref,
            "odd_m_rate_narrow_prefix": round(m_narrow, 4),
            "odd_m_rate_wide_prefix": round(m_wide, 4),
            "odd_m_diff": round(obs_diff, 4),
            "odd_m_perm_p": round((extreme + 1) / 2001, 4),
            "odd_ly_ry_narrow": round(ly_narrow, 4),
            "odd_ly_ry_wide": round(ly_wide, 4),
            "token_count_matched_m_narrow": round(sum(matched_narrow_m) / max(1, len(matched_narrow_m)), 4),
            "token_count_matched_m_wide": round(sum(matched_wide_m) / max(1, len(matched_wide_m)), 4),
            "odd_mean_last_len": round(mean_last, 3),
            "odd_mean_mid_len": round(mean_mid, 3),
        }

    # Historical control texts wrapped to Voynich width (~46 chars)
    wrapped_controls = {}
    for fname in ["latin_caesar.txt", "italian_boccaccio.txt", "czech_dalimil.txt", "german_ackermann.html.txt"]:
        fp = DATA_DIR / fname
        if not fp.exists():
            continue
        txt = fp.read_text(encoding="utf-8", errors="replace").lower()
        words = re.findall(r"[a-záčďéěíňóřšťúůýžàèìòùäöüß]+", txt)[:18000]
        wlines = wrap_prose_lines(words, target_width=46)
        valid = [ln for ln in wlines if len(ln) >= 5]
        m_last = sum(len(ln[-1]) for ln in valid) / len(valid)
        m_mid = sum(len(w) for ln in valid for w in ln[1:-1]) / sum(len(ln) - 2 for ln in valid)
        # Also compare narrow vs wide prefix_chars for mean last word length
        prefs = [sum(len(w) for w in ln[:-1]) + len(ln) - 1 for ln in valid]
        med_p = sorted(prefs)[len(prefs) // 2]
        wide_last = [len(ln[-1]) for ln, p in zip(valid, prefs) if p >= med_p]
        narrow_last = [len(ln[-1]) for ln, p in zip(valid, prefs) if p < med_p]
        wrapped_controls[fname] = {
            "lines": len(valid),
            "mean_last_len": round(m_last, 3),
            "mean_mid_len": round(m_mid, 3),
            "diff_last_minus_mid": round(m_last - m_mid, 3),
            "last_len_narrow_prefix": round(sum(narrow_last) / len(narrow_last), 3),
            "last_len_wide_prefix": round(sum(wide_last) / len(wide_last), 3),
        }

    return {"voynich_oos_odd_quires": oos_eval, "wrapped_historical_controls": wrapped_controls}


def test3_f3_label_permutation(pages_meta: dict, page_order: list[str], loci: list[dict], rng: random.Random) -> dict:
    """Test 3: 2000-permutation p-value for F3 (same-folio label-paragraph coupling, no top50)."""
    corpus_freq: Counter[str] = Counter()
    folio_labels: dict[str, set[str]] = defaultdict(set)
    folio_paras: dict[str, set[str]] = defaultdict(set)

    for loc in loci:
        ws = [t["word"] for t in loc["tokens"] if is_clean_eva(t["word"])]
        if loc["is_para"]:
            corpus_freq.update(ws)
            folio_paras[loc["page"]].update(ws)
        elif loc["is_label"]:
            folio_labels[loc["page"]].update(ws)

    top50 = {w for w, _ in corpus_freq.most_common(50)}
    groups = defaultdict(list)
    for p in page_order:
        if folio_labels[p] and folio_paras[p]:
            m = pages_meta[p]
            groups[(m.get("I", "?"), m.get("H", "?"), m.get("L", "?"))].append(p)

    out = {}
    for key, flist in sorted(groups.items()):
        if len(flist) < 2:
            continue
        labs_list = [{w for w in folio_labels[p] if w not in top50} for p in flist]
        para_list = [{w for w in folio_paras[p] if w not in top50} for p in flist]
        tot_labs = sum(len(s) for s in labs_list)
        if tot_labs == 0:
            continue
        obs_hits = sum(len(l & p) for l, p in zip(labs_list, para_list))
        # Exact/Monte Carlo derangement or permutation of folio pairing
        idx = list(range(len(flist)))
        ge_obs = 0
        null_sum = 0
        trials = 2000
        for _ in range(trials):
            perm = idx[:]
            rng.shuffle(perm)
            hits = sum(len(labs_list[i] & para_list[perm[i]]) for i in range(len(flist)))
            null_sum += hits
            if hits >= obs_hits:
                ge_obs += 1
        exp_hits = null_sum / trials
        out[f"{key[0]}_H{key[1]}_L{key[2]}"] = {
            "folios": len(flist),
            "non_top50_labels": tot_labs,
            "obs_same_folio_hits": obs_hits,
            "exp_perm_hits": round(exp_hits, 2),
            "lift": round(obs_hits / exp_hits, 2) if exp_hits else None,
            "p_perm_2000": round((ge_obs + 1) / (trials + 1), 4),
        }
    return out


def main() -> None:
    rng = random.Random(20261214)
    pages_meta, page_order, loci = parse_zl()
    results = {
        "test1_out_of_sample_breaks": test1_out_of_sample_breaks(pages_meta, page_order, loci, rng),
        "test2_margin_pressure_and_controls": test2_margin_pressure_and_controls(pages_meta, page_order, loci, rng),
        "test3_f3_label_permutation": test3_f3_label_permutation(pages_meta, page_order, loci, rng),
    }
    OUT_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
