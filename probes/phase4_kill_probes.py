"""Phase 4 executable kill-probes on weakest causal assumptions of Phase 3 candidates.

Tests 5 surviving mechanisms against ZL3b-n.txt and historical control corpora
in < 5 seconds total.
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
OUT_PATH = (Path(__file__).resolve().parents[1] / "probes/phase4_kill_results.json")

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
                        "is_label": tag.startswith("@L") or "+L" in tag or "=L" in tag or "*L" in tag,
                        "tokens": toks,
                    }
                )
    return pages_meta, page_order, loci


def char3_cos(c1: Counter[str], c2: Counter[str]) -> float:
    def grams(c: Counter[str]) -> Counter[str]:
        g: Counter[str] = Counter()
        for w, f in c.items():
            pw = f"^{w}$"
            for i in range(len(pw) - 2):
                g[pw[i : i + 3]] += f
        return g

    g1, g2 = grams(c1), grams(c2)
    if not g1 or not g2:
        return 0.0
    dot = sum(g1[k] * g2[k] for k in set(g1) & set(g2))
    n1 = math.sqrt(sum(v * v for v in g1.values()))
    n2 = math.sqrt(sum(v * v for v in g2.values()))
    return dot / (n1 * n2) if n1 and n2 else 0.0


def mi_bits(pairs: list[tuple[str, str]]) -> float:
    n = len(pairs)
    if n == 0:
        return 0.0
    cx = Counter(x for x, _ in pairs)
    cy = Counter(y for _, y in pairs)
    cxy = Counter(pairs)
    mi = 0.0
    for (x, y), c in cxy.items():
        mi += (c / n) * math.log2((c * n) / (cx[x] * cy[y]))
    return mi


def perm_mi_baseline(pairs: list[tuple[str, str]], rng: random.Random, trials: int = 100) -> float:
    if not pairs:
        return 0.0
    xs = [x for x, _ in pairs]
    ys = [y for _, y in pairs]
    tot = 0.0
    for _ in range(trials):
        rng.shuffle(ys)
        tot += mi_bits(list(zip(xs, ys)))
    return tot / trials


def probe_1_bifolium_controlled(pages_meta: dict, page_order: list[str], loci: list[dict]) -> dict:
    """Kill-Probe 1: Does same-bifolium > adjacent-page survive controlling for (Hand, Section)?"""
    page_vocab: dict[str, Counter[str]] = defaultdict(Counter)
    for loc in loci:
        if loc["is_para"]:
            for t in loc["tokens"]:
                if is_clean_eva(t["word"]):
                    page_vocab[loc["page"]][t["word"]] += 1

    quire_pages: dict[str, list[str]] = defaultdict(list)
    for p in page_order:
        q = pages_meta[p].get("Q")
        if q and len(page_vocab[p]) >= 20:
            quire_pages[q].append(p)

    same_b_cos, diff_b_adj_cos = [], []
    same_b_jacc, diff_b_adj_jacc = [], []
    same_b_e_diff, diff_b_adj_e_diff = [], []

    def mean_e_per_word(c: Counter[str]) -> float:
        tot_w = sum(c.values())
        return sum(w.count("e") * f for w, f in c.items()) / max(1, tot_w)

    for q, plist in quire_pages.items():
        idx_map = {p: i for i, p in enumerate(plist)}
        for i in range(len(plist)):
            for j in range(i + 1, len(plist)):
                p1, p2 = plist[i], plist[j]
                m1, m2 = pages_meta[p1], pages_meta[p2]
                # Control strictly for SAME Hand, Section, and Language!
                if m1.get("H") != m2.get("H") or m1.get("I") != m2.get("I") or m1.get("L") != m2.get("L"):
                    continue
                b1, b2 = m1.get("B"), m2.get("B")
                if not b1 or not b2:
                    continue
                is_adj = abs(idx_map[p1] - idx_map[p2]) == 1
                v1, v2 = set(page_vocab[p1]), set(page_vocab[p2])
                jacc = len(v1 & v2) / len(v1 | v2)
                cos = char3_cos(page_vocab[p1], page_vocab[p2])
                ediff = abs(mean_e_per_word(page_vocab[p1]) - mean_e_per_word(page_vocab[p2]))
                if b1 == b2 and not is_adj:
                    same_b_cos.append(cos)
                    same_b_jacc.append(jacc)
                    same_b_e_diff.append(ediff)
                elif b1 != b2 and is_adj:
                    diff_b_adj_cos.append(cos)
                    diff_b_adj_jacc.append(jacc)
                    diff_b_adj_e_diff.append(ediff)

    return {
        "controlled_same_hand_sec_lang": {
            "same_bifolium_nonadj_n": len(same_b_cos),
            "same_bifolium_char3_cos": round(sum(same_b_cos) / max(1, len(same_b_cos)), 4),
            "same_bifolium_jaccard": round(sum(same_b_jacc) / max(1, len(same_b_jacc)), 4),
            "same_bifolium_mean_e_diff": round(sum(same_b_e_diff) / max(1, len(same_b_e_diff)), 4),
            "diff_bifolium_adj_n": len(diff_b_adj_cos),
            "diff_bifolium_adj_char3_cos": round(sum(diff_b_adj_cos) / max(1, len(diff_b_adj_cos)), 4),
            "diff_bifolium_adj_jaccard": round(sum(diff_b_adj_jacc) / max(1, len(diff_b_adj_jacc)), 4),
            "diff_bifolium_adj_mean_e_diff": round(sum(diff_b_adj_e_diff) / max(1, len(diff_b_adj_e_diff)), 4),
        },
        "verdict": "KILLED if diff_bifolium_adj >= same_bifolium once Hand/Sec/Lang controlled",
    }


def probe_2_label_coupling_controlled(pages_meta: dict, page_order: list[str], loci: list[dict]) -> dict:
    """Kill-Probe 2: Does A/C/H label-paragraph lift survive controlling for (Section, Hand, Language) & stopwords?"""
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
    groups: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for p in page_order:
        if folio_labels[p] and folio_paras[p]:
            m = pages_meta[p]
            groups[(m.get("I", "?"), m.get("H", "?"), m.get("L", "?"))].append(p)

    results = {}
    for key, flist in sorted(groups.items()):
        if len(flist) < 2:
            continue
        for mode, exclude_top in [("all_words", False), ("no_top50", True)]:
            same_hits, tot_labs, null_hits, null_tot = 0, 0, 0, 0
            for p in flist:
                labs = {w for w in folio_labels[p] if not (exclude_top and w in top50)}
                pwords = {w for w in folio_paras[p] if not (exclude_top and w in top50)}
                tot_labs += len(labs)
                same_hits += len(labs & pwords)
                for q in flist:
                    if q == p:
                        continue
                    qwords = {w for w in folio_paras[q] if not (exclude_top and w in top50)}
                    null_hits += len(labs & qwords)
                    null_tot += len(labs)
            s_rate = same_hits / tot_labs if tot_labs else 0.0
            n_rate = null_hits / null_tot if null_tot else 0.0
            results[f"{key[0]}_H{key[1]}_L{key[2]}_{mode}"] = {
                "folios": len(flist),
                "labels": tot_labs,
                "same_hits": same_hits,
                "same_rate": round(s_rate, 4),
                "null_rate": round(n_rate, 4),
                "lift": round(s_rate / n_rate, 2) if n_rate else None,
            }
    return results


def probe_3_gradus_reduplication(pages_meta: dict, loci: list[dict]) -> dict:
    """Kill-Probe 3: Is w_i == w_{i+1} elevated beyond unigram page chance in recipes/herbal vs controls?"""
    sec_obs: Counter[str] = Counter()
    sec_exp: Counter[str] = Counter()
    sec_toks: Counter[str] = Counter()
    page_sec_lines: dict[tuple[str, str], list[list[str]]] = defaultdict(list)

    for loc in loci:
        if not loc["is_para"]:
            continue
        sec = pages_meta[loc["page"]].get("I", "?")
        ws = [t["word"] for t in loc["tokens"] if is_clean_eva(t["word"])]
        if ws:
            page_sec_lines[(loc["page"], sec)].append(ws)

    for (p, sec), lines in page_sec_lines.items():
        all_w = [w for ln in lines for w in ln]
        n = len(all_w)
        if n < 10:
            continue
        counts = Counter(all_w)
        # Expected immediate repetitions within lines of total length L and m line breaks
        pairs_in_lines = sum(max(0, len(ln) - 1) for ln in lines)
        obs = sum(1 for ln in lines for i in range(len(ln) - 1) if ln[i] == ln[i + 1])
        p_match = sum(c * (c - 1) for c in counts.values()) / (n * (n - 1))
        sec_obs[sec] += obs
        sec_exp[sec] += pairs_in_lines * p_match
        sec_toks[sec] += n

    by_sec = {}
    for sec in sorted(sec_obs):
        o = sec_obs[sec]
        e = sec_exp[sec]
        by_sec[sec] = {
            "tokens": sec_toks[sec],
            "obs_dups": o,
            "exp_unigram_dups": round(e, 2),
            "ratio_obs_exp": round(o / e, 3) if e else None,
        }

    # Historical controls
    ctrl = {}
    for fname in ["latin_caesar.txt", "italian_boccaccio.txt", "czech_dalimil.txt", "german_ackermann.html.txt"]:
        fp = DATA_DIR / fname
        if not fp.exists():
            continue
        txt = fp.read_text(encoding="utf-8", errors="replace").lower()
        words = re.findall(r"[a-záčďéěíňóřšťúůýžàèìòùäöüß]+", txt)[:20000]
        obs = sum(1 for i in range(len(words) - 1) if words[i] == words[i + 1])
        cnt = Counter(words)
        n = len(words)
        exp = (n - 1) * sum(c * (c - 1) for c in cnt.values()) / (n * (n - 1))
        ctrl[fname] = {"obs": obs, "exp": round(exp, 2), "ratio": round(obs / exp, 3) if exp else None}

    return {"voynich_by_section": by_sec, "historical_controls": ctrl}


def probe_4_breaks_seam_and_margin(pages_meta: dict, loci: list[dict]) -> dict:
    """Kill-Probe 4: Stratified pre/post-<-> length, -m margin trigger, and whether the inter-word SEAM crosses <->!"""
    rng = random.Random(42)

    by_hand = defaultdict(lambda: {"pre_b": [], "post_b": [], "mid": [], "last": [], "first": []})
    seam_mid_pairs: list[tuple[str, str]] = []
    seam_across_break_pairs: list[tuple[str, str]] = []
    seam_across_line_pairs: list[tuple[str, str]] = []

    seam_mid_by_hand: dict[str, list[tuple[str, str]]] = defaultdict(list)
    seam_break_by_hand: dict[str, list[tuple[str, str]]] = defaultdict(list)

    # Also test whether pre-break and last-word -m depend on remaining line-token count or hand
    m_last_by_hand_len: dict[str, dict[str, list[int]]] = defaultdict(lambda: {"short_line": [], "long_line": []})

    prev_line_last: tuple[str, str, int] | None = None  # (page, word, line_no)
    for loc in loci:
        if not loc["is_para"]:
            prev_line_last = None
            continue
        hand = pages_meta[loc["page"]].get("H", "?")
        toks = [t for t in loc["tokens"] if is_clean_eva(t["word"])]
        if len(toks) < 2:
            prev_line_last = None
            continue

        if prev_line_last and prev_line_last[0] == loc["page"] and loc["line_no"] == prev_line_last[2] + 1:
            seam_across_line_pairs.append((prev_line_last[1][-1], toks[0]["word"][0]))
        prev_line_last = (loc["page"], toks[-1]["word"], loc["line_no"])

        # Token lengths by hand and position
        by_hand[hand]["first"].append(len(toks[0]["word"]))
        by_hand[hand]["last"].append(len(toks[-1]["word"]))
        for idx, t in enumerate(toks):
            w = t["word"]
            if t["before_break"]:
                by_hand[hand]["pre_b"].append(len(w))
            elif t["after_break"]:
                by_hand[hand]["post_b"].append(len(w))
            elif 0 < idx < len(toks) - 1:
                by_hand[hand]["mid"].append(len(w))

        # -m by line length
        is_m = 1 if toks[-1]["word"].endswith("m") else 0
        bucket = "short_line" if len(toks) <= 7 else "long_line"
        m_last_by_hand_len[hand][bucket].append(is_m)

        # Seam pairs: mid-line continuous vs across <-> break
        for i in range(len(toks) - 1):
            w1, w2 = toks[i]["word"], toks[i + 1]["word"]
            if toks[i]["seg_idx"] == toks[i + 1]["seg_idx"]:
                pair = (w1[-1], w2[0])
                seam_mid_pairs.append(pair)
                seam_mid_by_hand[hand].append(pair)
            else:
                pair = (w1[-1], w2[0])
                seam_across_break_pairs.append(pair)
                seam_break_by_hand[hand].append(pair)

    hand_lens = {}
    for h in ["1", "2", "3", "5"]:
        d = by_hand[h]
        hand_lens[f"H{h}"] = {
            "n_pre_b": len(d["pre_b"]),
            "mean_pre_b": round(sum(d["pre_b"]) / len(d["pre_b"]), 3) if d["pre_b"] else None,
            "mean_post_b": round(sum(d["post_b"]) / len(d["post_b"]), 3) if d["post_b"] else None,
            "mean_mid": round(sum(d["mid"]) / len(d["mid"]), 3) if d["mid"] else None,
            "mean_last": round(sum(d["last"]) / len(d["last"]), 3) if d["last"] else None,
            "mean_first": round(sum(d["first"]) / len(d["first"]), 3) if d["first"] else None,
            "m_rate_short_line": round(
                sum(m_last_by_hand_len[h]["short_line"]) / max(1, len(m_last_by_hand_len[h]["short_line"])), 4
            ),
            "m_rate_long_line": round(
                sum(m_last_by_hand_len[h]["long_line"]) / max(1, len(m_last_by_hand_len[h]["long_line"])), 4
            ),
        }

    # Measure seam excess (MI - shuffled_MI)
    mid_mi = mi_bits(seam_mid_pairs)
    mid_null = perm_mi_baseline(seam_mid_pairs, rng, 50)
    brk_mi = mi_bits(seam_across_break_pairs)
    brk_null = perm_mi_baseline(seam_across_break_pairs, rng, 200)
    ln_mi = mi_bits(seam_across_line_pairs)
    ln_null = perm_mi_baseline(seam_across_line_pairs, rng, 50)

    seam_by_h = {}
    for h in ["1", "2", "3"]:
        mp = seam_mid_by_hand[h]
        bp = seam_break_by_hand[h]
        seam_by_h[f"H{h}"] = {
            "mid_n": len(mp),
            "mid_excess_bits": round(mi_bits(mp) - perm_mi_baseline(mp, rng, 40), 4),
            "across_break_n": len(bp),
            "across_break_excess_bits": round(mi_bits(bp) - perm_mi_baseline(bp, rng, 200), 4) if len(bp) >= 15 else None,
        }

    # Specifically check -y -> qo- / q- rate across break vs mid-line vs across line-break
    def y_to_q_rate(pairs_full):
        y_tot = sum(1 for a, _ in pairs_full if a == "y")
        y_q = sum(1 for a, b in pairs_full if a == "y" and b == "q")
        return {"y_n": y_tot, "q_after_y_rate": round(y_q / max(1, y_tot), 4)}

    return {
        "lengths_and_m_by_hand": hand_lens,
        "seam_crossing_bits": {
            "mid_line_n": len(seam_mid_pairs),
            "mid_line_mi": round(mid_mi, 4),
            "mid_line_excess": round(mid_mi - mid_null, 4),
            "across_drawing_break_n": len(seam_across_break_pairs),
            "across_drawing_break_mi": round(brk_mi, 4),
            "across_drawing_break_excess": round(brk_mi - brk_null, 4),
            "across_line_break_n": len(seam_across_line_pairs),
            "across_line_break_mi": round(ln_mi, 4),
            "across_line_break_excess": round(ln_mi - ln_null, 4),
        },
        "seam_crossing_by_hand": seam_by_h,
        "y_to_q_rate": {
            "mid_line": y_to_q_rate(seam_mid_pairs),
            "across_drawing_break": y_to_q_rate(seam_across_break_pairs),
            "across_line_break": y_to_q_rate(seam_across_line_pairs),
        },
    }


def probe_5_residual_beyond_markov2(pages_meta: dict, loci: list[dict]) -> dict:
    """Kill-Probe 5: Held-out predictive bits/word of (3-slot, char-2 Markov, prev-char seam, page-pref)."""
    even_lines: list[tuple[str, list[str]]] = []
    odd_lines: list[tuple[str, list[str]]] = []
    page_idx = {}
    for loc in loci:
        if not loc["is_para"]:
            continue
        p = loc["page"]
        if p not in page_idx:
            page_idx[p] = len(page_idx)
        ws = [t["word"] for t in loc["tokens"] if is_clean_eva(t["word"])]
        if not ws:
            continue
        if page_idx[p] % 2 == 0:
            even_lines.append((p, ws))
        else:
            odd_lines.append((p, ws))

    # Char 2-Markov trained on even-page token types vs occurrences
    trans2: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    alphabet: set[str] = {"^", "$"}
    for _, ws in even_lines:
        for w in ws:
            pw = f"^^{w}$"
            for ch in pw:
                alphabet.add(ch)
            for i in range(len(pw) - 2):
                trans2[(pw[i], pw[i + 1])][pw[i + 2]] += 1

    V = len(alphabet)
    alpha = 0.25

    def word_nll_markov2(w: str) -> float:
        pw = f"^^{w}$"
        nll = 0.0
        for i in range(len(pw) - 2):
            ctx = (pw[i], pw[i + 1])
            nxt = pw[i + 2]
            tot = sum(trans2[ctx].values()) + alpha * V
            p = (trans2[ctx][nxt] + alpha) / tot
            nll -= math.log2(p)
        return nll

    # Measure held-out char-2 Markov bits/word and bits/char on odd pages
    odd_words = [w for _, ws in odd_lines for w in ws]
    tot_nll = sum(word_nll_markov2(w) for w in odd_words)
    tot_chars = sum(len(w) + 1 for w in odd_words)  # +1 for end marker

    # Compare initial-char predictability given (line_pos, prev_last_char) on odd pages
    init_unigram: Counter[str] = Counter()
    init_given_pos: dict[str, Counter[str]] = defaultdict(Counter)
    init_given_prev_end: dict[str, Counter[str]] = defaultdict(Counter)
    init_given_both: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)

    for _, ws in even_lines:
        for idx, w in enumerate(ws):
            pos = "start" if idx == 0 else ("last" if idx == len(ws) - 1 else "mid")
            c0 = w[0]
            init_unigram[c0] += 1
            init_given_pos[pos][c0] += 1
            if idx > 0:
                pe = ws[idx - 1][-1]
                init_given_prev_end[pe][c0] += 1
                init_given_both[(pos, pe)][c0] += 1

    chars_init = set(init_unigram) | {w[0] for w in odd_words}
    Vi = len(chars_init)

    def eval_init_nll(mode: str) -> float:
        nll = 0.0
        n = 0
        for _, ws in odd_lines:
            for idx, w in enumerate(ws):
                if idx == 0:
                    continue
                pos = "last" if idx == len(ws) - 1 else "mid"
                pe = ws[idx - 1][-1]
                c0 = w[0]
                if mode == "unigram":
                    cnt = init_unigram
                elif mode == "pos":
                    cnt = init_given_pos[pos]
                elif mode == "prev_end":
                    cnt = init_given_prev_end[pe]
                else:
                    cnt = init_given_both[(pos, pe)]
                tot = sum(cnt.values()) + 0.5 * Vi
                nll -= math.log2((cnt[c0] + 0.5) / tot)
                n += 1
        return nll / max(1, n)

    return {
        "heldout_odd_words": len(odd_words),
        "markov2_bits_per_word": round(tot_nll / len(odd_words), 4),
        "markov2_bits_per_char": round(tot_nll / tot_chars, 4),
        "mid_line_initial_char_entropy_bits": {
            "unigram": round(eval_init_nll("unigram"), 4),
            "given_line_pos": round(eval_init_nll("pos"), 4),
            "given_prev_last_char": round(eval_init_nll("prev_end"), 4),
            "given_both": round(eval_init_nll("both"), 4),
        },
    }


def main() -> None:
    pages_meta, page_order, loci = parse_zl()
    results = {
        "probe_1_bifolium_controlled": probe_1_bifolium_controlled(pages_meta, page_order, loci),
        "probe_2_label_coupling_controlled": probe_2_label_coupling_controlled(pages_meta, page_order, loci),
        "probe_3_gradus_reduplication": probe_3_gradus_reduplication(pages_meta, loci),
        "probe_4_breaks_seam_and_margin": probe_4_breaks_seam_and_margin(pages_meta, loci),
        "probe_5_residual_beyond_markov2": probe_5_residual_beyond_markov2(pages_meta, loci),
    }
    OUT_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
