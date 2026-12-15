"""Phase 1A raw exogenous shock probe on ZL3b-n.txt (IVTFF Eva-2.0 v3b).

Read-only statistical probe measuring 14 structural anomalies directly from
raw IVTFF lines without consulting any secondary Voynich literature.
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

ZL_PATH = (Path(__file__).resolve().parents[1] / "external/lets_crack_voynich/data/ZL3b-n.txt")
OUT_PATH = (Path(__file__).resolve().parents[1] / "probes/phase1_anomalies_out.json")

HEADER_RE = re.compile(r"^<(f[^.>]+)>\s+<!\s*(.*?)>\s*$")
LOCUS_RE = re.compile(r"^<(f[^.>]+)\.(\d+),([^>]+)>\s+(.*)$")
META_KV_RE = re.compile(r"\$([A-Z])=([A-Za-z0-9]+)")
COMMENT_RE = re.compile(r"<!([^>]*)>")
AT_CODE_RE = re.compile(r"@(\d+);")
ALT_RE = re.compile(r"\[([^:\]]+):[^\]]*\]")
CURLY_RE = re.compile(r"\{([^}]*)\}")


def jsd(p_counts: Counter[str], q_counts: Counter[str]) -> float:
    """Jensen-Shannon divergence in bits between two discrete distributions."""
    keys = set(p_counts) | set(q_counts)
    p_tot = sum(p_counts.values())
    q_tot = sum(q_counts.values())
    if p_tot == 0 or q_tot == 0:
        return 0.0
    div = 0.0
    for k in keys:
        p = p_counts[k] / p_tot
        q = q_counts[k] / q_tot
        m = 0.5 * (p + q)
        if p > 0:
            div += 0.5 * p * math.log2(p / m)
        if q > 0:
            div += 0.5 * q * math.log2(q / m)
    return div


def clean_word(raw: str) -> str:
    """Normalize an EVA token for word-level counts (first alt, strip tags)."""
    w = raw
    w = w.replace("<%>", "").replace("<$>", "").replace("<~>", "")
    w = ALT_RE.sub(r"\1", w)
    w = CURLY_RE.sub(r"\1", w)
    w = w.replace("'", "")
    return w.strip()


def is_clean_eva(w: str) -> bool:
    return bool(w) and "?" not in w and "@" not in w and "<" not in w and ">" not in w


def parse_tokens_from_body(body: str) -> tuple[list[dict], dict]:
    """Parse raw IVTFF locus body preserving <-> drawing breaks and punctuation."""
    comments = COMMENT_RE.findall(body)
    at_codes = AT_CODE_RE.findall(body)
    stripped = COMMENT_RE.sub("", body)
    stripped = stripped.replace("<%>", "").replace("<$>", "").replace("<~>", "")
    # Split around <-> drawing breaks first so we know exact break adjacency
    segments = stripped.split("<->")
    tokens: list[dict] = []
    comma_count = 0
    dot_count = 0
    for seg_idx, seg in enumerate(segments):
        # Split on '.' or ',' while preserving separator type
        parts = re.split(r"([.,])", seg)
        # First non-empty word in segment > 0 immediately follows <->
        first_in_seg = True
        pending_sep = None
        for part in parts:
            if part in (".", ","):
                if part == ",":
                    comma_count += 1
                else:
                    dot_count += 1
                pending_sep = part
                continue
            w = clean_word(part)
            if not w:
                continue
            tokens.append(
                {
                    "word": w,
                    "raw": part,
                    "after_break": (seg_idx > 0 and first_in_seg),
                    "before_break": False,
                    "sep_before": pending_sep,
                    "seg_idx": seg_idx,
                }
            )
            first_in_seg = False
            pending_sep = None
        if seg_idx < len(segments) - 1 and tokens:
            # Mark last token of previous segment as before_break if it came from this seg
            if tokens[-1]["seg_idx"] == seg_idx:
                tokens[-1]["before_break"] = True
    return tokens, {
        "comments": comments,
        "at_codes": at_codes,
        "breaks": len(segments) - 1,
        "commas": comma_count,
        "dots": dot_count,
    }


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def char3_cosine(words_a: Counter[str], words_b: Counter[str]) -> float:
    def grams(c: Counter[str]) -> Counter[str]:
        g: Counter[str] = Counter()
        for w, freq in c.items():
            pw = f"^{w}$"
            for i in range(len(pw) - 2):
                g[pw[i : i + 3]] += freq
        return g

    ga, gb = grams(words_a), grams(words_b)
    if not ga or not gb:
        return 0.0
    dot = sum(ga[k] * gb[k] for k in set(ga) & set(gb))
    na = math.sqrt(sum(v * v for v in ga.values()))
    nb = math.sqrt(sum(v * v for v in gb.values()))
    return dot / (na * nb) if na and nb else 0.0


def pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 3:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return num / (dx * dy) if dx and dy else 0.0


def main() -> None:
    if not ZL_PATH.exists():
        raise FileNotFoundError(f"Missing {ZL_PATH}")

    pages_meta: dict[str, dict[str, str]] = {}
    page_order: list[str] = []
    loci: list[dict] = []
    header_notes_count = 0
    margin_key_pages: list[str] = []

    with ZL_PATH.open("r", encoding="utf-8", errors="replace") as f:
        current_page = None
        for raw_line in f:
            line = raw_line.rstrip("\r\n")
            if not line:
                continue
            if line.startswith("#"):
                header_notes_count += 1
                if "key-like sequence" in line or "roman alphabet" in line:
                    if current_page:
                        margin_key_pages.append(current_page)
                continue
            hm = HEADER_RE.match(line)
            if hm:
                current_page = hm.group(1)
                meta = dict(META_KV_RE.findall(hm.group(2)))
                pages_meta[current_page] = meta
                page_order.append(current_page)
                continue
            lm = LOCUS_RE.match(line)
            if lm:
                page, line_no, tag, body = lm.group(1), int(lm.group(2)), lm.group(3), lm.group(4)
                toks, stats = parse_tokens_from_body(body)
                loci.append(
                    {
                        "page": page,
                        "line_no": line_no,
                        "tag": tag,
                        "is_para": "P" in tag,
                        "is_pt": tag.endswith("=Pt") or "=Pt" in tag,
                        "is_para_start": "<%>" in body,
                        "is_para_end": "<$>" in body,
                        "is_label": tag.startswith("@L") or "+L" in tag or "=L" in tag or "*L" in tag,
                        "tokens": toks,
                        "stats": stats,
                    }
                )

    # 1. Drawing-break (<->) boundary analysis
    line_start_init: Counter[str] = Counter()
    mid_line_init: Counter[str] = Counter()
    post_break_init: Counter[str] = Counter()
    line_end_last: Counter[str] = Counter()
    mid_line_last: Counter[str] = Counter()
    pre_break_last: Counter[str] = Counter()
    post_break_lens: list[int] = []
    pre_break_lens: list[int] = []
    mid_line_lens: list[int] = []
    break_joined_in_vocab = 0
    break_pairs_total = 0

    all_clean_vocab: Counter[str] = Counter()
    for loc in loci:
        for t in loc["tokens"]:
            if is_clean_eva(t["word"]):
                all_clean_vocab[t["word"]] += 1

    for loc in loci:
        if not loc["is_para"]:
            continue
        toks = [t for t in loc["tokens"] if is_clean_eva(t["word"])]
        if len(toks) < 3:
            continue
        for idx, t in enumerate(toks):
            w = t["word"]
            if idx == 0:
                line_start_init[w[0]] += 1
            elif t["after_break"]:
                post_break_init[w[0]] += 1
                post_break_lens.append(len(w))
            elif idx < len(toks) - 1:
                mid_line_init[w[0]] += 1
                mid_line_last[w[-1]] += 1
                mid_line_lens.append(len(w))

            if idx == len(toks) - 1:
                line_end_last[w[-1]] += 1
            elif t["before_break"]:
                pre_break_last[w[-1]] += 1
                pre_break_lens.append(len(w))

            if idx > 0 and t["after_break"] and toks[idx - 1]["before_break"]:
                break_pairs_total += 1
                joined = toks[idx - 1]["word"] + w
                if all_clean_vocab[joined] > 0:
                    break_joined_in_vocab += 1

    # 2. Short / right-justified tail lines (=Pt) vs normal closing (+$) vs mid-paragraph
    pt_lens, pt_tok_counts = [], []
    end_lens, end_tok_counts = [], []
    mid_para_tok_counts = []
    pt_vocab: Counter[str] = Counter()
    non_pt_vocab: Counter[str] = Counter()
    pt_folios: Counter[str] = Counter()
    pt_sec_counts: Counter[str] = Counter()

    for loc in loci:
        if not loc["is_para"]:
            continue
        toks = [t["word"] for t in loc["tokens"] if is_clean_eva(t["word"])]
        if not toks:
            continue
        sec = pages_meta.get(loc["page"], {}).get("I", "?")
        if loc["is_pt"]:
            pt_tok_counts.append(len(toks))
            pt_lens.extend(len(w) for w in toks)
            pt_folios[loc["page"]] += 1
            pt_sec_counts[sec] += 1
            for w in toks:
                pt_vocab[w] += 1
        else:
            for w in toks:
                non_pt_vocab[w] += 1
            if loc["is_para_end"]:
                end_tok_counts.append(len(toks))
                end_lens.extend(len(w) for w in toks)
            elif not loc["is_para_start"]:
                mid_para_tok_counts.append(len(toks))

    pt_exclusive = sum(freq for w, freq in pt_vocab.items() if non_pt_vocab[w] == 0)

    # 3. Physical Bifolium Sheet ($B) vs Reading Order ($P) within multi-bifolium quires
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

    same_bifolium_nonadj_jacc: list[float] = []
    diff_bifolium_adj_jacc: list[float] = []
    same_bifolium_nonadj_cos: list[float] = []
    diff_bifolium_adj_cos: list[float] = []

    for q, plist in quire_pages.items():
        idx_map = {p: i for i, p in enumerate(plist)}
        for i in range(len(plist)):
            for j in range(i + 1, len(plist)):
                p1, p2 = plist[i], plist[j]
                b1 = pages_meta[p1].get("B")
                b2 = pages_meta[p2].get("B")
                if not b1 or not b2:
                    continue
                v1 = set(page_vocab[p1].keys())
                v2 = set(page_vocab[p2].keys())
                # Strip folio suffix r/v to check whether same bifolium sheet but non-adjacent in reading order
                # Note: front/back of same leaf (e.g. f1r vs f1v) are adjacent in reading order; we exclude leaf-mates (j == i+1)
                is_adj = abs(idx_map[p1] - idx_map[p2]) == 1
                if b1 == b2 and not is_adj:
                    same_bifolium_nonadj_jacc.append(jaccard(v1, v2))
                    same_bifolium_nonadj_cos.append(char3_cosine(page_vocab[p1], page_vocab[p2]))
                elif b1 != b2 and is_adj:
                    diff_bifolium_adj_jacc.append(jaccard(v1, v2))
                    diff_bifolium_adj_cos.append(char3_cosine(page_vocab[p1], page_vocab[p2]))

    # 4. Intra-folio Cross-Locus Coupling (Labels vs Paragraphs on same folio vs null same-section folios)
    folio_labels: dict[str, set[str]] = defaultdict(set)
    folio_para_words: dict[str, set[str]] = defaultdict(set)
    for loc in loci:
        ws = {t["word"] for t in loc["tokens"] if is_clean_eva(t["word"])}
        if loc["is_label"]:
            folio_labels[loc["page"]] |= ws
        elif loc["is_para"]:
            folio_para_words[loc["page"]] |= ws

    coupling_by_sec: dict[str, dict] = {}
    paired_folios = [p for p in page_order if folio_labels[p] and folio_para_words[p]]
    sec_groups: dict[str, list[str]] = defaultdict(list)
    for p in paired_folios:
        sec_groups[pages_meta[p].get("I", "?")].append(p)

    for sec, flist in sec_groups.items():
        same_hits = 0
        total_labels = 0
        null_hits = 0
        null_trials = 0
        for p in flist:
            labs = folio_labels[p]
            pwords = folio_para_words[p]
            total_labels += len(labs)
            same_hits += len(labs & pwords)
            others = [q for q in flist if q != p]
            for q in others:
                null_hits += len(labs & folio_para_words[q])
                null_trials += len(labs)
        coupling_by_sec[sec] = {
            "folios": len(flist),
            "labels": total_labels,
            "same_folio_match_rate": round(same_hits / total_labels, 4) if total_labels else 0.0,
            "same_sec_other_folio_match_rate": round(null_hits / null_trials, 4) if null_trials else 0.0,
            "lift": round((same_hits / total_labels) / (null_hits / null_trials), 2)
            if (total_labels and null_trials and null_hits)
            else None,
        }

    # 5. Right-margin compression / line-end anticipation
    pos_lens: dict[str, list[int]] = defaultdict(list)
    line_tok_cnts: list[float] = []
    line_mean_word_lens: list[float] = []
    pos_last_by_hand: dict[str, list[int]] = defaultdict(list)
    pos_mid_by_hand: dict[str, list[int]] = defaultdict(list)

    for loc in loci:
        if not loc["is_para"]:
            continue
        toks = [t["word"] for t in loc["tokens"] if is_clean_eva(t["word"])]
        if len(toks) < 5:
            continue
        hand = pages_meta.get(loc["page"], {}).get("H", "?")
        pos_lens["first"].append(len(toks[0]))
        pos_lens["penultimate"].append(len(toks[-2]))
        pos_lens["last"].append(len(toks[-1]))
        pos_last_by_hand[hand].append(len(toks[-1]))
        for w in toks[1:-2]:
            pos_lens["mid"].append(len(w))
            pos_mid_by_hand[hand].append(len(w))
        line_tok_cnts.append(float(len(toks)))
        line_mean_word_lens.append(sum(len(w) for w in toks) / len(toks))

    # 6. Immediate word reduplication & distant >=3-gram verbatim collisions
    immed_dups_by_lang: dict[str, list[int]] = defaultdict(list)
    para_lines_words: list[tuple[str, str, list[str]]] = []
    for loc in loci:
        if not loc["is_para"]:
            continue
        toks = [t["word"] for t in loc["tokens"] if is_clean_eva(t["word"])]
        lang = pages_meta.get(loc["page"], {}).get("L", "?")
        para_lines_words.append((loc["page"], lang, toks))
        dups = sum(1 for i in range(len(toks) - 1) if toks[i] == toks[i + 1])
        immed_dups_by_lang[lang].append(dups)

    tok_totals_by_lang: Counter[str] = Counter()
    for _, lang, toks in para_lines_words:
        tok_totals_by_lang[lang] += len(toks)

    trigram_pages: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    fourgram_pages: dict[tuple[str, str, str, str], set[str]] = defaultdict(set)
    for page, _, toks in para_lines_words:
        for i in range(len(toks) - 2):
            trigram_pages[(toks[i], toks[i + 1], toks[i + 2])].add(page)
        for i in range(len(toks) - 3):
            fourgram_pages[(toks[i], toks[i + 1], toks[i + 2], toks[i + 3])].add(page)

    multi_page_3grams = [(k, sorted(v)) for k, v in trigram_pages.items() if len(v) >= 2]
    multi_page_4grams = [(k, sorted(v)) for k, v in fourgram_pages.items() if len(v) >= 2]

    # 7. Non-EVA @NNN; symbols, commas vs dots, and specific anomalous clusters
    at_code_counts: Counter[str] = Counter()
    at_code_folios: dict[str, set[str]] = defaultdict(set)
    total_commas = 0
    total_dots = 0
    total_breaks = 0
    for loc in loci:
        total_commas += loc["stats"]["commas"]
        total_dots += loc["stats"]["dots"]
        total_breaks += loc["stats"]["breaks"]
        for c in loc["stats"]["at_codes"]:
            at_code_counts[c] += 1
            at_code_folios[c].add(loc["page"])

    # 8. Marginal word-length / prefix anomaly at line-end vs line-start
    start_q_rate = sum(1 for loc in loci if loc["is_para"] and loc["tokens"] and loc["tokens"][0]["word"].startswith("q")) / max(
        1, sum(1 for loc in loci if loc["is_para"] and loc["tokens"])
    )
    mid_toks_all = [
        t["word"]
        for loc in loci
        if loc["is_para"] and len(loc["tokens"]) >= 3
        for t in loc["tokens"][1:-1]
        if is_clean_eva(t["word"])
    ]
    mid_q_rate = sum(1 for w in mid_toks_all if w.startswith("q")) / max(1, len(mid_toks_all))
    last_toks_all = [
        loc["tokens"][-1]["word"]
        for loc in loci
        if loc["is_para"] and len(loc["tokens"]) >= 2 and is_clean_eva(loc["tokens"][-1]["word"])
    ]
    last_m_rate = sum(1 for w in last_toks_all if w.endswith("m")) / max(1, len(last_toks_all))
    mid_m_rate = sum(1 for w in mid_toks_all if w.endswith("m")) / max(1, len(mid_toks_all))

    out = {
        "corpus_summary": {
            "folios": len(page_order),
            "loci": len(loci),
            "clean_para_tokens": sum(all_clean_vocab.values()),
            "unique_clean_types": len(all_clean_vocab),
            "dots": total_dots,
            "commas": total_commas,
            "drawing_breaks": total_breaks,
            "margin_key_pages": margin_key_pages,
        },
        "anomaly_1_drawing_breaks": {
            "post_break_tokens": sum(post_break_init.values()),
            "jsd_post_break_vs_mid_line_init_bits": round(jsd(post_break_init, mid_line_init), 4),
            "jsd_post_break_vs_line_start_init_bits": round(jsd(post_break_init, line_start_init), 4),
            "jsd_pre_break_vs_mid_line_last_bits": round(jsd(pre_break_last, mid_line_last), 4),
            "jsd_pre_break_vs_line_end_last_bits": round(jsd(pre_break_last, line_end_last), 4),
            "mean_len_pre_break": round(sum(pre_break_lens) / max(1, len(pre_break_lens)), 3),
            "mean_len_post_break": round(sum(post_break_lens) / max(1, len(post_break_lens)), 3),
            "mean_len_mid_line": round(sum(mid_line_lens) / max(1, len(mid_line_lens)), 3),
            "break_pairs_total": break_pairs_total,
            "break_joined_in_vocab_count": break_joined_in_vocab,
            "break_joined_in_vocab_rate": round(break_joined_in_vocab / max(1, break_pairs_total), 4),
        },
        "anomaly_2_pt_tail_lines": {
            "pt_lines_count": len(pt_tok_counts),
            "pt_mean_tokens_per_line": round(sum(pt_tok_counts) / max(1, len(pt_tok_counts)), 2),
            "normal_para_end_mean_tokens": round(sum(end_tok_counts) / max(1, len(end_tok_counts)), 2),
            "mid_para_mean_tokens": round(sum(mid_para_tok_counts) / max(1, len(mid_para_tok_counts)), 2),
            "pt_mean_word_len": round(sum(pt_lens) / max(1, len(pt_lens)), 3),
            "pt_total_tokens": sum(pt_vocab.values()),
            "pt_exclusive_token_rate": round(pt_exclusive / max(1, sum(pt_vocab.values())), 4),
            "pt_sections": dict(pt_sec_counts),
            "pt_top_folios": pt_folios.most_common(10),
        },
        "anomaly_3_bifolium_vs_reading_order": {
            "same_bifolium_nonadj_pairs": len(same_bifolium_nonadj_jacc),
            "same_bifolium_nonadj_mean_jaccard": round(
                sum(same_bifolium_nonadj_jacc) / max(1, len(same_bifolium_nonadj_jacc)), 4
            ),
            "diff_bifolium_adj_pairs": len(diff_bifolium_adj_jacc),
            "diff_bifolium_adj_mean_jaccard": round(
                sum(diff_bifolium_adj_jacc) / max(1, len(diff_bifolium_adj_jacc)), 4
            ),
            "same_bifolium_nonadj_mean_char3_cos": round(
                sum(same_bifolium_nonadj_cos) / max(1, len(same_bifolium_nonadj_cos)), 4
            ),
            "diff_bifolium_adj_mean_char3_cos": round(
                sum(diff_bifolium_adj_cos) / max(1, len(diff_bifolium_adj_cos)), 4
            ),
        },
        "anomaly_4_label_paragraph_coupling": coupling_by_sec,
        "anomaly_5_line_position_and_compression": {
            "mean_len_first": round(sum(pos_lens["first"]) / max(1, len(pos_lens["first"])), 3),
            "mean_len_mid": round(sum(pos_lens["mid"]) / max(1, len(pos_lens["mid"])), 3),
            "mean_len_penultimate": round(sum(pos_lens["penultimate"]) / max(1, len(pos_lens["penultimate"])), 3),
            "mean_len_last": round(sum(pos_lens["last"]) / max(1, len(pos_lens["last"])), 3),
            "corr_tokens_vs_mean_word_len": round(pearson(line_tok_cnts, line_mean_word_lens), 4),
            "by_hand_last_vs_mid": {
                h: {
                    "n_lines": len(pos_last_by_hand[h]),
                    "mean_last": round(sum(pos_last_by_hand[h]) / len(pos_last_by_hand[h]), 3),
                    "mean_mid": round(sum(pos_mid_by_hand[h]) / max(1, len(pos_mid_by_hand[h])), 3),
                }
                for h in sorted(pos_last_by_hand)
                if len(pos_last_by_hand[h]) >= 20
            },
            "q_initial_line_start_rate": round(start_q_rate, 4),
            "q_initial_mid_line_rate": round(mid_q_rate, 4),
            "m_final_line_end_rate": round(last_m_rate, 4),
            "m_final_mid_line_rate": round(mid_m_rate, 4),
        },
        "anomaly_6_reduplication_and_ngrams": {
            "immed_dups_per_1000_by_lang": {
                lang: round(1000.0 * sum(immed_dups_by_lang[lang]) / max(1, tok_totals_by_lang[lang]), 3)
                for lang in sorted(immed_dups_by_lang)
            },
            "multi_page_3grams_count": len(multi_page_3grams),
            "multi_page_4grams_count": len(multi_page_4grams),
            "sample_multi_page_4grams": [
                {"ngram": " ".join(k), "pages": v} for k, v in multi_page_4grams[:15]
            ],
        },
        "anomaly_7_non_eva_codes": {
            "distinct_at_codes": len(at_code_counts),
            "total_at_occurrences": sum(at_code_counts.values()),
            "top_at_codes": [
                {"code": c, "count": cnt, "folios": len(at_code_folios[c])}
                for c, cnt in at_code_counts.most_common(10)
            ],
        },
    }

    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size} bytes)")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
