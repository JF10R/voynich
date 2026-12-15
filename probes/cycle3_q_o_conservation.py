"""Is q- a contextual marker on o- words? Test: is share(qo-) + share(o-) conserved across contexts
where q- is suppressed (labels, after <->, line-first, paragraph-first, bottom of page)? Read-only."""
import sys, json
from collections import Counter, defaultdict
sys.path.insert(0, sys.argv[1])
from src.voynich_lib import load_ivtff, ZL_PATH, IT_PATH, is_clean_eva

def cls(w):
    if w.startswith("qo"): return "qo"
    if w.startswith("q"): return "q_other"
    if w.startswith("o"): return "o"
    return "other"

def run(name, c):
    ctx = defaultdict(Counter); stems = defaultdict(Counter)
    per_page = defaultdict(list)
    for L in c.loci:
        toks = [t for t in L.tokens if is_clean_eva(t.word)]
        if not toks: continue
        if L.is_label:
            for t in toks:
                ctx["label"][cls(t.word)] += 1
                stems["label"][t.word[2:] if t.word.startswith("qo") else t.word[1:] if t.word.startswith("o") else None] += 1 if cls(t.word) in ("qo", "o") else 0
                if cls(t.word) in ("qo", "o"): stems["label_" + cls(t.word)][t.word[2:] if cls(t.word) == "qo" else t.word[1:]] += 1
            continue
        if not L.is_para: continue
        per_page[L.page].append(L)
    for pg, Ls in per_page.items():
        n = len(Ls)
        for i, L in enumerate(Ls):
            toks = [t for t in L.tokens if is_clean_eva(t.word)]
            terc = "page_top" if i < n / 3 else "page_mid" if i < 2 * n / 3 else "page_bottom"
            for j, t in enumerate(toks):
                k = cls(t.word)
                if j == 0 and L.is_para_start: key = "para_first"
                elif j == 0: key = "line_first"
                elif t.after_break: key = "after_drawing"
                elif j == len(toks) - 1: key = "line_last"
                else: key = "mid_line"
                ctx[key][k] += 1
                if key == "mid_line" and not L.is_para_start:
                    ctx[terc][k] += 1
                    if k in ("qo", "o"): stems["mid_" + k][t.word[2:] if k == "qo" else t.word[1:]] += 1
    out = {}
    for key in ["mid_line", "line_last", "line_first", "para_first", "after_drawing", "label", "page_top", "page_mid", "page_bottom"]:
        cn = ctx[key]; N = sum(cn.values())
        out[key] = {"n": N, "qo": round(cn["qo"] / N, 4), "o": round(cn["o"] / N, 4), "qo+o": round((cn["qo"] + cn["o"]) / N, 4), "q_other": round(cn["q_other"] / N, 4)}
    # stem overlap: do qo-X and o-X use the same stems in running text? and do label o-stems look like mid-line qo-stems or o-stems?
    def cos(a, b):
        ks = set(a) | set(b); import math
        na = math.sqrt(sum(v * v for v in a.values())); nb = math.sqrt(sum(v * v for v in b.values()))
        return round(sum(a.get(k, 0) * b.get(k, 0) for k in ks) / (na * nb), 4) if na and nb else None
    out["stem_cosine"] = {"mid_qo_vs_mid_o": cos(stems["mid_qo"], stems["mid_o"]),
                          "label_o_vs_mid_o": cos(stems["label_o"], stems["mid_o"]),
                          "label_o_vs_mid_qo": cos(stems["label_o"], stems["mid_qo"])}
    out["top_stems"] = {k: stems[k].most_common(8) for k in ("mid_qo", "mid_o", "label_o")}
    print(name, json.dumps(out, indent=1))
run("ZL", load_ivtff(ZL_PATH)); run("IT", load_ivtff(IT_PATH))
