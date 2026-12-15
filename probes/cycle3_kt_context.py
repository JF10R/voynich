"""Is k vs t a context marker (t in isolated units: labels, headings; k in running text)? Read-only."""
import sys, math
from collections import Counter, defaultdict
sys.path.insert(0, sys.argv[1])
from src.voynich_lib import load_ivtff, ZL_PATH, IT_PATH, is_clean_eva
def run(name, c):
    kt = defaultdict(Counter); okst = Counter(); otst = Counter()
    pages = defaultdict(list)
    for L in c.loci:
        toks = [t for t in L.tokens if is_clean_eva(t.word)]
        if not toks: continue
        if L.is_label:
            for t in toks:
                for g in "kt": kt["label"][g] += t.word.count(g)
        elif L.is_para: pages[L.page].append((L, toks))
    for pg, Ls in pages.items():
        for L, toks in Ls:
            for j, t in enumerate(toks):
                key = ("para_first" if j == 0 and L.is_para_start else "line_first" if j == 0 else
                       "after_drawing" if t.after_break else "line_last" if j == len(toks) - 1 else "mid_line")
                for g in "kt": kt[key][g] += t.word.count(g)
                w = t.word
                if key == "mid_line":
                    for pre, st in (("ok", okst), ("ot", otst), ("qok", okst), ("qot", otst)):
                        if w.startswith(pre): st[w[len(pre):]] += 1; break
    for key in ["mid_line", "line_last", "line_first", "para_first", "after_drawing", "label"]:
        k, t = kt[key]["k"], kt[key]["t"]
        se = math.sqrt((t / (k + t)) * (k / (k + t)) / (k + t))
        print(f"{name} {key:14s} k={k:5d} t={t:5d} t_share={t/(k+t):.3f} +-{1.96*se:.3f}")
    ks = set(okst) | set(otst)
    cos = sum(okst[s] * otst[s] for s in ks) / math.sqrt(sum(v*v for v in okst.values()) * sum(v*v for v in otst.values()))
    print(f"{name} stems after (q)ok vs (q)ot in running text: cosine={cos:.3f}; top ok {okst.most_common(6)}; top ot {otst.most_common(6)}")
run("ZL", load_ivtff(ZL_PATH)); run("IT", load_ivtff(IT_PATH))
