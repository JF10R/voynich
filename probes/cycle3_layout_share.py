"""How much of a word's edge glyphs does layout alone explain? MI(glyph ; position), bias-corrected
by shuffling glyphs across positions, vs the glyph's entropy. Then the seam after conditioning on position.
Position = (rank from left capped 3, rank from right capped 3, paragraph-line class). Read-only."""
import sys, math, random
from collections import Counter
sys.path.insert(0, sys.argv[1])
from src.voynich_lib import load_ivtff, ZL_PATH, IT_PATH, is_clean_eva
random.seed(51); NP = 40
def H(xs):
    c = Counter(xs); n = len(xs); return -sum(v / n * math.log2(v / n) for v in c.values())
def mi(a, b): return H(a) + H(b) - H(list(zip(a, b)))
def mic(a, b):
    obs = mi(a, b); bb = list(b); nn = []
    for _ in range(NP): random.shuffle(bb); nn.append(mi(a, bb))
    return obs - sum(nn) / NP
def run(name, c):
    first, last, pos, nxt, cur_last, pos2 = [], [], [], [], [], []
    for L in c.loci:
        if not L.is_para: continue
        ws = [t.word for t in L.tokens if is_clean_eva(t.word)]
        if len(ws) < 3: continue
        cls = "first" if L.is_para_start else ("last" if L.is_para_end else "mid")
        for i, w in enumerate(ws):
            p = (min(i, 3), min(len(ws) - 1 - i, 3), cls)
            first.append(w[0]); last.append(w[-1]); pos.append(p)
            if i + 1 < len(ws): cur_last.append(w[-1]); nxt.append(ws[i + 1][0]); pos2.append(p)
    for lab, g in (("first glyph", first), ("last glyph", last)):
        m = mic(g, pos); print(f"{name} {lab}: entropy {H(g):.3f} bit, explained by layout {m:.3f} bit = {m/H(g):.1%}")
    seam = mic(cur_last, nxt)
    # conditional seam: MI(last ; next first | position) = MI(last ; (next, pos)) - MI(last ; pos)
    cond = mic(cur_last, list(zip(nxt, pos2))) - mic(cur_last, pos2)
    print(f"{name} seam {seam:.3f} bit ; seam given position {cond:.3f} bit = {cond/seam:.1%} kept")
run("ZL", load_ivtff(ZL_PATH)); run("IT", load_ivtff(IT_PATH))
