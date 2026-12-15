"""Feaster (2022) suggests the [y.q] seam is a by-product of where words sit in the line.
Test: seam MI (last glyph of w_i ; first glyph of w_{i+1}, same line) vs a null that keeps every
word at the same position index (from the left, or from the right) but moves it to another line
of the same page. If the null reproduces the MI, the seam is positional. Read-only."""
import sys, math, random
from collections import Counter, defaultdict
sys.path.insert(0, sys.argv[1])
from src.voynich_lib import load_ivtff, ZL_PATH, IT_PATH, is_clean_eva
random.seed(22); NP = 100
def mi(lines):
    j = Counter()
    for ws in lines:
        for a, b in zip(ws, ws[1:]): j[(a[-1], b[0])] += 1
    N = sum(j.values()); px = Counter(); py = Counter()
    for (a, b), v in j.items(): px[a] += v; py[b] += v
    return sum(v / N * math.log2(v * N / (px[a] * py[b])) for (a, b), v in j.items())
def run(name, c):
    pages = defaultdict(list)
    for L in c.loci:
        if not L.is_para: continue
        ws = [t.word for t in L.tokens if is_clean_eva(t.word)]
        if len(ws) >= 3: pages[L.page].append(ws)
    allL = [ws for v in pages.values() for ws in v]
    obs = mi(allL)
    def null(mode):
        out = []
        for pg, lines in pages.items():
            new = [list(ws) for ws in lines]
            if mode == "within_line":
                for ws in new: random.shuffle(ws)
            else:
                slots = defaultdict(list)
                for li, ws in enumerate(lines):
                    for i in range(len(ws)):
                        slots[i if mode == "left" else i - len(ws)].append((li, i))
                for key, pos in slots.items():
                    vals = [lines[li][i] for li, i in pos]; random.shuffle(vals)
                    for (li, i), v in zip(pos, vals): new[li][i] = v
            out.extend(new)
        return mi(out)
    print(f"{name} observed seam MI = {obs:.4f} bit (n_lines={len(allL)})")
    for mode in ("within_line", "left", "right"):
        v = [null(mode) for _ in range(NP)]; mu = sum(v) / NP; sd = (sum((x - mu) ** 2 for x in v) / NP) ** 0.5
        print(f"{name}   null {mode:11s}: MI = {mu:.4f} +- {sd:.4f}  -> share of seam reproduced = {mu/obs:.1%}, z_obs = {(obs-mu)/sd:.1f}")
run("ZL", load_ivtff(ZL_PATH)); run("IT", load_ivtff(IT_PATH))
