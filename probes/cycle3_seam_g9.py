"""Seam on our own no-message generator G9 (3 seeds, built exactly as exp21's g9 stage, CPU),
same statistic and 270-word chunks as cycle3_seam_nomessage.py; real Currier-B ZL as reference."""
import os, sys, math, random, statistics as st
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from collections import Counter
sys.path.insert(0, sys.argv[1])
import experiments.exp21_residual_beyond_order2_and_seam as E
random.seed(71); NP = 60
def mi(pairs):
    j = Counter(pairs); N = len(pairs); px = Counter(a for a, _ in pairs); py = Counter(b for _, b in pairs)
    return sum(v / N * math.log2(v * N / (px[a] * py[b])) for (a, b), v in j.items())
def excess(lines):
    pairs = [(a[-1], b[0]) for ws in lines for a, b in zip(ws, ws[1:])]
    ys = [b for _, b in pairs]; nn = []
    for _ in range(NP): random.shuffle(ys); nn.append(mi(list(zip([a for a, _ in pairs], ys))))
    return mi(pairs) - sum(nn) / NP
def chunks(pages):
    L = [ln["words"] for pg in pages for ln in pg["lines"] if len(ln["words"]) >= 2]; out = []; i = 0
    while i < len(L):
        ch = []; n = 0
        while i < len(L) and n < 270: ch.append(L[i]); n += len(L[i]); i += 1
        if n >= 200: out.append(excess(ch))
    return out
def show(name, v):
    s = sorted(v); print(f"{name:24s} chunks={len(v):3d} seam excess median {st.median(v):+.3f} IQR [{s[len(s)//4]:+.3f}, {s[3*len(s)//4]:+.3f}]", flush=True)
lay = E.layouts(); ev, od = lay["ZL"]
show("VOYNICH_ZL_B real", chunks(ev + od))
for name, (a, b) in E.build_corpora("g9", lay).items(): show(name, chunks(a + b))
