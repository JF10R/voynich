"""Do no-message texts reproduce the Voynich seam? Same statistic and chunk size (270 words) as
cycle3_gibberish_seam.py. Texts: Timm & Schinner published self-citation text (upstream checkout),
and Voynich with words shuffled within each page (keeps vocabulary and page drift, breaks adjacency).
Also: are word pairs joined at an uncertain space more often an attested word than pairs at a sure space?"""
import sys, math, random, statistics as st
from collections import Counter, defaultdict
sys.path.insert(0, sys.argv[1])
from src.voynich_lib import load_ivtff, ZL_PATH, IT_PATH, is_clean_eva
random.seed(61); NP = 60
def mi(pairs):
    j = Counter(pairs); N = len(pairs); px = Counter(a for a, _ in pairs); py = Counter(b for _, b in pairs)
    return sum(v / N * math.log2(v * N / (px[a] * py[b])) for (a, b), v in j.items())
def excess(lines):
    pairs = [(a[-1], b[0]) for ws in lines for a, b in zip(ws, ws[1:])]
    ys = [b for _, b in pairs]; nn = []
    for _ in range(NP): random.shuffle(ys); nn.append(mi(list(zip([a for a, _ in pairs], ys))))
    return mi(pairs) - sum(nn) / NP
def chunks(L):
    out = []; i = 0
    while i < len(L):
        ch = []; n = 0
        while i < len(L) and n < 270: ch.append(L[i]); n += len(L[i]); i += 1
        if n >= 200: out.append(excess(ch))
    return out
def show(name, v):
    s = sorted(v); print(f"{name:34s} chunks={len(v):3d} seam excess median {st.median(v):+.3f} IQR [{s[len(s)//4]:+.3f}, {s[3*len(s)//4]:+.3f}]")
tl = [l.split() for l in open(sys.argv[2], encoding="utf-8", errors="replace") if l.strip()]
tl = [l for l in tl if len(l) >= 2]
print("Timm-Schinner text: lines", len(tl), "words", sum(map(len, tl)), "sample", tl[0][:8])
show("TIMM_SCHINNER self-citation", chunks(tl))
for nm, p in (("ZL", ZL_PATH), ("IT", IT_PATH)):
    c = load_ivtff(p); pages = defaultdict(list)
    for l in c.loci:
        if l.is_para:
            ws = [t.word for t in l.tokens if is_clean_eva(t.word)]
            if len(ws) >= 2: pages[l.page].append(ws)
    real = [ws for v in pages.values() for ws in v]; shuf = []
    for v in pages.values():
        pool = [w for ws in v for w in ws]; random.shuffle(pool); k = 0
        for ws in v: shuf.append(pool[k:k + len(ws)]); k += len(ws)
    show(f"VOYNICH_{nm} real", chunks(real)); show(f"VOYNICH_{nm} words shuffled in page", chunks(shuf))
c = load_ivtff(ZL_PATH); types = Counter(t.word for l in c.loci for t in l.tokens if is_clean_eva(t.word))
hit = Counter(); tot = Counter()
for l in c.loci:
    if not l.is_para: continue
    for a, b in zip(l.tokens, l.tokens[1:]):
        if is_clean_eva(a.word) and is_clean_eva(b.word) and not b.after_break:
            tot[b.sep_before] += 1; hit[b.sep_before] += (a.word + b.word) in types
for s in tot: print(f"ZL separator {s!r}: joined pair is an attested word type in {hit[s]/tot[s]:.1%} of {tot[s]} cases")
