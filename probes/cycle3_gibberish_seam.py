"""Do human-written meaningless texts (Gaskell & Bowern 2022, 38 samples) show a between-word seam?
Compared with Voynich chunks of the same size. argv: repo root, path to gibberish_transcriptions.zip"""
import sys, math, random, zipfile, re, statistics as st
from collections import Counter
sys.path.insert(0, sys.argv[1])
random.seed(41); NP = 60
def mi(pairs):
    j = Counter(pairs); N = len(pairs); px = Counter(a for a, _ in pairs); py = Counter(b for _, b in pairs)
    return sum(v / N * math.log2(v * N / (px[a] * py[b])) for (a, b), v in j.items())
def stats(lines):
    pairs = [(a[-1], b[0]) for ws in lines for a, b in zip(ws, ws[1:])]
    if len(pairs) < 60: return None
    obs = mi(pairs); ys = [b for _, b in pairs]; nn = []
    for _ in range(NP):
        random.shuffle(ys); nn.append(mi(list(zip([a for a, _ in pairs], ys))))
    rep = sum(1 for ws in lines for a, b in zip(ws, ws[1:]) if a == b) / len(pairs)
    return obs - sum(nn) / NP, rep, len(pairs)
def summarize(name, rows):
    ex = [r[0] for r in rows]; rp = [r[1] for r in rows]
    print(f"{name:26s} samples={len(rows):3d} seam excess bits: median {st.median(ex):+.3f}  IQR [{sorted(ex)[len(ex)//4]:+.3f}, {sorted(ex)[3*len(ex)//4]:+.3f}]  max {max(ex):+.3f} | immediate repeat rate median {st.median(rp):.4f}")
z = zipfile.ZipFile(sys.argv[2]); rows = []
for n in z.namelist():
    if n.endswith("/"): continue
    txt = z.read(n).decode("utf-8", "replace").lower()
    lines = [[w for w in re.findall(r"[^\W\d_]+", l)] for l in txt.splitlines()]
    r = stats([l for l in lines if len(l) >= 2])
    if r: rows.append(r)
summarize("HUMAN_GIBBERISH", rows)
from src.voynich_lib import load_ivtff, ZL_PATH, IT_PATH, is_clean_eva, load_historical_words
for nm, p in (("VOYNICH_ZL", ZL_PATH), ("VOYNICH_IT", IT_PATH)):
    c = load_ivtff(p); L = [[t.word for t in l.tokens if is_clean_eva(t.word)] for l in c.loci if l.is_para]
    L = [l for l in L if len(l) >= 2]; rows = []; i = 0
    while i < len(L):
        chunk = []; n = 0
        while i < len(L) and n < 270: chunk.append(L[i]); n += len(L[i]); i += 1
        r = stats(chunk)
        if r and n >= 200: rows.append(r)
    summarize(nm + " (270-word chunks)", rows)
for key in ("latin_herbal_egerton747", "catalan_tirant", "northit_bologna_ricettario"):
    try:
        w = load_historical_words(key, 30000); rows = []
        for s in range(0, len(w) - 270, 270):
            ch = w[s:s + 270]; r = stats([ch[k:k + 9] for k in range(0, 270, 9)])
            if r: rows.append(r)
        summarize("PROSE " + key[:18], rows[:110])
    except Exception as e: print("skip", key, e)
