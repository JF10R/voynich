"""Rozanova & Temerev (arXiv 2608.17096) report that transcriber-uncertain spaces behave like
word-internal junctures. Test on our seam: MI(last glyph ; next first glyph) across certain
spaces vs uncertain spaces, each against its own within-type shuffle. Read-only."""
import sys, math, random
from collections import Counter, defaultdict
sys.path.insert(0, sys.argv[1])
from src.voynich_lib import load_ivtff, ZL_PATH, IT_PATH, is_clean_eva
random.seed(31); NP = 200
def mi(pairs):
    j = Counter(pairs); N = len(pairs); px = Counter(a for a, _ in pairs); py = Counter(b for _, b in pairs)
    return sum(v / N * math.log2(v * N / (px[a] * py[b])) for (a, b), v in j.items())
def run(name, c):
    by = defaultdict(list); seps = Counter()
    for L in c.loci:
        if not L.is_para: continue
        t = L.tokens
        for a, b in zip(t, t[1:]):
            if not (is_clean_eva(a.word) and is_clean_eva(b.word)) or b.after_break: continue
            seps[b.sep_before] += 1
            by[b.sep_before].append((a.word[-1], b.word[0]))
    print(name, "separator counts:", dict(seps))
    for s, pairs in by.items():
        if len(pairs) < 300: continue
        obs = mi(pairs); ys = [b for _, b in pairs]; nn = []
        for _ in range(NP):
            random.shuffle(ys); nn.append(mi(list(zip([a for a, _ in pairs], ys))))
        mu = sum(nn) / NP; sd = (sum((x - mu) ** 2 for x in nn) / NP) ** 0.5
        q = sum(1 for _, b in pairs if b == "q") / len(pairs); yq = sum(1 for a, b in pairs if a == "y" and b == "q") / max(1, sum(1 for a, _ in pairs if a == "y"))
        print(f"{name} sep={s!r:6} n={len(pairs):6d} seam MI={obs:.4f} excess over shuffle={obs-mu:.4f} (z={(obs-mu)/sd:.1f}) | next word q-: {q:.3f} | q- after -y: {yq:.3f}")
run("ZL", load_ivtff(ZL_PATH)); run("IT", load_ivtff(IT_PATH))
