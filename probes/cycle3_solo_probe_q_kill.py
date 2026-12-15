"""Kill test for C1: does the top->bottom q- decline survive removing lines with <-> drawing breaks?"""
import sys, random, math
from collections import defaultdict
sys.path.insert(0, sys.argv[1])
from src.voynich_lib import load_ivtff, ZL_PATH, IT_PATH, is_clean_eva
random.seed(11); NP = 400
def run(name, c, drop_break_lines):
    by = defaultdict(list)
    for L in c.loci:
        if not L.is_para or L.is_para_start: continue
        if drop_break_lines and any(t.after_break or t.before_break for t in L.tokens): continue
        ws = [t.word for t in L.tokens if is_clean_eva(t.word)][1:]
        if len(ws) >= 4: by[L.page].append(ws)
    for hn, h in (("all", None), ("hand1", "1"), ("hand2", "2"), ("hand3", "3")):
        def drift(shuf):
            num = 0; n = 0
            for pg, rows in by.items():
                if h and c.pages_meta.get(pg, {}).get("H") != h: continue
                v = [sum(w[0] == "q" for w in ws) / len(ws) for ws in rows]
                if len(v) < 8: continue
                if shuf: random.shuffle(v)
                m = len(v); mx = (m - 1) / 2; my = sum(v) / m
                sxx = sum((i - mx) ** 2 for i in range(m)); syy = sum((x - my) ** 2 for x in v)
                if syy == 0: continue
                num += sum((i - mx) * (x - my) for i, x in enumerate(v)) / math.sqrt(sxx * syy); n += 1
            return num / max(1, n), n
        o, n = drift(False); nn = [drift(True)[0] for _ in range(NP)]
        mu = sum(nn) / NP; sd = (sum((x - mu) ** 2 for x in nn) / NP) ** 0.5
        print(f"{name} drop_break_lines={drop_break_lines} {hn:6s} pages={n:3d} r={o:+.4f} z={(o - mu) / sd:+.2f}")
for nm, p in (("ZL", ZL_PATH), ("IT", IT_PATH)):
    c = load_ivtff(p)
    run(nm, c, False); run(nm, c, True)
