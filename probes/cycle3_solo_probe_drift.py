import sys, random, math
from collections import defaultdict
sys.path.insert(0, sys.argv[1])
from src.voynich_lib import load_ivtff, ZL_PATH, IT_PATH, is_clean_eva
random.seed(7); NP = 400
def run(name, c):
    by = defaultdict(list)
    for L in c.loci:
        if not L.is_para or L.is_para_start: continue          # control 1: drop paragraph-first lines
        ws = [t.word for t in L.tokens if is_clean_eva(t.word)][1:]  # control 2: drop line-first word
        if len(ws) >= 4: by[L.page].append(ws)
    def kshare(ws):
        k = sum(w.count("k") for w in ws); t = sum(w.count("t") for w in ws)
        return k/(k+t) if k+t else None
    stats = {"k_share": kshare, "mean_len": lambda ws: sum(map(len, ws))/len(ws),
             "q_share": lambda ws: sum(w[0]=="q" for w in ws)/len(ws)}
    hands = {"all": None}
    for h in "123": hands["hand"+h] = h
    for hn, h in hands.items():
        for sn, st in stats.items():
            def drift(shuf):
                num = 0; n = 0
                for pg, rows in by.items():
                    if h and c.pages_meta.get(pg, {}).get("H") != h: continue
                    v = [x for x in (st(ws) for ws in rows) if x is not None]
                    if len(v) < 8: continue
                    if shuf: random.shuffle(v)
                    m = len(v); mx = (m-1)/2; my = sum(v)/m
                    sxx = sum((i-mx)**2 for i in range(m)); syy = sum((x-my)**2 for x in v)
                    if syy == 0: continue
                    num += sum((i-mx)*(x-my) for i, x in enumerate(v))/math.sqrt(sxx*syy); n += 1
                return num/max(1, n), n
            o, n = drift(False); nn = [drift(True)[0] for _ in range(NP)]
            mu = sum(nn)/NP; sd = (sum((x-mu)**2 for x in nn)/NP)**0.5
            print(f"{name} {hn:6s} {sn:9s} pages={n:3d} r={o:+.4f} z={(o-mu)/sd:+.2f}")
print("meta sample", list(load_ivtff(ZL_PATH).pages_meta.items())[0])
run("ZL", load_ivtff(ZL_PATH)); run("IT", load_ivtff(IT_PATH))
