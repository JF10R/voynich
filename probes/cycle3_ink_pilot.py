"""Pilot: does ink darkness along a text line show a re-dip sawtooth (sudden darkening, slow fade),
and do the darkenings fall right after a gap (word start)? argv: page images. No transcription used.
Reversal test: a sawtooth gives positive skew of first differences; a symmetric process gives 0."""
import sys, numpy as np
from PIL import Image
rng = np.random.default_rng(5)
def box(a, r):
    c = np.cumsum(np.cumsum(np.pad(a, ((r + 1, r), (r + 1, r)), mode="edge"), 0), 1)
    k = 2 * r + 1
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)
W = 20
tot_d, tot_after, tot_other = [], [0, 0], [0, 0]
rev = [0, 0]
for path in sys.argv[1:]:
    g = np.asarray(Image.open(path).convert("L"), dtype=np.float64)
    h, w = g.shape; g = g[int(.05 * h):int(.95 * h), int(.08 * w):int(.92 * w)]
    bg = box(g, 40); ink = g < 0.72 * bg
    rows = ink.mean(1); thr = 0.35 * np.percentile(rows, 95); on = rows > thr
    lines = []; s = None
    for y, v in enumerate(on):
        if v and s is None: s = y
        if not v and s is not None:
            if 18 <= y - s <= 90: lines.append((s, y))
            s = None
    diffs = []; n_after = [0, 0]; n_other = [0, 0]; first = []; last = []
    for (a, b) in lines:
        seq = []
        for x in range(0, g.shape[1] - W, W):
            m = ink[a:b, x:x + W]
            seq.append(float((bg[a:b, x:x + W][m] - g[a:b, x:x + W][m]).mean()) if m.sum() >= 25 else None)
        vals = [v for v in seq if v is not None]
        if len(vals) < 25: continue
        sd = np.std(np.diff(vals)); first.append(np.mean(vals[:5])); last.append(np.mean(vals[-5:]))
        for direction, store in ((seq, True), (seq[::-1], False)):
            prev = None; gap = 0
            for v in direction:
                if v is None: gap += 1; continue
                if prev is not None:
                    d = v - prev; jump = d > 1.5 * sd
                    if store:
                        diffs.append(d / sd); tgt = n_after if gap >= 1 else n_other
                        tgt[0] += jump; tgt[1] += 1
                    elif gap >= 1: rev[0] += jump; rev[1] += 1
                prev = v; gap = 0
    d = np.array(diffs); sk = float(((d - d.mean()) ** 3).mean() / d.std() ** 3)
    bs = [float(((x - x.mean()) ** 3).mean() / x.std() ** 3) for x in (rng.choice(d, len(d)) for _ in range(300))]
    print(f"{path.split('/')[-1]:10s} lines={len(lines):3d} steps={len(d):5d} skew(diff)={sk:+.3f} +-{np.std(bs):.3f} | "
          f"P(jump|after gap)={n_after[0]/max(1,n_after[1]):.3f} (n={n_after[1]}) vs P(jump|inside)={n_other[0]/max(1,n_other[1]):.3f} (n={n_other[1]}) | "
          f"line start vs end darkness {np.mean(first):.1f} / {np.mean(last):.1f}")
    tot_d.extend(diffs)
    for i in (0, 1): tot_after[i] += n_after[i]; tot_other[i] += n_other[i]
d = np.array(tot_d); sk = float(((d - d.mean()) ** 3).mean() / d.std() ** 3)
bs = [float(((x - x.mean()) ** 3).mean() / x.std() ** 3) for x in (rng.choice(d, len(d)) for _ in range(300))]
pa, po = tot_after[0] / tot_after[1], tot_other[0] / tot_other[1]
se = (pa * (1 - pa) / tot_after[1] + po * (1 - po) / tot_other[1]) ** 0.5
pr = rev[0] / rev[1]; ser = (pa * (1 - pa) / tot_after[1] + pr * (1 - pr) / rev[1]) ** 0.5
print(f"CONTROL reading right-to-left: jump after gap {pr:.3f} (n={rev[1]}) ; forward minus reverse z={(pa-pr)/ser:.1f}")
print(f"ALL steps={len(d)} skew={sk:+.3f} +-{np.std(bs):.3f} (z={sk/np.std(bs):.1f}) | jump after gap {pa:.3f} vs inside {po:.3f} (z={(pa-po)/se:.1f})")
