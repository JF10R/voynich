"""Held-out check of the G9 neighbour step (exp23): measures it was NOT given.
Table given = (last glyph -> next first glyph), lag 1, Even pages. Not given: lag-2 seam,
two-glyph seam (last 2 -> first 2), seam from the second-to-last glyph. Odd pages only for real text."""
import os, sys, math, random, statistics as st
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from collections import Counter, defaultdict
sys.path.insert(0, sys.argv[1])
from src.voynich_lib import ZL_PATH, load_ivtff, load_tokens_tsv
from src.voynich_novel_algos import simulate_g9_pseudoling, train_g9_pseudoling_even
from experiments.exp04_bimodal_scribe_benchmark import extract_subcorpus_layout
NP = 40
def mi(pairs):
    j = Counter(pairs); N = len(pairs); px = Counter(a for a, _ in pairs); py = Counter(b for _, b in pairs)
    return sum(v / N * math.log2(v * N / (px[a] * py[b])) for (a, b), v in j.items())
def exc(pairs, rng):
    ys = [b for _, b in pairs]; nn = []
    for _ in range(NP): rng.shuffle(ys); nn.append(mi(list(zip([a for a, _ in pairs], ys))))
    return mi(pairs) - sum(nn) / NP
def measures(pages, rng):
    L = [ln["words"] for pg in pages for ln in pg["lines"]]
    return {
        "given: last1->first1 lag1": exc([(a[-1], b[0]) for ws in L for a, b in zip(ws, ws[1:])], rng),
        "held: last1->first1 lag2": exc([(a[-1], b[0]) for ws in L for a, b in zip(ws, ws[2:])], rng),
        "held: last2->first2 lag1": exc([(a[-2:], b[:2]) for ws in L for a, b in zip(ws, ws[1:])], rng),
        "held: penult->first1 lag1": exc([(a[-2:-1] or "-", b[0]) for ws in L for a, b in zip(ws, ws[1:])], rng),
        "held: last1->second lag1": exc([(a[-1], b[1:2] or "-") for ws in L for a, b in zip(ws, ws[1:])], rng),
    }
rng = random.Random(81); zl = load_ivtff(ZL_PATH); ev, od = extract_subcorpus_layout(zl, "B")
tsv = defaultdict(list)
for r in load_tokens_tsv("standing_stem"): tsv[r["page"]].extend(pc for pc in r["layer"].split() if pc)
model = train_g9_pseudoling_even(ev, tsv, seed=2026)
rows = {"VOYNICH odd pages": [measures(od, rng)]}
for beta in (0.0, 0.5):
    rows[f"G9 beta={beta}"] = [measures(simulate_g9_pseudoling(od, model, rng, reset_each_line=True, seam_beta=beta), rng) for _ in range(5)]
keys = list(rows["VOYNICH odd pages"][0])
for k in keys:
    print(f"{k:28s} " + " | ".join(f"{n}: {st.mean(d[k] for d in v):.3f}" + (f" [{min(d[k] for d in v):.3f},{max(d[k] for d in v):.3f}]" if len(v) > 1 else "") for n, v in rows.items()))
