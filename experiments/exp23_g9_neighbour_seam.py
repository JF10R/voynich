"""Experiment 23: does a neighbour (seam) acceptance step let G9 match the Voynich seam
without degrading its 17 held-out metrics? Currier B, ZL Even fit, Odd layout. Mythos 5.2 & Jeff Noel.

Pre-registered before the first run:
  PASS iff some beta in BETAS gives (1) median seam excess of the draws inside the IQR of real
  Voynich ZL_B 270-word chunks, AND (2) passes_union_17 >= baseline (beta=0) minus 1,
  AND (3) no metric that baseline passes moves further than 2x its tolerance from the target.
  Gate: beta=0 must reproduce the unpatched generator word for word (checked against git HEAD).
Run: PYTHONHASHSEED=0 python -X utf8 experiments/exp23_g9_neighbour_seam.py
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import json
import math
import random
import statistics as st
import subprocess
import sys
import time
import types
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.voynich_lib import IT_PATH, ZL_PATH, load_ivtff, load_tokens_tsv  # noqa: E402
from src.voynich_novel_algos import simulate_g9_pseudoling, train_g9_pseudoling_even  # noqa: E402
from experiments.exp04_bimodal_scribe_benchmark import evaluate_14_metrics, extract_subcorpus_layout  # noqa: E402

BETAS = (0.0, 0.5, 1.0, 1.5, 2.0)
N_DRAWS = 8
NP = 60
OUT = ROOT / "experiments" / "exp23_results.json"


def mi(pairs):
    j = Counter(pairs)
    n = len(pairs)
    px = Counter(a for a, _ in pairs)
    py = Counter(b for _, b in pairs)
    return sum(v / n * math.log2(v * n / (px[a] * py[b])) for (a, b), v in j.items())


def seam_chunks(pages, rng):
    lines = [ln["words"] for pg in pages for ln in pg["lines"] if len(ln["words"]) >= 2]
    out, i = [], 0
    while i < len(lines):
        ch, n = [], 0
        while i < len(lines) and n < 270:
            ch.append(lines[i])
            n += len(lines[i])
            i += 1
        if n < 200:
            continue
        pairs = [(a[-1], b[0]) for ws in ch for a, b in zip(ws, ws[1:])]
        ys = [b for _, b in pairs]
        nn = []
        for _ in range(NP):
            rng.shuffle(ys)
            nn.append(mi(list(zip([a for a, _ in pairs], ys))))
        out.append(mi(pairs) - sum(nn) / NP)
    return out


def iqr(v):
    s = sorted(v)
    return [round(s[len(s) // 4], 4), round(st.median(s), 4), round(s[3 * len(s) // 4], 4)]


def main() -> None:
    t0 = time.perf_counter()
    zl, it = load_ivtff(ZL_PATH), load_ivtff(IT_PATH)
    tsv_by_page: dict[str, list[str]] = defaultdict(list)
    for r in load_tokens_tsv("standing_stem"):
        tsv_by_page[r["page"]].extend(pc for pc in r["layer"].split() if pc)
    ev, od = extract_subcorpus_layout(zl, "B")
    it_ev, it_od = extract_subcorpus_layout(it, "B")
    model = train_g9_pseudoling_even(ev, tsv_by_page, seed=2026)

    # Gate: beta=0 identical to the committed generator
    old_src = subprocess.run(["git", "-C", str(ROOT), "show", "HEAD:src/voynich_novel_algos.py"], capture_output=True, check=True).stdout.decode("utf-8")
    old = types.ModuleType("old_algos")
    old.__file__ = str(ROOT / "src" / "voynich_novel_algos.py")
    exec(compile(old_src, "old_algos", "exec"), old.__dict__)
    a = old.simulate_g9_pseudoling(od, model, random.Random(7), reset_each_line=True)
    b = simulate_g9_pseudoling(od, model, random.Random(7), reset_each_line=True, seam_beta=0.0)
    identical = [ln["words"] for pg in a for ln in pg["lines"]] == [ln["words"] for pg in b for ln in pg["lines"]]
    print(f"[gate] beta=0 identical to HEAD generator: {identical}", flush=True)

    rng = random.Random(20261223)
    target = evaluate_14_metrics(od, model["even_vocab"], rng)
    real = {"ZL_B": iqr(seam_chunks(ev + od, rng)), "IT_B": iqr(seam_chunks(it_ev + it_od, rng))}
    print("[real] seam excess [q1, median, q3]:", real, flush=True)

    res = {}
    for beta in BETAS:
        draws, seams = [], []
        for _ in range(N_DRAWS):
            sim = simulate_g9_pseudoling(od, model, rng, reset_each_line=True, seam_beta=beta)
            draws.append(evaluate_14_metrics(sim, model["even_vocab"], rng))
            seams.append(st.median(seam_chunks(sim, rng)))
        met, union = {}, 0
        for k, tv in target.items():
            vals = [d[k] for d in draws]
            mean_v = sum(vals) / len(vals)
            tol = max(abs(tv) * 0.20, 0.015)
            ok = (min(vals) <= tv <= max(vals)) or abs(mean_v - tv) <= tol
            union += ok
            met[k] = {"target": tv, "mean": round(mean_v, 4), "min": round(min(vals), 4), "max": round(max(vals), 4),
                      "pass": bool(ok), "miss_in_tol": round(abs(mean_v - tv) / tol, 2)}
        res[str(beta)] = {"seam_median_of_draws": round(st.median(seams), 4), "seam_min": round(min(seams), 4),
                          "seam_max": round(max(seams), 4), "passes_union": union, "n_metrics": len(target), "metrics": met}
        print(f"[beta={beta}] seam median {res[str(beta)]['seam_median_of_draws']:.3f} "
              f"[{min(seams):.3f}, {max(seams):.3f}] | passes {union}/{len(target)} | failing: "
              f"{[k for k, v in met.items() if not v['pass']]}", flush=True)

    base = res["0.0"]
    q1, _, q3 = real["ZL_B"]
    verdicts = {}
    for beta in BETAS[1:]:
        r = res[str(beta)]
        c1 = q1 <= r["seam_median_of_draws"] <= q3
        c2 = r["passes_union"] >= base["passes_union"] - 1
        c3 = all(r["metrics"][k]["miss_in_tol"] <= 2.0 for k, v in base["metrics"].items() if v["pass"])
        verdicts[str(beta)] = {"c1_seam_in_real_iqr": bool(c1), "c2_passes_kept": bool(c2), "c3_no_large_regression": bool(c3)}
    verdict = "INCONCLUSIVE" if not identical else ("PASS" if any(all(v.values()) for v in verdicts.values()) else "FAIL")
    OUT.write_text(json.dumps({"betas": BETAS, "n_draws": N_DRAWS, "gate_beta0_identical": identical, "real_seam_iqr": real,
                               "variants": res, "criteria": verdicts, "verdict": verdict,
                               "runtime_sec": round(time.perf_counter() - t0, 1)}, indent=1, ensure_ascii=False), encoding="utf-8")
    print("criteria:", verdicts, "\nVERDICT:", verdict, f"({time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
