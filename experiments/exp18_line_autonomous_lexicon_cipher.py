"""Experiment 18 (cycle 3): Line-autonomous lexicon cipher (nomenclator) test.

Open route left by FINDINGS_EN "Remaining caveats": each Voynich word (seam-peeled skeleton)
stands for one plaintext word; each line is encoded independently, word order free.
Order-free test: line-bag PPMI geometry of Voynich types vs 40 period corpora, aligned by
fused entropic Gromov-Wasserstein (GPU), scored by held-out Odd-folio line-cloze gain.
Stages (each < 8 min): calib | controls | null --tr ZL|IT --draws a:b | real | ladder | report.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")

from src.voynich_lib import (  # noqa: E402
    HISTORICAL_40_CORPORA,
    IT_PATH,
    ZL_PATH,
    load_historical_words,
    load_ivtff,
    load_tokens_tsv,
    peel_skeleton,
)
from experiments.exp04_bimodal_scribe_benchmark import extract_subcorpus_layout  # noqa: E402
from src.voynich_novel_algos import simulate_g9_pseudoling, train_g9_pseudoling_even  # noqa: E402

OUT_PATH = Path(__file__).resolve().parents[1] / "experiments/exp18_results.json"

# ======================= PRE-REGISTRATION (frozen before any real-Voynich run) =======================
PREREG = {
    "hypothesis": (
        "H18: Currier-B Voynich is a line-autonomous word-level codebook of a natural-language text: "
        "each peeled word skeleton stands for one plaintext word, lines encoded independently, "
        "within-line order free. Then the line-bag co-occurrence geometry of Voynich types is "
        "isomorphic to that of plaintext words, and a GW alignment fitted on Even folios to some "
        "period corpus predicts which types co-occur in held-out Odd lines."
    ),
    "primary_unit": "full_skel (peel_skeleton core|end, position-aware), Currier B paragraph lines",
    "secondary_units": ["core_skel (Currier B)"],
    "K_types": 150,
    "ref_word_cap": 200000,
    "primary_metric": (
        "G_odd = Odd-folio line-cloze gain (bits/token) of P(v|line context) ~ p_even(v)*exp(beta*mean_u R[pi(u),pi(v)]) "
        "over unigram p_even, where corpus c* = argmax Even in-sample gain over the 40 corpora, pi = fused-GW map fitted "
        "on Even lines only, beta chosen on Even only"
    ),
    "negative_control": "NEG_G9_LineReset: 100 draws per transcription, same layout, identical pipeline incl. Even-side c* selection",
    "pass_threshold": (
        "PASS iff, for BOTH ZL and IT, G_odd(real) > max over 100 G9 draws of G_odd (empirical p <= 1/101 < 0.01) "
        "AND c*(ZL) == c*(IT). Positive control must clear the same gate vs the ZL G9 null with c* in the plaintext language."
    ),
    "verdict_table": {
        "pos_TierB_1x_not_detected": "INCONCLUSIVE (unicity bound = smallest ladder size that recovers)",
        "pos_detected_and_voynich_not_above_null": "FAIL",
        "pos_detected_and_voynich_passes_both": "PASS (still no reading claimed)",
    },
    "n_primary_comparisons": 2,
    "multiplicity": "primary: conjunction ZL & IT, single selected corpus each (selection inside null too); "
    "secondary 40-corpus table: permutation max-statistic over corpora vs G9 draws; core_skel family: Bonferroni x2",
    "claims_plaintext_reading": False,
    "amendments": [
        "A1 (after stage 'controls', BEFORE any real-Voynich number): Tier-B Latin plant gave G_odd=+0.188 (G9 draws ~-0.03) "
        "but Even-side selection picked arabic_avicenna_qanun. Positive detection is therefore redefined as language-agnostic: "
        "G_odd > G9-null max. Correct-language selection is reported separately (original rule also reported). Voynich PASS rule unchanged."
    ],
    # solver hyperparameters; ALPHA_FREQ chosen in stage 'calib' on a Portuguese Tier-A 2x plant only
    "ALPHA_FREQ": 0.6,  # frozen after calib (Portuguese Tier-A 2x plant): best held-out plant gain, before any real-Voynich run
    "GW_RESTARTS": 8,
    "BETAS": [0.0, 0.03, 0.1, 0.3, 1.0, 3.0],
    "seeds": {"master": 18018, "g9_train": 2026, "g9_draw_base": 1800000, "plant": 18101},
}
N_NULL = 100
CORPUS_KEYS = list(HISTORICAL_40_CORPORA.keys())
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LN2 = math.log(2.0)


# ----------------------------------------------------------------------------- data helpers
def load_json() -> dict:
    if OUT_PATH.exists():
        return json.loads(OUT_PATH.read_text(encoding="utf-8"))
    return {}


def save_json(update: dict) -> None:
    d = load_json()
    d["prereg"] = PREREG
    for k, v in update.items():
        if isinstance(v, dict) and isinstance(d.get(k), dict):
            d[k].update(v)
        else:
            d[k] = v
    OUT_PATH.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")


def line_types(ln: dict, gran: str) -> list[str]:
    ws = ln["words"]
    L = len(ws)
    return [
        peel_skeleton(w, is_line_first=(i == 0), is_line_last=(i == L - 1), is_para_start=(i == 0 and ln["is_para_start"]))[gran]
        for i, w in enumerate(ws)
    ]


def stream_bags(pages: list[dict], gran: str) -> list[list[str]]:
    return [line_types(ln, gran) for pg in pages for ln in pg["lines"]]


def line_len_hist(pages: list[dict]) -> list[int]:
    return [len(ln["words"]) for pg in pages for ln in pg["lines"]]


def chunk_lines(words: list[str], lens: list[int], rng: random.Random) -> list[list[str]]:
    out, pos = [], 0
    while pos < len(words):
        n = rng.choice(lens)
        out.append(words[pos : pos + n])
        pos += n
    return out


def vocab_of(bags: list[list[str]], K: int) -> tuple[list[str], np.ndarray]:
    cnt = Counter(t for b in bags for t in b)
    top = cnt.most_common(K)
    return [t for t, _ in top], np.array([c for _, c in top], dtype=np.float64)


def bag_ids(bags: list[list[str]], t2i: dict[str, int]) -> list[list[int]]:
    return [sorted({t2i[t] for t in b if t in t2i}) for b in bags]


def ppmi_norm(id_bags: list[list[int]], K: int) -> np.ndarray:
    X = np.zeros((len(id_bags), K), dtype=np.float32)
    for r, s in enumerate(id_bags):
        X[r, s] = 1.0
    C = (X.T @ X).astype(np.float64)
    np.fill_diagonal(C, 0.0)
    tot = C.sum()
    if tot <= 0:
        return np.zeros((K, K))
    row = C.sum(1)
    pa = row / tot
    pc = row ** 0.75
    pc = pc / pc.sum()
    with np.errstate(divide="ignore"):
        pmi = np.log(np.maximum(C, 1e-12) / tot) - np.log(np.maximum(pa, 1e-12))[:, None] - np.log(np.maximum(pc, 1e-12))[None, :]
    P = np.where(C > 0, np.maximum(pmi, 0.0), 0.0)
    P = 0.5 * (P + P.T)
    np.fill_diagonal(P, 0.0)
    m = P[~np.eye(K, dtype=bool)].mean()
    return P / max(m, 1e-9)


# ----------------------------------------------------------------------------- references
def build_reference(words: list[str], lens: list[int], K: int, seed: int) -> dict:
    rng = random.Random(seed)
    lines = chunk_lines(words, lens, rng)
    voc, cnt = vocab_of(lines, K)
    t2i = {t: i for i, t in enumerate(voc)}
    R = ppmi_norm(bag_ids(lines, t2i), K)
    return {"vocab": voc, "R": R, "logf": np.log(cnt / cnt.sum()), "n_words": len(words)}


def build_all_references(lens: list[int], K: int, substitute: dict[str, list[str]] | None = None, drop: tuple[str, ...] = ()) -> tuple[list[str], list[dict]]:
    keys, refs = [], []
    for i, k in enumerate(CORPUS_KEYS):
        if k in drop:
            continue
        ws = substitute[k] if substitute and k in substitute else load_historical_words(k, max_words=PREREG["ref_word_cap"])
        keys.append(k)
        refs.append(build_reference(ws, lens, K, seed=PREREG["seeds"]["master"] + i))
    return keys, refs


# ----------------------------------------------------------------------------- fused GW (GPU, batched)
def _sinkhorn(logits: torch.Tensor, n_it: int) -> torch.Tensor:
    K = logits.shape[-1]
    lm = -math.log(K)
    lt = logits
    for _ in range(n_it):
        lt = lt - torch.logsumexp(lt, dim=-1, keepdim=True) + lm
        lt = lt - torch.logsumexp(lt, dim=-2, keepdim=True) + lm
    return torch.exp(lt)


def fgw_batch(A: np.ndarray, fa: np.ndarray, Bs: np.ndarray, fbs: np.ndarray, alpha: float, R: int, seed: int) -> np.ndarray:
    """Return hard maps pi (C,K): stream type i -> reference word pi[c,i]."""
    C, K, _ = Bs.shape
    g = torch.Generator(device=DEV)
    g.manual_seed(seed)
    A_t = torch.tensor(A, device=DEV, dtype=torch.float32)
    B_t = torch.tensor(Bs, device=DEV, dtype=torch.float32)
    fa_t = torch.tensor(fa, device=DEV, dtype=torch.float32)
    fb_t = torch.tensor(fbs, device=DEV, dtype=torch.float32)
    M = (fa_t[None, :, None] - fb_t[:, None, :]) ** 2
    M = M / M.mean(dim=(1, 2), keepdim=True).clamp_min(1e-9)
    constC = (A_t ** 2).mean(1)[None, :, None] + (B_t ** 2).mean(2)[:, None, :]
    init = torch.empty((C, R, K, K), device=DEV)
    init[:, 0] = -M / 0.1
    if R > 1:
        u = torch.rand((C, R - 1, K, K), device=DEV, generator=g).clamp(1e-9, 1 - 1e-9)
        init[:, 1:] = -torch.log(-torch.log(u)) * 3.0 - M[:, None] / 1.0
    with torch.no_grad():
        T = _sinkhorn(init, 30)
        for eps in np.geomspace(0.5, 0.004, 45):
            cross = torch.einsum("ij,crjl,clk->crik", A_t, T, B_t)
            cost = (1 - alpha) * (constC[:, None] - 2.0 * cross) + alpha * M[:, None]
            T = _sinkhorn(-cost / float(eps), 25)
    Tn = T.cpu().numpy()
    Mn = M.cpu().numpy()
    pis = np.zeros((C, K), dtype=np.int64)
    for c in range(C):
        best, best_pi = 1e18, None
        for r in range(R):
            _, col = linear_sum_assignment(-Tn[c, r])
            Bp = Bs[c][np.ix_(col, col)]
            obj = (1 - alpha) * float(np.mean((A - Bp) ** 2)) + alpha * float(np.mean(Mn[c, np.arange(K), col]))
            if obj < best:
                best, best_pi = obj, col
        pis[c] = best_pi
    return pis


def freq_only_map(fa: np.ndarray, fb: np.ndarray) -> np.ndarray:
    M = (fa[:, None] - fb[None, :]) ** 2
    _, col = linear_sum_assignment(M)
    return col


# ----------------------------------------------------------------------------- cloze gain
def instances(id_bags: list[list[int]], K: int) -> tuple[torch.Tensor, torch.Tensor]:
    rows, ys = [], []
    for s in id_bags:
        if len(s) < 2:
            continue
        for v in s:
            x = np.zeros(K, dtype=np.float32)
            x[s] = 1.0
            x[v] = 0.0
            rows.append(x / (len(s) - 1))
            ys.append(v)
    return torch.tensor(np.array(rows), device=DEV), torch.tensor(ys, device=DEV, dtype=torch.long)


def cloze_gains(X: torch.Tensor, y: torch.Tensor, logp: torch.Tensor, Rm: torch.Tensor, betas: list[float]) -> np.ndarray:
    """Return gains (C, n_beta) in bits/token vs unigram."""
    H = torch.einsum("nk,ckj->cnj", X, Rm)
    base = torch.log_softmax(logp, 0)[y].mean()
    out = []
    for b in betas:
        lp = torch.log_softmax(logp[None, None, :] + b * H, dim=-1)
        ll = lp.gather(2, y[None, :, None].expand(H.shape[0], -1, 1)).squeeze(-1).mean(1)
        out.append(((ll - base) / LN2).cpu().numpy())
    return np.stack(out, 1)


def evaluate_stream(ev_bags: list[list[str]], od_bags: list[list[str]], keys: list[str], refs: list[dict], seed: int, keep_pis: bool = False) -> dict:
    K = PREREG["K_types"]
    voc, cnt = vocab_of(ev_bags, K)
    t2i = {t: i for i, t in enumerate(voc)}
    ev_ids, od_ids = bag_ids(ev_bags, t2i), bag_ids(od_bags, t2i)
    A = ppmi_norm(ev_ids, K)
    fa = np.log(cnt / cnt.sum())
    Bs = np.stack([r["R"] for r in refs])
    fbs = np.stack([r["logf"] for r in refs])
    pis = fgw_batch(A, fa, Bs, fbs, PREREG["ALPHA_FREQ"], PREREG["GW_RESTARTS"], seed)
    Rm = torch.tensor(np.stack([Bs[c][np.ix_(pis[c], pis[c])] for c in range(len(refs))]), device=DEV, dtype=torch.float32)
    logp = torch.tensor(np.log((cnt + 0.5) / (cnt + 0.5).sum()), device=DEV, dtype=torch.float32)
    Xe, ye = instances(ev_ids, K)
    Xo, yo = instances(od_ids, K)
    betas = PREREG["BETAS"]
    ge = cloze_gains(Xe, ye, logp, Rm, betas)
    go = cloze_gains(Xo, yo, logp, Rm, betas)
    bidx = ge.argmax(1)
    even_gain = ge[np.arange(len(refs)), bidx]
    odd_gain = go[np.arange(len(refs)), bidx]
    cstar = int(np.argmax(even_gain))
    # internal-structure diagnostic: Voynich-even PPMI itself as predictor (identity map)
    Ri = torch.tensor(A[None], device=DEV, dtype=torch.float32)
    gi_e = cloze_gains(Xe, ye, logp, Ri, betas)[0]
    gi_o = cloze_gains(Xo, yo, logp, Ri, betas)[0]
    res = {
        "selected_corpus": keys[cstar],
        "G_odd": round(float(odd_gain[cstar]), 6),
        "G_even_selected": round(float(even_gain[cstar]), 6),
        "per_corpus_odd": {k: round(float(x), 6) for k, x in zip(keys, odd_gain)},
        "per_corpus_even": {k: round(float(x), 6) for k, x in zip(keys, even_gain)},
        "internal_gain_odd": round(float(gi_o[int(gi_e.argmax())]), 6),
        "n_even_inst": int(len(ye)),
        "n_odd_inst": int(len(yo)),
        "vocab_token_coverage_even": round(float(cnt.sum() / max(1, sum(len(b) for b in ev_bags))), 4),
    }
    if keep_pis:
        res["_pis"], res["_voc"], res["_fa"] = pis, voc, fa
    return res


# ----------------------------------------------------------------------------- planted codebook cipher
def voynich_class_pools(pages: list[dict], gran: str) -> tuple[dict[str, list[str]], list[str], dict]:
    pools: dict[str, list[str]] = defaultdict(list)
    seam: dict[str, Counter] = defaultdict(Counter)
    for pg in pages:
        for ln in pg["lines"]:
            ws = ln["words"]
            for i, w in enumerate(ws):
                pools[peel_skeleton(w)[gran]].append(w)
                if i > 0:
                    seam[ws[i - 1][-1]][w[0]] += 1
    order = [c for c, _ in sorted(pools.items(), key=lambda kv: -len(kv[1]))]
    return pools, order, seam


def interleave(ev: list[dict], od: list[dict]) -> list[tuple[str, int]]:
    seq = []
    for i in range(max(len(ev), len(od))):
        if i < len(ev):
            seq.append(("ev", i))
        if i < len(od):
            seq.append(("od", i))
    return seq


def replicate(pages: list[dict], k: int) -> list[dict]:
    return [{"page": f"{p['page']}_r{r}", "lines": p["lines"]} for r in range(k) for p in pages]


def plant_codebook(plain: list[str], ev_lay: list[dict], od_lay: list[dict], pools: dict, order: list[str], seam: dict,
                   gran: str, rng: random.Random, unigram: bool = False) -> tuple[list[dict], list[dict], dict, float]:
    """Random word->class codebook, sequential plaintext lines, within-line shuffle, Voynich seam dressing."""
    cnt = Counter(plain)
    types = [t for t, _ in cnt.most_common()]
    cls = order[:]
    rng.shuffle(cls)
    code: dict[str, str] = {}
    n_u = min(len(types), len(cls))
    for t, c in zip(types[:n_u], cls[:n_u]):
        code[t] = c
    tail = order[len(order) // 2 :]
    for t in types[n_u:]:
        code[t] = rng.choice(tail)
    uni_items, uni_w = list(cnt.keys()), list(cnt.values())
    pos = rng.randrange(len(plain))
    out = {"ev": [dict(p, lines=[]) for p in ev_lay], "od": [dict(p, lines=[]) for p in od_lay]}
    hit = tot = 0
    for side, idx in interleave(ev_lay, od_lay):
        lay = ev_lay if side == "ev" else od_lay
        for ln in lay[idx]["lines"]:
            n = len(ln["words"])
            if unigram:
                pw = rng.choices(uni_items, weights=uni_w, k=n)
            else:
                pw = [plain[(pos + j) % len(plain)] for j in range(n)]
                pos += n
            rng.shuffle(pw)
            ws: list[str] = []
            for p in pw:
                pool = pools[code[p]]
                cands = [rng.choice(pool) for _ in range(6)]
                if ws:
                    sc = seam.get(ws[-1][-1], Counter())
                    wts = [sc.get(c[0], 0) + 1.0 for c in cands]
                    ws.append(rng.choices(cands, weights=wts)[0])
                else:
                    ws.append(cands[0])
            new_ln = {**ln, "words": ws}
            for j, t in enumerate(line_types(new_ln, gran)):
                hit += int(t == code[pw[j]])
                tot += 1
            out[side][idx]["lines"].append(new_ln)
    inv = _inv_unique(code)
    return out["ev"], out["od"], inv, hit / max(1, tot)


def _inv_unique(code: dict[str, str]) -> dict[str, str]:
    cc = Counter(code.values())
    return {c: t for t, c in code.items() if cc[c] == 1}


def key_accuracy(res: dict, inv: dict, ref: dict, c_idx: int) -> dict:
    voc, pis, fa = res["_voc"], res["_pis"][c_idx], res["_fa"]
    rvoc = ref["vocab"]
    r2i = {w: i for i, w in enumerate(rvoc)}
    elig = [i for i, t in enumerate(voc) if t in inv and inv[t] in r2i]
    if not elig:
        return {"n_eligible": 0}
    fmap = freq_only_map(fa, ref["logf"])
    acc = sum(1 for i in elig if pis[i] == r2i[inv[voc[i]]]) / len(elig)
    acc_f = sum(1 for i in elig if fmap[i] == r2i[inv[voc[i]]]) / len(elig)
    top50 = [i for i in elig if i < 50]
    acc50 = sum(1 for i in top50 if pis[i] == r2i[inv[voc[i]]]) / max(1, len(top50))
    return {"n_eligible": len(elig), "acc_gw": round(acc, 4), "acc_freq_only": round(acc_f, 4), "acc_gw_top50": round(acc50, 4), "chance": round(1 / len(rvoc), 4)}


# ----------------------------------------------------------------------------- context
class Ctx:
    def __init__(self) -> None:
        self.zl = load_ivtff(ZL_PATH)
        self.it = load_ivtff(IT_PATH)
        self.lay = {"ZL": extract_subcorpus_layout(self.zl, "B"), "IT": extract_subcorpus_layout(self.it, "B")}
        ev, od = self.lay["ZL"]
        self.lens = line_len_hist(ev + od)
        self._tsv = None

    def tsv(self) -> dict:
        if self._tsv is None:
            by = defaultdict(list)
            for r in load_tokens_tsv("standing_stem"):
                by[r["page"]].extend(x for x in r["layer"].split() if x)
            self._tsv = by
        return self._tsv


def strip_private(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


# ----------------------------------------------------------------------------- stages
def stage_calib(ctx: Ctx) -> None:
    """Tune ALPHA_FREQ on a Portuguese Tier-A 2x plant (never on Voynich, never on reported controls)."""
    ev, od = ctx.lay["ZL"]
    gran = "full_skel"
    pools, order, seam = voynich_class_pools(ev + od, gran)
    allw = load_historical_words("portuguese_duarte", max_words=10**7)
    n1 = sum(ctx.lens)
    plain, rest = allw[: 2 * n1], allw[2 * n1 :]
    ref = build_reference(rest, ctx.lens, PREREG["K_types"], seed=7)
    rng = random.Random(PREREG["seeds"]["plant"] + 900)
    pe, po, inv, rt = plant_codebook(plain, replicate(ev, 2), replicate(od, 2), pools, order, seam, gran, rng)
    ne, no_, _, _ = plant_codebook(plain, replicate(ev, 2), replicate(od, 2), pools, order, seam, gran, random.Random(5), unigram=True)
    out = {"roundtrip": round(rt, 4)}
    frozen = PREREG["ALPHA_FREQ"]
    for a in (0.0, 0.1, 0.3, 0.45, 0.6, 0.75, 0.9):
        PREREG["ALPHA_FREQ"] = a
        for sd in (1, 2):
            r = evaluate_stream(stream_bags(pe, gran), stream_bags(po, gran), ["pt"], [ref], seed=sd, keep_pis=True)
            n = evaluate_stream(stream_bags(ne, gran), stream_bags(no_, gran), ["pt"], [ref], seed=sd)
            out[f"alpha_{a}_seed{sd}"] = {"G_odd_pos": r["G_odd"], "G_odd_neg_unigram": n["G_odd"], **key_accuracy(r, inv, ref, 0)}
            print(f"[calib] alpha={a} seed={sd} pos={r['G_odd']:+.4f} neg={n['G_odd']:+.4f} {out[f'alpha_{a}_seed{sd}']}", flush=True)
    PREREG["ALPHA_FREQ"] = frozen
    save_json({"calib_portuguese_TierA_2x": out})


def run_g9_draws(ctx: Ctx, tr: str, lo: int, hi: int) -> None:
    ev, od = ctx.lay[tr]
    t0 = time.perf_counter()
    g9 = train_g9_pseudoling_even(ev, ctx.tsv(), seed=PREREG["seeds"]["g9_train"])
    keys, refs = build_all_references(ctx.lens, PREREG["K_types"])
    keys_c, refs_c = keys, refs
    rows = []
    for d in range(lo, hi):
        rng = random.Random(PREREG["seeds"]["g9_draw_base"] + 1000 * (tr == "IT") + d)
        se = simulate_g9_pseudoling(ev, g9, rng, reset_each_line=True)
        so = simulate_g9_pseudoling(od, g9, rng, reset_each_line=True)
        row = {"draw": d}
        for gran in ("full_skel", "core_skel"):
            r = evaluate_stream(stream_bags(se, gran), stream_bags(so, gran), keys_c, refs_c, seed=d)
            row[gran] = strip_private(r)
        rows.append(row)
        print(f"[null {tr}] draw {d} full G_odd={row['full_skel']['G_odd']:+.5f} ({row['full_skel']['selected_corpus']}) "
              f"core G_odd={row['core_skel']['G_odd']:+.5f} t={time.perf_counter() - t0:.0f}s", flush=True)
    d = load_json()
    prev = d.get("null_g9", {}).get(tr, [])
    have = {r["draw"] for r in rows}
    merged = sorted([r for r in prev if r["draw"] not in have] + rows, key=lambda r: r["draw"])
    nd = d.get("null_g9", {})
    nd[tr] = merged
    save_json({"null_g9": nd})


def perm_stream(pages: list[dict], rng: random.Random) -> list[dict]:
    allw = [w for pg in pages for ln in pg["lines"] for w in ln["words"]]
    rng.shuffle(allw)
    out, pos = [], 0
    for pg in pages:
        lines = []
        for ln in pg["lines"]:
            n = len(ln["words"])
            lines.append({**ln, "words": allw[pos : pos + n]})
            pos += n
        out.append({**pg, "lines": lines})
    return out


def stage_controls(ctx: Ctx) -> None:
    """Positive plants at 1x (full 40-corpus pipeline) + matched unigram-codebook negatives."""
    ev, od = ctx.lay["ZL"]
    n1 = sum(ctx.lens)
    out = {}
    plants = [
        # name, plaintext corpus, tier, language prefix for correct selection
        ("POS_TierA_latin_egerton", "latin_herbal_egerton747", "A", "latin_"),
        ("POS_TierB_latin_egerton", "latin_herbal_egerton747", "B", "latin_"),
        ("POS_TierB_arabic_avicenna", "arabic_avicenna_qanun", "B", "arabic_"),
        ("POS_TierA_catalan_tirant", "catalan_tirant", "A", "catalan_"),
    ]
    pool_by_gran = {g: voynich_class_pools(ev + od, g) for g in ("full_skel", "core_skel")}
    for name, ck, tier, lang in plants:
        allw = load_historical_words(ck, max_words=10**7)
        plain, rest = allw[:n1], allw[n1 : n1 + PREREG["ref_word_cap"]]
        if tier == "A":
            keys, refs = build_all_references(ctx.lens, PREREG["K_types"], substitute={ck: rest})
        else:
            keys, refs = build_all_references(ctx.lens, PREREG["K_types"], drop=(ck,))
        for gran in ("full_skel", "core_skel"):
            pools, order, seam = pool_by_gran[gran]
            rng = random.Random(PREREG["seeds"]["plant"] + zlib.crc32(name.encode()) % 1000)
            pe, po, inv, rt = plant_codebook(plain, ev, od, pools, order, seam, gran, rng)
            r = evaluate_stream(stream_bags(pe, gran), stream_bags(po, gran), keys, refs, seed=11, keep_pis=True)
            truth_keys = [k for k in keys if k.startswith(lang)]
            ka = {k: key_accuracy(r, inv, refs[keys.index(k)], keys.index(k)) for k in truth_keys}
            negs = []
            for j in range(8):
                ne, no_, _, _ = plant_codebook(plain, ev, od, pools, order, seam, gran, random.Random(500 + j), unigram=True)
                negs.append(evaluate_stream(stream_bags(ne, gran), stream_bags(no_, gran), keys, refs, seed=500 + j)["G_odd"])
            row = {**strip_private(r), "roundtrip": round(rt, 4), "correct_language_selected": r["selected_corpus"].startswith(lang),
                   "key_accuracy": ka, "neg_unigram_G_odd": [round(x, 6) for x in negs]}
            out[f"{name}|{gran}"] = row
            print(f"[controls] {name}|{gran} G_odd={r['G_odd']:+.5f} sel={r['selected_corpus']} rt={rt:.3f} "
                  f"neg_max={max(negs):+.5f} ka={ka}", flush=True)
    save_json({"controls_1x": out})


def stage_ladder(ctx: Ctx) -> None:
    """Unicity ladder: correct reference only (no selection), sizes 1x..8x, vs matched unigram-codebook negatives."""
    ev, od = ctx.lay["ZL"]
    n1 = sum(ctx.lens)
    gran = "full_skel"
    pools, order, seam = voynich_class_pools(ev + od, gran)
    specs = [
        ("TierA_catalan_tirant", "catalan_tirant", None),
        ("TierB_arabic_avicenna_to_ibnbaytar", "arabic_avicenna_qanun", "arabic_ibn_baytar_herbal"),
    ]
    out = {}
    for name, ck, refk in specs:
        allw = load_historical_words(ck, max_words=10**7)
        for k in (1, 2, 4, 8):
            plain = allw[: k * n1]
            refw = allw[k * n1 : k * n1 + PREREG["ref_word_cap"]] if refk is None else load_historical_words(refk, max_words=PREREG["ref_word_cap"])
            ref = build_reference(refw, ctx.lens, PREREG["K_types"], seed=31)
            evk, odk = replicate(ev, k), replicate(od, k)
            rng = random.Random(PREREG["seeds"]["plant"] + 77 * k)
            pe, po, inv, rt = plant_codebook(plain, evk, odk, pools, order, seam, gran, rng)
            r = evaluate_stream(stream_bags(pe, gran), stream_bags(po, gran), [refk or ck], [ref], seed=k, keep_pis=True)
            ka = key_accuracy(r, inv, ref, 0)
            negs = []
            for j in range(6):
                ne, no_, _, _ = plant_codebook(plain, evk, odk, pools, order, seam, gran, random.Random(900 + 10 * k + j), unigram=True)
                negs.append(evaluate_stream(stream_bags(ne, gran), stream_bags(no_, gran), [refk or ck], [ref], seed=j)["G_odd"])
            mu, sd = float(np.mean(negs)), float(np.std(negs, ddof=1))
            out[f"{name}|{k}x"] = {"plain_words": len(plain), "ref_words": len(refw), "G_odd": r["G_odd"], "internal_gain_odd": r["internal_gain_odd"],
                                   "neg_unigram_G_odd": [round(x, 6) for x in negs], "z_vs_neg": round((r["G_odd"] - mu) / max(sd, 1e-6), 2),
                                   "key_accuracy": ka, "roundtrip": round(rt, 4)}
            print(f"[ladder] {name} {k}x G_odd={r['G_odd']:+.5f} neg={mu:+.5f}+-{sd:.5f} ka={ka}", flush=True)
    save_json({"ladder": out})


def stage_real(ctx: Ctx) -> None:
    keys, refs = build_all_references(ctx.lens, PREREG["K_types"])
    out = {}
    for tr in ("ZL", "IT"):
        ev, od = ctx.lay[tr]
        for gran in ("full_skel", "core_skel"):
            r = evaluate_stream(stream_bags(ev, gran), stream_bags(od, gran), keys, refs, seed=3)
            perms = []
            for j in range(20):
                rng = random.Random(4000 + j)
                perms.append(evaluate_stream(stream_bags(perm_stream(ev, rng), gran), stream_bags(perm_stream(od, rng), gran), keys, refs, seed=j)["G_odd"])
            out[f"{tr}|{gran}"] = {**strip_private(r), "neg_perm_G_odd": [round(x, 6) for x in perms]}
            print(f"[real] {tr}|{gran} G_odd={r['G_odd']:+.5f} sel={r['selected_corpus']} internal={r['internal_gain_odd']:+.5f} perm_max={max(perms):+.5f}", flush=True)
    save_json({"real": out})


def stage_report() -> None:
    d = load_json()
    nul = d.get("null_g9", {})
    rep: dict = {}
    for tr in ("ZL", "IT"):
        for gran in ("full_skel", "core_skel"):
            draws = [r[gran] for r in nul.get(tr, [])]
            if not draws or f"{tr}|{gran}" not in d.get("real", {}):
                continue
            nullv = np.array([x["G_odd"] for x in draws])
            real = d["real"][f"{tr}|{gran}"]
            p = (1 + int(np.sum(nullv >= real["G_odd"]))) / (len(nullv) + 1)
            # secondary: per-corpus max-statistic (z per corpus vs null, max over corpora; null max via LOO)
            keys = list(real["per_corpus_odd"].keys())
            NM = np.array([[x["per_corpus_odd"][k] for k in keys] for x in draws])
            mu, sd = NM.mean(0), NM.std(0, ddof=1) + 1e-9
            zr = (np.array([real["per_corpus_odd"][k] for k in keys]) - mu) / sd
            zmax_null = []
            for i in range(len(NM)):
                m = np.delete(NM, i, 0)
                zmax_null.append(float(np.max((NM[i] - m.mean(0)) / (m.std(0, ddof=1) + 1e-9))))
            zmax_null = np.array(zmax_null)
            rep[f"{tr}|{gran}"] = {
                "n_null": int(len(nullv)), "G_odd_real": real["G_odd"], "selected": real["selected_corpus"],
                "null_mean": round(float(nullv.mean()), 6), "null_sd": round(float(nullv.std(ddof=1)), 6), "null_max": round(float(nullv.max()), 6),
                "p_emp": round(p, 4), "beats_all_null": bool(real["G_odd"] > nullv.max()),
                "null_internal_gain_mean": round(float(np.mean([x["internal_gain_odd"] for x in draws])), 6),
                "real_internal_gain": real["internal_gain_odd"],
                "maxstat_corpus": keys[int(np.argmax(zr))], "maxstat_z": round(float(zr.max()), 2),
                "maxstat_p": round((1 + int(np.sum(zmax_null >= zr.max()))) / (len(zmax_null) + 1), 4),
            }
    ctrl = d.get("controls_1x", {})
    zl_null = np.array([r["full_skel"]["G_odd"] for r in nul.get("ZL", [])]) if nul.get("ZL") else None
    zl_null_core = np.array([r["core_skel"]["G_odd"] for r in nul.get("ZL", [])]) if nul.get("ZL") else None
    pos_gate = {}
    for k, v in ctrl.items():
        nv = zl_null if k.endswith("full_skel") else zl_null_core
        if nv is None:
            continue
        pos_gate[k] = {"G_odd": v["G_odd"], "null_max": round(float(nv.max()), 6), "beats_null": bool(v["G_odd"] > nv.max()),
                       "correct_language": v["correct_language_selected"], "detected": bool(v["G_odd"] > nv.max() and v["correct_language_selected"]),
                       "beats_unigram_neg": bool(v["G_odd"] > max(v["neg_unigram_G_odd"]))}
    prim = [rep.get(f"{tr}|full_skel", {}) for tr in ("ZL", "IT")]
    voy_pass = all(x.get("beats_all_null") for x in prim) and prim[0].get("selected") == prim[1].get("selected")
    tb = [pos_gate.get(f"POS_TierB_{x}|full_skel", {}) for x in ("latin_egerton", "arabic_avicenna")]
    posB_orig = any(x.get("detected", False) for x in tb)
    posB = any(x.get("beats_null", False) for x in tb)  # amendment A1: language-agnostic
    verdict = "PASS" if (posB and voy_pass) else ("FAIL" if posB else "INCONCLUSIVE")
    verdict_orig = "PASS" if (posB_orig and voy_pass) else ("FAIL" if posB_orig else "INCONCLUSIVE")
    lad = d.get("ladder", {})
    bound = {}
    for name in ("TierA_catalan_tirant", "TierB_arabic_avicenna_to_ibnbaytar"):
        ok = [int(k.split("|")[1][:-1]) for k, v in lad.items() if k.startswith(name) and v["z_vs_neg"] >= 3.0 and v["key_accuracy"].get("acc_gw", 0) > v["key_accuracy"].get("acc_freq_only", 0)]
        bound[name] = (min(ok) if ok else None)
    save_json({"report": {"primary_and_secondary": rep, "positive_gate_1x": pos_gate, "voynich_primary_pass": bool(voy_pass),
                          "positive_TierB_detected_1x": bool(posB), "verdict": verdict,
                          "positive_TierB_detected_1x_original_rule": bool(posB_orig), "verdict_original_rule": verdict_orig,
                          "ladder_smallest_recovering_multiple": bound,
                          "ladder_rule": "z_vs_unigram_neg >= 3 AND GW key accuracy > frequency-only accuracy"}})
    print(json.dumps(load_json()["report"], indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["calib", "controls", "null", "real", "ladder", "report"])
    ap.add_argument("--tr", default="ZL")
    ap.add_argument("--draws", default="0:10")
    a = ap.parse_args()
    torch.manual_seed(PREREG["seeds"]["master"])
    t0 = time.perf_counter()
    if a.stage == "report":
        stage_report()
        return
    ctx = Ctx()
    if a.stage == "calib":
        stage_calib(ctx)
    elif a.stage == "controls":
        stage_controls(ctx)
    elif a.stage == "null":
        lo, hi = (int(x) for x in a.draws.split(":"))
        run_g9_draws(ctx, a.tr, lo, hi)
    elif a.stage == "real":
        stage_real(ctx)
    elif a.stage == "ladder":
        stage_ladder(ctx)
    print(f"[exp18] stage {a.stage} done in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
