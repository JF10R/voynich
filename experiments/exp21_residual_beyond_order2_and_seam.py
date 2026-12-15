"""Experiment 21: residual structure beyond an order-2 char chain + first-sign seam (Currier B).

B0 = order-2 within-word character chain (Dirichlet backoff, kappas cross-fitted on Even), first character conditioned on
the previous word's last character (seam) or a boundary state, every step conditioned on 6
position states (para-start, line-start, post-<->, mid, pre-<->, line-end). Fitted on Even
folios, scored on Odd folios (ZL3b-n and IT2a-n). Mechanisms (a)-(f) are added one at a time
and scored by held-out gain against a permutation null of their conditioning variable only.
Primary metric: residual word-to-word gain of lag-1..10 word-context experts on top of the
dressed model D = B0 + lexicon + (a)..(e). Credit: Mythos (Claude) & the repo owner.
Stages (each < 8 min, merged into exp21_results.json): controls, g9, period, real, verdict.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # CPU only: another track owns the GPU

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")

from src.voynich_lib import IT_PATH, ZL_PATH, load_historical_words, load_ivtff, load_tokens_tsv  # noqa: E402
from src.voynich_gpu_solver import split_interleaved_words  # noqa: E402
from experiments.exp04_bimodal_scribe_benchmark import extract_subcorpus_layout  # noqa: E402

OUT_PATH = Path(__file__).resolve().parents[1] / "experiments/exp21_results.json"

# ============================ PRE-REGISTRATION (frozen before real-Voynich scoring) ============
PREREG = {
    "hypothesis": (
        "H1: after B0 (order-2 within-word char chain + last-sign->first-sign seam + 6 position "
        "states) is dressed with a whole-word lexicon and mechanisms (a) k/t/p/f gallows inertia "
        "within line, (b) short-range rare/frequent word cache (echo), (c) prequential page e/i "
        "drift, (d) paragraph-line position, (e) word-length rhythm, Currier-B Voynich still carries "
        "word-to-word information (lag-1 and lag-2..10 word-context experts W1+W2) at a level "
        "compatible with a message, concordantly on ZL and IT."
    ),
    "primary_metric": (
        "R_excess (bits/word, Odd folios): gain of D+W1+W2 over D minus the mean gain obtained when "
        "the W anchors are replaced by a within-page shadow permutation (same availability)."
    ),
    "subcorpus": "Currier B paragraph text only (Even folios fit, Odd folios held out)",
    "n_perm": 299,
    "n_boot": 2000,
    "n_comparisons": 14,  # 6 mechanisms x 2 transcriptions + primary R x 2 transcriptions
    "alpha_family": 0.05,
    "message_fraction": 0.25,
    "pass_rule": [
        "for BOTH ZL_B and IT_B:",
        "c1: R_excess > 0 and permutation p <= 0.05/14",
        "c2: bootstrap 95% CI low of R_excess > max R_excess over 3 G9 LineReset seeds",
        "c3: bootstrap 95% CI low of R_excess > CI high of R_excess on NEG_DRESSED of same transcription",
        "c4: R_excess >= 0.25 x median R_excess of the 4 period corpora",
    ],
    "validity_gates": [
        "G_power: POS_CODEBOOK_LATIN meets c1..c3 and >= 3/4 period corpora meet c1..c3 (vs NEG_DRESSED_ZL)",
        "G_calib: NEG_B0_ZL, NEG_DRESSED_ZL, NEG_DRESSED_IT do NOT meet c1",
        "G_mech: POS_PLANTED_ZL detects >= 5/6 mechanisms; NEG_B0_ZL detects 0/6",
        "any gate failing -> INCONCLUSIVE; else PASS iff both transcriptions pass, else FAIL",
    ],
    "mechanism_detected_rule": "excess gain > 0 and permutation p <= 0.05/14",
    "model_constants": {
        "char_backoff": "Dirichlet backoff (h,pos,a,b)->(pos,a,b)->(a,b)->(b)->uniform, each kappa and the PoE temperature picked by 2-fold page cross-fit on Even (re-tuned inside every null)",
        "rare_max_count": 5, "cache_window": 4, "w2_lags": "2..10 within paragraph",
        "n_anchor_words": 127, "page_drift_min_words": 8, "mixture_fit": "EM on 2-fold cross-fitted Even",
    },
    "period_corpora": ["latin_herbal_egerton747", "italian_herbal_crescenzi",
                       "enhg_hortus_sanitatis", "oldczech_zenske_lekarstvi"],
    "g9_seeds": [2101, 2102, 2103],
}
ALPHA = PREREG["alpha_family"] / PREREG["n_comparisons"]
RARE_MAX = 5
N_ANCHOR = 127
MECHS = ("a", "b", "c", "d", "e", "f")
CHAR_MECHS = {"a": 5, "c": 10, "d": 4, "e": 7}  # conditioning variable cardinalities
GALLOWS = "ktpf"
POS_P, POS_L, POS_B, POS_M, POS_E, POS_X = range(6)
POS3 = (0, 0, 0, 1, 2, 2)
BOUND = {POS_P: "<P>", POS_L: "<L>", POS_B: "<B>"}


# ============================ text walk & features ============================================
def len_bin(w: str) -> int:
    n = len(w)
    return 1 if n <= 3 else min(6, n - 2)


def walk(pages: list[dict], choose) -> list[dict]:
    """Iterate a layout; features of each token use only earlier tokens (prequential)."""
    toks: list[dict] = []
    para_gid = 0
    for p_idx, pg in enumerate(pages):
        page_e = page_i = page_n = 0
        para_ix: list[int] = []
        para_line = 0
        para_open = False
        for ln in pg["lines"]:
            L = len(ln["words"])
            if L == 0:
                continue
            bset = set(ln["break_after"])
            if ln["is_para_start"] or not para_open:
                para_gid += 1
                para_ix = []
                para_line = 0
                para_open = True
            else:
                para_line += 1
            h_d = 0 if para_line == 0 else (3 if ln["is_para_end"] else (1 if para_line == 1 else 2))
            rate = (page_e / page_n, page_i / page_n) if page_n >= PREREG["model_constants"]["page_drift_min_words"] else None
            line_ix: list[int] = []
            last_g = 0
            for i in range(L):
                first, after_b, last, pre_b = i == 0, (i - 1) in bset, i == L - 1, i in bset
                if first:
                    pos = POS_P if ln["is_para_start"] else POS_L
                elif after_b:
                    pos = POS_B
                elif pre_b:
                    pos = POS_X
                elif last:
                    pos = POS_E
                else:
                    pos = POS_M
                prev_w = toks[line_ix[-1]]["word"] if line_ix else ""
                sigma = BOUND[pos] if pos in BOUND else prev_w[-1]
                h_e = 0 if (first or after_b) else len_bin(prev_w)
                feats = {
                    "page": p_idx, "para": para_gid, "pos": pos, "pos3": POS3[pos], "sigma": sigma,
                    "h_a": last_g, "h_d": h_d, "rate": rate, "h_e": h_e,
                    "cache_ix": tuple(line_ix[-4:][::-1]), "prev_ix": tuple(para_ix[-10:][::-1]),
                }
                feats["cache_words"] = [toks[j]["word"] for j in feats["cache_ix"]]
                feats["para_words"] = [toks[j]["word"] for j in feats["prev_ix"]]
                w = choose(feats, ln, i)
                feats["word"] = w
                t_id = len(toks)
                toks.append(feats)
                line_ix.append(t_id)
                para_ix.append(t_id)
                for ch in w:
                    if ch in GALLOWS:
                        last_g = 1 + GALLOWS.index(ch)
            for j in line_ix:
                w = toks[j]["word"]
                page_e += w.count("e")
                page_i += w.count("i")
                page_n += 1
            if ln["is_para_end"]:
                para_open = False
    return toks


def real_choose(feats, ln, i):
    return ln["words"][i]


def rate_edges(toks: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    es = [t["rate"][0] for t in toks if t["rate"] is not None]
    is_ = [t["rate"][1] for t in toks if t["rate"] is not None]
    if not es:
        return np.zeros(2), np.zeros(2)
    return np.quantile(es, [1 / 3, 2 / 3]), np.quantile(is_, [1 / 3, 2 / 3])


def bin_rate(rate, edges) -> int:
    if rate is None:
        return 0
    eb = int(np.searchsorted(edges[0], rate[0], side="right"))
    ib = int(np.searchsorted(edges[1], rate[1], side="right"))
    return 1 + 3 * eb + ib


# ============================ encoded token sets ==============================================
class CharSpace:
    def __init__(self, words: list[str]):
        chars = sorted(set("".join(words)))
        self.c2i = {c: i for i, c in enumerate(chars)}
        self.chars = chars
        V = len(chars)
        self.V, self.END, self.UNKX, self.X = V, V, V + 1, V + 2
        self.UNKH, self.BOW = V, V + 1
        self.bound = {"<P>": V + 2, "<L>": V + 3, "<B>": V + 4}
        self.HS = V + 5


class TokenSet:
    def __init__(self, toks: list[dict], cs: CharSpace, w2id: dict[str, int], edges):
        self.toks = toks
        n = len(toks)
        self.n = n
        self.wid = np.array([w2id[t["word"]] for t in toks], dtype=np.int64)
        self.page = np.array([t["page"] for t in toks], dtype=np.int64)
        self.pos3 = np.array([t["pos3"] for t in toks], dtype=np.int64)
        self.h = {
            "a": np.array([t["h_a"] for t in toks], dtype=np.int64),
            "c": np.array([bin_rate(t["rate"], edges) for t in toks], dtype=np.int64),
            "d": np.array([t["h_d"] for t in toks], dtype=np.int64),
            "e": np.array([t["h_e"] for t in toks], dtype=np.int64),
        }
        self.cache_idx = np.full((n, 4), -1, dtype=np.int64)
        self.lag_idx = np.full((n, 10), -1, dtype=np.int64)
        for i, t in enumerate(toks):
            for k, j in enumerate(t["cache_ix"]):
                self.cache_idx[i, k] = j
            for k, j in enumerate(t["prev_ix"]):
                self.lag_idx[i, k] = j
        st_tok, st_a, st_b, st_x, st_pos = [], [], [], [], []
        for t_i, t in enumerate(toks):
            w, s = t["word"], t["sigma"]
            sh = cs.bound[s] if s in cs.bound else cs.c2i.get(s, cs.UNKH)
            hist = [sh, cs.BOW] + [cs.c2i.get(c, cs.UNKH) for c in w]
            outs = [cs.c2i.get(c, cs.UNKX) for c in w] + [cs.END]
            for k, o in enumerate(outs):
                st_tok.append(t_i)
                st_a.append(hist[k])
                st_b.append(hist[k + 1])
                st_x.append(o)
                st_pos.append(t["pos"])
        self.st_tok = np.array(st_tok, dtype=np.int64)
        self.st_x = np.array(st_x, dtype=np.int64)
        HS = cs.HS
        a, b, pos = np.array(st_a), np.array(st_b), np.array(st_pos)
        self.ctx = [b, a * HS + b, pos * HS * HS + a * HS + b]
        self.nctx = [HS, HS * HS, 6 * HS * HS]
        self.X = cs.X
        # page groups for permutations
        self.page_groups = [np.where(self.page == p)[0] for p in np.unique(self.page)]
        self.strata = [np.where((self.page == p) & (self.pos3 == q))[0]
                       for p in np.unique(self.page) for q in range(3)]
        self.strata = [s for s in self.strata if len(s) > 0]
        self.pos3_groups = [np.where(self.pos3 == q)[0] for q in range(3)]


# ============================ Dirichlet-backoff char chain (cross-fitted kappas) ===============
KAPPA_GRID = (0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 3000.0, 1e4, 1e5)
BETA_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)


def counts(ctx: np.ndarray, x: np.ndarray, nctx: int, X: int):
    pair = np.bincount(ctx * X + x, minlength=nctx * X).astype(np.float64)
    return pair, pair.reshape(nctx, X).sum(1)


def pick_kappa(c: np.ndarray, n: np.ndarray, plow: np.ndarray) -> float:
    lls = [float(np.sum(np.log(c + k * plow) - np.log(n + k))) for k in KAPPA_GRID]
    return KAPPA_GRID[int(np.argmax(lls))]


class CharFit:
    """B0: P_l = (c_l + kappa_l P_{l-1}) / (n_l + kappa_l), levels (b) -> (a,b) -> (pos,a,b), each
    kappa picked by 2-fold page cross-fitting on Even. Mechanisms add level (h,pos,a,b) the same way."""

    def __init__(self, E: TokenSet, O: TokenSet, fold_tok: np.ndarray):
        self.E, self.O, X = E, O, E.X
        self.fs = fold_tok[E.st_tok]
        nE, nO = len(E.st_x), len(O.st_x)
        self.arE, self.arO = np.arange(nE), np.arange(nO)
        cf_rows, mn_rows = np.full((nE, X), 1.0 / X), np.full((nO, X), 1.0 / X)
        self.fits, self.kappas = [], []
        for lvl in range(3):
            ctxE, ctxO, nc = E.ctx[lvl], O.ctx[lvl], E.nctx[lvl]
            crow, ncf = np.zeros((nE, X)), np.zeros(nE)
            for f in (0, 1):
                tr, ev = self.fs != f, self.fs == f
                pair, tot = counts(ctxE[tr], E.st_x[tr], nc, X)
                crow[ev], ncf[ev] = pair.reshape(nc, X)[ctxE[ev]], tot[ctxE[ev]]
            k = pick_kappa(crow[self.arE, E.st_x], ncf, cf_rows[self.arE, E.st_x])
            cf_rows = (crow + k * cf_rows) / (ncf[:, None] + k)
            pair, tot = counts(ctxE, E.st_x, nc, X)
            mn_rows = (pair.reshape(nc, X)[ctxO] + k * mn_rows) / (tot[ctxO][:, None] + k)
            self.fits.append((pair, tot))
            self.kappas.append(k)
        self.cf_rows3, self.mn_rows3 = cf_rows, mn_rows
        self.cf_p3, self.mn_p3 = cf_rows[self.arE, E.st_x], mn_rows[self.arO, O.st_x]
        self.cf_lp = np.bincount(E.st_tok, weights=np.log2(self.cf_p3), minlength=E.n)
        self.mn_lp = np.bincount(O.st_tok, weights=np.log2(self.mn_p3), minlength=O.n)

    def mech(self, m: str, hE: np.ndarray, hO: np.ndarray, rows: bool = False) -> dict:
        E, O, X = self.E, self.O, self.E.X
        nc3 = E.nctx[2]
        nc4 = CHAR_MECHS[m] * nc3
        ctxE, ctxO = hE[E.st_tok] * nc3 + E.ctx[2], hO[O.st_tok] * nc3 + O.ctx[2]
        nE = len(E.st_x)
        c_cf, n_cf = np.zeros(nE), np.zeros(nE)
        crow = np.zeros((nE, X)) if rows else None
        for f in (0, 1):
            tr, ev = self.fs != f, self.fs == f
            pair, tot = counts(ctxE[tr], E.st_x[tr], nc4, X)
            c_cf[ev], n_cf[ev] = pair[ctxE[ev] * X + E.st_x[ev]], tot[ctxE[ev]]
            if rows:
                crow[ev] = pair.reshape(nc4, X)[ctxE[ev]]
        k = pick_kappa(c_cf, n_cf, self.cf_p3)
        pair, tot = counts(ctxE, E.st_x, nc4, X)
        p = (pair[ctxO * X + O.st_x] + k * self.mn_p3) / (tot[ctxO] + k)
        out = {"lp": np.bincount(O.st_tok, weights=np.log2(p), minlength=O.n), "kappa": k, "fit": (pair, tot)}
        if rows:
            out["cf_rows"] = (crow + k * self.cf_rows3) / (n_cf[:, None] + k)
            out["mn_rows"] = (pair.reshape(nc4, X)[ctxO] + k * self.mn_rows3) / (tot[ctxO][:, None] + k)
        return out

    def poe(self, mouts: dict) -> dict:
        """Product of the four mechanism experts with temperature beta (cross-fitted on Even)."""
        E, O = self.E, self.O
        l3c, l3m = np.log(self.cf_rows3), np.log(self.mn_rows3)
        dc = sum(np.log(o["cf_rows"]) - l3c for o in mouts.values())
        dm = sum(np.log(o["mn_rows"]) - l3m for o in mouts.values())

        def tgt_lp(l3, d, beta, x, ar):
            z = l3 + beta * d
            z = z - z.max(1, keepdims=True)
            return (z[ar, x] - np.log(np.exp(z).sum(1))) / np.log(2.0)

        lls = [float(tgt_lp(l3c, dc, b, E.st_x, self.arE).sum()) for b in BETA_GRID]
        beta = BETA_GRID[int(np.argmax(lls))]
        return {
            "beta": beta,
            "cf_lp": np.bincount(E.st_tok, weights=tgt_lp(l3c, dc, beta, E.st_x, self.arE), minlength=E.n),
            "mn_lp": np.bincount(O.st_tok, weights=tgt_lp(l3m, dm, beta, O.st_x, self.arO), minlength=O.n),
        }


# ============================ word-level experts ==============================================
def word_stats(ts: TokenSet, mask, NW: int) -> dict:
    cnt = np.bincount(ts.wid[mask], minlength=NW).astype(np.float64)
    U = cnt / cnt.sum()
    order = np.argsort(-cnt, kind="stable")[:N_ANCHOR]
    order = order[cnt[order] > 0]
    aid = np.full(NW, N_ANCHOR, dtype=np.int64)
    aid[order] = np.arange(len(order))
    lex = []
    for q in range(3):
        c = np.bincount(ts.wid[mask & (ts.pos3 == q)], minlength=NW).astype(np.float64)
        lex.append((c, c.sum(), float((c > 0).sum())))
    return {"cnt": cnt, "U": U, "aid": aid, "rare": cnt <= RARE_MAX, "lex": lex}


def lex_prob(ts: TokenSet, mask, st) -> np.ndarray:
    w, q = ts.wid[mask], ts.pos3[mask]
    out = np.zeros(len(w))
    for k in range(3):
        c, tot, T = st["lex"][k]
        sel = q == k
        out[sel] = (c[w[sel]] + T * st["U"][w[sel]]) / max(tot + T, 1e-12)
    return out


def cache_probs(ts: TokenSet, mask, cache_idx, st):
    idx = cache_idx[mask]
    valid = idx >= 0
    cw = np.where(valid, ts.wid[np.maximum(idx, 0)], -1)
    rare = st["rare"][np.maximum(cw, 0)]
    is_r, is_f = valid & rare, valid & ~rare
    hit = cw == ts.wid[mask][:, None]
    nr, nf = is_r.sum(1), is_f.sum(1)
    pr = (hit & is_r).sum(1) / np.maximum(nr, 1)
    pf = (hit & is_f).sum(1) / np.maximum(nf, 1)
    return pr, nr > 0, pf, nf > 0


def w_fit(ts: TokenSet, mask, lag_idx, cols, st, NW):
    sub = lag_idx[mask][:, cols]
    valid = sub >= 0
    a = st["aid"][ts.wid[np.maximum(sub, 0)]]
    keys = (a * NW + ts.wid[mask][:, None])[valid]
    uk, uc = np.unique(keys, return_counts=True)
    a_of = uk // NW
    n_a = np.bincount(a_of, weights=uc, minlength=N_ANCHOR + 1)
    T_a = np.bincount(a_of, minlength=N_ANCHOR + 1).astype(np.float64)
    return uk, uc.astype(np.float64), n_a, T_a


def w_eval(fit, ts: TokenSet, mask, lag_idx, cols, st, NW):
    uk, uc, n_a, T_a = fit
    sub = lag_idx[mask][:, cols]
    valid = sub >= 0
    tgt = ts.wid[mask]
    a = st["aid"][ts.wid[np.maximum(sub, 0)]]
    keys = a * NW + tgt[:, None]
    pos = np.clip(np.searchsorted(uk, keys), 0, max(len(uk) - 1, 0))
    c = np.where((len(uk) > 0) & (uk[pos] == keys), uc[pos], 0.0) if len(uk) else np.zeros(keys.shape)
    n, T = n_a[a], T_a[a]
    U = st["U"][tgt][:, None]
    den = n + T
    p = np.where(n > 0, (c + T * U) / np.where(den > 0, den, 1.0), U)
    p = np.where(valid, p, 0.0)
    nv = valid.sum(1)
    return p.sum(1) / np.maximum(nv, 1), nv > 0


def word_split(tr: TokenSet, tr_mask, ev: TokenSet, ev_mask, NW, cache_tr=None, cache_ev=None,
               lag_tr=None, lag_ev=None, st=None, only_shadow=False) -> dict:
    st = st or word_stats(tr, tr_mask, NW)
    cache_ev = ev.cache_idx if cache_ev is None else cache_ev
    lag_tr = tr.lag_idx if lag_tr is None else lag_tr
    lag_ev = ev.lag_idx if lag_ev is None else lag_ev
    out = {"_st": st}
    if not only_shadow:
        out["L"] = lex_prob(ev, ev_mask, st)
    out["cr"], out["cr_av"], out["cf"], out["cf_av"] = cache_probs(ev, ev_mask, cache_ev, st)
    for name, cols in (("W1", [0]), ("W2", list(range(1, 10)))):
        f = w_fit(tr, tr_mask, lag_tr, cols, st, NW)
        out[name], out[name + "_av"] = w_eval(f, ev, ev_mask, lag_ev, cols, st, NW)
    return out


def em_weights(P: np.ndarray, iters: int = 300) -> np.ndarray:
    K = P.shape[1]
    pi = np.full(K, 1.0 / K)
    for _ in range(iters):
        num = P * pi
        r = num / np.maximum(num.sum(1, keepdims=True), 1e-300)
        new = r.mean(0)
        if np.max(np.abs(new - pi)) < 1e-8:
            pi = new
            break
        pi = new
    return pi


MIXES = {
    "b": ("B0", ["cr", "cf"]),
    "f": ("B0", ["W2"]),
    "L": ("B0", ["L"]),
    "D": ("PoE", ["L", "cr", "cf"]),
    "DW": ("PoE", ["L", "cr", "cf", "W1", "W2"]),
    "DW1": ("PoE", ["L", "cr", "cf", "W1"]),
    "DW2": ("PoE", ["L", "cr", "cf", "W2"]),
}


def comp_matrix(base_lp: np.ndarray, wc: dict, comps: list[str]) -> np.ndarray:
    base = np.exp2(base_lp)
    cols = [base]
    for c in comps:
        av = wc.get(c + "_av")
        cols.append(np.where(av, wc[c], base) if av is not None else wc[c])
    return np.stack(cols, 1)


def fit_mix(name, cf_char, cf_word, main_char, main_word):
    base, comps = MIXES[name]
    pi = em_weights(comp_matrix(cf_char[base], cf_word, comps))
    lp = np.log2(np.maximum(comp_matrix(main_char[base], main_word, comps) @ pi, 1e-300))
    return pi, lp


# ============================ statistics ======================================================
def boot_ci(diff: np.ndarray, page: np.ndarray, rng: np.random.Generator, n_boot: int, shift: float = 0.0):
    pages = np.unique(page)
    sums = np.array([diff[page == p].sum() for p in pages])
    cnts = np.array([(page == p).sum() for p in pages], dtype=np.float64)
    idx = rng.integers(0, len(pages), size=(n_boot, len(pages)))
    est = sums[idx].sum(1) / cnts[idx].sum(1) - shift
    return [round(float(np.percentile(est, 2.5)), 5), round(float(np.percentile(est, 97.5)), 5)]


def null_summary(obs: float, nulls: list[float], diff: np.ndarray, page: np.ndarray, rng, n_boot) -> dict:
    nl = np.array(nulls)
    mu, sd = float(nl.mean()), float(nl.std(ddof=1)) if len(nl) > 1 else 0.0
    exc = obs - mu
    p = (1 + int((nl >= obs).sum())) / (len(nl) + 1)
    return {
        "gain": round(obs, 5), "gain_ci": boot_ci(diff, page, rng, n_boot),
        "null_mean": round(mu, 5), "null_sd": round(sd, 5), "excess": round(exc, 5),
        "excess_ci": boot_ci(diff, page, rng, n_boot, shift=mu),
        "z": round(exc / sd, 2) if sd > 0 else None, "p_perm": round(p, 5),
        "detected": bool(exc > 0 and p <= ALPHA),
    }


def permute_within(groups, arr, rng):
    out = arr.copy()
    for g in groups:
        out[g] = arr[rng.permutation(g)]
    return out


def shadow_idx(ts: TokenSet, real_idx: np.ndarray, rng) -> np.ndarray:
    """Replace each valid predecessor by a random same-page token (same availability pattern)."""
    out = np.full_like(real_idx, -1)
    for g in ts.page_groups:
        perm = rng.permutation(g)
        spos = np.empty(len(g), dtype=np.int64)
        spos[np.searchsorted(g, perm)] = np.arange(len(g))
        n = len(g)
        for k in range(real_idx.shape[1]):
            cand = perm[(spos - (k + 1)) % n]
            out[g, k] = np.where(real_idx[g, k] >= 0, cand, -1)
    return out


# ============================ per-corpus pipeline =============================================
def build_sets(even_pages, odd_pages):
    tok_e = walk(even_pages, real_choose)
    tok_o = walk(odd_pages, real_choose)
    cs = CharSpace([t["word"] for t in tok_e])
    vocab = sorted({t["word"] for t in tok_e} | {t["word"] for t in tok_o})
    w2id = {w: i for i, w in enumerate(vocab)}
    edges = rate_edges(tok_e)
    E = TokenSet(tok_e, cs, w2id, edges)
    O = TokenSet(tok_o, cs, w2id, edges)
    return cs, E, O, len(vocab), edges, vocab


def run_corpus(name: str, even_pages, odd_pages, n_perm: int, seed: int) -> dict:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    cs, E, O, NW, edges, vocab = build_sets(even_pages, odd_pages)
    fold = (E.page % 2).astype(np.int64)
    all_e, all_o = np.ones(E.n, bool), np.ones(O.n, bool)
    splits = [(fold == 1, fold == 0), (fold == 0, fold == 1)]

    def crossfit_word(cache_e=None, lag_e=None, only_shadow=False, base=None):
        acc = {}
        for trm, evm in splits:
            r = word_split(E, trm, E, evm, NW, cache_ev=cache_e, lag_tr=lag_e, lag_ev=lag_e,
                           only_shadow=only_shadow)
            for k, v in r.items():
                if k.startswith("_"):
                    continue
                acc.setdefault(k, np.zeros(E.n, dtype=v.dtype))
                acc[k][evm] = v
        if base is not None:
            for k, v in base.items():
                acc.setdefault(k, v)
        return acc

    cfit = CharFit(E, O, fold)
    mouts = {m: cfit.mech(m, E.h[m], O.h[m], rows=True) for m in CHAR_MECHS}
    poe = cfit.poe(mouts)
    cf_char = {"B0": cfit.cf_lp, "PoE": poe["cf_lp"]}
    main_char = {"B0": cfit.mn_lp, "PoE": poe["mn_lp"]}
    cf_word = crossfit_word()
    main_word = word_split(E, all_e, O, all_o, NW)

    lp = {"B0": main_char["B0"], "PoE": main_char["PoE"]}
    for m in CHAR_MECHS:
        lp["mech_" + m] = mouts[m]["lp"]
    pis = {}
    for mx in MIXES:
        pis[mx], lp[mx] = fit_mix(mx, cf_char, cf_word, main_char, main_word)

    obs = {m: float(np.mean(lp["mech_" + m] - lp["B0"])) for m in CHAR_MECHS}
    obs["b"] = float(np.mean(lp["b"] - lp["B0"]))
    obs["f"] = float(np.mean(lp["f"] - lp["B0"]))
    obs["R"] = float(np.mean(lp["DW"] - lp["D"]))
    nulls = {k: [] for k in obs}

    for _ in range(n_perm):
        for m in CHAR_MECHS:
            groups_e = E.pos3_groups if m == "c" else E.strata
            groups_o = O.pos3_groups if m == "c" else O.strata
            he = permute_within(groups_e, E.h[m], rng)
            ho = permute_within(groups_o, O.h[m], rng)
            nulls[m].append(float(np.mean(cfit.mech(m, he, ho)["lp"] - lp["B0"])))
        sc_e, sc_o = shadow_idx(E, E.cache_idx, rng), shadow_idx(O, O.cache_idx, rng)
        sl_e, sl_o = shadow_idx(E, E.lag_idx, rng), shadow_idx(O, O.lag_idx, rng)
        cfw = crossfit_word(cache_e=sc_e, lag_e=sl_e, only_shadow=True, base={"L": cf_word["L"]})
        mw = word_split(E, all_e, O, all_o, NW, cache_ev=sc_o, lag_tr=sl_e, lag_ev=sl_o,
                        st=main_word["_st"], only_shadow=True)
        mw["L"] = main_word["L"]
        _, lpb = fit_mix("b", cf_char, cfw, main_char, mw)
        nulls["b"].append(float(np.mean(lpb - lp["B0"])))
        _, lpf = fit_mix("f", cf_char, cfw, main_char, mw)
        nulls["f"].append(float(np.mean(lpf - lp["B0"])))
        # R null: D keeps its REAL cache; only the W anchors are shadowed
        cfw_r = dict(cf_word)
        mw_r = dict(main_word)
        for k in ("W1", "W1_av", "W2", "W2_av"):
            cfw_r[k], mw_r[k] = cfw[k], mw[k]
        _, lpdw = fit_mix("DW", cf_char, cfw_r, main_char, mw_r)
        nulls["R"].append(float(np.mean(lpdw - lp["D"])))

    nb = PREREG["n_boot"]
    brng = np.random.default_rng(seed + 7)
    diffs = {m: lp["mech_" + m] - lp["B0"] for m in CHAR_MECHS}
    diffs["b"], diffs["f"], diffs["R"] = lp["b"] - lp["B0"], lp["f"] - lp["B0"], lp["DW"] - lp["D"]
    res_m = {m: null_summary(obs[m], nulls[m], diffs[m], O.page, brng, nb) for m in MECHS}
    res_R = null_summary(obs["R"], nulls["R"], diffs["R"], O.page, brng, nb)
    n_chars_o = float(sum(len(t["word"]) for t in O.toks))

    def desc(a, b):
        d = lp[a] - lp[b]
        return {"gain": round(float(d.mean()), 5), "gain_ci": boot_ci(d, O.page, brng, nb)}

    out = {
        "n_tokens_even": E.n, "n_tokens_odd": O.n, "n_pages_odd": len(O.page_groups),
        "alphabet_size": cs.V, "odd_oov_rate": round(float(np.mean(~main_word["_st"]["cnt"][O.wid].astype(bool))), 4),
        "bits_per_word_B0": round(float(-lp["B0"].mean()), 4),
        "bits_per_char_B0_incl_end": round(float(-lp["B0"].sum() / (n_chars_o + O.n)), 4),
        "bits_per_word_D": round(float(-lp["D"].mean()), 4),
        "bits_per_word_DW": round(float(-lp["DW"].mean()), 4),
        "mechanisms": res_m,
        "lexicon_gain_over_B0": desc("L", "B0"),
        "poe_char_gain_over_B0": desc("PoE", "B0"),
        "dressed_gain_over_B0": desc("D", "B0"),
        "R": res_R,
        "R1_lag1_only": desc("DW1", "D"),
        "R2_lag2to10_only": desc("DW2", "D"),
        "mixture_weights": {k: [round(float(x), 4) for x in v] for k, v in pis.items()},
        "char_kappas_B0": cfit.kappas, "char_kappas_mech": {m: o["kappa"] for m, o in mouts.items()},
        "poe_beta": poe["beta"],
        "n_perm": n_perm,
        "runtime_sec": round(time.perf_counter() - t0, 1),
    }
    det = "".join(m for m in MECHS if res_m[m]["detected"])
    print(f"  [exp21] {name:<26} B0={out['bits_per_word_B0']:.3f} b/w  D={out['bits_per_word_D']:.3f}  "
          f"R={res_R['gain']:+.4f} exc={res_R['excess']:+.4f} ci={res_R['excess_ci']} p={res_R['p_perm']:.4f} "
          f"| mech detected={det or '-'} | {out['runtime_sec']}s", flush=True)
    return out


# ============================ generative models (controls) ====================================
class Generator:
    """Samples from the fitted B0 char chain (mode='B0'), the dressed model D (mode='D'),
    or B0 with all six mechanisms planted by rejection (mode='PLANT')."""

    def __init__(self, even_pages, odd_pages, mode: str, seed: int):
        self.mode = mode
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        cs, E, O, NW, edges, vocab = build_sets(even_pages, odd_pages)
        self.cs, self.edges, self.vocab = cs, edges, vocab
        all_e = np.ones(E.n, bool)
        fold = (E.page % 2).astype(np.int64)
        cfit = CharFit(E, O, fold)
        mouts = {m: cfit.mech(m, E.h[m], O.h[m], rows=(mode == "D")) for m in CHAR_MECHS}
        self.fits, self.kappas = cfit.fits, cfit.kappas
        self.fit4 = {m: (o["fit"], o["kappa"]) for m, o in mouts.items()}
        self.beta = cfit.poe(mouts)["beta"] if mode == "D" else 1.0
        self.HS, self.X = cs.HS, cs.X
        self.cnt = Counter(t["word"] for t in E.toks)
        if mode == "D":
            cf_char, cf_word = {"PoE": cfit.poe(mouts)["cf_lp"]}, {}
            for trm, evm in [(fold == 1, fold == 0), (fold == 0, fold == 1)]:
                w = word_split(E, trm, E, evm, NW)
                for k, v in w.items():
                    if not k.startswith("_"):
                        cf_word.setdefault(k, np.zeros(E.n, dtype=v.dtype))[evm] = v
            self.pi = em_weights(comp_matrix(cf_char["PoE"], cf_word, ["L", "cr", "cf"]))
            st = word_stats(E, all_e, NW)
            self.lex_samplers = []
            for q in range(3):
                c, tot, T = st["lex"][q]
                p = (c + T * st["U"]) / (tot + T)
                nz = np.where(p > 0)[0]
                self.lex_samplers.append((nz, np.cumsum(p[nz]) / p[nz].sum()))
        if mode == "PLANT":
            top = [w for w, _ in self.cnt.most_common(N_ANCHOR)]
            perm = top[:]
            self.rng.shuffle(perm)
            self.partner = dict(zip(top, perm))
            self.page_bias: dict[int, int] = {}

    def _row(self, pos, a, b, hvals=None):
        HS, X = self.HS, self.X
        ctxs = [b, a * HS + b, pos * HS * HS + a * HS + b]
        r = np.full(X, 1.0 / X)
        for (pair, tot), k, c in zip(self.fits, self.kappas, ctxs):
            r = (pair[c * X:(c + 1) * X] + k * r) / (tot[c] + k)
        if hvals is None:
            return r
        lr3 = np.log(r)
        acc = lr3.copy()
        nc3 = 6 * HS * HS
        for m, hv in hvals.items():
            (pair, tot), k = self.fit4[m]
            c = hv * nc3 + ctxs[2]
            r4 = (pair[c * X:(c + 1) * X] + k * r) / (tot[c] + k)
            acc += self.beta * (np.log(r4) - lr3)
        acc = np.exp(acc - acc.max())
        return acc / acc.sum()

    def _sample_chars(self, feats, hvals=None) -> str:
        cs = self.cs
        s = feats["sigma"]
        a = cs.bound[s] if s in cs.bound else cs.c2i.get(s, cs.UNKH)
        b = cs.BOW
        out = []
        for _ in range(30):
            r = self._row(feats["pos"], a, b, hvals).copy()
            r[cs.UNKX] = 0.0
            if not out:
                r[cs.END] = 0.0
            r /= r.sum()
            x = int(self.np_rng.choice(len(r), p=r))
            if x == cs.END:
                break
            out.append(cs.chars[x])
            a, b = b, x
        return "".join(out) or cs.chars[0]

    def choose(self, feats, ln, i) -> str:
        if self.mode == "B0":
            return self._sample_chars(feats)
        if self.mode == "D":
            k = int(self.np_rng.choice(4, p=self.pi / self.pi.sum()))
            cw = feats["cache_words"]
            rare = [w for w in cw if self.cnt.get(w, 0) <= RARE_MAX]
            freq = [w for w in cw if self.cnt.get(w, 0) > RARE_MAX]
            if k == 1:
                nz, cum = self.lex_samplers[feats["pos3"]]
                return self.vocab[int(nz[np.searchsorted(cum, self.np_rng.random())])]
            if k == 2 and rare:
                return self.rng.choice(rare)
            if k == 3 and freq:
                return self.rng.choice(freq)
            hv = {"a": feats["h_a"], "c": bin_rate(feats["rate"], self.edges), "d": feats["h_d"], "e": feats["h_e"]}
            return self._sample_chars(feats, hv)
        # PLANT: all six mechanisms at fixed strength
        rare = [w for w in feats["cache_words"] if self.cnt.get(w, 0) <= RARE_MAX]
        if rare and self.rng.random() < 0.10:
            return rare[0]
        pw = feats["para_words"]
        if len(pw) >= 3 and pw[2] in self.partner and self.rng.random() < 0.30:
            return self.partner[pw[2]]
        bias = self.page_bias.setdefault(feats["page"], self.rng.choice((-1, 1)))
        g_line = GALLOWS[feats["h_a"] - 1] if feats["h_a"] else None
        for _ in range(100):
            w = self._sample_chars(feats)
            acc = 1.0
            wg = [c for c in w if c in "kt"]
            if g_line in ("k", "t") and wg and wg[0] != g_line:
                acc *= 0.25
            ne = w.count("e")
            if (bias > 0 and ne == 0) or (bias < 0 and ne >= 2):
                acc *= 0.2
            if feats["h_d"] == 0 and len(w) <= 4:
                acc *= 0.15
            if feats["h_e"] >= 4 and len(w) >= 6:
                acc *= 0.2
            if self.rng.random() < acc:
                return w
        return w

    def generate(self, layout_pages) -> list[dict]:
        toks = walk(layout_pages, self.choose)
        it = iter(t["word"] for t in toks)
        return [{"page": pg.get("page", ""), "lines": [dict(ln, words=[next(it) for _ in ln["words"]]) for ln in pg["lines"]]}
                for pg in layout_pages]


def pour(words: list[str], layout_pages) -> list[dict]:
    """Lay a word stream onto a Voynich layout (same line lengths, breaks, paragraph flags)."""
    pos, out = 0, []
    for pg in layout_pages:
        lines = []
        for ln in pg["lines"]:
            ws = words[pos:pos + len(ln["words"])]
            pos += len(ws)
            if ws:
                lines.append(dict(ln, words=ws, break_after=[b for b in ln["break_after"] if b < len(ws) - 1]))
        if lines:
            out.append({"page": pg.get("page", ""), "lines": lines})
    return out


def layouts():
    zl, it = load_ivtff(ZL_PATH), load_ivtff(IT_PATH)
    return {"ZL": extract_subcorpus_layout(zl, "B"), "IT": extract_subcorpus_layout(it, "B")}


# ============================ stages =========================================================
def build_corpora(stage: str, lay) -> dict:
    zl_ev, zl_od = lay["ZL"]
    it_ev, it_od = lay["IT"]
    out = {}
    if stage == "controls":
        g = Generator(zl_ev, zl_od, "B0", 21001)
        out["NEG_B0_ZL"] = (g.generate(zl_ev), g.generate(zl_od))
        g = Generator(zl_ev, zl_od, "D", 21002)
        out["NEG_DRESSED_ZL"] = (g.generate(zl_ev), g.generate(zl_od))
        g = Generator(it_ev, it_od, "D", 21003)
        out["NEG_DRESSED_IT"] = (g.generate(it_ev), g.generate(it_od))
        g = Generator(zl_ev, zl_od, "PLANT", 21004)
        out["POS_PLANTED_ZL"] = (g.generate(zl_ev), g.generate(zl_od))
        lat = load_historical_words("latin_herbal_egerton747", max_words=60000)
        lat_ev, lat_od = split_interleaved_words(lat, block_size=200)
        lat_rank = [w for w, _ in Counter(lat).most_common()]
        voy_rank = [w for w, _ in Counter(w for pg in zl_ev for ln in pg["lines"] for w in ln["words"]).most_common()]
        gen = Generator(zl_ev, zl_od, "B0", 21005)
        used = set(voy_rank)
        extra = []
        feats = {"sigma": "<L>", "pos": POS_M}
        while len(voy_rank) + len(extra) < len(lat_rank):
            feats["sigma"] = gen.rng.choice("ynlrs")
            w = gen._sample_chars(feats)
            if w not in used:
                used.add(w)
                extra.append(w)
        cb = dict(zip(lat_rank, voy_rank + extra))
        out["POS_CODEBOOK_LATIN"] = (pour([cb[w] for w in lat_ev], zl_ev), pour([cb[w] for w in lat_od], zl_od))
    elif stage == "g9":
        import torch

        assert not torch.cuda.is_available(), "CUDA must be hidden (CPU-only track)"
        from src.voynich_novel_algos import simulate_g9_pseudoling, train_g9_pseudoling_even

        tsv_by_page: dict[str, list[str]] = defaultdict(list)
        for r in load_tokens_tsv("standing_stem"):
            tsv_by_page[r["page"]].extend(pc for pc in r["layer"].split() if pc)
        for s in PREREG["g9_seeds"]:
            g9 = train_g9_pseudoling_even(zl_ev, tsv_by_page, seed=s)
            rr = random.Random(s + 1)
            out[f"G9_LineReset_s{s}"] = (simulate_g9_pseudoling(zl_ev, g9, rr, reset_each_line=True),
                                         simulate_g9_pseudoling(zl_od, g9, rr, reset_each_line=True))
    elif stage == "period":
        for k in PREREG["period_corpora"]:
            ws = load_historical_words(k, max_words=60000)
            ev, od = split_interleaved_words(ws, block_size=200)
            out[f"PERIOD_{k}"] = (pour(ev, zl_ev), pour(od, zl_od))
    elif stage == "real":
        out["VOYNICH_ZL_B"] = (zl_ev, zl_od)
        out["VOYNICH_IT_B"] = (it_ev, it_od)
    return out


def verdict(res: dict) -> dict:
    C = res["corpora"]
    g9 = [C[k]["R"]["excess"] for k in C if k.startswith("G9_")]
    g9max = max(g9)
    per = [C[k]["R"]["excess"] for k in C if k.startswith("PERIOD_")]
    per_med = float(np.median(per))

    def crit(k, neg):
        R = C[k]["R"]
        return {
            "c1_perm": bool(R["excess"] > 0 and R["p_perm"] <= ALPHA),
            "c2_above_g9_max": bool(R["excess_ci"][0] > g9max),
            "c3_above_neg_dressed": bool(R["excess_ci"][0] > C[neg]["R"]["excess_ci"][1]),
            "c4_message_level": bool(R["excess"] >= PREREG["message_fraction"] * per_med),
        }

    real = {"ZL": crit("VOYNICH_ZL_B", "NEG_DRESSED_ZL"), "IT": crit("VOYNICH_IT_B", "NEG_DRESSED_IT")}
    pos_cb = crit("POS_CODEBOOK_LATIN", "NEG_DRESSED_ZL")
    per_c = {k: crit(k, "NEG_DRESSED_ZL") for k in C if k.startswith("PERIOD_")}
    first3 = ("c1_perm", "c2_above_g9_max", "c3_above_neg_dressed")
    g_power = all(pos_cb[c] for c in first3) and sum(all(v[c] for c in first3) for v in per_c.values()) >= 3
    g_calib = not any(crit(k, "NEG_DRESSED_ZL")["c1_perm"] for k in ("NEG_B0_ZL", "NEG_DRESSED_ZL", "NEG_DRESSED_IT"))
    n_pos = sum(C["POS_PLANTED_ZL"]["mechanisms"][m]["detected"] for m in MECHS)
    n_neg = sum(C["NEG_B0_ZL"]["mechanisms"][m]["detected"] for m in MECHS)
    g_mech = n_pos >= 5 and n_neg == 0
    passes = {t: all(v.values()) for t, v in real.items()}
    if not (g_power and g_calib and g_mech):
        v = "INCONCLUSIVE"
    else:
        v = "PASS" if all(passes.values()) else "FAIL"
    mech_real = {m: {"ZL": C["VOYNICH_ZL_B"]["mechanisms"][m]["detected"],
                     "IT": C["VOYNICH_IT_B"]["mechanisms"][m]["detected"]} for m in MECHS}
    return {
        "alpha_bonferroni": ALPHA, "g9_R_excess_max": round(g9max, 5), "g9_R_excess_all": g9,
        "period_R_excess_median": round(per_med, 5), "message_level_threshold": round(PREREG["message_fraction"] * per_med, 5),
        "real_criteria": real, "pos_codebook_criteria": pos_cb, "period_criteria": per_c,
        "gate_power": g_power, "gate_calibration": g_calib,
        "gate_mechanism": {"pos_planted_detected": n_pos, "neg_b0_detected": n_neg, "ok": g_mech},
        "mechanisms_detected_on_both_transcriptions": {m: bool(v2["ZL"] and v2["IT"]) for m, v2 in mech_real.items()},
        "verdict": v,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["controls", "g9", "period", "real", "verdict"])
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--n-perm", type=int, default=PREREG["n_perm"])
    ap.add_argument("--dry", action="store_true", help="do not write results JSON")
    args = ap.parse_args()
    res = json.loads(OUT_PATH.read_text(encoding="utf-8")) if OUT_PATH.exists() else {}
    res["prereg"] = PREREG
    res.setdefault("corpora", {})
    if args.stage == "verdict":
        res["verdict"] = verdict(res)
        print(json.dumps(res["verdict"], indent=2))
    else:
        t0 = time.perf_counter()
        lay = layouts()
        corpora = build_corpora(args.stage, lay)
        print(f"[exp21] stage={args.stage} built {list(corpora)} in {time.perf_counter() - t0:.1f}s", flush=True)
        for i, (name, (ev, od)) in enumerate(corpora.items()):
            if args.only and name not in args.only:
                continue
            r = run_corpus(name, ev, od, args.n_perm, seed=21000 + 97 * i + len(name))
            if not args.dry:
                res["corpora"][name] = r
                OUT_PATH.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    if not args.dry:
        OUT_PATH.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
