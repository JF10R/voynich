"""Experiment 20 (cycle 3): Are Voynich words numbers in a positional slot notation?

H: each word = (prefix P, gallows G, core C, ending E) read as a mixed-radix number under some
unknown slot->digit map (codebook index, reference, or quantity).
  T1  (PRIMARY) per-slot orderings learned on Even folios (spectral seriation of same-slot
      co-adjacency); held-out on Odd: does the learned order beat random relabelled orders?
  T1b same on consecutive labels of a page.  T2 digit laws (type-level slot independence, Benford).
  T3 echo / edit<=2 adjacency of Zipf-sampled alphabetical codebooks vs Voynich.
Controls: planted numeral corpora (index locorum, codebook, Roman accounts) rendered in Voynich's
own slot inventories with hidden digit order; negatives: G9 (zero plaintext), slot-shuffled streams.
"""

from __future__ import annotations

import os

import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # CPU ONLY: another track owns the GPU
if os.environ.get("PYTHONHASHSEED") != "0":  # G9 training iterates str sets: pin hash order for reproducibility
    os.environ["PYTHONHASHSEED"] = "0"
    import subprocess

    raise SystemExit(subprocess.call([sys.executable, *sys.orig_argv[1:]]))

import argparse
import itertools
import json
import math
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")

import torch  # noqa: E402

from src.voynich_lib import (  # noqa: E402
    IT_PATH,
    ZL_PATH,
    is_clean_eva,
    load_historical_words,
    load_ivtff,
    load_tokens_tsv,
    split_parts,
    tokenize_glyphs,
)
import src.voynich_gpu_solver as _gs  # noqa: E402
import src.voynich_novel_algos as _na  # noqa: E402

_gs.get_device = lambda: torch.device("cpu")
_na.get_device = lambda: torch.device("cpu")
from src.voynich_novel_algos import simulate_g9_pseudoling, train_g9_pseudoling_even  # noqa: E402
from experiments.exp02_rarity_and_boundaries import analyze_repetition_part_a, control_to_pages  # noqa: E402
from experiments.exp04_bimodal_scribe_benchmark import extract_subcorpus_layout  # noqa: E402

OUT_PATH = Path(__file__).resolve().parents[1] / "experiments/exp20_results.json"

# ============================ PRE-REGISTRATION (frozen before real-Voynich run) ==========================
PREREG = {
    "hypothesis": (
        "Voynich words are numbers: (prefix,gallows,core,ending) slots = digits of a mixed-radix notation "
        "under an unknown slot->digit order. Consequence tested as PRIMARY: an order learned on Even folios "
        "makes adjacent distinct words numerically closer on held-out Odd folios than random relabelled orders, "
        "by more than the zero-plaintext G9 slot grammar does."
    ),
    "primary_metric": (
        "Z1 = Stouffer over slots P,G,C,E (K>3) of z_s = (gain_learned - mean gain_rand)/sd gain_rand on Odd folios, "
        "Currier B paragraphs. gain = E_indep[cyclic rank dist] - mean observed cyclic rank dist over adjacent "
        "within-line word pairs whose slot differs; order learned on Even by circular spectral seriation; "
        "null = 200 random per-slot symbol orders."
    ),
    "metric_revision": (
        "v1 metric (full mixed-radix |dF|, linear seriation) was replaced during the synth-only calibration stage, "
        "BEFORE any real-Voynich T1 number was computed: oracle orders gave only Z1=4.2 on PC_INDEX and a "
        "slot-shuffled negative gave Z1=3.39 (frequency-arrangement bias). Thresholds unchanged. Same edit: "
        "PC_INDEX source text 25k -> 60k words, because the 21,016-token index wrapped in pour() and Odd reused Even tokens."
    ),
    "pass_rule": (
        "PASS iff on BOTH ZL and IT: Z1 >= Z_CRIT and z_vs_G9 = (Z1 - mean Z1_G9)/sd Z1_G9 >= 3.0 over 20 G9 draws. "
        "Requires PC_INDEX detected (Z1 >= 5 and > max G9 Z1); PC undetected -> INCONCLUSIVE; else FAIL."
    ),
    "N_COMPARISONS": 12,
    "comparisons": [
        "T1 primary Z1 vs G9: ZL, IT (2)",
        "T1b label Z1 vs label-shuffle null: ZL, IT (2)",
        "T2 type-level slot excess-NMI vs numeral-PC panel: ZL, IT (2)",
        "T2 Benford best-slot z: ZL, IT (2)",
        "T3 imm-repeat ratio and edit<=2 ratio vs codebook-encoded period panel: ZL, IT (4)",
    ],
    "family_alpha": 0.05,
    "Z_G9_GATE": 3.0,
    "Z_PC_DETECT": 5.0,
    "N_NULL_ORDERS": 200,
    "N_G9_DRAWS": 20,
    "N_LABEL_NEG": 50,
    "MIN_SYM_COUNT": 3,
    "scope": "Currier B paragraph text for T1/T2/T3; all labels for T1b; Even->Odd folio parity as exp04.",
    "power_note": "T1 has no expected power against a prose codebook (adjacent prose words are not numerically close).",
    "verdict_map": "PC_INDEX undetected -> INCONCLUSIVE; detected and primary fails on either transcription -> FAIL.",
}
Z_CRIT = float(statistics.NormalDist().inv_cdf(1.0 - PREREG["family_alpha"] / PREREG["N_COMPARISONS"]))
SEED = 20261220
# ==========================================================================================================

GALLOWS = {"k", "t", "p", "f", "ckh", "cth", "cph", "cfh"}
SLOTS = ("P", "G", "C", "E")
_PARSE_CACHE: dict[str, tuple[str, str, str, str]] = {}


def slot_parse(word: str) -> tuple[str, str, str, str]:
    """(prefix, gallows, core-minus-gallows, ending); '-' = empty slot. Same parser for every stream."""
    r = _PARSE_CACHE.get(word)
    if r is None:
        p, c, e = split_parts(word)
        gl = list(tokenize_glyphs(c)) if c != "-" else []
        g = "-"
        for i, x in enumerate(gl):
            if x in GALLOWS:
                g = x
                del gl[i]
                break
        r = (p, g, "".join(gl) or "-", e)
        _PARSE_CACHE[word] = r
    return r


def layout_lines(pages: list[dict]) -> list[list[str]]:
    return [ln["words"] for pg in pages for ln in pg["lines"]]


def pour(words: list[str], layout: list[list[str]]) -> list[list[str]]:
    """Pour a token stream into a line-length layout (wraps if short)."""
    out, k = [], 0
    for ln in layout:
        out.append([words[(k + j) % len(words)] for j in range(len(ln))])
        k += len(ln)
    return out


# ------------------------------------------------- T1 core ------------------------------------------------
class SlotData:
    """Token slot ids + adjacent distinct pairs for a set of lines (lists of slot tuples)."""

    def __init__(self, tuple_lines: list[list[tuple]], vocab: list[dict[str, int]]):
        toks, a_idx, b_idx = [], [], []
        for ln in tuple_lines:
            base = len(toks)
            toks.extend(ln)
            for i in range(len(ln) - 1):
                if ln[i] != ln[i + 1]:
                    a_idx.append(base + i)
                    b_idx.append(base + i + 1)
        self.ids = np.array(
            [[vocab[s].get(t[s], vocab[s]["<RARE>"]) for s in range(4)] for t in toks], dtype=np.int64
        ).reshape(-1, 4)
        self.a = np.array(a_idx, dtype=np.int64)
        self.b = np.array(b_idx, dtype=np.int64)
        self.K = [len(v) for v in vocab]


def build_vocab(tuple_lines: list[list[tuple]]) -> list[dict[str, int]]:
    cnt = [Counter() for _ in range(4)]
    for ln in tuple_lines:
        for t in ln:
            for s in range(4):
                cnt[s][t[s]] += 1
    vocab = []
    for s in range(4):
        syms = sorted(x for x, c in cnt[s].items() if c >= PREREG["MIN_SYM_COUNT"])
        d = {x: i for i, x in enumerate(syms)}
        d["<RARE>"] = len(d)
        vocab.append(d)
    return vocab


def seriate(col_a: np.ndarray, col_b: np.ndarray, K: int) -> np.ndarray:
    """Circular spectral seriation of same-slot co-adjacency (obs/exp lift, off-diagonal): angle of the
    2 leading non-trivial Laplacian eigenvectors (covers digit carries, i.e. cyclic order). Rank per symbol."""
    if K <= 3:
        return np.arange(K)
    N = np.zeros((K, K))
    np.add.at(N, (col_a, col_b), 1.0)
    N = N + N.T
    r = N.sum(axis=1)
    E = np.outer(r, r) / max(r.sum(), 1.0)
    W = np.clip((N + 0.5) / (E + 0.5) - 1.0, 0.0, None) + 1e-4
    np.fill_diagonal(W, 0.0)
    dinv = 1.0 / np.sqrt(W.sum(axis=1))
    _, vecs = np.linalg.eigh(np.eye(K) - dinv[:, None] * W * dinv[None, :])
    ang = np.arctan2(vecs[:, 2] * dinv, vecs[:, 1] * dinv)
    rank = np.empty(K, dtype=np.int64)
    rank[np.argsort(ang, kind="stable")] = np.arange(K)
    return rank


def slot_gain(x_a: np.ndarray, x_b: np.ndarray, p: np.ndarray, rank: np.ndarray, K: int) -> float:
    """Independence-expected minus observed cyclic rank distance over adjacent pairs whose slot differs.
    Expectation uses the SAME order, so frequency arrangement cannot create gain; E over random orders = 0."""
    d = np.abs(rank[:, None] - rank[None, :])
    d = np.minimum(d, K - d).astype(float)
    np.fill_diagonal(d, 0.0)
    off = np.outer(p, p)
    np.fill_diagonal(off, 0.0)
    exp_d = float((off * d).sum() / max(off.sum(), 1e-12))
    m = x_a != x_b
    if not m.any():
        return 0.0
    return exp_d - float(d[x_a[m], x_b[m]].mean())


def fit_orders(sd: SlotData) -> list[np.ndarray]:
    return [seriate(sd.ids[sd.a, s], sd.ids[sd.b, s], sd.K[s]) for s in range(4)]


def eval_z1(sd: SlotData, ranks: list[np.ndarray], rng: np.random.Generator) -> dict:
    """Per-slot z of learned-order gain vs N random orders on the held-out set; Z1 = Stouffer over slots."""
    per, zs = {}, []
    for s in range(4):
        K = sd.K[s]
        if K <= 3:
            continue
        xa, xb = sd.ids[sd.a, s], sd.ids[sd.b, s]
        p = np.bincount(sd.ids[:, s], minlength=K).astype(float)
        p /= p.sum()
        g = slot_gain(xa, xb, p, ranks[s], K)
        null = [slot_gain(xa, xb, p, rng.permutation(K), K) for _ in range(PREREG["N_NULL_ORDERS"])]
        z = (g - float(np.mean(null))) / (float(np.std(null)) + 1e-12)
        per[SLOTS[s]] = {"K": K, "gain": round(g, 4), "null_sd": round(float(np.std(null)), 4), "z": round(z, 2)}
        zs.append(z)
    Z1 = float(np.sum(zs) / math.sqrt(len(zs))) if zs else float("nan")
    return {"Z1": round(Z1, 3), "per_slot": per, "n_pairs": int(len(sd.a))}


def run_t1(train_lines: list[list[tuple]], test_lines: list[list[tuple]], seed: int) -> dict:
    vocab = build_vocab(train_lines)
    tr, te = SlotData(train_lines, vocab), SlotData(test_lines, vocab)
    return eval_z1(te, fit_orders(tr), np.random.default_rng(seed))


def to_tuples(lines: list[list[str]]) -> list[list[tuple]]:
    return [[slot_parse(w) for w in ln] for ln in lines if ln]


def slot_shuffle(tuple_lines: list[list[tuple]], rng: random.Random) -> list[list[tuple]]:
    """Negative: each slot column permuted independently across all tokens (marginals kept, no order)."""
    flat = [t for ln in tuple_lines for t in ln]
    cols = [[t[s] for t in flat] for s in range(4)]
    for c in cols:
        rng.shuffle(c)
    out, k = [], 0
    for ln in tuple_lines:
        out.append([(cols[0][k + j], cols[1][k + j], cols[2][k + j], cols[3][k + j]) for j in range(len(ln))])
        k += len(ln)
    return out


# ------------------------------------------- numeral notation ---------------------------------------------
class Notation:
    """Mixed-radix notation over Voynich slot inventories, hidden digit order and significance order."""

    def __init__(self, inv: list[list[str]], rng: random.Random):
        self.inv = [list(x) for x in inv]
        for x in self.inv:
            rng.shuffle(x)  # hidden digit -> symbol map
        self.sig = tuple(rng.sample(range(4), 4))  # hidden significance order (most -> least)
        self.cap = math.prod(len(x) for x in self.inv)

    def encode(self, v: int) -> str:
        assert 0 <= v < self.cap
        digs = [0, 0, 0, 0]
        for s in reversed(self.sig):
            v, digs[s] = divmod(v, len(self.inv[s]))
        return "".join(self.inv[s][digs[s]] for s in range(4)).replace("-", "")


def render(t: tuple[str, ...]) -> str:
    return "".join(x for x in t if x != "-")


def build_inventories(even_words: list[str], n_c: int, n_e: int) -> list[list[str]]:
    """Voynich's own frequent slot symbols, greedily kept only if every combination round-trips."""
    cnt = [Counter() for _ in range(4)]
    for w in even_words:
        for s, x in enumerate(slot_parse(w)):
            cnt[s][x] += 1
    P = [x for x, _ in cnt[0].most_common() if x != "q"][:6]
    G = [x for x, _ in cnt[1].most_common()][:7]

    def ok(p_l, g_l, c_l, e_l) -> bool:
        return all(slot_parse(render(t)) == t for t in itertools.product(p_l, g_l, c_l, e_l) if render(t))

    E: list[str] = []
    for x, _ in cnt[3].most_common():
        if len(E) >= n_e:
            break
        if ok(P, G, ["-", "ch"], E + [x]):
            E.append(x)
    C: list[str] = []
    for x, _ in cnt[2].most_common():
        if len(C) >= n_c:
            break
        if ok(P, G, C + [x], E):
            C.append(x)
    assert ok(P, G, C, E), "inventory round-trip failed"
    return [P, G, C, E]


def pc_index(text: list[str], nota: Notation, words_per_line: int = 9, lines_per_page: int = 30) -> list[str]:
    """Index locorum: alphabetical headwords (freq>=2) -> ascending page.line refs, refs only."""
    refs: dict[str, list[int]] = defaultdict(list)
    for i, w in enumerate(text):
        ln = i // words_per_line
        ref = (ln // lines_per_page) * lines_per_page + ln % lines_per_page
        if not refs[w] or refs[w][-1] != ref:
            refs[w].append(ref)
    out = []
    for w in sorted(refs):
        if len(refs[w]) >= 2:
            out.extend(nota.encode(r % nota.cap) for r in refs[w])
    return out


def pc_codebook(text: list[str], nota: Notation) -> list[str]:
    """Running text -> alphabetical codebook index (dense, 1:1 on types) in the notation."""
    types = sorted(set(text))
    assert len(types) <= nota.cap, (len(types), nota.cap)
    idx = {w: i for i, w in enumerate(types)}
    return [nota.encode(idx[w]) for w in text]


def pc_roman_accounts(n: int, inv: list[list[str]], rng: random.Random) -> list[str]:
    """Roman-style account amounts 1..399 (Benford/log-uniform): P=denomination, G/C/E = C/X/I digits, 0 = empty."""
    P = inv[0][:]
    G = ["-"] + [x for x in inv[1] if x != "-"][:3]
    C = ["-"] + [x for x in inv[2] if x != "-"][:9]
    E = ["-"] + [x for x in inv[3] if x != "-"][:9]
    for x in (P, G[1:], C[1:], E[1:]):
        rng.shuffle(x)
    out = []
    for _ in range(n):
        v = int(math.exp(rng.uniform(0.0, math.log(400.0))))
        v = min(max(v, 1), 399)
        h, rem = divmod(v, 100)
        t, u = divmod(rem, 10)
        out.append(render((rng.choice(P), G[h], C[t], E[u])))
    return out


# ------------------------------------------------- T2 ------------------------------------------------------
def _H(c: Counter) -> float:
    n = sum(c.values())
    return -sum(v / n * math.log2(v / n) for v in c.values() if v)


def type_excess_nmi(tuples: list[tuple], rng: random.Random, reps: int = 20) -> dict:
    types = sorted(set(tuples))

    def nmi(ts):
        vals = []
        for i, j in itertools.combinations(range(4), 2):
            hi, hj = _H(Counter(t[i] for t in ts)), _H(Counter(t[j] for t in ts))
            hij = _H(Counter((t[i], t[j]) for t in ts))
            if min(hi, hj) > 1e-9:
                vals.append((hi + hj - hij) / min(hi, hj))
        return float(np.mean(vals))

    obs = nmi(types)
    shuf = []
    for _ in range(reps):
        cols = [[t[s] for t in types] for s in range(4)]
        for c in cols:
            rng.shuffle(c)
        shuf.append(nmi(list(zip(*cols))))
    eta = {}
    for s in range(4):
        c = Counter(t[s] for t in tuples)
        eta[SLOTS[s]] = round(_H(c) / math.log2(len(c)), 4) if len(c) > 1 else 0.0
    return {"n_types": len(types), "nmi_types": round(obs, 4), "nmi_shuf": round(float(np.mean(shuf)), 4),
            "excess_nmi": round(obs - float(np.mean(shuf)), 4), "token_eta_per_slot": eta}


BENFORD = np.array([math.log10(1 + 1 / d) for d in range(1, 10)])


def benford_best_slot(tuples: list[tuple], rng: np.random.Generator, reps: int = 200) -> dict:
    """Sorted top-K non-empty symbol profile per slot vs Benford (unknown symbol map); z vs parametric bootstrap."""
    per = {}
    for s in range(4):
        c = Counter(t[s] for t in tuples if t[s] != "-")
        K = min(9, len(c))
        if K < 3:
            continue
        top = np.array(sorted(c.values(), reverse=True)[:K], dtype=float)
        n = int(top.sum())
        p_obs = top / top.sum()
        bf = BENFORD[:K] / BENFORD[:K].sum()
        l1 = float(np.abs(p_obs - bf).sum())
        boot = []
        for _ in range(reps):
            smp = np.sort(rng.multinomial(n, bf))[::-1] / n
            boot.append(float(np.abs(smp - bf).sum()))
        z = (l1 - float(np.mean(boot))) / (float(np.std(boot)) + 1e-12)
        per[SLOTS[s]] = {"K": K, "L1": round(l1, 4), "z": round(z, 2)}
    best = min(per.items(), key=lambda kv: kv[1]["z"]) if per else (None, {"z": float("nan")})
    return {"per_slot": per, "best_slot": best[0], "best_z": best[1]["z"]}


# ------------------------------------------------- labels -------------------------------------------------
def label_pages(corpus) -> tuple[list[list[str]], list[list[str]]]:
    by_page: dict[str, list[str]] = defaultdict(list)
    for loc in corpus.loci:
        if loc.is_label:
            by_page[loc.page].extend(t.word for t in loc.tokens if is_clean_eva(t.word))
    order = [p for p in corpus.page_order if len(by_page.get(p, [])) >= 2]
    ev = [by_page[p] for i, p in enumerate(order) if i % 2 == 0]
    od = [by_page[p] for i, p in enumerate(order) if i % 2 == 1]
    return ev, od


def numbered_labels(layout: list[list[str]], nota: Notation, rng: random.Random) -> list[list[str]]:
    out = []
    for ln in layout:
        st = rng.randrange(0, nota.cap - len(ln) - 1)
        out.append([nota.encode(st + j if rng.random() > 0.25 else rng.randrange(nota.cap)) for j in range(len(ln))])
    return out


# ------------------------------------------------- T3 ------------------------------------------------------
def rep_stats(lines: list[list[str]], rng: random.Random) -> dict:
    pages = [{"sec": "X", "lines": lines[i : i + 20]} for i in range(0, len(lines), 20)]
    r = analyze_repetition_part_a(pages, rng, shuffles=60)
    return {"tokens": r["tokens"], "imm_ratio": r["imm_rep"]["ratio"],
            "R1_obs": r["imm_rep"]["by_tier"]["R1_2_5"]["obs"], "R1_exp": r["imm_rep"]["by_tier"]["R1_2_5"]["exp"],
            "R1_ratio": r["imm_rep"]["by_tier"]["R1_2_5"]["ratio"], "edit12_ratio": r["adj_edit12"]["ratio"],
            "edit12_excess_pp": r["adj_edit12"]["excess_pp"]}


def pages_lines(pages: list[dict]) -> list[list[str]]:
    return [ln for pg in pages for ln in pg["lines"]]


# ------------------------------------------------- main ----------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("synth", "real"), default="synth")
    args = ap.parse_args()
    real = args.stage == "real"
    t0 = time.perf_counter()
    rng = random.Random(SEED)
    assert not torch.cuda.is_available()
    out: dict = {"stage": args.stage, "prereg": PREREG, "Z_CRIT_bonferroni": round(Z_CRIT, 3),
                 "cuda_available": torch.cuda.is_available(), "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
                 "command": "python -X utf8 experiments/exp20_numeral_codebook_index_hypothesis.py --stage real"}

    zl, it = load_ivtff(ZL_PATH), load_ivtff(IT_PATH)
    tsv_by_page: dict[str, list[str]] = defaultdict(list)
    for r in load_tokens_tsv("standing_stem"):
        tsv_by_page[r["page"]].extend(pc for pc in r["layer"].split() if pc)
    splits = {"ZL": extract_subcorpus_layout(zl, "B"), "IT": extract_subcorpus_layout(it, "B")}
    zl_ev_lines, zl_od_lines = layout_lines(splits["ZL"][0]), layout_lines(splits["ZL"][1])

    # ---- notation + planted positive controls (rendered in Voynich's own slot inventories) ----
    inv = build_inventories([w for ln in zl_ev_lines for w in ln], n_c=16, n_e=12)
    nota = Notation(inv, random.Random(SEED + 1))
    latin = load_historical_words("latin_herbal_egerton747", 25000)
    out["notation"] = {"inventories": inv, "capacity": nota.cap, "hidden_sig_order": [SLOTS[s] for s in nota.sig]}
    pcs_words = {
        "PC_INDEX_latin": pc_index(load_historical_words("latin_herbal_egerton747", 60000), nota),
        "PC_CODEBOOK_latin": pc_codebook(latin, nota),
        "PC_ROMAN_ACCOUNTS": pc_roman_accounts(30000, inv, random.Random(SEED + 2)),
    }
    for k, ws in pcs_words.items():
        bad = sum(1 for w in set(ws) if render(slot_parse(w)) != w)
        assert bad == 0, (k, bad)

    # ---- T1 primary ----
    t1: dict = {"controls": {}, "G9": {}, "voynich": {}}
    n_ev = sum(len(x) for x in zl_ev_lines)
    for k, ws in pcs_words.items():
        ev_l, od_l = pour(ws, zl_ev_lines), pour(ws[n_ev:] + ws[:n_ev], zl_od_lines)
        t1["controls"][k] = run_t1(to_tuples(ev_l), to_tuples(od_l), SEED + 3)
        t1["controls"][k + "__SLOTSHUF_NEG"] = run_t1(
            slot_shuffle(to_tuples(ev_l), rng), slot_shuffle(to_tuples(od_l), rng), SEED + 4)
        print(f"[T1] {k:<28} {t1['controls'][k]}  shufneg Z1={t1['controls'][k + '__SLOTSHUF_NEG']['Z1']}", flush=True)

    g9_models = {}
    for tr, (ev, od) in splits.items():
        g9_models[tr] = train_g9_pseudoling_even(ev, tsv_by_page, seed=2026)
        zs, slot_z = [], defaultdict(list)
        for d in range(PREREG["N_G9_DRAWS"]):
            r_d = random.Random(SEED + 100 + d)
            sev = layout_lines(simulate_g9_pseudoling(ev, g9_models[tr], r_d))
            sod = layout_lines(simulate_g9_pseudoling(od, g9_models[tr], r_d))
            res = run_t1(to_tuples(sev), to_tuples(sod), SEED + 200 + d)
            zs.append(res["Z1"])
            for s, v in res["per_slot"].items():
                slot_z[s].append(v["z"])
        t1["G9"][tr] = {"Z1_draws": zs, "mean": round(float(np.mean(zs)), 3), "sd": round(float(np.std(zs, ddof=1)), 3),
                        "max": max(zs), "per_slot_z_mean": {s: round(float(np.mean(v)), 2) for s, v in slot_z.items()},
                        "per_slot_z_sd": {s: round(float(np.std(v, ddof=1)), 2) for s, v in slot_z.items()}}
        print(f"[T1] G9_{tr}: mean Z1={t1['G9'][tr]['mean']} sd={t1['G9'][tr]['sd']} max={t1['G9'][tr]['max']}", flush=True)

    pc = t1["controls"]["PC_INDEX_latin"]
    g9max = max(t1["G9"][tr]["max"] for tr in splits)
    pc_detected = pc["Z1"] >= PREREG["Z_PC_DETECT"] and pc["Z1"] > g9max
    t1["PC_INDEX_detected"] = pc_detected
    out["T1_primary"] = t1

    if not real:
        out["runtime_sec"] = round(time.perf_counter() - t0, 1)
        print(json.dumps({"pc_detected": pc_detected, "runtime": out["runtime_sec"]}))
        return

    passes = {}
    for tr, (ev, od) in splits.items():
        v = run_t1(to_tuples(layout_lines(ev)), to_tuples(layout_lines(od)), SEED + 5)
        v["Z1_SLOTSHUF_NEG"] = run_t1(slot_shuffle(to_tuples(layout_lines(ev)), rng),
                                      slot_shuffle(to_tuples(layout_lines(od)), rng), SEED + 6)["Z1"]
        g = t1["G9"][tr]
        v["z_vs_G9"] = round((v["Z1"] - g["mean"]) / max(g["sd"], 1e-6), 3)
        passes[tr] = v["Z1"] >= Z_CRIT and v["z_vs_G9"] >= PREREG["Z_G9_GATE"]
        t1["voynich"][tr] = v
        print(f"[T1] VOYNICH_{tr}_B {v}", flush=True)
    primary_pass = all(passes.values())
    verdict = "INCONCLUSIVE" if not pc_detected else ("PASS" if primary_pass else "FAIL")
    t1["primary_pass_by_transcription"] = passes

    # ---- T1b labels ----
    t1b: dict = {}
    for tr, corp in (("ZL", zl), ("IT", it)):
        lev, lod = label_pages(corp)
        v = run_t1(to_tuples(lev), to_tuples(lod), SEED + 7)
        vocab = build_vocab(to_tuples(lev))
        ranks = fit_orders(SlotData(to_tuples(lev), vocab))
        flat = [w for ln in lod for w in ln]
        negz = []
        for d in range(PREREG["N_LABEL_NEG"]):
            r_d = random.Random(SEED + 300 + d)
            f2 = flat[:]
            r_d.shuffle(f2)
            negz.append(eval_z1(SlotData(to_tuples(pour(f2, lod)), vocab), ranks,
                                np.random.default_rng(SEED + 400 + d))["Z1"])
        v["neg_label_shuffle_mean"], v["neg_label_shuffle_sd"] = round(float(np.mean(negz)), 3), round(float(np.std(negz, ddof=1)), 3)
        v["z_vs_neg"] = round((v["Z1"] - v["neg_label_shuffle_mean"]) / max(v["neg_label_shuffle_sd"], 1e-6), 3)
        v["n_label_tokens_even_odd"] = [sum(map(len, lev)), sum(map(len, lod))]
        pcl = run_t1(to_tuples(numbered_labels(lev, nota, random.Random(SEED + 8))),
                     to_tuples(numbered_labels(lod, nota, random.Random(SEED + 9))), SEED + 10)
        v["PC_numbered_labels_Z1"] = pcl["Z1"]
        v["pass"] = v["z_vs_neg"] >= Z_CRIT and pcl["Z1"] >= PREREG["Z_PC_DETECT"]
        t1b[tr] = v
        print(f"[T1b] labels {tr}: {v}", flush=True)
    out["T1b_labels"] = t1b

    # ---- T2 digit laws ----
    t2: dict = {}
    nrng = np.random.default_rng(SEED + 11)
    streams = {k: [slot_parse(w) for w in ws] for k, ws in pcs_words.items()}
    for tr, (ev, od) in splits.items():
        streams[f"VOYNICH_{tr}_B"] = [slot_parse(w) for ln in layout_lines(ev) + layout_lines(od) for w in ln]
    for tr in splits:
        sev = layout_lines(simulate_g9_pseudoling(splits[tr][0], g9_models[tr], random.Random(SEED + 12)))
        sod = layout_lines(simulate_g9_pseudoling(splits[tr][1], g9_models[tr], random.Random(SEED + 13)))
        streams[f"NEG_G9_{tr}"] = [slot_parse(w) for ln in sev + sod for w in ln]
    for k, tl in streams.items():
        t2[k] = {**type_excess_nmi(tl, random.Random(SEED + 14)), "benford": benford_best_slot(tl, nrng)}
        print(f"[T2] {k:<24} excessNMI={t2[k]['excess_nmi']} eta={t2[k]['token_eta_per_slot']} benford_best_z={t2[k]['benford']['best_z']}", flush=True)
    pc_ex = [t2[k]["excess_nmi"] for k in pcs_words]
    for tr in splits:
        v = t2[f"VOYNICH_{tr}_B"]
        v["z_excess_nmi_vs_PC_panel"] = round((v["excess_nmi"] - float(np.mean(pc_ex))) / (float(np.std(pc_ex, ddof=1)) + 1e-9), 2)
        v["nmi_compatible_with_numerals"] = v["z_excess_nmi_vs_PC_panel"] <= Z_CRIT
        v["benford_compatible"] = v["benford"]["best_z"] <= Z_CRIT
    t2["PC_ROMAN_benford_detected"] = t2["PC_ROMAN_ACCOUNTS"]["benford"]["best_z"] <= Z_CRIT
    out["T2_digit_laws"] = t2

    # ---- T3 echo / edit<=2 under codebook ----
    t3: dict = {"codebook_panel": {}, "plaintext_panel": {}}
    rrng = random.Random(SEED + 15)
    for key in ("latin_herbal_egerton747", "northit_bologna_ricettario", "enhg_hortus_sanitatis", "oldczech_herbar"):
        txt = load_historical_words(key, 16000)
        lines = [txt[i : i + 9] for i in range(0, len(txt) - 8, 9)]
        t3["plaintext_panel"][key] = rep_stats(lines, rrng)
        enc = pc_codebook(txt, nota)
        t3["codebook_panel"][key] = rep_stats([enc[i : i + 9] for i in range(0, len(enc) - 8, 9)], rrng)
        print(f"[T3] {key}: plain={t3['plaintext_panel'][key]} codebook={t3['codebook_panel'][key]}", flush=True)
    t3["PC_INDEX_latin"] = rep_stats(pour(pcs_words["PC_INDEX_latin"], zl_ev_lines + zl_od_lines), rrng)
    for tr, (ev, od) in splits.items():
        t3[f"VOYNICH_{tr}_B"] = rep_stats(layout_lines(ev) + layout_lines(od), rrng)
        sim = layout_lines(simulate_g9_pseudoling(ev, g9_models[tr], random.Random(SEED + 16))) + \
            layout_lines(simulate_g9_pseudoling(od, g9_models[tr], random.Random(SEED + 17)))
        t3[f"NEG_G9_{tr}"] = rep_stats(sim, rrng)
        for m in ("imm_ratio", "edit12_ratio"):
            panel = [t3["codebook_panel"][k][m] for k in t3["codebook_panel"]]
            z = (t3[f"VOYNICH_{tr}_B"][m] - float(np.mean(panel))) / (float(np.std(panel, ddof=1)) + 1e-9)
            t3[f"VOYNICH_{tr}_B"][f"z_{m}_vs_codebook"] = round(z, 2)
            t3[f"VOYNICH_{tr}_B"][f"{m}_codebook_falsified"] = z > Z_CRIT
        print(f"[T3] VOYNICH_{tr}_B {t3[f'VOYNICH_{tr}_B']}  G9={t3[f'NEG_G9_{tr}']}", flush=True)
    out["T3_echo_edit"] = t3

    out["verdict"] = verdict
    out["runtime_sec"] = round(time.perf_counter() - t0, 1)
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[exp20 DONE {out['runtime_sec']}s] verdict={verdict} -> {OUT_PATH}")


if __name__ == "__main__":
    main()
