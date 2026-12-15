"""Experiment 22: are Voynich labels referential names or a positional artefact? (F3 crack)

T1 label->own-page paragraph coupling, exact within-(section,hand,Currier) page permutation.
T2 cross-page local-context consistency of label words vs frequency/dispersion/Currier-matched
   non-label words (neighbour seam-stripped cores); demoted (failed its POS, AMENDMENT_1).
T2b (PRIMARY, amended before real data) own-page specificity of labels vs exact copy-artefact null.
T3 label-initial morphology (o-, q-) vs positional references (line-initial, para-initial, 1-word lines).
Controls: POS herbal (Egerton 747, plant names as labels, word-for-word codebook), POS3 planted o-shift,
NEG G9 zero-plaintext labels sampled from the page (copy artefact) / generated as isolated lines.
Statistics on Odd folios (ZL page-order parity); top-50, bins and G9 training from Even.
Usage: python -X utf8 experiments/exp22_label_paragraph_coupling_sections.py [--stage controls|full]
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # CPU only: another track owns the GPU ("" is deleted on Windows)

import itertools
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")

from src.voynich_lib import (
    IT_PATH,
    PERIOD_DIR,
    WORD_RE,
    ZL_PATH,
    is_clean_eva,
    load_ivtff,
    load_tokens_tsv,
    peel_skeleton,
)

OUT_PATH = Path(__file__).resolve().parents[1] / "experiments/exp22_results.json"

# ============================ PRE-REGISTRATION (frozen before real data) ============================
PREREG = {
    "hypothesis": (
        "H1 referential naming: Voynich labels are names of the drawn objects; label words recur in "
        "paragraphs in a more consistent local context (cross-page, neighbour seam-stripped cores) than "
        "frequency/dispersion/Currier-matched non-label words, AND labels couple to their own page's paragraph. "
        "H0 positional artefact: label words behave like page vocabulary / positional fills (D ~ 0)."
    ),
    "primary_metric": (
        "T2 D = weighted mean over (freq x dispersion x Currier) bins of [mean C(label types) - mean C(non-label "
        "types)], C(w) = cross-page pair collision rate of left/right neighbour core_skel; Odd folios, "
        "label types = clean label tokens on Odd pages, paragraph types with >=3 Odd occurrences, not in Even top-50."
    ),
    "primary_pass": (
        "D > 0 with stratified-permutation p < 0.05/K (Bonferroni over all K real-data p-values) on BOTH ZL and IT, "
        "AND D_real > max D over NEG_G9_PAGE(rho*) and NEG_G9_ISO draws on both."
    ),
    "verdict_rule": (
        "PASS (referential naming) iff primary passes AND T1 pooled Odd coupling p < 0.05/K on both. "
        "FAIL (no referential evidence / positional artefact) iff POS herbal detected by T2 and primary fails. "
        "INCONCLUSIVE iff POS not detected by T2 or any NEG gives a false positive at alpha 0.05."
    ),
    "t1_rule": "pooled over strata with >=2 Odd pages; per-stratum evaluated only if >=5 Odd pages (others descriptive)",
    "t3_rule": "o-initial excess (one-sided up) and q-initial deficit (one-sided down) vs refs LS (line-initial), PS (para-initial), ISO (1-token para lines, evaluable iff n>=30); expected rate stratified by (hand,Currier) with >=30 ref tokens else pooled",
    "multi_token_labels": "T1/T2 use every clean token of a label locus; T3 uses the first token only",
    "rho_star_rule": "rho* = grid value whose NEG_G9_PAGE mean T1 lift is closest to the real Odd pooled lift (per transcription)",
    "prior_knowledge": "exp01 ZL all-page per-stratum T1 lifts (A 1.97, B 1.33, C 3.11, H 2.68, P 1.20; all p>0.08) and probe_2 lifts were known before this run",
    "AMENDMENT_1_before_real_data": (
        "Control-only calibration (no real-Voynich statistic computed): T2 failed its POS (herbal plant names have LOWER "
        "context consistency, D=-0.08..-0.11) and NEG_G9_ISO gave 20-40% false positives, so T2 is demoted to a secondary, "
        "control-invalid test. T3 vs PS is control-invalid (NEG_G9_ISO o-vs-PS FP 0.9): decisions use T3 vs LS only. "
        "NEW PRIMARY = T2b Q (below). Thresholds frozen here."
    ),
    "primary_metric_amended": (
        "T2b Q = mean over label types found on their own Odd page of [own-page share c_pw/C_w - expected share of a "
        "token-weighted page word of the same C_w bin] (exact copy-artefact null: label = random page token). "
        "One-sided p from 20,000 null draws."
    ),
    "primary_pass_amended": (
        "Q > 0 and p < 0.05/K on BOTH ZL and IT (Odd), AND Q > max Q over NEG_G9_PAGE(rho*) and NEG_G9_ISO draws."
    ),
    "verdict_rule_amended": (
        "PASS iff primary passes AND T1 pooled Odd p < 0.05/K on both. Else: if POS herbal power at 0.05/K (share of 20 "
        "draws with T2b p<0.05/K) >= 0.8 -> FAIL; if < 0.8 -> INCONCLUSIVE (underpowered null). Any NEG Q false-positive "
        "rate > 0.2 at 0.05 -> INCONCLUSIVE."
    ),
}
SEED = 20261222
TOPK_STOP = 50
T2_MIN_OCC = 3
T2_VARIANT = "cross_page"  # fixed after control-only calibration (see report)
MIN_PAGES_STRATUM_EVAL = 5
T3_REF_MIN = 30
ALPHA_FAMILY = 0.05
EXPECTED_K = 36  # per transcription x split: T1 pooled+B+P, T2, T2b, T3 {o,q}x{LS,PS}; actual K at runtime
N_PERM_T1_REAL = 20000
N_PERM_T2_REAL = 5000
N_PERM_T3_REAL = 20000
N_PERM_CTRL = 1000
N_DRAWS_NEG = 10
N_DRAWS_POS = 20
RHO_GRID = (0.0, 0.1, 0.25, 0.5, 1.0)
POS3_O_SHIFT = 0.40
FREQ_BINS = (3, 4, 6, 10, 20, 50, 10**9)
DISP_BINS = (2, 3, 5, 10, 10**9)
# ===================================================================================================

_CORE_CACHE: dict[str, str] = {}


def core_of(w: str) -> str:
    c = _CORE_CACHE.get(w)
    if c is None:
        c = peel_skeleton(w)["core_skel"] or "-"
        _CORE_CACHE[w] = c
    return c


def bin_index(x: int, edges: tuple[int, ...]) -> int:
    for i in range(len(edges) - 1):
        if edges[i] <= x < edges[i + 1]:
            return i
    return -1


# ------------------------------------------------------------------ views
def page_parity(zl_order: list[str], order: list[str]) -> dict[str, int]:
    base = {p: i % 2 for i, p in enumerate(zl_order)}
    return {p: base.get(p, i % 2) for i, p in enumerate(order)}


def build_real_view(c, parity: dict[str, int], split: int) -> dict:
    pages: dict[str, dict] = {}
    for p in c.page_order:
        if parity.get(p) != split:
            continue
        m = c.pages_meta.get(p, {})
        pages[p] = {
            "stratum": (m.get("I", "?"), m.get("H", "?"), m.get("L", "?")),
            "hl": (m.get("H", "?"), m.get("L", "?")),
            "lines": [],
            "labels": [],
        }
    for loc in c.loci:
        if loc.page not in pages:
            continue
        toks = [t for t in loc.tokens if is_clean_eva(t.word)]
        if not toks:
            continue
        pg = pages[loc.page]
        if loc.is_para:
            pg["lines"].append(
                {
                    "words": [t.word for t in toks],
                    "is_para_start": loc.is_para_start,
                    "is_para_end": loc.is_para_end,
                    "break_after": sorted(i for i, t in enumerate(toks) if t.before_break),
                    "hand": pg["hl"][0],
                }
            )
        elif loc.is_label:
            pg["labels"].append([t.word for t in toks])
    return pages


def view_layout(view: dict) -> list[dict]:
    return [{"page": p, "lines": v["lines"]} for p, v in view.items() if v["lines"]]


def para_tokens(view: dict) -> list[str]:
    return [w for v in view.values() for ln in v["lines"] for w in ln["words"]]


# ------------------------------------------------------------------ T1 coupling
def _perm_hits(H: np.ndarray, n_perm: int, rng: np.random.Generator) -> np.ndarray:
    n = H.shape[0]
    perms = np.argsort(rng.random((n_perm, n)), axis=1)
    return H[np.arange(n)[None, :], perms].sum(axis=1)


def _exact_hits(H: np.ndarray) -> np.ndarray:
    n = H.shape[0]
    return np.array([sum(H[i, pi[i]] for i in range(n)) for pi in itertools.permutations(range(n))])


def t1_coupling(view: dict, stop: set[str], n_perm: int, seed: int, per_stratum: bool = True) -> dict:
    rng = np.random.default_rng(seed)
    groups: dict[tuple, list[str]] = defaultdict(list)
    for p, v in view.items():
        if v["labels"] and v["lines"]:
            groups[v["stratum"]].append(p)
    pooled_null = None
    pooled_obs = 0
    strata_out = {}
    n_pages = 0
    n_labels = 0
    for key in sorted(groups, key=str):
        plist = groups[key]
        L = [{w for lab in view[p]["labels"] for w in lab} - stop for p in plist]
        P = [{w for ln in view[p]["lines"] for w in ln["words"]} - stop for p in plist]
        H = np.array([[len(L[i] & P[j]) for j in range(len(plist))] for i in range(len(plist))], dtype=np.int64)
        obs = int(np.trace(H))
        rec = {"pages": len(plist), "label_types": int(sum(len(x) for x in L)), "obs_hits": obs}
        if len(plist) < 2:
            rec["status"] = "untestable_single_page"
            strata_out["_".join(str(k) for k in key)] = rec
            continue
        null = _perm_hits(H, n_perm, rng)
        pooled_null = null if pooled_null is None else pooled_null + null
        pooled_obs += obs
        n_pages += len(plist)
        n_labels += rec["label_types"]
        if per_stratum:
            exp_h = float(null.mean())
            rec.update(
                {
                    "exp_hits": round(exp_h, 3),
                    "lift": round(obs / exp_h, 3) if exp_h > 0 else None,
                    "p_mc": round(float((np.sum(null >= obs) + 1) / (n_perm + 1)), 5),
                    "evaluable": len(plist) >= MIN_PAGES_STRATUM_EVAL,
                }
            )
            if len(plist) <= 8:
                ex = _exact_hits(H)
                rec["p_exact"] = round(float(np.mean(ex >= obs)), 5)
                rec["min_attainable_p"] = round(1.0 / math.factorial(len(plist)), 5)
        strata_out["_".join(str(k) for k in key)] = rec
    out = {"strata": strata_out}
    if pooled_null is not None:
        e = float(pooled_null.mean())
        out["pooled"] = {
            "pages": n_pages,
            "label_types": n_labels,
            "obs_hits": pooled_obs,
            "exp_hits": round(e, 3),
            "lift": round(pooled_obs / e, 3) if e > 0 else None,
            "p": round(float((np.sum(pooled_null >= pooled_obs) + 1) / (n_perm + 1)), 6),
        }
    return out


# ------------------------------------------------------------------ T2 context consistency
def _pair_stats(items: list[tuple[str, str]]) -> tuple[int, int]:
    """items = (page, feature); return (same-feature pairs, total pairs) [cross-page or all]."""
    n = len(items)
    tot = n * (n - 1) // 2
    same = sum(c * (c - 1) // 2 for c in Counter(f for _, f in items).values())
    if T2_VARIANT == "cross_page":
        tot -= sum(c * (c - 1) // 2 for c in Counter(p for p, _ in items).values())
        same -= sum(c * (c - 1) // 2 for c in Counter(items).values())
    return same, tot


def t2_context(view: dict, label_types: set[str], stop: set[str], n_perm: int, seed: int,
               currier_of: dict[str, str] | None = None) -> dict:
    rng = np.random.default_rng(seed)
    left: dict[str, list] = defaultdict(list)
    right: dict[str, list] = defaultdict(list)
    cnt: Counter[str] = Counter()
    pages_of: dict[str, set] = defaultdict(set)
    lang_of: dict[str, Counter] = defaultdict(Counter)
    for p, v in view.items():
        lg = (currier_of or {}).get(p, "?")
        for ln in v["lines"]:
            ws = ln["words"]
            for i, w in enumerate(ws):
                cnt[w] += 1
                pages_of[w].add(p)
                lang_of[w][lg] += 1
                if i > 0:
                    left[w].append((p, core_of(ws[i - 1])))
                if i + 1 < len(ws):
                    right[w].append((p, core_of(ws[i + 1])))
    min_disp = 2 if T2_VARIANT == "cross_page" else 1
    vals: dict[str, float] = {}
    bins: dict[str, tuple] = {}
    for w, n in cnt.items():
        if w in stop or n < T2_MIN_OCC or len(pages_of[w]) < min_disp:
            continue
        sl, tl = _pair_stats(left[w])
        sr, tr = _pair_stats(right[w])
        parts = [s / t for s, t in ((sl, tl), (sr, tr)) if t > 0]
        if not parts:
            continue
        vals[w] = sum(parts) / len(parts)
        dbins = DISP_BINS if T2_VARIANT == "cross_page" else (1,) + DISP_BINS
        bins[w] = (bin_index(n, FREQ_BINS), bin_index(len(pages_of[w]), dbins), lang_of[w].most_common(1)[0][0])
    by_bin: dict[tuple, list] = defaultdict(list)
    for w, b in bins.items():
        by_bin[b].append(w)
    arrs = []
    n_lab_total = 0
    for b, ws in by_bin.items():
        lab = [w for w in ws if w in label_types]
        non = [w for w in ws if w not in label_types]
        if not lab or not non:
            continue
        v = np.array([vals[w] for w in lab] + [vals[w] for w in non])
        arrs.append((v, len(lab)))
        n_lab_total += len(lab)
    if n_lab_total == 0:
        return {"n_label_types": 0, "D": None, "p": None}

    def stat(perm_idx_list):
        tot = 0.0
        for (v, k), idx in zip(arrs, perm_idx_list):
            vv = v[idx] if idx is not None else v
            tot += k * (vv[:k].mean() - vv[k:].mean())
        return tot / n_lab_total

    obs = stat([None] * len(arrs))
    null = np.empty(n_perm)
    for r in range(n_perm):
        null[r] = stat([rng.permutation(len(v)) for v, _ in arrs])
    return {
        "n_label_types": n_lab_total,
        "n_eligible_types": len(vals),
        "n_bins_used": len(arrs),
        "mean_C_label": round(float(np.concatenate([v[:k] for v, k in arrs]).mean()), 5),
        "mean_C_nonlabel_matched": round(float(np.concatenate([v[k:] for v, k in arrs]).mean()), 5),
        "D": round(float(obs), 5),
        "null_mean": round(float(null.mean()), 5),
        "null_sd": round(float(null.std()), 5),
        "z": round(float((obs - null.mean()) / null.std()), 3) if null.std() > 0 else None,
        "p": round(float((np.sum(null >= obs) + 1) / (n_perm + 1)), 6),
    }


# ------------------------------------------------------------------ T2b page specificity (amended primary)
SPEC_BINS = (1, 2, 3, 5, 10, 20, 10**9)


def t2b_specificity(view: dict, stop: set[str], n_sims: int, seed: int) -> dict:
    """Own-page share s=c_pw/C_w of label types found on their page vs token-weighted page words of same C_w bin."""
    rng = np.random.default_rng(seed)
    C: Counter[str] = Counter()
    pc: dict[str, Counter] = {}
    for p, v in view.items():
        pc[p] = Counter(w for ln in v["lines"] for w in ln["words"])
        C.update(pc[p])
    pools: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
    hits = []
    for p, v in view.items():
        if not (v["labels"] and v["lines"]):
            continue
        for w in sorted({w for lab in v["labels"] for w in lab} - stop):
            if pc[p][w] >= 1:
                b = bin_index(C[w], SPEC_BINS)
                if (p, b) not in pools:
                    ws = [x for x in pc[p] if x not in stop and bin_index(C[x], SPEC_BINS) == b]
                    wt = np.array([pc[p][x] for x in ws], dtype=float)
                    pools[(p, b)] = (np.array([pc[p][x] / C[x] for x in ws]), wt / wt.sum())
                hits.append((pc[p][w] / C[w], (p, b)))
    if not hits:
        return {"n_hits": 0, "Q": None, "p": None}
    s_obs = np.array([s for s, _ in hits])
    E = np.array([float(np.dot(*pools[k])) for _, k in hits])
    Q = float((s_obs - E).mean())
    null = np.zeros(n_sims)
    for (_, k), e in zip(hits, E):
        vals, prob = pools[k]
        null += vals[rng.choice(len(vals), size=n_sims, p=prob)] - e
    null /= len(hits)
    return {
        "n_hits": len(hits),
        "mean_share_label": round(float(s_obs.mean()), 5),
        "mean_share_expected_copy": round(float(E.mean()), 5),
        "Q": round(Q, 5),
        "null_sd": round(float(null.std()), 5),
        "z": round(float((Q - null.mean()) / null.std()), 3) if null.std() > 0 else None,
        "p": round(float((np.sum(null >= Q - 1e-12) + 1) / (n_sims + 1)), 6),
    }


# ------------------------------------------------------------------ T3 morphology
def t3_refs(view: dict) -> dict[str, list[tuple[str, tuple]]]:
    refs = {"LS": [], "PS": [], "ISO": []}
    for v in view.values():
        for ln in v["lines"]:
            w0 = ln["words"][0]
            refs["PS" if ln["is_para_start"] else "LS"].append((w0, v["hl"]))
            if len(ln["words"]) == 1:
                refs["ISO"].append((w0, v["hl"]))
    return refs


def t3_labels(view: dict) -> list[tuple[str, tuple]]:
    return [(lab[0], v["hl"]) for v in view.values() for lab in v["labels"] if lab]


def t3_test(labels: list, refs: list, feat, direction: str, n_perm: int, seed: int) -> dict:
    if len(refs) < T3_REF_MIN or not labels:
        return {"evaluable": False, "n_labels": len(labels), "n_ref": len(refs)}
    rng = np.random.default_rng(seed)
    ref_by: dict[tuple, list[int]] = defaultdict(list)
    for w, s in refs:
        ref_by[s].append(int(feat(w)))
    all_ref = [int(feat(w)) for w, _ in refs]
    lab_by: dict[object, list[int]] = defaultdict(list)
    for w, s in labels:
        g = s if len(ref_by.get(s, [])) >= T3_REF_MIN else "*"
        lab_by[g].append(int(feat(w)))
    nL = len(labels)
    obs_lab = sum(sum(v) for v in lab_by.values()) / nL
    exp_rate = 0.0
    null = np.zeros(n_perm)
    groups = {}
    for g, lv in sorted(lab_by.items(), key=lambda kv: str(kv[0])):
        rv = ref_by[g] if g != "*" else all_ref
        k_l, n_l = sum(lv), len(lv)
        k_r, n_r = sum(rv), len(rv)
        groups[str(g)] = {"n_labels": n_l, "label_rate": round(k_l / n_l, 4), "n_ref": n_r,
                          "ref_rate": round(k_r / n_r, 4), "pooled_fallback": g == "*"}  # descriptive, post hoc
        exp_rate += n_l * k_r / n_r
        K, N = k_l + k_r, n_l + n_r
        S = rng.hypergeometric(K, N - K, n_l, size=n_perm)
        null += S - n_l * (K - S) / n_r
    exp_rate /= nL
    obs = obs_lab - exp_rate
    null /= nL
    if direction == "up":
        p = (np.sum(null >= obs - 1e-12) + 1) / (n_perm + 1)
    else:
        p = (np.sum(null <= obs + 1e-12) + 1) / (n_perm + 1)
    return {
        "evaluable": True,
        "n_labels": nL,
        "n_ref": len(refs),
        "label_rate": round(obs_lab, 4),
        "expected_rate": round(exp_rate, 4),
        "delta": round(obs, 4),
        "p": round(float(p), 6),
        "groups_descriptive": groups,
    }


FEATS = {"o_initial": (lambda w: w.startswith("o"), "up"), "q_initial": (lambda w: w.startswith("q"), "down")}


def t3_all(view: dict, n_perm: int, seed: int) -> dict:
    labs = t3_labels(view)
    refs = t3_refs(view)
    out = {}
    for i, (fname, (fn, d)) in enumerate(FEATS.items()):
        for j, (rname, rl) in enumerate(refs.items()):
            out[f"{fname}_vs_{rname}"] = t3_test(labs, rl, fn, d, n_perm, seed + 10 * i + j)
    return out


# ------------------------------------------------------------------ G9 controls
def train_g9(even_layout: list[dict], tsv_by_page: dict, seed: int) -> dict:
    import torch
    import src.voynich_gpu_solver as gs
    import src.voynich_novel_algos as na
    gs.get_device = na.get_device = lambda: torch.device("cpu")  # belt and braces: CPU only
    torch.set_num_threads(1)  # determinism of G9 Baum-Welch across runs
    torch.manual_seed(seed)
    assert not torch.cuda.is_available(), "CUDA visible: CPU-only rule"
    return na.train_g9_pseudoling_even(even_layout, tsv_by_page, seed=seed)


def g9_sim_view(real_view: dict, model: dict, rng: random.Random) -> dict:
    from src.voynich_novel_algos import simulate_g9_pseudoling
    sim = simulate_g9_pseudoling(view_layout(real_view), model, rng, reset_each_line=True)
    sim_by = {pg["page"]: pg["lines"] for pg in sim}
    return {p: {**v, "lines": sim_by.get(p, []), "labels": []} for p, v in real_view.items()}


def labels_from_page(sim_view: dict, real_view: dict, rho: float, rng: random.Random) -> dict:
    toks = {p: [w for ln in v["lines"] for w in ln["words"]] for p, v in sim_view.items()}
    nonempty = [p for p in toks if toks[p]]
    out = {}
    for p, v in sim_view.items():
        labs = []
        for lab in real_view[p]["labels"]:
            new = []
            for _ in lab:
                if toks[p] and rng.random() < rho:
                    new.append(rng.choice(toks[p]))
                else:
                    q = rng.choice([x for x in nonempty if x != p] or nonempty)
                    new.append(rng.choice(toks[q]))
            labs.append(new)
        out[p] = {**v, "labels": labs}
    return out


def labels_iso(sim_view: dict, real_view: dict, model: dict, rng: random.Random, o_shift: float = 0.0) -> dict:
    from src.voynich_novel_algos import simulate_g9_pseudoling
    lay = []
    for p, v in real_view.items():
        if v["labels"]:
            lay.append({"page": p, "lines": [
                {"words": ["x"] * len(lab), "is_para_start": False, "is_para_end": True, "break_after": [], "hand": v["hl"][0]}
                for lab in v["labels"]]})
    sim = {pg["page"]: [ln["words"] for ln in pg["lines"]] for pg in simulate_g9_pseudoling(lay, model, rng, reset_each_line=True)}
    out = {}
    for p, v in sim_view.items():
        labs = [list(x) for x in sim.get(p, [])]
        if o_shift > 0:
            for lab in labs:
                if rng.random() < o_shift and not lab[0].startswith("o"):
                    w = lab[0][1:] if lab[0].startswith("q") and len(lab[0]) > 1 else lab[0]
                    lab[0] = w if w.startswith("o") else "o" + w
        out[p] = {**v, "labels": labs}
    return out


# ------------------------------------------------------------------ POS herbal
def load_egerton_entries() -> list[tuple[str, list[str]]]:
    lines = (PERIOD_DIR / "latin_herbarium_egerton747.txt").read_text(encoding="utf-8", errors="replace").splitlines()
    entries: list[tuple[str, list[str]]] = []
    cur: list[str] | None = None
    for ln in lines:
        s = ln.strip()
        if re.match(r"^DE [A-Z]", s) and s.upper() == s:
            if cur:
                entries.append(cur)
            cur = []
            continue
        if cur is not None and s:
            cur.append(s)
    if cur:
        entries.append(cur)
    out = []
    for body_lines in entries:
        raw = WORD_RE.findall(" ".join(body_lines))
        k = 0
        while k < len(raw) and raw[k].isupper() and len(raw[k]) > 1:
            k += 1
        if k == 0 or len(raw) - k < 30:
            continue
        out.append((raw[0].lower(), [w.lower() for w in raw[k:]]))
    return out


def herbal_view(real_view: dict, entries: list, voy_types: list[str], rng: random.Random) -> tuple[dict, list[str]]:
    lat = Counter(w for _, b in entries for w in b)
    rank = [w for w, _ in lat.most_common()]
    code = {w: (voy_types[i] if i < len(voy_types) else f"x{i}") for i, w in enumerate(rank)}
    names = sorted({n for n, _ in entries})
    for n in names:
        if n not in code:
            code[n] = f"n{len(code)}"
    off = rng.randrange(len(entries))
    out = {}
    ei = 0
    for p, v in real_view.items():
        lines = []
        own = None
        if v["lines"]:
            name, body = entries[(off + ei) % len(entries)]
            ei += 1
            own = name
            n_tot = sum(len(ln["words"]) for ln in v["lines"])
            body = body[:n_tot]
            pos = 0
            for ln in v["lines"]:
                seg = body[pos: pos + len(ln["words"])]
                pos += len(ln["words"])
                if seg:
                    lines.append({**ln, "words": [code[w] for w in seg], "break_after": [b for b in ln["break_after"] if b < len(seg)]})
        labs = []
        for j, lab in enumerate(v["labels"]):
            new = []
            for t in range(len(lab)):
                n = own if (j == 0 and t == 0 and own) else rng.choice(names)
                new.append(code[n])
            labs.append(new)
        out[p] = {**v, "lines": lines, "labels": labs}
    top = [code[w] for w in rank[:TOPK_STOP]]
    return out, top


# ------------------------------------------------------------------ drivers
def label_type_set(view: dict) -> set[str]:
    return {w for v in view.values() for lab in v["labels"] for w in lab}


def currier_map(view: dict) -> dict[str, str]:
    return {p: v["hl"][1] or "?" for p, v in view.items()}


def run_all_tests(view: dict, stop: set[str], n1: int, n2: int, n3: int, seed: int, do_t3: bool = True) -> dict:
    res = {
        "T1": t1_coupling(view, stop, n1, seed),
        "T2": t2_context(view, label_type_set(view), stop, n2, seed + 1, currier_map(view)),
        "T2b": t2b_specificity(view, stop, n3, seed + 3),
    }
    if do_t3:
        res["T3"] = t3_all(view, n3, seed + 2)
    return res


def summarize_draws(draws: list[dict]) -> dict:
    def col(f):
        xs = [f(d) for d in draws]
        xs = [x for x in xs if x is not None]
        if not xs:
            return None
        return {"mean": round(float(np.mean(xs)), 5), "sd": round(float(np.std(xs)), 5), "min": round(float(min(xs)), 5),
                "max": round(float(max(xs)), 5), "n": len(xs)}
    out = {
        "T1_lift": col(lambda d: d["T1"].get("pooled", {}).get("lift")),
        "T1_p": col(lambda d: d["T1"].get("pooled", {}).get("p")),
        "T1_frac_p_lt_0.05": round(float(np.mean([d["T1"].get("pooled", {}).get("p", 1) < 0.05 for d in draws])), 3),
        "T2_D": col(lambda d: d["T2"].get("D")),
        "T2_p": col(lambda d: d["T2"].get("p")),
        "T2_frac_p_lt_0.05": round(float(np.mean([(d["T2"].get("p") or 1) < 0.05 for d in draws])), 3),
        "T2_n_label_types": col(lambda d: d["T2"].get("n_label_types")),
        "T2b_Q": col(lambda d: d["T2b"].get("Q")),
        "T2b_p": col(lambda d: d["T2b"].get("p")),
        "T2b_n_hits": col(lambda d: d["T2b"].get("n_hits")),
        "T2b_frac_p_lt_0.05": round(float(np.mean([(d["T2b"].get("p") or 1) < 0.05 for d in draws])), 3),
        "T1_p_list": [d["T1"].get("pooled", {}).get("p") for d in draws],
        "T2b_p_list": [d["T2b"].get("p") for d in draws],
    }
    if "T3" in draws[0]:
        for k in draws[0]["T3"]:
            if draws[0]["T3"][k].get("evaluable"):
                out[f"T3_{k}_delta"] = col(lambda d, k=k: d["T3"][k].get("delta"))
                out[f"T3_{k}_frac_p_lt_0.05"] = round(float(np.mean([d["T3"][k].get("p", 1) < 0.05 for d in draws])), 3)
    return out


def controls_for(name: str, c, zl_order, tsv_by_page, entries, seed: int) -> dict:
    t0 = time.perf_counter()
    par = page_parity(zl_order, c.page_order)
    even_v = build_real_view(c, par, 0)
    odd_v = build_real_view(c, par, 1)
    even_cnt = Counter(para_tokens(even_v))
    stop = {w for w, _ in even_cnt.most_common(TOPK_STOP)}
    voy_types = [w for w, _ in (even_cnt + Counter(para_tokens(odd_v))).most_common()]
    rng = random.Random(seed)
    print(f"[{name}] training G9 on Even ({len(view_layout(even_v))} pages, CPU) ...", flush=True)
    model = train_g9(view_layout(even_v), tsv_by_page, seed=seed)
    print(f"[{name}] G9 trained in {time.perf_counter() - t0:.1f}s", flush=True)
    neg_page: dict[float, list] = {r: [] for r in RHO_GRID}
    neg_iso, pos3 = [], []
    for d in range(N_DRAWS_NEG):
        sv = g9_sim_view(odd_v, model, rng)
        for r in RHO_GRID:
            neg_page[r].append(run_all_tests(labels_from_page(sv, odd_v, r, rng), stop, N_PERM_CTRL, N_PERM_CTRL, 2000,
                                             seed + 10 * d, do_t3=False))
        neg_iso.append(run_all_tests(labels_iso(sv, odd_v, model, rng), stop, N_PERM_CTRL, N_PERM_CTRL, 2000, seed + 10 * d + 5))
        pos3.append({"T3": t3_all(labels_iso(sv, odd_v, model, rng, o_shift=POS3_O_SHIFT), 2000, seed + 10 * d + 7)})
        print(f"  [{name}] neg draw {d + 1}/{N_DRAWS_NEG} t={time.perf_counter() - t0:.0f}s", flush=True)
    pos = []
    for d in range(N_DRAWS_POS):
        hv, top = herbal_view(odd_v, entries, voy_types, rng)
        pos.append(run_all_tests(hv, set(top), N_PERM_CTRL, N_PERM_CTRL, 2000, seed + 100 + d, do_t3=False))
    out = {
        "NEG_G9_PAGE": {str(r): summarize_draws(v) for r, v in neg_page.items()},
        "NEG_G9_ISO": summarize_draws(neg_iso),
        "POS3_G9_ISO_O_SHIFT": {k: v for k, v in summarize_draws([{**x, "T1": {}, "T2": {}, "T2b": {}} for x in pos3]).items() if k.startswith("T3")},
        "POS_HERBAL_EGERTON747": summarize_draws(pos),
        "runtime_sec": round(time.perf_counter() - t0, 1),
    }
    return out, odd_v, even_v, stop


def main() -> None:
    if os.environ.get("PYTHONHASHSEED") != "0":  # str-hash set order feeds G9 training: pin it, re-run self
        import subprocess
        env = {**os.environ, "PYTHONHASHSEED": "0"}
        sys.exit(subprocess.run([sys.executable, "-X", "utf8", str(Path(__file__).resolve()), *sys.argv[1:]], env=env).returncode)
    stage = sys.argv[sys.argv.index("--stage") + 1] if "--stage" in sys.argv else "full"
    t0 = time.perf_counter()
    zl = load_ivtff(ZL_PATH)
    it = load_ivtff(IT_PATH)
    tsv_by_page: dict[str, list[str]] = defaultdict(list)
    for r in load_tokens_tsv("standing_stem"):
        tsv_by_page[r["page"]].extend(pc for pc in r["layer"].split() if pc)
    entries = load_egerton_entries()
    print(f"[exp22] Egerton entries: {len(entries)}; stage={stage}", flush=True)
    results: dict = {"prereg": PREREG, "constants": {
        "SEED": SEED, "TOPK_STOP": TOPK_STOP, "T2_MIN_OCC": T2_MIN_OCC, "T2_VARIANT": T2_VARIANT,
        "MIN_PAGES_STRATUM_EVAL": MIN_PAGES_STRATUM_EVAL, "T3_REF_MIN": T3_REF_MIN, "ALPHA_FAMILY": ALPHA_FAMILY,
        "N_DRAWS_NEG": N_DRAWS_NEG, "N_DRAWS_POS": N_DRAWS_POS, "RHO_GRID": RHO_GRID, "POS3_O_SHIFT": POS3_O_SHIFT,
        "herbal_entries": len(entries)}}
    ctrl = {}
    views = {}
    for i, (name, c) in enumerate((("ZL", zl), ("IT", it))):
        ctrl[name], odd_v, even_v, stop = controls_for(name, c, zl.page_order, tsv_by_page, entries, SEED + 1000 * i)
        views[name] = (odd_v, even_v, stop)
    results["controls"] = ctrl
    if stage == "controls":
        out = Path(sys.argv[sys.argv.index("--out") + 1])  # scratch path; never inside the repo
        out.write_text(json.dumps(results, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        print(json.dumps(ctrl, indent=1, default=str))
        return

    # ---------------- real data (run once, after controls frozen) ----------------
    real = {}
    for i, name in enumerate(("ZL", "IT")):
        odd_v, even_v, stop = views[name]
        even_stop = stop  # Even top-50 for both splits (Even split is replication only)
        real[name] = {
            "Odd": run_all_tests(odd_v, stop, N_PERM_T1_REAL, N_PERM_T2_REAL, N_PERM_T3_REAL, SEED + 7 + i),
            "Even": run_all_tests(even_v, even_stop, N_PERM_T1_REAL, N_PERM_T2_REAL, N_PERM_T3_REAL, SEED + 17 + i),
        }
        # descriptive: all pages exact per stratum (as exp01, both transcriptions)
        allv = {**even_v, **odd_v}
        real[name]["All_descriptive_T1"] = t1_coupling(allv, stop, N_PERM_T1_REAL, SEED + 27 + i)
    results["real"] = real

    # ---------------- multiplicity + decisions ----------------
    pvals = []
    for name in ("ZL", "IT"):
        for split in ("Odd", "Even"):
            r = real[name][split]
            if "pooled" in r["T1"]:
                pvals.append((f"{name}_{split}_T1_pooled", r["T1"]["pooled"]["p"]))
            for k, s in r["T1"]["strata"].items():
                if s.get("evaluable"):
                    pvals.append((f"{name}_{split}_T1_{k}", s["p_mc"]))
            if r["T2"].get("p") is not None:
                pvals.append((f"{name}_{split}_T2", r["T2"]["p"]))
            if r["T2b"].get("p") is not None:
                pvals.append((f"{name}_{split}_T2b", r["T2b"]["p"]))
            for k, s in r["T3"].items():
                if s.get("evaluable"):
                    pvals.append((f"{name}_{split}_T3_{k}", s["p"]))
    K = len(pvals)
    alpha = ALPHA_FAMILY / K
    results["multiplicity"] = {"K": K, "expected_K": EXPECTED_K, "alpha_bonferroni": alpha,
                               "significant": [k for k, p in pvals if p < alpha], "all_p": dict(pvals)}

    dec = {}
    for name in ("ZL", "IT"):
        ro = real[name]["Odd"]
        lift = ro["T1"].get("pooled", {}).get("lift") or 0
        pg = ctrl[name]["NEG_G9_PAGE"]
        rho_star = min(RHO_GRID, key=lambda r: abs((pg[str(r)]["T1_lift"] or {}).get("mean", 0) - lift))
        neg_max_Q = max(pg[str(rho_star)]["T2b_Q"]["max"], ctrl[name]["NEG_G9_ISO"]["T2b_Q"]["max"])
        Q = ro["T2b"].get("Q")
        posd = ctrl[name]["POS_HERBAL_EGERTON747"]
        t3o = ro["T3"]["o_initial_vs_LS"]
        dec[name] = {
            "rho_star": rho_star,
            "T2b_Q": Q,
            "T2b_p": ro["T2b"].get("p"),
            "T2b_neg_max_Q": neg_max_Q,
            "primary_pass": bool(Q is not None and Q > 0 and ro["T2b"]["p"] < alpha and Q > neg_max_Q),
            "T1_pooled_lift": lift,
            "T1_pooled_p": ro["T1"].get("pooled", {}).get("p"),
            "T1_beats_NEG_ISO_max_lift": bool(lift > (ctrl[name]["NEG_G9_ISO"]["T1_lift"] or {}).get("max", 9e9)),
            "T1_pass": bool((ro["T1"].get("pooled", {}).get("p") or 1) < alpha),
            "POS_herbal_T2b_power_at_alpha": round(float(np.mean([(p or 1) < alpha for p in posd["T2b_p_list"]])), 3),
            "POS_herbal_T1_power_at_alpha": round(float(np.mean([(p or 1) < alpha for p in posd["T1_p_list"]])), 3),
            "T2_secondary_D": ro["T2"].get("D"),
            "T2_secondary_p": ro["T2"].get("p"),
            "T3_o_vs_LS_delta": t3o.get("delta"),
            "T3_o_vs_LS_p": t3o.get("p"),
            "T3_o_vs_LS_beats_NEG_ISO_max": bool((t3o.get("delta") or -9) > (ctrl[name]["NEG_G9_ISO"].get("T3_o_initial_vs_LS_delta") or {}).get("max", 9)),
            "T3_o_vs_LS_pass": bool((t3o.get("p") or 1) < alpha),
        }
    power_ok = all(dec[n]["POS_herbal_T2b_power_at_alpha"] >= 0.8 for n in dec)
    neg_fp = any(ctrl[n]["NEG_G9_ISO"]["T2b_frac_p_lt_0.05"] > 0.2
                 or ctrl[n]["NEG_G9_PAGE"][str(dec[n]["rho_star"])]["T2b_frac_p_lt_0.05"] > 0.2 for n in dec)
    if neg_fp:
        verdict = "INCONCLUSIVE"
    elif all(dec[n]["primary_pass"] and dec[n]["T1_pass"] for n in dec):
        verdict = "PASS"
    elif power_ok:
        verdict = "FAIL"
    else:
        verdict = "INCONCLUSIVE"
    results["decision"] = {"per_transcription": dec, "pos_power_ok": power_ok, "neg_false_positive": neg_fp, "verdict": verdict}
    results["runtime_sec"] = round(time.perf_counter() - t0, 1)
    OUT_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(results["decision"], indent=1, default=str))
    print(json.dumps(results["multiplicity"], indent=1, default=str))
    print(f"[exp22 DONE {results['runtime_sec']}s] -> {OUT_PATH}")


if __name__ == "__main__":
    main()
