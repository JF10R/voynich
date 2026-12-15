"""Experiment 19 (cycle 3): look-elsewhere audit of the exp13 f66r column <-> f57v.3 ring alignment.

exp13 reported cyclic LCS(f66r.16..49, f57v.3) = 18 vs 14.84 (z=+3.12, p=0.007). Its null
maximised over 9 forward rotations of shuffled rings while the observed value maximised over all
2m rotations x 2 directions (asymmetric). This script re-tests the claim with:
  part core      : exp13 reproduction, like-for-like nulls, Westfall-Young min-p over
                   F1 (exp13's own 8-ring family) and F2 (forking paths), ZL and IT.
  part controls  : planted-copy POSITIVE controls and Markov-1 NEGATIVE controls (fit on f66r,
                   Even folio 66; tested vs f57v, Odd folio 57).
  part empirical : the same procedure on every other column x ring pair in the manuscript.
Usage: python -X utf8 experiments/exp19_f66r_f57v_lookelsewhere_audit.py {core|controls|empirical}
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")

from src.voynich_lib import IT_PATH, ZL_PATH, load_ivtff  # noqa: E402

OUT_PATH = Path(__file__).resolve().parents[1] / "experiments/exp19_results.json"

# =============================================================================
# PRE-REGISTRATION (written before any statistic on real data was computed;
# the raw f66r/f57v token sequences had been viewed). DO NOT EDIT AFTER RUN.
# =============================================================================
PREREG = {
    "hypothesis": (
        "H1: the order of the f66r.16..49 single-sign margin column is aligned with ring f57v.3 "
        "beyond chance once every path exp13 effectively tried is corrected for."
    ),
    "primary_metric": (
        "Westfall-Young min-p adjusted p for f57v.3 within family F1 = exp13's own family: "
        "f66r.16..49 (34 literal tokens) vs each of the 8 f57v ring loci, statistic = cyclic LCS "
        "maximised over all rotations x both directions (observed AND null), null = random "
        "permutation of the f66r column (ring structures untouched), N_PERM=2000."
    ),
    "pass_threshold": (
        "PASS iff p_adj_F1(f57v.3) < 0.05 on BOTH ZL and IT, AND that p is below the 5th "
        "percentile of the NEG-control p_adj_F1 distribution on each transcription. Controls must "
        "be valid: POS power (q=0.5 plant) >= 0.80 and NEG FPR at 0.05 <= 0.125, both "
        "transcriptions; else INCONCLUSIVE."
    ),
    "secondary_descriptive": [
        "exp13-procedure reproduction (asymmetric null) and like-for-like single-test nulls",
        "F2 forking family (720 variants) adjusted p",
        "empirical null: fraction of other column x ring pairs reaching exp13-style p <= 0.007",
    ],
    "nomatch_rule": "IT '?' tokens never match anything (neither each other)",
}
ALPHA = 0.05
N_PERM = 2000
N_PERM_CTRL = 500
N_POS = 20
POS_Q = (0.3, 0.5, 0.7)
POS_REQ_Q = 0.5
POS_REQ_POWER = 0.80
N_NEG = 40
NEG_MAX_FPR = 0.125
N_SHUF_EXP13 = 1000
N_PERM_EMP = 500
SEED = 20261219
# =============================================================================

GLYPH_RE2 = re.compile(r"@\d+;|c[ktpf]h|ch|sh|i+|.")
RARE_RE = re.compile(r"^(@\d+;).+$")
NOMATCH_COL = -1
NOMATCH_RING = -2


# ----------------------------------------------------------------------------- data
def f66r_column(corp) -> list[str]:
    return [t.word for loc in corp.loci if loc.page == "f66r" and 16 <= loc.line_no <= 49 for t in loc.tokens if t.word]


def f57v_rings(corp) -> dict[str, list[str]]:
    return {
        f"f57v.{loc.line_no}_{loc.tag}": [t.word for t in loc.tokens if t.word]
        for loc in corp.loci
        if loc.page == "f57v" and loc.is_ring
    }


def norm_tok(tok: str, mode: str) -> str:
    if tok == "?" or "?" in tok:
        return "?"
    if mode == "literal":
        return tok
    t = RARE_RE.sub(r"\1", tok)
    if mode == "rarebase":
        return t
    # loose: upstream sensitivity merges f/p, I/c/e
    return {"p": "f", "I": "c", "e": "c"}.get(t, t)


def encode(col: list[str], rings: dict[str, list[str]], mode: str):
    """Return int arrays; '?' -> never-match codes."""
    vocab: dict[str, int] = {}

    def code(t: str, nm: int) -> int:
        t = norm_tok(t, mode)
        if t == "?":
            return nm
        return vocab.setdefault(t, len(vocab))

    c = np.array([code(t, NOMATCH_COL) for t in col], dtype=np.int64)
    r = {k: np.array([code(t, NOMATCH_RING) for t in v], dtype=np.int64) for k, v in rings.items()}
    return c, r, len(vocab)


# ----------------------------------------------------------------------------- scores
def _mask_tables(rings: np.ndarray, n_sym: int, rots: np.ndarray | None = None, both_dirs: bool = True) -> np.ndarray:
    """rings (B,m) -> bit masks per alignment row (B*A, n_sym+1, K), A = dirs x rots; last sym = no-match."""
    B, m = rings.shape
    K = (m + 63) // 64
    rots = np.arange(m) if rots is None else rots
    bases = [rings, rings[:, ::-1]] if both_dirs else [rings]
    idx = (rots[:, None] + np.arange(m)[None, :]) % m  # (A1, m)
    R = np.concatenate([b[:, idx] for b in bases], axis=1).reshape(-1, m)  # (B*A, m)
    pad = np.zeros((R.shape[0], n_sym + 1, K * 64), dtype=bool)
    pad[:, :, :m] = R[:, None, :] == np.arange(n_sym + 1)[None, :, None]
    return np.packbits(pad, axis=-1, bitorder="little").view("<u8")


def _mask_table(ring: np.ndarray, n_sym: int) -> tuple[np.ndarray, int]:
    """Bit masks for every alignment (dir*m + rot): shape (2m, n_sym+1, K)."""
    tab = _mask_tables(np.asarray(ring)[None, :], n_sym)
    return tab, tab.shape[2]


def lcs_lanes(tab: np.ndarray, m: int, lane_align: np.ndarray, lane_cols: np.ndarray, n_sym: int) -> np.ndarray:
    """Bit-parallel LCS (Crochemore et al. 2001) for each lane = (alignment, column)."""
    L, n = lane_cols.shape
    K = tab.shape[2]
    full = np.zeros(K, dtype=np.uint64)
    for j in range(m):
        full[j // 64] |= np.uint64(1) << np.uint64(j % 64)
    V = np.broadcast_to(full, (L, K)).copy()
    cols = np.where(lane_cols < 0, n_sym, lane_cols)
    for i in range(n):
        M = tab[lane_align, cols[:, i]]
        U = V & M
        S = np.empty_like(V)
        carry = np.zeros(L, dtype=np.uint64)
        for k in range(K):
            s1 = V[:, k] + U[:, k]
            c1 = s1 < V[:, k]
            s2 = s1 + carry
            c2 = s2 < s1
            S[:, k] = s2
            carry = (c1 | c2).astype(np.uint64)
        V = (S | (V & ~M)) & full
    return m - np.bitwise_count(V).sum(axis=1).astype(np.int64)


def lcs_dir_max(cols: np.ndarray, ring: np.ndarray, n_sym: int, chunk: int = 600) -> np.ndarray:
    """cols (P,n) -> (P,2) cyclic LCS max over rotations, [fwd, rev]."""
    m = len(ring)
    tab, _ = _mask_table(ring, n_sym)
    P = cols.shape[0]
    out = np.zeros((P, 2), dtype=np.int64)
    for s in range(0, P, chunk):
        cc = cols[s : s + chunk]
        p = cc.shape[0]
        lane_align = np.tile(np.arange(2 * m), p)
        lane_cols = np.repeat(cc, 2 * m, axis=0)
        v = lcs_lanes(tab, m, lane_align, lane_cols, n_sym).reshape(p, 2, m)
        out[s : s + p] = v.max(axis=2)
    return out


def match_tensor(cols: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (cols[:, :, None] == b[None, None, :])


def other_scores(cols: np.ndarray, ring: np.ndarray) -> dict[str, np.ndarray]:
    """Gapless cyclic scores -> each (P,2) [fwd, rev]: substr, diag, pair."""
    m = len(ring)
    P, n = cols.shape
    res = {"substr": np.zeros((P, 2), np.int64), "diag": np.zeros((P, 2), np.int64), "pair": np.zeros((P, 2), np.int64)}
    ii = np.arange(n)
    rr = np.arange(m)
    idx_diag = (rr[:, None] + ii[None, :]) % m
    idx_pair = (rr[:, None] + ii[None, :] // 2) % m
    for d, b in enumerate((ring, ring[::-1])):
        E = match_tensor(cols, b).astype(np.int64)  # (P,n,m)
        Lr = np.zeros((P, m), np.int64)
        best = np.zeros(P, np.int64)
        for i in range(n):
            Lr = (np.roll(Lr, 1, axis=1) + 1) * E[:, i, :]
            best = np.maximum(best, Lr.max(axis=1))
        res["substr"][:, d] = np.minimum(best, min(n, m))
        res["diag"][:, d] = E[:, ii[None, :], idx_diag].sum(axis=2).max(axis=1)
        res["pair"][:, d] = E[:, ii[None, :], idx_pair].sum(axis=2).max(axis=1)
    return res


def ref_lcs(a, b) -> int:
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = dp[i - 1][j - 1] + 1 if (a[i - 1] == b[j - 1] and a[i - 1] >= 0) else max(dp[i - 1][j], dp[i][j - 1])
    return dp[n][m]


def self_test(rng: np.random.Generator) -> dict:
    """Validate bit-parallel cyclic LCS against reference DP (incl. K=2 words and no-match codes)."""
    n_ok = 0
    for trial in range(12):
        m = int(rng.integers(5, 140))
        n = int(rng.integers(3, 40))
        ring = rng.integers(-2, 6, size=m)
        ring[ring == -1] = 0
        cols = rng.integers(-1, 6, size=(3, n))
        got = lcs_dir_max(cols, ring, 6)
        for p in range(3):
            for d, base in enumerate((ring, ring[::-1])):
                ref = max(ref_lcs(list(cols[p]), list(np.roll(base, -r))) for r in range(m))
                assert got[p, d] == ref, (trial, p, d, got[p, d], ref)
                n_ok += 1
    return {"lcs_selftest_cases_ok": n_ok}


# ----------------------------------------------------------------------------- inference
def perm_pvals(T: np.ndarray) -> np.ndarray:
    """T (N+1, V), row 0 observed -> per-row per-test upper-tail permutation p, (N+1, V)."""
    N1 = T.shape[0]
    P = np.empty(T.shape, dtype=np.float64)
    for v in range(T.shape[1]):
        srt = np.sort(T[:, v])
        P[:, v] = (N1 - np.searchsorted(srt, T[:, v], side="left")) / N1
    return P


def westfall_young(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (raw p of observed row, min-p adjusted p of observed row) per test."""
    P = perm_pvals(T)
    minp = P.min(axis=1)
    raw = P[0]
    adj = np.array([(minp <= raw[v]).mean() for v in range(T.shape[1])])
    return raw, adj


def permuted_cols(col: np.ndarray, n_perm: int, rng: np.random.Generator) -> np.ndarray:
    out = np.empty((n_perm + 1, len(col)), dtype=np.int64)
    out[0] = col
    for k in range(1, n_perm + 1):
        out[k] = rng.permutation(col)
    return out


def family_f1(col_tokens: list[str], rings: dict[str, list[str]], n_perm: int, rng) -> dict:
    """F1: exp13's family. LCS max over all rotations x both dirs, literal tokens, 8 rings."""
    c, r, S = encode(col_tokens, rings, "literal")
    cols = permuted_cols(c, n_perm, rng)
    names = list(r)
    T = np.stack([lcs_dir_max(cols, r[k], S).max(axis=1) for k in names], axis=1)
    raw, adj = westfall_young(T)
    return {
        "tests": names,
        "obs": {k: int(T[0, i]) for i, k in enumerate(names)},
        "null_mean": {k: round(float(T[1:, i].mean()), 3) for i, k in enumerate(names)},
        "raw_p": {k: round(float(raw[i]), 5) for i, k in enumerate(names)},
        "adj_p": {k: round(float(adj[i]), 5) for i, k in enumerate(names)},
    }


F2_RINGS = ("f57v.2_@Cc", "f57v.3_+Cc", "f57v.4_+Cc", "f57v.5_+Cc")
F2_RANGES = {
    "full": slice(0, 34),
    "half1": slice(0, 17),
    "half2": slice(17, 34),
    "pairs_first": slice(0, 34, 2),
    "pairs_second": slice(1, 34, 2),
}
F2_NORMS = ("literal", "rarebase", "loose")
F2_SCORES = ("lcs", "substr", "diag", "pair")
F2_DIRS = ("both", "fwd", "rev")


def family_f2(col_tokens: list[str], rings: dict[str, list[str]], n_perm: int, rng) -> dict:
    perm_idx = np.stack([np.arange(34)] + [rng.permutation(34) for _ in range(n_perm)])
    names: list[str] = []
    cols_T: list[np.ndarray] = []
    for norm in F2_NORMS:
        c, r, S = encode(col_tokens, {k: rings[k] for k in F2_RINGS}, norm)
        allc = c[perm_idx]
        for rng_name, sl in F2_RANGES.items():
            cc = np.ascontiguousarray(allc[:, sl])
            for rk in F2_RINGS:
                sc = {"lcs": lcs_dir_max(cc, r[rk], S)}
                sc.update(other_scores(cc, r[rk]))
                for sname in F2_SCORES:
                    for dname in F2_DIRS:
                        v = sc[sname].max(axis=1) if dname == "both" else sc[sname][:, 0 if dname == "fwd" else 1]
                        names.append(f"{norm}|{rng_name}|{rk}|{sname}|{dname}")
                        cols_T.append(v)
    T = np.stack(cols_T, axis=1)
    raw, adj = westfall_young(T)
    tgt = "literal|full|f57v.3_+Cc|lcs|both"
    ti = names.index(tgt)
    best = int(np.argmin(raw))
    return {
        "n_variants": len(names),
        "target_variant": tgt,
        "target_obs": int(T[0, ti]),
        "target_raw_p": round(float(raw[ti]), 5),
        "target_adj_p": round(float(adj[ti]), 5),
        "best_variant": names[best],
        "best_obs": int(T[0, best]),
        "best_raw_p": round(float(raw[best]), 5),
        "best_adj_p": round(float(adj[best]), 5),
        "n_raw_p_le_0.05": int((raw <= 0.05).sum()),
        "n_raw_p_le_0.01": int((raw <= 0.01).sum()),
        "min_adj_p": round(float(adj.min()), 5),
        "top10_raw": [[names[i], int(T[0, i]), round(float(raw[i]), 5), round(float(adj[i]), 5)] for i in np.argsort(raw)[:10]],
    }


# ----------------------------------------------------------------------------- exp13 reproduction
def exp13_style(col: list[str], ring: list[str], n_shuf: int, rng, mode: str = "asym") -> dict:
    """Ring-shuffle null. mode asym = exp13 (null: fwd rotations step m//8); sym = all 2m alignments;
    period = permute 17 stations consistently across the 4 quarters (first 68 tokens), all alignments."""
    c, r, S = encode(col, {"r": ring}, "literal")
    ring_ids = r["r"]
    m = len(ring_ids)
    obs = int(lcs_dir_max(c[None, :], ring_ids, S).max())
    shuf = np.empty((n_shuf, m), dtype=np.int64)
    for k in range(n_shuf):
        if mode == "period":
            pi = rng.permutation(17)
            rs = ring_ids.copy()
            for q in range(4):
                rs[q * 17 : (q + 1) * 17] = ring_ids[q * 17 : (q + 1) * 17][pi]
            shuf[k] = rs
        else:
            shuf[k] = rng.permutation(ring_ids)
    if mode == "asym":
        rots, both = np.arange(0, m, max(1, m // 8)), False
    else:
        rots, both = np.arange(m), True
    A = len(rots) * (2 if both else 1)
    chunk = max(1, int(3e7 // (A * (S + 1) * ((m + 63) // 64) * 64)))
    stats = []
    for s in range(0, n_shuf, chunk):
        tab = _mask_tables(shuf[s : s + chunk], S, rots, both)
        L = tab.shape[0]
        v = lcs_lanes(tab, m, np.arange(L), np.repeat(c[None, :], L, axis=0), S)
        stats.extend(v.reshape(-1, A).max(axis=1).tolist())
    st = np.array(stats)
    sd = max(1e-4, float(st.std(ddof=1)))
    return {
        "mode": mode,
        "obs_lcs": obs,
        "null_mean": round(float(st.mean()), 3),
        "null_sd": round(sd, 3),
        "z": round((obs - float(st.mean())) / sd, 3),
        "p_emp": round(float((st >= obs).mean()), 5),
        "p_emp_plus1": round(float(((st >= obs).sum() + 1) / (len(st) + 1)), 5),
    }


# ----------------------------------------------------------------------------- parts
def load_out() -> dict:
    if OUT_PATH.exists():
        return json.loads(OUT_PATH.read_text(encoding="utf-8"))
    return {}


def save_out(out: dict) -> None:
    out["prereg"] = PREREG
    if all(k in out for k in ("core", "empirical")):
        nc = {
            "F1_tests": sum(len(out["core"][t]["F1"]["tests"]) for t in ("ZL", "IT")),
            "F2_variants": sum(out["core"][t]["F2"]["n_variants"] for t in ("ZL", "IT")),
            "single_test_nulls": sum(len(out["core"][t]["single_test"]) for t in ("ZL", "IT")),
            "empirical_pairs_incl_target": sum(len(out["empirical"][t]["rows_compact"]) for t in ("ZL", "IT")),
        }
        nc["total_real_data"] = sum(nc.values())
        nc["control_family_evals_not_counted"] = (len(POS_Q) * N_POS + N_NEG) * 2 + 20
        out["n_comparisons"] = nc
    out["constants"] = {
        "ALPHA": ALPHA, "N_PERM": N_PERM, "N_PERM_CTRL": N_PERM_CTRL, "N_POS": N_POS, "POS_Q": POS_Q,
        "POS_REQ_POWER": POS_REQ_POWER, "N_NEG": N_NEG, "NEG_MAX_FPR": NEG_MAX_FPR,
        "N_SHUF_EXP13": N_SHUF_EXP13, "N_PERM_EMP": N_PERM_EMP, "SEED": SEED,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")


def corpora():
    return {"ZL": load_ivtff(ZL_PATH), "IT": load_ivtff(IT_PATH)}


def part_core() -> dict:
    rng = np.random.default_rng(SEED)
    res: dict = {"selftest": self_test(rng)}
    for tname, corp in corpora().items():
        t0 = time.perf_counter()
        col = f66r_column(corp)
        rings = f57v_rings(corp)
        assert len(col) == 34, len(col)
        r_t: dict = {"col": col, "ring_f57v3": rings["f57v.3_+Cc"]}
        if tname == "ZL":  # exp13 observed values must reproduce exactly
            c, r, S = encode(col, rings, "literal")
            obs = {k: int(lcs_dir_max(c[None, :], v, S).max()) for k, v in r.items()}
            for k, want in {"f57v.2_@Cc": 12, "f57v.3_+Cc": 18, "f57v.4_+Cc": 7, "f57v.5_+Cc": 12}.items():
                assert obs[k] == want, (k, obs[k], want)
            r_t["exp13_obs_reproduced"] = obs
        ring3 = rings["f57v.3_+Cc"]
        r_t["single_test"] = {
            m: exp13_style(col, ring3, N_SHUF_EXP13, np.random.default_rng(SEED + i), m)
            for i, m in enumerate(("asym", "sym", "period"))
        }
        # column-permutation single test = F1 raw p for f57v.3
        r_t["F1"] = family_f1(col, rings, N_PERM, np.random.default_rng(SEED + 10))
        r_t["F2"] = family_f2(col, rings, N_PERM, np.random.default_rng(SEED + 20))
        r_t["elapsed_sec"] = round(time.perf_counter() - t0, 1)
        print(f"[core {tname}] single={r_t['single_test']} F1={r_t['F1']['adj_p']} "
              f"F2 tgt_adj={r_t['F2']['target_adj_p']} best={r_t['F2']['best_variant']} "
              f"{r_t['F2']['best_raw_p']}/{r_t['F2']['best_adj_p']} ({r_t['elapsed_sec']}s)", flush=True)
        res[tname] = r_t
    return res


def plant_column(ring: list[str], col: list[str], q: float, rng) -> list[str]:
    """Copy a traversal (random start/dir, steps 1-2) of the ring with prob q, else a column token."""
    m = len(ring)
    base = ring if rng.random() < 0.5 else ring[::-1]
    pos = int(rng.integers(m))
    out = []
    for _ in range(len(col)):
        out.append(base[pos % m] if rng.random() < q else col[int(rng.integers(len(col)))])
        pos += int(rng.integers(1, 3))
    return out


def markov1_column(col: list[str], n: int, rng) -> list[str]:
    """Zero-plaintext Markov-1 column fit on the f66r column itself (Even folio 66), add-0.1."""
    sy = sorted(set(col))
    ix = {s: i for i, s in enumerate(sy)}
    A = np.full((len(sy), len(sy)), 0.1)
    for a, b in zip(col, col[1:]):
        A[ix[a], ix[b]] += 1
    A /= A.sum(axis=1, keepdims=True)
    pi = np.array([col.count(s) for s in sy], float)
    pi /= pi.sum()
    s = int(rng.choice(len(sy), p=pi))
    out = [sy[s]]
    for _ in range(n - 1):
        s = int(rng.choice(len(sy), p=A[s]))
        out.append(sy[s])
    return out


def part_controls() -> dict:
    res: dict = {}
    for tname, corp in corpora().items():
        t0 = time.perf_counter()
        rng = np.random.default_rng(SEED + 100 + (0 if tname == "ZL" else 1))
        col = f66r_column(corp)
        rings = f57v_rings(corp)
        ring3 = rings["f57v.3_+Cc"]
        pos: dict = {}
        for q in POS_Q:
            ps = []
            for _ in range(N_POS):
                pc = plant_column(ring3, col, q, rng)
                ps.append(family_f1(pc, rings, N_PERM_CTRL, rng)["adj_p"]["f57v.3_+Cc"])
            pos[str(q)] = {"adj_p": ps, "power": round(float(np.mean(np.array(ps) < ALPHA)), 3)}
        negs = []
        neg_f2 = []
        for k in range(N_NEG):
            nc = markov1_column(col, len(col), rng)
            negs.append(family_f1(nc, rings, N_PERM_CTRL, rng)["adj_p"]["f57v.3_+Cc"])
            if k < 10:
                neg_f2.append(family_f2(nc, rings, 300, rng)["min_adj_p"])
        negs_a = np.array(negs)
        res[tname] = {
            "pos": pos,
            "neg_markov1": {
                "adj_p": negs,
                "fpr_at_alpha": round(float((negs_a < ALPHA).mean()), 3),
                "p05_quantile": round(float(np.quantile(negs_a, 0.05)), 5),
                "median": round(float(np.median(negs_a)), 5),
            },
            "neg_markov1_F2_min_adj_p_10draws": neg_f2,
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }
        print(f"[controls {tname}] power={ {q: pos[q]['power'] for q in pos} } "
              f"negFPR={res[tname]['neg_markov1']['fpr_at_alpha']} ({res[tname]['elapsed_sec']}s)", flush=True)
    return res


def glyphize(words: list[str]) -> list[str]:
    return [g for w in words for g in GLYPH_RE2.findall(w)]


def folio_num(page: str) -> int:
    """Folio number; fRos (Rosettes foldout, f85-86) -> 85 (odd) by convention."""
    mm = re.match(r"f(\d+)", page)
    return int(mm.group(1)) if mm else 85


def part_empirical() -> dict:
    res: dict = {}
    for tname, corp in corpora().items():
        t0 = time.perf_counter()
        rng = np.random.default_rng(SEED + 200 + (0 if tname == "ZL" else 1))
        # columns: f66r.16..49 literal + first glyph of every other >=17 run of 1-token non-para loci
        cols: dict[str, list[str]] = {"f66r.16-49": f66r_column(corp)}
        by_page: dict[str, list] = {}
        for loc in corp.loci:
            by_page.setdefault(loc.page, []).append(loc)
        for pg, ls in by_page.items():
            if pg == "f66r":
                continue
            run: list = []
            for loc in ls + [None]:
                if loc is not None and len(loc.tokens) == 1 and not loc.is_para:
                    run.append(loc)
                else:
                    if len(run) >= 17:
                        cols[f"{pg}.{run[0].line_no}-{run[-1].line_no}"] = [GLYPH_RE2.findall(x.tokens[0].word)[0] for x in run]
                    run = []
        rings: dict[str, list[str]] = {}
        for loc in corp.loci:
            if loc.is_ring:
                g = glyphize([t.word for t in loc.tokens if t.word])
                if len(g) >= 17:
                    rings[f"{loc.page}.{loc.line_no}"] = g
        rows = []
        for cn, cv in cols.items():
            for rn, rv in rings.items():
                if cn.split(".")[0] == rn.split(".")[0]:
                    continue
                if len(rv) > 400:
                    continue
                e13 = exp13_style(cv, rv, N_SHUF_EXP13, rng, "asym")
                c, r, S = encode(cv, {"r": rv}, "literal")
                T = lcs_dir_max(permuted_cols(c, N_PERM_EMP, rng), r["r"], S).max(axis=1)
                p_fair = float((T[1:] >= T[0]).sum() + 1) / (N_PERM_EMP + 1)
                rows.append({
                    "col": cn, "ring": rn, "len_ring": len(rv), "obs": e13["obs_lcs"],
                    "exp13_z": e13["z"], "exp13_p": e13["p_emp"], "fair_p": round(p_fair, 5),
                    "ring_folio_even": folio_num(rn) % 2 == 0,
                })
        is_tgt = [(rw["col"] == "f66r.16-49" and rw["ring"] == "f57v.3") for rw in rows]
        null = [rw for rw, t in zip(rows, is_tgt) if not t and not (rw["col"] == "f66r.16-49" and rw["ring"].startswith("f57v."))]
        tgt = [rw for rw, t in zip(rows, is_tgt) if t]

        def summ(rs: list[dict]) -> dict:
            e = np.array([x["exp13_p"] for x in rs]); f = np.array([x["fair_p"] for x in rs])
            z = np.array([x["exp13_z"] for x in rs])
            return {
                "n_pairs": len(rs),
                "frac_exp13_p_le_0.007": round(float((e <= 0.007).mean()), 4),
                "frac_exp13_p_le_0.05": round(float((e <= 0.05).mean()), 4),
                "frac_fair_p_le_0.007": round(float((f <= 0.007).mean()), 4),
                "frac_fair_p_le_0.05": round(float((f <= 0.05).mean()), 4),
                "exp13_z_q99": round(float(np.quantile(z, 0.99)), 3),
                "frac_exp13_z_ge_3.12": round(float((z >= 3.12).mean()), 4),
            }
        ev = [x for x in null if x["ring_folio_even"]]
        od = [x for x in null if not x["ring_folio_even"]]
        z_thr_even = float(np.quantile([x["exp13_z"] for x in ev], 0.993)) if ev else None
        res[tname] = {
            "columns": {k: len(v) for k, v in cols.items()},
            "n_rings": len(rings),
            "null_all": summ(null),
            "null_even_ring_folios": summ(ev),
            "null_odd_ring_folios": summ(od),
            "even_calibrated_z_thr_0.993": round(z_thr_even, 3) if z_thr_even is not None else None,
            "odd_frac_exceeding_even_thr": round(float(np.mean([x["exp13_z"] >= z_thr_even for x in od])), 4) if od else None,
            "target_glyphized": tgt,
            "target_rank_by_exp13_p": int(sum(1 for x in null if x["exp13_p"] <= tgt[0]["exp13_p"])) if tgt else None,
            "target_rank_by_fair_p": int(sum(1 for x in null if x["fair_p"] <= tgt[0]["fair_p"])) if tgt else None,
            "top10_null_by_exp13_p": sorted(null, key=lambda x: (x["exp13_p"], -x["exp13_z"]))[:10],
            # added after first empirical run (advisor): sub-family split by column, computed after the loop
            "null_f66r_col_vs_nonf57v_rings": summ([x for x in null if x["col"] == "f66r.16-49"]),
            "null_label_run_cols": summ([x for x in null if x["col"] != "f66r.16-49"]),
            "target_rank_in_f66r_subfamily_by_exp13_p": int(sum(1 for x in null if x["col"] == "f66r.16-49" and x["exp13_p"] <= tgt[0]["exp13_p"])) if tgt else None,
            "target_rank_in_f66r_subfamily_by_fair_p": int(sum(1 for x in null if x["col"] == "f66r.16-49" and x["fair_p"] <= tgt[0]["fair_p"])) if tgt else None,
            "f66r_subfamily_fair_p_quantiles": [round(float(q), 4) for q in np.quantile([x["fair_p"] for x in null if x["col"] == "f66r.16-49"], [0.01, 0.05, 0.1, 0.5])],
            "rows_compact": [[x["col"], x["ring"], x["obs"], x["exp13_p"], x["fair_p"]] for x in rows],
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }
        print(f"[empirical {tname}] {res[tname]['null_all']} tgt={tgt} ({res[tname]['elapsed_sec']}s)", flush=True)
    return res


def verdict(out: dict) -> dict:
    v: dict = {}
    ok_ctrl = True
    real_pass = True
    for t in ("ZL", "IT"):
        p = out["core"][t]["F1"]["adj_p"]["f57v.3_+Cc"]
        ctl = out["controls"][t]
        pw = ctl["pos"][str(POS_REQ_Q)]["power"]
        fpr = ctl["neg_markov1"]["fpr_at_alpha"]
        q05 = ctl["neg_markov1"]["p05_quantile"]
        ok_ctrl &= (pw >= POS_REQ_POWER) and (fpr <= NEG_MAX_FPR)
        real_pass &= (p < ALPHA) and (p < q05)
        v[t] = {"p_adj_F1": p, "pos_power_q0.5": pw, "neg_fpr": fpr, "neg_p05": q05}
    v["controls_valid"] = bool(ok_ctrl)
    v["primary_pass"] = bool(real_pass and ok_ctrl)
    v["verdict"] = "INCONCLUSIVE" if not ok_ctrl else ("PASS" if real_pass else "FAIL")
    return v


def main() -> None:
    part = sys.argv[1] if len(sys.argv) > 1 else "core"
    out = load_out()
    t0 = time.perf_counter()
    if part == "core":
        out["core"] = part_core()
    elif part == "controls":
        out["controls"] = part_controls()
    elif part == "empirical":
        out["empirical"] = part_empirical()
    if all(k in out for k in ("core", "controls")):
        out["verdict"] = verdict(out)
        print(f"[exp19] verdict={out['verdict']}")
    save_out(out)
    print(f"[exp19] part={part} saved {OUT_PATH} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
