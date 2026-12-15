"""Experiment 09 (Wave 6): Internal Pharma-Herbal Rosetta, Zodiac Ring Mechanics & Out-of-Sample Botanical Cribs.

Executes all 3 illustrated anchor probes on BOTH ZL3b-n and IT2a-n with 2,000 permutations:
  9A. Pharma-to-Herbal Rosetta (103 labeled crops in data/plants/pairs.tsv)
  9B. Zodiac Clockwise Ring Mechanics & Astrological/Star Cribs (299 @Lz/&Lz labels, data/names/*.tsv)
  9C. Out-of-Sample Botanical Crib SA Solver (45 high/medium entries in data/plants/identifications.tsv)
      calibrated by a Planted Botanical Positive Control (Even -> Odd, 2,000 permutations).
"""

from __future__ import annotations

import csv
import json
import math
import random
import statistics
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")

from src.voynich_lib import (
    IT_PATH,
    ZL_PATH,
    Corpus,
    fast_edit_le2,
    is_clean_eva,
    load_ivtff,
    peel_skeleton,
)

OUT_PATH = (Path(__file__).resolve().parents[1] / "experiments/exp09_results.json")
PLANTS_DIR = (Path(__file__).resolve().parents[1] / "external/lets_crack_voynich/data/plants")
NAMES_DIR = (Path(__file__).resolve().parents[1] / "external/lets_crack_voynich/data/names")

# Broad 7-class medieval consonantal reduction (0..6, 7=vowel/ignore)
CONS_CLASS_MAP: dict[str, int] = {}
for _cls, _chars in enumerate(["pbfvw", "td", "kgqc", "szx", "l", "r", "mn"]):
    for _ch in _chars:
        CONS_CLASS_MAP[_ch] = _cls

VOYNICH_GLYPHS = ["k", "t", "p", "f", "B", "S", "d", "l", "r", "m", "n", "s", "q", "o", "a", "e", "y", "I"]

ZODIAC_SIGNS: dict[str, str] = {
    "f70v2": "sign:pisces",
    "f70v1": "sign:aries",
    "f71r": "sign:aries",
    "f71v": "sign:taurus",
    "f72r1": "sign:taurus",
    "f72r2": "sign:gemini",
    "f72r3": "sign:cancer",
    "f72v3": "sign:leo",
    "f72v2": "sign:virgo",
    "f72v1": "sign:libra",
    "f73r": "sign:scorpio",
    "f73v": "sign:sagittarius",
}


def to_7class_skel(word: str) -> tuple[int, ...]:
    nfd = unicodedata.normalize("NFD", word.lower())
    base = "".join(c for c in nfd if unicodedata.category(c) != "Mn" and c.isalpha())
    out = []
    for c in base:
        if c in CONS_CLASS_MAP:
            cls = CONS_CLASS_MAP[c]
            if not out or out[-1] != cls:  # collapse geminates
                out.append(cls)
    return tuple(out)


def norm_edit_sim(a: str, b: str) -> float:
    if a == b:
        return 1.0
    la, lb = len(a), len(b)
    if not la or not lb:
        return 0.0
    dp = list(range(lb + 1))
    for i in range(1, la + 1):
        curr = [i] + [0] * lb
        ca = a[i - 1]
        for j in range(1, lb + 1):
            curr[j] = min(dp[j] + 1, curr[j - 1] + 1, dp[j - 1] + (0 if ca == b[j - 1] else 1))
        dp = curr
    return 1.0 - (dp[lb] / max(la, lb))


def build_herbal_folio_tables(corpus: Corpus) -> dict[str, dict]:
    """Build per-folio peeled token multisets and TF-IDF weights for all Herbal ($I=H) folios."""
    folio_words: dict[str, list[str]] = defaultdict(list)
    folio_cs_es: dict[str, Counter[str]] = defaultdict(Counter)
    folio_cs: dict[str, Counter[str]] = defaultdict(Counter)
    folio_p0: dict[str, list[str]] = defaultdict(list)
    folio_lang: dict[str, str] = {}

    for loc in corpus.loci:
        meta = corpus.pages_meta.get(loc.page, {})
        if meta.get("I") != "H" or not loc.is_para:
            continue
        folio_lang[loc.page] = meta.get("L", "A")
        toks = [t.word for t in loc.tokens if is_clean_eva(t.word)]
        if loc.is_para_start and toks:
            folio_p0[loc.page].extend(toks[:2])
        for i, w in enumerate(toks):
            sk = peel_skeleton(w, is_line_first=(i == 0), is_line_last=(i == len(toks) - 1))
            cs = sk["core_skel"] or "-"
            es = sk["end_skel"] or "-"
            folio_words[loc.page].append(w)
            folio_cs_es[loc.page][f"{cs}|{es}"] += 1
            folio_cs[loc.page][cs] += 1

    n_folios = max(1, len(folio_words))
    df_cs_es = Counter(k for cnt in folio_cs_es.values() for k in cnt)
    df_cs = Counter(k for cnt in folio_cs.values() for k in cnt)

    idf_cs_es = {k: math.log((n_folios + 1) / (df + 0.5)) for k, df in df_cs_es.items()}
    idf_cs = {k: math.log((n_folios + 1) / (df + 0.5)) for k, df in df_cs.items()}
    return {
        "folio_words": dict(folio_words),
        "folio_cs_es": dict(folio_cs_es),
        "folio_cs": dict(folio_cs),
        "folio_p0": dict(folio_p0),
        "folio_lang": folio_lang,
        "idf_cs_es": idf_cs_es,
        "idf_cs": idf_cs,
    }


def run_test_9a(corpus: Corpus, label_name: str, rng: random.Random) -> dict:
    """9A: Internal Pharma-to-Herbal Rosetta (pairs.tsv)."""
    herbal = build_herbal_folio_tables(corpus)
    rows = []
    with (PLANTS_DIR / "pairs.tsv").open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            w = r["label_word"].strip()
            if not w or not is_clean_eva(w):
                continue
            if r["herbal_top1"] not in herbal["folio_words"]:
                continue
            sk = peel_skeleton(w)
            rows.append(
                {
                    "word": w,
                    "cs": sk["core_skel"] or "-",
                    "cs_es": f"{sk['core_skel'] or '-'}|{sk['end_skel'] or '-'}",
                    "top1": r["herbal_top1"],
                    "top3": [r[k] for k in ("herbal_top1", "herbal_top2", "herbal_top3") if r[k] in herbal["folio_words"]],
                    "candidate": r["candidate"],
                }
            )

    herbal_by_lang: dict[str, list[str]] = defaultdict(list)
    for pg, lg in herbal["folio_lang"].items():
        herbal_by_lang[lg].append(pg)
    all_herbal = sorted(herbal["folio_words"])

    def score_subset(sub: list[dict], top_mode: str = "top1") -> dict:
        def eval_target_list(target_lists: list[list[str]]) -> tuple[float, float, float, float]:
            hit_cs_es = 0
            hit_cs = 0
            idf_sum = 0.0
            e1_share = 0
            for item, tpgs in zip(sub, target_lists):
                if any(item["cs_es"] in herbal["folio_cs_es"][p] for p in tpgs):
                    hit_cs_es += 1
                    idf_sum += herbal["idf_cs_es"].get(item["cs_es"], 0.0)
                if any(item["cs"] in herbal["folio_cs"][p] for p in tpgs):
                    hit_cs += 1
                if any(
                    fast_edit_le2(item["cs"], pc) <= 1
                    for p in tpgs
                    for pc in herbal["folio_cs"][p]
                ):
                    e1_share += 1
            n = max(1, len(sub))
            return hit_cs_es / n, hit_cs / n, idf_sum / n, e1_share / n

        obs_targets = [[r["top1"]] if top_mode == "top1" else r["top3"] for r in sub]
        obs_ce, obs_c, obs_idf, obs_e1 = eval_target_list(obs_targets)

        n_perm = 2000
        perm_ce, perm_c, perm_idf, perm_e1 = [], [], [], []
        for _ in range(n_perm):
            if top_mode == "top1":
                pt = [[rng.choice(herbal_by_lang.get(herbal["folio_lang"].get(r["top1"], "A"), all_herbal))] for r in sub]
            else:
                pt = [rng.sample(all_herbal, min(len(r["top3"]), len(all_herbal))) for r in sub]
            v_ce, v_c, v_idf, v_e1 = eval_target_list(pt)
            perm_ce.append(v_ce)
            perm_c.append(v_c)
            perm_idf.append(v_idf)
            perm_e1.append(v_e1)

        def pval(obs_v: float, arr: list[float]) -> float:
            return round((sum(1 for x in arr if x >= obs_v) + 1) / (len(arr) + 1), 4)

        return {
            "n_pairs": len(sub),
            "hit_cs_es": round(obs_ce, 4),
            "null_cs_es": round(statistics.mean(perm_ce), 4),
            "p_cs_es": pval(obs_ce, perm_ce),
            "hit_cs": round(obs_c, 4),
            "null_cs": round(statistics.mean(perm_c), 4),
            "p_cs": pval(obs_c, perm_c),
            "mean_idf_cs_es": round(obs_idf, 4),
            "null_idf_cs_es": round(statistics.mean(perm_idf), 4),
            "p_idf": pval(obs_idf, perm_idf),
            "edit_le1_share": round(obs_e1, 4),
            "null_edit_le1": round(statistics.mean(perm_e1), 4),
            "p_edit_le1": pval(obs_e1, perm_e1),
        }

    cand1 = [r for r in rows if r["candidate"] == "1"]
    return {
        "corpus": label_name,
        "all_top1": score_subset(rows, "top1"),
        "all_top3": score_subset(rows, "top3"),
        "candidate1_top1": score_subset(cand1, "top1") if cand1 else {},
    }


def extract_zodiac_rings(corpus: Corpus) -> tuple[dict[str, list[list[str]]], dict[str, list[str]]]:
    """Extract ordered Lz sub-rings per Zodiac folio and all @Lz/&Lz words per folio."""
    rings_by_folio: dict[str, list[list[str]]] = defaultdict(list)
    words_by_folio: dict[str, list[str]] = defaultdict(list)
    cur_folio = None
    cur_ring: list[str] = []
    for loc in corpus.loci:
        meta = corpus.pages_meta.get(loc.page, {})
        if meta.get("I") != "Z" or not loc.is_label or "Lz" not in loc.tag:
            continue
        toks = [t.word for t in loc.tokens if is_clean_eva(t.word)]
        if not toks:
            continue
        w = toks[0]
        words_by_folio[loc.page].append(w)
        if loc.page != cur_folio or loc.tag.startswith("@"):
            if cur_ring and cur_folio is not None:
                rings_by_folio[cur_folio].append(cur_ring)
            cur_folio = loc.page
            cur_ring = [w]
        else:
            cur_ring.append(w)
    if cur_ring and cur_folio is not None:
        rings_by_folio[cur_folio].append(cur_ring)
    return dict(rings_by_folio), dict(words_by_folio)


def _match_7class(v_skel: tuple[int, ...], p_skel: tuple[int, ...]) -> float:
    """Compare Voynich mapped 7-class skeleton prefix against plaintext plant/star skeleton."""
    if not v_skel or not p_skel:
        return 0.0
    m = min(3, len(v_skel), len(p_skel))
    if m < 2:
        return 0.0
    if v_skel[:m] == p_skel[:m]:
        return 1.0 + (0.2 if len(v_skel) >= 4 and len(p_skel) >= 4 and v_skel[3] == p_skel[3] else 0.0)
    # 2-of-3 order-preserving subsequence match
    if len(v_skel) >= 3 and len(p_skel) >= 3:
        hits = sum(1 for a, b in zip(v_skel[:3], p_skel[:3]) if a == b)
        if hits >= 2:
            return 0.35
    return 0.0


def _best_align_score(v_words: list[str], target_skels: list[tuple[int, ...]], gmap: dict[str, int]) -> float:
    best = 0.0
    for vw in v_words:
        sk = peel_skeleton(vw)
        core_str = (sk["core_skel"] or "").replace("-", "") + (sk["end_skel"] or "").replace("-", "")
        mapped = tuple(gmap.get(c, 7) for c in core_str if gmap.get(c, 7) < 7)
        # Collapse geminates
        comp: list[int] = []
        for x in mapped:
            if not comp or comp[-1] != x:
                comp.append(x)
        ct = tuple(comp)
        for ts in target_skels:
            s = _match_7class(ct, ts)
            if s > best:
                best = s
    return best


def run_test_9b(corpus: Corpus, label_name: str, rng: random.Random) -> dict:
    """9B: Zodiac Clockwise Rings, Cross-Sign Alignment, and Star/Sign Crib Tests."""
    rings_by_folio, words_by_folio = extract_zodiac_rings(corpus)
    all_rings = [r for rs in rings_by_folio.values() for r in rs if len(r) >= 12]

    # (i) Clockwise lag progression (lag = 1, 2, 3, 7, 10)
    lag_res = {}
    n_perm = 2000
    for lag in (1, 2, 3, 7, 10):
        obs_sims, obs_cores = [], []
        for r in all_rings:
            for i in range(len(r) - lag):
                obs_sims.append(norm_edit_sim(r[i], r[i + lag]))
                c1 = peel_skeleton(r[i])["core_skel"]
                c2 = peel_skeleton(r[i + lag])["core_skel"]
                obs_cores.append(1.0 if (c1 == c2 and c1 != "-") else 0.0)
        obs_sim = statistics.mean(obs_sims)
        obs_core = statistics.mean(obs_cores)

        null_sims, null_cores = [], []
        for _ in range(n_perm):
            ps, pc = [], []
            for r in all_rings:
                sr = r[:]
                rng.shuffle(sr)
                for i in range(len(sr) - lag):
                    ps.append(norm_edit_sim(sr[i], sr[i + lag]))
                    c1 = peel_skeleton(sr[i])["core_skel"]
                    c2 = peel_skeleton(sr[i + lag])["core_skel"]
                    pc.append(1.0 if (c1 == c2 and c1 != "-") else 0.0)
            null_sims.append(statistics.mean(ps))
            null_cores.append(statistics.mean(pc))

        lag_res[f"lag_{lag}"] = {
            "n_pairs": len(obs_sims),
            "edit_sim": round(obs_sim, 4),
            "null_sim": round(statistics.mean(null_sims), 4),
            "z_sim": round((obs_sim - statistics.mean(null_sims)) / max(1e-5, statistics.stdev(null_sims)), 2),
            "p_sim": round((sum(1 for x in null_sims if x >= obs_sim) + 1) / (n_perm + 1), 4),
            "shared_core": round(obs_core, 4),
            "null_core": round(statistics.mean(null_cores), 4),
            "p_core": round((sum(1 for x in null_cores if x >= obs_core) + 1) / (n_perm + 1), 4),
        }

    # Sample minimal-edit clockwise chains (edit <= 2)
    chains = []
    for pg, rs in sorted(rings_by_folio.items()):
        for r in rs:
            for i in range(len(r) - 2):
                if fast_edit_le2(r[i], r[i + 1]) <= 2 and fast_edit_le2(r[i + 1], r[i + 2]) <= 2:
                    chains.append(f"{pg}: {r[i]} -> {r[i+1]} -> {r[i+2]}")
                    if len(chains) >= 12:
                        break
            if len(chains) >= 12:
                break

    # (ii) Cross-sign ordinal position alignment (positions k = 0..14 across all 15-nymph rings)
    rings15 = [r[:15] for rs in rings_by_folio.values() for r in rs if len(r) >= 15]
    def ordinal_stats(rs_list: list[list[str]]) -> tuple[float, float]:
        sims, cores = [], []
        nr = len(rs_list)
        for k in range(15):
            for a in range(nr):
                wa = rs_list[a][k]
                ca = peel_skeleton(wa)["core_skel"]
                for b in range(a + 1, nr):
                    wb = rs_list[b][k]
                    sims.append(norm_edit_sim(wa, wb))
                    cb = peel_skeleton(wb)["core_skel"]
                    cores.append(1.0 if (ca == cb and ca != "-") else 0.0)
        return statistics.mean(sims), statistics.mean(cores)

    obs_ord_sim, obs_ord_core = ordinal_stats(rings15)
    null_ord_sims, null_ord_cores = [], []
    for _ in range(500):
        perm_r = [rng.sample(r, len(r)) for r in rings15]
        s, c = ordinal_stats(perm_r)
        null_ord_sims.append(s)
        null_ord_cores.append(c)

    ordinal_res = {
        "n_rings15": len(rings15),
        "edit_sim": round(obs_ord_sim, 4),
        "null_sim": round(statistics.mean(null_ord_sims), 4),
        "p_sim": round((sum(1 for x in null_ord_sims if x >= obs_ord_sim) + 1) / 501, 4),
        "shared_core": round(obs_ord_core, 4),
        "null_core": round(statistics.mean(null_ord_cores), 4),
        "p_core": round((sum(1 for x in null_ord_cores if x >= obs_ord_core) + 1) / 501, 4),
    }

    # (iii) Zodiac sign cribs (9 languages in data/names/*.tsv) & astrolabe stars
    sign_folios = [f for f in ZODIAC_SIGNS if f in words_by_folio]
    even_zf = [f for i, f in enumerate(sign_folios) if i % 2 == 0]
    odd_zf = [f for i, f in enumerate(sign_folios) if i % 2 == 1]

    # Top-6 labels/captions per Zodiac folio (most folio-distinctive or earliest labels)
    global_z_cnt = Counter(w for ws in words_by_folio.values() for w in ws)
    folio_z_cands = {
        f: sorted(set(words_by_folio[f]), key=lambda w: global_z_cnt[w])[:6] for f in sign_folios
    }

    zodiac_crib_res = {}
    for tsv_path in sorted(NAMES_DIR.glob("*.tsv")):
        if tsv_path.name == "astrolabe.tsv":
            continue
        lang_name = tsv_path.stem
        kind_skels: dict[str, list[tuple[int, ...]]] = defaultdict(list)
        with tsv_path.open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                sk = to_7class_skel(r["name"])
                if len(sk) >= 2:
                    kind_skels[r["kind"]].append(sk)

        target_by_f = {f: kind_skels.get(ZODIAC_SIGNS[f], []) for f in sign_folios}
        if sum(1 for v in target_by_f.values() if v) < 8:
            continue

        gmap = _sa_fit_glyph_map(even_zf, folio_z_cands, target_by_f, rng, restarts=4, steps=1500)
        obs_odd = sum(_best_align_score(folio_z_cands[f], target_by_f[f], gmap) for f in odd_zf)
        odd_targets = [target_by_f[f] for f in odd_zf]
        null_odds = []
        for _ in range(1000):
            pt = odd_targets[:]
            rng.shuffle(pt)
            null_odds.append(sum(_best_align_score(folio_z_cands[f], t, gmap) for f, t in zip(odd_zf, pt)))
        zodiac_crib_res[lang_name] = {
            "odd_score": round(obs_odd, 3),
            "null_mean": round(statistics.mean(null_odds), 3),
            "p_odd": round((sum(1 for x in null_odds if x >= obs_odd) + 1) / 1001, 4),
        }

    # Astrolabe 169 stars test against unique Zodiac/Astro label words
    star_skels = []
    with (NAMES_DIR / "astrolabe.tsv").open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            sk = to_7class_skel(r["name"])
            if len(sk) >= 3:
                star_skels.append(sk)
    star_set = set(star_skels)
    z_uniq = sorted({w for ws in words_by_folio.values() for w in ws})
    default_gmap = {g: i % 7 for i, g in enumerate(VOYNICH_GLYPHS)}
    # Train quick SA mapping on Even folios maximizing star lexicon hits, eval on Odd folios
    even_z_words = sorted({w for f in even_zf for w in words_by_folio.get(f, [])})
    odd_z_words = sorted({w for f in odd_zf for w in words_by_folio.get(f, [])})

    def star_hit_rate(wlist: list[str], gmap: dict[str, int], lexicon: set[tuple[int, ...]]) -> float:
        hits = 0
        for w in wlist:
            sk = peel_skeleton(w)
            cs = (sk["core_skel"] or "").replace("-", "") + (sk["end_skel"] or "").replace("-", "")
            comp = []
            for c in cs:
                cls = gmap.get(c, 7)
                if cls < 7 and (not comp or comp[-1] != cls):
                    comp.append(cls)
            if len(comp) >= 3 and any(tuple(comp[:3]) == st[:3] for st in lexicon):
                hits += 1
        return hits / max(1, len(wlist))

    # SA on even_z_words
    cur_g = dict(default_gmap)
    cur_s = star_hit_rate(even_z_words, cur_g, star_set)
    best_g, best_s = dict(cur_g), cur_s
    for step in range(800):
        g = rng.choice(VOYNICH_GLYPHS)
        old = cur_g[g]
        cur_g[g] = rng.randrange(8)
        ns = star_hit_rate(even_z_words, cur_g, star_set)
        if ns >= cur_s or rng.random() < math.exp((ns - cur_s) * 40.0):
            cur_s = ns
            if ns > best_s:
                best_s, best_g = ns, dict(cur_g)
        else:
            cur_g[g] = old

    obs_star_odd = star_hit_rate(odd_z_words, best_g, star_set)
    len_dist = [len(s) for s in star_skels]
    null_stars = []
    for _ in range(300):
        rlex = {tuple(rng.randrange(7) for _ in range(rng.choice(len_dist))) for _ in range(len(star_set))}
        null_stars.append(star_hit_rate(odd_z_words, best_g, rlex))

    return {
        "corpus": label_name,
        "clockwise_lags": lag_res,
        "sample_edit_le2_chains": chains,
        "ordinal_k_alignment": ordinal_res,
        "zodiac_sign_cribs_9langs": zodiac_crib_res,
        "astrolabe_stars_odd": {
            "n_odd_labels": len(odd_z_words),
            "hit_rate_odd": round(obs_star_odd, 4),
            "null_randlex_mean": round(statistics.mean(null_stars), 4),
            "p_odd": round((sum(1 for x in null_stars if x >= obs_star_odd) + 1) / 301, 4),
        },
    }


def _sa_fit_glyph_map(
    train_folios: list[str],
    cands_by_f: dict[str, list[str]],
    targets_by_f: dict[str, list[tuple[int, ...]]],
    rng: random.Random,
    restarts: int = 8,
    steps: int = 2500,
) -> dict[str, int]:
    best_global_s = -1.0
    best_global_map: dict[str, int] = {}

    # Pre-extract peeled letter strings per candidate
    folio_core_strs: dict[str, list[str]] = {}
    for f in train_folios:
        strs = []
        for w in cands_by_f[f]:
            sk = peel_skeleton(w)
            s = (sk["core_skel"] or "").replace("-", "") + (sk["end_skel"] or "").replace("-", "")
            if s:
                strs.append(s)
        folio_core_strs[f] = strs

    def eval_folio(f: str, gm: dict[str, int]) -> float:
        tlist = targets_by_f[f]
        if not tlist:
            return 0.0
        best = 0.0
        for cs in folio_core_strs[f]:
            comp: list[int] = []
            for ch in cs:
                c = gm.get(ch, 7)
                if c < 7 and (not comp or comp[-1] != c):
                    comp.append(c)
            ct = tuple(comp)
            if len(ct) < 2:
                continue
            for ts in tlist:
                s = _match_7class(ct, ts)
                if s > best:
                    best = s
        return best

    for _ in range(restarts):
        gm = {g: rng.randrange(8) for g in VOYNICH_GLYPHS}
        f_scores = {f: eval_folio(f, gm) for f in train_folios}
        cur_tot = sum(f_scores.values())
        best_s = cur_tot
        best_m = dict(gm)
        for step in range(steps):
            temp = max(0.05, 0.8 * (1.0 - step / steps))
            g = rng.choice(VOYNICH_GLYPHS)
            old_c = gm[g]
            new_c = rng.randrange(8)
            if new_c == old_c:
                continue
            gm[g] = new_c
            affected = [f for f in train_folios if any(g in cs for cs in folio_core_strs[f])]
            new_sub = {f: eval_folio(f, gm) for f in affected}
            delta = sum(new_sub.values()) - sum(f_scores[f] for f in affected)
            if delta >= 0.0 or rng.random() < math.exp(delta / temp):
                cur_tot += delta
                for f, val in new_sub.items():
                    f_scores[f] = val
                if cur_tot > best_s:
                    best_s = cur_tot
                    best_m = dict(gm)
            else:
                gm[g] = old_c
        if best_s > best_global_s:
            best_global_s = best_s
            best_global_map = best_m
    return best_global_map


def run_test_9c(corpus: Corpus, label_name: str, rng: random.Random) -> dict:
    """9C: Out-of-Sample Botanical Crib Solver on 45 high/medium-confidence Herbal folios."""
    herbal = build_herbal_folio_tables(corpus)
    id_rows = []
    with (PLANTS_DIR / "identifications.tsv").open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["confidence"] in ("high", "medium") and r["folio"] in herbal["folio_words"]:
                id_rows.append(r)

    # Deduplicate by folio (take highest agreement entry if multiple IDs per folio)
    by_folio: dict[str, dict] = {}
    for r in id_rows:
        f = r["folio"]
        if f not in by_folio or int(r["agreement"]) > int(by_folio[f]["agreement"]):
            by_folio[f] = r

    folios = sorted(by_folio)
    # Extract top-6 distinctive words per folio (TF-IDF + @P0 lead tokens)
    n_f = max(1, len(herbal["folio_words"]))
    df_w = Counter(w for pg, ws in herbal["folio_words"].items() for w in set(ws))
    cands_by_f: dict[str, list[str]] = {}
    for f in folios:
        cnt = Counter(herbal["folio_words"][f])
        ranked = sorted(
            cnt,
            key=lambda w: (1.5 if w in herbal["folio_p0"].get(f, []) else 1.0)
            * cnt[w]
            * math.log((n_f + 1) / (df_w[w] + 0.5)),
            reverse=True,
        )
        cands_by_f[f] = ranked[:6]

    even_f = [f for i, f in enumerate(folios) if i % 2 == 0]
    odd_f = [f for i, f in enumerate(folios) if i % 2 == 1]

    # Mandatory Planted Botanical Positive Control (encrypt first names_latin synonym)
    inv_cls = {i: g for i, g in enumerate(VOYNICH_GLYPHS[:7])}
    planted_cands = {f: list(cands_by_f[f]) for f in folios}
    planted_targets: dict[str, list[tuple[int, ...]]] = {}
    for f in folios:
        syns = [s.strip() for s in by_folio[f]["names_latin"].split("|") if s.strip()]
        sk = to_7class_skel(syns[0]) if syns else (1, 4, 6)
        planted_targets[f] = [sk] if len(sk) >= 2 else [(1, 4, 6)]
        fake_w = "".join(inv_cls[c] for c in planted_targets[f][0]) + "ey"
        planted_cands[f][0] = fake_w

    pos_gmap = _sa_fit_glyph_map(even_f, planted_cands, planted_targets, rng, restarts=6, steps=2000)
    pos_obs = sum(_best_align_score(planted_cands[f], planted_targets[f], pos_gmap) for f in odd_f)
    pos_t_list = [planted_targets[f] for f in odd_f]
    pos_nulls = []
    for _ in range(1000):
        pt = pos_t_list[:]
        rng.shuffle(pt)
        pos_nulls.append(sum(_best_align_score(planted_cands[f], t, pos_gmap) for f, t in zip(odd_f, pt)))
    pos_ctrl_res = {
        "n_even": len(even_f),
        "n_odd": len(odd_f),
        "odd_score": round(pos_obs, 3),
        "null_mean": round(statistics.mean(pos_nulls), 3),
        "p_odd": round((sum(1 for x in pos_nulls if x >= pos_obs) + 1) / 1001, 4),
    }

    # Test all 8 historical name columns on real Voynich
    lang_cols = [
        "names_latin",
        "names_italian",
        "names_german",
        "names_french_occitan_catalan",
        "names_greek",
        "names_arabic",
        "names_hebrew",
        "names_other",
    ]
    col_results = {}
    for col in lang_cols:
        targets: dict[str, list[tuple[int, ...]]] = {}
        active_even, active_odd = [], []
        for f in even_f:
            syns = [to_7class_skel(s.strip()) for s in by_folio[f][col].split("|") if s.strip()]
            syns = [s for s in syns if len(s) >= 2]
            if syns:
                targets[f] = syns
                active_even.append(f)
        for f in odd_f:
            syns = [to_7class_skel(s.strip()) for s in by_folio[f][col].split("|") if s.strip()]
            syns = [s for s in syns if len(s) >= 2]
            if syns:
                targets[f] = syns
                active_odd.append(f)
        if len(active_even) < 5 or len(active_odd) < 5:
            continue

        gmap = _sa_fit_glyph_map(active_even, cands_by_f, targets, rng, restarts=8, steps=3000)
        obs_odd = sum(_best_align_score(cands_by_f[f], targets[f], gmap) for f in active_odd)
        t_list = [targets[f] for f in active_odd]
        nulls = []
        for _ in range(2000):
            pt = t_list[:]
            rng.shuffle(pt)
            nulls.append(sum(_best_align_score(cands_by_f[f], t, gmap) for f, t in zip(active_odd, pt)))
        m_n, sd_n = statistics.mean(nulls), max(1e-5, statistics.stdev(nulls))
        col_results[col] = {
            "n_even": len(active_even),
            "n_odd": len(active_odd),
            "odd_score": round(obs_odd, 3),
            "null_mean": round(m_n, 3),
            "z_odd": round((obs_odd - m_n) / sd_n, 2),
            "p_odd": round((sum(1 for x in nulls if x >= obs_odd) + 1) / 2001, 4),
        }

    return {
        "corpus": label_name,
        "n_distinct_folios": len(folios),
        "pos_ctrl_botanical": pos_ctrl_res,
        "language_columns_oos": col_results,
    }


def main() -> None:
    t0 = time.perf_counter()
    rng = random.Random(20261214)
    zl = load_ivtff(ZL_PATH)
    it = load_ivtff(IT_PATH)

    out = {"ZL": {}, "IT": {}}
    for name, corpus in (("ZL", zl), ("IT", it)):
        print(f"[exp09] Running 9A/9B/9C on {name}...", flush=True)
        out[name]["test_9a_rosetta"] = run_test_9a(corpus, name, rng)
        out[name]["test_9b_zodiac"] = run_test_9b(corpus, name, rng)
        out[name]["test_9c_botanical"] = run_test_9c(corpus, name, rng)

    out["runtime_sec"] = round(time.perf_counter() - t0, 2)
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    for name in ("ZL", "IT"):
        print(f"\n=== {name} Summary ===")
        r9a = out[name]["test_9a_rosetta"]["all_top1"]
        print(f"  9A Rosetta top1: cs_es={r9a['hit_cs_es']} vs {r9a['null_cs_es']} (p={r9a['p_cs_es']}); e1={r9a['edit_le1_share']} (p={r9a['p_edit_le1']})")
        r9b = out[name]["test_9b_zodiac"]
        for k, v in r9b["clockwise_lags"].items():
            print(f"  9B {k:<7}: sim={v['edit_sim']} vs {v['null_sim']} (z={v['z_sim']}, p={v['p_sim']}) | core p={v['p_core']}")
        print(f"  9B Ordinal k=0..14: sim={r9b['ordinal_k_alignment']['edit_sim']} (p={r9b['ordinal_k_alignment']['p_sim']})")
        print(f"  9B Astrolabe stars: p={r9b['astrolabe_stars_odd']['p_odd']}")
        r9c = out[name]["test_9c_botanical"]
        print(f"  9C POS_CTRL: odd={r9c['pos_ctrl_botanical']['odd_score']} vs {r9c['pos_ctrl_botanical']['null_mean']} (p={r9c['pos_ctrl_botanical']['p_odd']})")
        for col, cr in r9c["language_columns_oos"].items():
            print(f"    {col:<30}: odd={cr['odd_score']} vs {cr['null_mean']} (z={cr['z_odd']}, p={cr['p_odd']})")


if __name__ == "__main__":
    main()
