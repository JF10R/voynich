"""Experiment 09b: Symmetric Re-Optimized & Domain-Controlled Astrolabe Star Audit.

Audits the exp09 `astrolabe_stars_odd` (p=0.0033) hit on BOTH ZL3b-n and IT2a-n via:
  1. Symmetric Re-Optimized Surrogate Lexicons (200 draws: 100 within-star consonant-shuffled
     and 100 marginal-matched random star lexicons), running the EXACT same 800-step SA on
     Even Zodiac labels -> evaluating OOS hit rate on Odd Zodiac labels (both prefix3 and
     exact_full >=3-consonant skeleton matches).
  2. Domain-Specificity Control: under best_g fitted on Even Zodiac labels, compares Odd
     Zodiac/Astro star hit rate against non-astronomical Pharma/Balneology/Herbal labels
     ($I in {'P', 'B', 'H'}) across 1,000 label-pool permutations.
  3. Planted Star Positive Control: injects 40 real astrolabe stars under an injective 7-class
     table to verify exact_full symmetric SA detects planted cribs (p < 0.01).
"""

from __future__ import annotations

import csv
import json
import math
import random
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")

from src.voynich_lib import IT_PATH, ZL_PATH, Corpus, is_clean_eva, load_ivtff, peel_skeleton
from experiments.exp09_rosetta_zodiac_and_cribs import (
    VOYNICH_GLYPHS,
    ZODIAC_SIGNS,
    extract_zodiac_rings,
    to_7class_skel,
)

OUT_PATH = (Path(__file__).resolve().parents[1] / "experiments/exp09b_results.json")
NAMES_DIR = (Path(__file__).resolve().parents[1] / "external/lets_crack_voynich/data/names")


def _pre_extract_cores(words: list[str]) -> list[str]:
    out = []
    for w in words:
        sk = peel_skeleton(w)
        s = (sk["core_skel"] or "").replace("-", "") + (sk["end_skel"] or "").replace("-", "")
        if s:
            out.append(s)
    return out


def _hit_rate(
    core_strs: list[str],
    gmap: dict[str, int],
    lexicon: set[tuple[int, ...]],
    pref3_set: set[tuple[int, int, int]],
    mode: str,
) -> float:
    hits = 0
    for cs in core_strs:
        comp: list[int] = []
        for c in cs:
            cls = gmap.get(c, 7)
            if cls < 7 and (not comp or comp[-1] != cls):
                comp.append(cls)
        if len(comp) < 3:
            continue
        if mode == "prefix3":
            if (comp[0], comp[1], comp[2]) in pref3_set:
                hits += 1
        else:
            if tuple(comp) in lexicon:
                hits += 1
    return hits / max(1, len(core_strs))


def _sa_fit_star_map(
    even_cores: list[str],
    lexicon: set[tuple[int, ...]],
    mode: str,
    rng: random.Random,
    steps: int = 800,
) -> dict[str, int]:
    pref3 = {(s[0], s[1], s[2]) for s in lexicon if len(s) >= 3}
    default_g = {g: i % 7 for i, g in enumerate(VOYNICH_GLYPHS)}
    cur_g = dict(default_g)
    cur_s = _hit_rate(even_cores, cur_g, lexicon, pref3, mode)
    best_g, best_s = dict(cur_g), cur_s
    for _ in range(steps):
        g = rng.choice(VOYNICH_GLYPHS)
        old = cur_g[g]
        nc = rng.randrange(8)
        if nc == old:
            continue
        cur_g[g] = nc
        ns = _hit_rate(even_cores, cur_g, lexicon, pref3, mode)
        if ns >= cur_s or rng.random() < math.exp((ns - cur_s) * 40.0):
            cur_s = ns
            if ns > best_s:
                best_s, best_g = ns, dict(cur_g)
        else:
            cur_g[g] = old
    return best_g


def extract_non_astro_labels(corpus: Corpus) -> list[str]:
    seen = set()
    out = []
    for loc in corpus.loci:
        meta = corpus.pages_meta.get(loc.page, {})
        if not loc.is_label or meta.get("I") not in ("P", "B", "H"):
            continue
        for t in loc.tokens:
            if is_clean_eva(t.word) and t.word not in seen:
                seen.add(t.word)
                out.append(t.word)
    return out


def audit_corpus(corpus: Corpus, cname: str, star_skels: list[tuple[int, ...]], rng: random.Random) -> dict:
    _, words_by_folio = extract_zodiac_rings(corpus)
    sign_folios = [f for f in ZODIAC_SIGNS if f in words_by_folio]
    even_zf = [f for i, f in enumerate(sign_folios) if i % 2 == 0]
    odd_zf = [f for i, f in enumerate(sign_folios) if i % 2 == 1]

    even_w = sorted({w for f in even_zf for w in words_by_folio.get(f, [])})
    odd_w = sorted({w for f in odd_zf for w in words_by_folio.get(f, [])})
    non_astro_w = extract_non_astro_labels(corpus)

    even_cores = _pre_extract_cores(even_w)
    odd_cores = _pre_extract_cores(odd_w)
    non_astro_cores = _pre_extract_cores(non_astro_w)

    star_set = set(star_skels)
    len_dist = [len(s) for s in star_skels]
    cls_pool = [c for s in star_skels for c in s]

    # Pre-generate 100 shuffled-within-star and 100 marginal-matched surrogate lexicons
    shuf_lexicons: list[set[tuple[int, ...]]] = []
    marg_lexicons: list[set[tuple[int, ...]]] = []
    for _ in range(100):
        sl = set()
        for st in star_skels:
            arr = list(st)
            rng.shuffle(arr)
            # re-collapse geminates as to_7class_skel does
            comp = []
            for x in arr:
                if not comp or comp[-1] != x:
                    comp.append(x)
            if len(comp) >= 3:
                sl.add(tuple(comp))
        shuf_lexicons.append(sl)

        ml = set()
        while len(ml) < len(star_set):
            L = rng.choice(len_dist)
            comp = []
            for _j in range(L):
                x = rng.choice(cls_pool)
                if not comp or comp[-1] != x:
                    comp.append(x)
            if len(comp) >= 3:
                ml.add(tuple(comp))
        marg_lexicons.append(ml)

    mode_res = {}
    for mode in ("prefix3", "exact_full"):
        real_pref3 = {(s[0], s[1], s[2]) for s in star_set if len(s) >= 3}
        best_g = _sa_fit_star_map(even_cores, star_set, mode, rng, steps=800)
        obs_odd = _hit_rate(odd_cores, best_g, star_set, real_pref3, mode)
        obs_non = _hit_rate(non_astro_cores, best_g, star_set, real_pref3, mode)

        # Domain specificity permutation (1,000 pool splits of odd_cores + non_astro_cores)
        pool = odd_cores + non_astro_cores
        n_o = len(odd_cores)
        dom_diffs = []
        obs_diff = obs_odd - obs_non
        for _ in range(1000):
            perm = pool[:]
            rng.shuffle(perm)
            r_o = _hit_rate(perm[:n_o], best_g, star_set, real_pref3, mode)
            r_n = _hit_rate(perm[n_o:], best_g, star_set, real_pref3, mode)
            dom_diffs.append(r_o - r_n)
        p_domain = (sum(1 for x in dom_diffs if x >= obs_diff) + 1) / 1001.0

        # Symmetric SA re-optimization on 100 shuffled + 100 marginal-matched surrogates
        shuf_odds = []
        for slex in shuf_lexicons:
            gm = _sa_fit_star_map(even_cores, slex, mode, rng, steps=800)
            sp3 = {(s[0], s[1], s[2]) for s in slex if len(s) >= 3}
            shuf_odds.append(_hit_rate(odd_cores, gm, slex, sp3, mode))

        marg_odds = []
        for mlex in marg_lexicons:
            gm = _sa_fit_star_map(even_cores, mlex, mode, rng, steps=800)
            mp3 = {(s[0], s[1], s[2]) for s in mlex if len(s) >= 3}
            marg_odds.append(_hit_rate(odd_cores, gm, mlex, mp3, mode))

        p_shuf = (sum(1 for x in shuf_odds if x >= obs_odd) + 1) / (len(shuf_odds) + 1)
        p_marg = (sum(1 for x in marg_odds if x >= obs_odd) + 1) / (len(marg_odds) + 1)

        mode_res[mode] = {
            "n_odd": len(odd_cores),
            "n_non_astro": len(non_astro_cores),
            "obs_odd_hit": round(obs_odd, 4),
            "obs_non_astro_hit": round(obs_non, 4),
            "p_domain_specificity": round(p_domain, 4),
            "sym_shuffled_stars_mean": round(statistics.mean(shuf_odds), 4),
            "sym_shuffled_stars_max": round(max(shuf_odds), 4),
            "p_vs_shuffled_stars": round(p_shuf, 4),
            "sym_marginal_matched_mean": round(statistics.mean(marg_odds), 4),
            "sym_marginal_matched_max": round(max(marg_odds), 4),
            "p_vs_marginal_matched": round(p_marg, 4),
        }

    # Planted Star Positive Control (exact_full mode: replace 40 Even & 40 Odd cores with planted star cribs)
    inv_cls = {i: g for i, g in enumerate(VOYNICH_GLYPHS[:7])}
    p_even = list(even_cores)
    p_odd = list(odd_cores)
    picked_stars = rng.sample(star_skels, min(40, len(star_skels)))
    for idx, st in enumerate(picked_stars):
        cw = "".join(inv_cls[c] for c in st)
        if idx < len(p_even):
            p_even[idx] = cw
        if idx < len(p_odd):
            p_odd[idx] = cw
    p_gmap = _sa_fit_star_map(p_even, star_set, "exact_full", rng, steps=800)
    p_obs = _hit_rate(p_odd, p_gmap, star_set, set(), "exact_full")
    p_nulls = []
    for slex in shuf_lexicons[:50]:
        gm = _sa_fit_star_map(p_even, slex, "exact_full", rng, steps=800)
        p_nulls.append(_hit_rate(p_odd, gm, slex, set(), "exact_full"))
    p_pos = (sum(1 for x in p_nulls if x >= p_obs) + 1) / (len(p_nulls) + 1)

    return {
        "corpus": cname,
        "modes": mode_res,
        "planted_star_pos_ctrl_exact": {
            "obs_odd_hit": round(p_obs, 4),
            "sym_shuffled_mean": round(statistics.mean(p_nulls), 4),
            "p_vs_shuffled_stars": round(p_pos, 4),
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    rng = random.Random(20261214)

    star_skels: list[tuple[int, ...]] = []
    with (NAMES_DIR / "astrolabe.tsv").open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            sk = to_7class_skel(r["name"])
            if len(sk) >= 3:
                star_skels.append(sk)

    zl = load_ivtff(ZL_PATH)
    it = load_ivtff(IT_PATH)

    out = {
        "ZL": audit_corpus(zl, "ZL", star_skels, rng),
        "IT": audit_corpus(it, "IT", star_skels, rng),
    }
    out["runtime_sec"] = round(time.perf_counter() - t0, 2)
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    for cname in ("ZL", "IT"):
        print(f"\n=== exp09b Astrolabe Star Symmetric Audit ({cname}) ===")
        d = out[cname]
        print(
            f"  POS_CTRL exact_full: hit={d['planted_star_pos_ctrl_exact']['obs_odd_hit']} "
            f"vs shuf={d['planted_star_pos_ctrl_exact']['sym_shuffled_mean']} "
            f"(p={d['planted_star_pos_ctrl_exact']['p_vs_shuffled_stars']})"
        )
        for m, md in d["modes"].items():
            print(
                f"  {m:<10}: odd={md['obs_odd_hit']} non_astro={md['obs_non_astro_hit']} "
                f"(p_dom={md['p_domain_specificity']}) | sym_shuf={md['sym_shuffled_stars_mean']} "
                f"(p={md['p_vs_shuffled_stars']}) | sym_marg={md['sym_marginal_matched_mean']} "
                f"(p={md['p_vs_marginal_matched']})"
            )


if __name__ == "__main__":
    main()
