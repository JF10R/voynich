"""Experiment 16 (Wave 13): Unsupervised Pseudo-Linguistic Grammar Induction & G9 17/17 Closure.

Part 16A — Unsupervised MDL 6-Layer Slot-Lattice Discovery & Unseen-Hapax Predictability:
  Induces zero-rule 6-layer generative automata (L0..L5) via vectorized Baum-Welch + MDL pruning
  on Even splits and evaluates perplexity on Odd seen vs Odd unseen hapax word types across:
    - Real Voynich (ZL3b-n & IT2a-n, Currier A & B)
    - 12 Diverse Historical Languages (Latin, North Italian, Occitan, ENHG, Old Czech,
      Greek, Arabic, Hebrew, Armenian, Hungarian, Basque, Turkish)
    - 6 Historical Verba Ignota / Magical Corpora
    - Simulated G8b_StatefulCipher_Latin and G9_PseudoLing_HPYP_Automaton

Part 16B — G9_PseudoLing_HPYP_Automaton vs G8b_StatefulCipher 17/17 Benchmark (25 Odd Draws):
  Compares zero-language G9 (8-state unsupervised cadence HMM + crystallized whole-word core +
  MDL slot-lattice productive tail) against fixed G8b_StatefulCipher_Latin, G8b_StatefulCipher_NorthIt,
  G8_NullScribe_iID, and G8_MultiScaleTable_NoLanguage on 17 held-out metrics & 7-metric dist_to_ZL_B_z.
"""

from __future__ import annotations

import json
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")

from src.voynich_lib import (
    DATA_DIR,
    IT_PATH,
    WORD_RE,
    ZL_PATH,
    load_historical_words,
    load_ivtff,
    load_tokens_tsv,
)
from src.voynich_gpu_solver import split_interleaved_words
from src.voynich_novel_algos import (
    eval_mdl_slot_automaton,
    induce_mdl_slot_automaton,
    simulate_g8b_cipher_fixed,
    simulate_g9_pseudoling,
    train_g9_pseudoling_even,
)
from experiments.exp04_bimodal_scribe_benchmark import evaluate_14_metrics, extract_subcorpus_layout
from experiments.exp14_g8_full_closure_vs_verba_ignota import (
    layout_free_7_metrics,
    simulate_g8_multiscale_table_nolang,
    simulate_g8_null,
)

OUT_PATH = (Path(__file__).resolve().parents[1] / "experiments/exp16_results.json")
MAGIC_DIR = DATA_DIR / "controls" / "magic"

HIST_12 = [
    "latin_herbal_egerton747",
    "northit_bologna_ricettario",
    "occitan_thesaur_pauvres",
    "enhg_hortus_sanitatis",
    "oldczech_herbar",
    "greek_dioscorides",
    "arabic_avicenna_qanun",
    "hebrew_maimonides_astro",
    "armenian_heratsi_fevers",
    "hungarian_muncheni",
    "basque_gero",
    "turkish_dede_korkut",
]

MAGIC_6 = [
    "enochian_dee_liber_loagaeth_1583",
    "arsnotoria_agrippa_1620_verba_ignota",
    "magicnames_liber_iuratus_honorii",
    "magicnames_lemegeton",
    "magicnames_trithemius_steganographia",
    "magicnames_abano_heptameron",
]


def _words_from_pages(pgs: list[dict]) -> list[str]:
    return [w for pg in pgs for ln in pg["lines"] for w in ln["words"]]


def run_part_16a_mdl_slot_lattice(zl, it, g9_b: dict, sim_g8b_b_pages: list[dict], sim_g9_b_pages: list[dict]) -> dict:
    print("[exp16 16A] Running Unsupervised MDL 6-Layer Slot-Lattice Discovery...", flush=True)
    results: dict[str, dict] = {}
    slot_charts: dict[str, list[dict]] = {}

    zl_a_ev, zl_a_od = extract_subcorpus_layout(zl, "A")
    it_a_ev, it_a_od = extract_subcorpus_layout(it, "A")
    zl_b_ev, zl_b_od = extract_subcorpus_layout(zl, "B")
    it_b_ev, it_b_od = extract_subcorpus_layout(it, "B")

    def _eval_split(name: str, ev_w: list[str], od_w: list[str], save_chart: bool = False) -> None:
        auto = induce_mdl_slot_automaton(ev_w, mode="types", S=6, K_h=6, n_iters=22, seed=42)
        ev = eval_mdl_slot_automaton(auto, od_w, seen_vocab=set(ev_w))
        results[name] = {
            **ev,
            "n_train_types": len(set(ev_w)),
            "n_params": auto["n_params"],
            "mdl_penalty_bits": round(auto["mdl_penalty_bits"], 1),
        }
        if save_chart:
            slot_charts[name] = auto["slot_chart"]
        print(
            f"  [16A] {name:<36} seen={ev['odd_seen_bits_per_char']:.3f} "
            f"unseen_hapax={ev['odd_unseen_hapax_bits_per_char']:.3f} "
            f"gap={ev['oov_gap_bits_per_char']:+.3f} mdl_tot={ev['mdl_total_bits_per_char']:.3f} params={auto['n_params']}",
            flush=True,
        )

    _eval_split("VOYNICH_ZL_CurrierA", _words_from_pages(zl_a_ev), _words_from_pages(zl_a_od), save_chart=True)
    _eval_split("VOYNICH_IT_CurrierA", _words_from_pages(it_a_ev), _words_from_pages(it_a_od), save_chart=False)
    _eval_split("VOYNICH_ZL_CurrierB", _words_from_pages(zl_b_ev), _words_from_pages(zl_b_od), save_chart=True)
    _eval_split("VOYNICH_IT_CurrierB", _words_from_pages(it_b_ev), _words_from_pages(it_b_od), save_chart=False)

    for key in HIST_12:
        ws = [w.lower() for w in load_historical_words(key, max_words=24000) if w]
        ev_w, od_w = split_interleaved_words(ws, block_size=150)
        _eval_split(f"HIST_{key}", ev_w[:12000], od_w[:12000])

    for stem in MAGIC_6:
        fp = MAGIC_DIR / f"{stem}.txt"
        txt = fp.read_text(encoding="utf-8", errors="replace")
        ws = [w.lower() for w in WORD_RE.findall(txt) if w]
        blk = 25 if len(ws) < 1500 else 100
        ev_w, od_w = split_interleaved_words(ws, block_size=blk)
        _eval_split(f"MAGIC_{stem}", ev_w, od_w)

    # Simulated models split on Odd pages (match train token scale by splitting Even/Odd 50/50)
    ev_g8b = _words_from_pages([pg for idx, pg in enumerate(sim_g8b_b_pages) if idx % 2 == 0])
    od_g8b = _words_from_pages([pg for idx, pg in enumerate(sim_g8b_b_pages) if idx % 2 == 1])
    _eval_split("SIM_G8b_StatefulCipher_Latin_B", ev_g8b, od_g8b)

    ev_g9 = _words_from_pages([pg for idx, pg in enumerate(sim_g9_b_pages) if idx % 2 == 0])
    od_g9 = _words_from_pages([pg for idx, pg in enumerate(sim_g9_b_pages) if idx % 2 == 1])
    _eval_split("SIM_G9_PseudoLing_Automaton_B", ev_g9, od_g9, save_chart=True)

    return {"corpora": results, "voynich_induced_slot_charts": slot_charts}


def run_part_16b_g9_benchmark(zl, it, tsv_by_page: dict[str, list[str]], rng: random.Random) -> tuple[dict, dict, dict, list[dict], list[dict]]:
    print("\n[exp16 16B] Running G9_PseudoLing vs G8b_StatefulCipher 17/17 Benchmark (25 Odd Draws)...", flush=True)
    northit_words = load_historical_words("northit_bologna_ricettario", max_words=35000)
    latin_words = load_historical_words("latin_herbal_egerton747", max_words=35000)

    out_models = {}
    n_draws = 25
    b_sample_words: dict[str, list[str]] = {}
    g9_b_model = None
    sim_g8b_b_pages = []
    sim_g9_b_pages = []

    for currier in ("A", "B"):
        even_pgs, odd_pgs = extract_subcorpus_layout(zl, currier)
        it_even_pgs, it_odd_pgs = extract_subcorpus_layout(it, currier)
        it_even_vocab = {w for pg in it_even_pgs for ln in pg["lines"] for w in ln["words"]}

        model = train_g9_pseudoling_even(even_pgs, tsv_by_page, seed=2026)
        if currier == "B":
            g9_b_model = model
        target_zl = evaluate_14_metrics(odd_pgs, model["even_vocab"], rng)
        target_it = evaluate_14_metrics(it_odd_pgs, it_even_vocab, rng)

        models_res = {}
        for mname in (
            "G9_PseudoLing_HPYP_Automaton",
            "G8b_StatefulCipher_Latin",
            "G8b_StatefulCipher_NorthIt",
            "G8_NullScribe_iID",
            "G8_MultiScaleTable_NoLanguage",
        ):
            draws = []
            for d_i in range(n_draws):
                if mname == "G9_PseudoLing_HPYP_Automaton":
                    sim = simulate_g9_pseudoling(odd_pgs, model, rng, reset_each_line=True)
                elif mname == "G8b_StatefulCipher_Latin":
                    sim = simulate_g8b_cipher_fixed(latin_words, "latin", odd_pgs, model, rng)
                elif mname == "G8b_StatefulCipher_NorthIt":
                    sim = simulate_g8b_cipher_fixed(northit_words, "italian", odd_pgs, model, rng)
                elif mname == "G8_NullScribe_iID":
                    sim = simulate_g8_null(odd_pgs, model, rng)
                else:
                    sim = simulate_g8_multiscale_table_nolang(odd_pgs, model, rng)
                draws.append(evaluate_14_metrics(sim, model["even_vocab"], rng))
                if currier == "B" and d_i == 0:
                    b_sample_words[mname] = _words_from_pages(sim)
                    if mname == "G8b_StatefulCipher_Latin":
                        sim_g8b_b_pages = sim
                    elif mname == "G9_PseudoLing_HPYP_Automaton":
                        sim_g9_b_pages = sim

            summary = {}
            passes_range, passes_20, passes_union = 0, 0, 0
            for k, tv in target_zl.items():
                vals = [d[k] for d in draws]
                mean_v = sum(vals) / n_draws
                lo_v, hi_v = min(vals), max(vals)
                in_rng = lo_v <= tv <= hi_v
                tol = max(abs(tv) * 0.20, 0.015)
                in_20 = abs(mean_v - tv) <= tol
                if in_rng:
                    passes_range += 1
                if in_20:
                    passes_20 += 1
                if in_rng or in_20:
                    passes_union += 1
                summary[k] = {
                    "target_ZL": tv,
                    "target_IT": target_it[k],
                    "mean": round(mean_v, 4),
                    "min": round(lo_v, 4),
                    "max": round(hi_v, 4),
                    "in_range": in_rng,
                    "in_20pct": in_20,
                }
            models_res[mname] = {
                "passes_range_17": passes_range,
                "passes_tol20_17": passes_20,
                "passes_union_17": passes_union,
                "metrics": summary,
            }
            print(
                f"  [16B Currier_{currier}] {mname:<32} range={passes_range}/17 tol20={passes_20}/17 union={passes_union}/17",
                flush=True,
            )
        out_models[f"Currier_{currier}"] = {"odd_pages": len(odd_pgs), "models": models_res}

    # 7-metric standardized distance to VOYNICH_ZL_B using same standardization scale as exp14
    zl_b_words = [t.word for loc in zl.loci if zl.pages_meta.get(loc.page, {}).get("L") == "B" and loc.is_para and not loc.is_pt for t in loc.tokens if t.word]
    it_b_words = [t.word for loc in it.loci if it.pages_meta.get(loc.page, {}).get("L") == "B" and loc.is_para and not loc.is_pt for t in loc.tokens if t.word]
    prof_7 = {
        "VOYNICH_ZL_B": layout_free_7_metrics(zl_b_words, rng),
        "VOYNICH_IT_B": layout_free_7_metrics(it_b_words, rng),
    }
    for mname, ws in b_sample_words.items():
        prof_7[mname] = layout_free_7_metrics(ws, rng)
    for fp in sorted(MAGIC_DIR.glob("*.txt")):
        txt = fp.read_text(encoding="utf-8", errors="replace")
        prof_7[fp.stem] = layout_free_7_metrics([w.lower() for w in WORD_RE.findall(txt)], rng)

    feat_keys = [
        "zipf_slope",
        "hapax_type_share",
        "immed_rep_ratio",
        "adj_edit12_excess_pp",
        "intra_line_seam_bits",
        "cross_half_type_exist",
        "char_cond_entropy_bits",
    ]
    mat = np.array([[p[fk] for fk in feat_keys] for p in prof_7.values() if p.get("n_words", 0) >= 100], dtype=np.float64)
    stds = np.maximum(mat.std(axis=0), 1e-4)
    v_vec = np.array([prof_7["VOYNICH_ZL_B"][fk] for fk in feat_keys], dtype=np.float64)
    dist_summary = {}
    for name, p in prof_7.items():
        if p.get("n_words", 0) >= 100:
            vec = np.array([p[fk] for fk in feat_keys], dtype=np.float64)
            p["dist_to_ZL_B_z"] = round(float(np.linalg.norm((vec - v_vec) / stds)), 3)
            if name in ("VOYNICH_ZL_B", "VOYNICH_IT_B") or name.startswith(("G9_", "G8")):
                dist_summary[name] = p["dist_to_ZL_B_z"]

    print("  [16B 7-metric dist_to_ZL_B_z]:", dist_summary, flush=True)
    return out_models, prof_7, g9_b_model, sim_g8b_b_pages, sim_g9_b_pages


def main() -> None:
    t0 = time.perf_counter()
    rng = random.Random(20261216)
    zl = load_ivtff(ZL_PATH)
    it = load_ivtff(IT_PATH)
    tsv_rows = load_tokens_tsv("standing_stem")
    tsv_by_page: dict[str, list[str]] = defaultdict(list)
    for r in tsv_rows:
        tsv_by_page[r["page"]].extend(pc for pc in r["layer"].split() if pc)

    part_16b_models, prof_7, g9_b, sim_g8b_b, sim_g9_b = run_part_16b_g9_benchmark(zl, it, tsv_by_page, rng)
    part_16a = run_part_16a_mdl_slot_lattice(zl, it, g9_b, sim_g8b_b, sim_g9_b)

    out = {
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "part16a_mdl_slot_lattice": part_16a,
        "part16b_g9_vs_g8b_17metrics": part_16b_models,
        "part16b_7metric_distances": prof_7,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[exp16 DONE in {out['runtime_sec']}s] Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
