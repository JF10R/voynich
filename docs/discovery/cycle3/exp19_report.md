# exp19: look-elsewhere audit of the f66r column ↔ f57v.3 ring alignment (exp13)
Attribution: Mythos (and the user). All numbers: `experiments/exp19_results.json`.

**Pre-registered** (constant block `PREREG`, top of `experiments/exp19_f66r_f57v_lookelsewhere_audit.py`, fixed before any real-data statistic; the raw sequences had already been viewed):
- H1: the order of the column (f66r.16..49) aligns with f57v.3 beyond chance, after correcting for every path exp13 tried.
- Primary metric: Westfall-Young min-p adjusted p for f57v.3 within F1. F1 is exp13's own family: the column vs each of the 8 f57v ring loci, with cyclic LCS maximised over all rotations and both directions in the observed value AND the null. Null: 2000 permutations of the column.
- Threshold: PASS iff p_adj < 0.05 on ZL AND IT, and below the 5th percentile of the NEG p_adj. Controls valid iff POS power (q=0.5 plant) ≥ 0.80 and NEG FPR ≤ 0.125 on both transcriptions; otherwise INCONCLUSIVE. Unchanged after the run.

## Verdict: INCONCLUSIVE as pre-registered (IT positive control underpowered). exp13's p = 0.007 does NOT survive.
Values are ZL / IT.

| Step | Result |
|---|---|
| exp13 procedure re-run (null: forward only, 9 rotations) | LCS 18 / 19, p = 0.005 / 0.005, z = 3.18 / 3.24 (reproduces 0.007) |
| Same shuffle, null searches all m rotations × 2 directions like the observed | p = 0.024 / 0.022 |
| Period-preserving null (17 stations permuted, ×4 kept) | p = 0.066 / 0.047 |
| Column permutation, single test | p = 0.043 / 0.041 |
| **Primary: F1 adjusted (8 rings)** | **p = 0.047 / 0.062**: not concordant (ZL is within Monte Carlo error of 0.05, SE ≈ 0.005) |
| F2, 720 forking variants (ring × locus range × score × direction × tokenization) | target adjusted p = 0.867 / 0.855; best of all 720 adjusted p = 0.083 / 0.064 |
| POS: planted copy at q = 0.3/0.5/0.7, 20 each | power ZL 0.10/0.80/1.00, IT 0.05/0.40/0.75 |
| NEG: Markov-1 fit on f66r (Even folio) | FPR 0.000 / 0.025; NEG 5th percentile p_adj 0.269 / 0.076 |
| Empirical family: 629 / 472 other column × ring pairs, glyph level | Not calibrated: fair p ≤ 0.05 in 0.2% / 0.2% of pairs, exp13-style p ≤ 0.05 in 2.9% / 3.8%. Target (glyphized): exp13-style p 0.023 / 0.006, fair p 0.106 / 0.044. Pairs at or below it: ZL 7 by exp13-style p, 9 by fair p; IT 0 and 1, so on IT it is the top pair. In the f66r column × 103 / 93 other-ring sub-family, those counts are 3 and 5 (ZL), 0 and 1 (IT) |

**FACT.** exp13's p = 0.007 comes from its null, which pulls the null mean (ZL) down in two steps:
- Shuffling the 68 tokens destroys the ring's 4×17 periodicity: 16.5 → 15.6.
- The observed LCS was maximised over 136 alignments, but each shuffle over only 9: 15.6 → 14.9.

A like-for-like test gives p ≈ 0.02–0.07. Correcting for exp13's own 8 rings gives 0.047 / 0.062, which is not significant on both transcriptions. Across the 720 forking paths, no variant reaches 0.05 after correction.

**What PROVES it.** The exp13 observed LCS reproduces exactly (12/18/7/12, asserted in the code). The bit-parallel LCS was checked against a reference DP on 72 cases. Permutation counts and seeds are fixed (SEED = 20261219).

**What it does NOT cover.**
- The primary verdict is INCONCLUSIVE, not FAIL, because IT power at q = 0.5 is 0.40 (< 0.80). IT's `?` signs never match, so a copied `?` carries no signal. ZL meets the power bar only exactly (0.80).
- The test cannot rule out a weak link: a 30% copy is detected only 5–10% of the time.
- The Even→Odd split applies only to the NEG generator: fit on f66r (folio 66), tested against f57v (folio 57). It does not apply to a single fixed pair.
- Nothing in the manuscript calibrates this test. Strict single-glyph structures are only the f66r column and f57v.3/.5. The glyph-level family, even its f66r sub-family, is tie-heavy and conservative: its 5th percentile of fair p is 0.146 / 0.098. On that yardstick the target ranks near the top, so the family neither confirms nor refutes the link. A residual f66r–f57v.3 signal is therefore not excluded.
- `fRos` → folio 85 (odd) was added after a crash. It affects only the even/odd split of the empirical family. The sub-family split was also added after the first empirical run; the earlier numbers were unchanged.
- No reading or decipherment is claimed or implied.

**Pointers.** Upstream refutations of structured transfer: `external/voynich-research/research/2026-12-14-roue-et-colonne` and `2026-12-14-quart-de-tour`. Claim audited: `docs/FINDINGS_EN.md` §1 (exp13).
