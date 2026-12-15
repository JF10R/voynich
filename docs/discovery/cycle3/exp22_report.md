# exp22: label to paragraph coupling (F3). Referential naming or positional artefact?

Attribution: discoveries credited to **Mythos (and the user)**, as the user asked. Verdict: **INCONCLUSIVE**. Referential naming is not supported, and a positional artefact is not demonstrated either. No reading is claimed.

## Pre-registration (`PREREG` block at the top of the script, frozen before any real-Voynich statistic)
- H1: labels name the drawn objects. H0: labels are page vocabulary or positional fill.
- Statistics on Odd folios; top-50 words and G9 training from Even folios; Even is a replication. Pass needs ZL and IT. Bonferroni K=36, alpha=0.00139.
- **AMENDMENT_1, made on controls only before real data:** the planned primary T2 (context consistency) failed its positive control. Herbal plant names have *lower* consistency (D=-0.111 ZL / -0.091 IT), and NEG_G9_ISO gave 20-40% false positives.
- Primary is now **T2b Q**: own-page share of label words minus the exact copy-artefact null (label = random token from the page). Pass: Q>0, p<alpha on both transcriptions, and Q above every NEG draw. Under the original T2 rule the verdict would also be INCONCLUSIVE.

## Facts (all numbers in `experiments/exp22_results.json`)
1. **Primary T2b fails, in the wrong direction.**
   - Q is negative on both splits: Odd -0.0250, p=0.965 (ZL, 19 hits) and -0.0200, p=0.973 (IT, 19 hits); Even -0.0101 / -0.0106.
   - Labels found on their own page are *less* page-specific than a copied page word. They look like NEG_G9_ISO, labels generated independently of the page (mean Q -0.030 / -0.034). The planted herbal mean is +0.100 / +0.117 (draw minima -0.028 / 0.000).
2. **The verdict is INCONCLUSIVE, not FAIL**, by the pre-registered rule: herbal power for T2b at alpha is 0.15 on both transcriptions. About 19 hits is too few for a Bonferroni-grade null.
3. **T1 coupling is not significant and does not beat its negative.**
   - Pooled Odd lift is 1.38, p=0.035 (ZL) and 1.23, p=0.136 (IT). NEG_G9_ISO max lifts are 1.44 / 1.66.
   - All pages, descriptive: 1.35, p=0.014 (ZL) and 1.20, p=0.094 (IT). The herbal positive gives 2.74 / 2.85 (detected in 80% / 95% of draws at 0.05).
4. **The F3 "1x-3x by section" claim cannot be tested.**
   - A and C have 3 pages each (minimum attainable p 1/6). H has 4 pages in ZL (min p 1/24) and 1 page in IT.
   - All-page lifts: A 1.71/1.29, H 2.67/n.a., B 1.32/1.27, P 1.19/1.15 (ZL/IT), all p>=0.08. The section ranking is within permutation noise; F3 has no support.
5. **T2 (secondary, invalid on controls):** Odd D=+0.027 (p=0.0066) / +0.018 (p=0.019). It does not reach alpha, and Even reverses to -0.013 (p=0.94) on both.
6. **T3: labels are a distinct o-/no-q sub-population beyond the line-initial position.** p=5e-5 in all 4 split x transcription cells.
   - o-initial: labels 57.9-59.7% against 13.4-15.0% expected; delta +0.44 to +0.46. Paragraph-initial words give +0.53 to +0.55.
   - q-initial: 1.0-1.4% against 11.3-17.2% expected; delta -0.10 to -0.16.
   - NEG_G9_ISO max delta-o is +0.051 / +0.045 (+0.11 against paragraph-initial words). POS3 (planted o-shift) is detected at +0.33.
   - Same-hand rows hold (descriptive, post hoc): hand 1/A labels 46-54% o- vs 19-21%; hand 2/B 57-60% vs 7-13%; q- 0-5% vs 14-21%.

## What proves it
`experiments/exp22_label_paragraph_coupling_sections.py --stage full`: CPU, about 140 s, seed 20261222 plus PYTHONHASHSEED=0. Two control runs were digit-identical.
- POS: Egerton 747, 491 entries, plant name as label, one-for-one word codebook. POS3: G9 isolated labels with a 40% o-shift. NEG: G9 trained on Even folios, labels sampled from the page (rho grid 0-1) or generated as one-word lines.

## What it does NOT cover
- T2b has no power at alpha. "Labels are not referential" is **not** shown; only the direction is unfavourable.
- T3 expected rates use the (hand, Currier) stratum only when it has >=30 line-initial words, otherwise the pooled rate (most of the Even hand-4 Zodiac/astro labels). Isolated one-word lines (n=12-15) are too few to use. The 24% y/d/s line-initial layer was not modelled.
- T3 shows labels are morphologically special, not that they are names: a label-specific formula would give the same result.
- ZL and IT share label segmentation, so their agreement is not independent. Zodiac labels (299) enter T2/T3 only.
- The first timing probe briefly ran G9 training on the GPU (env-var bug, fixed). An earlier run had non-reproducible controls (string-hash order); its real-data statistics are identical.

Pointers: `experiments/exp01_results.json` (ZL per-stratum T1). Upstream `external/voynich-research/research/2026-11-18-legendes-et-paragraphes` (pharma panels 0/14) and `2026-12-10-etiquettes-et-objets`.
