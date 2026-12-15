# exp20: are Voynich words numbers (codebook index / reference / quantity) in a slot notation?
Attribution: Mythos (and the user). All numbers: `experiments/exp20_results.json` (`--stage real`, 203 s, CPU only, PYTHONHASHSEED pinned to 0).

**Pre-registered** (`PREREG`, top of `experiments/exp20_numeral_codebook_index_hypothesis.py`):
- H: (prefix, gallows, core, ending) = digits of a mixed-radix number under an unknown slot->digit order.
- Primary Z1: per-slot circular seriation order learned on Even folios (Currier B); on Odd, the gain in adjacent-word cyclic rank closeness vs 200 random relabelled orders, Stouffer over slots.
- PASS iff on ZL AND IT: Z1 >= Z_CRIT (2.638, Bonferroni over 12 comparisons) AND z_vs_G9 >= 3 over 20 G9 draws. Valid only if PC_INDEX has Z1 >= 5 and > max G9.
- Revision, made in the synthetic-only calibration stage before any real-Voynich T1 number existed; thresholds unchanged:
  - The v1 metric was replaced: with oracle orders it gave only 4.2 on the PC, and a slot-shuffled negative reached 3.39.
  - The PC_INDEX source text went from 25k to 60k words, to stop the Odd set reusing Even tokens.
  - Details: `metric_revision` in the JSON.

## Verdict: FAIL. Voynich adjacency carries no more numeric-order structure than the zero-plaintext G9 grammar.
Values are ZL / IT.

| Test | Result |
|---|---|
| PC_INDEX (Latin index locorum, page.line refs, hidden digit order) | Z1 = 6.66, above the G9 max (4.48 / 3.85): **detected** |
| PC_CODEBOOK (Latin prose, alphabetical codebook) / Roman accounts | Z1 = 3.48 / -0.68 |
| Slot-shuffled negatives (PCs; Voynich) | -1.77, 1.51, 0.26; -0.78 / -0.56 |
| NEG G9 (20 draws) | Z1 = 2.78 ± 0.94 / 2.33 ± 0.99; ending-slot z = 3.51 / 3.01 |
| **Primary, Voynich B** | **Z1 = 3.18 / 3.16: clears the random-order null. z_vs_G9 = 0.42 / 0.83: fails the G9 gate, so FAIL** |
| Where the Voynich signal sits | Ending slot, z = 4.34 / 4.02, about what G9 produces with no numbers in it |
| T1b consecutive labels (488 / 483 pairs) | Z1 = -0.33 / -0.73; numbered-label PC Z1 = 0.14 / 1.24, **undetected, so INCONCLUSIVE (no power)** |
| T2 type-level slot dependence (excess NMI) | Voynich 0.035 / 0.035 vs numeral PCs <= 0.000 (G9 0.020 / 0.019): slots not independent as dense numerals would be |
| T2 Benford, best slot z | Voynich 32.8 / 28.1 vs Roman-accounts PC 0.23 (detected): not Benford quantities |
| T3 immediate repeats | Codebook keeps the plaintext ratio exactly (0.00-0.18). Voynich 1.35 / 1.36, z = 15.9 / 16.1: prose codebook falsified |
| T3 edit<=2 adjacency ratio | Voynich 1.17 / 1.18 vs codebook panel 0.78-1.14, z = 1.67 / 1.70: not separable |

**What proves it.** The PC is recovered blind and the slot-shuffled negatives sit near 0, while Voynich's Z1 lies inside G9's draw distribution on both transcriptions.

**What it does NOT cover.**
- Sparse or nonlinear numeral codes, slots other than this parser's, numbers mixed with words, and labels (T1b has no power).
- Power at Voynich's core-slot cardinality (K = 181 / 175) is untested: the PC used 16 core symbols.
- The rare-tier echo is too sparse to judge. Voynich B has 3 / 3 events, and Latin plaintext alone reaches R1 = 3.66x.
- The T3 echo result repeats `voynich-research` `2026-12-16-repertoire`, which already kills a 1:1 prose codebook.
- T2's z vs the PC panel (82) is inflated because the PC panel's sd is near 0. Read it as a sign, not a size.

Pointers: JSON keys `T1_primary`, `T1b_labels`, `T2_digit_laws`, `T3_echo_edit`. Prior art: `external/voynich-research/research/2026-12-18-listes-et-nombres`.
