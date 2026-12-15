# exp20 adversarial review — Mythos (and the user)
**Verdict: the stated FAIL ("Voynich words are not numbers") is refuted as worded. Read it as INCONCLUSIVE for the hypothesis; only a narrow FAIL survives.**

**Reproduced.** I re-ran `--stage real` on CPU (201 s, exit 0). The JSON matches the committed file exactly except `runtime_sec`, and I restored the original file. No Even->Odd leakage: G9 and its TSV lookups read only Even pages (`exp07:180`), and the PC streams do not wrap (52,731 refs >= 11,346 + 11,730).

**Defects** (items 1-2 are arithmetic on the JSON, not new measurements):
1. **The PC clears the gate only through a core slot that Voynich does not have.**
   - PC_INDEX per-slot z: P 2.67, G 0.91, C 4.46 (K = 15), E 5.28.
   - Voynich core: K = 181 / 175, z = -1.54 / 0.17.
   - Without C, the PC reaches 8.86/sqrt(3) = 5.12, or 4.43 with C as noise. The G9 gate needs Z1 >= 5.60 (ZL) / 5.31 (IT).
   - So a real index with an unrecoverable core would also FAIL. Caveat 3 changes the verdict.
2. **T1 also fails a planted numeral codebook.** PC_CODEBOOK Z1 = 3.475 gives z_vs_G9 = 0.74 / 1.15. T1 has power against only one of the three variants in H.
3. **No PC was gated against a G9 fitted to itself.** G9 fits an 8-state cadence HMM plus prev-ending seams, so it can absorb any first-order adjacency affinity in the E/G slots, numeric or not. The gate's power against a numeral text is unmeasured.
4. **The report leaves out control numbers that cut against it.**
   - Benford best-z: PC_INDEX 153.8 and PC_CODEBOOK 45.6, both worse than Voynich (32.8 / 28.1). The test only excludes log-uniform quantities, and its only calibration is an exact synthetic one.
   - T3 on PC_INDEX: imm_ratio 3.63, edit12 8.18. T3 says nothing about an index.
   - T3's z of about 16 is a 4-point panel sd, the same inflation the report flags for T2.
5. **The "page.line" refs are flat line numbers.** `(ln//30)*30 + ln%30 == ln` in `pc_index`, so a two-field page/line notation was never tested.
6. **The metric was tuned on the PC.** The v1 -> v2 revision lifted PC_INDEX from 4.2 to 6.66, across the 5.0 detection bar, so its margin is in-sample. The "synthetic" stage also already ran G9 on real Even folios. The files are untracked, so the timing cannot be verified.
7. **ZL / IT agree on Z1 only.** Per slot, G is 2.54 vs 0.86 and C is -1.54 vs 0.17; only E agrees.

**Checked, no defect:** the threshold (Bonferroni 12, Z_CRIT 2.638) matches PREREG, and every report number is in the JSON.

**Surviving claim:**
- Voynich B's held-out learned-slot-order gain (Z1 3.18 / 3.16) lies inside the G9 draw distribution on both transcriptions, and it sits in the ending slot.
- That rules out a dense, ascending, all-reference index with a small core inventory.
- A 1:1 codebook of these 4 period prose texts is also excluded, by the immediate-repeat ratio (1.35 vs <= 0.18).
- Numerals in general (codebook index, sparse or large-K codes, page/line refs) are not excluded.
