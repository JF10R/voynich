# Voynich Inquiry Synthesis (`exp01`–`exp17`, Dual Transcription `ZL3b-n` & `IT2a-n`)

*(French companion synthesis: [SYNTHESE_ENIGME.md](SYNTHESE_ENIGME.md))*

This repository is an independent, reproducible cryptographic and structural benchmark suite on **Beinecke MS 408** (the Voynich Manuscript), built across **both independent IVTFF transcriptions** (`ZL3b-n.txt`: `227` folios, `34,855` paragraph tokens, `299` Zodiac `$I=Z` labels; `IT2a-n.txt`: `225` folios, `34,409` tokens, `299` `$I=Z` labels), the normalized `tokens.tsv` layer (`34,390` rows), `12` baseline control corpora, **`40` targeted historical period texts** (`data/period/`), and **`12` historical *verba ignota* / magical corpora** (`data/controls/magic/`).

> **Zero plaintext decipherment is claimed (`strict_gate_passes = 0`).**
> *Transparency note: experiments, CUDA/PyTorch solvers, statistical tests, and documentation were developed with AI coding-agent assistance.*

### Headline Findings (`exp01`–`exp17`)

1. **Both classical and super-unicity decipherment tests (`H = 8..16` homophones, `>= 25%` null words, 2-to-1 contractions, 4-register Alberti, 17-phase Volvelle) fail double validation (`ZL3b` + `IT2a`)** above structure-matched Markov controls (`exp05`, `exp08`, `exp08b`, `exp10`, `exp11`, `exp12`, `exp15`).
2. **Critical anti-apophenia warning (`exp10`–`exp11`)**: under Sinkhorn marginal-preserving EM + dictionary dynamic programming, a zero-plaintext surface generator (`NEG_CTRL_G7_NULL`) yields output in which **`58.81%` of characters are covered by valid `>=4`-char medieval Latin lexicon words** (`per [ponatur] in [oculorum]`; a character-coverage rate, not a share of words), and the best score of a 1st-order skeleton Markov chain (`NEG_CTRL_MARKOV_CORE = +0.1208` bits/tok, `exp11`, `25` languages) exceeds the best score of every real Voynich stream. In the separate `40`-corpus screen (`exp08`/`exp08b`) the same control beats Voynich on each initial survivor.
3. **Orthogonal causal arbitration (`exp17`, `C1`–`C4`) favors a line-autonomous, zero-plaintext crystallized+slot grammar (`G9_PseudoLing_HPYP_Automaton`, `logBF(G9 / SuperCipher) = +4.19` on `ZL_B` and `+5.61` on `IT_B`) over homophonic super-unicity ciphers (`-0.57` to `-4.30`)** — but see the robustness note under the table: the same score is also positive for the `Alberti` and `24x24`-table controls:
   - **`C1` / `C4` zero intra-paragraph cross-line core continuity**: `ZL_B = -0.0258` (`z = -1.2`), `IT_B = -0.0051` (`z = -0.2`); shuffling line order inside paragraphs yields **~`0.000` bits** loss (`-0.0016` ZL B, `-0.0009` IT B).
   - **`C2` seam-dominated adjacency**: `~90%` of adjacent cross-word mutual information lives in prefix/gallows/ending seams; deep `core->core` share is only `0.096–0.112` (matching `G9`: `0.127–0.135` vs `G8b_Super`: `0.168–0.265`).
   - **`C3` 6-layer MDL Slot-Automaton (`exp16`)**: Voynich (`ZL`/`IT` A & B) compresses into **`464–491` parameters** (`2.51–2.57` bpc seen) with an unseen-hapax OOV jump of **`+0.335 to +0.372` bpc** (vs `-0.113..+0.127` bpc across all `12` natural languages, which require `547–847` params).
   - **`C4` seam-purged `Skip-PPMI` spectral rank (`k_sig_99`)**: homophonic super-unicity ciphers (`H = 8..16`) collapse to **`0`** significant dimensions above the `99th` percentile of `80` seam-bucket shuffles, at any truncation. The earlier "rank `20`" for Voynich B was the SVD truncation ceiling (`20` of `20` examined). Uncapped (`159` examined): `57` (`ZL_B`) / `101` (`IT_B`), `44–50` on `G9`, `21` on the `24x24` table. The two transcriptions disagree by `~2x` and simulated rows move between draws (`G9` top-20 count: `12–13` here, `18–19` in the first published draw; table uncapped: `21` vs `67`), so `k_sig_99` separates homophonic dispersal from everything else but does **not** rank Voynich against `G9` or the table.

---

## 1. Dual-Transcription Structural Invariants (`exp01`–`exp03`, `exp09`, `exp13`)

Verified consistently on both `ZL3b-n` and `IT2a-n` using held-out Even→Odd splits (`50/50` alternating folios):
- **Rare-word immediate echo (`exp02`)**: overall `w_i == w_{i+1}` is `1.30x` (`ZL`) / `1.33x` (`IT`) intra-page chance (vs `0.00x–0.47x` across `12` languages), jumping to **`5.52x` (`ZL`) / `4.07x` (`IT`)** on rare words (`2..5` occurrences) vs `1.11x–1.19x` on frequent words (`>100`).
- **Universal pre-illustration `<->` & full-line-end compression (`exp01`, `exp02`)**: across **all three hands (`H1`–`H3`)**, words before `<->` and at full non-paragraph line ends (`<$>` excluded) shorten (`e`-count drops **`2.2x–2.9x`**: `H1 0.378 -> 0.173/0.150`; `H2 0.590 -> 0.221/0.259`; `H3 0.680 -> 0.174/0.232`), accompanied by `-am/-om/-ly/-ry` spikes (`13.4–32.1%`). Word-width crowding does **not** explain `-m` (`H1 p=0.585`, `H2 p=0.190`, `H3 p=0.845`).
- **`<->` acts as a paragraph-start reset (`exp01`, `exp02`)**: words right after `<->` drop to `1.54%` (`H1`), `8.70%` (`H2`), `0.00%` (`H3`) `q-` initials in `ZL` (`1.84% / 10.13% / 0.00%` in `IT`), collapsing the intra-line `-y -> q-` coupling (`16.6% -> 1.9%` in `H1`, `35.6% -> 9.6%` in `H2`).
- **Intra-line `k/t` gallows inertia (`exp03`)**: persists across `gap = 0` (`+6.65 pp, p = 0.002`), `gap = 1` (`+6.84 pp, p = 0.002`), and `gap = 2+` (`+3.93 pp, p = 0.004`), resets at `<->` (`p = 0.09`), and is absent for `p/f` (`p = 0.62–0.88`).
- **Cross-folio `f66r` ↔ `f57v` cyclic alignment (`exp13`)**: vertical margin column `<f66r.16..49,+L0>` (`34` tokens) aligns cyclically with the 4-repeat `17`-sign ring `<f57v.3,+Cc>` (`obs_LCS = 18` vs `14.84` over `1,000` shuffles, `z = +3.12`, raw `p = 0.007`, `11` shared glyphs). *Not confirmed (14 Dec 2026, `exp19`): adjusted over the `8` candidate rings `p = 0.047` (ZL) / `0.062` (IT), IT power `0.40`, verdict INCONCLUSIVE.* However, `f116v` transliteration (`0.000%–0.056%` lexicon), `oror.sheey` bilingual gloss anchors (`oos < 0`), Pharma-Herbal Rosette (`p = 0.46/0.68`), Zodiac sign/astrolabe cribs (`exp09b` symmetric audit `p = 0.62`), and out-of-sample plant cribs (`exp09` `p_odd = 0.02–0.96`, non-concordant `ZL` vs `IT` while `POS_CTRL p = 0.001`) all fail.

---

## 2. Anti-Apophenia Calibration & Classical/Homophonic/Stego Boundaries (`exp05`, `exp08`, `exp10`–`exp12`)

- **Top-32 syllable 1-to-1 alignment (`exp05`)**: positive planted control passes on **`9/12` languages** (e.g. `catalan 22/32, z = +22.97`; `latin 14/32, z = +5.02`), whereas real Voynich fails `0/12` on dual validation.
- **Closed `32`-state HMM across `40` historical corpora (`exp08` & `exp08b`)**: without a sink `OTHER` state, `POS_latin_k48` clears `+0.1061` bits (`lift_z = +4.58, z_fake = +7.85`), yet **`NEG_CTRL_MARKOV_CORE`** (a 1st-order Markov chain over Voynich B skeletons carrying zero plaintext) beats real Voynich on every initial survivor (`armenian_heratsi`: `NEG_MARKOV +0.0782 > ZL +0.0736 > IT +0.0595`; `oldczech_herbar`: `+0.0437 > +0.0401 / +0.0380`; `occitan`: `+0.0661 > +0.0512 / +0.0422`).
- **GPU 3-gram PT-MCMC + 2-Stage Sinkhorn-EM across `25` languages × `2` granularities × `10` streams (`exp11`, `src/voynich_gpu_solver.py`)**:
  - Verified exact anti-collapse (`H_ratio = 1.000`, `96.9%` exact accuracy on `H=4` planted Latin).
  - Under Sinkhorn marginal constraints + lexical DP (`>= 4` chars), **`NEG_CTRL_G7_NULL` reaches `58.81%` character coverage by valid medieval Latin words** vs `27.9%–50.0%` on `ZL`/`IT`.
  - Meanwhile, all Voynich streams (`ZL_A -0.0095`, `IT_A -0.0104`, `ZL_B +0.0355`, `IT_B +0.0334`, `TSV_Unglued_B +0.0985`) stay below `NEG_CTRL_MARKOV_CORE` (`+0.1208` bits) and pick incompatible languages across `ZL` vs `IT`.
- **Starred recipes (`$I=S`) & 8 Trithemius stego sub-streams (`exp12`)**: `POS_CTRL_STEGO_S2/S3` break out at `+0.1216/+0.1308` bits (vs `+0.0004/+0.0014` null), and `POS_CTRL_RECIPE` hits `+0.2265`; real `$I=S` (`-0.0031 / -0.0097`) and all `8` sub-streams remain at null.

---

## 3. Super-Unicity Asynchronous GPU Transducers (`exp15`, `src/voynich_novel_algos.py`)

In `exp10`, a `48`-cell unicity grid showed synchronous readers go blind once **`H >= 8–16` homophones**, **`>= 25%` null tokens**, or polyalphabetic shifts apply. To cross that frontier, `src/voynich_novel_algos.py` implements:
1. Seam-purged multi-lag `Skip-PPMI` + GPU Entropic Gromov-Wasserstein OT (`spectral_gw_homophone_align`),
2. Strictly stationary-normalized GPU 2-phase annealed **Asynchronous Skip-Null & 2-Step Contraction Transducer (`fit_skip_contraction_transducer_gpu`)** warm-started via `Skip-PT-MCMC` with tied `B2 = B1.mean(dim=1)` and held-out `val_gain` selection,
3. Gallows-stripped 4-register Alberti decoder & `period_R = 17` deterministic glyph-ring Volvelle solver (`fit_eval_volvelle_rotor_gpu`).

Results:
- **Synthetic Frontier `15A` (`18` regimes, `15k/15k` tokens, `M=24`)**: cracks **`12/18`** regimes (vs `8/18` legacy synchronous), including **`9/9`** static homophonic cells up to **`H=16 + 30% nulls` (`+0.0826` bit, `z = 41.8`** vs synchronous `-0.0004, z = 1.3`), **`H=16 + 30% nulls + 20% contractions` (`+0.0052` bit, `z = 19.8`)**, and `Alberti 4-reg` (`H=8..16` no nulls: `+0.1332`, `+0.0407`, `+0.0126` bit).
- **Real Voynich `15B` (`14` corpora × `3` modes, `strict_gate_passes = 0`)**:
  - `Mode_GW_SkipCT`: `POS_SUPER` recovers `latin_herbal_egerton747` (`z_shuf = 13.64`), while `ZL_A (+0.0120)`, `IT_A (+0.0144)`, `ZL_B (+0.0309)`, `IT_B (+0.0213)` remain strictly under `NEG_CTRL_SKIP_MARKOV (+0.0803)` and pick unrelated languages across transcriptions.
  - `Mode_Alberti_Gallows4`: `[-0.0050, +0.0011]` vs `NEG_CTRL_SKIP_MARKOV (+0.0508)`.
  - `Mode_Volvelle_Rotor17` (B + Hand 3): `ZL_B (+0.0119)`, `IT_B (+0.0089)`, `ZL_Hand3 (+0.0078)`, `IT_Hand3 (+0.0102)`, all under `NEG_CTRL_SKIP_MARKOV_H3 (+0.0267)`.

---

## 4. Constructive Benchmark (`G1`–`G9`), 2D Tables, *Verba Ignota*, and Causal Arbitration (`exp04`, `exp06`–`exp07`, `exp14`, `exp16`–`exp17`)

Evaluated out-of-sample across `17` structural metrics (`Even -> Odd` folios) + `4` causal axes (`C1`–`C4`):

| Model / Reference | `17`-Metric `Currier B` (`range / tol20` / `union`) | `dist_to_ZL_B` | `C1` cross-line (`z`) | `C2` `core->core` share | `C3` OOV gap (bpc) | `C4` `k_sig_99` uncapped /159 (top-20) | `C4` line-shuf loss | `logBF(G9 / SuperCipher)` |
|---|---|---|---|---|---|---|---|---|
| **`VOYNICH_ZL_B`** | `17/17` reference | `0.000 σ` | `-0.0258` (`-1.2`) | `0.102` | `+0.322` | `57` (`20`) | `-0.0016` | **`+4.194`** |
| **`VOYNICH_IT_B`** | — | `1.611 σ` | `-0.0051` (`-0.2`) | `0.112` | `+0.349` | `101` (`20`) | `-0.0009` | **`+5.608`** |
| **`G9_PseudoLing_LineReset`** (no language) | `6/17 · 10/17` (`11/17` union) | `2.453 σ` (`exp16`) | `-0.0043` (`-0.2`) | `0.138` | `+0.174` | `50` (`12`) | `-0.0031` | `+2.791` |
| **`G9_PseudoLing_ParaCont`** (no language) | — | `2.235 σ` | `+0.0027` (`+0.1`) | `0.148` | `+0.141` | `44` (`13`) | `-0.0012` | `+1.811` |
| **`G8_StatefulCipher_Latin`** (`exp14` / `exp16`) | `12/17` B (`exp14` / `exp16`) | `1.324 / 2.258 σ` | — | — | — | — | — | — |
| **`G8b_Super_H8_N30`** (Latin) | — | `4.631 σ` | `+0.0499` (`+2.0`) | **`0.265`** | `+0.145` | **`0`** (`0`) | `-0.0002` | `-4.296` |
| **`G8b_Super_H16_N30_C20`** (Latin) | — | `3.342 σ` | `+0.0214` (`+0.9`) | **`0.168`** | `+0.178` | **`0`** (`0`) | `-0.0061` | `-0.570` |
| **`G8b_Alberti_4Reg`** (Latin) | — | `3.407 σ` | `-0.0442` (`-2.1`) | `0.092` | `+0.056` | `3` (`1`) | `+0.0014` | `+1.724` |
| **`G8_MultiScaleTable_24x24`** (no language) | `8/17` (`exp14` / `exp16`) | `2.502 / 2.798 σ` | `-0.0723` (`-3.1`) | `0.083` | `+0.113` | `21` (`4`) | `-0.0007` | `+3.759` |
| **`G_Naibbe_Deck`** (`78` cards, `exp07`) | `0/17 · 4/17` B | `—` | fails `13/17` | `core_MI = 0.0079` | — | — | — | — |
| **`G1_CopyMutate`** (Bouchard v6, `exp04`) | `3/17 · 8/17` B | `—` | `imm_rep = 4.9x` | `core_MI ~ 0.001` | — | — | — | — |
| **`12` *verba ignota* corpora** (`exp14`) | `2.955–6.618 σ` from `ZL_B` | — | — | — | `3.7–4.8` bpc MDL | — | — | — |

*Robustness note (`exp17` re-run 2026-12-14 with the SVD cap lifted, `PYTHONHASHSEED=0`):* simulated rows (`G8b`, `G9`, table) are redrawn on each run unless `PYTHONHASHSEED` is fixed, and the `logBF` depends on the rank axis: uncapped, it stays positive for Voynich B (`+4.2 / +5.6`) and negative for the three homophonic ciphers, but is also positive for `Alberti_4Reg` (`+1.72`) and the `24x24` table (`+3.76`), and falls to `+2.08 / +0.85` on Currier A. It therefore rejects homophonic dispersal; it does not single out `G9`.

### Main Conclusion & Open Bounds
- **Summary of causal evidence**: Neither simple 2D physical tables (`12x12` at `3.86 σ`, `24x24` at `2.50–2.80 σ`) nor historical *verba ignota* (`2.96–6.62 σ`) nor super-unicity homophonic ciphers (`k_sig_99 = 0`, `logBF = -0.57..-4.30`) match Voynich's joint causal signature. Real Voynich pairs **zero cross-line continuity (`C1`, `C4`)** and **`~90%` seam-driven adjacency (`C2`)** with a **non-collapsed seam-purged `Skip-PPMI` spectrum (`C4`, `57–101` of `159` components above null vs `0` for homophonic ciphers)** plus a **compact 6-layer MDL slot automaton generating unseen hapax forms (`C3`)** — compatible with `G9_PseudoLing_HPYP_Automaton` (`logBF = +4.19..+5.61`), though the `24x24` table and `Alberti` controls are not excluded by this score (robustness note above).
- **Remaining caveats**: This statistical and causal evidence rules out classical, homophonic, and tested super-unicity encodings across `40` corpora, but cannot mathematically rule out an ad-hoc line-autonomous cipher keyed to a crystallized lexicon or an unmodeled external crib (e.g. a complete multispectral recovery of `f116v`).
