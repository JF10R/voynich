# Voynich Cryptanalysis & Causal Benchmark Lab

> **Zero plaintext decipherment is claimed (`strict_gate_passes = 0`).**
> Reproducible Python / CUDA (`RTX 5070 Ti`) benchmark suite on **Beinecke MS 408**, run jointly on **both independent IVTFF transcriptions (`ZL3b-n.txt` & `IT2a-n.txt`)**, normalized `tokens.tsv`, `12` control corpora, **`40` historical period texts** (`data/period/`), and **`12` *verba ignota* corpora** (`data/controls/magic/`).
>
> *Built upon datasets and prior audits from [`Bystroushaak/lets_crack_voynich`](https://github.com/Bystroushaak/lets_crack_voynich) and [`alxbouchard/voynich-research`](https://github.com/alxbouchard/voynich-research). Scripts and analyses were created with AI coding-agent assistance.*

---

## English Overview

### Key Documents
- **[docs/FINDINGS_EN.md](docs/FINDINGS_EN.md)** — **Full English synthesis (`exp01`–`exp17`)**: dual-transcription laws, anti-apophenia calibration (`58.81%` of characters covered by `>=4`-char Latin lexicon words under Sinkhorn+DP on a zero-plaintext null; best `NEG_CTRL_MARKOV_CORE` score above the best score of every Voynich stream in the `25`-language `exp11` screen), GPU super-unicity `Skip-CT` / `Alberti` / `Rotor-17` transducers (`exp15`), 6-layer MDL slot automaton (`exp16`), and 4-axis causal Bayes arbitration `C1`–`C4` (`exp17`, `logBF(G9 / SuperCipher) = +4.19..+5.61` after lifting the rank cap; rejects homophonic ciphers, does not single out `G9`).
- **[docs/SYNTHESE_ENIGME.md](docs/SYNTHESE_ENIGME.md)** — Full French synthesis (`exp01`–`exp17`).
- **[docs/prior_art_ledger.md](docs/prior_art_ledger.md)** — Audited invariants & hypothesis graveyard across upstream repositories.
- **[docs/discovery/2026-12-14-voynich-open-loop.md](docs/discovery/2026-12-14-voynich-open-loop.md)** & **[2026-12-14-cycle2-synthesis.md](docs/discovery/2026-12-14-cycle2-synthesis.md)** — Open-loop discovery reports (Cycle 1 & Cycle 2).

### Core Libraries & Verified Unit Suites (`src/`, `tests/`)
- [src/voynich_lib.py](src/voynich_lib.py) & [tests/test_voynich_lib.py](tests/test_voynich_lib.py) — Unified `ZL3b-n` / `IT2a-n` / `tokens.tsv` parser, 4-layer morphological peeling, fast Levenshtein `<= 2`, `299` Zodiac `&Lz` labels, `12 + 40` corpus loaders (`VOYNICH_EXTERNAL_DIR` supported).
- [src/voynich_hmm.py](src/voynich_hmm.py) & [tests/test_voynich_hmm.py](tests/test_voynich_hmm.py) — Batched vectorized Forward-Backward HMM / Baum-Welch / Viterbi verified `< 1e-10` against brute-force enumeration.
- [src/voynich_gpu_solver.py](src/voynich_gpu_solver.py) & [tests/test_voynich_gpu_solver.py](tests/test_voynich_gpu_solver.py) — CUDA hybrid 3-gram PT-MCMC + 2-stage Sinkhorn-EM solver (`H_ratio = 1.000`, `96.9%` exact syllable recovery at `H=4`).
- [src/voynich_novel_algos.py](src/voynich_novel_algos.py) & [tests/test_voynich_novel_algos.py](tests/test_voynich_novel_algos.py) — Super-unicity solvers (`Skip-PPMI + GW-OT`, 2-phase annealed `Skip-CT-EM` normalized to stationary `q_stat`, 4-reg `Alberti`, `Rotor-17`), vectorized 6-layer MDL slot automaton, and zero-language `G9_PseudoLing_HPYP_Automaton`.

### Quick Reproduction (Portable)

External reference data are kept out of git history and cloned into `external/`:

```bash
git clone https://github.com/Bystroushaak/lets_crack_voynich.git external/lets_crack_voynich
git clone --filter=blob:none https://github.com/alxbouchard/voynich-research.git external/voynich-research

python tests/test_voynich_lib.py
python tests/test_voynich_hmm.py
python tests/test_voynich_gpu_solver.py
python tests/test_voynich_novel_algos.py
```

*(Optionally set `VOYNICH_EXTERNAL_DIR=/path/to/external` if clones live elsewhere; `test_voynich_gpu_solver.py` and `exp11`–`exp17` auto-select CUDA when available, or run on CPU.)*

---

## Vue d'ensemble (Français) — Expériences Reproductibles (`probes/` et `experiments/`)

| Script | Objet | Résultat principal |
|---|---|---|
| [probes/phase1_raw_anomalies.py](probes/phase1_raw_anomalies.py) | Sonde brute `ZL3b-n.txt` | `14` anomalies initiales (`phase1_anomalies_out.json`) |
| [probes/phase4_kill_probes.py](probes/phase4_kill_probes.py) | Sondes tueuses rapides | Réfute le biais bifeuillet `$B` à main/section constantes (`0,8079 vs 0,8095`) |
| [experiments/exp01_copyfit_seam.py](experiments/exp01_copyfit_seam.py) | Hors-échantillon bords & étiquettes | Confirme le raccourcissement `<->` (`p=0,001`) et la chute `-y->q-` ; réfute le déclencheur largeur de `-m` et le lift étiquettes (`p=0,08–0,32`) |
| [experiments/exp02_rarity_and_boundaries.py](experiments/exp02_rarity_and_boundaries.py) | Vague 1 : rareté & anatomie `<->` (`ZL` + `IT` + `12` langues) | Écho `5,52x` (`ZL`) / `4,07x` (`IT`) sur mots rares `2..5x` ; chute `2,2–2,9x` des `e` aux bords ; `q-` après `<->` = `1,54%` (H1) |
| [experiments/exp03_layer_peeling_cryptanalysis.py](experiments/exp03_layer_peeling_cryptanalysis.py) + [probes/exp03_sa_probe.py](probes/exp03_sa_probe.py) | Vague 2 : pelage 4 couches & inertie `k/t` | Inertie `k/t` intra-ligne (`+6,65/+6,84/+3,93 pp`, nulle pour `p/f`) ; mémoire ordre 2 (`z=6,2–7,8`) ; résidu cœur `0,024–0,073 bit` non alignable sur 5 langues |
| [experiments/exp04_bimodal_scribe_benchmark.py](experiments/exp04_bimodal_scribe_benchmark.py) | Vague 3 : banc constructif (`G1–G4`, `30` tirages) | Encadre le Voynich entre `G2` (`core_MI=0,001–0,003`) et `G3` (`core_MI=0,075–0,107`), réfute `G1` (`imm_rep=4,9x`) |
| [experiments/exp05_syllable_decipherment_gate.py](experiments/exp05_syllable_decipherment_gate.py) | Vague 4 : test syllabique calibré (`12` langues) | Témoins positifs passent sur `9/12` langues (`catalan 22/32, z=23,0`), mais le Voynich échoue sur `12/12` en double validation `ZL`+`IT` |
| [experiments/exp06_unified_scribe_closure.py](experiments/exp06_unified_scribe_closure.py) | Vague 4 : clôture unifiée (`G5` vs `G6` syllabique vs `G1`) | `G6` (syllabes homophoniques plusieurs-vers-plusieurs sous surface `G5`) atteint `10/17` (`7/17` plage A, `6/17` plage B) |
| [experiments/exp07_g7_stateful_cipher_closure.py](experiments/exp07_g7_stateful_cipher_closure.py) | Vague 5 : fermeture `G7` & banc `Naibbe 2025` | `G7b` Latin Herbal (`7/17` plage, `13/17` tol20, `14/17` union B) et `G7` Bologna (`10/17` plage A) écrasent `Naibbe` (`0/17` plage, `4/17` tol20 B) |
| [experiments/exp08_homophonic_hmm_40corpora.py](experiments/exp08_homophonic_hmm_40corpora.py) + [exp08b](experiments/exp08b_survivor_key_audit.py) | Vague 6 : crible HMM `40x4` & audit fermé 32 états | `POS_CTRL_G7` passe (`lift_z=+4,58, z_fake=+7,85`) ; les `4` survivants (`armenian_heratsi`, `oldczech_herbar`, `latin_herbal`, `oldczech_hvezdarstvi`) restent strictement `<= NEG_CTRL_MARKOV_CORE` |
| [experiments/exp09_rosetta_zodiac_and_cribs.py](experiments/exp09_rosetta_zodiac_and_cribs.py) + [exp09b](experiments/exp09b_astrolabe_audit.py) | Vague 6 : Rosette, Zodiaque `&Lz` & cribs botaniques | Rosette nulle (`p=0,46/0,68`) ; chaînes horaires `&Lz` à `lag=1`, nulles sur `lag=7/10` ; `exp09b` réfute l'astrolabe (`p=0,62`) ; cribs plantes nuls (`POS_CTRL p=0,001`) |
| [experiments/exp10_viterbi_readout_and_bounds.py](experiments/exp10_viterbi_readout_and_bounds.py) | Vague 7 : Viterbi vs apophénie & enveloppe `48` cellules | `REAL_VOYNICH` (`7–29 %`) indistinguable de `NEG_CTRL_G7_NULL` (`6–20 %`) ; `13/48` régimes détectables (`H >= 8–16` ou `null >= 25 %` sous seuil) |
| [experiments/exp11_gpu_highorder_cracker.py](experiments/exp11_gpu_highorder_cracker.py) | Vague 8 : crible GPU 3-gramme `25` langues × `2` modes × `10` flux | `POS_G7` (`+0,154..+0,278`) > `NEG_MARKOV` (`+0,121`) > Voynich (`-0,010..+0,099`) ; `NEG_G7_NULL` : `58,81 %` des caractères couverts par de faux mots latins (`>= 4` lettres) sous Sinkhorn |
| [experiments/exp12_recipe_templates_and_stego.py](experiments/exp12_recipe_templates_and_stego.py) | Vague 9 : recettes `$I=S` & `8` flux stégo Trithemius | `POS_CTRL_STEGO` (`+0,122/+0,131`) & `POS_CTRL_RECIPE` (`+0,226`) percent ; recettes `$I=S` (`-0,003/-0,010`) et `8` sous-flux (`S1..S8`) au niveau du nul |
| [experiments/exp13_marginalia_gloss_cribs.py](experiments/exp13_marginalia_gloss_cribs.py) | Vague 9 : marginalia `f116v`, `f66r`, `f57v`, `f17r` | Paléographie `f116v` (`0–0,056 %` lexique) & glose `oror.sheey` nulles ; alignement cyclique `f66r.16..49` ↔ `f57v.3_+Cc` (`LCS=18 vs 14,84`, `p=0,007` brut) **non confirmé** : corrigé sur `8` anneaux, `p=0,047` (ZL) / `0,062` (IT), verdict indécidable ([exp19](docs/discovery/cycle3/exp19_report.md)) |
| [experiments/exp14_g8_full_closure_vs_verba_ignota.py](experiments/exp14_g8_full_closure_vs_verba_ignota.py) | Vague 10 : clôture `G8` vs tables 2D vs `12` *verba ignota* | `G8_Cipher` (`12/17` B, `1,22–1,32 σ`) bat les tables physiques sans langage (`12×12 : 3,86 σ`, `24×24 : 2,50 σ`) et les `12` *verba ignota* (`2,96–6,62 σ`) |
| [experiments/exp15_super_unicity_transducer.py](experiments/exp15_super_unicity_transducer.py) | Vague 12 : frontière super-unicité (`18` cellules) & `14` corpus × `3` modes | Perce `12/18` régimes (`H=16 + 30% nuls : +0,0826, z=41,8` vs `-0,0004`) ; `strict_gate_passes = 0` sur Voynich (`Mode_GW_SkipCT`, `Alberti4`, `Rotor17`) |
| [experiments/exp16_pseudo_linguistic_grammar_induction.py](experiments/exp16_pseudo_linguistic_grammar_induction.py) | Vague 13 : automate MDL `6` couches (`24` corpus) & `G9` vs `G8b` | Voynich : `464–491` params, saut OOV `+0,34..+0,37` bit/car. (langues `-0,11..+0,13`) ; `G9` (`11/17` B, `2,45 σ`) rejoint `G8b_NorthIt` (`11/17`, `2,48 σ`) |
| [experiments/exp17_causal_bayes_discriminator.py](experiments/exp17_causal_bayes_discriminator.py) | Vague 14 : arbitrage causal orthogonal `C1`–`C4` & Bayes factor | Écarte les codes homophoniques super-unicité (`k_sig_99 = 0`, `logBF = -0,6..-4,3`) ; Voynich B : `logBF = +4,19` ZL / `+5,61` IT, `k_sig_99 = 57 / 101` sur `159` (l'ancien `20` était le plafond de calcul), `C1 ≈ 0`. Ne départage pas `G9` de la table `24×24` (`+3,76`) ni d'`Alberti` (`+1,72`) |

*Attribution : les transcriptions `ZL3b-n.txt` (Zandbergen/Landini), `IT2a-n.txt` (Takahashi) et les corpus témoins ne sont pas redistribués ici et conservent leurs licences d'origine (`external/voynich-research/NOTICE.md`).*
