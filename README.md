# Laboratoire de Recherche Voynich (`D:/github/voynich`)

Espace reproductible pour l'étude cryptographique et structurelle du manuscrit Voynich (Beinecke MS 408), conduit sur **les deux transcriptions IVTFF (`ZL3b-n.txt` et `IT2a-n.txt`)**, la couche normalisée `tokens.tsv`, **`12` corpus témoins** et **`40` traités historiques ciblés** (`data/period/`), après audit complet des deux dépôts de référence :
- [`Bystroushaak/lets_crack_voynich`](https://github.com/Bystroushaak/lets_crack_voynich) (cloné en lecture seule dans `external/lets_crack_voynich/`, hors images lourdes)
- [`alxbouchard/voynich-research`](https://github.com/alxbouchard/voynich-research) (cloné en lecture seule dans `external/voynich-research/`, hors archives compressées)

## Architecture et Documents Clés

- **[docs/SYNTHESE_ENIGME.md](docs/SYNTHESE_ENIGME.md)** — **Synthèse générale (`exp01`–`exp17`)** : lois établies sur `ZL` et `IT`, réfutations, banc constructif `G1`–`G9` vs Naibbe 2025 & tables physiques, cribles GPU `40x4` / `25x2`, super-unicité `Skip-CT` / `Alberti` / `Rotor-17`, automate MDL `6` couches & arbitrage causal `C1`–`C4`.
- [docs/prior_art_ledger.md](docs/prior_art_ledger.md) — Registre audité des invariants et du cimetière d'hypothèses des deux dépôts de référence.
- [docs/discovery/2026-12-14-voynich-open-loop.md](docs/discovery/2026-12-14-voynich-open-loop.md) — Rapport `/open-loop-discovery` Cycle-1 (sondes brutes, sources XVe s., tournoi par paires).
- [docs/discovery/2026-12-14-cycle2-synthesis.md](docs/discovery/2026-12-14-cycle2-synthesis.md) — Rapport `/open-loop-discovery` Cycle-2 (sur les résidus `exp01`–`exp03`).
- [src/voynich_lib.py](src/voynich_lib.py) & [tests/test_voynich_lib.py](tests/test_voynich_lib.py) — Parseur unifié `ZL3b-n`/`IT2a-n`/`tokens.tsv`, pelage morphologique en 4 couches, distance d'édition rapide, étiquettes Zodiac `299` (`&Lz`) et chargeur `12` + `40` corpus.
- [src/voynich_hmm.py](src/voynich_hmm.py) & [tests/test_voynich_hmm.py](tests/test_voynich_hmm.py) — Moteur HMM vectorisé par lots (Forward-Backward mis à l'échelle, Baum-Welch EM, Viterbi) vérifié contre énumération exacte (`< 1e-10`).
- [src/voynich_gpu_solver.py](src/voynich_gpu_solver.py) & [tests/test_voynich_gpu_solver.py](tests/test_voynich_gpu_solver.py) — Solveur CUDA (RTX 5070 Ti) hybride PT-MCMC 3-gramme + Sinkhorn-EM à 2 étages (1er -> 2nd ordre `j`-vectorisé, Viterbi ordre 2), anti-effondrement (`H_ratio=1,000`, `96,9 %` sur `H=4`).
- [src/voynich_novel_algos.py](src/voynich_novel_algos.py) & [tests/test_voynich_novel_algos.py](tests/test_voynich_novel_algos.py) — Solveurs super-unicité (Skip-PPMI + GW-OT, Skip-PT-MCMC + Skip-CT-EM recuit 2 phases, Alberti 4-reg, Rotor-17), automate MDL 6 couches vectorisé & générateur `G9_PseudoLing_HPYP_Automaton`.

## Expériences reproductibles (`probes/` et `experiments/`)

| Script | Objet | Résultat principal |
|---|---|---|
| [probes/phase1_raw_anomalies.py](probes/phase1_raw_anomalies.py) | Sonde brute `ZL3b-n.txt` | `14` anomalies initiales (`phase1_anomalies_out.json`) |
| [probes/phase4_kill_probes.py](probes/phase4_kill_probes.py) | Sondes tueuses rapides | Réfute le biais bifeuillet `$B` à main/section constantes (`0,8079 vs 0,8095`) |
| [experiments/exp01_copyfit_seam.py](experiments/exp01_copyfit_seam.py) | Hors-échantillon bords & étiquettes | Confirme le raccourcissement `<->` (`p=0,001`) et la chute `-y->q-` ; réfute le déclencheur largeur de `-m` et le lift étiquettes (`p=0,08–0,32`) |
| [experiments/exp02_rarity_and_boundaries.py](experiments/exp02_rarity_and_boundaries.py) | Vague 1 : rareté & anatomie `<->` (`ZL` + `IT` + `12` langues) | Écho `5,52x` (`ZL`) / `4,07x` (`IT`) sur mots rares `2..5x` ; chute `2,2–2,9x` des `e` aux bords ; `q-` après `<->` = `1,54%` (H1) |
| [experiments/exp03_layer_peeling_cryptanalysis.py](experiments/exp03_layer_peeling_cryptanalysis.py) + [probes/exp03_sa_probe.py](probes/exp03_sa_probe.py) | Vague 2 : pelage 4 couches & inertie `k/t` | Inertie `k/t` intra-ligne (`+6,65/+6,84/+3,93 pp`, nulle pour `p/f`) ; mémoire ordre 2 (`z=6,2–7,8`) ; résidu cœur `0,024–0,073 bit` non alignable sur 5 langues |
| [experiments/exp04_bimodal_scribe_benchmark.py](experiments/exp04_bimodal_scribe_benchmark.py) | Vague 3 : banc constructif (`G1–G4`, `30` tirages) | Encadre le Voynich entre `G2` (combinatoire, `core_MI=0,001–0,003`) et `G3` (latin lettres sous surface `G2`, `core_MI=0,075–0,107`), réfute `G1` (`imm_rep=4,9x`) |
| [experiments/exp05_syllable_decipherment_gate.py](experiments/exp05_syllable_decipherment_gate.py) | Vague 4 : test syllabique calibré (`12` langues) | Témoins positifs passent sur `9/12` langues (`catalan 22/32, z=23,0`), mais le Voynich échoue sur `12/12` en double validation `ZL`+`IT` |
| [experiments/exp06_unified_scribe_closure.py](experiments/exp06_unified_scribe_closure.py) | Vague 4 : clôture unifiée (`G5` vs `G6` syllabique vs `G1`) | `G6` (syllabes homophoniques plusieurs-vers-plusieurs sous surface `G5`) atteint `10/17` (`7/17` plage A, `6/17` plage B) |
| [experiments/exp07_g7_stateful_cipher_closure.py](experiments/exp07_g7_stateful_cipher_closure.py) | Vague 5 : fermeture `G7` & banc `Naibbe 2025` | `G7b` Latin Herbal (`7/17` plage, `13/17` tol20, `14/17` union B) et `G7` Bologna (`10/17` plage A) écrasent `Naibbe` (`0/17` plage, `4/17` tol20 B) |
| [experiments/exp08_homophonic_hmm_40corpora.py](experiments/exp08_homophonic_hmm_40corpora.py) + [exp08b](experiments/exp08b_survivor_key_audit.py) | Vague 6 : crible HMM `40x4` & audit fermé 32 états | `POS_CTRL_G7` passe (`lift_z=+4,58, z_fake=+7,85`) ; les `4` survivants (`armenian_heratsi`, `oldczech_herbar`, `latin_herbal`, `oldczech_hvezdarstvi`) restent strictement `<= NEG_CTRL_MARKOV_CORE` |
| [experiments/exp09_rosetta_zodiac_and_cribs.py](experiments/exp09_rosetta_zodiac_and_cribs.py) + [exp09b](experiments/exp09b_astrolabe_audit.py) | Vague 6 : Rosette, Zodiaque `&Lz` & cribs botaniques | Rosette nulle (`p=0,46/0,68`) ; chaînes horaires `&Lz` à `lag=1` (`okalar->okal->okaly`), nulle sur `lag=7/10` ; `exp09b` réfute l'astrolabe (`p=0,62`) ; cribs plantes nuls (`POS_CTRL p=0,001`) |
| [experiments/exp10_viterbi_readout_and_bounds.py](experiments/exp10_viterbi_readout_and_bounds.py) | Vague 7 : Viterbi vs apophénie & enveloppe `48` cellules | `REAL_VOYNICH` (`7–29 %`) indistinguable de `NEG_CTRL_G7_NULL` (`6–20 %`) ; `13/48` régimes détectables (`H >= 8–16` ou `null >= 25 %` sous seuil) |
| [experiments/exp11_gpu_highorder_cracker.py](experiments/exp11_gpu_highorder_cracker.py) | Vague 8 : crible GPU 3-gramme `25` langues × `2` modes × `10` flux | `POS_G7` (`+0,154..+0,278`) > `NEG_MARKOV` (`+0,121`) > Voynich (`-0,010..+0,099`) ; `NEG_G7_NULL` donne `58,81 %` de faux mots latins sous Sinkhorn |
| [experiments/exp12_recipe_templates_and_stego.py](experiments/exp12_recipe_templates_and_stego.py) | Vague 9 : recettes `$I=S` & `8` flux stégo Trithemius | `POS_CTRL_STEGO` (`+0,122/+0,131`) & `POS_CTRL_RECIPE` (`+0,226`) percent ; recettes `$I=S` (`-0,003/-0,010`) et `8` sous-flux (`S1..S8`) au niveau du nul |
| [experiments/exp13_marginalia_gloss_cribs.py](experiments/exp13_marginalia_gloss_cribs.py) | Vague 9 : marginalia `f116v`, `f66r`, `f57v`, `f17r` | Paléographie `f116v` (`0–0,056 %` lexique) & glose `oror.sheey` nulles ; **alignement cyclique significatif `f66r.16..49` ↔ `f57v.3_+Cc` (`LCS=18 vs 14,84`, `z=+3,12`, `p=0,007`)** |
| [experiments/exp14_g8_full_closure_vs_verba_ignota.py](experiments/exp14_g8_full_closure_vs_verba_ignota.py) | Vague 10 : clôture `G8` vs tables 2D vs `12` *verba ignota* | `G8_Cipher` (`12/17` B, `1,22–1,32 σ`) bat les tables physiques sans langage (`12×12 : 3,86 σ`, `24×24 : 2,50 σ`) et les `12` *verba ignota* (`2,96–6,62 σ`) |
| [experiments/exp15_super_unicity_transducer.py](experiments/exp15_super_unicity_transducer.py) | Vague 12 : frontière super-unicité (`18` cellules) & `14` corpus × `3` modes | Perce `12/18` régimes (`H=16 + 30% nuls : +0,0826, z=41,8` vs `-0,0004`) ; `strict_gate_passes = 0` sur Voynich (`Mode_GW_SkipCT`, `Alberti4`, `Rotor17`) |
| [experiments/exp16_pseudo_linguistic_grammar_induction.py](experiments/exp16_pseudo_linguistic_grammar_induction.py) | Vague 13 : automate MDL `6` couches (`24` corpus) & `G9` vs `G8b` | Voynich : `464–491` params, saut OOV `+0,34..+0,37` bit/car. (langues `-0,11..+0,13`) ; `G9` (`11/17` B, `2,45 σ`) rejoint `G8b_NorthIt` (`11/17`, `2,48 σ`) |
| [experiments/exp17_causal_bayes_discriminator.py](experiments/exp17_causal_bayes_discriminator.py) | Vague 14 : arbitrage causal orthogonal `C1`–`C4` & Bayes factor | Tranche pour la grammaire intrinsèque `G9` (`logBF = +4,52` ZL B / `+4,02` IT B ; `k_sig_99 = 20`, `C1 ≈ 0`) contre les codes super-unicité (`k_sig_99 = 0`, `logBF = -1,7..-6,6`) |

## Reproduire

```powershell
python D:/github/voynich/tests/test_voynich_lib.py
python D:/github/voynich/tests/test_voynich_hmm.py
python D:/github/voynich/tests/test_voynich_gpu_solver.py
python D:/github/voynich/tests/test_voynich_novel_algos.py
python D:/github/voynich/experiments/exp01_copyfit_seam.py
python D:/github/voynich/experiments/exp02_rarity_and_boundaries.py
python D:/github/voynich/experiments/exp03_layer_peeling_cryptanalysis.py
python D:/github/voynich/probes/exp03_sa_probe.py
python D:/github/voynich/experiments/exp04_bimodal_scribe_benchmark.py
python D:/github/voynich/experiments/exp05_syllable_decipherment_gate.py
python D:/github/voynich/experiments/exp06_unified_scribe_closure.py
python D:/github/voynich/experiments/exp07_g7_stateful_cipher_closure.py
python D:/github/voynich/experiments/exp08_homophonic_hmm_40corpora.py
python D:/github/voynich/experiments/exp08b_survivor_key_audit.py
python D:/github/voynich/experiments/exp09_rosetta_zodiac_and_cribs.py
python D:/github/voynich/experiments/exp09b_astrolabe_audit.py
python D:/github/voynich/experiments/exp10_viterbi_readout_and_bounds.py
python D:/github/voynich/experiments/exp11_gpu_highorder_cracker.py
python D:/github/voynich/experiments/exp12_recipe_templates_and_stego.py
python D:/github/voynich/experiments/exp13_marginalia_gloss_cribs.py
python D:/github/voynich/experiments/exp14_g8_full_closure_vs_verba_ignota.py
python D:/github/voynich/experiments/exp15_super_unicity_transducer.py
python D:/github/voynich/experiments/exp16_pseudo_linguistic_grammar_induction.py
python D:/github/voynich/experiments/exp17_causal_bayes_discriminator.py
```

*Attribution : les transcriptions `ZL3b-n.txt` (Zandbergen/Landini), `IT2a-n.txt` (Takahashi) et les corpus témoins conservent leurs licences d'origine (`external/voynich-research/NOTICE.md`).*
