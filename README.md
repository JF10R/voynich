# Laboratoire de Recherche Voynich (`D:/github/voynich`)

Espace reproductible pour l'étude cryptographique et structurelle du manuscrit Voynich (Beinecke MS 408), conduit sur **les deux transcriptions IVTFF (`ZL3b-n.txt` et `IT2a-n.txt`)**, la couche normalisée `tokens.tsv` et **`12` corpus historiques témoins**, après audit complet des deux dépôts de référence :
- [`Bystroushaak/lets_crack_voynich`](https://github.com/Bystroushaak/lets_crack_voynich) (cloné en lecture seule dans `external/lets_crack_voynich/`, hors images lourdes)
- [`alxbouchard/voynich-research`](https://github.com/alxbouchard/voynich-research) (cloné en lecture seule dans `external/voynich-research/`, hors archives compressées)

## Architecture et Documents Clés

- **[docs/SYNTHESE_ENIGME.md](docs/SYNTHESE_ENIGME.md)** — **Synthèse générale (`exp01`–`exp06`)** : lois établies sur `ZL` et `IT`, réfutations, bilan du banc syllabique calibré et comparaison `G1`–`G6`.
- [docs/prior_art_ledger.md](docs/prior_art_ledger.md) — Registre audité des invariants et du cimetière d'hypothèses des deux dépôts de référence.
- [docs/discovery/2026-12-14-voynich-open-loop.md](docs/discovery/2026-12-14-voynich-open-loop.md) — Rapport `/open-loop-discovery` Cycle-1 (sondes brutes, sources XVe s., tournoi par paires).
- [docs/discovery/2026-12-14-cycle2-synthesis.md](docs/discovery/2026-12-14-cycle2-synthesis.md) — Rapport `/open-loop-discovery` Cycle-2 (sur les résidus `exp01`–`exp03`).
- [src/voynich_lib.py](src/voynich_lib.py) & [tests/test_voynich_lib.py](tests/test_voynich_lib.py) — Parseur unifié `ZL3b-n`/`IT2a-n`/`tokens.tsv`, pelage morphologique en 4 couches, distance d'édition rapide et chargeur des `12` langues témoins.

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
| [experiments/exp06_unified_scribe_closure.py](experiments/exp06_unified_scribe_closure.py) | Vague 4 : clôture unifiée (`G5` vs `G6` syllabique vs `G1`) | `G6` (syllabes homophoniques plusieurs-vers-plusieurs sous surface `G5`) atteint **`10/17` (`7/17` plage A, `6/17` plage B)** et reproduit `core_MI` (`0,024`/`0,039`), hapax, creux `6..20x` et chevauchement `38 %` |

## Reproduire

```powershell
python D:/github/voynich/tests/test_voynich_lib.py
python D:/github/voynich/experiments/exp01_copyfit_seam.py
python D:/github/voynich/experiments/exp02_rarity_and_boundaries.py
python D:/github/voynich/experiments/exp03_layer_peeling_cryptanalysis.py
python D:/github/voynich/probes/exp03_sa_probe.py
python D:/github/voynich/experiments/exp04_bimodal_scribe_benchmark.py
python D:/github/voynich/experiments/exp05_syllable_decipherment_gate.py
python D:/github/voynich/experiments/exp06_unified_scribe_closure.py
```

*Attribution : les transcriptions `ZL3b-n.txt` (Zandbergen/Landini), `IT2a-n.txt` (Takahashi) et les corpus témoins conservent leurs licences d'origine (`external/voynich-research/NOTICE.md`).*
