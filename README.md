# Laboratoire de Recherche Voynich (`D:/github/voynich`)

Espace reproductible pour l'étude cryptographique et structurelle du manuscrit Voynich (Beinecke MS 408), conduit sur **les deux transcriptions IVTFF (`ZL3b-n.txt` et `IT2a-n.txt`)**, la couche normalisée `tokens.tsv` et **`12` corpus historiques témoins**, après audit complet des deux dépôts de référence :
- [`Bystroushaak/lets_crack_voynich`](https://github.com/Bystroushaak/lets_crack_voynich) (cloné en lecture seule dans `external/lets_crack_voynich/`, hors images lourdes)
- [`alxbouchard/voynich-research`](https://github.com/alxbouchard/voynich-research) (cloné en lecture seule dans `external/voynich-research/`, hors archives compressées)

## Architecture et Documents Clés

- **[docs/SYNTHESE_ENIGME.md](docs/SYNTHESE_ENIGME.md)** — **Synthèse générale de l'enquête (`exp01`–`exp04`)** : lois établies sur `ZL` et `IT`, réfutations, encadrement `G2 < Voynich < G3`.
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
| [experiments/exp03_layer_peeling_cryptanalysis.py](experiments/exp03_layer_peeling_cryptanalysis.py) + [probes/exp03_sa_probe.py](probes/exp03_sa_probe.py) | Vague 2 : pelage 4 couches & inertie `k/t` | Inertie `k/t` intra-ligne (`+6,65/+6,84/+3,93 pp`, nulle pour `p/f`) ; mémoire ordre 2 (`z=6,2–7,8`) ; résidu cœur `0,024–0,073 bit` non alignable sur 5 langues (`-0,10 à -0,29 bit`) |
| [experiments/exp04_bimodal_scribe_benchmark.py](experiments/exp04_bimodal_scribe_benchmark.py) | Vague 3 : banc constructif (`30` tirages × `4` modèles × `14` critères, A & B) | Encadre le Voynich entre `G2` (combinatoire sans copie, `core_MI=0,001–0,003`) et `G3` (latin réel sous surface `G2`, `core_MI=0,075–0,107`, `imm_rep=0,45x`), tout en réfutant `G1` (`imm_rep=4,9x`) |

## Reproduire

```powershell
python D:/github/voynich/tests/test_voynich_lib.py
python D:/github/voynich/experiments/exp01_copyfit_seam.py
python D:/github/voynich/experiments/exp02_rarity_and_boundaries.py
python D:/github/voynich/experiments/exp03_layer_peeling_cryptanalysis.py
python D:/github/voynich/probes/exp03_sa_probe.py
python D:/github/voynich/experiments/exp04_bimodal_scribe_benchmark.py
```

*Attribution : les transcriptions `ZL3b-n.txt` (Zandbergen/Landini), `IT2a-n.txt` (Takahashi) et les corpus témoins conservent leurs licences d'origine (`external/voynich-research/NOTICE.md`).*
