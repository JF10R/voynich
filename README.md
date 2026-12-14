# Laboratoire de Recherche Voynich (`D:/github/voynich`)

Espace reproductible pour l'étude cryptographique et structurelle du manuscrit Voynich (Beinecke MS 408, transcription IVTFF `ZL3b-n.txt`), initialisé via le protocole `/open-loop-discovery` après audit des deux dépôts de référence :
- [`Bystroushaak/lets_crack_voynich`](https://github.com/Bystroushaak/lets_crack_voynich) (cloné en lecture seule dans `external/lets_crack_voynich/`, hors images lourdes)
- [`alxbouchard/voynich-research`](https://github.com/alxbouchard/voynich-research) (cloné en lecture seule dans `external/voynich-research/`, hors archives compressées)

## Structure du dépôt

- `docs/discovery/2026-12-14-voynich-open-loop.md` — Rapport canonique `/open-loop-discovery` (Phases 0–6 : sondes brutes à l'aveugle, sources externes du XVe s., 3 îlots isolés, grille MAP-Elites, tournoi par paires).
- `docs/prior_art_ledger.md` — Registre synthétique des invariants et des familles d'hypothèses réfutées dans `lets_crack_voynich` et `voynich-research`.
- `probes/phase1_raw_anomalies.py` → `probes/phase1_anomalies_out.json` — Sonde statistique brute sur `ZL3b-n.txt` (14 anomalies structurelles).
- `probes/phase4_kill_probes.py` → `probes/phase4_kill_results.json` — Sondes tueuses sur les maillons faibles (contrôle de main/section sur bifeuillet, couplage étiquettes, doublement `w_i == w_{i+1}`, coupures `<->` et couture).
- `experiments/exp01_copyfit_seam.py` → `experiments/exp01_results.json` — Expérience 01 hors-échantillon (pages paires vs impaires, 1 000–2 000 permutations, 4 textes témoins historiques découpés à largeur fixe).

## Ce que l'Expérience 01 (`exp01_copyfit_seam.py`) a tranché

1. **Confirmé hors-échantillon (pages paires & impaires) : raccourcissement avant dessin `<->` et effondrement de la couture :**
   - En main 1, le mot juste avant `<->` est plus court de `-0,543` car. (paires, `p = 0,001`) et `-0,544` car. (impaires, `p = 0,001`) que le milieu de la même ligne ; en main 2, `-0,945` (`p = 0,001`) et `-0,467` (`p = 0,017`).
   - Sur les lignes pleines (hors fins de paragraphe `<$>`), le dernier mot est plus court que le milieu de ligne dans **les trois mains** (`H1 : 4,455 vs 4,853` ; `H2 : 4,538 vs 4,992` ; `H3 : 4,736 vs 5,251`), contrairement aux témoins historiques découpés à 46 car./ligne (latin, tchèque, allemand : `+0,20` à `+0,27` car. ; italien : `-0,11` car.).
   - À travers `<->`, la transition `-y -> q-` chute de **`28,7 %` -> `5,6 %`** (pages paires) et **`27,6 %` -> `2,2 %`** (pages impaires), tandis que les débuts `d/y/s` doublent (`~22 % -> ~50 %`).
2. **Réfuté (`F1`, maillon faible `-m`) :** La largeur en caractères du préfixe de ligne ne prédit **pas** l'apparition de `-m` final sur les pages impaires réservées (`H1 : p = 0,585` ; `H2 : p = 0,190` ; `H3 : p = 0,845`, sens inversé). La finale `-m` fonctionne comme marqueur ordinal de fin de ligne plutôt que comme troncature d'urgence en largeur.
3. **Réfuté (`F3`, étiquettes-paragraphes) :** Sous `2 000` permutations exactes intra-(Section, Main, Langue) hors top-50, aucun groupe n'atteint `p < 0,05` (`A : p = 0,167`, `B : p = 0,139`, `C : p = 0,322`, `H : p = 0,082`, `P : p = 0,265`).

## Reproduire les calculs

```powershell
python D:/github/voynich/probes/phase1_raw_anomalies.py
python D:/github/voynich/probes/phase4_kill_probes.py
python D:/github/voynich/experiments/exp01_copyfit_seam.py
```

*Note d'attribution : les transcriptions `ZL3b-n.txt` (Zandbergen/Landini) et les corpus témoins proviennent des dépôts cités et conservent leurs licences d'origine (`external/voynich-research/NOTICE.md`).*
