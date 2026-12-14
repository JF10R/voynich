# Découverte Ouverte sur le Manuscrit Voynich (MS 408)

## 1. Cible, Liaisons et Invariants Durs
- **Cible & Métrique** : Maximiser le gain prédictif hors-échantillon (`bits/mot`, `bits/caractère` ou `p` de permutation `< 0,001`) sur cahiers réservés face aux contrôles mélangés et corpus du XVe s.
- **Goulot d'étranglement** : Degrés de liberté (risque de sur-ajustement) et charge cognitive humaine (`<= 3` opérations mémoire/table par mot à la plume, 1404–1438).
- **Primitive dominante bannie (Îlot B)** : Chiffrement linéaire 1D flux-vers-flux ou générateur markovien pur sur prose continue.
- **Surface de sonde & Passif** : `external/lets_crack_voynich/data/ZL3b-n.txt` ; passif (`DECOUVERTES.md`, `research/*`, `DIVNE.md`, `VLASTNOSTI.md`, `PISARI.md`) lu uniquement en Phase 4.

## 2. Chocs Exogènes et Porte de Surprise
**Sondes brutes (`probes/phase1_raw_anomalies.py` sur `38 710` mots propres, `227` folios)** :
- `A1` (`758` coupures `<->`) : mot *avant* dessin plus court (`4,308` car. vs `4,962` milieu ; `measured: phase1`), mot *après* (`4,869`) décalé (`0,1316`–`0,1873 bit` ; `5,82 %` collables).
- `A2` (`10` fins droites `=Pt`, `5` folios) : `2,2` mots/ligne, plus longs (`5,409` car.), `27,27 %` exclusifs (`measured: phase1`).
- `A3` (`224` paires même bifeuillet vs `68` adjacentes) : cosinus `0,7999` vs `0,7346` en brut (`measured: phase1`).
- `A4` (étiquette dans paragraphe) : lift `3,33x` (`A`), `2,40x` (`C`), `2,00x` (`H`) vs `1,06x` (`B`), `1,07x` (`P`) (`measured: phase1`).
- `A5` (position ligne & mains) : longueur `5,426 -> 4,955 -> 4,682` ; main 1 plate (`4,642` vs `4,657`), mains 2/3/5 raccourcissent ; `-m` final `15,48 %` vs `0,95 %` (`16x`) (`measured: phase1`).
- `A6–A7` : `~8,3/1000` répétitions `w_i == w_{i+1}`, `1` seul 4-gramme multi-pages ; `89` codes `@NNN;` (`182` occ.).
**Sources externes (hors domaine)** : nomenclateurs de Tranchedino ~1475 (`homophones`, `nuls`), tables de *gradus*/volvelles d'Arnau de Vilanova, mnémoniques syllabiques *Cisiojanus*/*Barbara Celarent* et tachygraphie de *reportatio*.

**Porte de Surprise — Verdict : PASSE (4 contradictions empiriques majeures mesurées)** :
1. **A3 réfutée par contrôle de main/section (`probe_1`)** : à main, section et langue constantes, le bifeuillet non adjacent (`0,8079`) ne dépasse plus la page adjacente (`0,8095`) (`measured: phase4_kill_probes.py`).
2. **Effondrement asymétrique de la couture à `<->` (`probe_4`)** : après `-y`, `q-` chute de `28,17 %` (ligne continue) et `14,26 %` (saut de ligne) à **`4,18 %`** (`14/335`) après un dessin `<->`, avec perte de `87 %` de la couture (`0,1946 -> 0,0256 bit`, `0,0081` en main 1) (`measured: phase4_kill_probes.py`).
3. **Paradoxe main 1 (`probe_4`)** : la main 1 ne raccourcit pas en fin de ligne (`4,779` vs `4,720`), mais raccourcit nettement avant un dessin `<->` (`4,297`, `n=518`) (`measured: phase4_kill_probes.py`).
4. **Répétition `w_i == w_{i+1}` (`probe_3`)** : neutre en herbiers/pharma (`1,02–1,20x`), mais élevée à `1,619x` en recettes `S` et `1,899x` en `C` contre `0,00x` en prose latine/italienne (`measured: phase4_kill_probes.py`).

## 3. Grille de Niches (9 cellules survivantes pré-audit)
| Cellule (Mécanisme × Portée) | Signature 4-uplet | Mécanisme en 1 phrase simple | État État de l'art | Preuve |
| :--- | :--- | :--- | :--- | :--- |
| **F1 · Mise en page × Ligne/Dessin** | Contrainte spatiale × Scribe × Raccourci + réinitialisation × 758 coupures | Les scribes raccourcissent les mots devant l'encre des dessins et les marges droites (mains 2/3/5), cassant la liaison entre mots. | Étend `reperes-du-copiste` et `konec_radku_m` | `measured` (`probe_4`) |
| **F2 · Habitude locale × Mot/Bord** | Chaînage 2-signes × Mémoire 1-mot × Copie locale + bords × 38 710 mots | Le scribe enchaîne deux signes par habitude et ajuste le début d'après la fin précédente, sauf aux bords de ligne et de dessin. | Raffine `fabrication` v4 (`7/13` écarts) | `measured` (`probe_5`) |
| **F3 · Couplage visuel × Folio/Section** | Division du travail × Copiste/Illustrateur × Étiquettes locales vs pool × 227 folios | Les sections astronomique, cosmologique et herbiers lient leurs étiquettes à leur propre page, alors que bains et pharmacie puisent dans un stock commun. | Nuance `Phase 14` et `etiquettes-et-objets` | `measured` (`probe_2`) |
| *M3 · Chiffre par bifeuillet* | Homophones × Atelier × Rotation par bifeuillet × 224 paires | Un chiffre changeant de table à chaque bifeuillet physique expliquerait les similitudes de feuillets. | **Tué** (`I209`, `probe_1`) | `measured` |
| *M5 · Registre par rang* | Grille positionnelle × Compilateur × Index par rang de ligne × 5 385 loci | La position ordinale du mot dans la ligne coderait un calendrier ou une règle logique. | **Tué** (`listes-et-nombres`, `grille`) | `reported` |
| *M7 · Extrait médical latin* | Abréviation télégraphique × Compilateur × Souches sans syntaxe × 38 710 mots | Des traités médicaux latins ou italiens dépouillés de leurs mots-outils donneraient ces groupes. | **Tué** (`2026-12-16-repertoire`, `probe_3`) | `measured` |
| *M8 · Doses géométriques* | Degrés galéniques × Apothicaire × Doublement adjacent × Herbiers/Pharma | Répéter deux fois le même mot noterait un doublement de dose médicinale en herbiers et pharmacie. | **Tué** (`probe_3` : `1,17–1,20x` en H/P) | `measured` |

## 4. Finalistes du Tournoi par Paires (Top 3)

### Finaliste 1 (Vainqueur du tournoi) : Ajustement spatial aux dessins/marges et rupture de couture (`F1`)
- **Mécanisme & Différence** : En approchant d'un dessin (`<->`) ou de la marge droite, les scribes sélectionnent ou tronquent vers des mots brefs et redémarrent à neuf après le dessin. Contrairement aux deux dépôts qui traitent `-m`, `<->` et la couture séparément, `F1` prédit un **couplage mécanique unifié** entre largeur disponible, contraction et rupture de couture.
- **Hypothèses atomiques & sonde sur le maillon faible** :
  1. Le raccourcissement avant `<->` n'est pas un biais de section/main 1 (`probe_4` : survit en main 1 `-0,42` et main 2 `-0,85` car.).
  2. La coupure `<->` brise la transition de fin vers début de mot (`probe_4` : `-y -> q-` tombe à `4,18 %`).
  3. **Maillon faible** : La finale `-m` (mains 2/3) est déclenchée par l'encombrement horizontal accumulé sur la ligne (pas un choix lexical fixe), et non imitée par simple retour à la ligne de prose (`exp01` à lancer).
- **Contrat de survie** : Métrique : `p < 0,001` sur cahiers impairs pour raccourcissement pré-`<->`, chute `-y -> q-`, et prédiction de `-m` par longueur en caractères des mots précédents ; rayon : scripts `probes/`/`experiments/` en lecture seule ; date d'arrêt : fin d'`exp01` ; test tueur : si les lignes à préfixe large en caractères n'élèvent pas `-m` hors-échantillon.

### Finaliste 2 : Générateur à mémoire locale de 2 signes et réinitialisation aux bords (`F2`)
- **Mécanisme & Différence** : Prolonge le modèle `fabrication` v4 de Bouchard (`1,90 bit/caractère` hors-échantillon en `probe_5`) en imposant des coupures explicites aux dessins `<->` et une compression conditionnée par la largeur de ligne.
- **Maillon faible** : Peut reproduire les statistiques moyennes sans expliquer pourquoi les recettes `S` atteignent `1,62x` de doublons immédiats ni si les formes rares sont sémantiques ; testé après `F1`.

### Finaliste 3 : Couplage étiquette-paragraphe stratifié par section (`F3`)
- **Mécanisme & Différence** : Hors les 50 mots les plus fréquents et à main/langue identiques, les étiquettes des sections `A` (`4,0x`) et `H` (`6,0x`) reviennent sur leur propre folio plus que sur les autres folios, contrairement à `B` (`1,39x`) et `P` (`1,21x`).
- **Maillon faible** : Effectif réduit (`12` étiquettes en `H`, `61` en `A`) ; une permutation exacte intra-groupe (`exp01`) peut tuer ce signal si `p >= 0,01`.

**Duel par paires** : `F1` bat `F2` (explique les asymétries locales de main 1 et `<->` avec `<= 3` paramètres physiques vs `43+` réglages) et bat `F3` (`n = 758` coupures et `~4 600` lignes vs `12–61` étiquettes ; coût de test tueur quasi nul).

## 5. Doublons Lexicaux Fusionnés et Éliminations Précoces
- **Fusion M1 (`A1+A5+B2+C3+C5 -> F1`)** : 5 candidats décrivaient l'association feuille/marge/contraction `-m` sous des jargons différents ; fusionnés en `1` mécanisme puis scindés par `probe_1` (volet bifeuillet tué, volet obstacle/marge conservé).
- **Fusion M2 (`B1+B5`)** : vecteurs à 3 cases (apothicaire vs guilde) fusionnés en une seule notation à 3 emplacements ; non retenue dans le Top 3 faute de pouvoir dépasser la chaîne 2-signes (`research/2026-12-21-formation-des-mots`).
- **Éliminations précoces** : `M3`, `M5`, `M7`, `M8` éliminés avant tournoi par `prior_art_ledger.md` et `probe_1`/`probe_3`.

## 6. Prochaine Étape à Gain d'Information Maximal
Exécuter **`experiments/exp01_copyfit_seam.py`** sur cahiers pairs/impairs, permutations intra-ligne et 4 textes témoins du XVe s. découpés à largeur fixe (`latin_caesar`, `italian_boccaccio`, `czech_dalimil`, `german_ackermann`) afin de trancher : (1) l'encombrement horizontal prédit-il `-m` hors-échantillon ? (2) le saut `<->` détruit-il la couture par simple insertion d'initiale ou par vraie frontière d'unité ? (3) le lift `A/H` de `F3` survit-il à `2 000` permutations ?
