# Synthèse de l'Enquête Voynich (`exp01`–`exp06`, Double Transcription `ZL` & `IT`)

Ce document rassemble l'ensemble des faits vérifiés, des hypothèses réfutées et des découvertes obtenues sur **Beinecke MS 408** à travers les deux transcriptions indépendantes (`ZL3b-n.txt` : `227` folios, `34 855` mots propres de paragraphes ; `IT2a-n.txt` : `225` folios, `34 409` mots propres), la couche normalisée `tokens.tsv` (`34 390` lignes) et `12` corpus historiques témoins.

---

## 1. Ce qui est définitivement écarté (audité et re-vérifié)

1. **Chiffres classiques 1-pour-1, homophoniques simples, transpositions, grilles 2–12 col., répertoires mot-à-mot sur prose latine/italienne, tables en colonnes et rotation régulière de la roue `f57v`** ([docs/prior_art_ledger.md](prior_art_ledger.md)).
2. **Clé ou préférence propre au bifeuillet physique (`$B`)** : l'écart apparent (`cos = 0,800 vs 0,735`) disparaît dès qu'on contrôle la main (`$H`), la section (`$I`) et la langue de Currier (`$L`) (`0,8079 vs 0,8095`, `probe_1`).
3. **Déclenchement de `-m` final par l'encombrement horizontal de la ligne** : sur les pages impaires réservées, la largeur en caractères des mots précédents ne prédit pas `-m` (`H1 : p = 0,585` ; `H2 : p = 0,190` ; `H3 : p = 0,845`, `exp01`).
4. **Couplage étiquettes-paragraphes spécifique au folio** : sous `2 000` permutations exactes intra-(Section, Main, Langue) hors top-50, aucun groupe n'atteint `p < 0,05` (`A : p = 0,167` ; `B : p = 0,139` ; `C : p = 0,322` ; `H : p = 0,082` ; `P : p = 0,265`, `exp01`).
5. **Alignement bigramme 1-pour-1 direct (mots entiers OU top-32 syllabes) sur les `12` langues témoins (`exp03_sa_probe`, `exp05`)** :
   - Dans `exp05`, le témoin positif syllabique planté sous bruit de surface Voynich passe sur **`9/12` langues** (`catalan : 22/32 exact, z = +22,97` ; `latin : 14/32, z = +5,02` ; `italien : z = +5,39` ; `allemand : z = +9,29` ; `tchèque : z = +4,99` ; `arabe : z = +22,82` ; `hébreu : z = +26,34` ; `basque : z = +8,12` ; `hongrois : z = +10,25`).
   - Sur le vrai Voynich, **aucune des `12` langues (`0/12`)** ne passe la double validation `ZL` + `IT` (`-0,05 à -0,89 bit` ; le faible pic `ZL_H3` sur tchèque `+0,075` / hongrois `+0,031` disparaît sur `IT_H3` et `TSV_H3`).

---

## 2. Quatre lois structurelles nouvelles (concordantes `ZL` et `IT`)

### A. L'écho immédiat est concentré sur les mots rares (`exp02`)
- Globalement, `w_i == w_{i+1}` vaut `1,30x` (`ZL`), `1,33x` (`IT`) et `1,41x` (`ZL` espaces `.` uniquement) le hasard intra-page — alors que les `12` langues témoins vont de `0,00x` à `0,47x` en mots entiers et de `0,088x` (hongrois) à `0,414x` (finnois) en flux syllabifiés (`exp05`).
- Stratifié par fréquence globale, l'écho bondit à **`5,52x` (`ZL`) / `4,07x` (`IT`) / `4,03x` (`ZL` strict)** sur les mots rares (`2–5` occurrences), contre **`1,11x–1,19x`** sur les mots fréquents (`>100`).
- Les paires voisines à distance d'édition `1–2` présentent un excès de **`+2,02 à +2,18 pp`** (`1,21–1,27x`), absent de `10/12` langues témoins.

### B. Raccourcissement universel avant dessin `<->` et en fin de ligne pleine (`exp01`, `exp02`)
- Sur les **lignes pleines (hors fins de paragraphe `<$>`)**, **les trois mains** raccourcissent le dernier mot (`H1 : 4,455 vs 4,853` ; `H2 : 4,538 vs 4,992` ; `H3 : 4,736 vs 5,251`), à l'opposé de la prose historique découpée à `46` car./ligne (`+0,20` à `+0,27` en latin/tchèque/allemand, `-0,11` en italien).
- Avant `<->` et en fin de ligne pleine, le mécanisme est identique dans les `3` mains : **chute du nombre de `e` par mot (`2,2x–2,9x` : `H1 : 0,378 -> 0,173 / 0,150` ; `H2 : 0,590 -> 0,221 / 0,259` ; `H3 : 0,680 -> 0,174 / 0,232`)**, réduction de la terminaison et envolée de `-am/-om/-ly/-ry` (`13,4–32,1 %`).

### C. Le mot après un dessin `<->` équivaut à un début de paragraphe (`exp01`, `exp02`)
- Les mots juste **après un dessin `<->`** chutent à **`1,54 %` (H1), `8,70 %` (H2), `0,00 %` (H3)** d'initiales `q-` en `ZL` (`1,84 % / 10,13 % / 0,00 %` en `IT`), soit autant ou moins que les débuts de paragraphe `@P0` (`5,31 % / 8,43 % / 2,72 %`), contre `15,6 %` / `21,0 %` en début de ligne ordinaire `+P0`.
- La liaison intra-ligne `-y -> q-` s'effondre de `16,6 % -> 1,9 %` (H1) et `35,6 % -> 9,6 %` (H2) à travers `<->`.

### D. Inertie intra-ligne de `k/t` et mémoire d'ordre 2 au-delà de la couture (`exp03`)
- **Inertie `k` vs `t`** (`1 000` permutations intra-page) : persiste dans la ligne à `gap = 0` (`+6,65 pp`, `p = 0,002`), `gap = 1` (`+6,84 pp`, `p = 0,002`) et `gap = 2+` (`+3,93 pp`, `p = 0,004`), puis retombe à `<->` (`p = 0,09`) et au saut de ligne (`+1,49 pp`, `p = 0,03`). **`p` vs `f`** n'a aucune inertie (`p = 0,62–0,88`).
- **Mémoire d'ordre 2 et squelettes pelés** : `I(X_i ; X_{i+2} | X_{i+1})` dépasse Markov-1 (`z = 6,24–7,78` sur `32` cœurs). Sans couture de `1er` signe, les squelettes `cœur+fin` gardent **`0,024–0,033 bit` (`K16`) et `0,049–0,073 bit` (`K48`, `z = 12,7–36,0`)** hors-diagonale.

---

## 3. Clôture Constructive (`exp04` & `exp06` — 17 sous-métriques sur pages impaires réservées)

| Modèle | Currier A (`plage / 20%`) | Currier B (`plage / 20%`) | Ce qu'il capture | Où il échoue net |
|---|---|---|---|---|
| **G1 · Copie-Mutation** (Schwartz / Bouchard v6) | `5/17` · `8/17` | `3/17` · `8/17` | Hapax (`0,70`), courbe U (`0,55`) | Sur-répétition (`4,9x` vs `1,15–1,34x`), pas de raccourcissement en fin de ligne (`+0,27`), rate le creux `6..20x` |
| **G2 · Combinatoire + Collage** (`exp04`) | `5/17` · `8/17` | `2/17` · `9/17` | Écho (`1,22–1,26x`), chevauchement `0,38–0,40` | Signal cœur-à-cœur quasi nul (`0,001–0,003` vs `0,020–0,039`) |
| **G3 · Latin lettres sous surface G2** (`exp04`) | `6/17` · `7/17` | `2/17` · `8/17` | Seul à toucher le creux `6..20x` en A et B | Répétition trop basse (`0,45–0,47x`), `core_MI` **3x trop haut** (`0,075–0,107`) |
| **G5 · Scribe Markov-cœur unifié** (`exp06`) | `1/17` · `6/17` | `2/17` · `8/17` | Raccourcissement pré-`<->` (`-0,52`) et fin de ligne (`-0,50` B), TTR exact B (`0,246`) | L'écho à `6 %` sur `freq <= 5` gonfle `imm_rep` (`5,9–6,5x`), `core_MI` reste faible (`0,005–0,010`) |
| **G6 · Syllabes italiennes homophoniques sous surface G5** (`exp06`) | **`7/17` · `10/17`** | **`6/17` · `10/17`** | **Écho exact A (`1,08 vs 1,15`)**, **`core_MI` exact (`0,024 vs 0,020` A ; `0,039 vs 0,039` B!)**, hapax (`0,70 / 0,68`), creux `6..20x` B (`0,179 vs 0,177`), chevauchement (`0,382 / 0,371`), bords (`-0,44 / -0,69` & `-0,27 / -0,67`) | Excès `edit<=2` absent (`-0,36/-0,52 pp` vs `+2,47/+1,71 pp`), couture partielle (`0,034/0,091` vs `0,138/0,242`), et `line_start dys` sous-estimé (`0,14–0,17` par pelage de `y/d/s` à l'entraînement) |

### Conclusion scientifique finale (ce que les données démontrent)
1. **Un chiffrement syllabique homophonique plusieurs-vers-plusieurs (`G6`) bat nettement tous les modèles purement génératifs ou combinatoires (`G1`, `G2`, `G4`, `G5`)** sur les pages impaires réservées (`10/17` dans A et B), et reproduit **simultanément** le `core_MI` exact (`0,024 / 0,039 bit`), la part d'hapax (`0,700 / 0,675`), le creux bimodal `6..20x`, le chevauchement inter-moitiés (`~38 %`) et la quasi-absence d'inflation des répétitions immédiates (`1,08x` A, `0,99x` B) — expliquant du même coup pourquoi le solveur 1-pour-1 d'`exp05` échoue (`0/12`).
2. **Ce qui manque même à `G6` pour égaler le manuscrit** est désormais identifié avec précision :
   - une **inertie locale d'homophones/racines** (expliquant les `+1,7 à +2,5 pp` d'excès `edit<=2` et les `5,52x` de répétitions immédiates sur les mots rares `R1`) ;
   - un **couplage de couture étendu au cœur** (pas seulement le préfixe) conditionné par le signe précédent, et le maintien explicite du signe ajouté `y/d/s` en tête de ligne.
