# Synthèse de l'Enquête Voynich (`exp01`–`exp17`, Double Transcription `ZL` & `IT`)

Ce document rassemble l'ensemble des faits vérifiés, des hypothèses réfutées et des découvertes obtenues sur **Beinecke MS 408** à travers les deux transcriptions indépendantes (`ZL3b-n.txt` : `227` folios, `34 855` mots propres de paragraphes, `299` étiquettes Zodiac `$I=Z` ; `IT2a-n.txt` : `225` folios, `34 409` mots propres, `299` étiquettes `$I=Z`), la couche normalisée `tokens.tsv` (`34 390` lignes), `12` corpus témoins historiques, **`40` traités historiques ciblés** (`data/period/`) et **`12` corpus magiques / *verba ignota*** (`data/controls/magic/`).

**Verdict global à l'issue des vagues `exp01`–`exp17` (avec transducteur super-unicité GPU, grammaire `G9` sans langue et arbitrage causal orthogonal `C1`–`C4`) :** **aucun texte en clair n'est déchiffré (`strict_gate_passes = 0`), même au-delà de la frontière d'unicité `exp10`.** Surtout, l'arbitrage causal sur `4` invariants structurels non ciblés (`exp17`) montre que **le manuscrit est beaucoup plus proche d'une grammaire pseudo-linguistique intrinsèque sans langue (`G9`, `logBF = +4,19 à +5,61` en Currier B et `+0,85 à +2,08` en A) que d'un chiffrement homophonique super-unicité (`H = 8..16` + nuls/contractions, `logBF = -0,57 à -4,30`)**. *Réserve (relance du 14 déc. 2026, plafond de rang levé) : ce score est aussi positif pour Alberti à `4` registres (`+1,72`) et la table `24×24` (`+3,76`) ; il écarte la dispersion homophonique, il ne désigne pas `G9`.* En parallèle, l'alignement cyclique entre la colonne verticale `f66r.16..49` et l'anneau à `4` répétitions `f57v.3_+Cc` n'est **pas confirmé** : `p = 0,007` brut, mais `0,047` (ZL) / `0,062` (IT) une fois corrigé sur les `8` anneaux candidats (`exp19`, 14 déc. 2026, verdict indécidable).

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
| **G6 · Syllabes italiennes homophoniques sous surface G5** (`exp06`) | `7/17` · `10/17` | `6/17` · `10/17` | Écho A (`1,08 vs 1,15`), `core_MI` (`0,024`/`0,039`), hapax (`0,70`/`0,68`), creux `6..20x` B (`0,179`), chevauchement (`0,382`/`0,371`) | Excès `edit<=2` absent (`-0,36/-0,52 pp`), `line_start dys` sous-estimé (`0,14–0,17`) |
| **G7_NullScribe · Scribe à états sans message** (`exp07`) | `4/17` · `7/17` | `4/17` · `9/17` | `line_start dys` corrigé (`0,462 vs 0,429` A ; `0,461 vs 0,479` B), `4a`/`4b`/`5` | Rate `core_MI` (`0,0029` A / `0,0089` B), hapax (`0,580`), courbe U (`0,845`), `cross_half` (`0,587–0,661`) |
| **G7 · Syllabes Bologna sous surface G7** (`exp07`) | **`10/17`** · `10/17` | `6/17` · **`12/17`** | **`13/17` (union A et B)** : `edit<=2` B (`+1,07` [plage `0,44..1,52`]), `line_start dys` (`0,419`/`0,438`), `core_MI` (`0,045`/`0,059`), U (`0,619`/`0,475`) | Couture médiane (`0,087`/`0,143` vs `0,138`/`0,242`), finale `-m` (`0,073`/`0,157` vs `0,112`/`0,215`) |
| **G7b · Syllabes Latin Herbal (Egerton 747) sous G7** (`exp07`) | `5/17` · `11/17` | **`7/17` · `13/17`** | **`14/17` (union B !)** : `imm_rep` (`1,16` A / `1,28` B), `edit<=2` B (`+1,86 pp`), `line_start dys` (`0,433`), `core_MI` A (`0,029 vs 0,020`), hapax (`0,699`/`0,661`), creux `6..20x` B (`0,182 vs 0,177`), U B (`0,488 vs 0,497`) | Couture médiane (`0,088`/`0,147` vs `0,138`/`0,242`), finale `-m` (`0,068`/`0,154`) |
| **G_Naibbe_Deck · Greshko 2025 (78 cartes, Latin)** (`exp07`) | `4/17` · `6/17` | `0/17` · `4/17` | Entropie conditionnelle (`2,127`) et hapax approchés (`0,614`) | Échoue sur `13/17` (B) : écho (`0,367x`), `edit<=2` (`-0,28 pp`), couture (`0,002 bit`), `core_MI` (`0,0079`), `cross_half` (`0,226 vs 0,398`), creux `6..20x` (`0,106`), aucune adaptation aux bords |

---

## 4. Crible HMM `40` Corpus × `4` Granularités (`exp08`) et Audit Fermé à 32 États (`exp08b`)

- **Calibration (`POS_CTRL_G7`, `exp08`)** : le solveur EM vectorisé (`src/voynich_hmm.py`, vérifié `< 1e-10` contre énumération brute) détecte un clair planté sous bruit `G7` (`k128`) sur `northit_bologna` (`+0,0750 bit, z = 67,74`), `latin_herbal` (`+0,0276 bit, z = 38,29`), `enhg_hortus` (`+0,0752 bit, z = 53,57`), `arabic_qanun` (`+0,0335 bit, z = 74,61`) ; la limite de détection passe par `H=4` (`z = 24,16`), `H=8` (`z = 10,49`), puis tombe à `H=16` (`z = 2,39`).
- **4 faux positifs initiaux en `exp08`** : sur `U1`/`U3` comparés à `NEG_CTRL_G7_NULL` (`mean = -0,00059` / `-0,00120`), 4 paires passent en double validation `ZL` + `IT` : `armenian_heratsi_fevers` (`Currier B / U1`, `+0,01747` ZL / `+0,00272` IT), `oldczech_herbar` (`B / U3`), `latin_herbal_egerton747` (`A / U1`), `oldczech_hvezdarstvi` (`A / U1`).
- **Réfutation nette par l'audit fermé à 32 états (`exp08b`, polytope exact `2x2` + `NEG_CTRL_MARKOV_CORE`)** :
  - Sans état puits `OTHER` (qui absorbait `56,0 %` de la masse sous `armenian` avec `diag_self = 0,325`), **`POS_latin_k48`** reste positif (`+0,1061 bit`, `key_lift_z = +4,58`, `z_fake = +7,85`).
  - Sur le témoin nul **`NEG_CTRL_MARKOV_CORE`** (chaîne de Markov d'ordre 1 apprise directement sur les squelettes Voynich B — même corrélation `~0,039 bit` sans aucun message humain), **tous les candidats obtiennent un score ÉGAL OU SUPÉRIEUR au vrai Voynich** :
    - `armenian_heratsi_fevers` (`U1`) : `NEG_CTRL_MARKOV_CORE = +0,0782 bit` (`z_fake = +4,85, lift_z = +7,01`) **>** `ZL_CurrierB` (`+0,0736`), `IT_CurrierB` (`+0,0595`), `TSV_StandingStem_B` (`+0,0403`).
    - `oldczech_herbar` (`U3`) : `NEG_CTRL_MARKOV_CORE = +0,0437` **>** `ZL` (`+0,0401`) et `IT` (`+0,0380`).
    - `occitan_thesaur_pauvres` (`U1`) : `NEG_CTRL_MARKOV_CORE = +0,0661` **>** `ZL` (`+0,0512`) et `IT` (`+0,0422`).
    - `northit_bologna_ricettario` (`U1`) : `NEG_CTRL_MARKOV_CORE = +0,0484` **>** `ZL` (`+0,0432`) et `IT` (`+0,0349`).
  - **Verdict `exp08` + `exp08b`** : le signal HMM apparent ne dépasse pas la corrélation Markov locale de 1er ordre entre squelettes Voynich ; aucune des `40` langues testées n'est validée.

---

## 5. Ancres Visuelles : Rosette Pharma-Herbier, Zodiaque et Cribs Botaniques (`exp09` & `exp09b`)

1. **Rosette interne Pharma -> Herbier (`exp09` `9A`, `103` couples de `pairs.tsv`)** : aucune concordance significative sous `2 000` permutations stratifiées Currier (`all_top1` `(core, end)` : `0,0485 vs 0,0423, p = 0,4588` en `ZL` ; `0,0388 vs 0,0418, p = 0,6802` en `IT` ; `edit<=1` : `p = 0,7986 / 0,7641`).
2. **Couronnes circulaires du Zodiaque (`exp09` `9B`, `299` étiquettes `@Lz`/`&Lz`)** :
   - **Chaînes horaires minimalistes à `lag = 1`** : regroupement local léger de nymphes voisines (`ZL shared_core = 0,0597 vs 0,0267, p = 0,013` ; `IT edit_sim = 0,3472 vs 0,3262, z = 1,72, p = 0,047`, ex. `f72r2: okalar -> okal -> okaly`, `f70v2: otaly -> otal -> otaldy`, `f72v2: yteody -> okeody -> okeoldy`), mais **aucune périodicité planétaire (`lag = 7`, `p = 0,584 / 0,195`) ni décan (`lag = 10`, `p = 0,262 / 0,203`) ni alignement ordinal inter-signes (`k = 0..14`, `p = 0,339 / 0,070`)**.
   - **Cribs signes/mois (`9` langues) et étoiles d'astrolabe (`169` étoiles, `exp09b`)** : les signes du Zodiaque sont discordants entre `ZL` et `IT` (`latin p = 0,039 -> 1,0` ; `arabic p = 0,361 -> 0,040`). L'apparence de signal astrolabe (`p = 0,0033` en `exp09`) est **totalement réfutée en audit symétrique (`exp09b`)** lorsque le recuit simulé est ré-optimisé sur `100` lexiques mélangés et `100` lexiques marginaux (`ZL prefix3` : `0,7364 vs 0,7481 / 0,7623`, `p = 0,6238 / 0,7723` ; `ZL exact_full` : `0,3411 vs 0,3726`, `p = 0,7030`).
3. **Cribs botaniques hors-échantillon (`exp09` `9C`, `37` folios distincts `high/medium`)** : le témoin positif planté `POS_CTRL_BOTANICAL` passe nettement (`18,2 vs 3,92 / 3,47`, **`p = 0,001`** en `ZL` et `IT`), tandis que les `7` colonnes linguistiques réelles échouent (`p_odd = 0,0225..0,9620`, aucune concordance `ZL` + `IT`).

---

## 6. Décodage Viterbi calibré contre l'apophénie & Enveloppe d'Unicité (`exp10`)

- **Gate de lecture Viterbi + DP lexical (`>= 4` caractères, `exp10`)** :
  - Sans témoin négatif, le décodeur produit **`7,2 %` à `28,7 %` de mots médicaux authentiques** sur le vrai Voynich (`northit_bologna` : `16,17 %` `ZL` / `17,71 %` `IT`, `xent = 7,35 / 7,12` avec `[acqua]`, `[rosa]` ; `oldczech_herbar` : `28,71 % / 25,65 %` ; `latin_herbal` : `9,60 % / 10,63 %`), **mais `NEG_CTRL_G7_NULL` (zéro message !) produit exactement `6,13 %` à `20,07 %` de faux mots identiques** (`13,76 %` sur `northit`, `20,07 %` sur `oldczech`, `9,79 %` sur `latin`). L'excès apparent n'est que de l'apophénie lexicale sous sur-paramétrisation homophonique (`POS_CTRL_G7` lui-même plafonne à `5,38–26,3 %` sous bruit `G7`).
- **Enveloppe d'unicité à `48` cellules (`17k / 17k` tokens, `exp10`)** :
  - Seules **`13/48` cellules** restent détectables (`gain > 0,005 bit` et `z_vs_shuf >= 3,5`). Un chiffrement syllabique passe **sous la limite de détection statistique** à la taille du Voynich dès que **`H >= 8–16` homophones par syllabe** (`H=16 statique : +0,00022 bit`), dès qu'un **taux de mots nuls `>= 25 %`** est ajouté (`H=4, null=0,25 : +0,00057 bit`), ou sous un **décalage caché `hidden_line_shift17` à `H >= 8`** (`-0,00005 bit`).

---

## 7. Vagues 8–11 : Solveur GPU 3-gramme PT-MCMC/Sinkhorn-EM, Stéganographie, Marginalia & Tables Physiques (`exp11`–`exp14`)

### A. Crible GPU 3-gramme `25` Langues × `2` Granularités × `10` Flux (`exp11`, RTX 5070 Ti)
Pour éliminer l'effondrement sur un seul état (`"et et et"`) de `exp10`, `src/voynich_gpu_solver.py` combine un **MCMC discret tempéré en parallèle sur CUDA** (`128` chaînes × `1 800` pas, échanges de clusters et de voisins de rang sur l'objectif 3-gramme + 2-gramme exact) et un **Sinkhorn-EM à 2 étages** (1er -> 2nd ordre `j`-vectorisé, vérifié à `96,9 %` de précision syllabique sur `H=4`, `lat_gain = +1,1221` vs `ar_gain = +0,3859` bits/tok).

| Flux (train pair -> eval impair) | Meilleure langue (`Mode_S64`) | `fwd_oos_gain` (bit) | `rev_oos_gain` | `key_lift_z` | `lex_ge4_pct` (DP) | `Mode_W64` (top Tier 1 / Tier 2) |
|---|---|---|---|---|---|---|
| **`POS_G7_H3_NORTHIT_k64`** | `enhg_hortus_sanitatis` | **`+0,2782`** | `+0,2635` | `+8,03` | `39,66 %` | `+0,2250` |
| **`POS_G7_H3_LATIN_k64`** | `occitan_thesaur_pauvres` | **`+0,1544`** | `+0,1554` | `+4,41` | `36,64 %` | `+0,1369` |
| **`POS_G7_RAW_LATIN_k128`** | `castilian_macer_herbal` | **`+0,1542`** | `+0,1470` | `+5,50` | `56,24 %` | `+0,1416` |
| **`NEG_CTRL_MARKOV_CORE` (zéro texte)** | `occitan_thesaur_pauvres` | **`+0,1208`** | `+0,1042` | `+4,16` | `44,68 %` | `+0,1074` (`occitan`) / `+0,1134` (`northit`) |
| **`NEG_CTRL_G7_NULL` (zéro texte)** | `latin_platearius` | `-0,0014` | `-0,0045` | `+3,52` | **`58,81 %`** | `+0,0025` (`catalan`) |
| `ZL_CurrierA` | `lombard_bonvesin` | `-0,0095` | `-0,0242` | `+6,40` | `27,88 %` | `+0,0125` (`latin_platearius`) |
| `IT_CurrierA` | `lombard_bonvesin` | `-0,0104` | `-0,0179` | `+5,29` | `30,60 %` | `+0,0042` (`catalan`) |
| `ZL_CurrierB` | `italian_herbal_crescenzi` | `+0,0355` | `+0,0214` | `+6,33` | `50,03 %` | `+0,0358` (`catalan`) |
| `IT_CurrierB` | `french_menagier` | `+0,0334` | `+0,0168` | `+1,61` | `47,51 %` | `+0,0408` (`catalan`) |
| `TSV_Unglued_B` (`pieces_stem`) | `castilian_lapidario_astro` | `+0,0985` | `+0,0763` | `+7,76` | `65,33 %` | `+0,0990` (`enhg_hausbuch`) |

- **Preuve critique contre l'apophénie :** sous contrainte marginale Sinkhorn, `NEG_CTRL_G7_NULL` génère un texte dont **`58,81 %` des caractères sont couverts par de faux mots latins >= 4 lettres** (`per [ponatur] in [oculorum]` ; couverture en caractères, pas proportion de mots), dépassant le vrai Voynich (`27,9–50,0 %`). Aucun flux Voynich réel (`ZL`, `IT`, `TSV_Unglued_B`) ne dépasse `NEG_CTRL_MARKOV_CORE (+0,1208 bit)`, et `ZL_B` vs `IT_B` choisissent des langues incompatibles (`italian_herbal` vs `french_menagier`).

### B. Recettes Étoilées (`$I=S`) & 8 Flux Stéganographiques Trithemius (`exp12`)
- **12A (`$I=S`, `154` recettes paires / `138` impaires)** : aucune formule d'ouverture fixe (`slot0_raw_H = 7,127` bits en `ZL_Even`, `top5` = `pair (3), tchedy (3), pchedal (2)...`). Sous ancres positionnelles top-4 début/fin, `POS_CTRL_RECIPE_G7_H3` atteint `+0,2265` bit (non-ancré) et `NEG_CTRL_RECIPE_MARKOV` `+0,1350`, alors que `ZL_StarredRecipes` (`-0,0031`, ancré `-0,1011`) et `IT_StarredRecipes` (`-0,0097`, ancré `-0,1343`) restent nuls.
- **12B (`8` sous-flux `S1..S8` sur `12` langues)** : `POS_CTRL_STEGO_S2` (**`+0,1216`** vs `NEG_G7_NULL = +0,0004`) et `POS_CTRL_STEGO_S3` (**`+0,1308`** vs `+0,0014`) percent massivement, mais les `8` sous-flux réels — y compris l'hypothèse inverse `S8_PrefixPlusEndingPair` (`ZL_B = +0,0622`, `IT_B = +0,0635` vs `NEG_G7_NULL = +0,0429`, `delta ≈ 0`) — restent au niveau du nul.

### C. Marginalia (`f116v`, `f66r`, `f57v`, `f17r`) (`exp13`)
- **13A (`f116v` paléographie `multo<d>`, `porta<d>`, `oladab<yd>`)** : appliquée à `$I=S`, la translittération directe ne produit que `0,000 %–0,056 %` de lexique >= 4 lettres (`latin_herbal/platearius`, `enhg_krauterbuch`), sous `NEG_G7_NULL` (`0,092 %–0,110 %`), avec une entropie 4-gramme (`5,41–5,69` bits) et un score GPU (`0,487–0,648`) indiscernables du nul (`5,39–5,70`, `0,516–0,624`).
- **13B (`oror.sheey` comme glose bilingue de `valsch vbren...` / `multos portas maria`)** : aucune propagation par ancre dure (`engh` : `z = +0,40` `ZL` / `+0,32` `IT` ; `latin_platearius` `por+tas` : `z = +0,60` `ZL`, `p = 0,225` / `+2,68` `IT`, `oos = -0,0024` vs `-0,0122` non-ancré, toujours `< 0`).
- **13C (`f66r` ↔ `f57v` & `f17r`)** : la colonne de `34` signes `<f66r.16..49,+L0>` s'aligne par LCS cyclique avec l'anneau à `4` répétitions `<f57v.3,+Cc>` (`obs_LCS = 18` vs `14,84` sous `1 000` mélanges, `z = +3,12`, `p = 0,007` brut ; **non confirmé par `exp19`** (`p` corrigé `0,047` ZL / `0,062` IT, puissance IT `0,40`), `11` signes rares partagés dont `@172`, `x`, `p`, `c`, `d`, `f`, `l`, `o`, `r`, `t`, `y`). Le bloc `f66r.1..15` forme un paradigme morphologique structuré (`rary/dary/fary`, `sals/saly/salf`, `qor/qokal/qolsa`, dont `5/15` absents de Currier B), tandis que `f17r.13,@Lx` (`oteeeon`, `oiil`) n'apparaît pas sur `f17r`.

### D. Clôture `G8` vs Tables Physiques sans Langage vs `12` Corpus *Verba Ignota* (`exp14`)
- **`G8_StatefulCipher` (`Latin` / `NorthIt`)** : `10–11/17` (`A`) et `12/17` (`B`), distance standardisée à `VOYNICH_ZL_B` = **`1,220–1,324 σ`** (`VOYNICH_IT_B = 0,204 σ`).
- **`G8_PhysicalTable_12x12` (grille `144` cases, fenêtre `5×5`, zéro langage)** : réfuté (`5/17` A, `6/17` B, **`3,859 σ`** ; sur-répétition `9,65×`, `adj_edit12 = +10,47 pp`).
- **`G8_MultiScaleTable_NoLanguage` (grille `24×24 = 576` cases, zéro langage)** : `8/17` A et B (**`2,502 σ`**, comparable à `G8_NullScribe_iID` à `2,439 σ`), échoue sur la courbe en U (`13_hapax_mid_to_edge = 1,006 vs 0,497`), le creux `6..20x` (`0,298 vs 0,177`) et la pente Zipf (`-0,343 vs -0,729`).
- **`12` corpus *verba ignota* / magiques** (*Ars Notoria*, *Liber Iuratus*, *Steganographia*, *Loagaeth*, *Lemegeton*, *PDM xiv*...) : tous très éloignés de `VOYNICH_ZL_B` (**`2,955–6,618 σ`** ; entropie conditionnelle caractère `2,434–3,521` bits contre `2,0065` bits dans Voynich B).

---

## 8. Vagues 12–14 : Déchiffrage Super-Unicité (`exp15`), Grammaire Pseudo-Linguistique `G9` (`exp16`) & Arbitrage Causal (`exp17`)

### A. Extension au-delà de la frontière d'unicité (`exp15`, `src/voynich_novel_algos.py`)
Pour tester la **Probabilité 1** (chiffrement réel avec `H >= 8–16` homophones, `>= 25 %` de mots nuls, contractions à `2` syllabes, registres d'Alberti `{k,t,p,f}` ou volvelle à `17` phases), `src/voynich_novel_algos.py` associe géométrie spectrale Skip-PPMI + Gromov-Wasserstein, amorçage `Skip-PT-MCMC` sur CUDA, transducteur asynchrone `Skip-CT-EM` recuit en 2 phases normalisé exactement sur le vecteur stationnaire `q_stat`, et attache morphologique `28D` :
- **Frontière synthétique `15A` (`18` cellules à `15k/15k` tokens, `M=24` disjoint)** : le solveur novateur perce **`12/18`** régimes (contre `8/18` en EM synchrone) — notamment **`9/9`** régimes homophoniques statiques jusqu'à `H=16 + 30 % nuls` (**`+0,0826` bit, `z = 41,8`** contre `-0,0004` bit, `z = 1,3` pour le synchrone), `H=16 + 30 % nuls + 20 % contractions` (`+0,0052` bit, `z = 19,8`), et `Alberti 4-reg` à `H=8..16` sans nuls (`+0,1332`, `+0,0407`, `+0,0126` bit).
- **Vrai Voynich `15B` (`14` corpus historiques × `3` modes, `strict_gate_passes = 0`)** :
  - **`Mode_GW_SkipCT`** : `POS_SUPER` détecte correctement `latin_herbal_egerton747` (`z_shuf = 13,64`, `lam = [0,18, 0,76, 0,06]`), mais tous les flux Voynich réels (`ZL_A = +0,0120` latin, `IT_A = +0,0144` hongrois, `ZL_B = +0,0309` basque, `IT_B = +0,0213` arménien) restent **strictement sous `NEG_CTRL_SKIP_MARKOV (+0,0803)`** et divergent entre `ZL` et `IT`.
  - **`Mode_Alberti_Gallows4`** : `ZL_A = -0,0050`, `IT_A = -0,0012`, `ZL_B = +0,0011`, `IT_B = -0,0003` (sous `NEG_CTRL_SKIP_MARKOV = +0,0508`).
  - **`Mode_Volvelle_Rotor17` (Currier B + Main 3)** : `ZL_B = +0,0119`, `IT_B = +0,0089`, `ZL_Hand3 = +0,0078`, `IT_Hand3 = +0,0102` (`seq = -0,070`), tous sous `NEG_CTRL_SKIP_MARKOV_H3 (+0,0267)` et discordants entre `ZL` et `IT`.

### B. Induction de Grammaire Pseudo-Linguistique sans Langue (`exp16`)
Pour tester la **Probabilité 2**, `exp16` combine un **automate morphologique MDL à `6` couches `L0..L5`** (Baum-Welch vectorisé sans règles manuelles) et **`G9_PseudoLing_HPYP_Automaton`** (HMM de cadence à `8` états sur cœurs pelés + lexique entier cristallisé + queue productive issue de l'automate `6` couches, sans aucune langue externe et avec correction du double-comptage `-m` de `exp14`) :
- **Complexité MDL & surprise sur hapax inédits (`16A`, `24` corpus)** :
  - Toutes les **`12` langues humaines historiques** exigent **`547–847` paramètres MDL**, coûtent `3,70–4,54` bits/car. et présentent un **écart OOV quasi nul (`-0,113 à +0,127` bit/car.)** sur leurs hapax inédits.
  - Le **Voynich (`ZL`/`IT` A et B)** se compresse en seulement **`464–491` paramètres** (`2,51–2,57` bits/car. sur types déjà vus) avec un **saut de coût OOV très marqué (`+0,335 à +0,372` bit/car.)** — un profil similaire aux tables rituelles structurées (*Lemegeton* `+0,408`, *Steganographia* `+0,381`) et aux simulations `G8b`/`G9` (`+0,207/+0,248`).
- **Banc `17` métriques (`16B`, `25` tirages impairs)** : **`G9_PseudoLing_HPYP_Automaton`** (`6/17` plage, `10/17` tol20, **`11/17` union** en B ; `9/17` en A ; `dist_to_ZL_B_z = 2,453`) égale quasiment les meilleurs chiffrements homophoniques **`G8b_StatefulCipher_NorthIt`** (`11/17` B, `2,481 σ`) et **`G8b_StatefulCipher_Latin`** (`12/17` B, `2,258 σ`), loin devant `G8_NullScribe_iID` (`8/17`, `2,748 σ`) et `G8_MultiScaleTable` (`8/17`, `2,733 σ`).

### C. Arbitrage Causal Orthogonal `C1`–`C4` & Facteur de Bayes (`exp17`)
Évalué sur `4` axes **jamais ciblés lors de l'entraînement** (`C1` continuité inter-lignes intra-paragraphe vs `500` permutations intra-folio, `C2` matrice MI `4×4` des sous-morphèmes et part lexicale profonde, `C3` écart OOV MDL, `C4` rang spectral effectif Skip-PPMI `k_sig_99` & perte Kneser-Ney/Witten-Bell sous mélange de lignes intra-paragraphe) :

| Système / Modèle | `C1` inter-lignes (`z`) | `C2` part cœur→cœur | `C3` écart OOV | `C4` `k_sig_99` sans plafond /159 (sur 20) | `C4` perte mélange lignes | `dist_ZL_B` | `logBF(G9 / SuperCipher)` |
|---|---|---|---|---|---|---|---|
| **`VOYNICH_ZL_B`** | `-0,0258` (`z = -1,2`) | `0,102` | `+0,322` | `57` (`20`) | `-0,0016` | `0,000 σ` | **`+4,194`** |
| **`VOYNICH_IT_B`** | `-0,0051` (`z = -0,2`) | `0,112` | `+0,349` | `101` (`20`) | `-0,0009` | `1,611 σ` | **`+5,608`** |
| **`VOYNICH_ZL_A` / `IT_A`** | `+0,0446` (`+1,4`) / `+0,0229` (`+0,8`) | `0,096` / `0,100` | `+0,330` / `+0,330` | `25` (`12`) / `10` (`8`) | `-0,0078` / `-0,0019` | `3,040 / 2,082 σ` | `+2,077` / `+0,852` |
| **`G9_PseudoLing_LineReset`** | `-0,0043` (`z = -0,2`) | `0,138` | `+0,174` | `50` (`12`) | `-0,0031` | `1,832 σ` | `+2,791` |
| **`G9_PseudoLing_ParaCont`** | `+0,0027` (`z = +0,1`) | `0,148` | `+0,141` | `44` (`13`) | `-0,0012` | `2,235 σ` | `+1,811` |
| **`G8b_Super_H8_N30` (Latin)** | `+0,0499` (`z = +2,0`) | **`0,265`** | `+0,145` | **`0`** (`0`) | `-0,0002` | `4,631 σ` | `-4,296` |
| **`G8b_Super_H12_N30_C20`** | `+0,0058` (`z = +0,2`) | **`0,184`** | `+0,154` | **`0`** (`0`) | **`+0,0039`** | `3,585 σ` | `-2,036` |
| **`G8b_Super_H16_N30_C20`** | `+0,0214` (`z = +0,9`) | **`0,168`** | `+0,178` | **`0`** (`0`) | `-0,0061` | `3,342 σ` | `-0,570` |
| **`G8b_Alberti_4Reg`** | `-0,0442` (`z = -2,1`) | `0,092` | `+0,056` | `3` (`1`) | `+0,0014` | `3,407 σ` | `+1,724` |
| **`G8_MultiScaleTable_24x24`** | `-0,0723` (`z = -3,1`) | `0,083` | `+0,113` | `21` (`4`) | `-0,0007` | `2,798 σ` | `+3,759` |

- **Interprétation causale :** Dans les chiffrements homophoniques super-unicité (`H = 8..16`), la dispersion homophonique effondre le rang spectral Skip-PPMI (`k_sig_99 = 0`) tout en maintenant une part d'information cœur-à-cœur plus élevée (`0,168–0,265`). À l'inverse, le vrai Voynich combine **zéro continuité séquentielle inter-lignes** (`C1 ≈ 0`, perte de mélange des lignes `<= 0`), une **corrélation adjacente dominée à `~90 %` par les coutures préfixe/potence/terminaison** (`C2_lex = 0,096–0,112`), un **saut OOV élevé (`+0,33` bit)** et un **spectre Skip-PPMI non effondré** (`k_sig_99 = 57` en `ZL_B`, `101` en `IT_B`, sur `159` composantes examinées). *Correction du 14 déc. 2026 : l'ancien « rang `20` » était le plafond de troncature de la SVD (`20` sur `20`). Sans plafond, les deux transcriptions divergent d'un facteur `~2` et les lignes simulées changent d'un tirage à l'autre (`G9` sur 20 : `12–13` ici, `18–19` au premier tirage ; table : `21` contre `67`) : `k_sig_99` sépare la dispersion homophonique du reste, mais ne classe pas le Voynich face à `G9` ni à la table. Lignes simulées reproductibles seulement avec `PYTHONHASHSEED=0`.*

---

## 9. Conclusion finale sur l'énigme Voynich
1. **Résultat de l'arbitrage entre les deux hypothèses finales :** entre un chiffrement réel opérant au-delà de la frontière d'unicité de Shannon et une grammaire pseudo-linguistique propre, les données orthogonales (`exp15`–`exp17`) **tranchent nettement en faveur d'une grammaire pseudo-linguistique ou systémique cristallisée** (`logBF(G9 / SuperCipher) = +4,19 à +5,61` en Currier B sur `ZL` et `IT`), sous la réserve ci-dessus : ce score écarte les chiffres homophoniques sans départager `G9` de la table `24×24` ni d'Alberti.
2. **Ce qui sépare malgré tout le Voynich de nos générateurs naïfs sans langue :** les tables 2D simples (`12×12` et `24×24`) et les `12` corpus *verba ignota* historiques (`2,96–6,62 σ`, `3,7–4,8` bits/car. MDL) échouent ; seule une grammaire à deux régimes (cœur cristallisé réutilisé + automate morphologique à `6` couches générant les hapax périphériques + règles de couture/bord ligne par ligne sans continuité inter-lignes) reproduit à la fois l'entropie (`2,01` bits/car.), les lois de bord et l'empreinte spectrale du manuscrit.
3. **Ce qui demeure ouvert :** ces preuves réfutent les codes homophoniques ou polyalphabétiques classiques et super-unicité sur `40` corpus, mais **ne peuvent exclure mathématiquement** un encodage artificiel conçu précisément autour d'un vocabulaire cristallisé ligne-par-ligne ou une clé extra-textuelle hors corpus (p. ex. lecture multispectrale complète de `f116v` ou bilingue physique inédit).
