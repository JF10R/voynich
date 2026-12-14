# Synthèse de l'Enquête Voynich (`exp01`–`exp04`, Double Transcription `ZL` & `IT`)

Ce document rassemble l'ensemble des faits vérifiés, des hypothèses réfutées et des découvertes originales obtenues sur **Beinecke MS 408** à travers les deux transcriptions indépendantes (`ZL3b-n.txt` : `227` folios, `34 855` mots propres de paragraphes ; `IT2a-n.txt` : `225` folios, `34 409` mots propres), la couche normalisée `tokens.tsv` (`34 390` lignes) et `12` corpus historiques témoins.

---

## 1. Ce qui est définitivement écarté (audité et re-vérifié)

1. **Chiffres classiques 1-pour-1, homophoniques simples, transpositions, grilles 2–12 col., répertoires mot-à-mot sur prose latine/italienne, tables en colonnes et rotation régulière de la roue `f57v`** (voir [docs/prior_art_ledger.md](prior_art_ledger.md)).
2. **Clé ou préférence propre au bifeuillet physique (`$B`)** : l'écart apparent (`cos = 0,800 vs 0,735`) disparaît intégralement dès qu'on contrôle la main (`$H`), la section (`$I`) et la langue de Currier (`$L`) (`0,8079 vs 0,8095` dans `exp01` / `probe_1`).
3. **Déclenchement de `-m` final par l'encombrement horizontal de la ligne** : sur les pages impaires réservées, la largeur en caractères des mots précédents ne prédit pas `-m` (`H1 : p = 0,585` ; `H2 : p = 0,190` ; `H3 : p = 0,845`, `exp01`).
4. **Couplage étiquettes-paragraphes spécifique au folio** : sous `2 000` permutations exactes intra-(Section, Main, Langue) hors top-50, aucun groupe n'atteint `p < 0,05` (`A : p = 0,167` ; `B : p = 0,139` ; `C : p = 0,322` ; `H : p = 0,082` ; `P : p = 0,265`, `exp01`).
5. **Alignement direct de bigrammes des squelettes pelés sur les langues naturelles** : malgré un signal hors-diagonale fort (`0,024–0,073 bit`), le recuit simulé hors-échantillon vers l'italien, l'occitan, le catalan, le latin et le basque obtient `-0,10 à -0,29 bit` (pire que sur cible mélangée, `exp03_sa_probe`).

---

## 2. Quatre lois structurelles nouvelles (concordantes `ZL` et `IT`)

### A. L'écho immédiat est concentré sur les mots rares (`exp02`)
- Globalement, `w_i == w_{i+1}` vaut `1,30x` (`ZL`), `1,33x` (`IT`) et `1,41x` (`ZL` espaces certains `.` uniquement) le hasard intra-page — alors que les `12` langues témoins vont de `0,00x` (latin) à `0,47x` (finnois).
- Stratifié par fréquence globale, l'écho bondit à **`5,52x` (`ZL`) / `4,07x` (`IT`) / `4,03x` (`ZL` strict)** sur les mots rares (`2–5` occurrences), contre seulement **`1,11x–1,19x`** sur les mots fréquents (`>100`).
- Les paires voisines à distance d'édition `1–2` présentent un excès de **`+2,02 à +2,18 pp`** (`1,21–1,27x` le hasard intra-page), absent de `10/12` langues témoins (seuls l'allemand `+1,78 pp` et le tchèque `+0,53 pp` sont positifs par morphologie).

### B. Raccourcissement universel avant dessin `<->` et en fin de ligne pleine (`exp01`, `exp02`)
- Contrairement à l'impression brute sur toutes lignes mélangées, lorsque l'on isole les **lignes pleines (hors fins de paragraphe `<$>`)**, **les trois mains** raccourcissent le dernier mot (`H1 : 4,455 vs 4,853` ; `H2 : 4,538 vs 4,992` ; `H3 : 4,736 vs 5,251`), à l'opposé de la prose historique découpée à `46` car./ligne (latin `+0,21`, tchèque `+0,20`, allemand `+0,27`, italien `-0,11`).
- Aux deux frontières (avant `<->` et en fin de ligne pleine), le mécanisme morphologique est identique dans les trois mains : **effondrement du nombre de `e` par mot (`2,2x–2,9x` : `H1 : 0,378 -> 0,173 / 0,150` ; `H2 : 0,590 -> 0,221 / 0,259` ; `H3 : 0,680 -> 0,174 / 0,232`)**, réduction de la terminaison et envolée de `-am/-om/-ly/-ry` (`13,4–32,1 %`).

### C. Le mot après un dessin `<->` équivaut à un début de paragraphe (`exp01`, `exp02`)
- Alors que les débuts de ligne ordinaires (`+P0`) commencent souvent par `q-` (`15,6 %` en H1, `21,0 %` en H2), les mots juste **après un dessin `<->`** tombent à **`1,54 %` (H1), `8,70 %` (H2), `0,00 %` (H3)** en `ZL` (`1,84 % / 10,13 % / 0,00 %` en `IT`) — soit autant ou moins que les débuts de paragraphe `@P0` (`5,31 % / 8,43 % / 2,72 %`).
- La liaison intra-ligne `-y -> q-` s'effondre de `16,6 % -> 1,9 %` (H1) et `35,6 % -> 9,6 %` (H2) à travers `<->`. Le scribe réinitialise le segment après chaque obstacle visuel.

### D. Inertie intra-ligne de `k/t` et mémoire d'ordre 2 au-delà de la couture (`exp03`)
- **Inertie `k` vs `t`** (contre `1 000` permutations intra-page) : persiste fortement dans la même ligne à `gap = 0` (`+6,65 pp`, `p = 0,002`), `gap = 1` (`+6,84 pp`, `p = 0,002`) et `gap = 2+` (`+3,93 pp`, `p = 0,004`), puis retombe à travers `<->` (`p = 0,09`) et au saut de ligne (`+1,49 pp`, `p = 0,03`). À l'inverse, **`p` vs `f`** n'a aucune inertie (`-0,8 à -3,5 pp`, `p = 0,62–0,88`).
- **Mémoire d'ordre 2 et squelettes pelés** : `I(X_i ; X_{i+2} | X_{i+1})` dépasse Markov-1 dans toutes les mains (`z = 6,24–7,78` sur `32` cœurs). Une fois la couture de `1er` signe neutralisée par stratification, les squelettes `cœur+fin` conservent **`0,024–0,033 bit` (`K16`) et `0,049–0,073 bit` (`K48`, `z = 12,7–36,0`)** de structure hors-diagonale.

---

## 3. Verdict du Banc Constructif à 14 Critères (`exp04` — 30 tirages sur pages impaires)

| Modèle | Currier A (`plage / 20%`) | Currier B (`plage / 20%`) | Ce qu'il réussit | Où il échoue net |
|---|---|---|---|---|
| **G1 · Copie-Mutation** (Schwartz / Bouchard v6) | `5/17` · `8/17` | `3/17` · `8/17` | Part d'hapax (`0,70`), courbe U (`0,55`) | Explose l'écho immédiat (`4,9x` vs `1,15–1,34x`), couture trop faible (`0,03 bit`), aucun raccourcissement en fin de ligne (`+0,27`), rate le creux `6..20x` (`0,355` A / `0,100` B) |
| **G2 · Combinatoire + Collage** (0 copie de mots) | `5/17` · `8/17` | `2/17` · `9/17` | Écho exact (`1,26x` A, `1,22x` B), chevauchement inter-moitiés (`0,398` A, `0,380` B), chute `-y->q-` après `<->` | Signal cœur-à-cœur quasi nul (`0,001–0,003 bit` vs `0,020–0,036`), trop d'hapax en milieu de ligne (`0,74–0,83` vs `0,50–0,58`), couture partielle (`0,04–0,11` vs `0,14–0,24`) |
| **G3 · Latin réel sous surface G2** (chiffre homophonique) | `6/17` · `7/17` | `2/17` · `8/17` | Seul modèle à toucher le **creux bimodal `6..20x` dans A ET B** (`0,230` vs `0,227` ; `0,191` vs `0,177`) + chevauchement `0,393` | Répétition immédiate trop basse (`0,45–0,47x` vs `1,15–1,34x`), signal cœur-à-cœur **3x trop élevé** (`0,075–0,107 bit` vs `0,020–0,036`) |
| **G4 · Combinatoire + Cache 2 emplacements** | `6/17` · `6/17` | `1/17` · `7/17` | TTR exact en A (`0,344 vs 0,348`), chevauchement `0,389` | Un écho à `4,5 %` sur-gonfle `imm_rep` (`3,1–3,5x`) sans produire `core_MI` (`0,000–0,004 bit`) |

### Ce que révèle l'encadrement `G2 < Voynich < G3`
Le Voynich réel se situe **exactement entre `G2` (combinatoire pure sans contenu) et `G3` (latin réel chiffré homophoniquement sous surface scribale)** sur deux discriminants critiques :
1. **`7_peeled_core_lag1_bits` (signal résiduel cœur-à-cœur sans couture)** : `G2` (`0,001–0,003`) `<` **Voynich (`0,020–0,041`)** `<` `G3` (`0,075–0,107`). Un système purement combinatoire indépendant sous-estime d'un facteur `10` l'ordre résiduel entre cœurs, tandis qu'un chiffrement homophonique direct d'un texte latin continu le surestime d'un facteur `3`.
2. **`1_immed_rep_ratio`** : `G3` (`0,45–0,47x`, prose latine naturelle) `<` **Voynich (`1,15–1,34x`, mais `5,52x` sur les mots rares `R1`)** `<` `G1` (`4,9x`).

**Interprétation la plus parcimonieuse à ce stade :**
Si le manuscrit porte un contenu réel, il ne s'agit ni d'un texte latin continu chiffré mot-pour-mot ni d'un homophone direct lettre-pour-mot ; il correspond plutôt à une **notation technique fortement comprimée / tabulaire ou à un chiffre verbeux à état (où la couture d'entrée dépend non seulement du dernier caractère précédent mais aussi du cœur, et où les cœurs rares sont parfois redoublés/répétés localement)** — ou, à défaut de sens, à un procédé combinatoire possédant une **règle de transition cœur-à-cœur à faible débit (`~0,02–0,04 bit`) et une mémoire d'écho ciblée à `~1 %` uniquement sur les racines rares**, ce qu'aucun générateur publié (`Timm`, `Schwartz`, `Bouchard v1–v7`) n'avait encore modélisé.
