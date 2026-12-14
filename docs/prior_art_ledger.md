# Registre de l'État de l'Art et des Hypothèses Réfutées

Synthèse auditée des deux dépôts de référence :
- **`Bystroushaak/lets_crack_voynich`** (`external/lets_crack_voynich/`, état oct.–nov. 2026 : `DIVNE.md`, `VLASTNOSTI.md`, `PISARI.md`, `TODO.md`, `remotefox/remotefox_teorie.md`, `docs/teorie/teorie.toml`, `docs/pozorovani/*`, `scripts/*`)
- **`alxbouchard/voynich-research`** (`external/voynich-research/`, état oct. 2026 – janv. 2027 : `README.md`, `DECOUVERTES.md`, `docs/BILAN.md`, `docs/PISTES.md`, `docs/VEILLE_2026-12.md`, 51 phases + 101 études dans `research/*`)

---

## 1. Invariants empiriques durs établis par les deux dépôts

1. **Aucune lecture ou traduction validée.** Ni l'un ni l'autre des dépôts n'a établi le sens d'un seul mot (`DECOUVERTES.md`, `TODO.md`).
2. **Ordre des mots quasi nul, mais couture inter-mots (`seam`) unique et locale :**
   - Information mutuelle `mot_i -> mot_{i+1}` = `0,002–0,003 bit` dans l'alphabet de la roue (`0,005 bit` en EVA), en dessous des `83` à `503` textes naturels mesurés (`>= 0,012–0,020 bit`, médiane `0,25`) (`DIVNE.md`, `VLASTNOSTI.md`).
   - En revanche, le **dernier signe** d'un mot prédit le **premier signe** du mot suivant (`0,24–0,26 bit`, `1,54–1,61x` mieux que le mot entier ; ex. `-y -> qo-` à `31 %`, `-n -> ch-/o-` à `75 %`, `-s/-r -> a-` `3–6x`). Cet effet s'effondre à `0,001–0,002 bit` à travers un saut de ligne (`VLASTNOSTI.md`, confirmé indépendamment par Tessio22 et `voynich-research` Phase 9).
3. **Structure rigide intra-mot :**
   - `q` est à l'initiale (`99–100 %`), `n` en finale (`98,7–100 %`, presque toujours après `i` à `98 %`), au plus une potence (`k/t/p/f`) par mot (`98–99 %`), `2,06–2,22 bits/signe` (seul le chinois classique syllabique descend aussi bas), `67 %` d'hapax, et `~18–24 %` de mots potentiellement collés (`VLASTNOSTI.md`).
   - Les formes rares suivent une chaîne de caractères d'ordre 2 (`18,5–18,8 bits/forme`, `9–10 %` d'existence hors-échantillon contre `26,5 bits` et `1 %` en latin ; `research/2026-12-21-formation-des-mots`).
4. **Les styles suivent la main du scribe (`$H`), pas la "langue" A/B :**
   - La main 3 écrit à la fois A et B en conservant sa couture (`0,24–0,26 bit`) et ses finales `-am` (`20 %`). La main 1 a une couture faible (`0,12 bit`) et peu de `-am` (`6 %`). La main 5 écrit du vocabulaire B mais avec une couture faible type main 1 (`PISARI.md`).
   - `45,5 %` des débuts de paragraphes ont une lettre ornée (`p`/`t`), `24,1 %` des débuts de ligne ont un signe ajouté (`y`/`d`/`s`, `50 %` après un dessin `<->`), et `~20 %` des fins de ligne en B finissent en `-m` (`VLASTNOSTI.md`, `research/2026-12-26-debuts-de-ligne`).
5. **Dérive par page (non par bifeuillet) :**
   - Le nombre de `e` et de `i` (famille `a`) varie fortement par page (`z = 9,9–11,0` pour `e`, `31,8–49,1` pour `i` en mains 2–3), avec autocorrélation entre pages voisines (`r(1) = +0,31 à +0,40`) mais **pas** entre faces non adjacentes d'un même bifeuillet selon `I209` (`VLASTNOSTI.md`).

---

## 2. Cimetière des hypothèses réfutées (Kill Ledger)

| Famille / Hypothèse | Verdict & Preuves | Source exacte |
|---|---|---|
| **Substitution simple ou homophonique fixe (latin/italien)** | Écartée : les solveurs cassent `94–100 %` des témoins chiffrés (dont Naibbe à `96 %` sous gros volume) mais échouent sur le Voynich (`4,0–4,5 bits/signe` vs `2,7–2,9` ; ratio bits mot/type `1,22–1,25` vs `1,8–2,5` pour le latin). | `DIVNE.md`, `research/2026-12-08`, `12-13`, `12-14`, Phases 4, 47, 49 |
| **Transpositions, mots inversés, anagrammes, grilles 2–12 col.** | Écartées : témoins lus à `>99 %`, Voynich reste à `3,4–4,9 bits` ; l'ordre écrit bat toutes les grilles de 2 à 12 colonnes. | `research/2026-12-15-transposition`, `2026-12-12/grille` |
| **Répertoire mot-à-mot sur prose suivie (latin/italien)** | Écarté : répétition immédiate `w_i == w_{i+1}` = `1,04–1,24x` le hasard (identique au générateur), contre `0,00–0,24x` sur 47 textes latins et italiens. | `research/2026-12-16-repertoire`, `DIVNE.md` (C3, H3) |
| **Tables en colonnes, listes à formules, énumérations** | Écartées : alignement vertical `1,0–1,7x` (table `4,51x`), suites de 3 mots répétées `1,9–3,9x` (listes Caton/Columelle `21–41x`), débuts de ligne `2–5 %` (`100 %` calendrier). | `research/2026-12-18-listes-et-nombres`, `2026-11-18-nombres-et-reperes` |
| **Roues combinatoires régulières / f57v par quarts de tour** | Écartées : `10–33` transitions répétées sans sens privilégié (`p = 0,13–1,00`) ; f57v échoue au pivot central (`0/17`) et en prédiction croisée (`26/68`), colonne f66r prédit `0/15` entrées. | `research/2026-12-17-roues-combinatoires`, `2026-12-14-quart-de-tour`, `2026-12-14-roue-et-colonne`, `teorie.toml` |
| **Clé / état par page sur étiquettes ou décalage périodique** | Écartés : même étiquette sur objets différents même sur une seule page (`oky` f99r) ; aucune période de mot (`1,00` vs `1,39–1,70`). | `DIVNE.md`, `VLASTNOSTI.md` (`I28`, `I29`, `F20`) |
| **Couleurs / noms de plantes / zodiaque / baigneuses littéraux** | Écartés sur les tests exécutés : `0/64` suites d'herbiers appariés, couleur de plantes non corrélée (`p = 0,55–0,72`), anneaux zodiacaux neutres (`p = 0,50`). | `research/2026-12-09`, `12-10`, `12-11`, `2026-12-14-manuscrits-apparentes` |
| **Langue naturelle collée par les espaces** | Écartée : aucune des `83` langues collées ne descend à `<= 0,007 bit` d'ordre des mots (minimum sanskrit en vers `0,008`, latin collé `0,098`). | `DIVNE.md` (`C12`, `C13`, `P46`) |
| **Générateurs sans message (Timm–Schinner, Schwartz, v4)** | Partiellement réfutés : reproduisent `10–12/13` métriques globales, mais échouent systématiquement sur `7–10/13` mesures sous bruit de 30 tirages (trop peu d'hapax, trop de formes moyennes, couture de bord artificielle). | `research/2026-12-19-fabrication`, `2026-12-30-formes-uniques`, `VEILLE_2026-12.md` |

---

## 3. Fissures non résolues (frontière actuelle des deux dépôts)

1. **Pourquoi le générateur sans message rate-t-il simultanément la couture inter-mots, la queue d'hapax et l'écart A vs B ?**
2. **Pourquoi les mains 2, 3 et 5 raccourcissent-elles les mots en fin de ligne alors que la main 1 ne le fait pas**, et quel est le statut exact du comportement aux coupures par dessin (`<->`) — notamment la **couture inter-mots traverse-t-elle `<->`** ?
3. **Pourquoi le niveau de couplage étiquette-paragraphe varie-t-il du simple au triple selon les sections (`A/C/H` vs `B/P`)** alors que les tests image-par-image ont échoué ?
4. **Quel résidu reste-t-il au-delà d'une chaîne de caractères d'ordre 2 + couture de 1er signe ?** (`research/2026-12-14-deux-bits` note un écart sans l'isoler par mécanisme).
