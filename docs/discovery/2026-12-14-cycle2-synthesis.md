# Découverte Cycle-2 : Couches de Surface, Écho des Mots Rares et Choix du Banc Constructif

## 1. Cible, Liaisons et Invariants Durs
- **Cible & Métrique** : Reproduire conjointement les `14` signatures mesurées sur `ZL3b-n` et `IT2a-n` (spectre bimodal, chevauchement `40 %`, courbe en U des hapax, écho `R1`, inertie `k/t`, mémoire d'ordre 2, chute `<->`) sans copie brute ni sur-ajustement.
- **Goulot d'étranglement** : Paramètres libres du modèle et opérations humaines par mot (`<= 3` à la plume).
- **Primitives bannies (Îlot B)** : Copie-mutation brute de mots de la page (`Timm/Schwartz/Bouchard v1–v7`) et substitution 1-pour-1 de prose continue.
- **Surfaces de sonde** : `ZL3b-n.txt`, `IT2a-n.txt`, `tokens.tsv` (`standing_stem`), et `12` corpus témoins historiques (`exp02` et `exp03`).

## 2. Chocs Exogènes et Porte de Surprise
**Résidus mesurés en Vagues 1–2 (`exp02_rarity_and_boundaries.py`, `exp03_layer_peeling_cryptanalysis.py`, `exp03_sa_probe.py`)** :
- `R1` (spectre bimodal) : hapax `19,6 %` (A) / `14,0 %` (B), creux `6..20x` à `18,5 %` / `14,3 %`, noyau `>20x` à `44,5 %` / `59,3 %`, chevauchement inter-moitiés `~40 %`, courbe en U des hapax `29 % / 16 % / 29 %` (`reported: 2026-12-30-formes-uniques`).
- `R2` (écho stratifié par rareté) : `w_i == w_{i+1}` vaut `1,30x` (`ZL`), `1,33x` (`IT`), `1,41x` (`ZL` espaces `.`), mais bondit à **`5,52x` (`ZL`) / `4,07x` (`IT`)** sur les mots rares `2..5` occurrences vs `1,11x` sur `>100` ; voisins à distance `1–2` en excès de `+2,02 à +2,18 pp` (`measured: exp02`).
- `R3` (anatomie des bords) : avant `<->` et en fin de ligne pleine (hors `<$>`), le nombre moyen de `e` chute `2,2x–2,9x` dans les `3` mains (`H1 : 0,378 -> 0,173 / 0,150` ; `H2 : 0,590 -> 0,221 / 0,259` ; `H3 : 0,680 -> 0,174 / 0,232`), tandis que `-am/-om/-ly/-ry` montent à `13,4–32,1 %` (`measured: exp02`).
- `R4` (statut du mot après `<->`) : l'initiale `q-` tombe de `15,6 %` (H1) / `21,0 %` (H2) en début de ligne ordinaire à `5,3 %` / `8,4 %` en début de paragraphe, et à **`1,54 %` (H1) / `8,70 %` (H2) / `0,00 %` (H3)** après `<->` (`measured: exp02`).
- `R5` (inertie `k/t` intra-ligne) : `k/t` persiste aux écarts `0` (`+6,65 pp`, `p = 0,002`), `1` (`+6,84 pp`, `p = 0,002`), `2+` (`+3,93 pp`, `p = 0,004`), puis s'efface à `<->` (`p = 0,09`) et au saut de ligne (`+1,49 pp`, `p = 0,03`) ; `p/f` est nul (`measured: exp03`).
- `R6` (mémoire d'ordre 2 non isomorphe) : la dépendance à saut de 1 mot dépasse Markov-1 (`z = 6,2–7,8` sur `32` cœurs) et le résidu hors-diagonale sans couture vaut `0,024–0,073 bit` (`z = 15–36`), mais l'alignement hors-échantillon vers `5` langues échoue (`-0,10 à -0,29 bit`) (`measured: exp03`, `exp03_sa_probe`).

**Porte de Surprise — Verdict : PASSE (4 faits inattendus)** :
1. La répétition immédiate est **5 fois plus forte sur les mots rares (`4,1–5,5x`)** que sur les mots fréquents (`1,11x`).
2. Le raccourcissement aux bords touche **toutes les mains** (y compris H1) via la **chute des boucles `e`**, pas seulement via `-m`.
3. Le mot juste après un dessin `<->` supprime `q-` encore plus fortement qu'un début de paragraphe (`1,54 %` en H1).
4. Les squelettes pelés gardent un signal hors-diagonale fort (`0,054–0,073 bit`) qui résiste à l'alignement sur les langues romanes, le latin et le basque.

## 3. Grille de Niches Cycle-2 (5 familles fusionnées depuis 15 candidats)
| Cellule | Signature 4-uplet | Mécanisme en 1 phrase simple | Différence vs état de l'art | Preuve |
| :--- | :--- | :--- | :--- | :--- |
| **C2-M1 · Paradigme & Clitiques collés (`B1+C3+A4`)** | Inventaire morphémique × Alignement × Paradigme à 3 cases + collage `13–21 %` × Global | Le scribe assemble des mots depuis un petit paradigme préfixe-cœur-fin à clitiques collés, réinitialisé après dessin et raccourci aux bords. | Élimine toute copie de mots (`G1`) et cible le creux `6..20x` | `derived` (`exp02`) |
| **C2-M2 · Deux flux / Paires porteuses (`A2+B3+C2+C5`)** | Multiplexage binaire × Saut de 1 mot × Alternance porteuse/résidu + `k/t` collant × Global | Chaque unité claire se scinde en un mot-support fréquent et un résidu rare alternant, créant une liaison à distance de deux rangs. | Explique l'échec d'alignement 1-pour-1 (`R6`) tout en gardant un sens | `derived` (`exp03`) |
| **C2-M3 · Gabarit / Cadran à pas courts (`A3+B2+B4+C1+C4`)** | Appareil physique × Suivi de phase × Pas `±1` sur cadran + bascule de pause × Appareil | Le scribe tient un cran `k/t` sur un gabarit ou tableau à deux disques, avance d'un cran voisin et bascule en terminaison brève devant les obstacles. | Remplace la rotation régulière réfutée par un maintien local à bascule | `speculative` |
| **C2-M4 · Tampon mental à 2 emplacements (`A1`)** | Mémoire de travail × Scribe sans outil × Alternance connecteur / mot rare en cache × Page | Le scribe alterne connecteurs habituels et mots rares gardés brièvement en mémoire, ce qui double ces derniers puis les purge aux bords. | Explique l'écho `R2` (`5,5x` sur rares) et la mémoire d'ordre 2 sans appareil | `derived` (`exp02–03`) |
| **C2-M5 · Cadence ou langue à gabarits (`B5+A5`)** | Prosodie / gabarit × Clause pausale × Hémistiches à césure `<->` et élision de pause × Global | Les coupures de dessin et fins de ligne forment des césures métriques qui raccourcissent le dernier pied et géminent les racines rares. | Suppose un texte non européen ou versifié sans clé de chiffrement | `speculative` |

## 4. Finalistes du Tournoi par Paires (Top 3 pour le banc `exp04`)
1. **Finaliste `C2-M1` (`G2` — Paradigme combinatoire + collage + bords)** : le plus économe en paramètres ; prédit directement la disparition du creux `6..20x` et `40 %` de chevauchement inter-moitiés sans copie-mutation. *Maillon faible* : sans mémoire à court terme ni écho explicite, explique-t-il l'écho `5,52x` des mots rares (`R2`) et l'excès `edit<=2` ?
2. **Finaliste `C2-M4 + C2-M1` (`G4` — Paradigme combinatoire avec cache à 2 emplacements et écho des cœurs rares)** : ajoute à `G2` l'alternance de 2 emplacements et la répétition/dérivation courte des cœurs rares (`R2`, `R6`). *Maillon faible* : risque de recréer le gonflement `6..20x` qui tue `G1` (`31,6 %`).
3. **Finaliste `C2-M2` (`G3` — Chiffre verbeux sur latin réel habillé de la même surface `G2`)** : même surface externe que `G2`, mais les cœurs portent un message latin réel (`latin_caesar.txt`). *Maillon faible* : un chiffrement homophonique sur vrai latin conserve-t-il ou détruit-il la courbe d'hapax et l'écho `R1` ?

**Duel** : `G4` et `G2` l'emportent en parcimonie sur les appareils physiques (`C2-M3`) et sont directement falsifiables contre `G1` (copie-mutation) et `G3` (latin réel) dans un banc unique à 30 tirages.

## 5. Doublons Lexicaux Fusionnés
- **15 -> 5** : `B1+C3+A4` fusionnés en `C2-M1` ; `A2+B3+C2+C5` en `C2-M2` ; `A3+B2+B4+C1+C4` en `C2-M3` ; `B5+A5` en `C2-M5` (`10` doublons lexicaux éliminés avant tournoi).

## 6. Prochaine Étape à Gain d'Information Maximal
Exécuter **`experiments/exp04_bimodal_scribe_benchmark.py`** : comparer `G1` (copie-mutation), `G2` (combinatoire sans copie), `G3` (latin réel sous surface `G2`) et `G4` (combinatoire + cache à 2 emplacements) sur `30` tirages × `14` métriques sur les pages impaires réservées de Currier A et Currier B.
