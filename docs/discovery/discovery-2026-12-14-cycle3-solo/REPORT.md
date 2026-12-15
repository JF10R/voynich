# Découverte ouverte, passe solo rapide (cycle 3)

*Mythos 5.2 & Jeff Noel — 14 décembre 2026. Passe de ~15 min, sans sous-agent, CPU seul.*

**`[PASSE À FAIBLE ENTROPIE — RISQUE DE BOUCLE FERMÉE]`** : la règle anti-écho n'a pas pu être tenue (les synthèses et le registre avaient déjà été lus dans la session), et aucune source externe n'a été consultée. Aucune percée de déchiffrement.

## 1. Cible et contraintes
- Cible : un signal brut, non couvert par `exp01`–`exp22`, qui ouvrirait une voie de lecture.
- Contraintes : lecture seule sur les données, double transcription `ZL` + `IT`, nul par permutation, pas de GPU.

## 2. Sondes brutes (`mesuré`, 400 permutations, lignes de paragraphe de 4 mots et plus)

| Id | Observation | ZL | IT | Lecture |
|---|---|---|---|---|
| A1 | Sur-dispersion de la part de `k` (contre `t`) par ligne, mots mélangés dans la page comme nul | `1,250` vs `0,955`, `z = 13,3` | `1,255` vs `0,958`, `z = 12,5` | Les lignes sont typées `k` ou `t` ; cohérent avec l'inertie `k/t` d'`exp03` |
| A2 | Le premier signe de la ligne prédit-il la part de `k` du reste ? | `0,0027` bit, `z = 2,6` | `0,0028` bit, `z = 2,8` | Quasi nul : pas d'indicateur de ligne |
| A3 | Paire de mots identiques dans la même ligne, contre la page | `1,32x`, `z = 11,1` | `1,29x`, `z = 9,4` | La ligne est une unité de répétition |
| A4 | Dérive haut → bas de la part de `k` et de la longueur des mots | `z = +6,2` / `-6,0` | `z = +6,3` / `-6,2` | **Artefact** : tombe à `z ≈ ±2` une fois retirés les premières lignes de paragraphe et le premier mot de ligne |
| A5 | Dérive haut → bas de la part de mots en `q-`, mêmes retraits | `r = -0,137`, `z = -5,3` | `r = -0,130`, `z = -5,4` | **Survit aux deux retraits** ; main 1 : `z = -4,1` / `-4,0` |
| A6 | Part de `k` croissante vers le bas, main 3 seule | `z = +3,9` | `z = +3,8` | Limite : 24 tests, seuil corrigé `z ≈ 3,1` |

Surprises : A4 (un signal à `z = 6` qui s'évapore sous contrôle) et A5 (les mots en `q-` se raréfient en descendant la page).

## 3. Candidats

| Candidat | Mécanisme en une phrase | État | Test tueur le moins cher |
|---|---|---|---|
| C1 · `q-` positionnel | `q-` est un marqueur de position dans la page, pas une lettre d'un mot | `mesuré`, **survit au premier test tueur** : sans les lignes à coupure de dessin `<->`, `r = -0,120`, `z = -4,6` (ZL) / `r = -0,125`, `z = -4,5` (IT), 96 pages ; nouveauté non vérifiée | Position de la ligne dans le paragraphe plutôt que dans la page (non testé) |
| C2 · registre de ligne | Chaque ligne porte un état binaire `k`/`t` qui changerait la valeur des autres signes | `dérivé` (A1) ; proche d'`exp15` Alberti, nul | Distribution des cœurs sans potence dans les lignes `k` contre les lignes `t`, hors-échantillon |
| C3 · indicateur de ligne | Le premier signe de la ligne serait une clé | **tué** par A2 | — |

## 4. Verdict
- Rien ici n'ouvre une lecture. A1 et A3 renforcent ce que le dépôt dit déjà : la ligne est l'unité.
- A5 est le seul résidu neuf, et il tient sans les lignes à coupure `<->`. Il ne dit rien du sens : il indique que `q-` dépend de la place dans la page, donc qu'il se comporte comme un marqueur de mise en page plus que comme un son ou une lettre. Par main, l'effet est net en mains 1 et 2 (`z ≈ -3`) et absent en main 3 (`z ≈ -1,4`).
- Non couvert : la position dans le paragraphe, et la recherche d'antériorité dans les 101 études amont.

## 5. Non couvert
Sources externes, îlots isolés, tournoi par paires : sautés faute de temps.

## 6. Prochaine étape
Séparer position dans la page et position dans le paragraphe pour A5, puis chercher l'antériorité en amont. Scripts : `probes/cycle3_solo_probe_lines.py`, `probes/cycle3_solo_probe_drift.py`, `probes/cycle3_solo_probe_q_kill.py` (argument : racine du dépôt).
