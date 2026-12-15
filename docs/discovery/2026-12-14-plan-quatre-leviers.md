# Plan : quatre leviers pour progresser sur le Voynich

*Mythos 5.2 & Jeff Noel — 14 décembre 2026. Plan, pas résultat. Les durées sont des estimations non mesurées.*

**Objectif reformulé** : identifier le mécanisme de production du texte. Le déchiffrement en est un cas particulier, si un message apparaît.

**Ordre** : étape 0 → levier 2 → levier 3 ou levier 1 selon la réponse. Le levier 4 est déjà lancé.

---

## Étape 0 — Rendre les résultats fiables (préalable, ~1 séance)

Pourquoi : le 14 décembre, une conclusion de tête a changé en levant un plafond et en relançant `exp17`.

1. Fixer la graine de hachage dans chaque script à lignes simulées (relance du processus avec `PYTHONHASHSEED=0` si elle n'est pas posée). Critère : deux passages donnent le même JSON.
2. Remplacer chaque chiffre simulé unique par une moyenne et un intervalle sur au moins 20 tirages.
3. Un fichier `PREREG.md` par expérience : hypothèse, métrique, seuil, écrits avant le passage sur données réelles.
4. Relancer `exp14`, `exp16`, `exp17` sous ces règles et corriger les synthèses.

Arrêt : si un résultat de tête ne survit pas à 20 tirages, il sort des synthèses.

---

## Levier 2 — Y a-t-il un message ? (décide de tout le reste, ~3 à 5 séances)

**Idée** : un message porte de l'information sur quelque chose d'extérieur à lui ; un texte fabriqué n'en porte que sur son procédé. Il faut des mesures qu'aucun générateur sans message ne reproduit et que tout texte réel « habillé » en Voynich conserve.

**Trois familles de témoins, à construire d'abord**
- Positifs : 6 à 10 textes d'époque encodés mot à mot, ligne par ligne, avec les coutures et les bords du Voynich.
- Négatifs : `G9` et la table, enrichis de la dérive par page et des effets de position (sinon ils perdent pour de mauvaises raisons).
- Réel : ZL et IT, moitiés A et B séparées.

**Mesures candidates** (une expérience chacune)
1. Structure thématique à longue portée : les mots rares reviennent-ils en grappes sur des pages éloignées, au-delà de ce que la dérive entre pages voisines explique ?
2. Ordre des paragraphes et des pages : mélanger les paragraphes dans une page, puis les pages dans une section, fait-il perdre de l'information ? (Le mélange des lignes n'en fait perdre aucune : `exp17`.)
3. Cohérence des mots rares : un mot rare garde-t-il les mêmes voisins d'une occurrence à l'autre, comme un nom, ou change-t-il comme un tirage ?
4. Couplage texte-image : le texte prédit-il une propriété du dessin, à main et section constantes ? Dépend du levier 1 pour les propriétés d'image.

**Règle de décision, écrite avant de mesurer**
- Puissance d'abord : chaque mesure doit classer les positifs comme « message » dans au moins 90 % des tirages et les négatifs dans moins de 5 %. Sinon elle est écartée avant d'être appliquée au Voynich.
- « Message » : le Voynich tombe avec les positifs sur au moins deux mesures indépendantes, sur ZL et IT.
- « Pas de message détectable » : le Voynich tombe dans le nuage des négatifs sur toutes les mesures qui ont passé le test de puissance.
- « Indécidable » : aucune mesure ne passe le test de puissance. C'est un résultat : il fixe ce que le corpus permet de savoir.

---

## Levier 3 — Le générateur complet (si le levier 2 dit « pas de message », ~5 à 10 séances)

**But** : une procédure exécutable à la plume (3 opérations par mot au plus) qui reproduit toutes les signatures. État : 11 à 12 sur 17.

1. Élargir le banc à environ 21 signatures : ajouter la raréfaction de `q-` vers le bas de la page, le typage `k`/`t` des lignes, la répétition dans la ligne (`1,3x`), la dérive par page.
2. Mettre de côté 4 signatures jamais utilisées pour le réglage : elles servent de vérification finale.
3. Construire `G10` par ajouts successifs à `G9`, un mécanisme à la fois, chacun gardé seulement s'il gagne hors-échantillon : dérive par page, marqueur `q-` positionnel, mémoire courte des mots rares, état de ligne `k`/`t`.
4. Compter les paramètres : `G10` doit rester sous le coût de description de l'automate ajusté au Voynich (464 à 491).
5. Test d'exécution humaine : écrire 2 pages à la main avec la procédure, chronométrer.

Arrêt : moins de 15 sur 17 après les quatre ajouts → la famille « grammaire à cases » est la mauvaise, retour au levier 2 avec ce résidu.

---

## Levier 1 — Information nouvelle par les images (si « message » ou « indécidable », ~4 à 8 séances)

**Idée** : les trois dépôts ne travaillent que sur la transcription. Les pixels sont la seule source d'information non exploitée.

1. Inventaire (1 séance, à faire tôt car peu coûteux) : quelles images existent, à quelle résolution, sous quelle licence — numérisations de Beinecke, imagerie multispectrale. À vérifier, je ne l'ai pas contrôlé.
2. Pilote sur 10 feuillets : aligner chaque ligne de la transcription sur sa position dans l'image.
3. Quatre exploitations, par coût croissant (seule la densité d'encre demande la haute résolution ; télécharger des découpes plutôt que des pages si le service le permet) :
   - Largeur réelle des lignes en millimètres : refaire le test d'encombrement d'`exp01`, qui utilisait le nombre de caractères.
   - Densité d'encre le long des lignes : repérer les recharges de plume et les corréler aux changements de mots. Un rythme lié à la plume signe un procédé.
   - Désaccords ZL / IT : retranscrire les passages litigieux à partir de l'image.
   - Passages effacés (`f116v`, `f1r`) : toute lecture nouvelle passe par le contrôle d'`exp13` avant d'être utilisée comme point d'appui.

Arrêt : si l'inventaire montre que le multispectral n'est pas accessible, se limiter aux trois premières exploitations.

---

## Levier 4 — Le chiffre à répertoire, autonome par ligne (`exp18`, en cours)

Trois issues, chacune avec sa suite :
- Témoin planté retrouvé, Voynich nul : cette classe de chiffre rejoint le cimetière. Le dépôt n'a plus de voie de chiffre ouverte ; priorité au levier 2.
- Témoin planté non retrouvable à la taille du corpus : c'est une borne. Ce chiffre serait indéchiffrable sans point d'appui ; priorité au levier 1.
- Voynich au-dessus du témoin négatif sur ZL et IT : relance indépendante par moi, puis contre-expertise, avant toute annonce.

---

## Décisions (Jeff Noel, 14 décembre 2026)

1. Objectif reformulé accepté : identifier le mécanisme de production.
2. Budget : quelques passages de sous-agents, modèle choisi selon l'effort (Opus pour le jugement, Sonnet pour l'exécution bornée, Haiku pour les inventaires). Priorité à la vitesse.
3. Levier 1 : pilote sur 10 feuillets, quelques centaines de Mo au plus (ordre de grandeur non mesuré ; l'inventaire le fixera). L'estimation initiale de « dizaines de Go » était sans fondement.
4. Les nuls sont publiés dans le dépôt au même titre que les positifs : c'est ce qui évite à d'autres de refaire le travail et ce qui rend un éventuel positif crédible. Pas d'annonce en amont pour un nul isolé ; une seule mise à jour groupée quand le levier 2 rend son verdict.

## Question ouverte

- Levier 2, mesure 4 (couplage texte-image) : attendre le pilote d'images, ou la lancer d'abord avec les seules métadonnées de section ?
