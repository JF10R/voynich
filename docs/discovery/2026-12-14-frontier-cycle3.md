# Recherche de frontière et découverte ouverte, cycle 3

*Mythos 5.2 & Jeff Noel — 14 décembre 2026. Passe solo, CPU léger, sans sous-agent lourd. Étiquettes : `mesuré` (script du dépôt), `rapporté` (source externe lue ou résumée), `spéculatif`.*

## 1. Cible
Identifier le mécanisme de production du texte ; le déchiffrement en est un cas particulier. Contrainte : double transcription, nul apparié, puissance vérifiée avant tout verdict.

## 2. Frontière existante (ce que d'autres ont déjà)

| Travail | Ce qu'il établit | Conséquence pour nous |
|---|---|---|
| Feaster 2022, *Rightward and Downward Grapheme Distributions* (`rapporté`, article lu) | La composition d'un mot dépend de sa place : `o-` est plus à droite que `qo-` (dans toutes les paires fréquentes qu'il compare), `t` plus à droite que `k`, effets propres à la première ligne de paragraphe. ZL seulement, paragraphes seulement. | Notre résultat sur `q-` et le gradient `k`/`t` sont en bonne partie une **redécouverte**. Restent neufs : la réplication sur IT, les étiquettes et les mots après un dessin (Feaster laisse explicitement ouvert le texte hors paragraphe), et l'axe page plutôt que paragraphe (non séparé chez nous). |
| Gaskell et Bowern 2022, *Gibberish after all?* (`rapporté`, résumé) | Du charabia écrit à la main par des volontaires n'est pas aléatoire ; un classifieur range la plupart des transcriptions du Voynich du côté du charabia. Échantillons trop courts pour tester la structure par page et par cahier. | Une quatrième famille de témoins pour le levier 2 : le charabia humain. Leurs données sont publiques. |
| Montemurro et Zanette 2013 ; Timm (`rapporté`, résumé) | Les mots se regroupent à longue portée comme dans une langue ; Timm répond que l'auto-copie produit le même regroupement. | La mesure 1 du levier 2 (grappes thématiques) est connue et contestée : elle ne vaut que contre un générateur doté de la dérive par page. |
| Imagerie multispectrale, publiée en septembre 2024 (`rapporté`, résumé) | Dix pages seulement : 1r, 8r, 17r, 26r, 47r, 70v1, 71r, 93r, 102v1, 116v. Les lettres retrouvées en marge de 1r seraient un essai de déchiffrement du XVIIe siècle. | Le volet « passages effacés » du levier 1 est **rétrogradé** : peu de pages, déjà publiques, et leur éditrice n'en attend pas de clé. |
| Encre (`rapporté`, résumé ; une seule recherche) | Notes de Stolfi sur la dynamique de l'encre ; aucun test publié reliant densité d'encre et frontières de mots. | Le volet « recharges de plume » du levier 1 semble inexploré : `nouveauté non vérifiée` au-delà de cette recherche. |

Non lu : arXiv 2608.17096, *A Glyph Is Not a Letter, a Token Is Not a Word, a Space Is Not a Space* (2026). À lire avant le candidat B2.

## 3. Mesure nouvelle de cette passe (`mesuré`, `probes/cycle3_seam_vs_position.py`)

Feaster suggère que la couture entre mots (la fin d'un mot prédit le début du suivant, ex. `-y` puis `q-`) pourrait n'être qu'un effet de position. Test : déplacer chaque mot vers une autre ligne de la même page **en gardant son rang dans la ligne**, ce qui conserve tous les effets de position et détruit le voisinage.

| | Couture observée | Reproduite par la position seule |
|---|---|---|
| ZL | `0,195` bit | `0,011` à `0,012` bit, soit `6 %` |
| IT | `0,179` bit | `0,010` à `0,011` bit, soit `6 %` |

**La couture est à 94 % un vrai lien de voisinage**, pas un effet de place (`z > 190`, 100 permutations). Ne couvre pas : une position mesurée en millimètres plutôt qu'en rang de mot.

Surprises de la passe : ce résultat (j'attendais une part positionnelle sensible), les dix pages multispectrales seulement, et l'antériorité de Feaster. La porte de surprise passe.

## 4. Où est le vrai goulot
- Hypothèse héritée par presque tous les tests, les nôtres compris : **le mot entre deux espaces est l'unité**. Or la couture, qui porte environ 90 % de la dépendance entre mots (`exp17`), est un lien réel qui enjambe l'espace.
- Limite de fond : la puissance. Deux pistes sur trois du cycle 3 finissent « indécidable » faute de données.

## 5. Candidats (cinq familles distinctes) — état avant exploration, voir section 10

| Id | Mécanisme en une phrase | Antériorité la plus proche | Maillon faible | Expérience décisive | Coût |
|---|---|---|---|---|---|
| **B1 · Retirer la couche de mise en page** | Estimer l'effet de la position sur chaque signe, le retirer, puis refaire le test de message sur ce qui reste | Feaster décrit ces effets sans les retirer ; notre pelage le fait à la main | Position et contenu sont-ils séparables ? | `exp21` sur le flux normalisé, comparé aux mêmes témoins | CPU, 1 séance |
| **B2 · Les espaces ne sont pas des frontières de mots** | La couture serait un lien interne à une unité que l'espace coupe ; tous les tests par mot auraient porté sur de mauvaises unités | Études amont du 12 et 13 décembre sur les découpages ; arXiv 2608.17096 | Les découpages amont ont peut-être déjà tué l'idée : à relire avant tout | Chercher le découpage du flux de signes qui minimise la longueur de description, espaces ignorés ; voir s'il enjambe les espaces | CPU, 1 à 2 séances |
| **B3 · La plume comme horloge** | La densité d'encre révèle où le scribe recharge ; un rythme calé sur les mots ou les lignes signe un procédé | Aucune trouvée | La résolution des numérisations suffit-elle ? | Pilote sur 10 feuillets | Images, 2 séances |
| **B4 · Charabia humain comme témoin** | Ajouter les textes sans sens des volontaires aux témoins du levier 2 | Gaskell et Bowern | Leurs textes sont courts | Passer leurs textes dans `exp21` | CPU, moins d'une séance |
| **B5 · Borne de décidabilité** | Pour chaque test de message, la taille minimale de corpus à laquelle un vrai message devient détectable | L'étape « échelle » d'`exp18`, non lancée | Dépend du modèle de message choisi | Courbe puissance / taille pour `exp18` et `exp21` | GPU + CPU, 1 séance |

## 6. Ce qui ne mérite plus d'effort
- Lire les passages effacés pour en tirer une clé (dix pages, déjà publiques).
- De nouvelles familles de chiffres testées sur la transcription seule.
- Les étiquettes comme point d'appui sans les images (`exp22`).

## 7. Ajustements au plan des quatre leviers — points 1 et 4 révisés en section 10
1. Levier 2 : ajouter le charabia humain aux témoins (B4) et la normalisation de position avant mesure (B1).
2. Levier 1 : garder la largeur des lignes et la densité d'encre ; abandonner les passages effacés comme priorité.
3. Levier 3 : la couture doit être un mécanisme de voisinage dans le générateur, pas un effet de place.
4. Nouveau, à trancher : B2 remet en cause l'unité « mot ». À lire en amont avant d'y mettre du calcul.

## 8. Prochaine étape la plus informative
Le passage d'`exp21` sur le vrai Voynich (déjà construit, témoins validés) : c'est la première mesure directe de « y a-t-il un message ? ».

## 9. Pensons-nous encore trop petit ?
Tout le dépôt suppose que la transcription est la donnée. Si les signes eux-mêmes sont de mauvaises unités (traits de plume plutôt que lettres), la vraie donnée est l'image, et B3 n'est plus un complément mais le point de départ.

## Sources
- Feaster 2022 : https://ceur-ws.org/Vol-3313/paper12.pdf
- Gaskell et Bowern 2022 : https://ceur-ws.org/Vol-3313/paper4.pdf ; données : https://raw.githubusercontent.com/danielgaskell/voynich/main/README.md
- Montemurro et Zanette 2013 : https://pmc.ncbi.nlm.nih.gov/articles/PMC3689824 ; Timm : https://www.arxiv.org/pdf/1601.07435
- Multispectral : https://www.medievalists.net/2024/09/hidden-secrets-of-the-voynich-manuscript-revealed-through-cutting-edge-scans/ ; https://www.theartnewspaper.com/2024/09/25/voynich-manuscript-scans-reveal-early-decoding-attempt
- Encre : https://www.ic.unicamp.br/stolfi/voynich/04-07-15-retouching/
- Notice Beinecke : https://collections.library.yale.edu/catalog/2002046
- arXiv 2608.17096 : https://arxiv.org/pdf/2608.17096

---

## 10. Exploration des cinq pistes (même jour, CPU léger) — remplace les classements des sections 5 et 7

Tout est `mesuré` par les sondes nommées, sauf mention. Aucun passage lourd (`exp18`, `exp21`) n'a été lancé.

| Piste | Verdict | Fait | Preuve | Ne couvre pas |
|---|---|---|---|---|
| **B4 · témoins sans message** | **Aucun témoin testé ne reproduit la couture** | Excès de couture médian sur des blocs de 270 mots : Voynich `0,19` (ZL) et `0,18` (IT) ; prose d'époque `0,07` à `0,12` ; charabia humain `0,075` (38 textes) ; texte publié de Timm et Schinner `0,022` ; Voynich aux mots mélangés dans la page `0,00`. Les distributions de la prose et du Voynich se chevauchent en partie. | `probes/cycle3_gibberish_seam.py`, `probes/cycle3_seam_nomessage.py` | **G9, notre meilleur générateur, n'est pas testé** (entraînement sur GPU). Alphabets différents. Rozanova et Temerev rapportent déjà environ `0,2` bit, au-dessus de leurs proses : le niveau est une redécouverte, la comparaison au charabia humain et à Timm est à vérifier dans leur texte complet (non lu). |
| **B2 · espaces** | **Les espaces incertains ressemblent à des coupures internes ; les espaces sûrs restent des frontières** | Deux mots collés forment un mot attesté dans `43 %` des cas à un espace incertain, contre `6 %` à un espace sûr. La paire `-y` puis `q-` vit aux espaces sûrs (`q-` suit `17 %` des sûrs, `2 %` des incertains). | `probes/cycle3_seam_by_space_type.py`, `probes/cycle3_seam_nomessage.py` | ZL seul (IT ne note pas l'incertitude). Les morceaux courts collent plus facilement : longueur non contrôlée. Déjà rapporté par Rozanova et Temerev (résumé lu). L'amont a testé quatre découpages et une lecture sans espaces, sans succès. |
| **B1 · couche de mise en page** | **Déjà prise en compte par `exp21`** | La position explique `0,16` bit du premier signe d'un mot (`5 %`) ; la couture reste entière à position fixée. Le modèle de base d'`exp21` contient six états de position et la position dans le paragraphe. | `probes/cycle3_layout_share.py` ; `experiments/exp21_residual_beyond_order2_and_seam.py:5` et `:41-44` | Position en rang de mot, pas en millimètres. |
| **B3 · plume** | **Signal présent, pas encore interprétable** | Sur 4 pages de texte, l'encre fonce brusquement après un blanc dans `17 %` des cas, contre `8 %` en lisant la ligne à l'envers et `4 %` à l'intérieur d'un mot (`z = 7,4` pour l'écart de sens). Pas de pâlissement régulier du début à la fin des lignes. Images libres d'accès : 213 vues, `2,3` Mo chacune, environ `0,5` Go en tout, extraction par région possible. | `probes/cycle3_ink_pilot.py` | Les signes de début de mot sont peut-être simplement plus chargés en encre que ceux de fin : il faut comparer à signe égal, donc aligner image et transcription. Blancs détectés sur l'image seulement. Droits d'usage non indiqués dans le manifeste. |
| **B5 · borne de décidabilité** | **Non exploré** | Demande l'étape « échelle » d'`exp18` (GPU) et `exp21` (CPU lourd). | — | — |

### Ce que cela change
1. La couture contraint le générateur (levier 3) : l'auto-copie de Timm et Schinner en produit neuf fois moins que le Voynich. Elle ne dit rien encore sur « message ou non » : il manque G9, à mesurer en premier après la séance.
2. B1 est clos comme piste séparée : `exp21` le fait déjà.
3. B2, forme forte (« l'espace n'est pas une frontière »), est rétrogradé. Forme faible retenue : traiter les espaces incertains comme internes est une variante de transcription à tester.
4. Levier 1 : le téléchargement n'est pas un obstacle. L'étape utile est l'alignement image / transcription, qui sert la plume, la largeur des lignes et la mesure des deux sortes d'espaces.

### Sources ajoutées
- Rozanova et Temerev 2026 : https://arxiv.org/abs/2608.17096
- Données de Gaskell et Bowern : https://github.com/danielgaskell/voynich
- Manifeste d'images : https://collections.library.yale.edu/manifests/2002046

## 11. Passages lourds, après la séance (`mesuré`, un seul passage, `PYTHONHASHSEED=0`)

| Expérience | Verdict | Fait | Preuve | Ne couvre pas |
|---|---|---|---|---|
| `exp21`, message entre les mots | **FAIL**, portes de validité passées | Information restante entre mots, en bit par mot : Voynich B `0,00095` (ZL) et `0,00003` (IT) ; G9 au plus `0,0003` ; textes d'époque `0,61` à `0,94` ; latin par répertoire `0,52`. Signal planté de `0,028` détecté. | `experiments/exp21_results.json`, clé `verdict` | Currier A ; procédés qui détruisent l'ordre des mots ; script de sous-agent non audité ligne à ligne. |
| `exp18`, chiffre à répertoire par ligne | **INCONCLUSIVE** (règle d'origine) | ZL ne dépasse pas le hasard (`p = 0,20`) ; IT le dépasse (`p = 0,01`) mais désigne l'hébreu, ZL le latin. | `experiments/exp18_results.json`, clé `report` | Le script porte un « amendement A1 » ajouté après coup qui donne FAIL : non retenu. Étape « échelle » non lancée. |
| Couture sur G9 | **G9 n'en produit que la moitié** | Blocs de 270 mots, Currier B : Voynich `0,235` ; G9 `0,094` à `0,113` (3 tirages). | `probes/cycle3_seam_g9.py` | ZL seul ; variante G9 à remise à zéro par ligne seulement. |

Conséquence : le Currier B ne porte pas de message dans l'ordre de ses mots au niveau d'un texte ou d'un répertoire ; l'écart restant entre G9 et le manuscrit est la couture. Le poids passe au levier 3.
