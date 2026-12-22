# Trame du rapport · six pages

**Question directrice** — Combien de descripteurs et de placements faut-il pour reconnaître les activités d’une personne jamais vue à l’apprentissage ?

## 1 · Question, données et unité d’analyse

- Distinguer cinq IMU, quinze capteurs triaxiaux, quarante-cinq canaux et les descripteurs qui en dérivent. Citer Barshan et Altun, [DSADS](https://doi.org/10.24432/C5C59F).
- Reprendre les effectifs observés de `audit.json`. Expliquer la dépendance entre les fenêtres successives d’un même participant. Illustrer la différence entre posture et mouvement avec deux classes.
- Annoncer la métrique principale et le seuil de perte acceptable fixé avant comparaison.

## 2 · Prétraitement et représentation

- Dessiner le parcours d’un segment, du tenseur aux variables du catalogue. Expliquer l’interpolation locale, la fréquence de Nyquist et le filtrage sans déphasage.
- Expliquer pourquoi les axes gardent la posture, la norme réduit la dépendance à l’orientation, le jerk accentue les transitions et la séparation lente reste approximative.
- Donner les formules de puissance moyenne, d’entropie et de corrélation. Montrer une vérification sur sinusoïde et une sur bruit blanc. Distinguer extraction et sélection.

## 3 · Protocole et modèles

- Dessiner le pli p8, les sept personnes d’entraînement et la validation interne groupée à trois plis. Localiser ANOVA, standardisation et réglage.
- Donner la grille exacte de `configs/config.yaml`. Distinguer les comparaisons à k-NN fixe du choix de modèle imbriqué.
- Justifier F1 macro, dispersion entre sujets, temps de calcul et tests appariés. Rappeler que huit personnes limitent la puissance statistique.

## 4 · Descripteurs et dimension

- Insérer `dimension.pdf` et trois lignes de `stability.tex`. Comparer à dimension égale, notamment à 10 et 18 colonnes, puis à la référence complète.
- Interpréter les variables retenues grâce à `catalog.csv`. Distinguer le coût de calcul d’une projection dense et celui d’une sélection d’entrées. Montrer un exemple de variables substituables dans `correlation.pdf`.
- Discuter le lien entre stabilité de Jaccard et performance. Une forte stabilité ne garantit pas une sélection discriminante.

## 5 · Généralisation et placements

- Extraire de `comparison.tex` les lignes du benchmark, la procédure imbriquée et la référence. Inclure la dispersion et deux confusions précises, issues des prédictions hors sujet.
- Insérer `placements.pdf`. Comparer le meilleur placement simple, la meilleure paire et les cinq IMU. Appliquer le seuil de `placement.json` et expliquer une éventuelle absence de compromis.
- Indiquer que le choix descriptif de placement est à confirmer sur d’autres personnes.

## 6 · Recommandation, limites et perspectives

- Formuler une recommandation conditionnelle selon la précision recherchée, les capteurs disponibles et le budget de calcul.
- Discuter les limites des sessions courtes, de la séparation gravité/mouvement, du filtre non causal et des temps mesurés sur ordinateur. Ne pas déduire une autonomie sur batterie de ces seules mesures.
- Proposer une validation externe, un filtre causal, des tests de déplacement du capteur et une mesure de consommation. Inclure les références et la commande de reproduction.

**Version cinq pages** — Regrouper discussion et recommandation sur la dernière page avec les résultats de placement. Réserver les tableaux complets au dépôt.

**Extension possible à 15–20 pages** — Ajouter un audit illustré de deux pages, les définitions et tests synthétiques sur deux pages, trois pages de résultats par sujet et classe, deux pages sur les sélecteurs et leur redondance, puis une à cinq pages d’analyse des erreurs, des contraintes embarquées et de reproductibilité.
