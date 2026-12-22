# HAR-DSADS — Reconnaître une activité avec moins de capteurs

Peut-on reconnaître 19 activités humaines à partir de capteurs portés sur le corps tout en réduisant le nombre de caractéristiques, le nombre de capteurs et le coût de calcul sans dégrader sensiblement les performances ?

Ce projet compare différentes représentations des signaux DSADS, les projections et la sélection de variables. Pour évaluer la reconnaissance chez une personne inconnue, chaque expérience réserve à tour de rôle un participant entier au test.

## KinéLab · Interface d’observation

**Accès immédiat hors ligne** — Ouvrir [observation.html](observation.html) dans un navigateur récent en conservant le dossier `interface/` à côté du fichier. La vue contient les 152 segments s60 de DSADS, soit un extrait par couple activité–sujet. Les prédictions sont précalculées avec le modèle du projet. Les statistiques LOSO couvrent les 9 120 fenêtres.

**Accès à tous les segments** — Depuis la racine du projet sous PowerShell, exécuter

```powershell
.\.venv\Scripts\python.exe observation.py
```

Le serveur ouvre [KinéLab sur le poste local](http://127.0.0.1:8766/). Garder la console ouverte et utiliser Ctrl+C pour arrêter. Le mode complet demande le ZIP UCI dans `data/raw/` et le modèle enregistré. Aucun envoi de données à un serveur distant. Le port se règle dans `report.dashboard_port`. Utiliser `--no-browser` pour démarrer sans ouverture automatique.

- **Observation** — Choisir activité, sujet, segment, puis capteur. Cliquer sur une IMU de la silhouette pour changer de placement. Survoler les courbes, masquer un axe, lancer la lecture ou consulter le spectre. Les indicateurs physiques utilisent la norme des trois axes bruts. La prédiction du modèle exploite toujours les 45 canaux, quel que soit le canal regardé. Le sujet p8 est exclu de l’entraînement du modèle livré.
- **Performances** — Explorer les erreurs de classification sur un sujet ou sur tous les sujets. Cliquer sur une case de la matrice pour obtenir les effectifs associés.
- **Expériences** — Filtrer et trier les scénarios. Ouvrir une ligne pour étudier sa matrice de confusion. L’export CSV suit la vue courante et contient les trois axes bruts dans la vue Observation.

Le fichier `interface/data.js` est régénéré en fin d’entraînement. Pour l’actualiser seul, lancer `python -m src.dashboard` depuis l’environnement du projet. Les extraits reprennent les valeurs UCI converties en float32, sous la licence et l’attribution indiquées ci-dessous. La [silhouette](interface/asset.md) sert au choix du placement. Elle ne représente pas la posture mesurée.

## Résultats sur les huit sujets

**Deux placements suffisent pour retrouver le F1 du k-NN de référence à quatre décimales.** Le torse et la jambe gauche donnent 0,90036 avec 534 variables, contre 0,90037 avec les cinq IMU et 1 335 variables. Le meilleur placement seul, la jambe gauche, atteint 0,8485. Aucune IMU isolée ne satisfait le seuil fixé à 0,88037. Cette comparaison porte sur le k-NN fixe. Le modèle Extra Trees livré utilise les cinq IMU.

L’audit retrouve 9 120 segments, 480 par activité, 1 140 par personne et 60 par couple activité-personne. Aucun NaN, Inf ou canal constant par segment. Le catalogue contient 705 variables temporelles et 630 fréquentielles.

| Procédure | Variables ou axes | F1 macro moyen ± écart-type | Exactitude |
|---|---:|---:|---:|
| Choix imbriqué, Extra Trees dans les 8 plis | 1 335 | **0,9461 ± 0,0331** | 95,14 % |
| k-NN fixe, catalogue complet | 1 335 | 0,9004 ± 0,0239 | 91,21 % |
| k-NN fixe, temps seul | 705 | 0,9105 ± 0,0281 | 92,08 % |
| k-NN fixe, fréquence seule | 630 | 0,7626 ± 0,0602 | 78,00 % |
| k-NN fixe, ACP | 18 | 0,8853 ± 0,0326 | 89,65 % |
| k-NN fixe, LDA | 18 | 0,9188 ± 0,0260 | 92,79 % |
| k-NN fixe, torse et jambe gauche | 534 | 0,9004 ± 0,0247 | 90,66 % |

![Effet du nombre de variables sur le F1](artifacts/dimension.png)

**Projection ou sélection ?** La LDA exploite les classes pour projeter le catalogue, ce qui peut préserver des contrastes peu visibles dans la variance totale. À 18 axes, elle gagne 3,35 points de F1 sur l’ACP, avec un ajustement plus lent sur ce poste (7,41 s contre 1,15 s par pli). RFE conserve 18 variables identifiables et atteint 0,8418. Son Jaccard de 0,1183 montre combien les supports varient. À l’inverse, ANOVA à 18 variables est stable (0,7642), mais retient des descripteurs [très corrélés](artifacts/correlation.png) (moyenne absolue de 0,7766) pour un F1 de 0,6081. Une partie des variables décrit plusieurs fois la même posture.

**Erreurs à examiner.** Sur 480 segments « debout », 95 sont classés « debout sans bouger dans l’ascenseur ». Les deux marches sur tapis sont confondues dans 120 cas au total. Le [détail par classe](artifacts/per_class.csv) et la [matrice de confusion](artifacts/confusion.png) permettent de tester l’hypothèse que des contextes différents produisent parfois des cinématiques proches.

**Modèle fourni.** Les trois classifieurs diffèrent sur ces huit sujets (Friedman asymptotique, p ≈ 0,0008). L’écart moyen Extra Trees contre k-NN réglé vaut 4,63 points de F1 (Wilcoxon corrigé par Holm, p ≈ 0,0234). Les scores individuels de la procédure imbriquée vont de 0,8815 à 0,9877. Le sujet p8 prédéfini est le plus difficile. Son pipeline retient toutes les variables, 48 arbres et au moins trois exemples par feuille. Il obtient 0,8815 de F1 macro sur les 1 140 segments de p8 et 17 bonnes réponses sur les 19 exemples de la démo. Le modèle rechargé reproduit exactement la matrice de confusion de ce pli.

Le premier calcul complet, archive locale et trois plis parallèles, a pris environ 13 min 23 s, dont 109 s d’extraction. Le diagnostic spectral illustré plus bas a été exécuté séparément lors de cette mesure et est désormais inclus dans `main.py`.

## Exécution

Python 3.13, environnement isolé recommandé. Depuis la racine du projet, sous PowerShell, créer puis activer l’environnement lors d’une installation neuve.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Sous Linux ou macOS, remplacer la commande d’activation par `source .venv/bin/activate`. Avec uv, utiliser `uv venv --python 3.13` puis `uv pip install -r requirements.txt`.

| Commande | Résultat |
|---|---|
| `python test.py` | Recharge le pipeline fourni et reconnaît les 19 segments de démonstration hors ligne. |
| `python -m pytest -q` | Vérifie schéma, signaux, métriques et isolation des sujets sans télécharger DSADS. |
| `python main.py` | Télécharge ou vérifie le ZIP, audite, extrait, entraîne, compare les scénarios, réécrit les résultats et le modèle. |
| `python main.py --config configs/config.yaml` | Utilise explicitement la configuration indiquée. Les chemins du YAML sont relatifs à la racine du dépôt. |
| `python test.py --input mes_fenetres.npy` | Prédit pour un segment ou un lot personnalisé. |

Le modèle et les exemples sont indépendants du ZIP. Charger uniquement un fichier joblib de confiance. Les dépendances optionnelles XGBoost et LightGBM sont indiquées en commentaires dans [requirements.txt](requirements.txt). Installer le paquet concerné avant d’activer son modèle.

Sur le poste où le projet a été préparé, les dépendances sont déjà dans `.venv`. La commande `.\.venv\Scripts\python.exe test.py` fonctionne sans activation.

## Données et contrat d’entrée

Source originale et attribution des extraits de démonstration — B. Barshan et K. Altun (2010), [Daily and Sports Activities, UCI 256](https://doi.org/10.24432/C5C59F), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Les fichiers de démonstration reprennent les valeurs brutes converties en float32 et regroupées en NPZ. L’archive intégrale reste ignorée par Git. Pour un entraînement hors ligne, placer [le ZIP UCI](https://archive.ics.uci.edu/static/public/256/daily+and+sports+activities.zip) dans `data/raw/dsads.zip` sans le décompresser. Son SHA-256 est contrôlé avant lecture.

Un fichier NPY contient un tableau de forme `(125, 45)` ou `(N, 125, 45)`. Un NPZ contient la clé `X` et éventuellement `y` de forme `(N,)` codé de 0 à 18. L’identifiant UCI a01 correspond à 0. Conserver les unités, le repère et la cadence de 25 Hz de DSADS. Chaque segment représente cinq secondes.

| Colonnes Python | IMU |
|---|---|
| 0 à 8 | T · torse |
| 9 à 17 | RA · bras droit |
| 18 à 26 | LA · bras gauche |
| 27 à 35 | RL · jambe droite |
| 36 à 44 | LL · jambe gauche |

Dans chaque groupe, l’ordre est accélération x/y/z, vitesse angulaire x/y/z, puis champ magnétique x/y/z. Le mapping intégral est sauvegardé dans [les métadonnées](models/best_model_meta.json).

## Pourquoi ces transformations ?

1. **Contrôle du signal.** Le chargeur refuse les doublons, les segments manquants et les formes incohérentes. L’audit compte NaN, Inf et canaux constants avant traitement. L’interpolation reste dans une fenêtre et un canal. Elle prolonge les bords, avec repli à zéro si aucune valeur n’est disponible. Un tel canal exige un diagnostic matériel.
2. **Filtrage.** Le Butterworth d’ordre 3 à 10 Hz atténue les fluctuations proches de Nyquist (12,5 Hz) avant la dérivation. Le passage aller-retour évite le déphasage mais nécessite tout le segment. C’est une hypothèse de travail pour le traitement hors ligne. Mettre `cutoff_hz: null` pour étudier l’effet du lissage dans une autre exécution.
3. **Représentation.** Les axes gardent la posture. Les normes atténuent l’effet d’une rotation du repère. Le jerk approxime la dérivée de l’accélération. Un passe-bas à 0,3 Hz estime la composante lente de l’accélération. Le résidu approxime le mouvement, avec des effets de bord possibles sur cinq secondes. Si des sous-fenêtres sont activées, leurs descripteurs sont moyennés dans le segment parent.
4. **Temps et spectre.** Moyenne, écart-type, quartiles, énergie moyenne, changements de signe et corrélations inter-axes décrivent niveau et dispersion. Après centrage, la FFT unilatérale fournit fréquence dominante, entropie normalisée et puissance dans quatre bandes délimitées par 0, 1, 3, 6 et 12,5 Hz. La résolution nominale est de 0,2 Hz. Les bandes excluent la borne haute sauf Nyquist. La puissance cumulée retrouve la variance. Les corrélations indéfinies et fréquences d’un signal constant valent zéro par convention.

L’extraction utilise des opérations NumPy et SciPy sur le lot complet. La boucle de lecture porte sur les fichiers. Les boucles de calcul parcourent les IMU, les groupes et les descripteurs. Aucun ajustement statistique interfenêtres n’intervient à ce stade.

![Spectres de trois activités et seuil du filtre](artifacts/signals.png)

Sur p1 à p7, le pic du spectre moyen de la norme de l’accélération du torse passe de **1,6 Hz** en marche sur parking à **2,6 Hz** en course sur tapis. Les deux pics sont sous la coupure de 10 Hz. Le filtrage abaisse cependant l’écart-type médian de 10,14 à 9,21 en course et de 1,53 à 1,51 en marche. Il atténue donc davantage certaines activités. Ces [mesures descriptives](artifacts/signal_stats.csv) ne démontrent pas à elles seules un gain de classification.

## Deux comparaisons distinctes

**Choix du modèle.** Chaque pli externe `LeaveOneGroupOut` isole une personne. Une grille `GroupKFold` à trois plis sur les sept autres choisit le budget ANOVA (50, 150 ou toutes les colonnes) et les hyperparamètres. Chaque candidat réapprend le filtre, le scaler et le classifieur dans son propre pipeline. Les modèles actifs sont k-NN (5 ou 11 voisins pondérés par distance), arbre de décision (profondeur 12 ou libre) et Extra Trees (48 arbres, feuilles de taille minimale 1 ou 3). Les autres modèles classiques restent configurables dans [le registre](src/model.py) et [le YAML](configs/config.yaml). La liste définitive des modèles du cours reste à confirmer.

La ligne `nested` donne la performance de la procédure qui choisit, dans chaque pli, le meilleur score interne de F1 macro. Les moyennes de test externes ne décident pas du modèle déployé. Le fichier fourni est le pipeline du pli p8 fixé à l’avance, réajusté sur p1 à p7. Les 19 exemples sont les segments s60 de p8, inclus dans son pli de test. Ils démontrent l’inférence sur un sujet absent de cet apprentissage. Ils ne constituent pas une seconde validation indépendante. Comme dans tout LOSO, p8 intervient dans l’entraînement des sept autres plis.

**Étude des variables.** Les comparaisons suivantes gardent un k-NN à cinq voisins pondérés pour isoler l’effet de chaque intervention.

- Temps seul, fréquence seule, axes filtrés seuls, dérivés seuls et catalogue complet.
- ACP aléatoire à graine fixe et LDA supervisée. Dix-huit axes au maximum pour la LDA à dix-neuf classes.
- Variance brute, ANOVA, information mutuelle après discrétisation en déciles du pli, élimination récursive par arbre et importance Extra Trees. La variance dépend des unités et favorise les grandes amplitudes. La régularisation L1 et la sélection séquentielle avant groupée sont aussi disponibles. Donner une liste de budgets à `l1` ou `sequential` pour les lancer. La recherche séquentielle peut être très coûteuse sur le catalogue complet.
- Les cinq placements simples, les dix paires et les cinq IMU ensemble. Le minimum descriptif est le plus petit ensemble à deux points absolus de F1 de la référence complète ou mieux. Les ex æquo de taille sont départagés par le F1. Ce choix exploratoire doit être confirmé sur d’autres personnes.

Aucune augmentation n’est appliquée. La sélection conserve les noms des variables. Une projection exige en général de calculer toutes les entrées. Le pipeline livré extrait le catalogue avant de sélectionner, donc la réduction de dimension ne mesure pas directement un gain d’autonomie.

## Lire les sorties

| Fichier dans [artifacts](artifacts/) | Contenu |
|---|---|
| `audit.json`, `catalog.csv` | Effectifs et qualité du tenseur, puis origine de chaque colonne. Les anomalies éventuelles sont détaillées dans `anomalies.csv`. |
| [comparison.md](artifacts/comparison.md), `summary.csv` | F1 macro, exactitude, exactitude équilibrée, temps et dispersion. La dimension indiquée pour un réglage variable est la moyenne des plis. |
| `folds.json`, `per_class.csv` | Partitions, grilles, scores internes, supports, variance expliquée de l’ACP, confusions et F1 par classe. Les indices des supports commencent à zéro dans le catalogue. |
| [stability.md](artifacts/stability.md), `correlation.json` | Jaccard moyen des 28 paires de plis, corrélation absolue moyenne hors diagonale sur l’apprentissage et matrice illustrée. |
| `statistics.json`, `placement.json` | Friedman et Wilcoxon bilatéraux appariés par personne avec correction de Holm, puis placement minimal. |
| `timing.json`, `run.log` | Durées globales et journal local. Le temps d’ajustement du benchmark inclut la grille et le réajustement. Celui de la procédure imbriquée cumule les candidats. |

Les scores sont des moyennes ± écarts-types échantillonnaux entre les huit personnes. Les temps de prédiction portent sur un pli hors extraction. Plusieurs plis peuvent tourner ensemble. La durée totale diffère donc de la somme des durées individuelles. Les tests appariés restent exploratoires avec huit personnes et des jeux d’apprentissage recouvrants.

Les graphiques sont exportés en PNG à 300 dpi et PDF vectoriel. Les trames du [rapport](docs/report_outline.md) et de la [soutenance](docs/slides_outline.md) détaillent la présentation.
