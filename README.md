# Détection de fractures du poignet avec YOLO11

Projet personnel d'apprentissage : entraîner un détecteur d'objets (YOLO11n) à retrouver les zones de fracture annotées sur des radiographies pédiatriques du poignet, puis analyser ses erreurs et le présenter dans une petite interface.

> **Outil éducatif.** Ce modèle imite les annotations de spécialistes sur un seul jeu de données. Il n'a fait l'objet d'aucune validation clinique et ne doit pas servir à poser un diagnostic.

## Données

- Jeu de données : **GRAZPEDWRI-DX** (radiographies pédiatriques du poignet, annotées au format YOLO).
- 20 327 images, 6 091 patients.
- Une seule classe conservée pour l'entraînement : `fracture`. Les autres classes (lettre L/R, métal, signes indirects, classes très rares) sont retirées des annotations.
- Source : Nagy E., Janisch M., Hržić F., Sorantin E., Tschauner S. (2022). *A pediatric wrist trauma X-ray dataset (GRAZPEDWRI-DX) for machine learning.* Scientific Data 9, 222. https://doi.org/10.1038/s41597-022-01328-z
- Données : https://doi.org/10.6084/m9.figshare.14825193 (licence CC BY 4.0).
- Le jeu de données complet n'est pas redistribué dans ce dépôt. Quelques radiographies sont reproduites à titre d'illustration, avec des boîtes ajoutées pour le projet.

### Découpage par patient

Un même patient a souvent plusieurs radios (deux vues par examen, plusieurs examens). Découper par image mettrait des radios quasi identiques à la fois en entraînement et en test et gonflerait les scores. Le découpage est donc fait **par patient** (70 / 15 / 15 %, graine fixe) :

| Groupe | Patients | Images |
|---|---|---|
| train | 4 263 | 14 180 |
| val | 913 | 3 198 |
| test | 915 | 2 949 |

Aucun patient n'apparaît dans deux groupes (vérifié).

## Entraînement

- Modèle : YOLO11n pré-entraîné, 30 époques, images 640 px, batch 16.
- Matériel : GPU portable RTX 3050 (6 Go), environ 1 h 35 d'entraînement.
- Le test n'est jamais utilisé pendant l'entraînement. Le suivi des runs est enregistré avec MLflow.

  ![Courbes d'entraînement](docs/results.png)
  

## Résultats sur le test (2 949 images jamais vues)
![Vraies boîtes et prédictions sur un lot d'images du test](docs/comparaison_test.png)

| Précision | Rappel | mAP50 | mAP50-95 |
|---|---|---|---|
| 0,915 | 0,852 | 0,921 | 0,539 |

Les scores de validation étaient proches (0,898 / 0,848 / 0,916 / 0,543).

![Courbe précision-rappel sur le test](docs/BoxPR_curve.png)
![Courbe F1 selon le seuil de confiance](docs/BoxF1_curve.png)


Sur un lot d'images du test, les boîtes des spécialistes (premier visuel) 
![Vraies boîtes annotées par les spécialistes](docs/val_batch0_labels.jpg)

et celles du modèle avec leur confiance (second visuel). 

rq : ces annotations ont ete faites par le modele entrainé pas YOLO pas des annotations des specialistes !!!!


![Boîtes prédites par le modèle](docs/val_batch0_pred.jpg)
### Effet du seuil de confiance

Le seuil de confiance règle le compromis entre fausses boîtes et fractures ratées (comptage réalisé sur le test, une boîte est juste si IoU ≥ 0,5) :

| Seuil | Fractures trouvées / 2 521 | Fausses boîtes | Précision | Rappel | F1 |
|---|---|---|---|---|---|
| 0,10 | 2 312 | 602 | 0,793 | 0,917 | 0,851 |
| 0,25 | 2 218 | 276 | 0,889 | 0,880 | 0,885 |
| 0,30 | 2 184 | 224 | 0,907 | 0,866 | 0,886 |
| 0,40 | 2 119 | 159 | 0,930 | 0,841 | 0,883 |
| 0,70 | 1 311 | 16 | 0,988 | 0,520 | 0,681 |

Le F1 est quasi constant entre 0,25 et 0,40 ; l'interface utilise **0,30** par défaut, avec un curseur. Ce seuil a été choisi sur le test : un choix rigoureux se ferait sur la validation.

### Analyse des erreurs

À un seuil de 0,25, 303 fractures sur 2 521 sont ratées. En regardant la meilleure boîte proposée par le modèle pour chacune :

- 44 % (133) : boîte bien placée mais confiance trop basse.
- 24 % (74) : boîte proche mais mal cadrée (IoU entre 0,3 et 0,5).
- 32 % (96) : fracture non vue (IoU < 0,3).

Presque la moitié des erreurs vient donc du seuil de confiance et du cadrage plutôt que d'une fracture invisible pour le modèle.


## Interface

L'application Streamlit permet de déposer une radio, de régler le seuil de confiance, de survoler chaque zone détectée (infobulle) et de voir un agrandissement. Un second onglet compare les boîtes du modèle aux annotations lorsque la radio provient du jeu de données (fichier `app/annotations.json`, non fourni dans ce dépôt, voir ci-dessous).

```
pip install -r requirements.txt
cd app
streamlit run app.py
```

Sans `annotations.json`, l'onglet de comparaison indique simplement que la radio n'est pas dans le jeu de données ; l'onglet de détection fonctionne normalement.

## Contenu du dépôt

- `01_fractures_yolo11.ipynb` : téléchargement, exploration, préparation, entraînement, évaluation et analyse des erreurs.
- `app/` : interface Streamlit et poids du modèle (`best.pt`).
- `requirements.txt` : dépendances de l'interface.

## Limites

- Un seul hôpital et un seul jeu de données : rien ne garantit les mêmes performances sur d'autres appareils ou d'autres populations.
- Un seul découpage et un seul entraînement : les écarts de quelques centièmes entre deux scores ne sont pas significatifs.
- Le modèle reproduit des annotations ; une confiance élevée ne prouve ni la présence d'une fracture ni la qualité du cadrage de la boîte.
- Beaucoup de fractures pédiatriques sont peu visibles à l'œil non spécialiste ; les boîtes désignent des zones à examiner, pas un diagnostic.
