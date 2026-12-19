# CNN de zéro vs transfert d'apprentissage — Animals-10

Master IA · Cohorte de mars · Partie 7 (devoir). Auteur : **Mohamed Sow**

## 1. Objectif
Comparer, sur les 10 classes d'Animals-10, un **CNN entraîné de zéro** (famille A) et un **ResNet-18
préentraîné ImageNet à base gelée** (famille B), avec deux optimiseurs (SGD, Adam) chacun : 4 expériences
A1, A2, B1, B2, puis un test final unique sur les 2 configurations retenues sur la validation.

## 2. Environnement
- Python 3.14.3 · PyTorch 2.16.0+xpu · Torchvision 0.29.2+xpu · scikit-learn 1.10.0
- Matériel : Intel Arc Graphics (XPU), Windows — voir `artifacts/config.json` (généré par le notebook).
- Installation : `pip install -r requirements.txt` (puis torch/torchvision adaptés à votre machine).

## 3. Données
- Source : [Animals-10 (Kaggle)](https://www.kaggle.com/datasets/alessiocorrado99/animals10) — version **<n°>**, téléchargée le **18 décembre 2026**.
- Organisation attendue : `data/animals10/raw-img/{cane,cavallo,elefante,farfalla,gallina,gatto,mucca,pecora,ragno,scoiattolo}/`.
- Téléchargement : manuel (archive Kaggle) ou `kagglehub.dataset_download("alessiocorrado99/animals10")`.
- Chemin : variable d'environnement `ANIMALS10_ROOT` ou liste `DATA_ROOT_CANDIDATES` du notebook.
- Aucune exclusion nécessaire : l'audit a trouvé 0 fichier illisible et 0 doublon exact sur 26 179 images (49 RGBA, 1 niveaux de gris, 1 CMYK, convertis en RGB par `ImageFolder`).
- Les données ne sont **pas** versionnées.

## 4. Protocole
- Audit : fichiers illisibles et doublons exacts (MD5) exclus **avant** le split (`artifacts/exclusions.csv`) ; étiquettes contradictoires exclues.
- Split stratifié **70/15/15**, `random_state=42` : `artifacts/split.csv`, `artifacts/class_to_idx.json`. Mêmes partitions pour toutes les expériences.
- Images 128×128 ; train : `RandomResizedCrop(scale 0,6–1)`, flip horizontal, `ColorJitter` léger ; val/test : `Resize` + `CenterCrop` ; normalisation ImageNet.
- Batch 32 ; au plus 15 époques ; arrêt anticipé (patience 4) sur le **F1 macro de validation** ; scheduler cosinus ; seed 42.
- Learning rate : 3 valeurs par expérience, essais courts (3 époques, 25 % du train), choix sur la validation (`results/lr_search_*.csv`).
- Métriques par époque (train et val) : loss/image, accuracy, précision, rappel, F1 macro (sklearn, `labels=range(10)`, `zero_division=0`) sur toutes les prédictions de l'époque.
- Sélection : meilleur checkpoint par F1 macro val ; une configuration par famille ; test final une seule fois.

## 5. Lancer les expériences
1. Ouvrir `notebook.ipynb`, adapter la cellule « Paramètres du TP ».
2. Exécuter toutes les cellules dans l'ordre (`Run All`). Les checkpoints (`checkpoints/*.pt`, locaux) et les résultats
   (`results/`) sont régénérés ; une expérience déjà terminée est rechargée (`FORCE_RETRAIN = True` pour tout refaire).
3. Débogage rapide : `DEBUG = True` (petit sous-ensemble, résultats non valides, dossiers `*_debug`).
4. Rechargement/évaluation : section E du notebook (`load_checkpoint`, puis test).

## 6. Résultats
### Validation (4 expériences, seed 42, GPU Intel Arc, images 128 px, batch 32)

| Exp. | Famille | Optimiseur | LR retenu | Params entraînables | Meilleure époque | F1 macro val | Acc. val | Temps total | s/époque |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| A1 | CNN de zéro | SGD (mom. 0,9) | 0,01 | 1 241 578 | 15 / 15 | 0,8150 | 0,8299 | 70,4 min | 281,7 |
| A2 | CNN de zéro | Adam | 3e-4 | 1 241 578 | 14 / 15 | 0,8183 | 0,8314 | 65,0 min | 259,9 |
| B1 | ResNet-18 (base gelée) | SGD (mom. 0,9) | 0,03 | 5 130 | 3 (arrêt à 7) | 0,9084 | 0,9185 | 15,3 min | 130,9 |
| B2 | ResNet-18 (base gelée) | Adam | 1e-3 | 5 130 | 3 (arrêt à 7) | 0,9237 | 0,9300 | 15,3 min | 131,4 |

Sélection sur la validation : **A2** et **B2**.

### Test final (3 927 images, identiques pour les deux modèles)

| Modèle | Loss | Accuracy | Précision macro | Rappel macro | F1 macro | F1 macro val | Écart val − test |
|---|---:|---:|---:|---:|---:|---:|---:|
| A2 — CNN de zéro / Adam | 0,4895 | 0,8419 | 0,8331 | 0,8233 | 0,8274 | 0,8183 | −0,0091 |
| B2 — Transfert / Adam | 0,1986 | 0,9335 | 0,9295 | 0,9202 | 0,9245 | 0,9237 | −0,0007 |

### Par classe (test) — F1 (précision / rappel dans `results/per_class_test_*.csv`)

| Classe | Effectif | A2 | B2 |
|---|---:|---:|---:|
| Chien | 730 | 0,833 | 0,935 |
| Cheval | 393 | 0,803 | 0,912 |
| Éléphant | 217 | 0,846 | 0,933 |
| Papillon | 317 | 0,882 | 0,956 |
| Poule | 465 | 0,906 | 0,966 |
| Chat | 250 | 0,776 | 0,924 |
| Vache | 280 | 0,728 | 0,838 |
| Mouton | 273 | 0,774 | 0,871 |
| Araignée | 723 | 0,919 | 0,978 |
| Écureuil | 279 | 0,808 | 0,930 |

Confusions les plus fréquentes (vrai → prédit) — A2 : Chat→Chien 35, Cheval→Chien 33, Papillon→Araignée 30, Chien→Chat 28, Cheval→Vache 26 ;
B2 : Mouton→Vache 19, Cheval→Vache 16, Vache→Mouton 16, Chat→Chien 16, Vache→Cheval 14. Erreurs sur le test : 621 (A2), 261 (B2).

### Erreurs commentées (B2, erreurs les plus confiantes ; figure `results/erreurs_test_B2.png`)

| Fichier | Vrai → prédit | Observation | Hypothèse |
|---|---|---|---|
| `mucca/OIP-Clk22EfdRb623jSiUv3E6wHaEc.jpeg` | Vache → Poule (100 %) | L'image montre des poules : **étiquette erronée** (A2 se trompe aussi) | Bruit d'étiquettes du corpus |
| `mucca/OIP-G725phaTAmA_QdNdnqIWTwHaE8.jpeg` | Vache → Cheval (100 %) | L'image montre un cheval : **étiquette erronée** (A2 aussi) | Bruit d'étiquettes |
| `scoiattolo/OIP-uw1eVwUgXCHiBkVA5yU-wwHaFj.jpeg` | Écureuil → Chien (100 %) | L'image montre un chien (type yorkshire) : **étiquette erronée** | Bruit d'étiquettes |
| `farfalla/OIP-sv0Fa6e8tfGEbdouczQq_gHaFg.jpeg` | Papillon → Araignée (100 %) | Libellule/insecte à longues ailes, absent des 10 classes | Classe proche ambiguë ; corps allongé et pattes évoquent l'araignée |
| `scoiattolo/OIP-XCiSoZgoAOa_UTV8gjA0UQHaJl.jpeg` | Écureuil → Chien (99 %) | Écureuil vu de dos au sol, pose atypique | Peu d'exemples de cette vue ; queue et fond d'asphalte trompeurs |
| `scoiattolo/OIP-zwWLqRd95U-BjagmhkAgoQHaFK.jpeg` | Écureuil → Chat (98 %) | Tamia (rongeur rayé) mangeant, assis | Forme assise proche d'un petit félin ; rayures peu représentées |

Erreurs de A2 (`results/erreurs_test_A2.png`) : cheval étiqueté Vache (même image que ci-dessus), deux chihuahuas prédits Poule (99 %, vraie erreur du modèle),
gros plan de plumage orange prédit Araignée (texture), écureuil sur une branche prédit Araignée, gros plan d'araignée prédit Chien.

Figures : `results/courbes_apprentissage.png`, `convergence_val_f1.png`, `matrices_confusion_test*.png`, `erreurs_test_*.png`.

## 7. Analyse
**Convergence.** *Observation :* le transfert (B1, B2) atteint 95 % de son meilleur F1 macro de validation dès la 1re époque
et son meilleur checkpoint à l'époque 3 ; l'arrêt anticipé stoppe l'entraînement à l'époque 7. Le CNN de zéro progresse lentement :
95 % du maximum à l'époque 13 (A1) et 12 (A2), meilleur checkpoint à l'époque 15 (A1) et 14 (A2), donc encore en progression
quand le budget de 15 époques s'arrête. *Hypothèse :* avec davantage d'époques, A gagnerait encore quelques points ; le budget
commun de 15 époques est favorable à B.

**Surapprentissage.** *Observation :* aucune des quatre courbes ne montre de surapprentissage : le F1 de train (mesuré *avec augmentation*,
Dropout actif, poids en évolution) est **inférieur** au F1 de validation (écart −0,01 à −0,06). Pour B, le F1 de validation plafonne dès les
époques 2-3 alors que la base est gelée : *hypothèse :* la capacité de la tête linéaire (5 130 paramètres) est le facteur limitant, pas le surapprentissage.
*Contrôle de cohérence :* en rechargeant les checkpoints, le F1 de validation est strictement identique à celui de l'historique pour les quatre expériences, mais la loss de validation enregistrée pendant l'entraînement de A2 (1,94) est très supérieure à la valeur recalculée (0,58), cette dernière étant cohérente avec la loss de test (0,49) ; l'écart est faible pour B2 (0,204 vs 0,209) et modéré pour A1 (0,52 vs 0,62). Les prédictions étant identiques, seule la valeur de la loss est concernée ; nous n'avons pas identifié la cause (hypothèse non vérifiée : un artefact numérique de l'évaluation sur GPU XPU pendant l'entraînement). Nous retenons donc les loss recalculées après rechargement et nous nous appuyons surtout sur le F1 macro et l'accuracy. La loss de B1 est élevée dans les deux mesures (1,65 et 1,57) alors que son accuracy est de 0,92 : *hypothèse :* un learning rate SGD élevé (0,03) sur la tête produit des logits très grands et donc des erreurs très confiantes, que la loss pénalise fortement.

**Classes difficiles et erreurs.** *Observation :* la classe Vache est la plus difficile pour les deux modèles (F1 test 0,73 pour A2, 0,84 pour B2), suivie de Mouton (0,77 / 0,87).
Les confusions les plus fréquentes de B2 sont Mouton→Vache (19), Cheval→Vache (16), Vache→Mouton (16), Chat→Chien (16) ; celles de A2 sont Chat→Chien (35),
Cheval→Chien (33), Papillon→Araignée (30). *Hypothèse :* quadrupèdes de ferme de silhouettes proches sur fond d'herbe. Parmi les erreurs les plus confiantes, plusieurs sont dues à des
**étiquettes erronées** du corpus (un cheval et des poules dans le dossier `mucca`, un chien dans `scoiattolo`) : les deux modèles se trompent de la même façon, ce qui fixe un plafond de performance.
La classe la plus rare (Éléphant) n'est pas la plus mal classée : le déséquilibre (rapport 3,4) n'est pas le facteur dominant ici.

**Optimiseur et coût.** *Observation :* chez A, SGD et Adam sont à égalité (F1 val 0,815 vs 0,818, écart bien inférieur au bruit attendu d'une seule graine). Chez B, Adam fait mieux (0,924 vs 0,908, +1,5 point), sans répétition pour confirmer.
Les learning rates retenus sont **au bord de la grille** (A1 : 0,01 = la plus petite valeur ; B2 : 1e-3 = la plus grande) et la recherche courte (3 époques, 25 % du train) donne des F1 très bas pour A (≤ 0,28) : l'optimum réel
peut se situer hors grille. Coût : B s'entraîne à 131 s/époque (15 min au total, 5 130 paramètres entraînables) contre 260–282 s/époque (65–70 min, 1,24 M de paramètres) pour A, et
atteint un F1 test de 0,925 contre 0,827 (+9,7 points). *Hypothèse :* B est moins coûteux par époque car la base gelée ne participe pas à la rétropropagation.

**Validation vs test et limites.** Les écarts validation→test sont faibles (A2 : +0,009 ; B2 : +0,001), ce qui indique l'absence de fuite et une sélection non biaisée. Sur 3 927 images de test,
l'incertitude binomiale sur l'accuracy est d'environ ±1,1 point (A2) et ±0,8 point (B2) à 95 % : l'écart A/B est très au-delà, mais des écarts d'un point (comme SGD/Adam chez A) ne sont pas interprétables.
Limites : une seule graine, images réduites à 128 px, budget de 15 époques, grille de learning rate à trois valeurs, étiquettes bruitées, quasi-doublons non détectés.
**Améliorations réalistes :** plus d'époques et grille de learning rate élargie pour A ; fine-tuning de `layer4` pour B ; résolution 224 px ; plusieurs graines ; label smoothing et nettoyage des étiquettes
douteuses (sur train uniquement, documenté) ; ensembling des deux modèles.


## 8. Limites
Une seule graine ; images 128 px ; 15 époques max ; grille de 3 learning rates (valeurs retenues parfois au bord) ; quasi-doublons non détectés ; étiquettes bruitées conservées volontairement (aucune image retirée parce que difficile). Les améliorations proposées figurent en fin de section 7.


