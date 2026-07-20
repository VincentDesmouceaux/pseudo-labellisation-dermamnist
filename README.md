

<!-- AUTO_RESULTS_START -->

# Résultats automatiques — apprentissage semi-supervisé sur DermaMNIST

> Cette section est générée par `build_readme.py`. Toute modification
> effectuée entre les deux marqueurs automatiques sera remplacée au prochain lancement.

## 1. Configuration de l’expérience

- Dataset : **DermaMNIST**
- Classes : **7**
- Images d’entraînement : **7007**
- Images de test : **2005**
- Images réellement labellisées : **350**
- Images initialement non labellisées : **6657**
- Sélection initiale : **50 images par classe**

## 2. Pseudo-labellisation avec le CNN simple

Garde-fous utilisés :

- seuils comparés : **0,80**, **0,90** et **0,95** ;
- marge top 1 / top 2 : **0.20** ;
- maximum par classe et par itération : **100** ;
- maximum ajouté par itération : **10 %** ;
- maximum d’itérations : **3**.

### Résultats complets

| Seuil | Itération | Taille train | Pseudo-labels ajoutés | AUC | Accuracy | F1 macro |
| --- | --- | --- | --- | --- | --- | --- |
| 0.8000 | 0 | 350 | 0 | 0.8314 | 0.4893 | 0.2593 |
| 0.8000 | 1 | 494 | 144 | 0.8409 | 0.4773 | 0.2945 |
| 0.8000 | 2 | 662 | 168 | 0.8377 | 0.4384 | 0.2753 |
| 0.8000 | 3 | 879 | 217 | 0.8354 | 0.5022 | 0.2788 |
| 0.9000 | 0 | 350 | 0 | 0.8314 | 0.4893 | 0.2593 |
| 0.9000 | 1 | 460 | 110 | 0.8421 | 0.4459 | 0.2794 |
| 0.9000 | 2 | 639 | 179 | 0.8435 | 0.4948 | 0.2956 |
| 0.9000 | 3 | 755 | 116 | 0.8191 | 0.4299 | 0.2724 |
| 0.9500 | 0 | 350 | 0 | 0.8314 | 0.4893 | 0.2593 |
| 0.9500 | 1 | 454 | 104 | 0.8399 | 0.5342 | 0.2738 |
| 0.9500 | 2 | 560 | 106 | 0.8477 | 0.4973 | 0.2971 |
| 0.9500 | 3 | 665 | 105 | 0.8542 | 0.5476 | 0.3067 |

### Meilleure itération par seuil

| Seuil | Meilleure itération | Pseudo-labels ajoutés | AUC | Accuracy | F1 macro |
| --- | --- | --- | --- | --- | --- |
| 0.8000 | 1 | 144 | 0.8409 | 0.4773 | 0.2945 |
| 0.9000 | 2 | 179 | 0.8435 | 0.4948 | 0.2956 |
| 0.9500 | 3 | 105 | 0.8542 | 0.5476 | 0.3067 |

La baseline supervisée obtient une AUC de **0.8314**,
une accuracy de **0.4893** et un F1 macro de
**0.2593**.

La meilleure configuration globale selon le F1 macro utilise un seuil de
**0.95** à l’itération
**3**. Elle obtient :

- AUC : **0.8542**
- Accuracy : **0.5476**
- F1 macro : **0.3067**
- Taille du train : **665**
- Pseudo-labels ajoutés pendant cette itération :
  **105**

Par rapport à la baseline, les écarts sont :

- AUC : **+0.0227**
- Accuracy : **+0.0584**
- F1 macro : **+0.0474**

![Évolution du F1 macro](figures/pseudo_f1_macro.png)

![Évolution de l'accuracy](figures/pseudo_accuracy.png)

## 3. Propagation de labels : CNN simple contre ResNet18

Paramètres communs :

- `k = 10`
- `gamma = 1.0`
- `alpha = 0.2`
- labels initiaux : **350**

Les embeddings du CNN simple ont une dimension de **1 568**.
Les embeddings ResNet18 extraits après `avgpool` ont une dimension de **512**.

| Représentation | Labels connus | k | Gamma | AUC | Accuracy | F1 macro | Itérations | Convergence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SimpleCNN | 350 | 10 | 1.0000 | 0.7869 | 0.3965 | 0.2636 | 7 | True |
| ResNet18 avgpool | 350 | 10 | 1.0000 | 0.7900 | 0.3731 | 0.2686 | 7 | True |

Selon le F1 macro, les embeddings ResNet18 **améliorent** la
propagation par rapport au CNN simple. L’écart est de
**+0.0050**.

## 4. Analyse par classe

| Classe | Lésion | Précision CNN | Rappel CNN | F1 CNN | Précision ResNet | Rappel ResNet | F1 ResNet |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | actinic keratoses and intraepithelial carcinoma | 0.1111 | 0.2879 | 0.1603 | 0.1946 | 0.4394 | 0.2698 |
| 1 | basal cell carcinoma | 0.2236 | 0.3495 | 0.2727 | 0.2461 | 0.4563 | 0.3197 |
| 2 | benign keratosis-like lesions | 0.2362 | 0.2727 | 0.2532 | 0.3069 | 0.2636 | 0.2836 |
| 3 | dermatofibroma | 0.0545 | 0.5217 | 0.0988 | 0.0367 | 0.3913 | 0.0672 |
| 4 | melanoma | 0.2233 | 0.4126 | 0.2898 | 0.2685 | 0.3901 | 0.3181 |
| 5 | melanocytic nevi | 0.9143 | 0.4139 | 0.5698 | 0.9009 | 0.3729 | 0.5274 |
| 6 | vascular lesions | 0.1167 | 0.7241 | 0.2010 | 0.0511 | 0.6207 | 0.0945 |

Pour le mélanome, classe 4 :

- F1 CNN : **0.2898**
- Rappel CNN : **0.4126**
- F1 ResNet : **0.3181**
- Rappel ResNet : **0.3901**

![Matrice de confusion ResNet18](figures/confusion_resnet.png)

## 5. Influence de k et gamma sur ResNet18

Valeurs testées :

- `k ∈ {5, 10, 15}`
- `gamma ∈ {0.5, 1.0, 2.0}`
- `alpha = 0.2`

| k | Gamma | AUC | Accuracy | F1 macro | Itérations | Convergence | Lignes train réparées | Lignes test réparées | Secondes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | 0.5000 | 0.7587 | 0.3511 | 0.2399 | 7 | True | 1852 | 0 | 0.1723 |
| 5 | 1.0000 | 0.7588 | 0.3516 | 0.2405 | 7 | True | 1852 | 0 | 0.1868 |
| 5 | 2.0000 | 0.7588 | 0.3521 | 0.2405 | 7 | True | 1852 | 0 | 0.1985 |
| 10 | 0.5000 | 0.7899 | 0.3736 | 0.2691 | 7 | True | 564 | 0 | 0.1851 |
| 10 | 1.0000 | 0.7900 | 0.3731 | 0.2686 | 7 | True | 564 | 0 | 0.1904 |
| 10 | 2.0000 | 0.7903 | 0.3751 | 0.2691 | 7 | True | 564 | 0 | 0.1924 |
| 15 | 0.5000 | 0.8052 | 0.3860 | 0.2811 | 7 | True | 250 | 0 | 0.2006 |
| 15 | 1.0000 | 0.8052 | 0.3875 | 0.2820 | 7 | True | 250 | 0 | 0.1947 |
| 15 | 2.0000 | 0.8052 | 0.3870 | 0.2813 | 7 | True | 250 | 0 | 0.1948 |

La meilleure configuration selon le F1 macro est :

- `k = 15`
- `gamma = 1.0`
- AUC : **0.8052**
- Accuracy : **0.3875**
- F1 macro : **0.2820**
- Itérations avant arrêt : **7**
- Convergence : **True**

![Effet de k et gamma sur le F1](figures/resnet_grid_f1_macro.png)

![Effet de k et gamma sur la convergence](figures/resnet_grid_n_iter.png)

## 6. Distribution des labels propagés

| Classe | Nom | Nombre propagé | Pourcentage |
| --- | --- | --- | --- |
| 0 | actinic keratoses and intraepithelial carcinoma | 1017 | 15.28 |
| 1 | basal cell carcinoma | 631 | 9.48 |
| 2 | benign keratosis-like lesions | 707 | 10.62 |
| 3 | dermatofibroma | 752 | 11.30 |
| 4 | melanoma | 919 | 13.81 |
| 5 | melanocytic nevi | 1395 | 20.96 |
| 6 | vascular lesions | 1236 | 18.57 |

La classe la plus représentée après propagation est la classe
**5 —
melanocytic nevi**, avec
**1395 images**, soit
**20.96 %** des labels propagés.

![Distribution des labels propagés](figures/resnet_propagated_distribution.png)

## 7. Approche hybride

L’approche hybride associe les **350 vrais labels** aux
pseudo-labels produits par le CNN avec un seuil de **0.95**.

- Pseudo-labels effectivement ajoutés : **115**
- Total de nœuds labellisés avant propagation : **465**
- Objectif demandé : environ **1000 nœuds**

| Méthode | Labels connus | k | Gamma | AUC | Accuracy | F1 macro | Itérations | Convergence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SimpleCNN | 350 | 10 | 1.0000 | 0.7869 | 0.3965 | 0.2636 | 7 | True |
| ResNet18 avgpool | 350 | 10 | 1.0000 | 0.7900 | 0.3731 | 0.2686 | 7 | True |
| ResNet18 hybride | 465 | 10 | 1.0000 | 0.8026 | 0.4364 | 0.2852 | 7 | True |

L’approche hybride **améliore** le F1 macro de
**+0.0166** par rapport à ResNet18 avec seulement
350 vrais labels.

## 8. Conclusion

La pseudo-labellisation améliore le modèle supervisé initial, mais la
meilleure itération n’est pas nécessairement la dernière. Une baisse du
F1 macro malgré une AUC stable ou croissante signale que les nouveaux
pseudo-labels peuvent renforcer les erreurs ou les classes majoritaires.

Pour la propagation, la comparaison CNN / ResNet doit être interprétée
avec le F1 macro et les scores par classe, en particulier le rappel du
mélanome. Une accuracy élevée ne suffit pas à garantir une amélioration
équilibrée des sept classes.

L’analyse de `k` et `gamma` montre que la structure du graphe influence
à la fois la diffusion des labels, la convergence et les performances.
Enfin, l’approche hybride n’est utile que si les pseudo-labels ajoutés
sont suffisamment fiables et correctement répartis entre les classes.

<!-- AUTO_RESULTS_END -->
