# CI7 : Représentations contrastives

## Exercice 0 

En sortie j'ai : 
* **Torchvision :** `0.20.1+cu121`
* **TensorBoard :** `2.20.0`
* **GPU utilisé :** `NVIDIA H100 NVL` (100,0 Go de VRAM, support matériel `bf16 : True`) avec 4 CPU alloués au job.

## Exercice 1

Vérification de la perte sur CPU :

![terminal](verif_ex1.png)

### Question 1

Les résultats : 
![terminal](verif_ex1.png)
</br>
La perte des deux vues identiques est petites, car il s'agit de deux vues d'une image identique, donc la similairtié de celles ci vaut . La perte des vues indépendantes est élevée (6.3559), car la vue positive est aléatoire et ne se distingue pas des 510 négatifs, ce qui ramène le modèle au niveau du hasard (environ $\log(511) \approx 6.24$). La dernière perte vaut exactement $\log(2N - 1)$ (6.2364), car tous les vecteurs ayant une similarité de 1 entre eux, tous les termes du softmax deviennent identiques et le modèle attribue une probabilité uniforme de $\frac{1}{511}$ à chaque vue. </br>
La perte initiale (6.8997) est très proche de $\log(2N - 1)$ (6.930), avec un écart de 0.030 (environ $0,4\,\%$). Cela est dû au fait que les poids du ResNet-18 sont initialisés aléatoirement et l'encodeur ne sait pas encore rapprocher deux vues augmentées d'une même image. Le modèle répartit donc presque uniformément la probabilité sur les $1023$ vues candidates. 

### Question 2

Pour $N = 512$ images par batch, SimCLR génère 2 vues augmentées par image, soit $2N = 1024$ vues au total dans le batch :
$$(2N \times 2N) = (1024 \times 1024)$$
Le nombre de négatif par ancre : $$2N - 2 = 1022$$ 
La mémoire de la matrice des logits en fp32 : $$1024 \times 1024 \times 4\text{ octets} = 4\,194\,304\text{ octets} \approx \mathbf{4,19\text{ Mo}}$$
peak_gb = 2,64 Go donc la matrice des logits représente une infime partie de la mémoire utilisée. La mémoire apsse principalement dans les activations. 

### Question 3 

On voit que l'accuracy augmente. 
![accuracy](acc_ex1.png)
</br>

![courbes](ex1.png)

Elle diminue de façon très régulière de 6.900 (départ quasi aléatoire) jusqu'à 3.0804 à l'époque 30. Le réseau réussit de mieux en mieux à rapprocher les deux vues d'une même image et à repousser les autres.
Même si la perte semble ralentir très légèrement à la toute fin (à cause du *learning rate* qui atteint `0` à l'époque 30, ce qui fige les poids), la courbe de la perte descend encore nettement et la précision k-NN est toujours en forte hausse entre les époques 20 (`0.7409`), 25 (`0.7687`) et 30 (`0.7804`). Aucune des deux n'a atteint de véritable plateau : 30 époques ne suffisent donc pas à faire converger SimCLR. 

### Question 4
Il y a 1022 négatifs. CIFAR-10 comporte 10 classes équilibrées tirées uniformément dans le batch. Pour une ancre donnée, chaque autre image du batch a donc une probabilité de $\frac{1}{10} = \mathbf{10\,\%}$ d'appartenir à la même classe qu'elle. Ainsi cela représente en moyenne $1\,022 \times 0,10 \approx 102$ vues (c'est-à-dire environ 51 autres images de la même classe) traitées à tort comme des négatifs. Cela est gênant car ça introduit du bruit dans le gradient et ralentit la formation de groupes compacts par classe.

### Question 5 
Comme les embeddings $z_i$ sont normalisés sur l'hypersphère ($\Vert{}z_i\Vert{}_2 = 1$), la similarité cosinus d'une vue avec elle-même vaut toujours exactement :$$s_{ii} = z_i^\top z_i = \Vert{}z_i\Vert{}_2^2 = 1$$ Sur la diagonale, le logit vaut donc systématiquement $s_{ii} / \tau = 1 / \tau$ (soit $5$ pour $\tau = 0,2$), ce qui est la valeur maximale possible.Puisque $s_{ii} = 1$ est une constante indépendante de la direction de $z_i$, son gradient par rapport à $z_i$ est nul ($\nabla_{z_i} s_{ii} = 0$).

## Exercice 2 

### Quesiton 1

| Modèle / Tag | Époque | Espace | k-NN (`k=20`) | Sonde linéaire | Tête propre (`results_sup.csv`) | Temps d'entraînement |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Encodeur aléatoire (`random`) | — | `h` | `0.3901` | `0.4264` | — | — |
| **Mon SimCLR (`e30`)** | 30 | `h` | **`0.7800`** | **`0.8110`** | — | `8.3 min` (MIG) |
| Enseignant (`teacher-ep10`) | 10 | `h` | `0.6687` | `0.7315` | — | — |
| Enseignant (`teacher-ep25`) | 25 | `h` | `0.7034` | `0.7593` | — | — |
| Enseignant (`teacher-ep50`) | 50 | `h` | `0.7264` | `0.7700` | — | — |
| Enseignant (`teacher-ep100`) | 100 | `h` | `0.7140` | `0.7751` | — | — |
| Enseignant (`teacher-ep200`) | 200 | `h` | `0.7503` | `0.7957` | — | — |
| Enseignant (`teacher-ep500`) | 500 | `h` | `0.8753` | `0.8887` | — | `51 min` |
| Supervisé (`sup-e30`) | 30 | `h` | `0.9271` | `0.9270` | **`0.9260`** | `3.8 min` (L4) |

### Question 2

Entre les époques 10 et 200, la précision progresse relativement lentement (0.7315 → 0.7957 en sonde linéaire, et le k-NN baisse même légèrement entre les époques 50 et 100 : 0.7264 → 0.7140). En revanche, elle bondit entre les époques 200 et 500 (0.7503 → 0.8753 en k-NN, 0.7957 → 0.8887 en sonde linéaire).
Ce comportement est directement lié à la décroissance en cosinus du taux d'apprentissage (learning rate) sur 500 époques : tant que l'entraînement n'est qu'aux époques 10 à 200, le learning rate reste élevé, ce qui empêche le modèle de se stabiliser finement dans un bon minimum. Ce n'est qu'en fin d'entraînement, lorsque le lr décroît fortement vers 0, que les représentations se structurent proprement.
</br>
Mon run complet e30 meilleur que le checkpoint teacher-ep25 (0.7800 vs 0.7034 en k-NN, et 0.8110 vs 0.7593 en sonde linéaire) — il dépasse le checkpoint de l'époque 200 (0.7503 / 0.7957).
Cela s'explique par le fait que e30 a effectué toute sa décroissance en cosinus jusqu'à un learning rate nul, ce qui lui a permis de converger localement. À l'inverse, teacher-ep25 est une étape intermédiaire d'un long run de 500 époques dont le lr est encore proche de sa valeur maximale.
</br>
Avec 100 % des étiquettes, SimCLR est beaucoup plus coûteux que le supervisé : il faut 500 époques (51 min) pour atteindre 0.8887 en sonde linéaire, alors que le modèle supervisé atteint déjà 0.9260 en seulement 30 époques (3.8 min). En revanche, dès que les étiquettes deviennent rares (10 %), le compromis s'inverse : le supervisé s'effondre à 0.6456 tandis que les représentations SimCLR restent très performantes (0.7744 pour e30, 0.8733 pour teacher-ep500).

### Question 3

| Modèle | Fraction d'étiquettes | Sonde sur `h` (dim 512) | Sonde sur `z` (dim 128) | Écart (`h - z`) |
| :--- | :---: | :---: | :---: | :---: |
| **Mon SimCLR (`e30`)** | 100 % | **`0.8110`** | `0.7612` | **`+0.0498`** (+5,0 pts) |
| **Mon SimCLR (`e30`)** | 10 % | **`0.7744`** | `0.7423` | **`+0.0321`** (+3,2 pts) |
| **Mon SimCLR (`e30`)** | 1 % | **`0.6890`** | `0.6531` | **`+0.0359`** (+3,6 pts) |
| **Enseignant (`ep500`)** | 10 % | **`0.8733`** | `0.8638` | **`+0.0095`** (+1,0 pt) |
| **Enseignant (`ep500`)** | 1 % | **`0.8070`** | `0.7957` | **`+0.0113`** (+1,1 pt) |

Dans tous les cas mesurés, la sonde linéaire obtient une meilleure précision sur $h$ (la sortie du ResNet-18) que sur $z$ (la sortie de la tête de projection MLP). L'écart atteint +5,0 points pour e30 avec 100 % des étiquettes, et reste d'environ +1 point même après 500 époques.</br>
La perte NT-Xent est appliquée sur $z$, ce qui pousse la tête de projection à supprimer des informations sensibles aux augmentations (comme la couleur). Après le pré-entraînement, on jette donc cette tête : l'espace $h$, situé avant, conserve une représentation plus riche et permet à la sonde linéaire d'être plus performante. 

### Question 4

Même nombre d'époques (30) mais SimCLR traite deux fois plus d'images que le modèle supervisé. À chaque itération, SimCLR génère 2 vues augmentées par image et les passe toutes les deux dans le ResNet-18 (un batch de $N = 512$ devient un batch effectif de $2N = 1\,024$ images). En 30 époques, l'encodeur SimCLR a donc vu 3 millions d'images augmentées, contre seulement 1,5 million pour le modèle supervisé.
Pour comparer à quantité de calcul (FLOPs) équivalente, il faudrait donc comparer 30 époques de SimCLR à 60 époques de supervisé.

### Question 5

| Modèle / Méthode | Fraction d'étiquettes | Sonde linéaire (`h`) | k-NN (`h`) | Tête propre (`results_sup.csv`) |
| :--- | :---: | :---: | :---: | :---: |
| **Supervisé (`sup-e30-frac10`)** | 10 % (5 000 images) | `0.6526` | `0.6382` | **`0.6456`** |
| **Enseignant SimCLR (`teacher-ep500`)** | 10 % (5 000 images) | **`0.8733`** | **`0.8576`** | — |
| **Enseignant SimCLR (`teacher-ep500`)** | 1 % (500 images) | **`0.8070`** | **`0.8088`** | — |

donc la sonde linéaire est meilleure sur teacher-ep500 que ce soit avce 1% d'étiquettes ou 10. Le pré entrainement auto-supervisé est utilie lorsqu'on a beaucoup de données non étiquetées disponibles mais très peu de données annotés, on l'entraine d'abord sur ce jeu de données puis à l'aide d'un clssifieur on adapte le modèle à la tâche cible. C'est correct ? 

### Question 6 
L'encodeur est aléatoire et gelé, mais la sonde linéaire (nn.Linear(512, 10)) est bien entraînée de façon supervisée sur les 50 000 images de CIFAR-10.