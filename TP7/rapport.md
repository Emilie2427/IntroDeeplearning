# CI7 : Représentations contrastives

Utilisation d'IA pour rédiger les réponses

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

## Exercice 3

### Question 1
| Tag | Batch | Accum | $\tau$ | Aug | `loss_init` | `loss_final` | **k-NN** | `align` | `uniform` | Temps | `peak_gb` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`abl-ref`** | 256 | 1 | `0.2` | `full` | `6.217` | `2.6971` | **`0.7019`** | `0.3566` | `-3.6965` | `3.5 min` | `1.42 Go` |
| `abl-tau005` | 256 | 1 | `0.05` | `full` | `8.183` | `0.7130` | `0.6763` | `0.3767` | `-3.4433` | `3.5 min` | `1.42 Go` |
| `abl-tau05` | 256 | 1 | `0.5` | `full` | `6.151` | `4.6796` | `0.6697` | `0.2796` | `-3.2921` | `3.5 min` | `1.42 Go` |
| `abl-tau1` | 256 | 1 | `1.0` | `full` | `6.179` | `5.4327` | `0.6225` | `0.2391` | `-2.7925` | `3.5 min` | `1.42 Go` |
| `abl-nocolor` | 256 | 1 | `0.2` | `no-color` | `5.505` | `2.0166` | `0.4590` | `0.1596` | `-3.8430` | `1.9 min` | `1.42 Go` |
| `abl-nocrop` | 256 | 1 | `0.2` | `no-crop` | `6.021` | `1.6042` | `0.4332` | `0.0202` | `-3.9248` | `2.9 min` | `1.42 Go` |
| `abl-b64` | 64 | 1 | `0.2` | `full` | `4.839` | `1.4962` | `0.6974` | `0.3501` | `-3.6699` | `3.7 min` | `0.82 Go` |
| `abl-b64-acc4` | 64 | 4 | `0.2` | `full` | `4.839` | `1.5188` | `0.6940` | `0.3523` | `-3.6556` | `3.6 min` | `0.87 Go` |

### Question 2
Une température trop faible (0.05) rend le softmax trop pointu et concentre tout le gradient sur les négatifs difficiles, ce qui repousse brutalement les faux négatifs et dégrade le k-NN (0.6763) comme l'alignement (0.3767).

Une température trop élevée (0.5 ou 1.0) aplatit le softmax et ne pénalise plus assez les négatifs difficiles, ce qui effondre l'uniformité (-2.7925 pour 1.0) et fait chuter le k-NN (0.6225).

La perte finale ne permet pas de comparer deux températures car elle divise directement les logits par la température, ce qui modifie artificiellement l'échelle de la fonction de coût (0.7130 pour 0.05 contre 5.4327 pour 1.0) indépendamment de la qualité réelle des représentations.

### Question 3
Supprimer la distorsion de couleur fait chuter le k-NN de 0.7019 à 0.4590 malgré une perte finale plus basse (2.0166 contre 2.6971) et un meilleur alignement (0.1596).

Supprimer le recadrage fait s'effondrer le k-NN à 0.4332 (presque au niveau de l'encodeur aléatoire) avec une perte finale très faible (1.6042) et un alignement quasi parfait (0.0202) car les deux vues partagent presque exactement les mêmes pixels.

Sans distorsion de couleur, le réseau prend le raccourci de comparer simplement les histogrammes de couleurs entre deux vues d'une même image au lieu d'apprendre à reconnaître la forme et la sémantique de l'objet.

### Question 4

10 époques suffisent pour repérer un gros défaut (comme l'absence d'augmentations), mais ne suffisent pas pour être sûr du classement fin entre deux températures ou deux tailles de batch. 
Il faudrait relancer les mêmes ablations de ex3 et ex3bis en poussant chaque entraînement à 500 époques complètes (avec un cosine decay adapté à 500 époques) et en évaluant leurs checkpoints finaux avec une sonde linéaire et un k-NN.À raison d'environ 51 minutes pour un run de 500 époques (temps de référence de l'enseignant), relancer les 8 configurations d'ablation coûterait environ 6 h 50 de temps GPU (soit $8 \times 51 \text{ min} \approx 408 \text{ min}$).

### Question 5

L'accumulation de gradients permet de retrouver un grand batch effectif pour l'optimisation mais elle n'augmente pas le nombre de paires négatives dans la perte InfoNCE. Pour limiter la mémoire GPU, la perte NT-Xent est calculée séparément sur chaque micro-batch de 64 images avant d'accumuler les gradients (loss.backward()). Chaque ancre n'est donc comparée qu'aux $2 \times 64 - 2 = 126$ négatifs de son propre micro-batch — ce que prouve directement loss_init = 4.839 ($\approx \log(127)$), identique à abl-b64 et bien inférieur à 6.217 ($\approx \log(511)$) pour abl-ref.Par conséquent sans interaction croisée entre les micro-batches, le modèle ne bénéficie pas de la richesse des 510 négatifs d'un vrai batch de 256.

### Question 6

Les runs complets durent environ 19 à 23 secondes par époque alors que les runs sans distorsion de couleur et sans recadrage descendent respectivement à environ 10,8 secondes et 19,6 secondes (soit 1,9 minute et 2,9 minutes au total contre 3,5 minutes pour la référence).

Ces runs sont plus rapides car ils suppriment des transformations aléatoires coûteuses appliquées à la volée sur les images à chaque époque.

On en déduit que l’entraînement est en partie limité par le processeur qui prépare et augmente les données plutôt que par le seul calcul du réseau sur le GPU.

## Exercice 4

### Question 1

Triplet aléatoire : perte = 0.3534. Ce qui veut dire que cette relation n'est pas respectée (sinon la perte vaudrait 0) $$d_{ap} + 0{,}2 < d_{an}$$
</br>
Triplet classes séparées : perte = 0.0
Dans ce test, chaque classe est placée sur un axe orthogonal distinct (torch.eye(128)). Toutes les images d'une même classe sont donc confondues ($d_{ap} = 0$), tandis que deux images de classes différentes sont orthogonales et séparées par une distance euclidienne $d_{an} = \sqrt{2} \approx 1{,}414$. Comme $d_{ap} - d_{an} + m = 0 - \sqrt{2} + 0{,}2 \approx -1{,}214 < 0$, la fonction $\max(0, \cdot)$ renvoie exactement 0.0 (aucun triplet actif). </br>
ArcFace : perte = 13.4201, gradient fini = True

| Modèle | Perte | `best_epoch` | `R1_val` | **Recall@1** | **Recall@2** | **Recall@4** | **Recall@8** | `R1_train_classes` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`imagenet`** | `none` | `0` | `0.8641` | `0.4784` | `0.6055` | `0.7326` | **`0.8385`** | `0.6098` |
| **`triplet`** | `triplet` | `10` | `0.8607` | `0.4659` | `0.5908` | `0.7110` | `0.8194` | `0.8048` |
| **`arcface`** | `arcface` | `5` | **`0.8691`** | **`0.4954`** | **`0.6193`** | **`0.7301`** | `0.8309` | **`0.8771`** |

### Question 2

![recall@1](recall@1_ex4.png)
Époque du meilleur modèle (best_epoch) : Sur la courbe val/recall@1, ArcFace (rose) atteint son maximum très tôt à l'époque 5 (0.8691) avant de décroître continuellement jusqu'à 0.8364 à l'époque 15, tandis que le triplet (bleu) culmine à l'époque 10 (0.8607) avant de stagner autour de 0.8465. Dans les deux cas, poursuivre l'entraînement au-delà de ce pic provoque un sur-apprentissage sur les 80 espèces d'entraînement qui dégrade la généralisation aux classes inédites. </br>
Évolution des ancres actives (train/active_frac) : La proportion d'ancres actives démarre proche de 1.0 car la projection initiale aléatoire ne respecte pas la marge m=0,2 puis diminue progressivement à mesure que le réseau sépare les espèces d'entraînement. Elle se stabilise toutefois sur un plateau non nul car la sélection batch-hard et les augmentations génèrent en permanence des paires difficiles violant encore la marge.

### Question 3
R1_train_classes de 0.6098 (ImageNet) à 0.8048 (triplet) et 0.8771 (ArcFace) sur les 80 espèces vues, tandis que le R@1 sur les 100 espèces de test plafonne à 0.4659 et 0.4954, et que R1_val reste élevé (0.8607 et 0.8691) car la recherche ne porte que sur 20 espèces.
L'écart entre R1_train_classes et R@1 de test mesure le sur-apprentissage aux classes vues (le modèle apprend des traits spécifiques aux 80 espèces d'entraînement qui ne généralisent pas), tandis que l'écart avec R1_val reflète la difficulté combinatoire liée au nombre de classes candidates (20 en validation contre 100 en test).
La perte d'entraînement continue de baisser jusqu'à l'époque 15 en resserrant les 80 classes connues, alors que la capacité à séparer de nouvelles espèces (R1_val) commence à se dégrader dès l'époque 5 pour ArcFace et l'époque 10 pour le triplet.

### Question 4

Le recouvrement biaise la comparaison en faveur d'imagenet (qui a déjà vu certaines images de test lors de son pré-entraînement et risque donc d'avoir un score artificiellement gonflé) et complique aussi l'interprétation des modèles fine-tunés (triplet et arcface), qui partent de ces mêmes poids et risquent l'oubli catastrophique sur ces images déjà mémorisées.

Tous les scores de généralisation calculés à partir de ce backbone pré-entraîné — à savoir les Recall@k de test et R1_val pour imagenet, triplet et arcface — sont potentiellement surestimés sur le sous-ensemble d'images communes aux deux jeux de données.

Il faudrait soit filtrer et retirer du jeu de test (et de validation) de CUB-200 toutes les images présentes dans ImageNet-1k, soit repartir d'un encodeur pré-entraîné sur un jeu de données sans chevauchement (ou entraîné de zéro / par auto-supervision sur un corpus disjoint).

### Question 5

Sur la seconde graine (seed=1), l'écart entre ArcFace (0.4831) et le triplet (0.4683) est de +1,48 pt (et de +2,95 pts sur seed=0, soit +2,22 pts en moyenne), ce qui reste strictement supérieur à l'écart entre deux graines d'une même méthode (0,24 pt pour le triplet et 1,23 pt pour ArcFace).L'avantage d'ArcFace sur la perte triplet batch-hard est robuste et reproductible d'une graine à l'autre, et ne relève pas d'un simple artefact d'initialisation aléatoire. D'après la validation, on retient arc_m = 0.3 (R1_val = 0.8691 à l'époque 5) plutôt que arc_m = 0.5 (R1_val = 0.8607 dès l'époque 3), un choix confirmé sur le test (0.4954 contre 0.4728) car une marge angulaire de $0{,}5\text{ rad}$ ($\approx 29^\circ$) contraint trop violemment les 80 classes d'entraînement et accélère le sur-apprentissage.

### Question 6 

Avec un taux d'apprentissage réduit à 3e-5, le triplet cesse de dégrader la représentation initiale (R@1 = 0.4772 contre 0.4784 pour imagenet, soit +1,13 pt par rapport à lr = 1e-4), tandis qu'ArcFace progresse régulièrement jusqu'à l'époque 15 et atteint 0.5039 en R@1 (+2,55 pts au-dessus d'imagenet, et supérieur sur tous les Recall@k).
Réduire le lr limite l'oubli des poids ImageNet et retarde le sur-apprentissage, mais le gain global reste modeste (+2,55 pts), ce qui montre que le réglage des hyperparamètres n'est pas le verrou principal.
L'apport du fine-tuning est limité par la très faible taille du jeu d'entraînement (seulement 4 672 images sur 80 espèces), par une référence ImageNet déjà très forte (ImageNet-1k contient déjà des dizaines d'espèces d'oiseaux) et par la compression de 512 à 128 dimensions. Pour aller plus loin, il faudrait geler le backbone au début (n'entraîner que la projection et les prototypes pendant quelques époques avant de dégeler), conserver une dimension d'embedding plus grande (256 ou 512), utiliser des augmentations plus fortes (distorsion de couleur) ou partir d'un encodeur plus riche (ResNet-50 ou ViT/DINOv2).

## Exercice 5 

### Question 1

random : Toutes les classes sont uniformément mélangées dans un seul nuage sans structure sémantique ; seuls de légers regroupements liés aux couleurs dominantes de fond (ciel/mer vs herbe) apparaissent. </br>

simclr-e30 : Une première séparation macroscopique émerge entre les véhicules (avion, bateau, auto, camion) et les animaux, mais les classes visuellement proches restent fortement intriquées (chat/chien, cerf/cheval, auto/camion, avion/oiseau). </br>

teacher-ep500 : Les 10 classes forment des régions distinctes et cohérentes, bien que des zones de transition subsistent entre espèces morphologiquement voisines (chat/chien, cerf/cheval). </br>

sup-e30 : Les 10 classes forment des îlots très compacts et nettement séparés les uns des autres, car l'entropie croisée optimise directement l'écartement maximal entre les 10 catégories. </br>

Les métriques globales (k-NN ou sonde linéaire) indiquent combien d'images sont bien classées, mais masquent quelles paires de classes génèrent les erreurs (confusions sémantiques fines comme chat/chien plutôt que chat/camion) ainsi que la hiérarchie globale de l'espace (SimCLR organise naturellement les super-classes animaux vs véhicules, là où le modèle supervisé isole chaque classe indépendamment des autres).

### Question 2

Les voisinages locaux d'ArcFace sont plus purs et mieux séparés que ceux de la perte triplet (2 997 échecs en Recall@1 sur 5 924 requêtes pour ArcFace contre 3 171 pour le triplet). Lorsqu'ArcFace se trompe, les plus proches voisins appartiennent presque toujours au même genre ornithologique (par exemple, des sternes entre elles : Caspian Tern $\to$ Forster's/Arctic/Common Tern, ou des viréos entre eux), tandis que le triplet mélange plus fréquemment des familles éloignées (par exemple Blue headed Vireo associé à Cedar Waxwing ou House Wren).</br> 

Les projections t-SNE et UMAP renormalisent localement les densités ; l'aire visuelle d'un amas à l'écran ne reflète donc pas sa variance réelle dans l'espace d'embeddings de dimension 128, c'est pourquoi il faut s'appuyer sur la pureté des voisinages plutôt que sur la taille des amas.

### Question 3
![failures_arcface.png](failures_arcface.png)
![failures_arcface.png](failures_triplet.png)
Les échecs observés proviennent principalement de confusions entre espèces morphologiquement très proches (comme les sternes ou les troglodytes), mais aussi de facteurs perturbateurs tels que les arrière-plans dominants (sol caillouteux), les poses atypiques en vol, les occultations par le feuillage, le dimorphisme sexuel ou encore la présence d'artefacts humains (main, nichoir). Ces erreurs s'expliquent par la perte de détails fins lors du redimensionnement en $224 \times 224$ et de la compression en dimension 128, ainsi que par la tendance du réseau à exploiter des raccourcis liés au décor ou à la couleur globale plutôt qu'aux traits anatomiques discriminants. Pour y remédier, il conviendrait d'augmenter la résolution d'entrée (par exemple à $448 \times 448$), de recadrer les images sur les boîtes englobantes des oiseaux et d'enrichir les augmentations (Random Erasing, ColorJitter, transformations géométriques et CutMix) tout en dégelant progressivement les couches profondes.

### Question 4 
t-SNE et UMAP ne préservent ni les distances globales ni la taille réelle des amas, restent très sensibles aux hyperparamètres et à l'aléa, et génèrent d'inévitables superpositions en projetant un espace de grande dimension en 2D.

## Rapport final 

### results_cub.csv

| tag | loss | epochs | best_epoch | seed | margin | arc_s | arc_m | R1_val | R@1 | R@2 | R@4 | R@8 | R1_train_classes | total_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| imagenet | none | 0 | 0 | 0 | 0.2 | 30.0 | 0.3 | 0.8641 | 0.4784 | 0.6055 | 0.7326 | 0.8385 | 0.6098 | 0.2 |
| triplet | triplet | 15 | 10 | 0 | 0.2 | 30.0 | 0.3 | 0.8607 | 0.4659 | 0.5908 | 0.711 | 0.8194 | 0.8048 | 1.5 |
| arcface | arcface | 15 | 5 | 0 | 0.2 | 30.0 | 0.3 | 0.8691 | 0.4954 | 0.6193 | 0.7301 | 0.8309 | 0.8771 | 1.6 |
| triplet-s1 | triplet | 15 | 5 | 1 | 0.2 | 30.0 | 0.3 | 0.8708 | 0.4683 | 0.5955 | 0.7223 | 0.8133 | 0.7429 | 1.5 |
| arcface-s1 | arcface | 15 | 3 | 1 | 0.2 | 30.0 | 0.3 | 0.875 | 0.4831 | 0.6067 | 0.7232 | 0.8207 | 0.8046 | 1.6 |
| arcface-m05 | arcface | 15 | 3 | 0 | 0.2 | 30.0 | 0.5 | 0.8607 | 0.4728 | 0.6004 | 0.7215 | 0.8209 | 0.8029 | 1.4 |
| triplet-lr3e5 | triplet | 15 | 10 | 0 | 0.2 | 30.0 | 0.3 | 0.8624 | 0.4772 | 0.608 | 0.7338 | 0.8366 | 0.7436 | 1.4 |
| arcface-lr3e5 | arcface | 15 | 15 | 0 | 0.2 | 30.0 | 0.3 | 0.8758 | 0.5039 | 0.6364 | 0.7473 | 0.8418 | 0.8735 | 1.9 |

### results_eval.csv

| tag | kind | ckpt_epoch | space | label_frac | knn | probe |
|---|---|---|---|---|---|---|
| random | random | — | h | 1.0 | 0.3901 | 0.4264 |
| random | random | — | h | 0.1 | 0.3227 | 0.3774 |
| random | random | — | h | 0.01 | 0.2489 | 0.2645 |
| teacher-ep10 | simclr | 10 | h | 1.0 | 0.6687 | 0.7315 |
| teacher-ep25 | simclr | 25 | h | 1.0 | 0.7034 | 0.7593 |
| teacher-ep50 | simclr | 50 | h | 1.0 | 0.7264 | 0.77 |
| teacher-ep100 | simclr | 100 | h | 1.0 | 0.714 | 0.7751 |
| teacher-ep200 | simclr | 200 | h | 1.0 | 0.7503 | 0.7957 |
| teacher-ep500 | simclr | 500 | h | 1.0 | 0.8753 | 0.8887 |
| teacher-ep500 | simclr | 500 | h | 0.1 | 0.8576 | 0.8733 |
| teacher-ep500 | simclr | 500 | h | 0.01 | 0.8088 | 0.807 |
| teacher-ep500 | simclr | 500 | z | 0.1 | 0.8581 | 0.8638 |
| teacher-ep500 | simclr | 500 | z | 0.01 | 0.8109 | 0.7957 |
| sup-e30 | sup | 30 | h | 1.0 | 0.9271 | 0.927 |
| sup-e30-frac10 | sup | 30 | h | 0.1 | 0.6382 | 0.6526 |
| e30 | simclr | 30 | h | 1.0 | 0.78 | 0.811 |
| e30 | simclr | 30 | h | 0.1 | 0.7405 | 0.7744 |
| e30 | simclr | 30 | h | 0.01 | 0.6791 | 0.689 |
| e30 | simclr | 30 | z | 1.0 | 0.7693 | 0.7612 |
| e30 | simclr | 30 | z | 0.1 | 0.7367 | 0.7423 |
| e30 | simclr | 30 | z | 0.01 | 0.6876 | 0.6531 |

### results_simclr.csv

| tag | epochs | batch | accum | tau | aug | seed | loss_init | loss_final | knn | align | uniform | epoch_s | total_min | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e30 | 30 | 512 | 1 | 0.2 | full | 0 | 6.8997 | 3.0804 | 0.7804 | 0.2962 | -3.7672 | 14.2 | 8.3 | 2.64 |
| abl-ref | 10 | 256 | 1 | 0.2 | full | 0 | 6.217 | 2.6971 | 0.7019 | 0.3566 | -3.6965 | 23.3 | 3.5 | 1.42 |
| abl-tau005 | 10 | 256 | 1 | 0.05 | full | 0 | 8.1834 | 0.713 | 0.6763 | 0.3767 | -3.4433 | 19.3 | 3.5 | 1.42 |
| abl-tau05 | 10 | 256 | 1 | 0.5 | full | 0 | 6.1509 | 4.6796 | 0.6697 | 0.2796 | -3.2921 | 21.5 | 3.5 | 1.42 |
| abl-tau1 | 10 | 256 | 1 | 1.0 | full | 0 | 6.1792 | 5.4327 | 0.6225 | 0.2391 | -2.7925 | 17.5 | 3.5 | 1.42 |
| abl-nocolor | 10 | 256 | 1 | 0.2 | no-color | 0 | 5.505 | 2.0166 | 0.459 | 0.1596 | -3.843 | 10.8 | 1.9 | 1.42 |
| abl-nocrop | 10 | 256 | 1 | 0.2 | no-crop | 0 | 6.0211 | 1.6042 | 0.4332 | 0.0202 | -3.9248 | 19.6 | 2.9 | 1.42 |
| abl-b64 | 10 | 64 | 1 | 0.2 | full | 0 | 4.8386 | 1.4962 | 0.6974 | 0.3501 | -3.6699 | 21.7 | 3.7 | 0.82 |
| abl-b64-acc4 | 10 | 64 | 4 | 0.2 | full | 0 | 4.8386 | 1.5188 | 0.694 | 0.3523 | -3.6556 | 22.1 | 3.6 | 0.87 |

### results_sup.csv

| tag | epochs | label_frac | seed | test_acc | total_min |
|---|---|---|---|---|---|
| e30 | 30 | 1.0 | 0 | 0.926 | 3.8 |

Il faut le recommander si les images appartiennent à un domaine spécialisé éloigné d'ImageNet (où les 5 000 étiquettes, soit 0,5 % du dataset, ne suffiraient pas à entraîner un modèle de zéro sans sur-apprentissage), tandis que sur des produits génériques il vaut mieux réutiliser directement un modèle déjà pré-entraîné. Il faut privilégier ArcFace sur les 5 000 images annotées (après initialisation pré-entraînée), car sa marge angulaire resserre plus efficacement les classes et surpasse de façon reproductible la perte triplet sur des catégories jamais vues. Le pré-entraînement auto-supervisé sur un million d'images est très coûteux (plusieurs dizaines à centaines d'heures-GPU en raison de la lenteur de convergence et des grands batchs requis), alors que l'affinage avec ArcFace sur 5 000 images ne prend que quelques minutes sur un seul GPU et l'inférence se réduit à une recherche k-NN cosinus quasi instantanée.