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
