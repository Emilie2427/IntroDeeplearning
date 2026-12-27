# CI8 : Recommandation de films

Mise en forme notamment des tableaux faite par IA

## Exercice 0 

## Exercice 0

1. Sortie de `ex0.sh` :
   - `torch` : `2.14.1+cu130` (CUDA 13.0)
   - `faiss` : `1.14.3` (`GPU : False`, version CPU)
   - `numpy` : `2.2.6`
   - GPU : `NVIDIA L4` (`23.7 Go`), 4 CPU (`OMP_NUM_THREADS = 4`)
   - Test FAISS : `FAISS : top-10 identique à torch.topk pour 1.000 des requêtes (15.7 ms pour 1 000 requêtes)`

## Exercie 1 

### Question 1

Il y a 6040 utilisateurs, 3706 films, 1000209 interactions (notes), une densité de 0.0447 (la proportion de cases (utiliseurs, films) remplies). 
Les utilisateurs notent 20 fois, le nombre de fois médian est 96 et le maximum est 2314. </br>
65,2 % des interactions se concentrent sur 20 % des films les plus vus donc recommander ces films couvre une part importante des cibles, ce qui rend la baseline popularité difficile à dépasser.
![résultat](1_1.png)

### Question 2

Part des interactions consécutives d'un même utilisateur à la même seconde : 0.532. </br> 
Part des utilisateurs dont les deux derniers films ont la même date : 0.421. </br>
Dans ce cas, le dernier film vu se réferre à l'ordre de l'identifiant ou de l'enregistrement. </br>
Le déparatage déterministe garantit la reproductibilité des découpages train, val et test. Sans cela, on aurait du bruit dans l'attention causal, car celle ci regarde uniquement le passé, donc l'ordre est important lors de l'apprentissage. 

### Question 3

| Métrique | Toutes les notes (`>= 1`) | Seuil `>= 4` (`data_r4`) |
| --- | --- | --- |
| Utilisateurs | 6040 | 6038 |
| Films | 3706 | 3533 |
| Interactions | 1000209 | 575281 |
| Densité | 0.0447 | 0.0270 |
| Interactions / utilisateur (min) | 20 | 1 |
| Interactions / utilisateur (médiane) | 96 | 58 |
| Interactions / utilisateur (max) | 2314 | 1435 |
| Part du top 20 % | 0.652 | 0.728 |
| Ex aequo consécutifs | 0.532 | 0.430 |
| Deux derniers films ex aequo | 0.421 | 0.315 |

le seuil >= 4 exclut les notes 1 à 3 et restreint le positif à l'appréciation explicite alors que le seuil >= 1 définit le positif par l'exposition/interaction (« a noté »). </br>

Effet sur l'évaluation : le seuil >= 4 mesure la prédiction d'un film aimé, réduit l'historique disponible (utilisateurs à 1 interaction, perte de séquences pour llo) et augmente la concentration sur les 20 % les plus vus (0.728). </br>

Ainsi garder toutes les notes (>= 1) permet de conserver 6040 utilisateurs, 3706 films, 988129 interactions d'entraînement et un minimum de 20 interactions par utilisateur, ce qui préserve le protocole llo et l'évaluation en retour implicite.

## Exercice 2

### Question 1

Recall@10 : 0.0353 </br>

NDCG@10 : 0.0173 </br>

Recall@20 : 0.0636 </br>

NDCG@20 : 0.0244 </br>

![Résultat](2_1.png)

### Question 2

Le HR@10_s100 est à 0.4363 contre 0.0353 en Recall@10 sur tout le catalogue, soit un écart d'environ 0.401, soit plus de 12× plus élevé. </br>
L'écart entre 0.4363 et 0.0353 vient de la taille de l'échantillon (100 négatifs tirés uniformément au lieu de 3 706 films) : des films classés 50ᵉ, 200ᵉ ou 400ᵉ sur tout le catalogue ont une forte probabilité d'entrer dans le top 10 d'un tirage de 100 négatifs, ce qui gonfle HR@10_s100 et fausse la comparaison.

### Question 3
R@10 passe  de 0.0353 à 0.0164, NDCG@10 de 0.0173 à 0.0085, R@20 de 0.0636 à 0.0363, NDCG@20 de 0.0244 à 0.0135. </br>
Parce que sans masquer l'historique, le top-k global est monopolisé par les films les plus vus que l'utilisateur a déjà notés. Ces doublons occupent les premières places et évincent le film cible de test.

### Question 4

Pour --ties pessimistic, on place le film cible après tous ceux qui ont le même score (scores >= t). Comme 3 705 films sont à égalité avec lui, son rang devient grand (~3 705) : il n'est jamais dans le top 10, c'est pourquoi tous les scores sont à 0. </br>

Pour --ties optimistic, on ne compte que les films strictement meilleurs (scores > t). Comme personne n'a un score supérieur à 0, son rang vaut 0 (1ᵉʳ) :  tous ses scores sont à 1. 

### Question 5
Popularité moyenne : 0.4163  </br>
Couverture : 0.0534 seuls 5,34 % du catalogue sont recommandés. </br>
$\Delta\text{GAP}$ par groupe :</br>
Niche (dGAP_N) : 2.8355 </br>
Divers (dGAP_D) : 1.6637 </br>
Blockbuster (dGAP_B) : 1.0338 </br>

## Exercice 3

![Résultat](3.png)

### Question 1

utilisateur = film (chaque utilisateur a le même vecteur que son film cible): 0.04915 </br>
une perte proche de 0 signifie que le modèle donne une probabilité quasi égale à 1 au bon film. Comme le produit scalaire entre deux vecteurs identiques normalisés vaut 1, le score sur la diagonale vaut $1 / \tau = 10$, contre des valeurs proches de 0 ailleurs : la softmax place presque toute la probabilité sur la cible. </br>

vecteurs indépendants (les utilisateurs et les films sont tirés au hasard indépendamment) : 6.93149 </br>
la perte est légèrement moins bonne qu'un choix uniforme ($\ln(512) \approx 6.238$) </br>
avec 511 négatifs aléatoires quelques négatifs ont un produit scalaire légèrement positif avec $u_b$. Comme on divise par $\tau = 0.1$ (multiplication par 10), ces petits écarts aléatoires deviennent grands : la softmax concentre donc sa probabilité sur ces quelques négatifs chanceux plutôt que sur le positif, ce qui fait monter la perte au-dessus de $\ln(B)$. </br>

tous égaux (tous les utilisateurs et tous les films ont exactement le même vecteur ($e$)): 6.23833 </br>
tous les scores sont égaux ($1/\tau = 10$). La softmax attribue donc exactement la même probabilité $1/512$ à chacun des 512 films du batch : la perte vaut $-\ln(1/512) = \ln(512) \approx 6.23832$. </br>

un film deux fois (un batch de taille 2 où le même film (id = 7) apparaît sur les deux lignes, avec des vecteurs identiques.) : 0.0 </br>
0.0 prouve que le masquage des faux négatifs fonctionne. Sans masquage (same & ~eye), la deuxième occurrence du film 7 aurait été comptée comme un négatif à égalité avec la cible, donnant une perte de $\ln(2) \approx 0.693$. Avec le masquage (-inf), il ne reste qu'un seul candidat valide (la diagonale), donc probabilité 1 et perte $-\ln(1) = 0$. </br>

logQ uniforme (le même cas que utilisateur = film, mais en activant log_q avec une distribution uniforme): 0.04915 </br>
on retrouve exactement la même perte qu'au test 1 (0.04915). La softmax est invariante par ajout/soustraction d'une constante sur tous les logits : une correction logQ uniforme ne change rien.

### Question 2
| Modèle / run | R@10 | NDCG@10 | HR@10_s100 | avg_pop | coverage | dGAP_N | dGAP_D | dGAP_B | Meilleure époque | Durée (min) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `pop` (ex2) | 0.0353 | 0.0173 | 0.4363 | 0.4163 | 0.0534 | 2.8355 | 1.6637 | 1.0338 | — | — |
| `sm` | 0.0434 | 0.0204 | 0.5205 | 0.0493 | 0.9957 | -0.8794 | -0.7393 | -0.4652 | 5 | 0.41 |
| `sm-logq` | 0.0790 | 0.0394 | 0.7008 | 0.1948 | 0.5626 | 0.1339 | 0.2549 | 0.2732 | 16 | 0.37 |
| `sm-logq-feat` | 0.0823 | 0.0409 | 0.6944 | 0.1927 | 0.5820 | 0.1411 | 0.2396 | 0.2523 | 20 | 0.70 |
| `sm-logq-t05` | 0.0775 | 0.0375 | 0.6656 | 0.1814 | 0.6603 | 0.0470 | 0.1658 | 0.1964 | 18 | 0.36 |

![courbes](3_2.png)

### Question 3
Précision : R@10 passe de 0.0434 à 0.0790, NDCG@10 de 0.0204 à 0.0394, HR@10_s100 de 0.5205 à 0.7008. </br>

Popularité : avg_pop passe de 0.0493 à 0.1948, coverage baisse de 0.9957 à 0.5626, dGAP_N passe de -0.8794 à 0.1339. </br>

Les négatifs in-batch suivent la popularité. Sans correction, le modèle pénalise  es films populaires et recommande plus souvent la longue traîne. La soustraction de log Q(j) corrige ce biais et restaure un meilleur alignement avec les cibles réelles.

### Question 4
R@20_tail : 0.0570 pour sm-logq-feat contre 0.0533 pour sm-logq (+0.0037). </br>

Les métadonnées (genres, année, sexe, âge, profession) permettent d'avoir un score pour les films rares ou les utilisateurs peu observés. </br>

En moyenne les features aident :  R@10 passe de 0.0790 à 0.0823, NDCG@10 de 0.0394 à 0.0409, coverage de 0.5626 à 0.5820, au prix d'une durée doublée (0.70 min contre 0.37 min).

### Question 5
Concordance : 1.0000 donc des listes sont identiques à torch.topk (Recall@10 = 0.0790). </br>

Latence : 1541.8 ms pour 6040 requêtes en lot (255.3 µs par requête) ; 0.287 ms pour une requête seule (4 fils). </br>

Sur-sélection (k = 2323) : 10 voisins demandés plus 2313 films vus au maximum par utilisateur. Le filtrage coûte du temps de recherche, de la mémoire sur les candidats et de la bande passante. </br>

Échelle : 3706 films tiennent en mémoire et en calcul exhaustif ; sur 10 000 000 d'articles, le produit scalaire exhaustif devient trop lent et trop coûteux en mémoire. </br>

## Exercice 4

### Question 1 

| Perte | NDCG@10 | Recall@10 | Popularité moyenne (`avg_pop`) |
| --- | --- | --- | --- |
| BCE | 0.0326 ± 0.0012 | 0.0680 ± 0.0022 | 0.2232 ± 0.0014 |
| BPR | 0.0309 ± 0.0002 | 0.0635 ± 0.0004 | 0.1699 ± 0.0004 |
| Softmax (`sm`) | 0.0206 ± 0.0003 | 0.0447 ± 0.0018 | 0.0482 ± 0.0016 |
| Softmax + logQ (`sm-logq`) | 0.0396 ± 0.0002 | 0.0807 ± 0.0023 | 0.1948 ± 0.0001 |

L'écart entre les pertes dépasse nettement l'écart entre les graines

### Question 2 

BCE et BPR : 1 seul négatif tiré uniformément par positif.</br>
Softmax in-batch (sm et sm-logq) : $B - 1 = 1023$ négatifs par positif (hors doublons dans le batch de taille 1024). </br>

Comparer l'ancre à un seul négatif donne un signal faible et une convergence lente. C'est le cas de BCE (NDCG@10 = 0.0326) et BPR (NDCG@10 = 0.0309). Or plus le batch fournit de négatifs, plus la tâche est discriminante et meilleure est la représentation sur l'hypersphère. De plus, le gradient de InfoNCE pondère chaque négatif par $\frac{1}{\tau} p_{ik}$ (diapositive 38) : avec $\tau = 0{,}1$, la perte concentre le gradient sur les négatifs les plus difficiles du batch sans minage explicite.

Les négatifs in-batch suivent la fréquence des interactions : sans correction (sm), les films populaires sont sur-représentés comme négatifs et trop repoussés (NDCG@10 = 0.0206). Avec la correction logQ (sm-logq), ce biais est compensé et le grand nombre de négatifs du batch (1023) donne le meilleur score (NDCG@10 = 0.0396).

### Question 3

![courbe](4_4.png)
Sur les trois graines (tt_bpr, tt_bpr-s1, tt_bpr-s2), les courbes sont superposées. La part de paires faciles monte de 0,09 à l'époque 1 à 0,27 à l'époque 2, puis atteint un plateau à 0,352–0,353 dès l'époque 10 et jusqu'à l'époque 20. </br>
le négatif $j$ est tiré uniformément dans tout le catalogue. Le modèle sépare rapidement les films vus des films aléatoires : l'écart $s_{ui} - s_{uj}$ devient grand et $\sigma(s_{ui} - s_{uj})$ dépasse 0,99 sur environ 35 % des paires. </br>
il faudrait miner des négatifs difficiles ou semi-difficiles dans le batch ou omparer chaque positif à tous les négatifs du batch via la softmax in-batch avec correction logQ. 


### Question 4

Oui, le classement des quatre pertes est le même avec HR@10_s100 que sur tout le catalogue (R@10 et NDCG@10), mais les écarts entre modèles sont écrasés. </br>
L'évaluation sur 100 négatifs tirés uniformément ne préserve pas nécessairement l'ordre des modèles obtenu sur tout le catalogue. Un modèle qui place la cible autour du rang 50–200 (comme sm ou bpr) peut obtenir un HR@10_s100 proche d'un modèle qui la place dans le top 10, ce qui masque ou inverse les écarts réels entre pertes.