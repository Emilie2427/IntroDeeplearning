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

## Exercice 5 

### Question 1

| Modèle | R@10 | NDCG@10 | HR@10_s100 | avg_pop | coverage |
| --- | --- | --- | --- | --- | --- |
| `pop` (ex2) | 0.0353 | 0.0173 | 0.4363 | 0.4163 | 0.0534 |
| `sm-logq-feat` (ex3) | 0.0823 | 0.0409 | 0.6944 | 0.1927 | 0.5820 |
| `sasrec` (`ce`) | 0.3265 | 0.1896 | 0.8281 | 0.1307 | 0.6924 |

![courbe](5_1.png)

### Question 2

Sans ordre (shuffled), R@10 chute de 0.3265 à 0.0728 (perte de 0.2537 point, soit 87 % du gain de SASRec par rapport à pop, et 100 % du gain par rapport au Two-Tower sm-logq-feat à 0.0823). </br>

Le NDCG@10 chute de 0.1896 à 0.0365 (perte de 0.1531 point, soit 89 % du gain par rapport à pop). </br>

L'ordre interne de ces interactions à date égale dépend du tri du fichier et ne reflète pas toujours l'ordre réel de visionnage, ce qui introduit du bruit dans la séquence ce qui explique qu'on ait de moins bons résultats. 

### Question 3 

Perte époque 1 : quasi identique (7.6632 pour padmask contre 7.6635 pour ce). </br>

Métriques de test : padmask s'arrête à l'époque 1 avec R@10 = 0.0091, NDCG@10 = 0.0045, HR@10_s100 = 0.0974, coverage = 0.0545, R@20_tail = 0.0, contre R@10 = 0.3265 et NDCG@10 = 0.1896 pour ce. </br>

Mode entraînement (train) : NaN : False (norme de sortie 4.005 sur CPU, 4.467 sur CUDA).  </br>

Mode évaluation (eval) : NaN : True sur la ligne 0 (séquence avec remplissage à gauche aux positions [0, 1, 2, 3, 4, 5], norme nan), et NaN : False sur la ligne 1 (séquence sans remplissage).  </br>

Pour une séquence complétée à gauche, la position 0 est une position de remplissage (seq == 0). Le masque causal lui interdit de regarder à droite (j > 0), et src_key_padding_mask lui interdit de regarder les positions de remplissage (0 à 5). La ligne 0 de l'attention a donc toutes ses clés masquées (-inf sur toute la ligne). En mode eval la softmax de -inf partout produit 0/0 = NaN, qui se propage à toutes les positions suivantes de la séquence (dont la position -1 utilisée pour évaluer l'utilisateur). </br>

Pour les utilisateurs ayant au moins un zéro de remplissage à gauche (la majorité), tous les scores scores[u] valent NaN. </br>

Dans rank_of_target (common.py), la dernière ligne remplace les rangs non finis (NaN) par le rang maximal (n_items), ce qui donne un rappel nul sur tous les utilisateurs avec padding. Seuls les utilisateurs ayant une séquence pleine (L = 200 films, sans zéro à gauche, comme la ligne 1) obtiennent des scores finis, d'où le faible R@10 = 0.0091. </br>

Sans la dernière ligne de rank_of_target : en PyTorch/NumPy, toute comparaison avec NaN (scores > target_score ou scores >= target_score) renvoie False (0). Les utilisateurs à scores NaN auraient donc un rang égal à 0 (1ᵉʳ rang) et un rappel artificiel de 1.0, ce qui gonflerait faussement les métriques. </br>

### Question 4 

retrieve_faiss.py indique listes identiques à torch.topk : 1.0000 des utilisateurs et Recall@10 FAISS 0.3265 (identique au R@10 = 0.3265 de results_sasrec.csv). </br>

À l'inférence, la requête est fixée pour un utilisateur $u$ : $\phi(u)$ est un vecteur constant tandis que $j$ varie sur tout le catalogue.Le classement des films $j$ dépend du produit scalaire $\phi(u) \cdot e_j$ (où $e_j = \text{item.weight}[j]$), qui inclut la norme $\Vert{}e_j\Vert{}$ apprise par le modèle (souvent liée à la popularité).IndexFlatIP calcule exactement le produit scalaire brut $q \cdot x_j$ sans imposer de normalisation : il reproduit donc l'ordre exact de torch.topk sur $\phi(u) \cdot e_j$.


## Rapport final 

### results_baselines.csv

| tag | model | split | R@10 | NDCG@10 | R@20 | NDCG@20 | HR@10_s100 | avg_pop | coverage | pct_popular | dGAP_N | dGAP_D | dGAP_B | R@20_tail |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pop | pop | llo | 0.0353 | 0.0173 | 0.0636 | 0.0244 | 0.4363 | 0.4163 | 0.0534 | 1.0 | 2.8355 | 1.6637 | 1.0338 | 0.0 |
| pop-global | pop | global | 0.0568 | 0.0309 | 0.0949 | 0.0405 | 0.4805 | 0.34 | 0.0399 | 1.0 | 8.9161 | 1.7078 | 1.0589 | 0.0 |

### results_sasrec.csv

| tag | model | split | loss | shuffle | padding_mask | dim | max_len | seed | best_epoch | NDCG10_val | train_min | R@10 | NDCG@10 | R@20 | NDCG@20 | HR@10_s100 | avg_pop | coverage | pct_popular | dGAP_N | dGAP_D | dGAP_B | R@20_tail |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ce | sasrec | llo | ce-full | 0 | 0 | 64 | 200 | 0 | 200 | 0.201 | 1.17 | 0.3238 | 0.1899 | 0.43 | 0.2167 | 0.8295 | 0.1298 | 0.6962 | 0.6543 | -0.1996 | -0.1655 | -0.1711 | 0.3415 |
| shuffled | sasrec | llo | ce-full | 1 | 0 | 64 | 200 | 0 | 120 | 0.0388 | 1.2 | 0.0727 | 0.0364 | 0.1253 | 0.0495 | 0.6869 | 0.1904 | 0.6811 | 0.8105 | -0.0174 | 0.2232 | 0.3164 | 0.0484 |
| padmask | sasrec | llo | ce-full | 0 | 1 | 64 | 200 | 0 | 1 | 0.0049 | 0.01 | 0.0091 | 0.0045 | 0.0157 | 0.0062 | 0.0974 | 0.166 | 0.0545 | 0.6936 | 1.1047 | 0.0767 | -0.5174 | 0.0 |
| ce | sasrec | llo | ce-full | 0 | 0 | 64 | 200 | 0 | 200 | 0.2013 | 1.09 | 0.3265 | 0.1896 | 0.4311 | 0.2161 | 0.8281 | 0.1307 | 0.6924 | 0.6602 | -0.1875 | -0.1592 | -0.169 | 0.3394 |
| shuffled | sasrec | llo | ce-full | 1 | 0 | 64 | 200 | 0 | 165 | 0.039 | 1.09 | 0.0728 | 0.0365 | 0.1237 | 0.0492 | 0.6912 | 0.1892 | 0.7024 | 0.8106 | -0.0036 | 0.2179 | 0.2922 | 0.0444 |
| padmask | sasrec | llo | ce-full | 0 | 1 | 64 | 200 | 0 | 1 | 0.0049 | 0.01 | 0.0091 | 0.0045 | 0.0157 | 0.0062 | 0.0974 | 0.166 | 0.0545 | 0.6936 | 1.1047 | 0.0767 | -0.5174 | 0.0 |
| ce-global | sasrec | global | ce-full | 0 | 0 | 64 | 200 | 0 | 175 | 0.0598 | 0.95 | 0.0593 | 0.0291 | 0.1051 | 0.0405 | 0.5619 | 0.1013 | 0.4727 | 0.6215 | 1.7484 | -0.2328 | -0.1933 | 0.0652 |

### results_tt.csv

| tag | model | split | loss | logq | features | tau | dim | seed | best_epoch | NDCG10_val | train_min | R@10 | NDCG@10 | R@20 | NDCG@20 | HR@10_s100 | avg_pop | coverage | pct_popular | dGAP_N | dGAP_D | dGAP_B | R@20_tail |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sm | two-tower | llo | softmax | 0 | 0 | 0.1 | 64 | 0 | 5 | 0.0265 | 0.41 | 0.0434 | 0.0204 | 0.0808 | 0.0297 | 0.5205 | 0.0493 | 0.9957 | 0.2325 | -0.8794 | -0.7393 | -0.4652 | 0.105 |
| sm-logq | two-tower | llo | softmax | 1 | 0 | 0.1 | 64 | 0 | 16 | 0.0444 | 0.37 | 0.079 | 0.0394 | 0.1387 | 0.0544 | 0.7008 | 0.1948 | 0.5626 | 0.8616 | 0.1339 | 0.2549 | 0.2732 | 0.0533 |
| sm-logq-feat | two-tower | llo | softmax | 1 | 1 | 0.1 | 64 | 0 | 20 | 0.0463 | 0.7 | 0.0823 | 0.0409 | 0.1386 | 0.0551 | 0.6944 | 0.1927 | 0.582 | 0.8501 | 0.1411 | 0.2396 | 0.2523 | 0.057 |
| sm-logq-t05 | two-tower | llo | softmax | 1 | 0 | 0.05 | 64 | 0 | 18 | 0.0426 | 0.36 | 0.0775 | 0.0375 | 0.1358 | 0.0521 | 0.6656 | 0.1814 | 0.6603 | 0.8108 | 0.047 | 0.1658 | 0.1964 | 0.0562 |
| bce | two-tower | llo | bce | 0 | 0 | 0.1 | 64 | 0 | 20 | 0.037 | 0.59 | 0.0695 | 0.0334 | 0.1174 | 0.0453 | 0.6753 | 0.2222 | 0.4895 | 0.9065 | 0.4518 | 0.4247 | 0.3854 | 0.0273 |
| bpr | two-tower | llo | bpr | 0 | 0 | 0.1 | 64 | 0 | 20 | 0.0359 | 0.54 | 0.0632 | 0.0307 | 0.1132 | 0.0432 | 0.6543 | 0.1696 | 0.5861 | 0.8237 | -0.0544 | 0.0789 | 0.1603 | 0.0468 |
| bce-s1 | two-tower | llo | bce | 0 | 0 | 0.1 | 64 | 1 | 13 | 0.0358 | 0.58 | 0.0664 | 0.0317 | 0.1184 | 0.0447 | 0.6626 | 0.2242 | 0.4811 | 0.9136 | 0.5446 | 0.4317 | 0.371 | 0.0265 |
| bpr-s1 | two-tower | llo | bpr | 0 | 0 | 0.1 | 64 | 1 | 20 | 0.0357 | 0.56 | 0.0637 | 0.031 | 0.1154 | 0.044 | 0.6513 | 0.1701 | 0.5866 | 0.8264 | -0.0326 | 0.0799 | 0.1588 | 0.0391 |
| sm-s1 | two-tower | llo | softmax | 0 | 0 | 0.1 | 64 | 1 | 12 | 0.0251 | 0.46 | 0.0459 | 0.0208 | 0.0821 | 0.0299 | 0.53 | 0.047 | 0.9906 | 0.2175 | -0.8816 | -0.7542 | -0.4839 | 0.1099 |
| sm-logq-s1 | two-tower | llo | softmax | 1 | 0 | 0.1 | 64 | 1 | 17 | 0.0463 | 0.48 | 0.0823 | 0.0397 | 0.1401 | 0.0542 | 0.6967 | 0.1947 | 0.5602 | 0.8619 | 0.1311 | 0.2578 | 0.2663 | 0.0529 |
| bce-s2 | two-tower | llo | bce | 0 | 0 | 0.1 | 64 | 2 | 14 | 0.0352 | 0.49 | 0.0626 | 0.03 | 0.1093 | 0.0418 | 0.6584 | 0.2216 | 0.4879 | 0.9109 | 0.4561 | 0.4195 | 0.3795 | 0.0269 |
| bpr-s2 | two-tower | llo | bpr | 0 | 0 | 0.1 | 64 | 2 | 20 | 0.0345 | 0.52 | 0.0621 | 0.0318 | 0.1127 | 0.0445 | 0.6497 | 0.1695 | 0.5893 | 0.8198 | -0.0495 | 0.0833 | 0.146 | 0.0456 |
| sm-s2 | two-tower | llo | softmax | 0 | 0 | 0.1 | 64 | 2 | 8 | 0.0261 | 0.44 | 0.0419 | 0.0206 | 0.077 | 0.0294 | 0.5265 | 0.0478 | 0.997 | 0.2219 | -0.88 | -0.7488 | -0.4789 | 0.1062 |
| sm-logq-s2 | two-tower | llo | softmax | 1 | 0 | 0.1 | 64 | 2 | 19 | 0.046 | 0.47 | 0.0816 | 0.0397 | 0.1401 | 0.0543 | 0.6985 | 0.1951 | 0.5615 | 0.8656 | 0.1494 | 0.2562 | 0.2691 | 0.0513 |
| sm-logq-global | two-tower | global | softmax | 1 | 0 | 0.1 | 64 | 0 | 5 | 0.0294 | 0.34 | 0.0398 | 0.0193 | 0.0746 | 0.028 | 0.4559 | 0.1431 | 0.6082 | 0.7654 | 0.6259 | 0.2892 | 0.2913 | 0.0109 |

### Question 1

| Modèle / run | Split | R@10 | NDCG@10 | R@20 | NDCG@20 | HR@10_s100 | avg_pop | coverage | dGAP_N | dGAP_D | dGAP_B | Durée (min) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `pop` (ex2) | `llo` | 0.0353 | 0.0173 | — | — | 0.4363 | 0.4163 | 0.0534 | 2.8355 | 1.6637 | 1.0338 | — |
| `sm` | `llo` | 0.0434 | 0.0204 | 0.0808 | 0.0297 | 0.5205 | 0.0493 | 0.9957 | -0.8794 | -0.7393 | -0.4652 | 0.41 |
| `sm-logq` | `llo` | 0.0790 | 0.0394 | 0.1387 | 0.0544 | 0.7008 | 0.1948 | 0.5626 | 0.1339 | 0.2549 | 0.2732 | 0.37 |
| `sm-logq-feat` | `llo` | 0.0823 | 0.0409 | 0.1386 | 0.0551 | 0.6944 | 0.1927 | 0.5820 | 0.1411 | 0.2396 | 0.2523 | 0.70 |
| `sm-logq-t05` | `llo` | 0.0775 | 0.0375 | 0.1358 | 0.0521 | 0.6656 | 0.1814 | 0.6603 | 0.0470 | 0.1658 | 0.1964 | 0.36 |
| `bce` | `llo` | 0.0695 | 0.0334 | 0.1174 | 0.0453 | 0.6753 | 0.2222 | 0.4895 | 0.4518 | 0.4247 | 0.3854 | 0.59 |
| `bpr` | `llo` | 0.0632 | 0.0307 | 0.1132 | 0.0432 | 0.6543 | 0.1696 | 0.5861 | -0.0544 | 0.0789 | 0.1603 | 0.54 |
| `sasrec` (`ce`) | `llo` | 0.3265 | 0.1896 | 0.4311 | 0.2161 | 0.8281 | 0.1307 | 0.6924 | -0.1875 | -0.1592 | -0.1690 | 1.09 |
| `sasrec` (`shuffled`) | `llo` | 0.0728 | 0.0365 | 0.1237 | 0.0492 | 0.6912 | 0.1892 | 0.7024 | -0.0036 | 0.2179 | 0.2922 | 1.09 |
| `sasrec` (`padmask`) | `llo` | 0.0091 | 0.0045 | 0.0157 | 0.0062 | 0.0974 | 0.1660 | 0.0545 | 1.1047 | 0.0767 | -0.5174 | 0.01 |
| `pop-global` | `global` | 0.0568 | 0.0309 | 0.0949 | 0.0405 | 0.4805 | 0.3400 | 0.0399 | 8.9161 | 1.7078 | 1.0589 | — |
| `sm-logq-global` | `global` | 0.0398 | 0.0193 | 0.0746 | 0.0280 | 0.4559 | 0.1431 | 0.6082 | 0.6259 | 0.2892 | 0.2913 | 0.34 |
| `sasrec` (`ce-global`) | `global` | 0.0593 | 0.0291 | 0.1051 | 0.0405 | 0.5619 | 0.1013 | 0.4727 | 1.7484 | -0.2328 | -0.1933 | 0.95 |

### Question 2

Modèles qui amplifient la popularité ($\Delta\text{GAP} > 0$) : </br>
pop (dGAP_N = 2.8355, dGAP_D = 1.6637, dGAP_B = 1.0338), bce (0.4518, 0.4247, 0.3854), sm-logq (0.1339, 0.2549, 0.2732) et sm-logq-feat (0.1411, 0.2396, 0.2523) amplifient la popularité sur les trois groupes. </br>
bpr amplifie la popularité pour les groupes divers (0.0789) et blockbuster (0.1603), mais la réduit pour le groupe niche (-0.0544). </br>
sm sans correction logQ réduit la popularité sur tous les groupes (-0.8794, -0.7393, -0.4652).</br>

Meilleur modèle en NDCG (sasrec ce) : </br>
En llo, sasrec (NDCG@10 = 0.1896) n'amplifie pas la popularité : ses $\Delta\text{GAP}$ sont négatifs sur les trois groupes (dGAP_N = -0.1875, dGAP_D = -0.1592, dGAP_B = -0.1690), mais il n'est pas le moins biaisé en valeur absolue (sa couverture vaut 0.6924 contre 0.9957 pour sm). </br>
En global, sasrec (ce-global) réduit la popularité pour les groupes divers (-0.2328) et blockbuster (-0.1933), mais l'amplifie pour le groupe niche (1.7484, dû aux utilisateurs sans historique d'entraînement).

### Question 4 
le classement en HR@10_s100 n'est pas identique au classement sur tout le catalogue. Il y a notamment une inversion entre sm-logq et sm-logq-feat (llo). Sur tout le catalogue, sm-logq-feat bat sm-logq (R@10 = 0.0823 contre 0.0790, NDCG@10 = 0.0409 contre 0.0394), alors qu'en HR@10_s100, sm-logq passe devant (0.7008 contre 0.6944).

### Question 5
L'architecture comporte trois étages. Le premier étage récupère les candidats avec SASRec et Two-Tower. Il utilise l'entropie croisée sur le catalogue ou la softmax corrigée par logQ. Il tire des négatifs dans le batch, des négatifs durs et applique logQ. Il interroge un index FAISS IVF PQ/SQ sur 10 millions d'articles. Le deuxième étage classe les candidats avec un réseau de croisement entraîné par BCE, BPR ou entropie croisée. Le troisième étage filtre les vidéos déjà vues, vérifie les droits et impose la diversité. L'évaluation hors ligne repose sur un découpage chronologique sans fuite. Elle classe sur tout le catalogue et mesure les groupes froid et queue. Elle ajoute des ablations sur l'ordre, les masques et les graines. Les mesures hors précision suivent la latence p50, p95 et p99 sous 50 ms. Elles suivent aussi le rappel de l'index IVF, la popularité moyenne, ΔGAP, la couverture et R@20_tail.