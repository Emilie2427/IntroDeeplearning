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

