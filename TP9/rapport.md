# CI9 : Prévision de consommation électrique

Données : Artur Trindade, *ElectricityLoadDiagrams20112014*, UCI Machine Learning Repository, 2015, DOI : `10.24432/C58C86`, licence CC BY 4.0 (préparation horaire fournie par l’enseignant sur 2012–2014, 321 clients).

## Exercice 0
torch        2.14.1+cu130 | CUDA 13.0 </br>
transformers 5.20.2 </br>
chronos      2.3.2 </br>
GPU          NVIDIA L4 | 23.7 Go </br>
Chronos-2-small : quantiles (1, 24, 3), MAE de la médiane 0.017 (amplitude 1), 419 ms sur CPU </br>
0,017 est raisonnable pour un test zéro-shot 

## Exercice 1

### Question 1

consommation moyenne du plus petit : 2.46 kW </br>
consommation médianne du plus petit : 147.5 kW </br>
consommation moyenne du plus gros client : 50133 kW</br>
rapport : 50133</br>
Une MAE moyennée sur tous les clients s’exprime en kW et accorde un poids proportionnel au volume consommé. Le plus gros client dominerait cette moyenne, ce qui rendrait les erreurs des 320 autres clients invisibles dans le score.

### Question 2

![semaine type graphique](figs/semaine_type.png)
La semaine type montre un cycle journalier avec un creux la nuit et un plateau ou un pic en journée, répété sur les sept jours. La saisonnalité journalière de 24 heures domine le signal. Le week-end ne se distingue pas nettement des jours ouvrés, on voit une légère baisse. On choisit $m = 24$ pour la naïve saisonnière et pour le dénominateur de la MASE, afin de capter le cycle journalier dominant tout en évitant une dérive d’une semaine à l’autre. 

### Question 3

![changement d'heure](figs/changement_heure.png)
Le 2013-03-31 à 1 h, la consommation chute à 0,19 fois la moyenne contre 0,62 le 2013-04-07 ; le 2013-10-27 à 1 h, elle forme un pic à 1,05 fois la moyenne. Ce sont des artefacts dus au calendrier à 96 quarts d’heure par jour en heure locale, et non des mesures physiques. Il faut les corriger avant l’entraînement à l’aide du calendrier des changements d’heure et d’une interpolation sur les heures voisines.

### Question 4
Six clients ont plus de 10 % d’heures à zéro. 
Ces zéros correspondent soit à des périodes d’arrêt prolongé ou de fermeture du site, soit à un compteur arrêté définitivement (par exemple un client dont la dernière mesure non nulle date de septembre 2012). Si la série d’entraînement d’un client était constante, l’erreur de la naïve saisonnière $\vert{}y_t - y_{t-m}\vert{}$ vaudrait 0 et le dénominateur de la MASE serait nul, ce qui rendrait la MASE infinie ou indéfinie (c’est pourquoi le code ajoute un terme $\epsilon = 10^{-3}$ au dénominateur).

## Exercice 2

### Question 1

La série compte 26 304 heures et 321 clients, avec $L = 336$ et $H = 24$. Le pli 1 entraîne jusqu’au 2014-03-09 23:00 (19 176 h), valide jusqu’au 2014-04-06 23:00 et teste jusqu’au 2014-05-04 23:00, avec 8 988 fenêtres de validation et 8 988 de test (sha 079a44a0eed12fb4). Le pli 2 entraîne jusqu’au 2014-07-06 23:00 (22 032 h), valide jusqu’au 2014-08-03 23:00 et teste jusqu’au 2014-08-31 23:00, avec 8 988 fenêtres de validation et 8 988 de test (sha 7a9a691a76f9b503). Le pli 3 entraîne jusqu’au 2014-11-02 23:00 (24 888 h), valide jusqu’au 2014-11-30 23:00 et teste jusqu’au 2014-12-28 23:00, avec 8 988 fenêtres de validation et 8 988 de test (sha 50c49821067a0891). Tous les tests anti-fuite passent. L’empreinte est recopiée dans chaque fichier de prédictions pour que evaluate.py vérifie que les prédictions correspondent bien aux mêmes fenêtres de test.

### Question 2

#### Question a
Une normalisation calculée sur toute la série ferait passer la moyenne, la variance et l’échelle future des clients dans l’entraînement. Par exemple, un client qui s’arrête ou ferme en cours de période verrait sa moyenne globale abaissée, et un client dont le niveau change verrait son écart-type modifié par le futur. 

#### Question b 
En production, cette normalisation globale est impossible car les mesures futures n’existent pas encore. 

#### Question c 
RevIN n’est pas une fuite car il calcule ses statistiques sur le contexte passé de chaque fenêtre. Il ne rend pas la normalisation par pli inutile, car l’entraînement, la dénormalisation finale et le calcul des cibles dépendent encore de l’échelle du pli. 
Je m’attends à un écart faible entre dlinear-ref et dlinear-leakscaler, et plus net avec dlinear-leakwindows.

### Question 3

Non, ce n’est pas une fuite. À l’instant de prévision $t$, le contexte $[t-L, t)$ ne contient que des observations passées déjà connues. Seules les cibles $[t, t+H)$ doivent rester strictement dans le futur. 

### Question 4

Un tirage aléatoire crée une fuite temporelle : les fenêtres se chevauchent, donc l’entraînement contient des exemples voisins du test et le modèle interpole au lieu de prévoir le futur.

## Exercice 3

### Question 1

| Modèle | Pli 1 MASE | Pli 1 CRPS | Pli 2 MASE | Pli 2 CRPS | Pli 3 MASE | Pli 3 CRPS |
| --- | --- | --- | --- | --- | --- | --- |
| naive | 3.057 | 0.2541 | 3.742 | 0.2803 | 3.419 | 0.2339 |
| snaive168 | 1.101 | 0.0905 | 1.300 | 0.0784 | 1.163 | 0.0768 |
| snaive24 | 0.919 | 0.0639 | 0.992 | 0.0590 | 1.265 | 0.0891 |

La naïve $m = 24$ gagne sur les plis 1 et 2 car elle a la plus petite MASE et CRPS sur ces plis. La naïve $m = 168$ gagne sur le pli 3. La naïve $m = 24$ échoue les jours de transition, par exemple le lundi ou les jours fériés. La naïve $m = 168$ échoue quand la tendance ou la météo change d’une semaine à l’autre, ou lors d’un jour férié isolé.

### Question 2

La MASE de $m = 24$ n’est pas égale à 1 car le numérateur mesure l’erreur sur la fenêtre de test, alors que le dénominateur mesure l’erreur moyenne sur l’entraînement du pli. </br> 
Une MASE de 0,8 signifie que l’erreur moyenne est inférieure de 20 % à celle de la référence d’entraînement.</br> 
Le WQL ne pèse pas les clients de la même façon que la MASE : le WQL divise la somme des erreurs par la somme de $\vert{}y\vert{}$ et donne donc plus de poids aux gros clients, alors que la MASE moyenne un ratio par client.

### Question 3

La consommation suit un cycle journalier. On a répété la valeur de minuit pendant 24 heures et donc on a ignoré le creux de la nuit et les pics de journée. 

### Question 4

La couverture n’est pas égale à 80 %. Elle vaut 77,8 %, 82,1 % et 75,3 % pour snaive24, 73,0 %, 79,2 % et 76,5 % pour snaive168, et 76,6 %, 80,6 % et 70,7 % pour naive.
La non-stationnarité entre validation et test, et la dépendance temporelle des résidus qui contredit l’échangeabilité.