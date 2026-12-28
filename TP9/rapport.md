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