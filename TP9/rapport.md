# CI9 : Prévision de consommation électrique

Données : Artur Trindade, *ElectricityLoadDiagrams20112014*, UCI Machine Learning Repository, 2015, DOI : `10.24432/C58C86`, licence CC BY 4.0 (préparation horaire fournie par l’enseignant sur 2012–2014, 321 clients).

Utilisation de l'IA pour les tableaux et les calculs.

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

## Exercice 4

### Question 1

| Élément | CI 4 (MusicModel) | CI 9 (LSTMForecaster) |
| --- | --- | --- |
| Entrée | Indices entiers de tokens | Valeurs réelles normalisées (B,L,1) |
| Sortie | Logits sur le vocabulaire à chaque pas | Quantiles (B,H,K) sur le dernier pas |
| Perte | Entropie croisée | Perte pinball sur K=9 quantiles |
| Génération | Autorégressive pas à pas | Directe sur tout l'horizon H=24 |

Au CI 4, le modèle prédit un token puis le réinjecte en entrée pour le pas suivant. Ici, la génération autorégressive cumulerait les erreurs sur 24 pas et deviendrait lente sur des quantiles</br>

Calcul des paramètres de LSTMForecaster (avec RevIN) : </br>
RevIN : $\gamma$ (1) + $\beta$ (1) = 2 </br>
embedding (Linear(1, 64)) : $1 \times 64 + 64$ = 128 </br>
rnn (LSTM(64, 256)) : $4 \times (64 \times 256 + 256 \times 256 + 256 + 256) = 4 \times 82\,432$ = 329 728 </br>
fc (Linear(256, 24 \times 9 = 216)) : $256 \times 216 + 216$ = 55 512 </br>
Total : $2 + 128 + 329\,728 + 55\,512$ = 385 370 paramètres

### Question 2

Avec $k = 3$ et $n\_blocks = 7$ ($d \in \{1, 2, 4, 8, 16, 32, 64\}$), le champ réceptif vaut :$$R = 1 + 2(3 - 1)\sum_{i=0}^{6} 2^i = 1 + 4 \times 127 = 509$$Oui, $509 > 336$, donc il couvre tout le contexte. Pour couvrir une semaine ($168$ pas), il faut $1 + 4(2^n - 1) \ge 168$, soit $2^n - 1 \ge 41,75$, donc au minimum 6 blocs ($R = 253$, contre $R = 125$ pour 5 blocs).

### Question 3

Pour $L = 336$, $P = 16$ et $S = 8$, l'encodeur voit $(336 - 16) / 8 + 1 = \mathbf{41}$ tokens. Le coût quadratique de l'attention passe de $336^2$ à $41^2$, soit une réduction par un facteur $(336/41)^2 \approx \mathbf{67}$. La majorité des paramètres se trouve dans la tête linéaire finale head (Linear(41 * 128, 216) = $1\,133\,784$ paramètres sur $1\,538\,650$, soit environ $74\,\%$).

### Question 4

Sur le pli 1 ($19\,176\text{ h}$ d'entraînement), une série offre $19\,176 - (336 + 24) + 1 = 18\,817$ fenêtres, soit $18\,817 \times 321 = \mathbf{6\,040\,257}$ fenêtres distinctes sur les 321 clients. 
Partager un seul modèle augmente la quantité d'exemples d'entraînement et permet d'apprendre des motifs communs (cycles journaliers et hebdomadaires). En revanche, on perd les corrélations entre clients (météo commune, effets de réseau ou événements simultanés).

### Question 5

| Modèle | Pli 1 MASE | Pli 1 CRPS | Pli 2 MASE | Pli 2 CRPS | Pli 3 MASE | Pli 3 CRPS |
| --- | --- | --- | --- | --- | --- | --- |
| naive | 3.057 | 0.2541 | 3.742 | 0.2803 | 3.419 | 0.2339 |
| snaive168 | 1.101 | 0.0905 | 1.300 | 0.0784 | 1.163 | 0.0768 |
| snaive24 | 0.919 | 0.0639 | 0.992 | 0.0590 | 1.265 | 0.0891 |
| dlinear | 0.816 | 0.0604 | 0.892 | 0.0568 | 1.055 | 0.0727 |
| lstm | 0.963 | 0.0691 | 1.046 | 0.0645 | 1.179 | 0.0754 |
| tcn | 0.862 | 0.0630 | 0.937 | 0.0584 | 1.090 | 0.0722 |
| patchtst | 0.789 | 0.0572 | 0.855 | 0.0509 | 0.999 | 0.0658 |

`patchtst`, `dlinear`, `tcn` battent la naïve saisonnière. </br>
Non, PatchTST le bat sur les trois plis, même si DLinear reste proche avec beaucoup moins de paramètres. </br>
Non, le budget n'est pas suffisant car 10 runs sur 12 atteignent leur meilleur score au dernier pas (2000).

### Question 6 
| Modèle (Pli 1) | val_pinball | MASE | CRPS | cov80 | width80 |
| --- | --- | --- | --- | --- | --- |
| dlinear-ref | 0.07662 | 0.8164 | 0.0603 | 77.5 % | 0.2582 |
| dlinear-leakscaler | 0.07733 | 0.8168 | 0.0604 | 77.9 % | 0.2635 |
| dlinear-leakwindows | 0.07730 | 0.8131 | 0.0607 | 79.9 % | 0.3023 |

Oui, car les écarts restent très faibles entre les variantes. </br>
Non, car MASE (0,813–0,817) et CRPS (0,0603–0,0607) varient peu. </br>
RevIN normalise chaque fenêtre avec sa propre moyenne et son écart-type ce qui explique les faibles écats. De plus DLinear a une capacité linéaire faible et mémorise peu le bruit, et le bloc de test ne représente qu'environ 2,5 % de toute la série dans les fenêtres tirées par leakwindows. 
### Question 7 

Non, une fuite n'est pas acceptable même si elle change peu les chiffres. Elle invalide le protocole d'évaluation car les performances mesurées ne reflètent plus une mise en production où le futur est inconnu.

## Exercice 5

### Question 1 

Il faut que Chronos 2 ait les mêmes fenêtres de test, même horizon (24 h), mêmes 9 quantiles.</br>
Oui, à condition que tous les modèles (DLinear, LSTM, TCN, PatchTST et Chronos-2) reçoivent exactement les mêmes fenêtres de 336 pas. 

### Question 2

| Modèle | Pli 1 MASE | Pli 1 CRPS | Pli 1 cov80 | Pli 2 MASE | Pli 2 CRPS | Pli 2 cov80 | Pli 3 MASE | Pli 3 CRPS | Pli 3 cov80 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| naive | 3.057 | 0.2541 | 76.6 % | 3.742 | 0.2803 | 80.6 % | 3.419 | 0.2339 | 70.7 % |
| snaive168 | 1.101 | 0.0905 | 73.0 % | 1.300 | 0.0784 | 79.2 % | 1.163 | 0.0768 | 76.5 % |
| snaive24 | 0.919 | 0.0639 | 77.8 % | 0.992 | 0.0590 | 82.1 % | 1.265 | 0.0891 | 75.3 % |
| dlinear | 0.816 | 0.0604 | 77.6 % | 0.892 | 0.0568 | 78.4 % | 1.055 | 0.0727 | 75.7 % |
| lstm | 0.963 | 0.0691 | 80.5 % | 1.046 | 0.0645 | 74.5 % | 1.179 | 0.0754 | 73.7 % |
| tcn | 0.862 | 0.0630 | 79.3 % | 0.937 | 0.0584 | 82.5 % | 1.090 | 0.0722 | 76.1 % |
| patchtst | 0.789 | 0.0572 | 78.6 % | 0.855 | 0.0509 | 74.8 % | 0.999 | 0.0658 | 78.8 % |
| chronos-2-synth | 0.802 | 0.0576 | 75.0 % | 0.841 | 0.0519 | 76.2 % | 1.011 | 0.0647 | 72.1 % |
| chronos-2-small | 0.731 | 0.0516 | 76.2 % | 0.798 | 0.0490 | 76.0 % | 0.987 | 0.0644 | 72.2 % |
| chronos-2 | 0.716 | 0.0507 | 77.5 % | 0.758 | 0.0460 | 78.1 % | 0.878 | 0.0574 | 74.7 % |

Ainsi les modèles de fondation Chronos-2 pré-entraînés sur données réelles sont meilleurs que les baselines et les modèles entraînés sur les trois plis. 

### Question 3

Oui, Electricity figure dans la table 6 (page 20), avec les fréquences 15min, 1H, 1W, 1D et 370 séries. Les scores de chronos-2 et chronos-2-small peuvent profiter d'une fuite de domaine. chronos-2-synth reste bon, mais perd face à chronos-2 (MASE 0,802 vs 0,716 pli 1 ; 0,841 vs 0,758 pli 2 ; 1,011 vs 0,878 pli 3). Les données réelles apportent un gain net.

### Question 4

chronos-2-small (CPU, pli 1) : 3,6 s / 1 000 fenêtres (32,2 s). </br>

chronos-2-small (GPU) : 1,3 s / 1 000 (pli 1), 0,5 s / 1 000 (plis 2 et 3). </br>

chronos-2 (GPU) : 1,2 s / 1 000 fenêtres (10,7 s par pli). </br>

chronos-2-synth (GPU) : 1,2 s / 1 000 fenêtres (10,8 s par pli). </br>

Entraînement exercice 4 (8 988 fenêtres, GPU) : dlinear ~4,2 s, patchtst ~12,8 s, tcn ~18 s, lstm ~25 s. </br>
Ainsi L'inférence Chronos-2 est proche de ces durées, sans entraînement.

## Exercice 6 

### Question 1 

tcn : 79,3 % </br>
snaive24 : 78,4 % </br>
patchtst : 77,4 % </br>
dlinear : 77,2 % </br>
chronos-2 : 76,7 % </br>
snaive168 : 76,3 % </br>
lstm : 76,2 % </br>
naive : 76,0 % </br>
chronos-2-small : 74,8 % </br>
chronos-2-synth : 74,4 % </br>

Bien calibrés : tcn et snaive24 </br> 
trop prudents : aucun </br>
trop confiants : chronos-2-synth et chronos-2-small </br>
À couverture comparable (76,7 % contre 77,2 % et 77,4 %), chronos-2 donne l'intervalle le plus étroit (largeur 0,170).

### Question 2 

dlinear : 9,08 % </br>
patchtst : 4,24 % </br>
lstm : 2,71 % </br>
tcn : 0,75 % </br>
chronos-2 : 0,14 % </br>
chronos-2-synth : 0,13 % </br>
chronos-2-small : 0,11 % </br>
naive, snaive24, snaive168 : 0,00 % </br>

Les modèles entrainés prédisent chaque quantile avec une sortie linéaire indépendante sans contrainte d'ordre, donc ils ont un taux de croisement non nul. Chronos-2 a un corpus massif et une tête résiduelle qui réduit ces inversions. Le tri dans save_preds améliore ou conserve la perte pinball, car des quantiles ordonnés réduisent toujours l'erreur par rapport à des quantiles croisés.

### Question 3

Le CRPS d'une distribution $F$ face à une observation $y$ vaut $\text{CRPS}(F, y) = \int_{-\infty}^{+\infty} (F(z) - \mathbf{1}_{z \ge y})^2 \, dz$. </br>
Pour une prévision ponctuelle $\hat{y}$, la fonction de répartition vaut $F(z) = \mathbf{1}_{z \ge \hat{y}}$. </br>
L'intégrande vaut 1 entre $y$ et $\hat{y}$, et 0 ailleurs. </br>
L'intégrale donne la longueur de cet intervalle, soit $\vert{}y - \hat{y}\vert{}$. </br>
Le CRPS généralise l'erreur absolue (MAE) et permet de comparer un modèle ponctuel et un modèle probabiliste sur la même échelle. </br>

### Question 4

![prevision](figs/prevision_2014-12-15_MT_297.png)

snaive24 garde une largeur constante sur les 24 heures, car il ajoute des résidus globaux. dlinear, patchtst, chronos-2 et chronos-2-synth varient selon l'heure, avec un intervalle étroit la nuit et plus large le jour. dlinear produit l'intervalle le plus large aux pics.

Les baselines calculent les quantiles à partir des résidus globaux de l'historique sans dépendre de l'heure, donc leur intervalle garde une largeur constante.

## Rapport final 

### Question 1

Protocole : 3 plis, contexte $L = 336$ heures, horizon $H = 24$ heures, 9 quantiles, normalisation par série. Matériel : NVIDIA L4 (Chronos-2), NVIDIA H100 NVL (DLinear, LSTM, TCN, PatchTST), CPU (baselines, chronos-2-small-cpu).

| Modèle | MASE | Gain MASE / snaive24 | CRPS (WQL) | cov80 | width80 |
| --- | --- | --- | --- | --- | --- |
| chronos-2 | 0.784 ± 0.069 | +25.4 % | 0.0514 ± 0.0047 | 76.7 % | 0.170 |
| chronos-2-small | 0.839 ± 0.108 | +20.7 % | 0.0550 ± 0.0067 | 74.8 % | 0.174 |
| patchtst | 0.881 ± 0.087 | +16.3 % | 0.0580 ± 0.0061 | 77.4 % | 0.201 |
| chronos-2-synth | 0.885 ± 0.090 | +16.0 % | 0.0581 ± 0.0052 | 74.4 % | 0.193 |
| dlinear | 0.921 ± 0.100 | +12.6 % | 0.0633 ± 0.0068 | 77.2 % | 0.290 |
| tcn | 0.963 ± 0.095 | +8.5 % | 0.0645 ± 0.0057 | 79.3 % | 0.255 |
| lstm | 1.062 ± 0.089 | -1.1 % | 0.0697 ± 0.0045 | 76.2 % | 0.258 |
| snaive24 | 1.059 ± 0.149 | 0.0 % | 0.0707 ± 0.0132 | 78.4 % | 0.233 |
| snaive168 | 1.188 ± 0.083 | -14.3 % | 0.0819 ± 0.0061 | 76.3 % | 0.304 |
| naive | 3.406 ± 0.280 | -226.7 % | 0.2561 ± 0.0190 | 76.0 % | 0.925 |

### Question 2

| Modèle | Paramètres | Entraînement (s) | Inférence / 1 000 (s) | Gain CRPS / snaive24 |
| --- | --- | --- | --- | --- |
| chronos-2 | 119 477 664 | 0 | 1.1920 | +27.3 % |
| chronos-2-small | 27 934 624 | 0 | 0.7540 | +22.2 % |
| chronos-2-small-cpu | 27 934 624 | 0 | 3.5805 | +22.2 % |
| chronos-2-synth | 118 985 888 | 0 | 1.2016 | +17.8 % |
| patchtst | 1 538 650 | 38 | 0.0031 | +18.0 % |
| dlinear | 145 586 | 13 | 0.0003 | +10.5 % |
| tcn | 175 002 | 54 | 0.0107 | +8.8 % |
| lstm | 385 370 | 75 | 0.0063 | +1.4 % |
| snaive24 | 0 | 0 | 0.0034 | 0.0 % |
| snaive168 | 0 | 0 | 0.0033 | -15.8 % |
| naive | 0 | 0 | 0.0085 | -262.2 % |

```text
Coût / 1k (s)
3.6 |                       [chronos-2-small-cpu]
1.2 |           [chronos-2]  [chronos-2-synth]
0.8 |               [chronos-2-small]
0.01|                                  [tcn] [lstm] [patchtst] [dlinear] [snaive24]
    +-----------------------------------------------------------------------------> CRPS
      0.051               0.055      0.058          0.063  0.065 0.070 0.071

```

Les écarts entre modèles restent proches des écarts entre plis. Le pli 3 dégrade tous les modèles.

### Question 3

Je recommande chronos-2 sur GPU. Il offre le meilleur CRPS (0.0514) et coûte environ 6 minutes pour 300 000 clients. Le protocole de réentraînement suit un calendrier hebdomadaire ou mensuel pour les modèles locaux. Le suivi MLOps surveille la dérive des entrées (PSI, KS), la dérive des cibles et la couverture 80 %. Si les données clients étaient dans le pré-entraînement, j'ajouterais un jeu de test strictement hors corpus.

### Question 4
Sont solides : la supériorité de naive perdue face aux modèles saisonniers, le coût d'inférence plus élevé de Chronos-2, la présence d'Electricity dans la table 6.
Ne sont pas solides : le classement fin entre modèles proches (patchtst et chronos-2-synth), la calibration exacte sur un nouveau pli, l'absence de fuite réelle sans test sur une graine et un réglage multiples.