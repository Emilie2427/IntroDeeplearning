# CI6 : Accélérer un ResNet

Les tableaux ont été créés à l'aide d'IA mais j'ai reformulé les analyses et réponses aux questions. 

## Exercice 0 

La sortie de check_env.py est : </br>
Job 54598 sur arcadia-slurm-node-3 ; </br>
GPU : MIG-98abd536-0548-5116-b4f8-70a7163dd6fb ; </br>
CPU : 4 </br>
GPU 0: NVIDIA H100 NVL (UUID: GPU-c8a4c7b7-5b45-2033-9a40-92b4cf03cf33)</br>
MIG 1g.12gb    </br>
 Device  0: (UUID: MIG-98abd536-0548-5116-b4f8-70a7163dd6fb) </br>

La puissance de calcul d'un CPU est bien inférieure à celle d'un GPU. LES CPUs risquent d'avoir du mal à alimenter assez rapidement le H100 en mini-batchs, et donc toute la puissance du GPU ne sera pas exploitée, car le GPU va attendre. 

## Exercice 1 

Lors de l'execution du common.py, j'ai eu l'erreur suivante : AttributeError: Unknown attribute fp32_precision. </br>
Pour corriger cette erreur j'ai remplacé fp32_precision part tf32.

### Question 1 

ref-synth : 
- Débit : 124.9 images/s
- Pic mémoire : 5.93 Gio
ref-raw : 
- Débit : 124.6 images/s
- Pic mémoire : 5.93 Gio
- Temps d'une époque : 103.7

### Question 2 

On utilie l'optimiseur AdamW, d'après le cours, un paramètre entraîné avec AdamW coûte 16 octets au total. Pour ResNet-50, on a 23,5 millions de paramètres. 
Ainsi $$\text{Mémoire statique} \approx 23,5 \times 10^6 \times 16 \text{ octets} \approx 376 \text{ Mio} \ (\approx 0,38 \text{ Gio})$$ </br>
On utilise 84 Mio par image en FP32 pour un ResNet-50 lors de l'activiation. Pour un batch de taille $64$ : $64 \times 84 \text{ Mio} \approx 5376 \text{ Mio} \ (\approx 5,38 \text{ Gio})$ </br>
Ainsi on a un total de 5,76 Gio. 

### Question 3
Ce que montre ref-async c'est que le CPU met la tâche dans la file d'attente à 16.4ms, mais que le GPU a entièrement terminé d'exécuter tous les calculs au bout de 512.2 ms. </br>
Si l'on ne synchronise pas, le chronomètre s'arrête dès que le CPU a fini d'envoyer l'ordre au GPU. On mesurerait alors la vitesse du CPU à donner des ordres et non la performance réelle du GPU. L'appel à torch.cuda.synchronize() force le CPU à attendre que le GPU ait réellement terminé d'exécuter les calculs, révélant la durée réelle. 

### Question 4
D'après results_max_batch.csv, le batch maximal en fp32 est 120. Donc on peut en conclure que la formule est cohérente et fidèle à la réalité. 

### Question 5 
ref-synth  a pour débit de 124,9 images/s (min = 124,9, max = 124,9), tandis que ref-raw a pour débit 124,6 images/s (min = 124,6, max = 124,8). Donc on a une différence 0,3 image/s, on peut en déduire que les deux configurations tournent à la même vitesse. Cela s'explique par le fait qu'en fp32, le GPU met suffisamment de temps à calculer le forward et le backward pour que les 3 workers CPU aient le temps de lire les JPEG sur le SSD local, les décoder et les transférer de manière asynchrone. 

## Exercice 2

Je n'arrive pas à mettre les fichiers json sur https://ui.perfetto.dev. 
![Erreur](erreur_perfetto.png)

## Exercice 3

### Question 1
| Configuration | Données | Débit (img/s) | Pic mémoire (Go) | Temps de compilation (s) |
| :--- | :--- | :---: | :---: | :---: |
| `fp32`, `channels_last=False`, `compile=False` | `synthetic` | 823.4 | 5.93 | — |
| `tf32`, `channels_last=False`, `compile=False` | `synthetic` | 1639.9 | 5.93 | — |
| `bf16`, `channels_last=False`, `compile=False` | `synthetic` | 1907.5 | 3.29 | — |
| `bf16`, `channels_last=True`, `compile=False` | `synthetic` | 3143.7 | 3.29 | — |
| `bf16`, `channels_last=True`, `compile=True` | `synthetic` | 4063.6 | 3.24 | 45.4 |
| `bf16`, `channels_last=True`, `compile=False` | `raw` (`workers=1`) | 281.9 | 3.29 | — |
| `bf16`, `channels_last=True`, `compile=True` | `raw` (`workers=1`) | 307.4 | 3.19 | 8.5 |
| `bf16`, `channels_last=True`, `compile=False` | `raw` (`workers=3`) | 1060.2 | 3.29 | — |
| `bf16`, `channels_last=True`, `compile=True` | `raw` (`workers=3`) | 1327.0 | 3.19 | 11.1 |
| `bf16`, `channels_last=True`, `compile=False` | `small` (`workers=1`) | 421.7 | 3.29 | — |
| `bf16`, `channels_last=True`, `compile=True` | `small` (`workers=1`) | 547.9 | 3.19 | 11.9 |
| `bf16`, `channels_last=True`, `compile=False` | `small` (`workers=3`) | 2832.1 | 3.29 | — |
| `bf16`, `channels_last=True`, `compile=True` | `small` (`workers=3`) | 1502.9 | 3.19 | 11.0 |

### Question 2

On remarque qu'il y a un changement de matériel, dans l'exercice 1, on avait NVIDIA H100 NVL MIG 1g.12gb, donc un débit de 124 images/s tandis que dans cet exercice on a NVIDIA H100 NVL, soit un débit de 823,4 images/s. </br>
Ecart type : $$\frac{823,4 - 124,9}{124,9} \approx +559,2\,\% \quad (\text{soit un facteur } \times 6,59)$$ 
Donc j'en conclus qu'on ne peut pas comparer les débits car le matériel a changé 

### Question 3 

 Facteur de gain (accélération) : $S = \frac{D_{\text{après}}}{D_{\text{avant}}}$

Mesures `logs/tp6-ex3-57683.out`:
  * `fp32-synthetic` : $823{,}4\text{ img/s}$ (pic mémoire : $5{,}93\text{ Go}$)
  * `tf32-synthetic` : $1639{,}9\text{ img/s}$ (pic mémoire : $5{,}93\text{ Go}$)
  * `bf16-synthetic` : $1907{,}5\text{ img/s}$ (pic mémoire : $3{,}29\text{ Go}$)
  * `bf16-cl-synthetic` : $3143{,}7\text{ img/s}$ (pic mémoire : $3{,}29\text{ Go}$)
  * `bf16-cl-compile-synthetic` : $4063{,}6\text{ img/s}$ (pic mémoire : $3{,}24\text{ Go}$)[cite: 21, 34, 35, 62]

Ainsi on a 
* **TF32** (`fp32` $\rightarrow$ `tf32`) : $\frac{1639{,}9}{823{,}4} = \mathbf{\times 1{,}99}$ (cumulé vs `fp32` : $\mathbf{\times 1{,}99}$)
* **BF16** (`tf32` $\rightarrow$ `bf16`) : $\frac{1907{,}5}{1639{,}9} = \mathbf{\times 1{,}16}$ (cumulé vs `fp32` : $\frac{1907{,}5}{823{,}4} = \mathbf{\times 2{,}32}$)
* **`channels_last`** (`bf16` $\rightarrow$ `bf16-cl`) : $\frac{3143{,}7}{1907{,}5} = \mathbf{\times 1{,}65}$ (cumulé vs `fp32` : $\frac{3143{,}7}{823{,}4} = \mathbf{\times 3{,}82}$)
* **`torch.compile`** (`bf16-cl` $\rightarrow$ `bf16-cl-compile`) : $\frac{4063{,}6}{3143{,}7} = \mathbf{\times 1{,}29}$ (cumulé vs `fp32` : $\frac{4063{,}6}{823{,}4} = \mathbf{\times 4{,}94}$)

Lorsqu'on passe en TF32, le GPU passe de ses cœurs classiques à des unités dédiées aux calculs matriciels (les Tensor Cores). On va environ 2 fois plus vite qu'en FP32 sans modifier le format des données en mémoire (on garde 5,93 Go).

Lorsqu'on passe en BF16, les activations et calculs utilisent des nombres codés sur 2 octets en mémoire au lieu de 4. Comme ils sont deux fois plus légers qu'en FP32/TF32, on gagne du temps à les déplacer et on divise presque par deux la mémoire utilisée (3,29 Go au lieu de 5,93 Go). 

Pour channels_last, on range les pixels de l'image exactement dans l'ordre attendu par les Tensor Cores (NHWC). Ainsi le GPU lit directement les données sans perdre de temps à les réorganiser.

Enfin torch.compile, au lieu de lancer plusieurs petites opérations séparées (qui lisent et réécrivent en mémoire à chaque fois), PyTorch les regroupe en une seule grosse opération.

### Question 4 

| Configuration | `synthetic` (calcul seul) | `raw` (`1 worker`) | `raw` (`3 workers`) | `small` (`1 worker`) | `small` (`3 workers`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `bf16-cl` | 3143,7 img/s | 281,9 img/s (÷11,2) | 1060,2 img/s (÷3,0) | 421,7 img/s (÷7,5) | 2832,1 img/s (÷1,11) |
| `bf16-cl-compile` | 4063,6 img/s | 307,4 img/s (÷13,2) | 1327,0 img/s (÷3,1) | 547,9 img/s (÷7,4) | 1502,9 img/s (÷2,7) |

Pour le synthetic, les images sont déjà en mémoire GPU, donc le chargement n'utilise pas le CPU et le GPU calcule à pleine vitesse. </br>
Pour raw avec 1 worker, comme les images sont grandes, le seul worker CPU met beaucoup de temps à les lire et les décoder pendant que le GPU ne fait rien. </br>
Pour raw avec 3 workers, ils mettent moins de temps à décoder plus d'images puisqu'ils sont plus nombreux, mais ils restent 3x plus lent que le calcul GPU. </br>
Pour small avec 1 worker, comme les images sont préredimensionnées, le débit est meilleur que raw avec 1 worker, mais il reste trop lent pour alimenter le GPU sans qu'il attende. </br>
Pour small avec 3 workers, le CPU a un débit proche du synthetic, donc il arrive à presque alimenter le GPU en continu. </br>

Le goulot d'étranglement pour raw (1 et 3 workers) et small (1 worker) est le CPU parce que le GPU passe la majorité de son temps à attendre les batchs. Pour small 3 workers sans compilation le goulot n'est pratiquement plus le chargement CPU, le CPU alimente le GPU presque en continu et que c'est maintenant le calcul du GPU qui limite le débit. Mais dès qu'on accélère encore le GPU avec compile le GPU réclame les images plus vite, et le chargement CPU redevient le goulot </br>

Quand le chargement limite fortement, accélérer le GPU, faire compute, ne rapporte presque rien en débit global. </br>

| Configuration (`1 worker`) | Médiane (`img_s`) | Min (`img_s_min`) | Max (`img_s_max`) | Écart (`Max − Min`) |
| :--- | :---: | :---: | :---: | :---: |
| `bf16-cl-raw-w1` | 281,9 | 252,1 | 338,4 | 86,3 img/s (~31 %) |
| `bf16-cl-compile-raw-w1` | 307,4 | 228,7 | 323,3 | 94,6 img/s (~31 %) |
| `bf16-cl-small-w1` | 421,7 | 411,5 | 466,8 | 55,3 img/s (~13 %) |
| `bf16-cl-compile-small-w1` | 547,9 | 543,9 | 567,9 | 24,0 img/s (~4 %) |

En données synthétiques, la dispersion est infime (< 1 %, avec 3131,2 à 3151,5 img/s) car le GPU est isolé. À 1 worker, la dispersion explose (par exemple 31% sur la première ligne) parce que le temps d'exécution dépend du CPU et du disque, qui sont partagés avec les autres tâches du nœud. </br>

La loi d'Amdahl indique que si une fraction $p$ du temps est accélérée par un facteur $k$ (le calcul GPU) et qu'une fraction incompressible $(1 - p)$ ne l'est pas (ici le chargement CPU), l'accélération globale est bornée par :$$S = \frac{1}{(1 - p) + \frac{p}{k}} \xrightarrow[k \to \infty]{} \frac{1}{1 - p}$$
Donc accélérer le GPU ne permet pas d'avoir un gain suffisant car le gain est borné par la loi d'Amdahl. 

### Question 5
 
Un H100 entier est environ 7 fois plus rapide en calcul qu'un MIG.

Sur le jeu small, 3 workers suffisaient presque à suivre le rythme du calcul GPU. Comme un H100 entier est 7 fois plus rapide en calcul, il faut environ $3 \times 7 = 21\text{ workers}$. </br>
Sur le jeu raw , 3 workers permettaient d'atteindre environ $\frac{1}{3}$ de la capacité de calcul. Pour alimenter un H100 entier en raw, il faudrait donc autour de $3 \times 3 \times 7 \approx \mathbf{63\text{ workers}}$ (soit une soixantaine de workers). </br>
Capacité d'un nœud arcadia (30 cœurs),  pour le jeu small, les 30 cœurs suffiraient tout juste, puisqu'il en faut environ 21 au minimum (en comptant aussi le processus principal). En revanche, ils ne suffiraient pas pour le jeu raw.</br>

### Question 6

Dans `ex3.sh`, `torch.compile` est exécuté cinq fois successives sur le même modèle (`resnet50`, `batch=64`, `bf16`, `channels_last`) :
1. `bf16-cl-compile-synthetic` : **45,4 s**
2. `bf16-cl-compile-raw-w1` : **8,5 s**
3. `bf16-cl-compile-raw-w3` : **11,1 s**
4. `bf16-cl-compile-small-w1` : **11,9 s**
5. `bf16-cl-compile-small-w3` : **11,0 s**

On remarque que la première exécution est 4-5 fois plus lente que les autres. Cela s'explique par le fait que lors du premier lancement, le compilateur doit faire plusieurs opérations qu'il ne fait pas aux lancement suivants puisqu'il recharge directement les noyaux déjà compilés depuis le cache. </br>

Calculs faits par l'ia, analyse reformulée par moi

**Formule appliquée :**
* Temps d'un pas (itération) : $t_{\text{pas}} = \frac{\text{batch}}{D}$
* Nombre d'itérations $N$ pour amortir le temps de compilation $T_{\text{comp}}$ :
  $$N = \frac{T_{\text{comp}}}{t_{\text{pas, sans compile}} - t_{\text{pas, avec compile}}}$$

**Données (calcul pur en `synthetic`, `batch = 64`) :**
* Débit sans compilation (`bf16-cl-synthetic`) : $3143{,}7\text{ img/s} \implies t_{\text{sans}} = \frac{64}{3143{,}7} \approx 20{,}36\text{ ms/pas}$
* Débit avec compilation (`bf16-cl-compile-synthetic`) : $4063{,}6\text{ img/s} \implies t_{\text{avec}} = \frac{64}{4063{,}6} \approx 15{,}75\text{ ms/pas}$
* Gain par pas : $\Delta t = 20{,}36 - 15{,}75 = \mathbf{4{,}61\text{ ms/pas}}$ ($0{,}00461\text{ s}$)

**Application :**
* **Sans cache (1re compilation, $T_{\text{comp}} = 45{,}4\text{ s}$) :**
  $$N = \frac{45{,}4}{0{,}00461} \approx \mathbf{9\,851\text{ itérations}}$$
* **Avec cache (compilations suivantes, $T_{\text{comp}} \approx 11{,}0\text{ s}$, ou $8{,}5\text{ s}$ au minimum) :**
  $$N = \frac{11{,}0}{0{,}00461} \approx \mathbf{2\,387\text{ itérations}} \quad \left(\text{et } \frac{8{,}5}{0{,}00461} \approx \mathbf{1\,844\text{ itérations}} \text{ pour } 8{,}5\text{ s}\right)$$

Pour compiler au démarrage, il faut 11 sec avec cache et 45,4 sans. Or chaque pas fait gagner 4,61sec, donc $$402 \times 0{,}00461\text{ s} \approx \mathbf{1{,}85\text{ seconde}}$$ qui est largement inférieur au temps perdu au démarrage, donc ce n'est pas rentable pour 2 epochs. 

### Question 7

| Métrique / Critère | `fp32` | `bf16` (précision mixte) | Rapport / Observation |
| :--- | :---: | :---: | :--- |
| **Batch maximal mesuré** | **1 128** | **2 200** | Rapport réel : $\frac{2\,200}{1\,128} \approx \mathbf{1{,}95}$ |

Le cours dit quu'en passant de fp32 à bf16, la mémoire occupée par les activations est divisée par 2, ce qui permet en théorie de doubler la taille du batch maximal à mémoire GPU constante, donc le résultat obtenu est conforme au cours. </br>
Il y a certains éléments qui ont une taille fixe comme les gradients accumulés, donc ces éléments ne changent pas en bf16, ce qui explique que le rapport n'est pas de 2. 

### Question 8

| Métrique | `train.py` (époque 0) | `train.py` (époque 1) | `ref-raw` (exercice 1) |
| :--- | :---: | :---: | :---: |
| **Durée d'époque** | **61,8 s** | **10,6 s** | **103,7 s** |
| **Débit** | 208 img/s | 1 213 img/s | 124,6 img/s |
| **Top-1 validation** | **0,990** (99,0 %) | **0,994** (99,4 %) | — |
| **Accélération vs `ref-raw`** | $\frac{103{,}7}{61{,}8} \approx \mathbf{1{,}68\times}$ | $\frac{103{,}7}{10{,}6} \approx \mathbf{9{,}78\times}$ | Référence ($1{,}00\times$) |

La première époque est plus lente car les noyaux sont compilés et mis en cache, il y a aussi le démarrage des workers. 
Sur la seconde époque (régime établi) : $\frac{103{,}7\text{ s}}{10{,}6\text{ s}} \approx \mathbf{9{,}78\times}$ plus rapide que ref-raw (soit près de $10\times$).Sur les 2 époques cumulées : train.py prend $61{,}8 + 10{,}6 = \mathbf{72{,}4\text{ s}}$, contre $2 \times 103{,}7 = \mathbf{207{,}4\text{ s}}$ pour ref-raw, soit un gain global de $\frac{207{,}4}{72{,}4} \approx \mathbf{2{,}86\times}$ sur l'ensemble des deux époques.

## Exercice 4

### Question 1

transport utilisé est NET/Socket. </br>
Durée : 877,7 ms </br>
Débit algorithmique (algbw) : 0,12 Go/s </br>
Débit par lien / bus (busbw) : 0,12 Go/s </br>
Conversion en Gbit/s : 
$$0{,}12\text{ Go/s} \times 8 = \mathbf{0{,}96\text{ Gbit/s}}$$
il s'agit d'un lien Ethernet à 1 Gbit/s (réseau TCP/IP via socket ens18)

### Question 2
| Mesure (`tag` / étape) | `accum` / `bf16_hook` | Temps par pas | Débit global ($D$) | Accélération $S = D_2 / D_1$ | Efficacité $E = S / 2$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **A. `check_dist` (all-reduce 102 Mo, 2 nœuds)** | — | `877,7 ms` *(all-reduce)* | `0,12 Go/s` (`0,96 Gbit/s`) | — | — |
| **B. `l4-x1` (réf. 1 GPU)** | `1` / `False` | `137,8 ms` | `464,5 img/s` ($D_1$) | `1,00` *(réf.)* | `0,50` *(1 GPU)* |
| **C. `l4-x2` (DDP 2 nœuds)** | `1` / `False` | `867,2 ms` | `147,6 img/s` ($D_2$) | $\frac{147{,}6}{464{,}5} \approx \mathbf{0{,}32}$ | $\frac{0{,}32}{2} \approx \mathbf{0{,}16}$ (`15,9 %`) |
| **D. `l4-x2-bf16hook` (DDP + hook bf16)** | `1` / `True` | `464,1 ms` | `275,8 img/s` ($D_2$) | $\frac{275{,}8}{464{,}5} \approx \mathbf{0{,}59}$ | $\frac{0{,}59}{2} \approx \mathbf{0{,}30}$ (`29,7 %`) |
| **E. `l4-x1-accum8` (réf. 1 GPU, accum. 8)** | `8` / `False` | `1 042,9 ms` | `490,9 img/s` ($D_1$) | `1,00` *(réf. accum. 8)* | `0,50` *(1 GPU)* |
| **F. `l4-x2-accum8-bf16hook` (DDP, accum. 8 + hook bf16)** | `8` / `True` | `1 372,3 ms` | `746,2 img/s` ($D_2$) | $\frac{746{,}2}{490{,}9} \approx \mathbf{1{,}52}$ | $\frac{1{,}52}{2} \approx \mathbf{0{,}76}$ (`76,0 %`) |

### Question 3 
Nombre de paramètres entraînables du modèle (ResNet-50 à 10 classes) : $N_{\text{param}} = 23{,}5 \times 10^6\text{ paramètres}$ </br>
Format des gradients communiqués par défaut dans DDP : fp32 ($32\text{ bits}$ par gradient) </br>
Conversion bits $\rightarrow$ octets : $1\text{ octet} = 8\text{ bits}$ </br>
Taille mémoire d'un gradient en fp32 :$$s_{\text{fp32}} = \frac{32\text{ bits}}{8\text{ bits/octet}} = 4\text{ octets}$$ </br>
Volume total des gradients à synchroniser :$$V_{\text{grad}} = N_{\text{param}} \times s_{\text{fp32}}$$ </br>

Ce qui donne : $$s_{\text{fp32}} = \frac{32}{8} = \mathbf{4\text{ octets}}$$ $$V_{\text{grad}} = 23{,}5 \times 10^6 \times 4\text{ octets} = 94 \times 10^6\text{ octets} = \mathbf{94\text{ Mo}}$$ </br>

Temps de calcul sur 1 GPU (l4-x1) : $t_1 = \mathbf{137{,}8\text{ ms}}$ </br>  
Temps de communication estimé (94 Mo) : $t_c \approx \mathbf{807\text{ ms}}$ </br>
Temps mesuré sur 2 nœuds (l4-x2) : $t_{\text{mesuré}} = \mathbf{867{,}2\text{ ms}}$ </br>

| Modèle / Scénario | Formule | Valeur | Écart avec $t_{\text{mesuré}}$ (`867,2 ms`) |
| :--- | :---: | :---: | :---: |
| **Aucun recouvrement** (calcul puis communication séquentiels) | $t_1 + t_c$ | $137{,}8 + 807 \approx \mathbf{944{,}8\text{ ms}}$ | $+77{,}6\text{ ms}$ (plus lent que mesuré) |
| **Temps mesuré** (`l4-x2`) | $t_{\text{mesuré}}$ | **$\mathbf{867{,}2\text{ ms}}$** | Référence mesurée |
| **Recouvrement parfait** (communication totalement masquée par le calcul) | $\max(t_1, t_c)$ | $\max(137{,}8;\, 807) \approx \mathbf{807{,}0\text{ ms}}$ | $-60{,}2\text{ ms}$ (borne théorique) |

$$t_{\text{caché}} = (t_1 + t_c) - t_{\text{mesuré}} \approx 944{,}8 - 867{,}2 \approx \mathbf{77{,}6\text{ ms}}$$
Pendant ces ~77,6 ms, le GPU termine la fin de la passe backward en parallèle de l'envoi par NCCL des premiers buckets de gradients déjà prêts sur le réseau.

### Question 4 

L'option --bf16-hook active un hook de communication DDP qui convertit les gradients en bf16 (2 octets au lieu de 4 en fp32) juste avant la synchronisation all-reduce entre les GPU, puis les reconvertit en fp32 après communication. Le volume réseau est ainsi divisé par 2, puisqu'on passe de 4 octets à 2 octets, ce qui réduit la taille des tenseurs échangés et par conséquent le temps de communication et débit sont améliorés. Le risque est de perdre la précision numérique sur les gradients

### Question 5 

Chaque GPU garde son propre batch de 64 images au lieu de partager un batch global fixe, ce qui fait passer le batch de 64 sur 1 GPU à 128 sur 2 GPU (et de 512 à 1 024 avec accum=8). La loi d'Amdahl ne s'applique donc pas directement car la charge totale augmente avec le nombre de GPU au lieu d'être divisée.

Nombre de micro-batchs par pas : $k = 8$ (--accum 8) </br>
Temps de calcul par micro-batch sur 1 GPU :Avec l4-x1 (accum=1) : $t_1 = \mathbf{137{,}8\text{ ms}}$ </br>
(Ou via l4-x1-accum8 : $1\,042{,}9 / 8 \approx \mathbf{130{,}4\text{ ms}}$ par micro-batch) </br>
Temps de communication avec --bf16-hook (gradients divisés par 2 : $47\text{ Mo}$ au lieu de $94\text{ Mo}$) :$$t_c^{\text{bf16}} = \frac{t_c^{\text{fp32}}}{2} \approx \frac{807}{2} = \mathbf{403{,}5\text{ ms}}$$ </br>
Durée recouverte trouvée précédemment : $t_{\text{rec}} \approx \mathbf{77{,}6\text{ ms}}$ </br>
Temps mesuré sur l4-x2-accum8-bf16hook : $T_{2,\text{mesuré}} = \mathbf{1\,372{,}3\text{ ms}}$ </br>
Ainsi on a : </br>
Avec $t_1 = 137{,}8\text{ ms}$ (référence l4-x1) :$$T_2 \approx 8 \times 137{,}8 + 403{,}5 - 77{,}6 = 1\,102{,}4 + 403{,}5 - 77{,}6 = \mathbf{1\,428{,}3\text{ ms}}$$ </br>
(Variante avec $k \, t_1 = 1\,042{,}9\text{ ms}$ issu de l4-x1-accum8 :)$$T_2 \approx 1\,042{,}9 + 403{,}5 - 77{,}6 = \mathbf{1\,368{,}8\text{ ms}}$$

| Référence utilisée pour $k \, t_1$ | Prédiction $T_2$ | Mesure réelle | Écart relatif |
| :--- | :---: | :---: | :---: |
| **$8 \times t_1(\text{l4-x1}) = 1\,102{,}4\text{ ms}$** | **$1\,428{,}3\text{ ms}$** | **$1\,372{,}3\text{ ms}$** | **$+4{,}1\,\%$** ($+56{,}0\text{ ms}$) |
| **$T_1(\text{l4-x1-accum8}) = 1\,042{,}9\text{ ms}$** | **$1\,368{,}8\text{ ms}$** | **$1\,372{,}3\text{ ms}$** | **$-0{,}26\,\%$** ($-3{,}5\text{ ms}$) |

On remarque que la prédiction est très proche du réelle. Sans accumulation, pour traiter 8 micro-batchs, on fait 8 transferts réseau, donc le réseau bloque les GPU 8 fois. Alors qu'avec accumulation, our traiter les mêmes 8 micro-batchs, on ne fait plus qu'1 seul transfert réseau à la fin (on divise donc par 8 le temps total passé sur le réseau pour la même quantité d'images). Mais il faut que S > 1, c'est à dire que les 2 GPU sont plus rapides que 1 GPU. 

### Question 6 

Le DDP sur 2 nœuds devient rentable dès que l'accélération dépasse 1, c'est-à-dire lorsque le temps d'un pas sur 2 GPU est inférieur à deux fois le temps d'un pas sur 1 GPU. Ainsi  il faut que le temps de calcul par pas d'optimiseur ($k\,t_1$) dépasse le coût de communication réseau non masqué ($t_c - t_{\text{rec}}$), que le calcul domine le transfert réseau. </br>
Pour cela on peut compresser les gradients, afin de réduire le volume de données à transférer. Cependant le risque est de perdre en précision numérique sur les gradients, de plus on risque d'arrondir des petits gradients. On peut aussi accumuler les gradients, afin de réduire la fréquence de communication. Cependant cela augmente la taille du batch ce qui réduit le nombre de mises à jour par époque et peut ralentir la convergence

### Question 7 

Pour un entrainement avec AdamW, on ajuste le taux d'apprentissage à l'aide de cette formule $$\eta = \eta_0 \cdot \sqrt{\frac{B_{\text{eff}}}{B_0}}$$
Pour un entrainement avec SGD, on ajuste avec cette formule 
$$\eta = \eta_0 \cdot \frac{B_{\text{eff}}}{B_0}$$

### Question 8 

On part de la même graine pour garantir que les poids initiaux soient identiques partout afin que les copies du modèle restent synchronisées tout au long de l'entraînement puisqu'on n'échange que les gradients moyens, pas les poids. Mais il faut des données différentes après pour ne pas avoir des gradients locaux identiques.</br>
Sans appeler sampler.set_epoch(epoch), epoch reste constant (0) et le sampler produit exactement le même mélange et la même répartition d'exemples entre rangs à chaque époque. </br>
Dans make_ddp_step, on accumule accum micro-batchs avant un pas d'optimiseur (opt.step()), en divisant la perte par accum afin d'obtenir la moyenne des gradients. sans with model.no_sync(), on aurait la synchronisation à chaque loss.backward ce qui annulerait le gain de temps réseau de l'accumulation.

