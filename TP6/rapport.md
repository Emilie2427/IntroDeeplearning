# CI6 : Accélérer un ResNet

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

## Exercice 3
