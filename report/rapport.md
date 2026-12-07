---
title: "Super-résolution à faible coût"
subtitle: "Comparaison de quatre méthodes à ×2 et ×4"
author: "EMSI · 5e année Data & IA"
lang: fr
papersize: a4
fontsize: 11pt
margin:
  x: 19mm
  y: 18mm
linestretch: 0.96
---

# 1. Problème et état de l’art

La super-résolution estime une image haute résolution (HR) à partir d’une observation basse résolution (LR). La réduction peut masquer la largeur d’un trait, le contour d’un caractère ou la périodicité d’un tissu. Plusieurs références HR peuvent produire la même observation LR. Une sortie agréable à regarder peut donc s’écarter de la scène capturée.

Ce projet compare quatre méthodes à ×2 et ×4. Il examine la fidélité à la référence, la qualité perceptuelle, la latence, la mémoire et les écarts de structure. L’entraînement utilise des patches et des modèles compacts afin de respecter une limite de 12 Go de mémoire vidéo. L’analyse visuelle cherche à relier les différences entre métriques à des endroits précis de l’image.

## Des méthodes qui optimisent des critères différents

L’interpolation bicubique calcule chaque pixel à partir du voisinage LR avec un noyau cubique. Elle fournit un repère sans apprentissage et peut lisser les hautes fréquences ou accentuer légèrement les transitions. SRCNN apprend une transformation convolutive entre une image interpolée et la référence. EDSR exploite des blocs résiduels et des convolutions en basse résolution pour concentrer le calcul avant l’agrandissement [1, 2].

SRGAN combine une perte de contenu et un objectif adversarial pour produire des textures plus crédibles. ESRGAN approfondit ce principe en travaillant l’architecture résiduelle et la perte perceptuelle [3, 4]. Les textures générées peuvent améliorer la perception tout en déplaçant localement des détails. Cette propriété motive une mesure de fidélité doublée d’une revue sur zoom.

SR3 conditionne une diffusion sur la basse résolution et reconstruit l’image en réduisant le bruit par étapes. DDIM réduit le nombre d’appels au débruiteur avec un échantillonnage déterministe à bruit initial fixé [5, 6]. L’expérience vérifie si le temps supplémentaire de 25 ou 50 pas apporte un bénéfice mesurable par rapport à 10 pas dans ce cadre compact.

# 2. Données et construction des paires

DIV2K fournit les images haute résolution pour l’apprentissage [7]. Une graine fixée à 42 sélectionne 200 fichiers parmi les 800 images de la partition d’entraînement et 50 parmi les 100 de validation. Les identifiants sélectionnés sont conservés dans un manifeste. Le script utilise uniquement les archives HR officielles et extrait les fichiers visés. Il lit ensuite un fichier à la fois pendant l’apprentissage.

À chaque époque, le chargeur prend un patch aléatoire de 128 × 128 pixels par image. L’architecture et le chargeur acceptent aussi des patches de 192 × 192 pixels. Des symétries et des rotations d’un quart de tour sont obtenues par composition de deux retournements et d’une transposition. La réduction bicubique antialiasée de Pillow transforme un patch de 128 pixels en une entrée de 64 pixels à ×2 ou de 32 pixels à ×4. Un patch central par image de validation permet de suivre le modèle dans des conditions déterministes.

## Jeux de test tenus à l’écart

Set5 et Set14 sont réservés au test [8, 9]. Les évaluations utilisent respectivement 5 et 14 images et conservent chaque jeu comme unité de comparaison. Les références HR sont tirées de l’arborescence HR ×2 de SelfExSR. Les dimensions sont rognées à droite et en bas jusqu’au multiple du facteur d’échelle. Le calcul crée ensuite ses propres LR pour que les quatre méthodes reçoivent les mêmes pixels à chaque facteur.

| Source | Images | Fonction |
|---|---:|---|
| DIV2K entraînement | 200 | Patches aléatoires et augmentation |
| DIV2K validation | 50 | Choix du checkpoint |
| Set5 | 5 | Test sur images entières |
| Set14 | 14 | Test sur images entières |

# 3. Architectures et entraînement

**Bicubique.** Le modèle de référence utilise l’interpolation bicubique de PyTorch avec `align_corners=False`. La sortie est bornée dans l’intervalle RGB admissible. L’interpolation ne comporte aucun paramètre ajusté sur DIV2K.

**CNN.** Le réseau possède six blocs résiduels de largeur 48. Les convolutions estiment des caractéristiques en espace LR et PixelShuffle les répartit spatialement. Le réseau ajoute une prédiction résiduelle au bicubique. La perte L1 RGB mesure l’écart à la référence. Le checkpoint retenu maximise le PSNR Y sur la validation.

**GAN.** Le générateur reprend l’architecture du CNN. Un discriminateur convolutionnel juge des régions de l’image. Deux époques de préchauffage L1 précèdent la phase combinant L1, une perte L1 dans les caractéristiques d’AlexNet préentraîné, et une perte adversariale logistique. Les coefficients sont respectivement 1, 0,05 et 0,001. Les vraies cibles du discriminateur utilisent un lissage à 0,9. Le checkpoint est sélectionné au PSNR de validation parmi les époques adversariales.

**Diffusion.** Le modèle apprend le bruit ajouté au résidu entre la référence et la condition bicubique. Le U-Net utilise deux niveaux de réduction spatiale, des connexions latérales, GroupNorm et un encodage sinusoïdal du temps. Le calendrier cosinus comprend 1 000 instants d’entraînement. À l’inférence, seul le sous-ensemble DDIM demandé est parcouru, puis le résidu est ajouté à la condition. Le checkpoint minimise la MSE de prédiction du bruit sur la validation à graine fixe.

## Maîtrise du coût

Les expériences utilisent Adam et des mini-lots. Le CNN et le GAN accumulent deux lots de huit patches, et la diffusion quatre lots de quatre patches. Le calcul CUDA emploie la précision mixte et une mise à l’échelle dynamique des gradients. Les poids et les états d’optimisation sont conservés localement. L’entraînement enregistre les pertes, la métrique de validation, le temps et le pic mémoire à chaque époque. Les graines et les autres hyperparamètres sont définis dans six fichiers YAML.

# 4. Protocole et comparaison

Le PSNR et le SSIM utilisent le canal Y BT.601 après retrait de deux pixels à ×2 ou quatre à ×4 sur chaque bord. Le SSIM emploie une fenêtre gaussienne de 11 pixels lorsque les dimensions le permettent. LPIPS AlexNet compare les sorties et les références RGB pour compléter les métriques de fidélité [10].

L’inférence traite une image à la fois avec deux passages d’échauffement et trois mesures répétées en FP32. En CUDA, la synchronisation encadre la mesure chronométrée. Le pic `max_memory_allocated` inclut les tenseurs actifs du modèle et de l’inférence. Il exclut la mémoire réservée par l’allocateur, le contexte du pilote, les métriques calculées sur CPU et les traitements d’entrée/sortie. Le tableau donne des moyennes par image et le maximum de mémoire observé par groupe.

## Mesures sur RTX 2070

Le tableau réunit les 19 images de Set5 et Set14. La diffusion est présentée à 25 pas. PSNR en dB, latence en ms par image et pic de mémoire allouée en Mio. Le nombre de paramètres concerne le réseau utilisé à l’inférence.

| Jeu | × | Méthode | PSNR | SSIM | LPIPS | ms | Mio | Param. |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Set14 | 2 | Bicubique | 30,56 | 0,875 | 0,200 | 0,33 | 5,9 | 0 |
| Set14 | 2 | CNN | 30,08 | 0,866 | 0,184 | 9,98 | 83,2 | 276732 |
| Set14 | 2 | GAN | 29,80 | 0,861 | 0,157 | 12,00 | 83,2 | 276732 |
| Set14 | 2 | Diffusion | 15,92 | 0,170 | 1,251 | 379,30 | 452,5 | 248331 |
| Set14 | 4 | Bicubique | 26,22 | 0,709 | 0,443 | 0,38 | 13,2 | 0 |
| Set14 | 4 | CNN | 26,05 | 0,695 | 0,375 | 5,58 | 33,5 | 292320 |
| Set14 | 4 | GAN | 25,93 | 0,684 | 0,351 | 8,30 | 33,5 | 292320 |
| Set14 | 4 | Diffusion | 15,72 | 0,117 | 1,221 | 385,16 | 451,6 | 248331 |
| Set5 | 2 | Bicubique | 33,98 | 0,933 | 0,135 | 1,15 | 3,8 | 0 |
| Set5 | 2 | CNN | 33,05 | 0,919 | 0,120 | 5,42 | 53,1 | 276732 |
| Set5 | 2 | GAN | 32,57 | 0,913 | 0,098 | 5,56 | 53,1 | 276732 |
| Set5 | 2 | Diffusion | 16,05 | 0,173 | 1,175 | 194,79 | 289,8 | 248331 |
| Set5 | 4 | Bicubique | 28,63 | 0,814 | 0,342 | 0,14 | 12,2 | 0 |
| Set5 | 4 | CNN | 28,33 | 0,791 | 0,281 | 5,52 | 25,6 | 292320 |
| Set5 | 4 | GAN | 28,14 | 0,778 | 0,260 | 3,98 | 25,6 | 292320 |
| Set5 | 4 | Diffusion | 15,83 | 0,138 | 1,135 | 195,20 | 289,2 | 248331 |

Le bicubique maximise PSNR et SSIM dans les quatre groupes. Le GAN minimise LPIPS dans les quatre groupes. Sur Set5 ×4, il passe de 0,342 à 0,260 en LPIPS par rapport au bicubique, avec un PSNR de 28,14 dB contre 28,63 dB.

# 5. Ablation DDIM et coût d’exécution

L’ablation modifie uniquement le nombre d’appels au débruiteur. Les checkpoints, la dégradation et la graine du bruit initial sont identiques entre 10, 25 et 50 pas. Les mesures sont agrégées séparément par jeu et facteur. Une courbe relie les trois valeurs de PSNR, de SSIM et de LPIPS au temps par image, et étiquette chaque point avec le nombre de pas.

Le calcul de chaque pas mobilise le même réseau à la même résolution spatiale. La fidélité dépend de la qualité de la prédiction du bruit et des instants choisis dans le calendrier. Les trois comparaisons utilisent les mêmes références pour permettre une lecture appariée.

## Mesures de l’ablation

Sur Set14 ×4, passer de 10 à 50 pas fait monter le PSNR de **14,72 à 16,07 dB** et descend le LPIPS de **1,277 à 1,199**. La latence passe de **152 à 761 ms** par image. Les trois autres groupes présentent la même direction d’évolution pour les trois scores de qualité. À 50 pas, la diffusion reste derrière les trois autres méthodes en fidélité et en LPIPS.

![Qualité en fonction de la latence GPU. Les annotations donnent le nombre de pas DDIM.](../results/verified/qualite_temps_ddim.png){width=100%}

Le pic alloué atteint **178,8 Mio à l’entraînement** et **452,5 Mio à l’inférence**, tous deux pour la diffusion ×2. Les six historiques et les empreintes des checkpoints sont conservés avec les mesures.

# 6. Catalogue des écarts structurels

Chaque paire SR et HR exportée permet de construire une carte d’erreur RGB absolue et une carte de différence entre gradients de luminance. Une troisième carte isole les excès de gradient dans les zones où la référence a peu de contraste. Les coordonnées des candidats sont exprimées dans la grille HR. Une revue au même grossissement aide à distinguer un bord déplacé, une texture ajoutée et un détail supprimé.

Le catalogue classe les patches de 64 pixels par image et méthode. Il recherche d’abord les excès de gradient, puis les cas de LPIPS relativement faible malgré un PSNR ou un SSIM faible. Le sur-lissage est également signalé. Des seuils absolus limitent la sélection de différences minuscules. Le pipeline garde au plus deux régions par image et méthode, et évite de sélectionner deux fenêtres fortement superposées.

Les cartes et scores de patch sont calculés sur les PNG de sortie, après quantification RGB en 8 bits. Les colonnes de qualification humaine permettent de consigner une catégorie et la structure effectivement observée. Une bordure suspecte peut aussi résulter d’un léger décalage de position ou de phase, ce qui justifie la mise en regard des pixels et gradients.

## Quatre zones revues sur Set14 ×4

| Image | Méthode | Départ HR (x, y) | Écart observé |
|---|---|---:|---|
| img_003 | GAN | (288, 128) | Franges vertes et violettes dans une région grise, le long d’un montant clair. |
| img_006 | Diffusion, 25 pas | (212, 64) | Grain bleu, vert et cyan ajouté à une surface verte. |
| img_007 | Bicubique | (352, 160) | Ponctuations roses du pétale fondues en une zone diffuse. |
| img_009 | CNN | (320, 384) | Détails verticaux atténués dans la zone bordeaux. |

Chaque fenêtre mesure 64 × 64 pixels. Le cas GAN illustre un ajout local. Le cas diffusion montre un débruitage insuffisant entraînant des structures absentes de la référence. Les deux autres illustrent une perte de détail. Les quatre lignes annotées figurent dans le [catalogue des cas revus](../results/verified/cas_revus.csv).

# 7. Limites, conclusion et références

Avec 5 images sur Set5, une scène texturée ou très contrastée peut modifier sensiblement une moyenne. Les mesures proviennent d’une seule graine et d’une dégradation bicubique. Les scores par image et les grilles précisent où les moyennes masquent des écarts.

Une image reconstruite doit rester identifiable comme telle. En médecine, un contour renforcé peut modifier une lecture visuelle. Dans un contexte judiciaire, un caractère ou un trait de visage reconstruit n’établit pas une information de la scène. En restauration patrimoniale, une texture plausible peut être confondue avec une trace historique. Conserver l’original, documenter les paramètres et l’origine, et faire contrôler toute interprétation par un spécialiste.

Sur cette exécution, le bicubique favorise la fidélité et minimise la latence, tandis que le GAN obtient la meilleure proximité perceptuelle mesurée. La diffusion reste peu fidèle malgré le gain apporté par les pas supplémentaires. Le catalogue situe visuellement les écarts que les moyennes résument.

## Références

1. Dong et al. [*Image Super-Resolution Using Deep Convolutional Networks*](https://arxiv.org/abs/1501.00092).
2. Lim et al. [*Enhanced Deep Residual Networks for Single Image Super-Resolution*](https://arxiv.org/abs/1707.02921).
3. Ledig et al. [*Photo-Realistic Single Image Super-Resolution Using a GAN*](https://arxiv.org/abs/1609.04802).
4. Wang et al. [*ESRGAN: Enhanced Super-Resolution Generative Adversarial Networks*](https://arxiv.org/abs/1809.00219).
5. Saharia et al. [*Image Super-Resolution via Iterative Refinement*](https://arxiv.org/abs/2104.07636).
6. Song, Meng et Ermon. [*Denoising Diffusion Implicit Models*](https://arxiv.org/abs/2010.02502).
7. Agustsson et Timofte. [*DIV2K, NTIRE 2017*](https://data.vision.ee.ethz.ch/cvl/DIV2K/).
8. Bevilacqua et al. [*Low-Complexity Single-Image Super-Resolution*, BMVC 2012](https://www.bmva-archive.org.uk/bmvc/2012/BMVC/paper135/index.html).
9. Zeyde, Elad et Protter. [*On Single Image Scale-Up Using Sparse-Representations*](https://elad.cs.technion.ac.il/wp-content/uploads/2018/02/ImageScaleUp_LNCS.pdf).
10. Zhang et al. [*The Unreasonable Effectiveness of Deep Features as a Perceptual Metric*](https://arxiv.org/abs/1801.03924).
