# Fiche des modèles de super-résolution

**Usage prévu.** Comparaison académique de méthodes RGB à ×2 et ×4 sur dégradation bicubique, démonstration interactive sur petites images et inspection qualitative avec référence HR.

**Méthodes.** Interpolation bicubique, CNN résiduel en basse résolution avec PixelShuffle, générateur résiduel GAN et diffusion conditionnelle sur le résidu avec U-Net compact et DDIM. Un checkpoint par échelle et méthode apprise.

**Données et validation.** DIV2K HR pour l’apprentissage et la validation. Set5 et Set14 pour l’évaluation finale. Les dégradations de test sont construites à partir de la référence HR avec le même noyau de réduction que l’entraînement.

**Reproductibilité.** Versions épinglées, configuration YAML, graine 42 et traçabilité de l’époque et de l’empreinte du checkpoint dans `protocole.json`. L’entraînement CUDA utilise l’AMP et l’accumulation.

**Résultats.** Sur les 19 images de test aux deux facteurs, le bicubique obtient les scores PSNR et SSIM les plus élevés, et le GAN le LPIPS le plus faible. La diffusion reste peu fidèle après 50 pas DDIM. Les pics de mémoire allouée sur RTX 2070 atteignent 178,8 Mio à l’entraînement et 452,5 Mio à l’inférence. [Mesures et conditions](../results/verified/README.md).

**Limites.** Les dégradations de caméra, le flou de mouvement et la compression forte sont hors du protocole. La diffusion dépend de la graine. Le GAN peut créer des détails plausibles sans support dans la HR. Destiné à un usage pédagogique sur des images autorisées.
