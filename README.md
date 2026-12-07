# Super-résolution à faible coût

Projet d’IA générative visuelle, EMSI 5e année Data & IA. Comparaison à ×2 et ×4 du bicubique, d’un CNN, d’un GAN et d’une diffusion légère. L’évaluation couvre la fidélité, la qualité perceptuelle, le coût et les faux détails.

## Installation

Python 3.11 ou 3.12. Installer la variante PyTorch adaptée à la machine avant les autres dépendances.

```sh
python -m pip install -r requirements.txt
```

## État d’avancement

- [x] 1. Structure, dépendances épinglées et organisation Git.
- [x] 2. Téléchargement et paires LR/HR à la volée.
- [x] 3. Baseline et mesures par image.
- [x] 4. CNN résiduel, entraînement, sauvegarde et reprise.
- [x] 5. GAN avec préchauffage L1 et pertes perceptuelle et adversariale.
- [x] 6. Diffusion conditionnelle et échantillonnage DDIM réglable.
- [x] 7. Tableaux comparatifs, grilles avec zoom et ablation DDIM.
- [x] 8. Cartes d’erreur, sélection et catalogue de faux détails.
- [x] 9. Démo Gradio, téléchargement de poids et guide d’enregistrement.
