# Super-résolution à faible coût

Projet d’IA générative visuelle, EMSI 5e année Data & IA. Le dépôt compare le bicubique, un CNN résiduel, un GAN et une diffusion conditionnelle aux facteurs ×2 et ×4. Il mesure la fidélité, la qualité perceptuelle, la latence et la mémoire, puis extrait des zones où une sortie invente ou efface des structures.

## Dossier de soutenance

- Rapport académique de 8 pages en [PDF](report/dossier/Rapport.pdf) et [Word](report/dossier/Rapport.docx).
- Guide débutant illustré de 9 pages en [PDF](report/dossier/Guide_debutant.pdf) et [Word](report/dossier/Guide_debutant.docx).
- [Plan de soutenance de 10 minutes](report/soutenance_plan.md) et [captures de l’application](report/dossier/captures/).
- [Image de démonstration de 64 × 64 pixels](report/dossier/Papillon_64.png) issue de Set5. Dans Gradio, choisissez ×4 pour obtenir une sortie de 256 × 256 pixels.

Pour tester l’application, lancez `python -m demo.app` et ouvrez [Gradio en local](http://127.0.0.1:7860/). Avec Set5 installé, cliquez sur **Charger le papillon**, choisissez ×4 puis **Appliquer**. Sélectionnez **GAN** pour actualiser l’aperçu. Utilisez ensuite **Comparer les 4 méthodes** pour afficher ensemble les images, les scores et les temps. Le [guide de la comparaison](demo/README.md#comparer-les-quatre-méthodes) explique aussi le fonctionnement sans image de référence.

## Installation

Depuis un clone du dépôt, utiliser Python 3.11 ou 3.12 dans un environnement virtuel. Pour NVIDIA, installer la paire de roues CUDA 12.6 avant les autres dépendances.

```sh
python -m venv .venv
# Windows PowerShell : .\.venv\Scripts\Activate.ps1
# Linux : source .venv/bin/activate
python -m pip install torch==2.12.0 torchvision==0.27.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -m pytest -q
```

Sur une machine CPU, remplacer l’index `cu126` par `cpu`. Les tests de fumée entraînent et rechargent les modèles sur quelques images synthétiques. L’exécution complète utilise les jeux réels.

## Lancer les expériences

Prévoir environ 4 Go de transfert DIV2K. Les six commandes apprennent chacune un modèle avec AMP et accumulation des gradients sur GPU. Le dossier `checkpoints` contient `best.pt`, `last.pt` et `history.csv` par expérience. Ajouter `--resume` pour reprendre la même configuration.

```sh
python data/download_data.py
python -m src.evaluate --scale 2
python -m src.evaluate --scale 4
python -m src.train --config configs/cnn_x2.yaml --device cuda
python -m src.train --config configs/cnn_x4.yaml --device cuda
python -m src.train --config configs/gan_x2.yaml --device cuda
python -m src.train --config configs/gan_x4.yaml --device cuda
python -m src.train --config configs/diffusion_x2.yaml --device cuda
python -m src.train --config configs/diffusion_x4.yaml --device cuda
python -m src.benchmark --device cuda
python -m src.hallucinations
python -m demo.app
```

Avec GNU Make, les cibles `data baseline cnn gan diffusion benchmark catalogue` offrent les mêmes points d’entrée. Lancer les étapes dans cet ordre, sans exécution parallèle. Le premier calcul de LPIPS ou de perte perceptuelle télécharge AlexNet via torchvision. Définir `TORCH_HOME` sur un dossier persistant pour en conserver le cache.

### Colab et Kaggle

Activer un runtime GPU et l’accès Internet. Ouvrir le notebook [01](notebooks/01_donnees.ipynb), renseigner l’URL GitHub du dépôt dans sa cellule de préparation, puis décommenter `installer(gpu=True)` lors de la première exécution. Exécuter les notebooks [02](notebooks/02_baseline_bicubique.ipynb) à [08](notebooks/08_demo.ipynb) dans l’ordre, dans le même dossier cloné. Entre deux sessions, sauvegarder `data/raw` et `checkpoints` sur un volume persistant, puis les restaurer avant la reprise. Pour la démonstration Colab, le notebook 08 affiche le lien public temporaire.

## Résultats principaux

Les six entraînements et l’évaluation complète ont été exécutés sur **NVIDIA GeForce RTX 2070 (8 Go)**. Le pic de VRAM allouée mesuré par PyTorch est de **178,8 Mio à l’entraînement** et **452,5 Mio à l’inférence**. Les 19 images ont été évaluées à ×2 et ×4.

Le bicubique obtient les meilleurs PSNR et SSIM dans les quatre groupes. Le GAN obtient le plus faible LPIPS. Sur Set5 ×4, il donne **0,260** en LPIPS et **28,14 dB** en PSNR Y, le bicubique **0,342** et **28,63 dB**. Sur Set14 ×4, passer de 10 à 50 pas DDIM fait passer le PSNR Y de **14,72 à 16,07 dB** et le temps de **152 à 761 ms** par image. La diffusion reste derrière les trois autres méthodes en qualité sur cette exécution.

- [Comparatif CUDA](results/verified/comparatif.md) et [mesures par image](results/verified/par_image.csv)
- [Courbe DDIM](results/verified/qualite_temps_ddim.png) et [ablation](results/verified/ablation_ddim.md)
- [Cas visuels revus](results/verified/cas_revus.csv)
- [Pics par entraînement](results/verified/entrainement.csv) et [protocole](results/verified/protocole.json)

Les commandes régénèrent dans `results/evaluation` les CSV par image, les tableaux comparatifs, la courbe DDIM, les grilles avec zoom et le protocole. `results/hallucinations` reçoit les cartes et les patches accompagnés des scores et annotations. Le pic d’entraînement provient des historiques CUDA.

- [Fiche des données](data/DATASET_CARD.md)
- [Démo et enregistrement](demo/README.md)
- [Rapport Markdown](report/rapport.md) et [PDF](report/rapport.pdf)
- [Plan de soutenance](report/soutenance_plan.md)
- [Fiche modèle](docs/MODEL_CARD.md), [éthique](docs/ETHICS.md) et [licences](docs/LICENSES.md)
- [Contribuer](CONTRIBUTING.md) et [plan d’issues](docs/ISSUES_PLAN.md)

Pour régénérer le PDF, installer `python -m pip install -r report/requirements-pdf.txt` puis lancer `python report/build_pdf.py`.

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
- [x] 10. Notebooks, rapport, plan de soutenance et documentation.
