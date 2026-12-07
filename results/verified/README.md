# Exécutions vérifiées

Le comparatif CUDA et son ablation sont obtenus avec `python -m src.benchmark --device cuda`. Le fichier `protocole.json` indique le matériel, la précision logicielle, la graine, l’époque retenue et l’empreinte SHA-256 de chacun des six checkpoints. `par_image.csv` retrace chaque mesure avant agrégation. Les fichiers `train_*.csv` conservent les historiques, et `entrainement.csv` donne les pics de VRAM par expérience.

Les fichiers préfixés `cpu_bicubic_` proviennent de l’évaluation bicubique CPU sur les jeux réels, aux deux facteurs. Le temps CPU et le temps CUDA décrivent deux environnements distincts.

Le [catalogue complet](../hallucinations/catalogue.csv) contient 304 patches candidats, dont quatre revus. Pour afficher leurs figures, régénérer les images avec le benchmark, puis exécuter `python -m src.hallucinations`. Les coordonnées de `cas_revus.csv` sont exprimées en pixels dans l’image HR. Les chemins des figures sont relatifs à `results/hallucinations`.
