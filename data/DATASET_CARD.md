# DIV2K, Set5 et Set14

| Source | Répartition utilisée | Conditions |
|---|---|---|
| [DIV2K HR](https://data.vision.ee.ethz.ch/cvl/DIV2K/) | 200 par défaut, jusqu’à 400 parmi les 800 images officielles d’entraînement, et 50 parmi les 100 de validation | Recherche académique uniquement selon le distributeur |
| [Set5 / SelfExSR](https://github.com/jbhuang0604/SelfExSR/tree/master/data/Set5) | 5 images HR, test uniquement | Droits des images à vérifier avant redistribution |
| [Set14 / SelfExSR](https://github.com/jbhuang0604/SelfExSR/tree/master/data/Set14) | 14 images HR, test uniquement | Droits des images à vérifier avant redistribution |

`python data/download_data.py` prépare les trois jeux. Les archives HR d’ETH occupent environ 4 Go à transférer. Le script extrait uniquement les fichiers sélectionnés, supprime les archives après extraction par défaut et enregistre les noms et la graine sous `data/raw/div2k_split.json`. Chaque image est ouverte à la demande. Le split effectif est celui du manifeste, même si le disque contient d’anciennes sélections.

L’entraînement applique aléatoirement des symétries et des rotations aux patches HR de 128 ou 192 pixels. La réduction utilise le bicubique antialiasé de Pillow. En validation, un patch central par image permet un suivi déterministe. En test, le rognage à droite et en bas rend les dimensions divisibles par le facteur. Les tests HR proviennent de l’arborescence ×2 du miroir et les LR sont recréées pour chaque facteur.

Les bancs de test sont petits et la dégradation est synthétique. La méthode de réduction peut différer de celle employée par des benchmarks MATLAB publiés.
