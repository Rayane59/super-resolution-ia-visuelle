# Démonstration Gradio

Lancer `python -m demo.app` depuis la racine. Dans Colab, utiliser `python -m demo.app --share` ou le notebook 08 et ouvrir l’URL `gradio.live` affichée. Le lien donne accès aux personnes qui le possèdent. Utiliser des images dont la diffusion est autorisée.

Le bicubique fonctionne dès l’installation. Pour les méthodes apprises, placer le checkpoint de chaque entraînement sous `checkpoints/<méthode>_x<facteur>/best.pt` ou fournir `--weight-urls chemin.json`. Voici le format avec une URL illustrative. La clé `sha256` peut être renseignée avec l’empreinte du fichier distribué.

```json
{"cnn_x2": {"url": "https://exemple.org/cnn-x2-best.pt"}}
```

Le lien est configuré côté serveur. Le premier usage télécharge le poids et vérifie sa compatibilité avec la méthode et le facteur. Le temps affiché couvre le calcul SR et la synchronisation GPU, à l’exclusion du chargement des poids et de l’encodage PNG.

## Capturer une courte vidéo ou un GIF

1. Ouvrir la page avec la capture d’une fenêtre ou d’un onglet déjà prête dans OBS.
2. Démarrer l’enregistrement, charger une petite image autorisée et lancer le bicubique ×2.
3. Déplacer le curseur sur une zone de texture. Choisir GAN ou diffusion ×4 si les poids sont disponibles et montrer le résultat et le temps.
4. Arrêter après 20 à 35 secondes. Rogner les temps d’attente et exporter en MP4 ou en GIF. Cacher l’URL publique si le fichier doit être partagé.
