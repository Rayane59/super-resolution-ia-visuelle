# Démonstration Gradio

Lancer `python -m demo.app` depuis la racine. Dans Colab, utiliser `python -m demo.app --share` ou le notebook 08 et ouvrir l’URL `gradio.live` affichée. Le lien donne accès aux personnes qui le possèdent. Utiliser des images dont la diffusion est autorisée.

Le bicubique fonctionne dès l’installation. Pour les méthodes apprises, placer le checkpoint de chaque entraînement sous `checkpoints/<méthode>_x<facteur>/best.pt` ou fournir `--weight-urls chemin.json`. Voici le format avec une URL illustrative. La clé `sha256` peut être renseignée avec l’empreinte du fichier distribué.

```json
{"cnn_x2": {"url": "https://exemple.org/cnn-x2-best.pt"}}
```

Le lien est configuré côté serveur. Le premier usage télécharge le poids et vérifie sa compatibilité avec la méthode et le facteur. Le temps affiché couvre le calcul SR et la synchronisation GPU, à l’exclusion du chargement des poids et de l’encodage PNG.

## Appliquer un modèle

1. Déposez votre petite image à gauche ou cliquez sur **Charger le papillon**. Si vous avez seulement la photographie HD, déposez-la à droite pour créer automatiquement une petite image.
2. Sélectionnez le facteur ×2 ou ×4 et cliquez sur **Appliquer**. L’image reconstruite apparaît à côté du curseur **Avant / après**. Le titre indique le modèle utilisé, les dimensions et le temps d’une inférence.
3. Cliquez sur **CNN résiduel**, **GAN**, **Diffusion** ou **Bicubique** pour actualiser automatiquement le résultat avec la même entrée. Si vous modifiez le facteur ou le nombre de pas, cliquez de nouveau sur **Appliquer**.
4. Déplacez le curseur pour examiner les contours. Le côté gauche affiche les pixels d’entrée agrandis au plus proche voisin. Le côté droit présente la reconstruction. Vous pouvez télécharger le PNG du résultat ou l’afficher en plein écran.

Les pages 2 et 3 du [guide illustré](../report/dossier/Guide_debutant.pdf) montrent les [réglages](../report/dossier/captures/01_sources.jpg) et le [curseur avant/après](../report/dossier/captures/02_gan.jpg). L’API `/agrandir` accepte l’image, le modèle, le facteur et les pas DDIM. Le cinquième argument, facultatif, permet de fournir un original seul.

## Comparer les quatre méthodes

1. Cliquez sur **Charger le papillon** si Set5 est installé. Le bouton remplit les deux images à partir du même original. Vous pouvez aussi déposer une image personnelle de 256 pixels de côté maximum dans la zone de gauche.
2. Choisissez ×2 ou ×4 et le nombre de pas DDIM. Seule la diffusion utilise ce dernier réglage. Le modèle sélectionné dans le panneau sert à l’aperçu individuel.
3. Cliquez sur **Comparer les 4 méthodes**. Chaque image possède des commandes de plein écran et de téléchargement. Le tableau sous les images met en gras la meilleure valeur de chaque colonne. La flèche indique si une valeur haute ou basse est préférable.

### Comment obtenir les scores du rapport

Pour une mesure de fidélité, déposez la même scène dans « Original HD ». Vérifiez le cadrage et l’alignement. Une entrée de 64 × 64 à ×4 exige une référence de 256 × 256. Les dimensions sont contrôlées, mais l’application ne peut pas vérifier que les deux photographies représentent la même scène.

Vous pouvez aussi laisser l’entrée vide et fournir uniquement l’original. Ses dimensions doivent être divisibles par le facteur et ne pas dépasser 512 px à ×2 ou 1 024 px à ×4. Le programme fabrique alors l’entrée par réduction bicubique. Avec Set5 installé, il reconnaît aussi les pixels exacts du papillon réduit pour le facteur choisi.

Le PSNR Y et le SSIM Y augmentent avec la fidélité en luminance. Une distance LPIPS plus basse indique une meilleure proximité selon AlexNet. Les scores sont calculés avant l’encodage PNG avec le même traitement que dans le rapport. Si les poids AlexNet manquent dans le cache Torch ou dans `checkpoints/torch/hub/checkpoints`, les autres mesures restent disponibles.

Sans original, le tableau donne le temps et l’écart LR. Ce dernier est la moyenne des différences absolues entre les couleurs de l’entrée et celles du PNG reconstruit puis réduit à la taille initiale (échelle 0–255). Un faible écart ne prouve pas que les détails sont exacts.

Les quatre méthodes traitent la même entrée successivement pour limiter la mémoire. Sur GPU, le temps est la moyenne de trois inférences synchronisées après deux échauffements. Sur CPU, un passage suit un échauffement. Le chargement, le calcul des scores et l’affichage sont exclus. Les temps changent selon la charge de la machine. L’API Gradio `/comparer` renvoie les quatre images dans l’ordre bicubique, CNN, GAN, diffusion et le tableau HTML.

## Capturer une courte vidéo ou un GIF

1. Ouvrir la page avec la capture d’une fenêtre ou d’un onglet déjà prête dans OBS.
2. Démarrer l’enregistrement, charger une petite image autorisée et lancer le bicubique ×2.
3. Déplacer le curseur sur une zone de texture. Choisir GAN ou diffusion ×4 si les poids sont disponibles et montrer le résultat et le temps.
4. Arrêter après 20 à 35 secondes. Rogner les temps d’attente et exporter en MP4 ou en GIF. Cacher l’URL publique si le fichier doit être partagé.
