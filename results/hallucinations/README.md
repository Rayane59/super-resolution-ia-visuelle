# Catalogue des écarts structurels

```sh
python -m src.hallucinations --source results/evaluation --out results/hallucinations
```

Les cartes représentent l’erreur RGB moyenne absolue, l’écart des vecteurs gradient Y et l’excès de gradient là où la référence HR possède peu de structure. Les calculs lisent les PNG de l’évaluation. Les métriques de patch peuvent donc différer des scores calculés sur les tenseurs avant export.

Le tri utilise les percentiles relatifs par image et méthode pour rechercher un LPIPS faible malgré un score de fidélité faible. Les excès de gradient et le sur-lissage sont aussi signalés. Les suggestions servent à la revue visuelle. Renseigner `category_reviewed` et `description` en vérifiant la HR et la SR à coordonnées identiques. Catégories possibles : texture inventée, bord dupliqué, motif répétitif, texte ou chiffres déformés, sur-lissage, écart sans ajout, ambigu. Les annotations sont reprises par chemin de figure lors d’une régénération dans le même dossier. Ouvrir un nouveau dossier de sortie quand les checkpoints changent.
