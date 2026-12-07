# Faux détails et usage responsable

La super-résolution reconstruit une image plausible à partir d’une observation incomplète. Des bordures, textures ou caractères peuvent être ajoutés, déplacés ou supprimés. Un LPIPS faible décrit une proximité perceptuelle et doit être lu avec les métriques de fidélité et les zooms alignés.

| Contexte | Exemple de conséquence | Pratique recommandée |
|---|---|---|
| Médical | Une texture ou un contour peut ressembler à une anomalie ou en masquer une | Préserver l’acquisition et réserver toute interprétation aux spécialistes et outils validés pour la modalité |
| Judiciaire | Une plaque ou un visage devient plausible mais diffère de la scène | Conserver l’original et la provenance, annoter toute image transformée et écarter les détails générés des éléments de preuve |
| Patrimonial | Un motif plausible peut être pris pour une information historique | Distinguer l’hypothèse visuelle de la source et faire valider l’interprétation par un spécialiste |

Les scores de patch guident la revue humaine. Pour une démonstration publique, choisir des images autorisées sans données sensibles, et conserver la référence lorsqu’elle existe.
