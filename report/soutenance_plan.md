# Plan de soutenance — 10 minutes

| Diapositive | Repères | Point à expliquer |
|---|---|---|
| 1. Ouverture | 0:00 – 0:25 | Présenter le projet et les deux facteurs d’agrandissement. |
| 2. Introduction | 0:25 – 1:05 | Montrer une nervure du papillon et ce qui disparaît à la réduction. |
| 3. Problématique | 1:05 – 1:45 | Relier fidélité, qualité perceptuelle et temps de calcul sur une carte de 8 Go. |
| 4. Technologies | 1:45 – 2:25 | Suivre une image depuis sa préparation jusqu’à l’interface Gradio en passant par PyTorch. |
| 5. Données | 2:25 – 3:10 | Expliquer la séparation entre DIV2K pour l’apprentissage et la validation, puis Set5 et Set14 pour le test. |
| 6. Méthodes | 3:10 – 4:10 | Expliquer le rôle de l’interpolation, du résidu, du discriminateur et du débruitage. |
| 7. Protocole | 4:10 – 5:00 | Définir PSNR, SSIM, LPIPS et le chronométrage après échauffement. |
| 8. Résultats | 5:00 – 6:00 | Montrer pourquoi le bicubique et le GAN se distinguent sur des critères différents. |
| 9. Pas DDIM | 6:00 – 6:45 | Mettre le gain de 10 à 50 pas en regard du temps requis. |
| 10. Erreurs locales | 6:45 – 7:35 | Montrer le grain de la diffusion et préciser la portée des quatre cas examinés. |
| 11. [Réglages](dossier/captures/01_sources.jpg) | 7:35 – 8:00 | Charger le papillon, garder ×4 et 25 pas DDIM, appliquer le bicubique. |
| 12. [Aperçu](dossier/captures/02_gan.jpg) | 8:00 – 8:25 | Sélectionner le GAN et déplacer le curseur sur le trait noir de l’aile. |
| 13. [Comparatif](dossier/captures/03_comparaison.jpg) | 8:25 – 9:00 | Cliquer sur « Comparer les 4 méthodes ». Sur ce papillon à ×4, relever les 22,32 dB du bicubique et le LPIPS de 0,2792 du GAN. |
| 14. Conclusion | 9:00 – 10:00 | Recommander une méthode selon l’objectif, rappeler les limites et annoncer les essais sur des photos réelles. |

## Préparer la démonstration

Avant de présenter, démarrer le serveur et vérifier le chargement du papillon, des modèles et de LPIPS. Répéter avec le [guide illustré](dossier/Guide_debutant.pdf), pages 2 à 5. Garder les trois captures dans le diaporama pour une démonstration sans serveur.

## Deux questions possibles du jury

**Pourquoi les deux temps du GAN diffèrent-ils ?** L’aperçu mesure une inférence. Sur GPU, le comparatif en mesure trois après deux échauffements et affiche leur moyenne. Les temps dépendent de la machine et de sa charge.

**Que peut-on mesurer sans original ?** Montrer le [tableau sans référence](dossier/captures/04_sans_reference.jpg). L’écart LR mesure la cohérence de la sortie réduite avec l’entrée. Il ne permet pas de valider les détails fins. Cet exemple à ×2 est distinct de la démonstration à ×4.
