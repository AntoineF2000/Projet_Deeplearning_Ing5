# Présentation

**Diaporama complet en ligne : <https://claude.ai/artifact/L4ESYq7JX5XUAnT5ebEaLa>**

**Version courte, 3 diapositives (contexte, problématique, résultat : 72,7 en validation, 70,0 sur le test) : <https://claude.ai/artifact/EkJBk5ZRavdAFZujPqppCs>**

**Fichiers PowerPoint** (exports, dans [`presentations/`](presentations/)) :
- [`Presentation_complete_19_slides.pptx`](presentations/Presentation_complete_19_slides.pptx)
- [`Presentation_3_slides.pptx`](presentations/Presentation_3_slides.pptx) et [`Presentation_3_slides_v2.pptx`](presentations/Presentation_3_slides_v2.pptx)

Il contient les notes de l'orateur. On peut l'exporter en PowerPoint ou en PDF depuis *Partager › Exporter*. Les figures sont celles de [`docs/figures/`](figures/).

| # | Diapositive | Contenu |
|---|---|---|
| 1 | Titre | Reconnaître les émotions dans les conversations ; 72,7 wF1 en validation (70,0 sur le test), +0,7 sur l'article (test), 58 min de H200 |
| 2 | La tâche | Extrait de dialogue MELD, 7 émotions, rôle du contexte, wF1 et mF1 |
| 3 | Les données | Découpage train / dev / test, déséquilibre des classes, bruit d'annotation |
| 4 | La référence | UniMER : 70,7 (texte + vidéo), 69,3 (texte seul), 65,6 (sans LoRA) ; notre objectif |
| 5 | Méthode | Schéma : LLM gelé + LoRA + pooling ciblé + tête ; perte adaptée |
| 6 | Matériel | Kaggle 2 × T4 (QLoRA 4 bits) contre H200 loué (bf16, planning ajusté au temps) |
| 7 | Parcours | Les 5 étapes, de 60,3 à 70,0 de wF1 |
| 8 | Leçon d'ingénierie | Les runs effondrés par un « attention sink » (BOS) et la correction |
| 9 | Résultat final | 72,7 wF1 en validation · test : 70,0 wF1, 70,6 accuracy, 56,1 mF1, IC à 95 % [68,3 ; 71,9] |
| 10 | Comparaison | Figure 1 : toutes nos étapes face à l'article |
| 11 | Apprentissage | Figure 2 : meilleur point à 2 époques, début de sur-apprentissage ensuite |
| 12 | Erreurs | Figure 3 : émotions lues comme « neutre » |
| 13 | Par émotion | Figure 4 : toutes les émotions progressent, surtout les rares |
| 14 | Représentations | Figure 5 : carte t-SNE et répartition des erreurs |
| 15 | Interprétabilité | Figure 8 : importance des mots (gradient × entrée) |
| 16 | Fiabilité | Figures 6 et 7 : position dans le dialogue et calibration |
| 17 | Ingénierie | Incidents du GPU loué et leurs corrections |
| 18 | Recul | Limites et pistes (audio, vidéo, graines, prototypes corrigés) |
| 19 | Conclusion | Reproduire, corriger, changer d'échelle ; lien vers ce dépôt |
