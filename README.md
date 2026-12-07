**Groupe : Aifoute · Benatar · Amedeo · Ferrer — Ing5App**

# Projet Deep Learning ING5 : émotions dans les conversations (MELD)

Reproduction et dépassement, **en texte seul**, de l'article **UniMER** (EMNLP 2026) sur le corpus **MELD** (dialogues de *Friends*, 7 émotions), avec des LLM affinés par **LoRA** :
- sur les GPU gratuits de Kaggle (2 × T4, QLoRA 4 bits) ;
- puis pendant une heure sur un GPU **H200** loué sur vast.ai (bf16).

📄 **Rapport complet : [`docs/RAPPORT.md`](docs/RAPPORT.md)**   ·   🖥️ **Présentation : [`docs/PRESENTATION.md`](docs/PRESENTATION.md)**

## Résultat principal

> ### 72,7 de F1 pondéré en validation · 70,0 sur le test officiel
> Qwen3.8-27B affiné par LoRA, **texte seul**, 58 min sur un GPU H200.

| Système | wF1 **validation** (dev, 1 109) | Accuracy test | wF1 test | mF1 test |
|---|---|---|---|---|
| Gemma-3-12B, QLoRA, Kaggle 2×T4 | 62,0 | 57,5 | 60,3 | 45,0 |
| K2-Horizon-7B, protocole de l'article | 65,1 | 65,9 | 66,9 | 52,7 |
| K2-Horizon-7B, recette corrigée | 67,9 | 67,2 | 67,0 | 52,6 |
| **Qwen3.8-27B, bf16, H200 (58 min)** | **72,7** | **70,6** | **70,0** | **56,1** |
| Article, texte seul | non publié | 69,9 | 69,3 | 54,6 |
| Article, texte + vidéo | non publié | 71,1 | 70,7 | 58,7 |

La validation (dev) a servi à choisir le meilleur checkpoint de chaque run. L'article ne publie que des scores de test : **la comparaison avec lui se fait sur le test**. Sur ce test, notre meilleur modèle en texte seul dépasse l'ablation texte seul de l'article sur les trois métriques. Il est à 0,7 point de wF1 de son système multimodal (IC à 95 % : [68,3 ; 71,9]).

![Comparaison des systèmes](docs/figures/fig1_comparaison_systemes.png)

![Méthode](docs/figures/fig9_schema_methode.png)

| | |
|---|---|
| ![Courbes dev](docs/figures/fig2_courbes_dev.png) | ![F1 par classe](docs/figures/fig4_f1_par_classe.png) |
| ![Confusion](docs/figures/fig3_confusion_test.png) | ![t-SNE](docs/figures/fig5_tsne_representations.png) |

## Contenu du dépôt

```
docs/
  RAPPORT.md            rapport complet (méthode, expériences, analyse, limites)
  PRESENTATION.md       lien et plan de la présentation
  figures/              10 figures (PNG)
notebooks/
  01_Gemma3-12B_QLoRA_Kaggle-2xT4_execute.ipynb        1er run (Gemma-3-12B, Kaggle)
  02_K2-Horizon-7B_protocole-article(.ipynb|_execute)  protocole de l'article, K2-Horizon-7B
  03_K2-Horizon-7B_v2_ensemble(.ipynb|_execute)        3 runs diversifiés + ensemble
src/
  k2_train.py           script d'entraînement (QLoRA 4 bits sur T4 / bf16 sur A100-H100-H200,
                        --preset paper = protocole de l'article)
  h100/                 sprint H100/H200 : run_h100.sh (tout-en-un), ensemble.py, audio_feats.py,
                        analyze_gpu.py, boot.sh, README_H100.md
  figures/make_figures.py   régénère docs/figures/
results/
  v2_kaggle/            runs A, B (effondrés), C + ensemble v2 : métriques et prédictions dev/test
  h200_qwen38/          run final Qwen3.8-27B : métriques, prédictions, journaux, ensemble,
                        analyse GPU (représentations PCA, importance des mots)
```

## Reproduire

**Kaggle (2 × T4)** : importer un notebook de `notebooks/`, choisir l'accélérateur « GPU T4 × 2 », activer Internet, puis *Save & Run All*.

**GPU de 80 à 141 Go (H100 / H200)**, par exemple sur vast.ai, avec le template PyTorch et ~100 Go de disque :
```bash
export HF_TOKEN=hf_...          # conseillé : téléchargements bien plus rapides
cd src/h100 && bash run_h100.sh # Qwen3.8-27B, planning ajusté au temps, ensemble, archive
```

**Figures** : `pip install -r requirements.txt`, puis `python src/figures/make_figures.py`.

L'adaptateur LoRA final (1,74 Go) n'est pas versionné, car il dépasse la limite de 100 Mo de GitHub. Sa configuration est dans `results/h200_qwen38/adapter_config.json`.

## Données et article

- MELD : <https://github.com/declare-lab/MELD> (téléchargé automatiquement par les scripts).
- UniMER, EMNLP 2026 : l'article n'est pas redistribué ici.
