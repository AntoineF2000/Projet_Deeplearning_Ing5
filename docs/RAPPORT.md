# Reconnaissance d'émotions dans les conversations (MELD) avec des LLM affinés par LoRA

**Projet Deep Learning, ING5 (ECE)** · **Groupe : Aifoute · Benatar · Amedeo · Ferrer — Ing5App** · décembre 2026

Reproduction et dépassement, en texte seul, de **UniMER** (*Multilingual Multimodal Emotion Recognition with Prototype-Guided Attention Pooling*, EMNLP 2026) sur le corpus **MELD**, avec un budget de calcul d'étudiant : GPU gratuits de Kaggle (2 × T4), puis une heure de GPU H200 louée sur vast.ai.

---

## Résumé

L'article UniMER affine Gemma-3-12B (LoRA) pour reconnaître l'émotion d'un énoncé dans un dialogue. Sur MELD (test), il atteint 71,1 % d'accuracy et **70,7 de F1 pondéré (wF1)** avec le texte **et** des descriptions des vidéos, et **69,3 wF1 en texte seul** (son ablation).

Nous avons d'abord reproduit son protocole sur 2 × T4 (Kaggle) avec deux modèles de base : Gemma-3-12B, puis K2-Horizon-7B. La quantification 4 bits était imposée par la mémoire. Nous avons ensuite corrigé la recette (pooling de l'énoncé cible, poids de classes adoucis, taux d'apprentissage plus élevés), construit des ensembles, puis entraîné **Qwen3.8-27B** en bf16 sur un H200 pendant une heure.

> **Résultat principal : 72,7 de F1 pondéré en validation et 70,0 sur le test officiel**, en texte seul, avec Qwen3.8-27B affiné par LoRA (58 min sur un H200).

| Système | wF1 **validation** (dev) | Accuracy test | wF1 test | mF1 test |
|---|---|---|---|---|
| Gemma-3-12B, QLoRA, Kaggle | 62,0 | 57,5 | 60,3 | 45,0 |
| K2-Horizon-7B, protocole de l'article | 65,1 | 65,9 | 66,9 | 52,7 |
| K2-Horizon-7B, recette corrigée (run C) | 67,9 | 67,2 | 67,0 | 52,6 |
| **Qwen3.8-27B, bf16, H200 (notre meilleur)** | **72,7** | **70,6** | **70,0** | **56,1** |
| Article : texte seul (ablation) | non publié | 69,9 | 69,3 | 54,6 |
| Article : texte + vidéo (graine 42) | non publié | 71,1 | 70,7 | 58,7 |

La validation (dev, 1 109 énoncés) a servi à choisir le checkpoint de chaque run, d'où un score un peu optimiste. L'article ne publie aucun score de validation, seulement des scores de test : **toute comparaison avec lui se fait donc sur le test**.

**Sur le test, notre meilleur modèle, en texte seul, dépasse le résultat texte seul de l'article sur les trois métriques.** Il est à 0,7 point de wF1 de son système complet, qui utilise aussi la vidéo. Les deux chiffres de l'article tombent dans notre intervalle de confiance à 95 % ([68,3 ; 71,9] en wF1), donc l'écart n'est pas significatif.

![Comparaison des systèmes](figures/fig1_comparaison_systemes.png)

---

## 1. Problème et données

### 1.1 La tâche

La **reconnaissance d'émotions en conversation** (ERC) consiste à attribuer une émotion à chaque énoncé d'un dialogue, en tenant compte de ce qui a été dit avant. Le même « Oh, really? » peut exprimer la surprise, la colère ou rien du tout selon le contexte.

### 1.2 MELD

MELD reprend environ 1 400 dialogues de la série *Friends*, avec le texte, l'audio et la vidéo de chaque énoncé. Nous utilisons les découpages officiels, identiques à ceux de l'article (tableau 2).

| Ensemble | Énoncés | Rôle |
|---|---|---|
| train | 9 989 | entraînement |
| dev | 1 109 | **tous** les choix : checkpoint, hyperparamètres, ensemble |
| test | 2 610 | évaluation finale, lue une seule fois par système |

Il y a sept émotions, et le corpus est très **déséquilibré**.

| Émotion | train | test |
|---|---|---|
| neutral | 4 710 | 1 256 |
| joy | 1 743 | 402 |
| surprise | 1 205 | 281 |
| anger | 1 109 | 345 |
| sadness | 683 | 208 |
| disgust | 271 | 68 |
| fear | 268 | 50 |

Deux conséquences :
- On rapporte le **F1 pondéré (wF1)**, la métrique principale de l'article, et le **F1 macro (mF1)**, qui donne autant de poids à *fear* (50 exemples de test) qu'à *neutral* (1 256).
- Les étiquettes sont **bruitées** : l'accord entre annotateurs de MELD est modéré (κ de Fleiss ≈ 0,43). Le bruit touche aussi le test, ce qui fixe un plafond. Sur 2 610 exemples, un wF1 a une incertitude d'environ ±1,8 point (IC à 95 % par bootstrap).

---

## 2. Méthode

![Schéma de la méthode](figures/fig9_schema_methode.png)

### 2.1 Principe commun (UniMER, sans la vidéo)

1. **Entrée** : le dialogue jusqu'à l'énoncé cible (jusqu'à 40 énoncés de contexte, chacun avec le nom du locuteur), puis l'énoncé cible.
2. **Modèle de base gelé** (LLM), adapté par **LoRA** (r = 64, α = 128, dropout 0,05) sur toutes les projections d'attention et du MLP de toutes les couches.
3. **Pooling** : les états cachés de la dernière couche sont résumés en un vecteur.
4. **Tête de classification** vers les 7 émotions.
5. **Perte** : entropie croisée pondérée par classe (« effective number », β = 0,9999), avec label smoothing.

### 2.2 Le protocole de l'article (tableaux 9 et 10)

| Paramètre | Article | Notre reproduction (Kaggle) |
|---|---|---|
| Modèle | Gemma-3-12B-it, bf16 | Gemma-3-12B puis **K2-Horizon-7B**, poids **4 bits NF4** |
| Entrée | `[CTX] … [UTT] … [MMS] description vidéo [SEP]` | identique **sans `[MMS]`** (pas de vidéo) |
| Pooling | prototypes de classe (projection 256, MLP K×H→256→H) | identique |
| Perte | CE pondérée + label smoothing 0,15 + λ·KL(p‖U), λ = 0,02 | identique |
| Optimisation | AdamW 5e-5, cosinus, warmup 10 %, batch 48, 1 époque (3 pour d'autres corpus) | AdamW 8 bits paginé, mêmes valeurs ; **3 époques** (le dev montait encore après 1) |
| Sélection | F1 macro dev, patience 3 | identique |

### 2.3 Adaptation au matériel

**Kaggle, 2 × T4 (16 Go chacune, pas de bfloat16)**
- **QLoRA** : poids en 4 bits NF4 avec double quantification, calculs en float16, flux résiduel en float32 (Gemma-3 déborde en float16).
- Embeddings en float16, avec retour en float32.
- **Gradient checkpointing** et **AdamW 8 bits** paginé.
- **Données parallèles sur les deux GPU** (`torchrun`), avec un all-reduce manuel des gradients par paquets.
- Batches regroupés par longueur.
- Évaluation dev régulière, et copie du meilleur état (LoRA + tête) en RAM.

**H200 (141 Go), vast.ai**
- **bf16 complet**, sans quantification.
- **Micro-batches à budget de tokens** (taille × longueur ≤ 10 000) au lieu d'une taille fixe : la mémoire reste constante et le remplissage minimal.
- **Test mémoire au démarrage** sur le micro-batch le plus lourd, avec repli automatique : gradient checkpointing, puis budget de tokens divisé par deux.
- **Planning ajusté au temps** : une sonde mesure le débit réel, puis le nombre de pas et le cosinus sont fixés pour que le LR atteigne 0 pile à l'échéance.
- **Arrêt propre à l'échéance**, vérifié à chaque pas.

### 2.4 La recette corrigée (« run C »)

Elle corrige chaque défaut observé sur les premiers runs.

| Défaut observé | Correction |
|---|---|
| Classes rares sur-prédites (*fear* : précision 0,22, rappel 0,50) ; *neutral* sous-prédit | poids de classes à la **puissance 0,5** |
| Le pooling moyen sur tout le contexte dilue l'énoncé cible | **dernier token + moyenne de l'énoncé cible**, consigne de tâche en anglais |
| La tête part de zéro avec un LR de 5e-5 : le dev monte encore à l'époque 2 | **LR tête 1e-3**, LR LoRA 1e-4 |
| Checkpoint choisi sur le mF1 alors que la cible est le wF1 | **sélection sur le wF1 dev** |

### 2.5 Ensembles et calibration

Plusieurs combinaisons de runs sont essayées : moyenne des log-probabilités, uniforme ou pondérée, avec ou sans biais par classe (*logit adjustment*). La **stratégie est choisie par validation croisée à 5 plis sur dev**, avec des plis coupés par dialogue. Les runs « effondrés » (mêmes probabilités pour tous les exemples) sont écartés automatiquement.

---

## 3. Déroulé des expériences

| # | Expérience | Matériel | Durée | Test Acc / wF1 / mF1 |
|---|---|---|---|---|
| 1 | Gemma-3-12B, QLoRA, contexte de 8 énoncés, pooling moyen, 1 époque | Kaggle 2×T4 | 86 min | 57,5 / 60,3 / 45,0 |
| 2 | K2-Horizon-7B, protocole de l'article, 1 époque | Kaggle 2×T4 | ~90 min | (dev 58,3 / 60,7 / 48,6) |
| 3 | K2-Horizon-7B, protocole de l'article, **3 époques** | Kaggle 2×T4 | 166 min | 65,9 / 66,9 / 52,7 |
| 4a | v2-A : prototypes + LR tête 1e-3 | Kaggle 2×T4 | 109 min | **effondré** (48,1 / 31,3 / 9,3) |
| 4b | v2-B : idem + 2 énoncés suivants | Kaggle 2×T4 | 127 min | **effondré** |
| 4c | **v2-C : recette corrigée** | Kaggle 2×T4 | 215 min | 67,2 / 67,0 / 52,6 |
| 4d | Ensemble v2 (C + v1), choisi sur dev | CPU | — | 68,9 / 68,4 / 53,5 |
| 5 | **Qwen3.8-27B, recette C, bf16** | **H200** | **58 min** | **70,6 / 70,0 / 56,1** |

**Étapes 1 à 3 : du protocole à la reproduction.** Le run Gemma sous-apprend : la perte passe seulement de 2,52 à 2,14 en une époque. Il sur-prédit aussi les classes rares, à cause de poids de classes trop forts. Avec K2-Horizon-7B, passer de 1 à 3 époques apporte +6 points de wF1. L'article en utilise d'ailleurs 3 pour ses autres corpus.

**Étape 4 : l'effondrement des runs A et B, une leçon d'ingénierie.** Avec un LR de tête de 1e-3, le pooling par prototypes de l'article s'est effondré en moins de 100 pas : les deux modèles prédisent *neutral* partout. L'écart-type des probabilités entre exemples tombe à 0,001, contre 0,32 pour le run C.

L'explication la plus probable tient au premier token (BOS). Dans un modèle causal, son état caché est identique pour toutes les entrées, et sa norme est énorme (« attention sink »). Le preset de l'article ne l'excluait pas du pooling : à LR élevé, l'attention des prototypes s'est fixée sur ce token, et la représentation est devenue indépendante de l'entrée. Le run C, qui exclut ce token et utilise une autre tête, n'a pas ce problème.

**Étape 5 : changement d'échelle.** La même recette C, appliquée à un modèle 4 fois plus gros, en bf16 et sans quantification, apporte +3 points de wF1 par rapport au run C.

---

## 4. Le run final : Qwen3.8-27B sur H200

| Élément | Valeur |
|---|---|
| Modèle | `Qwen/Qwen3.8-27B` (août 2026, Apache 2.0), 64 couches hybrides : 48 Gated DeltaNet (attention linéaire) et 16 couches d'attention, H = 5 120 |
| LoRA | r = 64 sur les 3 types de couches (`in_proj_qkv`, `in_proj_z`, `out_proj`, `q/k/v/o_proj`, `gate/up/down_proj`) : **435 M paramètres entraînables** (1,6 %) ; encodeur d'images exclu |
| Entraînement | bf16, gradient checkpointing, micro-batches de 10 000 tokens (~50 exemples), batch effectif 48, 141 pas par époque |
| Débit mesuré | 1 885 tokens/s, ~7 s/pas ; pic mémoire 63 Go sur 141 |
| Planning | 423 pas (3 époques), cosinus complet ; **meilleur point : pas 280 (2 époques)**, choisi sur le wF1 dev |
| Durée / coût | 58 min d'entraînement ; ~7,4 $ de crédit vast.ai au total, essais d'hôtes compris |

### 4.1 Courbes d'apprentissage

![Courbes dev](figures/fig2_courbes_dev.png)

Le wF1 de **validation** culmine à **72,7** après 2 époques, puis baisse légèrement à l'époque 3 (72,0). Pendant ce temps, la perte d'entraînement continue de descendre (de 1,18 à 0,85) : c'est un début de sur-apprentissage, et la sélection sur dev l'évite. Le F1 macro dev se stabilise autour de 60–61.

![Perte d'entraînement](figures/fig2b_perte_entrainement.png)

### 4.2 Ensemble final

La validation croisée sur dev a retenu **Qwen3.8-27B seul**. Le run C, environ 5 points plus faible, reçoit un poids nul, et le biais par classe perd en validation croisée (71,7 contre 72,7). C'est cohérent avec le v2, où la calibration coûtait 0,9 point hors échantillon. Le chiffre final est donc celui d'un **modèle unique**.

---

## 5. Analyse des résultats

### 5.1 Erreurs

![Matrice de confusion](figures/fig3_confusion_test.png)

La confusion dominante est **émotion → neutre** : *joy* → *neutral* (80 fois), *anger* → *neutral* (66), *sadness* → *neutral* (64). Quand l'émotion passe par le ton ou l'expression plutôt que par les mots, le texte seul ne suffit pas. C'est exactement ce que la vidéo et l'audio apportent dans l'article.

Précision et rappel par classe sur le test :

| | neutral | joy | surprise | anger | sadness | disgust | fear |
|---|---|---|---|---|---|---|---|
| précision | 0,80 | 0,70 | 0,57 | 0,63 | 0,56 | 0,48 | 0,34 |
| rappel | 0,85 | 0,63 | 0,68 | 0,57 | 0,43 | 0,35 | 0,32 |

### 5.2 Par émotion

![F1 par classe](figures/fig4_f1_par_classe.png)

**Toutes les émotions progressent** par rapport au run C (K2-7B). Les gains les plus nets concernent les classes moyennes et rares : *anger* +4, *sadness* +5, *disgust* +5, *fear* +4 points de F1. *Fear* (F1 33) et *disgust* (F1 41) restent difficiles : ils n'ont que 268 et 271 exemples d'entraînement.

### 5.3 Ce que le modèle a appris

![t-SNE des représentations](figures/fig5_tsne_representations.png)

La carte t-SNE des représentations de l'énoncé cible (ce que voit le classifieur) montre des régions nettes pour *neutral*, *joy*, *surprise* et *sadness*. Les erreurs se situent surtout là où les classes se mélangent, en particulier entre *neutral* et les émotions de faible intensité.

![Importance des mots](figures/fig8_importance_tokens.png)

L'importance des mots (gradient × entrée) montre que le modèle s'appuie surtout sur l'énoncé cible et ses mots chargés (« questioning my method! », « This ship has sailed »). Il utilise aussi les tours précédents (« guitar! », « Noooo!! »). Dans l'exemple mal classé « All right, hang on! » (réel : *neutral*, prédit : *anger*), c'est le point d'exclamation de « on! » qui pèse le plus.

### 5.4 Position dans le dialogue et calibration

![Contexte](figures/fig6_contexte.png)

Le premier énoncé d'un dialogue est le mieux classé (wF1 74,4), sans doute parce qu'il n'y a aucune ambiguïté venant du contexte. Le score baisse vers 65,5 entre 7 et 10 énoncés de contexte, puis remonte (70,0 au-delà de 11).

![Calibration](figures/fig7_calibration.png)

Le modèle est **bien calibré** : sa confiance moyenne (0,68) est proche de son exactitude (0,71). Au-dessus de 0,7 de confiance (53 % des énoncés), il a raison **85 %** du temps. C'est utile en pratique, par exemple pour ne garder que les prédictions sûres.

---

## 6. Incidents et leçons d'ingénierie

| Incident | Cause | Correction |
|---|---|---|
| Runs v2-A/B effondrés (prédiction constante) | pooling par prototypes à LR élevé, BOS (« attention sink ») non exclu | recette C (dernier token + énoncé cible) ; détection automatique des runs effondrés dans l'ensemble |
| Calibration qui gagne sur dev mais perd sur test | sur-ajustement des 7 biais sur les 1 109 exemples de dev | choix par validation croisée à 5 plis |
| Téléchargement du modèle à 2–20 Mo/s | débit par connexion limité sans authentification sur Hugging Face | jeton HF : ~120 Mo/s |
| Manque de mémoire à 6 000 tokens sans checkpointing | activations des couches DeltaNet sous-estimées | checkpointing + 10 000 tokens (pic 63 Go) ; le repli réessaie maintenant **hors** du bloc `except` (la mémoire de l'essai raté est alors libérable) et reconnaît l'erreur Triton |
| Débit sous-estimé de 2,5× (1,4 époque planifiée au lieu de 3) | la sonde mesurait la compilation des noyaux Triton | sonde en deux passages, seul le second est chronométré |
| Hôtes vast.ai défaillants (disque de 16 Go, serveur Ubuntu injoignable, machine hors ligne) | offres hétérogènes ; débits annoncés non garantis | vérifier disque, fiabilité et débit réel avant de lancer |

---

## 7. Limites

- **Texte seul.** Ni l'audio ni la vidéo ne sont utilisés. Le pipeline audio (emotion2vec, puis fusion tardive) est prêt dans `src/h100/audio_feats.py`, mais n'a pas tourné faute de disque sur l'instance.
- **Une seule graine.** L'article rapporte ±0,5 wF1 d'écart-type entre graines. Notre écart avec lui est du même ordre, donc non significatif.
- **Protocole différent sur certains points** : autre modèle de base, prompt de tâche, pooling différent du pooling par prototypes. C'est une comparaison de systèmes, pas une ablation pure.
- **Validation utilisée pour tous les choix** (checkpoint, ensemble) : le score de validation (72,7) est donc un peu optimiste ; la comparaison avec l'article se fait sur le test (70,0), seul score qu'il publie.

## 8. Pistes

1. **Audio** : vecteurs emotion2vec et classifieur, en fusion tardive (+0,3 à +0,8 wF1 attendu), avec un coût GPU faible.
2. **Vidéo** : générer les descriptions `[MMS]` de l'article (+1,1 wF1 dans leur ablation).
3. **Plusieurs graines** de Qwen3.8-27B et un ensemble entre elles.
4. Corriger le pooling par prototypes (exclure le BOS, LR plus faible) pour une ablation fidèle à l'article.

---

## 9. Reproductibilité

| Étape | Où | Comment |
|---|---|---|
| Runs Kaggle (Gemma, K2) | `notebooks/0*_*.ipynb` | Kaggle, accélérateur « GPU T4 × 2 », Internet activé ; versions exécutées fournies (`*_execute.ipynb`) |
| Script d'entraînement | `src/k2_train.py` | modes `--precision 4bit` (T4) et `bf16` (A100/H100/H200) ; `--preset paper` = protocole de l'article |
| Run H200 complet | `src/h100/run_h100.sh` | `bash run_h100.sh` (téléchargements, entraînement, audio, ensemble, archive) ; voir `src/h100/README_H100.md` |
| Analyses GPU | `src/h100/analyze_gpu.py` | représentations (PCA 50) et importance des mots |
| Figures | `src/figures/make_figures.py` | `python src/figures/make_figures.py` → `docs/figures/` |
| Résultats | `results/` | `metrics.json`, prédictions dev/test, journaux, table d'ensemble |

L'adaptateur LoRA final (1,74 Go) n'est pas dans le dépôt, car GitHub limite les fichiers à 100 Mo. Sa configuration est dans `results/h200_qwen38/adapter_config.json`. Avec le modèle public `Qwen/Qwen3.8-27B`, il reconstruit exactement notre modèle : les prédictions recalculées redonnent un wF1 test de 0,7002.

## 10. Conclusion

Avec du matériel gratuit puis une heure de GPU louée (~7 $), nous avons reproduit le protocole d'UniMER sur MELD, compris et corrigé ses points faibles dans notre contexte, et obtenu, **en texte seul, 72,7 de wF1 en validation, et 70,0 de wF1 et 56,1 de mF1 sur le test**. C'est au-dessus de l'ablation texte seul de l'article (69,3 / 54,6), et à portée de son système multimodal (70,7). Les gains viennent, dans l'ordre :
1. une recette d'entraînement adaptée (pooling de l'énoncé cible, poids de classes adoucis, LR de tête plus élevé, sélection sur le wF1) ;
2. un modèle de base plus récent et plus grand, entraîné sans quantification.

L'analyse des erreurs montre que le principal plafond restant est l'information **non textuelle** : les émotions confondues avec *neutral*.

---

### Références
- UniMER : *Multilingual Multimodal Emotion Recognition with Prototype-Guided Attention Pooling*, EMNLP 2026.
- Poria et al., *MELD: A Multimodal Multi-Party Dataset for Emotion Recognition in Conversations*, ACL 2019.
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, 2021 ; Dettmers et al., *QLoRA*, 2023.
- Cui et al., *Class-Balanced Loss Based on Effective Number of Samples*, CVPR 2019.
- Modèles : Gemma-3-12B-it (Google), K2-Horizon-7B (IFM), Qwen3.8-27B (Qwen).

### Déclaration d'usage d'outils d'IA
Un assistant IA (Claude) a été utilisé pour l'aide au code, à l'organisation des expériences et à la rédaction. Les expériences ont été lancées et les résultats vérifiés par le groupe.
