# Sprint H100 SXM (vast.ai) : UniMER / MELD, objectif battre l'article en ~1 h

## Point de départ

| Système | Acc | wF1 | mF1 |
|---|---|---|---|
| v2 : ensemble C + v1 (K2-7B en 4 bits sur T4) | 68,9 | 68,4 | 53,5 |
| Article, texte seul (tableau 7) | 69,9 | 69,3 | 54,6 |
| **Article, texte + vidéo, graine 42 (la cible)** | 71,1 | **70,7** | 58,7 |

## Mode `homerun` (défaut) : un seul gros modèle, Qwen3.8-27B

**Modèle : [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B)**
- publié le 14 août 2026, Apache 2.0 (pas d'accès restreint) ;
- 27 B paramètres, 55,6 Go en bf16 ;
- 64 couches hybrides : 48 Gated DeltaNet (attention linéaire) et 16 couches d'attention, H = 5 120 ;
- il contient aussi un encodeur d'images, que nous n'utilisons pas.

Pourquoi lui : c'est le modèle dense ouvert le plus récent et le plus fort qui tient dans 80 Go en bf16 avec LoRA. Un modèle de 30 B+ ne tiendrait qu'en 4 bits, environ 2× plus lent, donc moins d'une époque en 1 h.

**Adaptations du code à cette architecture** :

| Point | Choix |
|---|---|
| LoRA (r = 64) | appliqué aux 3 types de couches : attention linéaire (`in_proj_qkv`, `in_proj_z`, `out_proj`), attention (`q/k/v/o_proj`) et MLP (`gate/up/down_proj`), soit ~435 M paramètres entraînables ; l'encodeur d'images (`visual.*`) et la tête MTP sont exclus |
| Noyaux | `flash-linear-attention` installé pour les couches DeltaNet (sinon repli PyTorch, plus lent) |
| Mémoire | 55,6 Go de poids + ~7 Go d'état LoRA/AdamW : **gradient checkpointing activé**, micro-batches de 10 000 tokens. En cas de manque de mémoire, le budget de tokens est divisé par 2 automatiquement |
| Remplissage | à droite, compatible avec la récurrence des couches DeltaNet |
| Début de séquence | ce modèle n'a pas de jeton de début (BOS) ; on utilise le jeton de fin (EOS), qui est de toute façon exclu du pooling |

**Planning ajusté au temps (`--fit_minutes`)** :
1. avant d'entraîner, le script mesure le débit réel sur 4 micro-batches (sans mise à jour des poids) ;
2. il calcule combien de pas tiennent dans la fenêtre, évaluations dev comprises ;
3. il fixe le cosinus sur exactement ce nombre de pas : le LR atteint 0 pile à l'échéance, au lieu d'être coupé à mi-parcours.

Estimation : **~2,4 à 3 époques** de Qwen3.8-27B dans ~49 min (budget de 72 min).

**Plan B automatique** : si Qwen3.8 plante (et qu'il reste ≥ 40 min), le script télécharge et entraîne **Gemma-3-27B-it**, avec le même planning ajusté. Gemma est à accès restreint : la licence 27B doit être acceptée sur le compte du `HF_TOKEN`.

**En parallèle** :
- le membre audio (emotion2vec+, repli WavLM). Il démarre après le téléchargement du modèle pour ne pas le ralentir ;
- l'ensemble final avec les runs gratuits de `prior_runs/` (C, v1), stratégie choisie en validation croisée sur dev.

### Chronologie (budget 72 min, calibrée sur l'offre vast.ai ci-dessous)

| t (min) | GPU | En parallèle |
|---|---|---|
| 0–1 | pip | |
| 1–11 | | téléchargement de Qwen3.8-27B (55,6 Go à ~100 Mo/s) |
| 11–14 | chargement + test mémoire + sonde de débit | début de l'audio (vidéos MELD, ffmpeg) |
| 14–63 | **entraînement Qwen3.8-27B** : ~49 min, soit ~2,4 à 3 époques (cosinus ajusté au temps) | audio : emotion2vec puis classifieur |
| 63–67 | prédictions finales dev/test | |
| 67–70 | ensemble (CPU) + archive | |

Débit estimé : ~1 800 à 2 400 tokens/s en entraînement (27 B, checkpointing, 30 à 40 % du pic bf16), pour ~2,3 M tokens par époque, soit **~16 à 21 min par époque**. La sonde mesure la vraie valeur au démarrage. Avec `BUDGET_MIN=60`, on obtient ~1,6 à 2 époques.

### Résultat attendu (test, wF1)

| Configuration | Estimation |
|---|---|
| Qwen3.8-27B seul (texte, ~2,5–3 époques) | 69,0–71,5 |
| + run C + audio (ensemble CV) | 69,5–72,0 |

Chances de dépasser 70,7 : environ **30–40 %** (environ 10–20 % avec le mode `safe`). L'écart est plus grand, mais le potentiel aussi.

## Mode `safe` (`MODE=safe`, ~2 h)

Trois runs plus petits, sans planning ajusté : Gemma-3-12B, K2-7B + contexte futur, puis Qwen3-14B. Plus de diversité, mais un plafond plus bas.

## Offre vast.ai retenue (relevée le 1er décembre 2026 : la seule H100 SXM à 1 GPU disponible)

| Caractéristique | Valeur | Conséquence |
|---|---|---|
| Machine | 1× H100 SXM 80 Go, hôte *verified* (m:153324), Inde, fiabilité 97,6 % | |
| Prix | 2,16 $/h + disque 0,005 $/h par 16 Go + téléchargement 2,667 $/To | **~3 $ au total** pour 72 min et ~80 Go téléchargés |
| Débit descendant | **805 Mb/s (~100 Mo/s)** | ~10 min pour le modèle : budget porté à 72 min ; plan B (Gemma-27B) seulement en cas de plantage |
| Disque | jusqu'à 200,4 Go (NVMe 5,2 Go/s) | **régler « Container Size » sur 200 Go** (16 Go par défaut !) |
| CPU / RAM | 24 vCPU (EPYC 9654), 290 Go | ffmpeg limité à 20 processus (`AUDIO_WORKERS`) |
| CUDA max | 13.3 | template PyTorch récent compatible |

**Avant de louer** : le crédit du compte est à **0,00 $**. Il faut en ajouter (*Billing*), au moins ~5 $.

## Mode d'emploi

1. `prior_runs/` contient le run C (le run v1 n'est pas utilisé).
2. Sur la machine, copier ce dossier `h100/` (par exemple avec `scp -P <port> -r h100 root@<ip>:/workspace/`), puis :
   ```bash
   export HF_TOKEN=hf_xxx
   cd /workspace/h100 && bash run_h100.sh 2>&1 | tee run.log
   ```
3. Récupérer `/workspace/unimer/h100_results.tar.gz`, puis **arrêter l'instance** : vast.ai facture tant qu'elle tourne.

## Si quelque chose échoue

| Échec | Ce qui se passe |
|---|---|
| Qwen3.8 plante | plan B Gemma-3-27B (si ≥ 40 min restantes) |
| Manque de mémoire | checkpointing, puis budget de tokens / 2, sans recharger le modèle |
| flash-linear-attention absent | repli PyTorch : plus lent ; la sonde de débit en tient compte |
| emotion2vec ne s'installe pas | WavLM-large |
| Vidéos MELD inaccessibles | ensemble sans audio |

## Testé localement (CPU, mini-modèles aléatoires)

- Une réplique miniature de l'architecture Qwen3.8 (`qwen3_5` : DeltaNet + attention + vision) :
  - LoRA posé sur les 10 types de projections et pas sur la vision ;
  - gradient checkpointing ;
  - planning ajusté au temps, et sortie en code 3.
- Les modèles de type Llama et Gemma-3 ; les modes de batch à budget de tokens et à taille fixe (chemin Kaggle) ; l'arrêt à l'échéance.
- `ensemble.py` sur les vraies prédictions du v2.
- `audio_feats.py fit` et la détection des splits.
- La syntaxe de `run_h100.sh`.

**Non testé (pas de GPU ici)** : les vitesses réelles, la mémoire réelle, les noyaux flash-linear-attention, emotion2vec/WavLM, le téléchargement des vidéos MELD.
