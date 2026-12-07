#!/usr/bin/env bash
# UniMER / MELD sur H100 SXM 80 Go (vast.ai).
#
#   export HF_TOKEN=hf_...
#   bash run_h100.sh                        # MODE=homerun (défaut) : Qwen3.8-27B, ~1 h
#   MODE=safe bash run_h100.sh              # 3 runs plus petits (Gemma-3-12B, K2-7B, Qwen3-14B), ~2 h
#
# homerun : un seul gros modèle, Qwen/Qwen3.8-27B (hybride Gated DeltaNet + attention, Apache 2.0),
#           dont le nombre de pas est ajusté au temps restant (le cosinus finit pile à l'échéance).
#           Pas de plan B : Qwen3.8-27B uniquement.
# Dans les deux modes : membre audio en parallèle, puis ensemble choisi en validation croisée sur dev
# avec les runs déjà calculés (prior_runs/ : run C, run v1).
set -uo pipefail
T0=$(date +%s)
[ -f /venv/main/bin/activate ] && . /venv/main/bin/activate      # environnement Python des images vast.ai
MODE=${MODE:-homerun}
# homerun : 72 min = ~10 min de téléchargement (offre vast.ai à 805 Mb/s) + ~50 min d'entraînement (~3 époques)
if [ "$MODE" = homerun ]; then BUDGET_MIN=${BUDGET_MIN:-72}; else BUDGET_MIN=${BUDGET_MIN:-110}; fi
AUDIO=${AUDIO:-1}
W=${W:-/workspace/unimer}
CODE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$W/runs" "$W/logs"
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_DISABLE_PROGRESS_BARS=1

el()   { echo $(( ($(date +%s) - T0) / 60 )); }
left() { echo $(( BUDGET_MIN - $(el) )); }
log()  { echo "[$(date +%H:%M:%S) | t+$(el) min | reste $(left) min] $*"; }
# étapes lancées au démarrage de l'instance par boot.sh (témoins $W/.<nom>.started / .ok / .fail)
booted() { [ -e "$W/.$1.started" ]; }
waitm()  { while booted "$1" && [ ! -e "$W/.$1.ok" ] && [ ! -e "$W/.$1.fail" ]; do sleep 5; done; [ -e "$W/.$1.ok" ]; }

log "mode $MODE, budget $BUDGET_MIN min | GPU : $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
[ -n "${HF_TOKEN:-}" ] || log "ATTENTION : HF_TOKEN absent (nécessaire pour Gemma, conseillé pour le débit)"
df -h "$W" | tail -1

# ---------------------------------------------------------------- 0. dépendances (~1 min, ou déjà faites par boot.sh)
if booted pip_boot && waitm pip_boot; then log "dépendances déjà installées au démarrage"; else
pip install -q "transformers==5.15.0" "peft>=0.18" "accelerate>=1.2" scikit-learn pandas tqdm > "$W/logs/pip.log" 2>&1 \
  || { log "échec pip, voir logs/pip.log"; exit 1; }
# noyaux rapides des couches Gated DeltaNet (sinon repli PyTorch, nettement plus lent)
pip install -q flash-linear-attention kernels > "$W/logs/pip_fla.log" 2>&1 \
  && log "flash-linear-attention installé" || log "flash-linear-attention indisponible : repli PyTorch"
fi
python -c "import fla" 2> /dev/null && log "noyaux flash-linear-attention : OK" || log "noyaux flash-linear-attention absents : repli PyTorch"
booted apt || command -v ffmpeg > /dev/null || (apt-get update -qq && apt-get install -y -qq ffmpeg) > "$W/logs/apt.log" 2>&1 &

# ---------------------------------------------------------------- 2. modèles : téléchargement en arrière-plan
dl() {   # $1 = dépôt ; écrit $W/.dl_<nom>.ok ou .fail (rien à faire si boot.sh l'a déjà lancé)
  local tag; tag=$(basename "$1")
  [ -e "$W/.dl_$tag.ok" ] && return 0
  if [ -e "$W/.dl_$tag.started" ] && [ ! -e "$W/.dl_$tag.fail" ]; then return 0; fi
  rm -f "$W/.dl_$tag.fail"; touch "$W/.dl_$tag.started"
  if python -c "from huggingface_hub import snapshot_download as s; s('$1', allow_patterns=['*.json','*.safetensors','*.py','*.jinja','tokenizer*','*.model','*.txt','LICENSE'])" \
       > "$W/logs/dl_$tag.log" 2>&1; then touch "$W/.dl_$tag.ok"; else touch "$W/.dl_$tag.fail"; fi
}
wait_dl() {
  local tag; tag=$(basename "$1")
  while [ ! -e "$W/.dl_$tag.ok" ] && [ ! -e "$W/.dl_$tag.fail" ]; do sleep 5; done
  [ -e "$W/.dl_$tag.ok" ]
}
if [ "$MODE" = homerun ]; then
  ( dl Qwen/Qwen3.8-27B ) &
else
  ( dl google/gemma-3-12b-it; dl IFM/K2-Horizon-7B; dl Qwen/Qwen3-14B ) &
fi

# ---------------------------------------------------------------- 1. MELD (texte)
waitm meld_git || true
[ -d "$W/MELD/data/MELD" ] || git clone -q --depth 1 https://github.com/declare-lab/MELD.git "$W/MELD"
D="$W/MELD/data/MELD/"

# ---------------------------------------------------------------- 3. audio, en arrière-plan
audio_pipeline() {
  set -e
  cd "$W"
  [ "$MODE" = homerun ] && wait_dl Qwen/Qwen3.8-27B || true      # ne pas freiner le gros téléchargement
  waitm meldraw || true                                             # vidéos déjà téléchargées par boot.sh ?
  if [ ! -e .meldraw.ok ]; then
    # garde-fou disque : l'audio est facultatif, le modèle et l'adaptateur LoRA final ne doivent jamais manquer de place
    local free_gb; free_gb=$(df -BG --output=avail "$W" | tail -1 | tr -dc '0-9')
    if [ "${free_gb:-0}" -lt 45 ]; then echo "[audio] seulement ${free_gb} Go libres : audio abandonné"; return 1; fi
    # extraction en flux (l'archive de ~10 Go n'est jamais stockée), puis archives internes une par une
    mkdir -p meld_raw
    wget -q -O - "${MELD_RAW_URL:-http://web.eecs.umich.edu/~mihalcea/downloads/MELD.Raw.tar.gz}" | tar -xz -C meld_raw
    find meld_raw -name '*.tar.gz' | while read -r t; do tar -xzf "$t" -C "$(dirname "$t")" && rm -f "$t"; done
  fi
  echo "[audio] vidéos prêtes à t+$(el) min"
  waitm aenv || true                                                # environnement audio préparé par boot.sh ?
  if { [ -x aenv/bin/python ] || python -m venv aenv; } && aenv/bin/pip install -q funasr modelscope huggingface_hub torch torchaudio \
       && aenv/bin/python "$CODE/audio_feats.py" embed --backend e2v --workers "${AUDIO_WORKERS:-20}" --raw_dir meld_raw --wav_dir meld_wav --emb audio_emb.npz; then
    echo "[audio] emotion2vec OK"
  else
    echo "[audio] emotion2vec indisponible -> repli WavLM"
    python "$CODE/audio_feats.py" embed --backend wavlm --batch 16 --workers "${AUDIO_WORKERS:-20}" --raw_dir meld_raw --wav_dir meld_wav --emb audio_emb.npz
  fi
  python "$CODE/audio_feats.py" fit --emb audio_emb.npz --data "$D" --out "$W/runs/audio"
}
if [ "$AUDIO" = 1 ]; then
  ( audio_pipeline ) > "$W/logs/audio.log" 2>&1 &
  P_AUDIO=$!
fi

# ---------------------------------------------------------------- 4. runs LLM (recette du run C, bf16)
RECIPE="--preset improved --fmt prompt --pooling last+utt --max_len 1024 --lr 1e-4 --head_lr 1e-3 \
--weight_power 0.5 --ls 0.1 --kl 0 --warmup 0.06 --select wf1 --epochs 3 --patience 3 \
--precision bf16 --eff_batch 48 --eval_batch 32"
RESERVE=5      # min gardées après le dernier run (audio, ensemble, archive)
RC=0

run() {   # $1 nom, $2 modèle, $3 plafond (min), $4 budget tokens, $5 fit (1 = pas ajustés au temps), reste = options
  local name=$1 model=$2 cap=$3 tb=$4 fit=$5; shift 5
  RC=1
  if ! wait_dl "$model"; then log "$name ignoré : téléchargement de $model en échec (logs/dl_$(basename "$model").log)"; return; fi
  local avail=$(( $(left) - RESERVE ))
  if [ "$avail" -lt 15 ]; then log "$name ignoré : $avail min disponibles"; return; fi
  local mins=$(( cap < avail ? cap : avail ))
  local mh; mh=$(python -c "print(round($mins / 60, 3))")
  local fitopt=""
  # chargement (~2-3 min) + sonde + prédictions finales dev/test (~3 min) hors de la fenêtre d'entraînement
  [ "$fit" = 1 ] && fitopt="--fit_minutes $(( mins - 7 ))"
  log "début $name ($model) : $mins min max, budget $tb tokens/micro-batch $fitopt"
  # shellcheck disable=SC2086
  python "$CODE/k2_train.py" $RECIPE --model "$model" --data "$D" --out "$W/runs/$name" \
      --tok_budget "$tb" --max_hours "$mh" $fitopt "$@" > "$W/logs/$name.log" 2>&1
  RC=$?
  grep -E '^\[(fit|check)\]' "$W/logs/$name.log" | sed "s/^/    /"
  if [ -e "$W/runs/$name/metrics.json" ]; then
    RC=0; log "fin $name : $(grep -E '^\[fin\]|^Accuracy' "$W/logs/$name.log" | tr '\n' ' ')"
  else
    log "ÉCHEC $name (code $RC) : $(grep -iE 'error|exception' "$W/logs/$name.log" | tail -2 | tr '\n' ' ')"
  fi
}

if [ "$MODE" = homerun ]; then
  # éval dev toutes les 70 pas (~45 s chacune pour un 27B) : ~5 évaluations sur 3 époques
  # H200 (141 Go) : pas de gradient checkpointing (~25 % de calcul en moins), 6 000 tokens/micro-batch ;
  # H100 (80 Go) : checkpointing, 10 000 tokens. En cas de manque de mémoire, k2_train.py se replie tout seul.
  GPU_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
  # mesuré sur H200 : sans checkpointing, 6 000 tokens ne tiennent pas -> checkpointing partout, budget selon la mémoire
  if [ "${GPU_MB:-0}" -gt 100000 ]; then BIG=""; TB=10000; else BIG=""; TB=8000; fi
  log "mémoire GPU ${GPU_MB} Mo : ${BIG:-checkpointing}, budget $TB tokens/micro-batch"
  # shellcheck disable=SC2086
  run qwen38_27b_bf16 Qwen/Qwen3.8-27B 90 "$TB" 1 --seed 42 --eval_every 70 $BIG
else
  run gemma3_12b_bf16_s42  google/gemma-3-12b-it 32 8000  0 --seed 42 --no_gc --eval_every 60
  run k2_7b_bf16_fut2_s456 IFM/K2-Horizon-7B     22 12000 0 --seed 456 --future 2 --no_gc --eval_every 60
  if [ "$(left)" -ge 40 ]; then
    run qwen3_14b_bf16_s789 Qwen/Qwen3-14B       32 7000  0 --seed 789 --no_gc --eval_every 60
  fi
fi

# ---------------------------------------------------------------- 5. audio : on l'attend tant qu'il reste du temps
if [ "$AUDIO" = 1 ]; then
  while kill -0 "$P_AUDIO" 2> /dev/null && [ "$(left)" -gt 3 ]; do sleep 10; done
  if kill -0 "$P_AUDIO" 2> /dev/null; then kill "$P_AUDIO"; log "audio arrêté (temps écoulé)"; fi
  log "audio : $(grep -E '^\[audio\] (dev|test):' "$W/logs/audio.log" | tr '\n' ' ')"
fi

# ---------------------------------------------------------------- 6. ensemble (CPU, ~1-2 min) et archive
python "$CODE/ensemble.py" --runs "$CODE/prior_runs/*" "$W/runs/*" --out "$W/final" 2>&1 | tee "$W/logs/ensemble.log"
tar --exclude='best' -czf "$W/h100_results.tar.gz" -C "$W" runs final logs
log "terminé : $W/h100_results.tar.gz (adaptateurs LoRA dans $W/runs/*/best)"
