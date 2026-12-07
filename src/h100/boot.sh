#!/usr/bin/env bash
# Préchargement au démarrage de l'instance vast.ai (collé dans le champ « On-start Script » du template).
# Tout ce qui est long démarre avant même l'envoi du code ; run_h100.sh réutilise les résultats
# grâce aux fichiers témoins $W/.<étape>.started / .ok / .fail. Journaux : $W/logs/boot_*.log
W=/workspace/unimer
mkdir -p "$W/logs" && cd "$W" || exit 1
[ -f /venv/main/bin/activate ] && . /venv/main/bin/activate
step() {   # step NOM commande... : exécute en notant le résultat
  local n=$1; shift
  touch "$W/.$n.started"
  if "$@" > "$W/logs/boot_$n.log" 2>&1; then touch "$W/.$n.ok"; else touch "$W/.$n.fail"; fi
}
pip install -q -U "huggingface_hub>=1.0,<2" hf_xet > "$W/logs/boot_hub.log" 2>&1
# 1. le chemin critique : Qwen3.8-27B (55,6 Go)
step dl_Qwen3.8-27B python -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen3.8-27B', allow_patterns=['*.json','*.safetensors','*.py','*.jinja','tokenizer*','*.model','*.txt','LICENSE'])" &
# 2. en même temps, ce qui est léger
step pip_boot bash -c 'pip install -q "transformers==5.15.0" "peft>=0.18" "accelerate>=1.2" scikit-learn pandas tqdm && { pip install -q flash-linear-attention kernels || true; }' &
step meld_git git clone -q --depth 1 https://github.com/declare-lab/MELD.git "$W/MELD" &
step apt bash -c 'command -v ffmpeg || { apt-get update -qq && apt-get install -y -qq ffmpeg; }' &
# 3. après le modèle (pour ne pas lui prendre de bande passante) : vidéos MELD (~10 Go) et environnement audio
(
  while [ ! -e "$W/.dl_Qwen3.8-27B.ok" ] && [ ! -e "$W/.dl_Qwen3.8-27B.fail" ]; do sleep 10; done
  step aenv bash -c 'python -m venv aenv && aenv/bin/pip install -q funasr modelscope huggingface_hub torch torchaudio' &
  step meldraw bash -c 'wget -q -c -O MELD.Raw.tar.gz http://web.eecs.umich.edu/~mihalcea/downloads/MELD.Raw.tar.gz \
    && mkdir -p meld_raw && tar -xzf MELD.Raw.tar.gz -C meld_raw && rm -f MELD.Raw.tar.gz \
    && find meld_raw -name "*.tar.gz" | while read -r t; do tar -xzf "$t" -C "$(dirname "$t")" && rm -f "$t"; done'
  wait
) &
wait
echo "boot terminé : $(ls -a "$W" | grep -E '\.(ok|fail)$' | tr '\n' ' ')"
