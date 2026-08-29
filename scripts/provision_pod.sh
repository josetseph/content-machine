#!/usr/bin/env bash
# Provision a rented GPU for reference-to-video, then guard the meter.
#
# Runs once on boot. There is no network volume, so everything is pulled fresh:
# that costs about twelve minutes and buys freedom from the datacenter lock,
# which matters more, because every card worth using reads "Low" stock in every
# region and a volume pins you to one of them.
#
# Downloads run in parallel and ComfyUI starts as soon as the weights it needs
# are down. The client waits on /system_stats, so the only thing that must be
# true when this finishes is that ComfyUI answers.
set -euo pipefail

COMFY_DIR=${COMFY_DIR:-/workspace/ComfyUI}
MODELS="$COMFY_DIR/models"
IDLE_MINUTES=${CM_IDLE_MINUTES:-20}
MAX_HOURS=${CM_MAX_HOURS:-12}

log() { echo "[provision] $(date -u +%H:%M:%S) $*"; }

# --- software --------------------------------------------------------------

if [ ! -d "$COMFY_DIR" ]; then
  log "cloning ComfyUI"
  git clone --depth 1 https://github.com/comfyanonymous/ComfyUI "$COMFY_DIR"
  pip install --no-cache-dir -r "$COMFY_DIR/requirements.txt"
fi

# The only custom pack the remote graph needs. GGUF and ClipProj are local-only:
# remotely the DiT loads through core UNETLoader and the real Qwen3-VL 32B
# encoder loads through core CLIPLoader, so neither approximation is in the path.
if [ ! -d "$COMFY_DIR/custom_nodes/model-phase-sync" ]; then
  log "installing model-phase-sync (SaveConditioning / LoadConditioning)"
  git clone --depth 1 https://github.com/josetseph/ComfyUI-ModelPhaseSync \
    "$COMFY_DIR/custom_nodes/model-phase-sync"
fi

pip install --no-cache-dir "huggingface_hub[hf_transfer]" >/dev/null 2>&1 || true
export HF_HUB_ENABLE_HF_TRANSFER=1

# --- weights ---------------------------------------------------------------

mkdir -p "$MODELS/diffusion_models" "$MODELS/text_encoders" "$MODELS/vae"

fetch() {  # repo file dest
  local repo="$1" file="$2" dest="$3"
  if [ -s "$dest/$(basename "$file")" ]; then
    log "have $(basename "$file")"; return 0
  fi
  log "fetching $(basename "$file")"
  huggingface-cli download "$repo" "$file" --local-dir "$dest" --quiet \
    || { log "FAILED $file"; return 1; }
}

# bf16 DiT — 66 GB, the reason this wants a 96 GB card. Nothing is quantised
# remotely; every quantisation in this project exists because of 24 GB of
# unified memory, and none of those reasons apply here.
fetch "${CM_DIT_REPO:-Comfy-Org/MiniMax-H3}" \
      "${CM_DIT_FILE:-split_files/diffusion_models/minimax_h3_ref2va_bf16.safetensors}" \
      "$MODELS/diffusion_models" &
DIT=$!

# The real text encoder, int8. Locally this is a 4B model plus a fitted linear
# projection into the 32B conditioning space — cos 0.82, which is good, and is
# an approximation. Here there is no approximation.
fetch "${CM_CLIP_REPO:-Comfy-Org/MiniMax-H3}" \
      "${CM_CLIP_FILE:-split_files/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors}" \
      "$MODELS/text_encoders" &
CLIP=$!

fetch "${CM_VAE_REPO:-Comfy-Org/MiniMax-H3}" \
      "${CM_VVAE_FILE:-split_files/vae/minimax_h3_video_vae_fp16.safetensors}" \
      "$MODELS/vae" &
VVAE=$!

# fp32, not fp16: the audio VAE at half precision loses sync, which shows up as
# foley that drifts against the picture rather than as an error.
fetch "${CM_VAE_REPO:-Comfy-Org/MiniMax-H3}" \
      "${CM_AVAE_FILE:-split_files/vae/minimax_h3_audio_vae_fp32.safetensors}" \
      "$MODELS/vae" &
AVAE=$!

FAILED=0
for pid in $DIT $CLIP $VVAE $AVAE; do wait "$pid" || FAILED=1; done
[ "$FAILED" -eq 0 ] || { log "a weight failed to download — refusing to start"; exit 1; }

# huggingface-cli preserves the repo's directory structure; the loaders want
# flat directories.
find "$MODELS" -mindepth 2 -name '*.safetensors' -exec sh -c \
  'for f; do d=$(echo "$f" | sed "s#/split_files/.*##"); mv -n "$f" "$d/"; done' _ {} + 2>/dev/null || true
find "$MODELS" -type d -empty -delete 2>/dev/null || true
log "weights ready: $(du -sh "$MODELS" | cut -f1)"

# --- the meter guard -------------------------------------------------------
#
# The client tears the pod down when a run ends or is interrupted. This is what
# happens when the client cannot: a laptop sleeps, wifi drops, a process is
# killed, and a client-side handler never runs while the GPU bills all night.
#
# It holds no API key on purpose. A key that can delete this pod can delete
# every pod, and putting one on a rented machine to solve a problem the client
# already solves is a bad trade. Exiting the container stops the GPU charge.
cat > /usr/local/bin/cm-watchdog <<'WATCHDOG'
#!/usr/bin/env bash
set -uo pipefail
IDLE_LIMIT=$(( ${CM_IDLE_MINUTES:-20} * 60 ))
HARD_LIMIT=$(( ${CM_MAX_HOURS:-12} * 3600 ))
STARTED=$(date +%s)
LAST_BUSY=$STARTED
while true; do
  sleep 60
  NOW=$(date +%s)
  if [ $(( NOW - STARTED )) -gt "$HARD_LIMIT" ]; then
    echo "[watchdog] max lifetime reached — stopping"; break
  fi
  Q=$(curl -s -m 10 http://127.0.0.1:8188/queue || echo "")
  if [ -z "$Q" ]; then
    continue          # ComfyUI not up yet, or briefly unreachable; not idle
  fi
  RUNNING=$(echo "$Q" | python3 -c 'import json,sys;d=json.load(sys.stdin);print(len(d.get("queue_running",[]))+len(d.get("queue_pending",[])))' 2>/dev/null || echo 1)
  if [ "$RUNNING" != "0" ]; then
    LAST_BUSY=$NOW
  elif [ $(( NOW - LAST_BUSY )) -gt "$IDLE_LIMIT" ]; then
    echo "[watchdog] idle ${CM_IDLE_MINUTES:-20} min — stopping"; break
  fi
done
pkill -f "python.*main.py" || true
kill -TERM 1 2>/dev/null || true
WATCHDOG
chmod +x /usr/local/bin/cm-watchdog

log "starting ComfyUI (idle limit ${IDLE_MINUTES}m, hard limit ${MAX_HOURS}h)"
cd "$COMFY_DIR"
CM_IDLE_MINUTES="$IDLE_MINUTES" CM_MAX_HOURS="$MAX_HOURS" nohup /usr/local/bin/cm-watchdog \
  >/var/log/cm-watchdog.log 2>&1 &
exec python main.py --listen 127.0.0.1 --port 8188 --disable-auto-launch
