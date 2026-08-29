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

pip install --no-cache-dir -U "huggingface_hub[hf_transfer]" >/dev/null 2>&1 || true
export HF_HUB_ENABLE_HF_TRANSFER=1
# `huggingface-cli` is deprecated: it prints a hint and exits non-zero, which
# looks exactly like a failed download. Prefer `hf`, fall back only if absent.
HF_BIN=$(command -v hf || command -v huggingface-cli || echo "")
[ -n "$HF_BIN" ] || { log "no HuggingFace CLI on the pod"; exit 1; }
log "using $HF_BIN"

# --- weights ---------------------------------------------------------------

mkdir -p "$MODELS/diffusion_models" "$MODELS/text_encoders" "$MODELS/vae"

fetch() {  # repo file dest
  local repo="$1" file="$2" dest="$3"
  if [ -s "$dest/$(basename "$file")" ]; then
    log "have $(basename "$file")"; return 0
  fi
  log "fetching $(basename "$file")"
  # Output is captured so a failure reports the reason rather than a bare FAILED
  # — the first run of this lost twenty minutes to a deprecation notice that
  # looked identical to a missing file.
  local out
  if ! out=$("$HF_BIN" download "$repo" "$file" --local-dir "$dest" 2>&1); then
    log "FAILED $file"
    echo "$out" | tail -n 4 | sed 's/^/[provision]   /'
    return 1
  fi
}

# The DiT that fits THIS card. The client asks for a prioritised list of GPUs
# because the good ones are scarce, so the card we get is not known until we
# have it — and a 66 GB bf16 model on a 48 GB card does not load. The pod is the
# only party that knows what it got, so it chooses here and the client reads
# back what landed.
VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 || echo 0)
VRAM_GB=$(( ${VRAM_MB:-0} / 1024 ))
log "GPU reports ${VRAM_GB} GB"
if [ "$VRAM_GB" -ge 80 ]; then
  DIT_REPO="${CM_DIT_REPO:-Comfy-Org/MiniMax-H3}"
  DIT_FILE="split_files/diffusion_models/minimax_h3_ref2va_bf16.safetensors"
  log "tier: bf16 (nothing quantised)"
elif [ "$VRAM_GB" -ge 44 ]; then
  DIT_REPO="${CM_DIT_REPO_Q8:-QuantStack/MiniMax-H3-GGUF}"
  DIT_FILE="minimax_h3_ref2va_Q8_0.gguf"
  log "tier: Q8_0 — bf16 needs 66 GB and this card has ${VRAM_GB}"
else
  log "only ${VRAM_GB} GB: below the quality floor this target exists for. Refusing."
  exit 1
fi
fetch "$DIT_REPO" "$DIT_FILE" "$MODELS/diffusion_models" &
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
