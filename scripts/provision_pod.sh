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
# Last commit on the day our last good render ran (2026-09-09). Full 40
# characters: GitHub will not resolve an abbreviated sha in fetch-by-sha.
COMFY_SHA=${COMFY_SHA:-be92396834f9b6e3e361cfe30e7eed693137a448}
MODELS="$COMFY_DIR/models"
IDLE_MINUTES=${CM_IDLE_MINUTES:-20}
MAX_HOURS=${CM_MAX_HOURS:-12}

log() { echo "[provision] $(date -u +%H:%M:%S) $*"; }

STATE_FILE=/workspace/.provision-state
mark() { mkdir -p /workspace; echo "$1" > "$STATE_FILE"; }
mark running
# Any exit before ComfyUI starts is a failure, however it happened.
trap 'rc=$?; [ "$(cat "$STATE_FILE" 2>/dev/null)" = ready ] || mark "failed:$rc"' EXIT

# --- can this box actually run the model? ----------------------------------
#
# Checked before anything is downloaded. A mismatched CUDA build finds out at
# the first kernel launch, which is after ComfyUI has started, which is after
# ~99 GB has landed — so a five-second check here is worth ten minutes and a
# rented GPU. It has already caught one: torch 2.4/cu124 on a compute
# capability 12.0 Blackwell, which has no sm_120 kernels.
gpu_check() {  # $1 = what we are checking, for the message
  python3 - <<'PYCHECK' || { log "$1 cannot drive this GPU — refusing to provision"; exit 1; }
import sys, torch
if not torch.cuda.is_available():
    print("[provision] torch reports no CUDA device"); sys.exit(1)
major, minor = torch.cuda.get_device_capability(0)
name = torch.cuda.get_device_name(0)
built = [int(a.split("_")[1]) for a in torch.cuda.get_arch_list() if a.startswith("sm_")]
print(f"[provision] {name}: sm_{major}{minor}, torch {torch.__version__}")
if major * 10 + minor not in built:
    print(f"[provision] torch was built for {sorted(built)} — no kernels for sm_{major}{minor}")
    sys.exit(1)
torch.zeros(8, device="cuda").sum().item()   # prove a kernel actually launches
print("[provision] GPU usable")
PYCHECK
}

gpu_check "this image"

# --- software --------------------------------------------------------------

if [ ! -d "$COMFY_DIR" ]; then
  log "cloning ComfyUI"
  # Pinned, not master. `--depth 1` of master meant every pod got whatever was
  # pushed that day: on 2026-09-13 the Marigold v2 commit (1d91a82, #16232)
  # changed SaveConditioning so a list option that is not all tensors raises,
  # and the H3 encode phase passes `minimax_refs`. Three renders failed at the
  # first phase on a pod that had been fine four days earlier. Bump COMFY_SHA
  # deliberately, after a render proves the new one works.
  git init -q "$COMFY_DIR"
  git -C "$COMFY_DIR" remote add origin https://github.com/comfyanonymous/ComfyUI
  git -C "$COMFY_DIR" fetch -q --depth 1 origin "$COMFY_SHA"
  git -C "$COMFY_DIR" checkout -q FETCH_HEAD
  pip install --break-system-packages --no-cache-dir -r "$COMFY_DIR/requirements.txt"
  # ComfyUI's requirements pin their own torch and uninstall the image's — one
  # run swapped torch 2.9.1+cu129 for 2.13.0. The check above validated a torch
  # that no longer exists, so the thing it exists to prevent could still happen,
  # now with 117 GB of downloads behind it. Check what is actually installed.
  gpu_check "ComfyUI's torch"
fi

# The only custom pack the remote graph needs. GGUF and ClipProj are local-only:
# remotely the DiT loads through core UNETLoader and the real Qwen3-VL 32B
# encoder loads through core CLIPLoader, so neither approximation is in the path.
if [ ! -d "$COMFY_DIR/custom_nodes/model-phase-sync" ]; then
  log "installing model-phase-sync (SaveConditioning / LoadConditioning)"
  git clone --depth 1 https://github.com/josetseph/ComfyUI-ModelPhaseSync \
    "$COMFY_DIR/custom_nodes/model-phase-sync"
fi

pip install --break-system-packages --no-cache-dir -U "huggingface_hub[hf_transfer]" >/dev/null 2>&1 || true
export HF_HUB_ENABLE_HF_TRANSFER=1
# `huggingface-cli` is deprecated: it prints a hint and exits non-zero, which
# looks exactly like a failed download. Prefer `hf`, fall back only if absent.
HF_BIN=$(command -v hf || command -v huggingface-cli || echo "")
[ -n "$HF_BIN" ] || { log "no HuggingFace CLI on the pod"; exit 1; }
log "using $HF_BIN"

# --- weights ---------------------------------------------------------------

mkdir -p "$MODELS"

# The repo's own layout already matches ComfyUI's (diffusion_models/,
# text_encoders/, vae/), so downloading into the models root places every file
# exactly where the loaders look. An earlier version invented a `split_files/`
# prefix and fetched into per-type directories, which produced both a 404 and,
# had it worked, a directory nested inside itself.
fetch() {  # repo path-within-repo
  local repo="$1" file="$2"
  if [ -s "$MODELS/$file" ]; then
    log "have $(basename "$file")"; return 0
  fi
  log "fetching $(basename "$file")"
  local out
  if ! out=$("$HF_BIN" download "$repo" "$file" --local-dir "$MODELS" 2>&1); then
    log "FAILED $file"
    echo "$out" | tail -n 4 | sed 's/^/[provision]   /'
    return 1
  fi
}

REPO="${CM_HF_REPO:-Comfy-Org/MiniMax-H3}"

# The DiT that fits THIS card. The client asks for a prioritised list of GPUs
# because the good ones are scarce, so the card is not known until we have it —
# and a 66 GB bf16 model on a 48 GB card does not load. The pod is the only
# party that knows what it got, so it chooses here and the client reads back
# what landed.
VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 || echo 0)
VRAM_GB=$(( ${VRAM_MB:-0} / 1024 ))
log "GPU reports ${VRAM_GB} GB"
if [ "$VRAM_GB" -ge 80 ]; then
  DIT_FILE="diffusion_models/minimax_h3_ref2va_bf16.safetensors"          # 66.3 GB
  log "tier: bf16 — nothing quantised anywhere in the path"
elif [ "$VRAM_GB" -ge 44 ]; then
  # int8 ConvRot from the same official repo, not a third-party GGUF: 34 GB,
  # and the only quantisation step between it and bf16.
  DIT_FILE="diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors"  # 34.0 GB
  log "tier: int8 — bf16 needs 66 GB and this card has ${VRAM_GB}"
else
  log "only ${VRAM_GB} GB: below the quality floor this target exists for. Refusing."
  exit 1
fi

fetch "$REPO" "$DIT_FILE" & DIT=$!
# The real text encoder. Locally this is a 4B model plus a fitted linear
# projection into the 32B conditioning space — cos 0.82, which is good, and is
# an approximation. Here there is none.
fetch "$REPO" "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors" & CLIP=$!
fetch "$REPO" "vae/minimax_h3_video_vae_fp16.safetensors" & VVAE=$!
# fp32, not fp16: the audio VAE at half precision loses sync, which shows up as
# foley drifting against the picture rather than as an error.
fetch "$REPO" "vae/minimax_h3_audio_vae_fp32.safetensors" & AVAE=$!

FAILED=0
for pid in $DIT $CLIP $VVAE $AVAE; do wait "$pid" || FAILED=1; done
[ "$FAILED" -eq 0 ] || { log "a weight failed to download — refusing to start"; exit 1; }

# --- the other ComfyUI stages ----------------------------------------------
#
# One rental covers images, clips and music, so the pod needs their models too.
# The client writes /workspace/stage_weights.json listing only the stages this
# run will actually use, because pulling the image and music models for a run
# that renders neither is minutes of billed download for nothing.
#
# Each entry carries both the path in the repo and the path ComfyUI expects:
# MiniMax-H3 and Krea-2 store files at the models root, the ACE repo puts
# everything under split_files/, and assuming one convention 404s the other.
# Uploaded alongside provision.sh, so it lands where that landed.
STAGE_MANIFEST=/root/stage_weights.json
if [ -s "$STAGE_MANIFEST" ]; then
  log "fetching weights for the other ComfyUI stages"
  python3 - "$STAGE_MANIFEST" "$MODELS" "$HF_BIN" <<'PYSTAGE'
import json, subprocess, sys
from pathlib import Path

manifest, models, hf = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
entries = json.loads(Path(manifest).read_text())

# One listing per repo, so a filename that has moved says what IS there instead
# of failing as an indistinguishable 404 after the download starts.
listings: dict[str, set[str]] = {}
def listing(repo: str) -> set[str]:
    if repo not in listings:
        out = subprocess.run(
            [hf, "download", repo, "--repo-type", "model", "--quiet",
             "--dry-run"],
            capture_output=True, text=True,
        )
        names = set()
        for line in (out.stdout or "").splitlines():
            line = line.strip()
            if line.endswith((".safetensors", ".gguf", ".pt", ".ckpt")):
                names.add(line.split()[-1])
        listings[repo] = names
    return listings[repo]

failed = []
for e in entries:
    dest = models / e["dest"]
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[provision] have {dest.name}", flush=True)
        continue
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[provision] fetching {e['file']} from {e['repo']}", flush=True)
    out = subprocess.run(
        [hf, "download", e["repo"], e["file"], "--local-dir", str(models)],
        capture_output=True, text=True,
    )
    if out.returncode != 0:
        known = listing(e["repo"])
        near = [n for n in known if Path(n).name.split("-")[0][:6] in e["file"]]
        print(f"[provision] FAILED {e['file']}", flush=True)
        for line in (out.stderr or out.stdout or "").strip().splitlines()[-3:]:
            print(f"[provision]   {line}", flush=True)
        if near:
            print(f"[provision]   repo has: {sorted(near)[:6]}", flush=True)
        failed.append(e["file"])
        continue
    # The repo path and ComfyUI's path are not always the same one.
    landed = models / e["file"]
    if landed != dest and landed.exists():
        landed.replace(dest)
        print(f"[provision]   -> {e['dest']}", flush=True)

if failed:
    print(f"[provision] {len(failed)} stage weight(s) failed", flush=True)
    sys.exit(1)
PYSTAGE
  if [ $? -ne 0 ]; then
    log "a stage weight failed — refusing to start"
    exit 1
  fi
fi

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

mark ready
log "starting ComfyUI (idle limit ${IDLE_MINUTES}m, hard limit ${MAX_HOURS}h)"
cd "$COMFY_DIR"
CM_IDLE_MINUTES="$IDLE_MINUTES" CM_MAX_HOURS="$MAX_HOURS" nohup /usr/local/bin/cm-watchdog \
  >/var/log/cm-watchdog.log 2>&1 &
# Comfy Kitchen attention is OFF. It is reported to match SageAttention and to
# beat PyTorch attention badly on older cards, but measured here it lost: the
# same beat, same 20 steps, took 16.4 min with it against 11.1 and 12.0 min
# without, on three RTX PRO 6000 Blackwells. Torch 2.9's own kernels are
# already fast on this card, so the backend has nothing to win back.
# CM_CK_ATTENTION=1 turns it on again if that changes.
CK_FLAG=""
if [ "${CM_CK_ATTENTION:-0}" = "1" ] && \
   grep -q "use-ck-attention" "$COMFY_DIR/comfy/cli_args.py" 2>/dev/null; then
  CK_FLAG="--use-ck-attention"
  log "starting ComfyUI with Comfy Kitchen attention"
fi
exec python main.py --listen 127.0.0.1 --port 8188 --disable-auto-launch $CK_FLAG
