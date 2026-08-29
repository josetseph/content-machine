#!/usr/bin/env bash
# Poll the rented pod and the local run, and speak only when something changes
# or something is wrong. Silence here means "still working", which is only a
# safe meaning if every failure mode produces a line.
#
# Guards the meter directly: if the client is gone and a pod is not, that pod is
# orphaned and gets terminated.
set -uo pipefail
cd "$(dirname "$0")/.."
set -a; . ./.env; set +a

LAST=""
STALL=0
PREV_SIZE=0

emit() { echo "$*"; }

while true; do
  STATE=$(python3 - <<'PY' 2>/dev/null
import json, os, subprocess, urllib.request
key = os.environ["RUNPOD_API_KEY"]
req = urllib.request.Request("https://rest.runpod.io/v1/pods",
                             headers={"Authorization": f"Bearer {key}"})
try:
    pods = json.load(urllib.request.urlopen(req, timeout=25))
except Exception as exc:
    print(f"api-error|{exc}"); raise SystemExit
if not pods:
    print("no-pod|"); raise SystemExit
p = pods[0]
ip = p.get("publicIp"); port = (p.get("portMappings") or {}).get("22")
cost = p.get("costPerHr")
if not (ip and port):
    print(f"booting|{p['id']}|{cost}"); raise SystemExit
cmd = (
    # Every probe must emit exactly one line, always. A silent one shifts every
    # field after it, which is how "models runningMB, provision=000" happens —
    # and a misread field is a stall detector that cannot detect stalls.
    "s=$(du -sm /workspace/ComfyUI/models 2>/dev/null | cut -f1); echo ${s:-0}; "
    "cat /workspace/.provision-state 2>/dev/null || echo running; "
    "curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:8188/system_stats 2>/dev/null; echo; "
    "ls -1 /workspace/ComfyUI/output/cm/*/motion/clip_*.mp4 2>/dev/null | wc -l; "
    "e=$(grep -cE 'FAILED|cannot drive|refusing' /var/log/cm-provision.log 2>/dev/null); echo ${e:-0}; "
    "tail -n 1 /var/log/cm-provision.log 2>/dev/null | cut -c1-140"
)
try:
    r = subprocess.run(
        ["ssh", "-i", os.environ["RUNPOD_SSH_PRIVATE_KEY"], "-p", str(port),
         "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
         "-o", "ConnectTimeout=20", f"root@{ip}", cmd],
        capture_output=True, text=True, timeout=70)
    lines = [l.strip() for l in (r.stdout or "").splitlines()]
    lines += ["0"] * 6
    size, alive, http, clips, errs = lines[0], lines[1], lines[2], lines[3], lines[4]
    if not size.isdigit():
        print(f"ssh-error|{p['id']}|{cost}|probe misaligned: {lines[:5]}"); raise SystemExit
    tail = lines[5] if len(lines) > 5 else ""
    print(f"up|{p['id']}|{cost}|{size}|{alive}|{http}|{clips}|{errs}|{tail}")
except Exception as exc:
    print(f"ssh-error|{p['id']}|{cost}|{exc}")
PY
)
  KIND=${STATE%%|*}
  CLIENT=$(pgrep -f "content_machine.cli (run|generate-clips)" >/dev/null && echo yes || echo no)

  case "$KIND" in
    no-pod)
      [ "$LAST" != "no-pod" ] && emit "no pod running — nothing is billing"
      [ "$CLIENT" = "no" ] && { emit "run finished or stopped; watchdog exiting"; exit 0; }
      ;;
    api-error|ssh-error)
      emit "TRANSIENT: ${STATE#*|}"
      ;;
    booting)
      [ "$LAST" != "booting" ] && emit "pod booting…"
      ;;
    up)
      IFS='|' read -r _ pid cost size alive http clips errs tail <<<"$STATE"
      # Orphan: the thing paying for this is gone.
      if [ "$CLIENT" = "no" ]; then
        emit "ORPHANED POD $pid at \$$cost/hr — client is gone. Terminating."
        python3 -m content_machine.cli remote down --all >/dev/null 2>&1
        emit "terminated $pid"
        exit 0
      fi
      if [ "${errs:-0}" -gt 0 ] 2>/dev/null; then
        emit "ERRORS in provisioning on $pid: $tail"
      fi
      if [[ "$alive" == failed* ]] && [ "$http" != "200" ]; then
        emit "PROVISIONING DEAD on $pid and ComfyUI is not up: $tail"
      fi
      # Progress: growing download, or ComfyUI serving, or clips landing.
      NOW="$alive/$http/$clips"
      if [ "${size:-0}" -gt "$PREV_SIZE" ] 2>/dev/null; then
        STALL=0; PREV_SIZE=$size
      elif [ "$http" = "200" ]; then
        STALL=0
      else
        STALL=$((STALL + 1))
      fi
      if [ "$STALL" -ge 8 ]; then
        emit "STALLED on $pid: ${size}MB, comfy=$http, no progress in ~16 min — $tail"
        STALL=0
      fi
      if [ "$NOW" != "$LAST" ]; then
        emit "pod $pid \$$cost/hr — models ${size}MB, provision=$alive, comfy=$http, clips=$clips"
      fi
      LAST="$NOW"
      ;;
  esac
  [ "$KIND" = "no-pod" ] || [ "$KIND" = "booting" ] && LAST="$KIND"
  sleep 120
done
