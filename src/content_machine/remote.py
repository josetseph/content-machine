"""Renting a GPU for a run, and reliably giving it back.

The pipeline talks to ComfyUI over HTTP and reads its address from config, so
running on a rented box is a tunnel and a config value rather than a rewrite.
Everything hard about this is lifecycle, and specifically the giving-back.

**The failure that costs money is an orphaned pod.** A laptop sleeps, wifi
drops, a process is killed — and a client-side ``finally:`` never runs while the
GPU bills all night. So teardown is defended twice, and neither defence trusts
the other:

* client side, a context manager plus signal handlers, which terminates the pod
  outright and is what normally happens;
* pod side, a watchdog that exits the container when ComfyUI has had an empty
  queue for long enough, which is what happens when the client is gone.

The watchdog deliberately does not hold an API key. A key that can delete pods
is a key that can delete every pod, and putting one on a rented machine to solve
a problem the client already solves is a bad trade. Exiting the container stops
the GPU charge; the pod is then a cheap husk until something reaps it.

**No network volume.** Weights are pulled on boot, which costs about twelve
minutes and removes the datacenter lock — worth far more than the storage,
because a volume pins you to one region and the good GPUs read "Low" in all of
them. Outputs never accumulate here either: ``video_client._harvest`` already
copies each clip as it lands, so a pod that dies at clip twelve has already
delivered eleven.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from content_machine.config import load_config
from content_machine.progress import current_reporter

REST = "https://rest.runpod.io/v1"


class RemoteError(RuntimeError):
    """Anything that should stop a run rather than be retried blindly."""


class BudgetExceeded(RemoteError):
    """This rental ran out of time with work still to do.

    Not a failure: every finished artifact is stamped on disk before this is
    raised, so the answer is another rental, not a re-render.
    """


# --- config ----------------------------------------------------------------


def runpod_cfg() -> dict[str, Any]:
    return (load_config().get("runpod") or {})


def api_key() -> str:
    key = os.environ.get("RUNPOD_API_KEY", "").strip()
    if not key:
        raise RemoteError(
            "RUNPOD_API_KEY is not set. Put it in .env at the repo root "
            "(already gitignored) — see docs/remote.md."
        )
    return key


# Anything but urllib's default. See the header comment in _api.
USER_AGENT = "content-machine/1.0 (+https://github.com/josetseph/content-machine)"


def _api(method: str, path: str, body: dict | None = None, timeout: float = 60.0) -> Any:
    req = urllib.request.Request(
        f"{REST}{path}",
        method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={
            "Authorization": f"Bearer {api_key()}",
            "Content-Type": "application/json",
            # Cloudflare sits in front of RunPod's API and blocks urllib's
            # default signature outright — "Python-urllib/3.14" returns 403
            # with code 1010 ("browser signature banned") on every route,
            # while any other User-Agent on the same key returns 200. It
            # started mid-session, so the rules changed under a client that
            # had been working all day, and it reads as an auth or rate-limit
            # failure when it is neither.
            "User-Agent": USER_AGENT,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode()[:400]
        raise RemoteError(f"RunPod {method} {path} failed ({exc.code}): {detail}") from exc
    except urllib.error.URLError as exc:
        raise RemoteError(f"Could not reach RunPod: {exc.reason}") from exc
    return json.loads(raw) if raw.strip() else None


# --- pods ------------------------------------------------------------------


@dataclass
class Pod:
    id: str
    name: str
    raw: dict[str, Any]

    @property
    def status(self) -> str:
        return str(self.raw.get("desiredStatus") or self.raw.get("status") or "?")

    @property
    def cost_per_hr(self) -> float:
        """What this pod actually bills, from RunPod rather than from memory.

        The API returns it on every pod, so there is no reason for the hourly
        rate to ever be an estimate — and estimating it is how a run gets
        described as costing "$2 to $3 an hour" when the dashboard says $2.12.
        """
        try:
            return float(self.raw.get("costPerHr") or 0.0)
        except (TypeError, ValueError):
            return 0.0

    @property
    def gpu(self) -> str:
        return str(self.raw.get("machine", {}).get("gpuTypeId") or self.raw.get("gpuTypeId") or "?")

    def ssh(self) -> tuple[str, int] | None:
        """Public host and port for port 22, once RunPod has assigned one.

        ``portMappings`` is documented as an object — ``{"22": 10341}`` — not a
        list of records. Iterating it yields its keys, which are strings, so a
        list-shaped reader does not fail on the wrong type at the top: it fails
        with an AttributeError several frames down, after the pod is already
        rented. The list form is still tolerated in case the shape ever changes.
        """
        ip = self.raw.get("publicIp")
        ports = self.raw.get("portMappings")
        if isinstance(ports, dict):
            public = ports.get("22") or ports.get(22)
            if ip and public:
                return str(ip), int(public)
            return None
        if isinstance(ports, list):
            for entry in ports:
                if not isinstance(entry, dict):
                    continue
                if str(entry.get("privatePort")) == "22" and entry.get("publicPort"):
                    return str(entry.get("ip") or ip), int(entry["publicPort"])
        return None


def list_pods() -> list[Pod]:
    data = _api("GET", "/pods") or []
    return [Pod(id=p["id"], name=p.get("name", "?"), raw=p) for p in data]


def get_pod(pod_id: str) -> Pod:
    p = _api("GET", f"/pods/{pod_id}")
    return Pod(id=p["id"], name=p.get("name", "?"), raw=p)


def create_pod(name: str | None = None) -> Pod:
    """Rent a GPU, preferring the best card configured and falling back down.

    ``gpuTypeIds`` is a prioritised list rather than one id because every card
    worth using reads "Low" stock: naming one is how a run fails at the point of
    starting. Without a network volume there is no datacenter lock either, so
    the fallback can cross regions.
    """
    cfg = runpod_cfg()
    gpus = list(cfg.get("gpu_types") or [])
    if not gpus:
        raise RemoteError("runpod.gpu_types is empty — nothing to rent.")

    body: dict[str, Any] = {
        "name": name or str(cfg.get("pod_name") or "content-machine"),
        "imageName": str(cfg.get("image") or "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"),
        "gpuTypeIds": gpus,
        "gpuTypePriority": "availability",
        "cloudType": str(cfg.get("cloud_type") or "SECURE"),
        "gpuCount": 1,
        # Weights land here, so it has to hold them plus ComfyUI plus headroom.
        "containerDiskInGb": int(cfg.get("container_disk_gb") or 200),
        "volumeInGb": 0,
        "ports": ["8188/http", "22/tcp"],
        "env": {
            # The pod-side backstop. No API key: it exits the container rather
            # than deleting the pod, which stops the GPU charge without putting
            # a key that can delete every pod onto a rented machine.
            "CM_IDLE_MINUTES": str(cfg.get("idle_shutdown_minutes") or 20),
            "CM_MAX_HOURS": str(cfg.get("max_hours") or 12),
        },
        "supportPublicIp": True,
    }
    if cfg.get("data_center_ids"):
        body["dataCenterIds"] = list(cfg["data_center_ids"])

    reporter = current_reporter()
    reporter.log(f"  Renting a GPU (preferring {gpus[0]})…")
    p = _api("POST", "/pods", body)
    pod = Pod(id=p["id"], name=p.get("name", "?"), raw=p)
    rate = pod.cost_per_hr
    price = f", ${rate:.2f}/hr" if rate else ""
    reporter.log(f"  pod {pod.id} created ({pod.gpu}{price})")
    return pod


def terminate(pod_id: str) -> None:
    """Delete the pod. Without a network volume this destroys everything on it.

    Deliberately tolerant: a pod that is already gone is the desired state, and
    raising here would mask whatever error was being cleaned up after.
    """
    # Three tries over ~30s. One attempt orphaned a pod during a network blip:
    # the DELETE failed, the process moved on, and the pod billed until its
    # watchdog stopped it. This is the one path where giving up costs money.
    for attempt in range(3):
        try:
            _api("DELETE", f"/pods/{pod_id}")
            current_reporter().log(f"  pod {pod_id} terminated")
            return
        except RemoteError as exc:
            last = exc
            if attempt < 2:
                time.sleep(5 * (attempt + 1))
    current_reporter().log(
        f"  (could not terminate {pod_id} after 3 tries: {last}) — it is "
        "still billing; run: content-machine remote down --all"
    )


def wait_running(pod_id: str, timeout: float = 900.0) -> Pod:
    """Block until RunPod reports the pod running and has published an SSH port."""
    reporter = current_reporter()
    deadline = time.time() + timeout
    last = ""
    while time.time() < deadline:
        pod = get_pod(pod_id)
        if pod.status != last:
            reporter.log(f"    pod {pod.id}: {pod.status}")
            last = pod.status
        if pod.status.upper() == "RUNNING" and pod.ssh():
            return pod
        time.sleep(10)
    raise RemoteError(
        f"Pod {pod_id} was not running within {timeout / 60:.0f} min. "
        "It is still rented — run: content-machine remote down"
    )


# --- reaching it -----------------------------------------------------------


def _ssh_key() -> Path:
    raw = os.environ.get("RUNPOD_SSH_PRIVATE_KEY", "").strip()
    if not raw:
        raise RemoteError("RUNPOD_SSH_PRIVATE_KEY is not set in .env.")
    key = Path(raw).expanduser()
    if not key.is_file():
        raise RemoteError(f"SSH private key not found: {key}")
    return key


@contextmanager
def tunnel(pod: Pod, local_port: int | None = None) -> Iterator[int]:
    """Forward ComfyUI to localhost for the life of the block.

    Tunnelled rather than reached at the pod's public proxy URL because ComfyUI
    has no authentication of any kind — its public URL is an open
    remote-execution endpoint for anyone who finds it. This way the client keeps
    talking to 127.0.0.1 and nothing downstream changes.
    """
    # NOT 8188. Local ComfyUI listens there, and a tunnel that loses the race
    # for it leaves the client happily talking to the wrong machine — one
    # without the bf16 weights this target exists to use.
    local_port = int(local_port or runpod_cfg().get("tunnel_port") or 8189)
    endpoint = pod.ssh()
    if endpoint is None:
        raise RemoteError(f"Pod {pod.id} has no SSH port yet.")
    host, port = endpoint
    cmd = [
        "ssh", "-N",
        "-i", str(_ssh_key()),
        "-p", str(port),
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ExitOnForwardFailure=yes",
        "-o", "ServerAliveInterval=30",
        "-L", f"{local_port}:127.0.0.1:8188",
        f"root@{host}",
    ]
    current_reporter().log(f"  tunnelling {host}:{port} → 127.0.0.1:{local_port}")
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    before = (os.environ.get("COMFY_HOST"), os.environ.get("COMFY_PORT"))
    os.environ["COMFY_HOST"] = "127.0.0.1"
    os.environ["COMFY_PORT"] = str(local_port)
    try:
        yield local_port
    finally:
        for key, value in zip(("COMFY_HOST", "COMFY_PORT"), before):
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def _ssh_base(pod: Pod) -> list[str]:
    endpoint = pod.ssh()
    if endpoint is None:
        raise RemoteError(f"Pod {pod.id} has no SSH port yet.")
    host, port = endpoint
    return [
        "-i", str(_ssh_key()),
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ConnectTimeout=20",
        "-p", str(port), f"root@{host}",
    ]


def _stage_manifest() -> list[dict[str, str]]:
    """Weights for the non-video ComfyUI stages this run will actually use.

    Only the stages that will run: pulling the image and music models for a run
    that renders neither is minutes of billed download for nothing. A stage is
    included when it is enabled, because on a remote target every enabled
    ComfyUI stage runs inside the one rental.
    """
    from content_machine.config import load_config

    cfg = load_config()
    weights = (runpod_cfg().get("stage_weights") or {})
    wanted: list[str] = []

    video = (cfg.get("video") or {})
    if str(video.get("motion_mode") or "").lower() != "none":
        wanted.append("images")
    if (cfg.get("music") or {}).get("enabled", True):
        wanted.append("music")

    out: list[dict[str, str]] = []
    for stage in wanted:
        for entry in weights.get(stage) or []:
            if not all(k in entry for k in ("repo", "file", "dest")):
                raise RemoteError(
                    f"runpod.stage_weights.{stage} entries need repo, file and "
                    f"dest — the repo path and ComfyUI's path are not always "
                    f"the same one. Got: {entry}"
                )
            out.append({**{k: str(v) for k, v in entry.items()}, "stage": stage})
    return out


def verify_stage_weights(manifest: list[dict[str, str]] | None = None) -> None:
    """Check every wanted file exists in its repo, before anything is rented.

    A wrong path is otherwise found on the pod, after the GPU is billing and
    several minutes of other downloads have run — and it presents as a 404,
    which looks the same as a network problem. This is one HTTP call per repo
    and it happens on this machine, so a typo costs a second instead of a pod.

    Silent when the check itself cannot run: being offline is not evidence that
    a filename is wrong, and refusing to rent over it would be worse.
    """
    entries = _stage_manifest() if manifest is None else manifest
    if not entries:
        return
    wanted: dict[str, list[str]] = {}
    for e in entries:
        wanted.setdefault(e["repo"], []).append(e["file"])

    missing: list[str] = []
    for repo, files in wanted.items():
        try:
            with urllib.request.urlopen(
                f"https://huggingface.co/api/models/{repo}", timeout=30
            ) as resp:
                data = json.loads(resp.read().decode())
        except Exception:
            return  # cannot check; not evidence of a problem
        have = {s.get("rfilename") for s in data.get("siblings", [])}
        missing += [f"{repo}/{f}" for f in files if f not in have]

    if missing:
        raise RemoteError(
            "These weights are not in their repositories, so provisioning would "
            "fail on the pod after it started billing:\n  "
            + "\n  ".join(missing)
            + "\nFix runpod.stage_weights in config/default.yaml."
        )


def provision(pod: Pod) -> None:
    """Copy the provisioning script onto the pod and start it.

    This is the step that turns a bare PyTorch image into something that can
    render: it installs ComfyUI and the one custom pack the remote graph needs,
    then pulls the weights. Nothing runs it for us — the pod boots the image and
    waits — so leaving it undelivered means renting a GPU and watching it idle
    until a timeout that says nothing about why.

    Started detached: the script ends by exec'ing ComfyUI in the foreground, so
    a synchronous run would never return. Its output goes to a log the client
    can read back, which is how a failed download becomes a message instead of a
    forty-minute silence.
    """
    script = Path(__file__).resolve().parents[2] / "scripts" / "provision_pod.sh"
    if not script.is_file():
        raise RemoteError(f"Provisioning script not found: {script}")
    endpoint = pod.ssh()
    if endpoint is None:
        raise RemoteError(f"Pod {pod.id} has no SSH port yet.")
    host, port = endpoint
    reporter = current_reporter()

    reporter.log("  uploading the provisioning script…")
    uploads = [(script, "/root/provision.sh")]
    manifest = _stage_manifest()
    tmp: Path | None = None
    if manifest:
        import tempfile

        tmp = Path(tempfile.mkdtemp()) / "stage_weights.json"
        tmp.write_text(json.dumps(manifest, indent=2))
        uploads.append((tmp, "/root/stage_weights.json"))
        kinds = ", ".join(sorted({e["stage"] for e in manifest}))
        reporter.log(f"    plus weights for: {kinds}")

    # One call per file, each to the name it must land under. Sending them all
    # to a directory instead put the script at /root/provision_pod.sh while the
    # launcher ran /root/provision.sh, so nothing started and the pod idled
    # until the state-file check gave up on it.
    for src, dest in uploads:
        scp = subprocess.run(
            ["scp", "-i", str(_ssh_key()), "-P", str(port),
             "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
             "-o", "ConnectTimeout=20",
             str(src), f"root@{host}:{dest}"],
            capture_output=True, text=True, timeout=600,
        )
        if scp.returncode != 0:
            raise RemoteError(
                f"Could not upload {Path(src).name} to {dest}: "
                f"{scp.stderr.strip()[:300]}"
            )

    cfg = runpod_cfg()
    env = (
        f"CM_IDLE_MINUTES={int(cfg.get('idle_shutdown_minutes') or 20)} "
        f"CM_MAX_HOURS={int(cfg.get('max_hours') or 12)}"
    )
    # Launched without waiting for ssh to return. Backgrounding inside the
    # remote command does not help: `&` binds to the whole `chmod && …` list,
    # and ssh holds the channel open regardless of setsid or redirections. Two
    # runs died on that — one after downloading 63 GB — with the pod working
    # perfectly and the client killing it on a timeout.
    #
    # So the launch is fire-and-forget, and "did it start?" is answered by the
    # state file the script writes rather than by ssh's exit.
    subprocess.Popen(
        ["ssh", "-n", *_ssh_base(pod),
         f"chmod +x /root/provision.sh && {env} setsid /root/provision.sh "
         "< /dev/null > /var/log/cm-provision.log 2>&1"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    deadline = time.time() + 180
    while time.time() < deadline:
        time.sleep(10)
        try:
            probe = subprocess.run(
                ["ssh", "-n", *_ssh_base(pod),
                 "cat /workspace/.provision-state 2>/dev/null || echo none"],
                capture_output=True, text=True, timeout=45,
            )
            state = (probe.stdout or "").strip()
        except Exception:  # noqa: BLE001 - a flaky probe is not a failure
            continue
        if state.startswith("failed"):
            log = provision_log(pod)
            # Scarcity pushes the rental down a list that crosses architectures,
            # so the card we get may be one this image's torch has no kernels
            # for. That is a fact about the machine, not the run: give it back
            # and try another, exactly as with a slow link.
            if "cannot drive this GPU" in log or "no kernels for" in log:
                raise UnusableGpuError(
                    "This machine's GPU is not one the image can drive. "
                    "Renting a different one."
                )
            raise RemoteError(
                f"Provisioning failed immediately ({state}).\n{log}"
            )
        if state and state != "none":
            break
    else:
        raise RemoteError(
            "Provisioning never started — the pod accepted the script but "
            f"nothing wrote a state file.\n{provision_log(pod)}"
        )
    reporter.log("  provisioning started (ComfyUI + ~117 GB of weights)")


def provisioning_alive(pod: Pod) -> bool:
    """Whether the provisioning script is still running on the pod.

    Waiting on ComfyUI alone cannot tell the difference between "still pulling
    117 GB" and "died twenty minutes ago", and the timeout that eventually
    resolves it is forty minutes of a rented GPU. The script exits on failure,
    so its absence is the answer.
    """
    try:
        out = subprocess.run(
            ["ssh", *_ssh_base(pod), "cat /workspace/.provision-state 2>/dev/null || echo running"],
            capture_output=True, text=True, timeout=45,
        )
        state = (out.stdout or "").strip()
        # A state file rather than pgrep: the client asks over ssh, and the sshd
        # process carrying "pgrep -f provision.sh" has that string in its own
        # command line — so the check matched itself and always said alive,
        # which is the least useful possible answer from a liveness check.
        return not state.startswith("failed")
    except Exception:  # noqa: BLE001 - a flaky check must not end a good run
        return True


def provision_log(pod: Pod, lines: int = 25) -> str:
    """The tail of the pod's provisioning log, for when something went wrong."""
    try:
        out = subprocess.run(
            ["ssh", *_ssh_base(pod), f"tail -n {int(lines)} /var/log/cm-provision.log"],
            capture_output=True, text=True, timeout=60,
        )
        return (out.stdout or out.stderr or "").strip()
    except Exception as exc:  # noqa: BLE001 - diagnostics must not raise
        return f"(could not read the provisioning log: {exc})"


# A pod whose link is this slow is not worth provisioning: the work is the same
# on every machine, so the only thing being bought is download time.
_SLOW_LINK_AFTER = 300.0   # seconds before judging — early rates are noisy
_SLOW_LINK_TRIES = 3       # machines to try before concluding it is not the pod
# Default floor. Overridable as runpod.min_link_mb_s, which the give-up
# message has always told people to raise — while nothing read it, so the only
# mention of the setting in the whole codebase was the advice to change it.
_SLOW_LINK_MB_S = 25.0


def slow_link_floor() -> float:
    """MB/s below which a pod is handed back, from config."""
    try:
        return float(runpod_cfg().get("min_link_mb_s", _SLOW_LINK_MB_S))
    except (TypeError, ValueError):
        return _SLOW_LINK_MB_S
# Below this, `models/` holds setup scaffolding rather than weights, and
# dividing it by elapsed time measures how long pip took, not the link.
_WEIGHTS_STARTED_MB = 2048.0


class SlowPodError(RemoteError):
    """The pod works; its network does not. Rent another rather than wait."""


class UnusableGpuError(RemoteError):
    """The machine is fine; this image cannot drive its GPU. Rent another."""


def _download_rate(pod: Pod, elapsed: float) -> float | None:
    """MB/s of weights landing on the pod so far. None if it cannot be read."""
    endpoint = pod.ssh()
    if endpoint is None or elapsed <= 0:
        return None
    host, port = endpoint
    try:
        out = subprocess.run(
            ["ssh", "-i", str(_ssh_key()), "-p", str(port),
             "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
             "-o", "ConnectTimeout=15",
             f"root@{host}", "du -sm /workspace/ComfyUI/models 2>/dev/null | cut -f1"],
            capture_output=True, text=True, timeout=60,
        )
        raw = (out.stdout or "").strip()
        megabytes = float(raw.splitlines()[0])
    except (subprocess.SubprocessError, OSError, ValueError, IndexError):
        return None
    if megabytes < _WEIGHTS_STARTED_MB:
        # The weights download has not begun, so there is no link speed to
        # measure yet. Provisioning installs ComfyUI's Python packages first,
        # and on a pod whose pip runs at 4 MB/s that takes longer than the
        # five minutes before this check starts judging — leaving `models/`
        # holding about 1 MB of scaffolding.
        #
        # Reading that as throughput condemned three healthy Blackwells in a
        # row: 1 MB over 300 s is 0.003 MB/s, far under the floor, so each was
        # rented, measured mid-pip, declared too slow and given back. An
        # earlier version of this returned 0 for a directory that did not
        # exist yet; this is the same mistake one stage later, and the reason
        # the gate is now a size rather than a mere non-zero.
        return None
    return megabytes / elapsed


def wait_comfy(port: int | None = None, timeout: float = 2400.0, pod: Pod | None = None) -> None:
    """Block until ComfyUI answers. Long, because provisioning pulls the weights."""
    port = int(port or os.environ.get("COMFY_PORT") or 8189)
    reporter = current_reporter()
    deadline = time.time() + timeout
    started = time.time()
    told = False
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/system_stats", timeout=10
            ):
                reporter.log(f"  ComfyUI up after {(time.time() - started) / 60:.1f} min")
                return
        except Exception:
            if not told:
                reporter.log("    waiting for provisioning (weights are ~117 GB)…")
                told = True
            time.sleep(15)
            # Fail as soon as provisioning stops, rather than serving out the
            # full timeout against a pod that has already given up.
            if pod is not None and time.time() - started > 90 and not provisioning_alive(pod):
                raise RemoteError(
                    "Provisioning exited without starting ComfyUI.\n"
                    f"Last lines from the pod:\n{provision_log(pod)}\n"
                    "The pod is being released; nothing is left billing."
                )
            # Measured across four pods doing identical work: 577, 90, 90 and
            # 10 MB/s. The slow one would have taken 3.7 h to pull 135 GB —
            # about $7.75 of billed time before a frame rendered, against $0.15
            # for the fast one. The card is fine; the link is not, and no amount
            # of waiting fixes a link. Give it back and rent another.
            if pod is not None and time.time() - started > _SLOW_LINK_AFTER:
                rate = _download_rate(pod, time.time() - started)
                floor = slow_link_floor()
                if rate is not None and rate < floor:
                    # Two decimals below 1 MB/s. "%.0f" printed every slow
                    # link as a flat "0 MB/s", which is indistinguishable from
                    # the probe reading nothing at all — and that ambiguity
                    # sent one investigation after a measurement bug when the
                    # link really was crawling.
                    shown = f"{rate:.2f}" if rate < 1 else f"{rate:.0f}"
                    raise SlowPodError(
                        f"This pod is pulling weights at {shown} MB/s, against "
                        f"a {floor:.0f} MB/s floor. At that rate provisioning "
                        "alone costs hours of billed time. Renting a "
                        "different machine."
                    )
    detail = provision_log(pod) if pod is not None else ""
    raise RemoteError(
        f"ComfyUI did not answer within {timeout / 60:.0f} min.\n"
        + (f"Last lines from the pod:\n{detail}\n" if detail else "")
        + "The pod is being released; nothing is left billing."
    )


# --- the whole lifecycle ---------------------------------------------------


@contextmanager
def rented_gpu(keep: bool = False) -> Iterator[Pod]:
    """Rent, tunnel, yield, and give back — including when something goes wrong.

    Signal handlers are installed for the duration because Ctrl-C is the most
    likely way a long render ends, and the default handler would leave the pod
    running. ``keep`` skips teardown for debugging, and says so loudly, because
    an unterminated pod that nobody remembers is the expensive mistake.
    """
    global _RENTAL_STARTED
    pod = create_pod()
    _RENTAL_STARTED = time.time()
    previous: dict[int, Any] = {}
    torn_down = False

    def _teardown(*_a) -> None:
        nonlocal torn_down
        if torn_down:
            return
        torn_down = True
        if keep:
            current_reporter().log(
                f"  KEEPING pod {pod.id} — it is billing until you run: "
                "content-machine remote down"
            )
        else:
            terminate(pod.id)

    def _on_signal(signum, frame):
        _teardown()
        prev = previous.get(signum)
        if callable(prev):
            prev(signum, frame)
        else:
            raise KeyboardInterrupt

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        try:
            previous[sig] = signal.getsignal(sig)
            signal.signal(sig, _on_signal)
        except (ValueError, OSError):  # not the main thread
            pass
    try:
        running = wait_running(pod.id)
        global _ACTIVE_POD
        _ACTIVE_POD = running
        provision(running)
        with tunnel(running):
            wait_comfy(pod=running)
            adopt_weights()
            verify_nodes()
            yield running
    finally:
        _ACTIVE_POD = None
        _RENTAL_STARTED = None
        for sig, prev in previous.items():
            try:
                signal.signal(sig, prev)
            except (ValueError, OSError):
                pass
        _teardown()


@contextmanager
def gpu_session(keep: bool = False) -> Iterator[Any]:
    """Hold one pod for a whole run, or do nothing at all.

    Three stages need ComfyUI — images, clips, music — and they are consecutive.
    Renting per stage would pay provisioning three times (117 GB, and several
    minutes of billed GPU each) to do work that one rental covers. So the run
    opens the session once and every stage inside it reuses the pod.

    A no-op when the target is local, and a no-op when a pod is already up, so
    a stage that rents for itself when run alone from the CLI does not rent a
    second one when the pipeline has already provided it.
    """
    from content_machine.targets import active_target

    if not active_target().remote or active_pod() is not None:
        yield active_pod()
        return
    if not have_ssh():
        raise RuntimeError("ssh is not on PATH, and the ComfyUI tunnel needs it.")
    verify_stage_weights()
    # A pod with a slow link is given back and another rented. The work is
    # identical on every machine, so waiting out a 10 MB/s link buys nothing but
    # billed hours. Bounded, because "rent another" against a datacentre-wide
    # problem is just spending money in a loop.
    for attempt in range(1, _SLOW_LINK_TRIES + 1):
        try:
            with rented_gpu(keep=keep) as pod:
                yield pod
            return
        except (SlowPodError, UnusableGpuError) as exc:
            if attempt == _SLOW_LINK_TRIES:
                raise RemoteError(
                    f"{exc} Gave up after {attempt} machines — the slowness is "
                    "not this pod, so try later or raise runpod.min_link_mb_s."
                ) from exc
            current_reporter().log(f"  {exc}")


def verify_nodes(workflows: "list[Path] | None" = None, port: int | None = None) -> None:
    """Every node type our workflows use must exist on the pod.

    Weights were checked before renting; node types were not, and the pod runs a
    fresh ComfyUI with only the custom packs provisioning installs. One run
    downloaded 135 GB, came up, and failed the first image on
    missing_node_type — twenty-four minutes of billing to learn that a workflow
    referenced a custom pack that was never installed there.

    Reported, not enforced. This began as a hard check and refused two healthy
    pods in a row: the files name UnetLoaderGGUF and ClipProjLoader, and the
    client replaces the first and omits the second on a remote target, so
    neither is ever sent. Checking files against a workflow that is rebuilt per
    target will keep producing that answer, and a false positive here throws
    away twenty minutes of provisioning.

    A genuinely missing node still fails, at the first prompt, seconds after
    this runs — so the cost of not enforcing is small and the cost of enforcing
    wrongly is not. The list is worth printing because it is the first place to
    look when that happens.
    """
    import json as _json
    import glob

    port = int(port or os.environ.get("COMFY_PORT") or 8189)
    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/object_info", timeout=60
        ) as resp:
            available = set(_json.loads(resp.read().decode()))
    except Exception:
        return  # cannot ask; not evidence of a problem

    files = workflows or [Path(f) for f in glob.glob("comfy-ui/*.json")]
    missing: dict[str, set[str]] = {}
    for f in files:
        try:
            wf = _json.loads(Path(f).read_text())
        except (OSError, ValueError):
            continue
        for node in (wf.values() if isinstance(wf, dict) else []):
            if not isinstance(node, dict):
                continue
            ct = node.get("class_type")
            if not ct or ct in available:
                continue
            # A node that declares `unet_name` has its loader class chosen at
            # run time, not taken from the file: krea2 through
            # _apply_unet_override and MiniMax through CM_UNET_LOADER, both of
            # which select UNETLoader on a remote target. The file still says
            # UnetLoaderGGUF, so checking the file reports a node that is never
            # sent — which is how this check failed a healthy pod on its first
            # outing.
            if "unet_name" in (node.get("inputs") or {}):
                continue
            missing.setdefault(str(ct), set()).add(Path(f).name)

    if missing:
        lines = [f"{ct} (used by {', '.join(sorted(w))})" for ct, w in sorted(missing.items())]
        current_reporter().log(
            "  the pod does not have these node types, which matters only if a "
            "workflow actually sends them:\n    " + "\n    ".join(lines)
        )


def adopt_weights(port: int | None = None) -> tuple[str, str]:
    """Read back which DiT the pod actually downloaded, and use that one.

    The pod chooses its own tier, because the client asks for a prioritised list
    of GPUs — the good ones are scarce — and so does not know what it got until
    it has it. Assuming instead of asking is how a run loads a 66 GB bf16 model
    onto a 48 GB card: it rents, downloads for twelve minutes, and only then
    fails.

    ComfyUI enumerates what is on disk, so this is the pod telling us rather
    than the two sides sharing a guess.
    """
    port = int(port or os.environ.get("COMFY_PORT") or 8189)
    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/object_info/UNETLoader", timeout=30
        ) as resp:
            info = json.loads(resp.read().decode())
    except Exception as exc:
        raise RemoteError(f"Could not ask the pod what it downloaded: {exc}") from exc

    found: list[str] = []
    for spec in info.values():
        for kind in ("required", "optional"):
            entry = (spec.get("input", {}).get(kind) or {}).get("unet_name")
            if isinstance(entry, list) and entry and isinstance(entry[0], list):
                found = [str(x) for x in entry[0]]
    minimax = [f for f in found if "minimax" in f.lower()]
    if not minimax:
        raise RemoteError(
            "The pod has no MiniMax DiT — provisioning did not finish, or the "
            f"weights are under another name. Saw: {found[:8]}"
        )

    for tier in runpod_cfg().get("weight_tiers") or []:
        name = str(tier.get("unet") or "")
        if name in minimax:
            loader = str(tier.get("unet_loader") or "UNETLoader")
            os.environ["CM_UNET"] = name
            os.environ["CM_UNET_LOADER"] = loader
            current_reporter().log(f"  pod provisioned {name} ({loader})")
            return name, loader

    # Something is there but not a tier we know; use it rather than fail, and
    # say so, because the alternative is discarding a finished download.
    name = minimax[0]
    loader = "UnetLoaderGGUF" if name.endswith(".gguf") else "UNETLoader"
    os.environ["CM_UNET"] = name
    os.environ["CM_UNET_LOADER"] = loader
    current_reporter().log(f"  pod provisioned {name} — not a configured tier, using it anyway")
    return name, loader


# --- moving files to and from the pod ---------------------------------------
#
# The tunnel redirects ComfyUI's HTTP API, which is not the same as making its
# files reachable. Plates and voice tracks are inputs it must be able to open,
# and clips are outputs that only exist on the pod — so both directions need an
# explicit copy. Without this the graph queues, validates, and fails on every
# LoadImage.

_ACTIVE_POD: "Pod | None" = None

# When the current rental started billing, which is pod creation and not the
# moment ComfyUI answered — provisioning is billed too.
_RENTAL_STARTED: float | None = None


def session_seconds() -> float:
    """How long one rental works before it is handed back, 0 to never stop.

    Deliberately under the pod-side ``max_hours``: that ceiling kills the
    container wherever it happens to be, which loses the clip that was sampling
    and leaves the client polling a machine that no longer exists. Stopping
    first is the difference between a rental that ends and one that is cut off.
    """
    cfg = runpod_cfg()
    hours = cfg.get("session_hours")
    if hours is None:
        hours = float(cfg.get("max_hours") or 12) - 1.0
    return max(0.0, float(hours)) * 3600.0


def rental_elapsed() -> float | None:
    """Seconds billed on the current rental, or None if nothing is rented."""
    return None if _RENTAL_STARTED is None else time.time() - _RENTAL_STARTED


def check_budget() -> None:
    """Raise once this rental is out of time. Called from every polling wait.

    One check covers every stage because every stage that takes hours is
    waiting on a ComfyUI prompt, and that wait polls.
    """
    elapsed = rental_elapsed()
    budget = session_seconds()
    if elapsed is None or budget <= 0 or elapsed < budget:
        return
    raise BudgetExceeded(
        f"Rental reached its {budget / 3600:.1f} h budget after "
        f"{elapsed / 3600:.1f} h. Everything finished is stored and stamped."
    )


def active_pod() -> "Pod | None":
    """The pod this process is currently renting, if any."""
    return _ACTIVE_POD



def orphaned_pods() -> "list[Pod]":
    """Pods billing on the account that this process did not rent.

    A pod outlives its process whenever teardown cannot reach RunPod's API —
    and the case where that matters most is a network outage, which is exactly
    when the API is unreachable. One was left RUNNING that way.

    The pod-side watchdog does bound it: 20 idle minutes and the container
    stops. This is about knowing, not about rescue — twenty minutes of a rented
    Blackwell is real money, and finding out hours later is worse than being
    told now. Silent when the account cannot be read, because being offline is
    not evidence that a pod is running.
    """
    try:
        pods = list_pods()
    except Exception:  # noqa: BLE001 - never let a warning break a run
        return []
    mine = active_pod()
    mine_id = mine.id if mine is not None else None
    return [p for p in pods if p.id != mine_id and p.status.upper() == "RUNNING"]


def warn_about_orphans() -> list[str]:
    """Report pods left billing by an earlier run. Returns their ids."""
    orphans = orphaned_pods()
    if not orphans:
        return []
    reporter = current_reporter()
    reporter.log(
        f"  ⚠ {len(orphans)} pod(s) already billing on this account, rented by "
        "something other than this run:"
    )
    for pod in orphans:
        reporter.log(f"      {pod.id}  {pod.gpu}")
    reporter.log(
        "    If no other run owns them they are orphans — a teardown that "
        "could not reach the API. Release with: content-machine remote down "
        "--all"
    )
    return [p.id for p in orphans]
def comfy_root() -> str:
    return str(runpod_cfg().get("comfy_dir") or "/workspace/ComfyUI")


def push(pod: Pod, local: Path, remote_rel: str) -> str:
    """Copy a file into the pod's ComfyUI input directory. Returns its name there."""
    endpoint = pod.ssh()
    if endpoint is None:
        raise RemoteError(f"Pod {pod.id} has no SSH port yet.")
    host, port = endpoint
    dest = f"{comfy_root()}/input/{remote_rel}"
    subprocess.run(
        ["ssh", "-n", *_ssh_base(pod), f"mkdir -p {os.path.dirname(dest)!r}"],
        capture_output=True, text=True, timeout=60, check=True,
    )
    out = subprocess.run(
        ["scp", "-i", str(_ssh_key()), "-P", str(port),
         "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
         "-o", "ConnectTimeout=20", str(local), f"root@{host}:{dest}"],
        capture_output=True, text=True, timeout=600,
    )
    if out.returncode != 0:
        raise RemoteError(f"Could not upload {local.name}: {out.stderr.strip()[:200]}")
    return remote_rel


def pull(pod: Pod, remote_path: str, local: Path) -> Path | None:
    """Copy one file off the pod. ``None`` when it is not there."""
    endpoint = pod.ssh()
    if endpoint is None:
        raise RemoteError(f"Pod {pod.id} has no SSH port yet.")
    host, port = endpoint
    local.parent.mkdir(parents=True, exist_ok=True)
    out = subprocess.run(
        ["scp", "-i", str(_ssh_key()), "-P", str(port),
         "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
         "-o", "ConnectTimeout=20", f"root@{host}:{remote_path}", str(local)],
        capture_output=True, text=True, timeout=900,
    )
    return local if out.returncode == 0 and local.exists() else None


def newest_remote(pod: Pod, directory: str, stem: str) -> str | None:
    """Newest file matching ``stem_*`` in a directory on the pod.

    The local harvester cannot see the pod's disk, so "did this phase produce
    its artifact?" has to be asked over ssh.
    """
    out = subprocess.run(
        ["ssh", "-n", *_ssh_base(pod),
         f"ls -1t {directory}/{stem}_* 2>/dev/null | head -1"],
        capture_output=True, text=True, timeout=60,
    )
    found = (out.stdout or "").strip()
    return found or None


def status_lines() -> list[str]:
    """Every pod on the account, so a forgotten one is one command away."""
    pods = list_pods()
    if not pods:
        return ["No pods running. Nothing is billing."]
    out = ["Pods on this account (all of them are billing):"]
    for p in pods:
        out.append(f"  {p.id}  {p.status:<12}{p.gpu:<44}{p.name}")
    out.append("Terminate with: content-machine remote down [POD_ID]")
    return out


def have_ssh() -> bool:
    return shutil.which("ssh") is not None
