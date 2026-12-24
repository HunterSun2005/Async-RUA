"""GPU and service readiness probes. Network requests are opt-in."""

import csv
import getpass
import json
import os
import re
import subprocess
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import ProxyHandler, Request, build_opener, urlopen

from .gpu_guard import GPU_FIELDS

_REPO_ROOT = str(Path(__file__).resolve().parents[2])


def eligible_for_release(checks, *, git_dirty):
    """A GPU override permits diagnostics but cannot certify a contaminated run."""
    return bool(
        checks.get("ok")
        and checks.get("contamination_flag") == "clean"
        and not checks.get("foreign_pids")
        and not git_dirty
    )


def _proc_info(pid: int) -> tuple[str, str, int | None]:
    """Best-effort (cmdline, cwd, ppid) from /proc on Linux; empty when unavailable."""
    base = Path("/proc") / str(pid)
    if not base.is_dir():
        return "", "", None
    try:
        cmdline = (base / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", "replace").strip()
    except OSError:
        cmdline = ""
    try:
        cwd = os.readlink(base / "cwd")
    except OSError:
        cwd = ""
    ppid = None
    try:
        stat = (base / "stat").read_text(encoding="utf-8", errors="replace")
        fields = stat.rsplit(")", 1)[-1].split()
        if len(fields) >= 2 and fields[1].isdigit():
            ppid = int(fields[1])
    except OSError:
        pass
    return cmdline, cwd, ppid


def _extract_port(text: str) -> int | None:
    m = re.search(r"--port(?:=|\s+)(\d+)", text)
    return int(m.group(1)) if m else None


def _url_port(url: str | None) -> int | None:
    if not url:
        return None
    try:
        return urlparse(url).port
    except ValueError:
        return None


def _is_foreign_workspace(pid: int, proc_name: str, *, expected_ports: set[int]) -> bool:
    """Detect sibling-user GPU processes on shared Linux accounts (e.g., same `amax` user)."""
    cmdline, cwd, ppid = _proc_info(pid)
    if not cmdline and not cwd:
        return False
    # vLLM EngineCore is spawned by the API server parent holding the --port flag.
    parent_cmd = ""
    if ppid and ppid > 1:
        parent_cmd, _, _ = _proc_info(ppid)
    combined = f"{cmdline} {parent_cmd}".strip()
    port = _extract_port(cmdline) or _extract_port(parent_cmd)
    if port is not None:
        return port not in expected_ports
    # If process runs from another project tree outside our repo root (and not our own PID),
    # treat it as foreign unless it explicitly runs a script inside our repo root.
    if pid == os.getpid():
        return False
    if _REPO_ROOT in combined or (cwd and Path(cwd).resolve().is_relative_to(Path(_REPO_ROOT))):
        return False
    if "vllm" in proc_name.lower() or "enginecore" in proc_name.lower():
        return True
    if cwd and cwd.startswith("/data0/") and not cwd.startswith(_REPO_ROOT):
        return True
    return False


def _number(s):
    try:
        return int(s)
    except ValueError:
        return None


def parse_nvidia_smi_apps(text):
    return [
        dict(pid=int(pid), process_name=name, used_memory=_number(mem))
        for pid, name, mem in csv.reader(filter(str.strip, text.splitlines()), skipinitialspace=True)
        if pid.strip().isdigit()
    ]


def parse_vllm_metrics(text):
    result = {}
    for line in text.splitlines():
        match = re.match(r"^(?:vllm:)?([\w:]+)(?:\{(.*)\})?\s+([-+.\dEe]+)", line)
        if not match:
            continue
        key, labels, value = match.groups()
        if key == "num_requests_running" or (
            "cache" in key and any(word in key for word in ("usage", "size", "capacity", "blocks"))
        ):
            result[key] = result.get(key, 0.0) + float(value)
        if key in ("cache_config_info", "kv_cache_config_info"):
            for name, num in re.findall(
                r'(num_gpu_blocks|block_size|kv_cache_size_tokens)="(\d+)"', labels or ""
            ):
                result[name] = int(num)
    if "num_gpu_blocks" in result and "block_size" in result:
        result.setdefault("kv_cache_size_tokens", result["num_gpu_blocks"] * result["block_size"])
    return result


def _command(*args):
    return subprocess.run(args, capture_output=True, text=True, timeout=8, check=True).stdout


def _http(url, body=None):
    request = (
        url if body is None else Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    )
    host = (urlparse(url).hostname or "").lower()
    opener = build_opener(ProxyHandler({})) if host in ("127.0.0.1", "localhost", "::1") else None
    cm = opener.open(request, timeout=10) if opener is not None else urlopen(request, timeout=10)
    with cm as response:
        return response.read().decode()


def run_preflight(
    *,
    vllm_url=None,
    model=None,
    sam3_url=None,
    profile="realtime",
    check_nvenc=False,
    allow_foreign_gpu=False,
    owned_pids=None,
    cache_probe=False,
):
    if profile not in ("realtime", "realtime_exclusive", "throughput"):
        raise ValueError(f"Unknown profile {profile}")
    errors, apps, gpus = [], [], []
    user = getpass.getuser()
    owned = None if owned_pids is None else set(owned_pids)
    try:
        fmt = "--format=csv,noheader,nounits"
        raw = _command("nvidia-smi", f"--query-gpu={GPU_FIELDS}", fmt)
        for idx, name, total, used, free, util in csv.reader(
            filter(str.strip, raw.splitlines()), skipinitialspace=True
        ):
            gpus.append(
                dict(
                    index=int(idx),
                    name=name,
                    total_mb=_number(total),
                    used_mb=_number(used),
                    free_mb=_number(free),
                    utilization=_number(util),
                )
            )
        if not gpus:
            errors.append("No GPUs detected")
        apps = parse_nvidia_smi_apps(
            _command("nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", fmt)
        )
        expected_ports = {p for p in (_url_port(vllm_url), _url_port(sam3_url)) if p is not None}
        sam_seen = False
        for app in apps:
            pid = app["pid"]
            try:
                owner = _command("ps", "-o", "user=", "-p", str(pid)).strip()
            except (OSError, subprocess.SubprocessError):
                owner = ""
            sam = "sam3" in app["process_name"].lower()
            if owned is not None:
                foreign = pid not in owned
            else:
                foreign = (
                    owner != user
                    or (sam and sam_seen)
                    or _is_foreign_workspace(pid, app["process_name"], expected_ports=expected_ports)
                )
            app.update(user=owner, foreign=foreign)
            sam_seen |= sam and not foreign
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        errors.append(str(exc))
    foreign = [a["pid"] for a in apps if a.get("foreign")]
    result = dict(
        gpus=gpus,
        apps=apps,
        foreign_pids=foreign,
        profile=profile,
        errors=errors,
        contamination_flag="dirty" if foreign else "unknown" if errors else "clean",
    )
    if foreign and profile in ("realtime", "realtime_exclusive") and not allow_foreign_gpu:
        errors.append(f"Foreign GPU processes {foreign}")
    if vllm_url:
        base = vllm_url.rstrip("/").removesuffix("/v1")
        try:
            models = [r["id"] for r in json.loads(_http(base + "/v1/models"))["data"]]
            service = result["vllm"] = dict(models=models)
            if not models or (model and model not in models):
                errors.append(f"Model unavailable {model}")
            service["metrics"] = parse_vllm_metrics(_http(base + "/metrics"))
            service["ok"] = bool(models and (not model or model in models))
            if cache_probe and models:
                body = dict(
                    model=model or models[0], prompt="Cache probe. " * 128, max_tokens=1, temperature=0
                )
                service["cache_probe"] = [
                    json.loads(_http(base + "/v1/completions", body)).get("usage", {}) for _ in range(2)
                ]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append(f"vLLM {exc}")
    if sam3_url:
        try:
            health = json.loads(_http(sam3_url.rstrip("/") + "/health"))
            caps = health.get("capabilities") or []
            result["sam3"] = dict(
                ok=bool(health.get("ok")),
                capabilities=caps,
                mem_mb=health.get("mem_mb"),
                segment_batch="segment_batch" in caps,
                packbits="packbits" in caps,
            )
            if not health.get("ok"):
                errors.append("SAM3 unhealthy")
        except (OSError, ValueError, AttributeError) as exc:
            errors.append(f"SAM3 {exc}")
    if check_nvenc:
        try:
            from .video import probe_nvenc

            result["nvenc"] = probe_nvenc()
            if not result["nvenc"]:
                errors.append("NVENC unavailable")
        except (ImportError, OSError) as exc:
            errors.append(str(exc))
    return dict(result, ok=not errors)
