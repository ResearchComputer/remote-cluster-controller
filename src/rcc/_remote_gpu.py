"""Standalone GPU supervisor sent to the remote host as Python source."""

import contextlib
import csv
import datetime
import fcntl
import glob
import json
import os
import pwd
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time


def _query(option):
    result = subprocess.run(
        ["nvidia-smi", option, "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    )
    lines = (line for line in result.stdout.splitlines() if line.strip())
    return ([field.strip() for field in row] for row in csv.reader(lines))


def _nvidia_snapshot():
    by_uuid = {}
    for index, uuid, memory in _query("--query-gpu=index,uuid,memory.used"):
        by_uuid[uuid] = {
            "index": int(index),
            "uuid": uuid,
            "memory_used_mib": int(memory) if memory.isdecimal() else None,
            "compute_pids": [],
            "vendor": "nvidia",
        }
    for uuid, pid in _query("--query-compute-apps=gpu_uuid,pid"):
        if uuid not in by_uuid:
            raise ValueError("nvidia-smi returned a compute process on an unknown GPU")
        by_uuid[uuid]["compute_pids"].append(int(pid))
    return {row["index"]: row for row in by_uuid.values()}


def _run_json(command):
    result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=30)
    return json.loads(result.stdout)


def _parse_mem_to_mib(value):
    if value is None:
        return None
    if isinstance(value, dict):
        unit = str(value.get("unit") or "").strip().lower()
        return _parse_mem_with_unit(value.get("value"), unit)
    if isinstance(value, (int, float)):
        return int(value)
    text = str(value).strip()
    if not text or text.upper() in {"N/A", "UNKNOWN", "NA"}:
        return None
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*([A-Za-z]*)", text)
    if not match:
        return None
    return _parse_mem_with_unit(float(match.group(1)), match.group(2).lower())


def _parse_mem_with_unit(num, unit):
    if num is None or str(num).upper() in {"N/A", "UNKNOWN", "NA"}:
        return None
    try:
        amount = float(num)
    except (TypeError, ValueError):
        return None
    if unit in {"b", "bytes"}:
        return int(amount // (1024 * 1024))
    if unit in {"kb", "kib"}:
        return int(amount / 1024)
    if unit in {"mb", "mib", ""}:
        return int(amount)
    if unit in {"gb", "gib"}:
        return int(amount * 1024)
    return int(amount)


def _amd_smi_snapshot():
    listing = _run_json(["amd-smi", "list", "--json"])
    if not isinstance(listing, list):
        raise ValueError("unexpected amd-smi list output")
    by_index = {}
    for entry in listing:
        index = int(entry["gpu"])
        by_index[index] = {
            "index": index,
            "uuid": str(entry.get("uuid") or entry.get("bdf") or f"amd-{index}"),
            "memory_used_mib": None,
            "compute_pids": [],
            "vendor": "amd",
        }
    metrics = _run_json(["amd-smi", "metric", "--json"])
    if isinstance(metrics, list):
        for entry in metrics:
            index = int(entry["gpu"])
            if index not in by_index:
                continue
            mem_usage = entry.get("mem_usage") or {}
            by_index[index]["memory_used_mib"] = _parse_mem_to_mib(mem_usage.get("used_vram"))
    try:
        procs = _run_json(["amd-smi", "process", "--json"])
    except (subprocess.SubprocessError, ValueError):
        procs = []
    if isinstance(procs, list):
        for entry in procs:
            index = int(entry["gpu"])
            if index not in by_index:
                continue
            pids = []
            for item in entry.get("process_list") or []:
                if not isinstance(item, dict):
                    continue
                info = item.get("process_info")
                pid = (info if isinstance(info, dict) else item).get("pid")
                if pid is not None and str(pid).isdigit():
                    pids.append(int(pid))
            by_index[index]["compute_pids"] = sorted(set(pids))
    return by_index


def _rocm_smi_snapshot():
    data = _run_json(["rocm-smi", "--showmeminfo", "vram", "--showpids", "--json"])
    if not isinstance(data, dict):
        raise ValueError("unexpected rocm-smi output")
    by_index = {}
    for key, value in data.items():
        match = re.fullmatch(r"card(\d+)", str(key))
        if not match or not isinstance(value, dict):
            continue
        index = int(match.group(1))
        used_bytes = value.get("VRAM Total Used Memory (B)")
        used_mib = (
            int(int(used_bytes) // (1024 * 1024))
            if used_bytes is not None and str(used_bytes).isdigit()
            else None
        )
        pids = []
        kfd_pids = value.get("KFD PIDs")
        if isinstance(kfd_pids, list):
            for entry in kfd_pids:
                if isinstance(entry, dict) and str(entry.get("PID", "")).isdigit():
                    pids.append(int(entry["PID"]))
        by_index[index] = {
            "index": index,
            "uuid": f"amd-{index}",
            "memory_used_mib": used_mib,
            "compute_pids": sorted(set(pids)),
            "vendor": "amd",
        }
    system = data.get("system")
    if isinstance(system, dict):
        sys_pids = [
            int(match.group(1))
            for skey in system
            if (match := re.fullmatch(r"PID(\d+)", str(skey)))
        ]
        if sys_pids:
            busy_cards = [idx for idx, row in by_index.items() if (row["memory_used_mib"] or 0) > 0]
            for idx in busy_cards or list(by_index):
                merged = set(by_index[idx]["compute_pids"]) | set(sys_pids)
                by_index[idx]["compute_pids"] = sorted(merged)
    if not by_index:
        raise ValueError("rocm-smi returned no card entries")
    return by_index


def _amd_snapshot():
    if shutil.which("amd-smi"):
        return _amd_smi_snapshot()
    if shutil.which("rocm-smi"):
        return _rocm_smi_snapshot()
    raise FileNotFoundError("neither amd-smi nor rocm-smi is installed")


def _snapshot(vendor="auto"):
    if vendor == "nvidia":
        return _nvidia_snapshot()
    if vendor == "amd":
        return _amd_snapshot()
    if shutil.which("nvidia-smi"):
        return _nvidia_snapshot()
    if shutil.which("amd-smi"):
        return _amd_smi_snapshot()
    if shutil.which("rocm-smi"):
        return _rocm_smi_snapshot()
    return _nvidia_snapshot()


def _load_info(pause_file=None):
    with open("/proc/loadavg", encoding="utf-8") as stream:
        parts = stream.read().split()
    load_1m, load_5m, load_15m = float(parts[0]), float(parts[1]), float(parts[2])
    cpu_count = os.cpu_count() or 1
    return {
        "load_1m": load_1m,
        "load_5m": load_5m,
        "load_15m": load_15m,
        "cpu_count": cpu_count,
        "load_per_cpu": load_1m / cpu_count,
        "pause_file_present": bool(pause_file and os.path.exists(pause_file)),
    }


def _host_idle(options):
    pause_file = options.get("pause_file")
    max_load = options.get("idle_max_load")
    max_per_cpu = options.get("idle_max_load_per_cpu")
    if pause_file is None and max_load is None and max_per_cpu is None:
        return True
    info = _load_info(pause_file)
    if info["pause_file_present"]:
        return False
    if max_load is not None and info["load_1m"] > float(max_load):
        return False
    if max_per_cpu is not None and info["load_per_cpu"] > float(max_per_cpu):
        return False
    return True


def _selected_snapshot(indices, *, vendor="auto", deny_gpus=()):
    snapshot = _snapshot(vendor)
    if indices == "all":
        deny = set(deny_gpus)
        chosen = [snapshot[index] for index in sorted(snapshot) if index not in deny]
        if not chosen:
            raise ValueError("no usable GPUs found")
        return chosen
    missing = sorted(set(indices) - snapshot.keys())
    if missing:
        raise ValueError(f"unknown GPU indices: {', '.join(map(str, missing))}")
    return [snapshot[index] for index in indices]


def _is_idle(rows, threshold):
    if any(row["memory_used_mib"] is None for row in rows):
        raise ValueError("GPU tool did not report memory use for a selected GPU")
    return all(not row["compute_pids"] and row["memory_used_mib"] <= threshold for row in rows)


def _path(template, index):
    path = template.replace("{N}", str(index))
    return os.path.join(os.path.realpath(os.path.dirname(path)), os.path.basename(path))


def _open_lock(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise ValueError(f"GPU lock must be a regular file: {path}")
    return fd


def _open_or_create_lock(path):
    try:
        return _open_lock(path)
    except FileNotFoundError:
        # O_EXCL never follows a symlink or attempts to open another user's file for writing.
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            pass
        else:
            try:
                os.fchmod(fd, 0o644)
            finally:
                os.close(fd)
        return _open_lock(path)


def _try_lock(fd):
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


@contextlib.contextmanager
def _claim(paths):
    with contextlib.ExitStack() as stack:
        fds = []
        for path in paths:
            fd = _open_or_create_lock(path)
            fds.append(fd)
            stack.callback(os.close, fd)
            if not _try_lock(fd):
                stack.close()
                yield None
                return
        yield fds


@contextlib.contextmanager
def _ownership(paths, options):
    data = {
        "session": options["session"],
        "image": options["image"],
        "started_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "pid": os.getpid(),
        "gpus": options["indices"],
    }
    with contextlib.ExitStack() as stack:
        files = []
        for path in paths:
            fd, metadata = tempfile.mkstemp(
                dir=os.path.dirname(path), prefix=os.path.basename(path) + ".owner."
            )
            stack.callback(os.close, fd)
            stack.callback(os.unlink, metadata)
            fcntl.flock(fd, fcntl.LOCK_EX)
            files.append(fd)

        def publish(**extra):
            data.update(extra)
            line = (json.dumps(data) + "\n").encode("utf-8")
            for fd in files:
                os.write(fd, line)
                os.fchmod(fd, 0o644)

        publish()
        yield publish


def _lock_info(path):
    try:
        fd = _open_lock(path)
    except FileNotFoundError:
        return False, None
    try:
        if _try_lock(fd):
            return False, None
    finally:
        os.close(fd)

    for metadata in glob.glob(glob.escape(path) + ".owner.*"):
        try:
            fd = _open_lock(metadata)
            with os.fdopen(fd, encoding="utf-8") as owner:
                if _try_lock(owner.fileno()):
                    continue  # A stale record survived an unclean exit.
                lines = owner.readlines()
                if lines:
                    record = json.loads(lines[-1])
                    uid = os.fstat(owner.fileno()).st_uid
                    try:
                        record["owner"] = pwd.getpwuid(uid).pw_name
                    except KeyError:
                        record["owner"] = str(uid)
                    return True, record
        except (OSError, ValueError, TypeError):
            continue  # The holder may have exited or started writing after the lock probe.
    return True, None


class _Interrupt:
    signum = None

    def __call__(self, number, _frame):
        self.signum = self.signum or number

    def sleep(self, seconds):
        deadline = time.monotonic() + seconds
        while self.signum is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(remaining, 0.25))


def _wait_process(process, interrupt, on_interrupt, *, retry_interrupt=False):
    next_signal = 0
    while True:
        if (
            interrupt.signum is not None
            and time.monotonic() >= next_signal
            and process.poll() is None
        ):
            on_interrupt()
            next_signal = time.monotonic() + (1 if retry_interrupt else float("inf"))
        try:
            return process.wait(timeout=0.25)
        except subprocess.TimeoutExpired:
            continue


def _docker_cleanup(container, interrupt):
    # An attached Docker CLI can exit while its container is still running.
    # Keep the GPU claim until the daemon confirms the container stopped.
    warned = False
    while True:
        state = subprocess.run(
            [
                "docker",
                "container",
                "ls",
                "--all",
                "--filter",
                f"id={container}",
                "--format",
                "{{.State}}",
            ],
            text=True,
            capture_output=True,
            start_new_session=True,
        )
        if state.returncode == 0:
            if state.stdout.strip() in {"", "created", "exited", "dead"}:
                return
            if interrupt.signum is not None:
                _stop_container(container)
        elif not warned:
            with contextlib.suppress(OSError):
                print(
                    "Cannot verify Docker stopped. Holding GPU locks while retrying.",
                    file=sys.stderr,
                )
            warned = True
        time.sleep(1)


def _stop_container(container):
    subprocess.run(
        ["docker", "stop", "--time", "5", container],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


EXIT_HOST_BUSY = 75


def _rewrite_docker_command(command, selected, *, pass_stdin=False):
    vendor = selected[0].get("vendor", "nvidia") if selected else "nvidia"
    csv_indices = ",".join(str(row["index"]) for row in selected)
    rewritten = []
    idx = 0
    has_i = False
    while idx < len(command):
        token = command[idx]
        if token in {"-i", "--interactive", "-ai", "-it"}:
            has_i = True
        if token == "--gpus" and idx + 1 < len(command):
            value = command[idx + 1]
            if vendor == "amd":
                rewritten.extend(
                    [
                        "--device=/dev/kfd",
                        "--device=/dev/dri",
                        "--env",
                        f"ROCR_VISIBLE_DEVICES={csv_indices}",
                        "--env",
                        f"HIP_VISIBLE_DEVICES={csv_indices}",
                    ]
                )
            elif value == "@@RCC_GPU_DEVICES@@":
                devices = f"device={csv_indices}"
                rewritten.extend(["--gpus", f'"{devices}"' if len(selected) > 1 else devices])
            else:
                rewritten.extend([token, value])
            idx += 2
            continue
        rewritten.append(token)
        idx += 1
    if pass_stdin and not has_i and len(rewritten) >= 2 and rewritten[:2] == ["docker", "create"]:
        rewritten.insert(2, "-i")
    return rewritten


def _run_docker(options, selected, interrupt, publish):
    # Shield create from a terminal hangup so we can always collect the ID of a created container.
    pass_stdin = bool(options.get("pass_stdin", False))
    command = _rewrite_docker_command(options["command"], selected, pass_stdin=pass_stdin)
    stdin_mode = subprocess.DEVNULL if pass_stdin else None
    created = subprocess.run(
        command,
        stdin=stdin_mode,
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    if created.returncode:
        return created.returncode
    container = created.stdout.strip()
    if not re.fullmatch(r"[0-9a-f]{64}", container):
        raise ValueError("docker create did not return a container ID")
    if interrupt.signum is not None:
        subprocess.run(["docker", "rm", container], start_new_session=True)
        return 128 + interrupt.signum

    try:
        publish(container=container)
        attach = "-ai" if (options["tty"] or pass_stdin) else "-a"
        with subprocess.Popen(
            ["docker", "start", attach, container], start_new_session=True
        ) as process:
            return _wait_process(
                process, interrupt, lambda: _stop_container(container), retry_interrupt=True
            )
    finally:
        _docker_cleanup(container, interrupt)


def _run_host(options, selected, fds, interrupt):
    if not selected:
        env = dict(os.environ)
    elif selected[0].get("vendor", "nvidia") == "amd":
        visible = ",".join(str(row["index"]) for row in selected)
        env = dict(os.environ, ROCR_VISIBLE_DEVICES=visible, HIP_VISIBLE_DEVICES=visible)
    else:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(row["uuid"] for row in selected))
    with subprocess.Popen(options["command"], env=env, pass_fds=tuple(fds)) as process:
        return _wait_process(process, interrupt, lambda: process.send_signal(interrupt.signum))


def _run(options):
    interrupt = _Interrupt()
    for signum in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, interrupt)
    vendor = options.get("vendor", "auto")
    deny_gpus = tuple(options.get("deny_gpus") or ())
    fail_if_busy = bool(options.get("fail_if_busy", False))
    requested = options["indices"]
    if requested == "all":
        selected_snapshot = _selected_snapshot("all", vendor=vendor, deny_gpus=deny_gpus)
        indices = [row["index"] for row in selected_snapshot]
    else:
        indices = list(requested)
    # A lock template without {N} yields one path for every index: the whole host.
    if indices:
        paths = sorted({_path(options["lock"], index) for index in indices})
    else:
        paths = [_path(options["lock"], 0)]
    if fail_if_busy:
        with _claim(paths) as fds:
            if fds is None:
                print("target lock is already held", file=sys.stderr)
                return EXIT_HOST_BUSY
            selected = (
                _selected_snapshot(indices, vendor=vendor, deny_gpus=deny_gpus) if indices else []
            )
            if indices and not _is_idle(selected, options["idle_memory_mib"]):
                print("one or more selected GPUs are busy", file=sys.stderr)
                return EXIT_HOST_BUSY
            if not _host_idle(options):
                print("host is busy (CPU load or pause file)", file=sys.stderr)
                return EXIT_HOST_BUSY
            owner_options = dict(options, indices=indices)
            with _ownership(paths, owner_options) as publish:
                if options["image"]:
                    return _run_docker(options, selected, interrupt, publish)
                return _run_host(options, selected, fds, interrupt)
    checks = options["idle_checks"]
    consecutive = 0
    while interrupt.signum is None:
        with _claim(paths) as fds:
            if fds is None:
                if not checks:
                    raise ValueError("one or more selected GPUs are already locked")
                consecutive = 0
            else:
                selected = (
                    _selected_snapshot(indices, vendor=vendor, deny_gpus=deny_gpus)
                    if indices
                    else []
                )
                gpu_idle = not checks or not indices or _is_idle(selected, options["idle_memory_mib"])
                host_idle = not checks or _host_idle(options)
                if gpu_idle and host_idle:
                    consecutive += 1
                    if consecutive >= checks and interrupt.signum is None:
                        owner_options = dict(options, indices=indices)
                        with _ownership(paths, owner_options) as publish:
                            if options["image"]:
                                return _run_docker(options, selected, interrupt, publish)
                            return _run_host(options, selected, fds, interrupt)
                else:
                    consecutive = 0
        interrupt.sleep(options["idle_interval"])
    return 128 + interrupt.signum


def _gpu_rows(options):
    vendor = options.get("vendor", "auto")
    deny = set(options.get("deny_gpus") or ())
    rows = []
    for index, row in sorted(_snapshot(vendor).items()):
        locked, claim = _lock_info(_path(options["lock"], index))
        rows.append(dict(row, locked=locked, claim=claim, denied=index in deny))
    return rows


def _list(options):
    print(json.dumps(_gpu_rows(options)))
    return 0


def _probe(options):
    payload = _load_info(options.get("pause_file"))
    if options.get("include_gpus", True):
        try:
            payload["gpus"] = _gpu_rows(options)
        except (FileNotFoundError, subprocess.CalledProcessError, ValueError):
            if not options.get("allow_no_gpu", False):
                raise
            payload["gpus"] = []
    else:
        payload["gpus"] = []
    print(json.dumps(payload))
    return 0


def main():
    mode, raw = sys.argv[1:]
    try:
        options = json.loads(raw)
        if mode == "run":
            code = _run(options)
        elif mode == "probe":
            code = _probe(options)
        else:
            code = _list(options)
        return 128 - code if code < 0 else code
    except subprocess.CalledProcessError as exc:
        print(f"GPU check failed: {exc.stderr.strip() or exc}", file=sys.stderr)
        return exc.returncode
    except (OSError, ValueError) as exc:
        print(f"GPU coordination failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
