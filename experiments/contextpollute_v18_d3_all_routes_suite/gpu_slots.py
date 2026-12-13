"""Shared node01 dispatcher. Lease files live in the project results directory."""
from datetime import datetime
from pathlib import Path
import fcntl
import time
import os
import sys
import signal
import subprocess as sp


def log(*args):
    print(datetime.now().astimezone().isoformat(timespec="seconds"), *args, flush=True)


def available():
    rows = sp.check_output(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"], text=True)
    return {int(i): int(m) for i, m in (x.split(",") for x in rows.splitlines()) if int(i) in range(4)}


def schedule(tasks):
    """Reassign unfinished shards to any permitted idle slot. No fixed GPU affinity."""
    active, failures = {}, []
    leases = {}
    last_report = -1e9
    try:
        while tasks or active:
            for g, (proc, name) in list(active.items()):
                if proc.poll() is None:
                    continue
                del active[g]
                leases.pop(g).close()
                log("END", name, "GPU", g, "rc", proc.returncode)
                if proc.returncode:
                    failures.append(name)
            if failures and not active:
                raise RuntimeError("inspect logs for " + ", ".join(failures))
            if tasks and not failures:
                mem = available()
                for g in sorted(mem, key=mem.get, reverse=True):
                    if not tasks:
                        break
                    if g in active or mem[g] < 22600:
                        continue
                    # v17/v18 and v19 share one exclusive lease per GPU across processes.
                    lease = Path(f"results/.contextpollute.gpu{g}.lock").open("a")
                    try:
                        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        lease.close()
                        continue
                    leases[g] = lease
                    if available().get(g,0) < 22600:
                        leases.pop(g).close()
                        continue
                    name, cmd, dest, opts = tasks.pop(0)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), GPU_IDS=str(g),
                               BFCL_BASE_PORT=str(18280+g), PYTHON=sys.executable, **opts)
                    with dest.open("a") as f:
                        log("START", name, "GPU", g, "log", dest)
                        f.write("\n" + datetime.now().isoformat() + " GPU " + str(g) + "\n")
                        f.flush()
                        proc = sp.Popen(list(map(str, cmd)), env=env, stdout=f, stderr=sp.STDOUT,
                                        start_new_session=True, pass_fds=(lease.fileno(),))
                    active[g] = proc, name
                if tasks and time.monotonic() - last_report >= 300:
                    log("WAIT", [t[0] for t in tasks], "free MiB", mem, "running", list(active))
                    last_report = time.monotonic()
            if tasks or active:
                time.sleep(12 if active else 45)
    finally:
        for proc, name in active.values():
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for proc, name in active.values():
            proc.wait()
        for lease in leases.values():
            lease.close()


