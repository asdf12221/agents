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


GPUS=(0,1,2,3)
MAX_WORKERS=len(GPUS)
MIN_FREE=22600
POLL=2


def available():
    rows = sp.check_output(["nvidia-smi", "-i", ",".join(map(str,GPUS)), "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"], text=True)
    return {int(i): int(m) for i, m in (x.split(",") for x in rows.splitlines()) if int(i) in GPUS}


def idle(g):
    # Check for newly started jobs even when they have not yet loaded weights.
    cmd=["nvidia-smi","-i",str(g),"--query-compute-apps=pid","--format=csv,noheader,nounits"]
    return g in GPUS and available().get(g,0)>=MIN_FREE and not sp.check_output(cmd,text=True).strip()


def claim(name):
    fd=Path(f"results/.contextpollute.{name}.lock").open("a")
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        fd.close()
        return None
    return fd


def reserve(g):
    if g not in GPUS:
        return None
    card=claim(f"gpu{g}")
    if card is None:
        return None
    for i in range(MAX_WORKERS):
        slot=claim(f"slot{i}")
        if slot is not None:
            return card,slot
    card.close()
    return None


def release(pair):
    for f in pair:
        f.close()


def schedule(tasks):
    """Reassign unfinished shards to any permitted idle slot. No fixed GPU affinity."""
    log("WATCH GPUs",list(GPUS),"poll seconds",POLL,"shared cap",MAX_WORKERS)
    active, failures = {}, []
    leases = {}
    last_report = -1e9
    try:
        while tasks or active:
            for g, (proc, name) in list(active.items()):
                if proc.poll() is None:
                    continue
                del active[g]
                release(leases.pop(g))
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
                    if g in active or mem[g] < MIN_FREE:
                        continue
                    lease=reserve(g)
                    if lease is None:
                        continue
                    leases[g]=lease
                    if not idle(g):
                        release(leases.pop(g))
                        continue
                    name, cmd, dest, opts = tasks.pop(0)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(g), GPU_IDS=str(g),
                               BFCL_BASE_PORT=str(18280+g), PYTHON=sys.executable, **opts)
                    with dest.open("a") as f:
                        log("START", name, "GPU", g, "log", dest)
                        f.write("\n" + datetime.now().isoformat() + " GPU " + str(g) + "\n")
                        f.flush()
                        proc = sp.Popen(list(map(str, cmd)), env=env, stdout=f, stderr=sp.STDOUT,
                                        start_new_session=True, pass_fds=tuple(f.fileno() for f in lease))
                    active[g] = proc, name
                if tasks and time.monotonic() - last_report >= 300:
                    log("WAIT", [t[0] for t in tasks], "free MiB", mem, "running", list(active))
                    last_report = time.monotonic()
            if tasks or active:
                time.sleep(POLL)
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
            release(lease)


