"""Atomic writes and validated restart. Only the new result tree is writable."""

from __future__ import annotations

import json
from ..e56.sources import read, stable


def write(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, sort_keys=True, allow_nan=False)
        f.write("\n")
    tmp.replace(path)


def bind(out, meta):
    path = out / "manifest.json"
    tag = stable(meta)
    if path.exists():
        if read(path) != dict(signature=tag, run=meta):
            raise ValueError(f"Manifest changed, choose a new output root: {out}")
    elif out.exists() and any(out.iterdir()):
        raise ValueError(f"Refusing to adopt unknown output: {out}")
    else:
        write(path, dict(signature=tag, run=meta))
    return tag


def cached(path, signature, run):
    if path.exists():
        data = read(path)
        if data["signature"] != signature or stable(data["value"]) != data["digest"]:
            raise ValueError(f"Cache identity or integrity check failed: {path}")
        return data["value"]
    value = run()
    write(path, dict(signature=signature, value=value, digest=stable(value)))
    return value
