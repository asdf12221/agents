import json
import gzip


def read_batch(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        return json.load(f)


def write_batch(path, batch):
    tmp = path.with_suffix(".partial")
    with gzip.open(tmp, "wt", compresslevel=4, encoding="utf8") as f:
        json.dump(batch, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    tmp.replace(path)
