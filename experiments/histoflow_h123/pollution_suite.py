"""Launch independent, resumable studies. Use from the repo root on one device."""

import argparse
import csv
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDIES = {
    "s1": ["core", "rival", "trace"],
    "s2": ["cue", "patch"],
    "s3": ["order", "rope", "write"],
    "s4": ["transfer3", "transfer5"],
}
PARTS = sum(STUDIES.values(), []) + ["external"]
PRESETS = {
    "smoke": (4, 130900),
    "pilot": (24, 130901),
    "validate": (96, 741293),
    "confirm": (320, 841613),
}


def summarize(root, parts):
    rows = []
    for part in parts:
        p = root / part / "summary.json"
        data = json.loads(p.read_text(encoding="utf8"))
        estimates = data["estimates"]
        if part == "external":
            estimates = {ds + "/" + k: v for ds, vals in estimates.items() for k, v in vals.items()}
        for k, v in estimates.items():
            if isinstance(v["mean"], list):
                continue
            rows.append(
                [
                    part,
                    k,
                    int(k == data.get("primary")),
                    v["families"],
                    v["mean"],
                    *v.get("ci95", ["", ""]),
                    *v.get("ci98_75", ["", ""]),
                ]
            )
    label = "-".join(parts)
    overview = root / f"overview-{label}.csv"
    with overview.open("w", newline="", encoding="utf8") as stream:
        w = csv.writer(stream)
        w.writerow("part contrast primary families mean low95 high95 low98_75 high98_75".split())
        w.writerows(rows)
    dest = root / f"reports-{label}.zip"
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(overview, "overview.csv")
        for part in parts:
            for path in sorted((root / part).iterdir()):
                if path.suffix in (".csv", ".json"):
                    archive.write(path, path.relative_to(root))
    print(f"Results from this invocation: {dest}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, default=Path("outputs/source_control"))
    p.add_argument("--stage", choices=PRESETS, default="pilot")
    p.add_argument("--parts", nargs="+", choices=[*PARTS, *STUDIES, "all"], default=["s1", "cue"])
    p.add_argument("--n", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--gap", type=int, default=6)
    p.add_argument("--device", default="cuda")
    p.add_argument("--style", choices=("native", "plain"), default="native")
    p.add_argument("--input", type=Path, help="H123 JSONL for external checks")
    p.add_argument("--audit", action="store_true")
    a = p.parse_args()
    n, seed = PRESETS[a.stage]
    if a.n is not None:
        n = a.n
    if a.seed is not None:
        seed = a.seed
    if n < 1:
        p.error("--n must be positive")
    parts = list(
        dict.fromkeys(
            x
            for k in a.parts
            for x in (
                PARTS if k == "all" and a.input else PARTS[:-1] if k == "all" else STUDIES.get(k, [k])
            )
        )
    )
    if "external" in parts and not a.input:
        p.error("external requires --input FILE")
    if a.input and "external" not in parts:
        p.error("include external or all in --parts when passing --input")
    if "trace" in parts and n < 4 and not a.audit:
        p.error("need at least four independent tasks for grouped readouts")
    base = a.out / Path(a.model).name / f"{a.stage}-{a.style}-g{a.gap}-s{seed}-n{n}"
    if a.audit:
        base = base / "audit"
    env = dict(os.environ)
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[key] = "1"

    def run(script, *args):
        subprocess.run([sys.executable, "-u", str(HERE / script), *map(str, args)], check=True, env=env)

    common = ["--model", a.model, "--device", a.device] + (["--audit"] if a.audit else [])
    for part in parts:
        print(f"\n{part} -> {base / part}", flush=True)
        if part == "external":
            run("pollution_external.py", a.input, base / part, *common)
        elif part.startswith("transfer"):
            run(
                "pollution_transfer.py",
                base / part,
                *common,
                "--n",
                n,
                "--seed",
                seed,
                "--sources",
                part[-1],
            )
        else:
            run(
                "pollution_run.py",
                base / part,
                *common,
                "--part",
                part,
                "--style",
                a.style,
                "--n",
                n,
                "--seed",
                seed,
                "--gap",
                a.gap,
            )
            if part == "trace" and not a.audit:
                run("pollution_probe.py", base / part)
    if not a.audit:
        summarize(base, parts)


if __name__ == "__main__":
    main()
