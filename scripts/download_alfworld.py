"""Download and verify the ALFWorld 0.4.2 precompiled TextWorld games."""

import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile


RELEASE_URL = "https://github.com/alfworld/alfworld/releases/download/0.4.2/json_2.1.3_tw-pddl.zip"
SHA256 = "5df77ea759f2211a4106082839ddbbb790f1ba4e7d097ed732cf453f72aa36cf"
ARCHIVE_ROOT = "json_2.1.1"


def install(archive, destination):
    with archive.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != SHA256:
        raise ValueError("ALFWorld archive SHA-256 mismatch")
    with zipfile.ZipFile(archive) as package:
        members = package.namelist()
        for name in members:
            components = name.split("/")
            if (len(components) != 5 or components[0] != ARCHIVE_ROOT
                    or components[-1] != "game.tw-pddl"
                    or any(component in {"", ".", ".."} for component in components)):
                raise ValueError(f"Unexpected archive path: {name}")
        for name in members:
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with package.open(name) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)
    print(f"Installed {len(members)} games at {destination / ARCHIVE_ROOT}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Use an existing release zip")
    parser.add_argument("--destination", type=Path, default=Path("datasets/ALFWorld"))
    args = parser.parse_args()
    if args.archive:
        install(args.archive, args.destination)
        return
    with tempfile.TemporaryDirectory(prefix="codex-icml2027-alfworld-download-", dir="/tmp") as tmp:
        folder = Path(tmp)
        (folder / ".active").touch()
        archive = folder / "alfworld.zip"
        subprocess.run(["curl", "-fLsS", "--retry", "4", "-o", str(archive), RELEASE_URL], check=True)
        install(archive, args.destination)


if __name__ == "__main__":
    main()
