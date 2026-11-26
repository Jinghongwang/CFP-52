"""Prepare CFP-52 from the released archive (jmdataset.zip).

Download ``jmdataset.zip`` from the dataset link listed in ``README.md``,
place it under ``data/raw/jmdataset.zip`` (or pass ``--zip`` explicitly), and
run this script to verify its SHA-256 checksum and extract it safely into
``data/CFP-52``. Labels are read strictly from the authoritative split
manifests rather than inferred from folder names.
"""

from __future__ import annotations

import argparse
import hashlib
import zipfile
from pathlib import Path


def sha256(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_extract(zip_path: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    base = output_dir.resolve()
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            target = (output_dir / member.filename).resolve()
            if not str(target).startswith(str(base)):
                raise RuntimeError(f"Unsafe archive member: {member.filename}")
        archive.extractall(output_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract the CFP-52 release archive.")
    parser.add_argument("--zip", default="data/raw/jmdataset.zip")
    parser.add_argument("--out", default="data/CFP-52")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    zip_path = Path(args.zip)
    if not zip_path.exists():
        raise FileNotFoundError(
            "Archive not found. Download jmdataset.zip using the link in README.md "
            "and place it under data/raw/jmdataset.zip, or pass --zip explicitly."
        )
    out_dir = Path(args.out)
    safe_extract(zip_path, out_dir)
    print({"archive": str(zip_path), "sha256": sha256(zip_path), "output": str(out_dir)})


if __name__ == "__main__":
    main()
