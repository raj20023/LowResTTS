"""Download and extract LJSpeech-1.1 (Public Domain) dataset reproducibly."""

from __future__ import annotations

import hashlib
import tarfile
import urllib.request
from pathlib import Path

URL = "https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2"
EXPECTED_SIZE = 2_748_572_632


def main() -> int:
    raw_dir = Path("data/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive = raw_dir / "LJSpeech-1.1.tar.bz2"
    extracted = raw_dir / "LJSpeech-1.1"

    if extracted.exists() and (extracted / "metadata.csv").exists():
        print(f"Already extracted at {extracted}")
        return 0

    if not archive.exists() or archive.stat().st_size != EXPECTED_SIZE:
        print(f"Downloading {URL} -> {archive} ...")
        urllib.request.urlretrieve(URL, archive)
        print(f"Downloaded {archive.stat().st_size:,} bytes")

    sha = hashlib.sha256()
    with archive.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            sha.update(chunk)
    print(f"SHA-256: {sha.hexdigest()}")

    print(f"Extracting {archive} -> {raw_dir} ...")
    with tarfile.open(archive, "r:bz2") as tf:
        tf.extractall(path=raw_dir)
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
