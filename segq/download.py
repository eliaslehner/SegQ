"""Download the public FIB-SEM record. Use --key only after blind scoring."""

import argparse
import hashlib
import shutil
from pathlib import Path
from urllib.request import urlopen

ROOT = Path("data/fibsem")
RECORD = "https://zenodo.org/api/records/24786597"
# MD5 values published by Zenodo for this specific version.
FILES = {
    "data.csv": "b5a047874d112743a28eed50e93646f0",
    "labels.csv": "936d8c8cc932521792c962c4cc4bcdf6",
    "data.zip": "1b1dbe8318c8720e67a8a346e5349bfa",
    "data_preview.png": "7da072fb3d9977cee448144a6440296f",
    "key.csv": "4fb0e2f332576fbf2884d4e05449322f",
}


def verify(path, expected):
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"{path} does not match the Zenodo checksum")


def download(root=ROOT, *, key=False):
    root.mkdir(parents=True, exist_ok=True)
    for name, checksum in FILES.items():
        if (name == "key.csv") != key:
            continue
        path = root / name
        if path.exists():
            verify(path, checksum)
        else:
            print(f"Downloading {name} ...", flush=True)
            partial = root / (name + ".part")
            with urlopen(f"{RECORD}/files/{name}/content", timeout=180) as src:
                with partial.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
            verify(partial, checksum)
            partial.replace(path)
        print(f"Verified {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT)
    parser.add_argument("--key", action="store_true", help="Download only the evaluation key")
    args = parser.parse_args()
    download(args.data, key=args.key)
