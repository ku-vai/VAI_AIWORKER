"""Fetch pinned OpenPI assets over HTTPS, resuming interrupted downloads."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import HTTPException
import json
from pathlib import Path
import shutil
import time
from urllib.request import Request, urlopen


CACHE = Path(__file__).resolve().parents[2] / ".cache" / "pi05-droid" / "data"
_CHECKPOINTS = "openpi-assets/checkpoints/"
CHECKPOINT = CACHE / _CHECKPOINTS / "pi05_droid"
JOINT_POSITION_CHECKPOINT = CACHE / _CHECKPOINTS / "pi05_droid_jointpos"
ASSETS = json.loads(Path(__file__).with_name("assets.json").read_text(encoding="utf-8"))


def assets_for(checkpoint):
    """Return the files a public checkpoint needs, which are its own and those shared by all."""
    return {name: info for name, info in ASSETS.items()
            if not name.startswith(_CHECKPOINTS) or name.startswith(f"{_CHECKPOINTS}{checkpoint}/")}


def _valid(path, size, sha256):
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == sha256


def _transfer(url, part, size):
    offset = part.stat().st_size if part.exists() else 0
    request = Request(url)
    if 0 < offset < size:
        request.add_header("Range", f"bytes={offset}-")
    with urlopen(request, timeout=90) as response:
        # A server may ignore Range and return the entire object.
        if response.status == 206:
            if response.headers.get("Content-Range") != f"bytes {offset}-{size - 1}/{size}":
                raise ValueError(f"Invalid Content-Range for {url}")
        elif response.status != 200:
            raise ValueError(f"Unexpected HTTP status {response.status} for {url}")
        with part.open("ab" if response.status == 206 else "wb") as stream:
            shutil.copyfileobj(response, stream, length=1024 * 1024)
    if part.stat().st_size != size:
        raise OSError(f"Incomplete download for {url}")


def fetch(name):
    path = CACHE / name
    if not path.resolve().is_relative_to(CACHE.resolve()):
        raise ValueError("Invalid asset name")
    info = ASSETS[name]
    if not _valid(path, **info):
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".partial")
        if not _valid(part, **info):
            for attempt in range(5):
                try:
                    _transfer(f"https://storage.googleapis.com/{name}", part, info["size"])
                    break
                except (OSError, HTTPException):
                    if attempt == 4:
                        raise
                    time.sleep(2 ** attempt)
            if not _valid(part, **info):
                raise RuntimeError(f"SHA-256 mismatch for {name}. Run download again to retry.")
        part.replace(path)
    print(f"Verified {name} ({info['size']:,} bytes)", flush=True)


def main(checkpoint="pi05_droid"):
    assets = assets_for(checkpoint)
    print(f"Checking {len(assets)} files ({sum(x['size'] for x in assets.values()) / 1e9:.2f} GB)", flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(fetch, assets))


if __name__ == "__main__":
    main()
