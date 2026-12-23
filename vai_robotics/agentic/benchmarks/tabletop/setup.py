"""Install the public geometry, pinned prompt sources and optional visual policy checkpoints."""

from __future__ import annotations

import argparse
import io
import shutil
import tempfile
import urllib.request
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[4] / ".cache/agentic/research/tabletop"
ASSETS = {
    "ur5e": (
        "1Cc_fDSBL6QiDvNT4dpfAEbhbALSVoWcc",
        "fb35b7a6c2486612dd6b7a776d971593e86a98674ee2f786849489adfa77684d",
    ),
    "robotiq_2f_85": (
        "1yOMEm-Zp_DL3nItG9RozPeJAmeOldekX",
        "48feb2e373967bc00320774e36983e512b49f1d30ad6d2b880f00be7bddfe44f",
    ),
    "bowl": (
        "1GsqNLhEl9dd4Mc3BM0dX3MibOI1FVWNM",
        "497f5ed586df0686aad4a993365085d4d14443566babb5475e722b040bd3ea7d",
    ),
}


def check_assets():
    return all((ROOT / k / (k + ".urdf")).is_file() for k in ASSETS)


def install(offline=None):
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, (token, digest) in ASSETS.items():
        if (ROOT / name / (name + ".urdf")).is_file():
            continue
        if offline:
            data = (offline / (token + ".zip")).read_bytes()
        else:
            url = f"https://drive.usercontent.google.com/download?id={token}&export=download&confirm=t"
            with urllib.request.urlopen(url, timeout=60) as response:
                data = response.read(10_000_000)
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"{name} 파일 검증 실패")
        with tempfile.TemporaryDirectory(dir=ROOT) as d, ZipFile(io.BytesIO(data)) as files:
            for entry in files.infolist():
                if entry.is_dir() or not entry.filename.startswith(name + "/"):
                    continue
                path = Path(d) / entry.filename
                if not path.resolve().is_relative_to(Path(d) / name):
                    raise ValueError("잘못된 압축 경로입니다.")
                path.parent.mkdir(parents=True, exist_ok=True)
                with files.open(entry) as src, path.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
            (Path(d) / name).rename(ROOT / name)
    if not check_assets():
        raise RuntimeError("Tabletop URDF 설치를 확인하세요.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--archives", type=Path)
    p.add_argument("--check", action="store_true", help="Local verification only, no downloads")
    p.add_argument("--kernel", action="store_true", help="Check the isolated Python and geometry APIs")
    p.add_argument("--weights", action="store_true", help="Install or check the CLIP and Transporter weights")
    args = p.parse_args()
    if args.weights:
        from . import weights

        weights.check() if args.check else weights.install()
    if not args.check:
        install(args.archives)
        from .prompts import install as install_prompts

        install_prompts()
        from ...research.inner_monologue.examples import install as install_examples

        install_examples()
    from ...research.inner_monologue.examples import examples

    examples("scene")
    from .prompts import BLOBS, read

    for key in BLOBS:
        read(key)
    from .physics import bullet

    print("Tabletop", ROOT, "PyBullet", bullet().getAPIVersion())
    if args.weights:
        import importlib.util

        for package in ("msgpack", "torch", "transformers", "tokenizers", "safetensors"):
            if not importlib.util.find_spec(package):
                raise RuntimeError(f"{package} 패키지를 설치하세요.")
        print("CLIP + Transporter · verified")
    if args.kernel:
        from ...research.interaction.kernel import Kernel

        with Kernel(lambda: None) as kernel:
            output, error = kernel.run("print(Point(0, 0).distance(Point(0, 1)))", None, tabletop=True)
        if error or output.strip() != "1.0":
            raise RuntimeError("격리된 Python의 Shapely 설치를 확인하세요. " + output)
        print("Python kernel + Shapely · verified")
