"""Install pinned, data-only checkpoints separately from the simulation and source."""

import os
import shutil
import urllib.request
from functools import lru_cache
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

from .setup import ROOT

MODEL = "openai/clip-vit-base-patch32"
CLIP = "aa8b329a670ccfc2a5170d7391ac3fca2e88595f"
TOKENIZER = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
CHECKPOINTS = {
    "ckpt_40000": (
        "https://drive.usercontent.google.com/download?id=1Nq0q1KbqHOA5O7aRSu4u7-u27EMMXqgP&export=download&confirm=t",
        "583dac740165e4f8d52ea882a36c81d5d850fb6878168e0b45124ca3754889f0",
    ),
    "model.safetensors": (
        f"https://huggingface.co/{MODEL}/resolve/{CLIP}/model.safetensors",
        "99d28a652e6ec46629ab7047a0ac82c69b1fe11e0ce672c43af65d3a9a3fc05d",
    ),
    "tokenizer.json": (
        f"https://huggingface.co/{MODEL}/resolve/{TOKENIZER}/tokenizer.json",
        "b556ac8c99757ffb677208af34bc8c6721572114111a6e0aaf5fa69ff0b8d842",
    ),
}


def path(name):
    if not (ROOT / name).exists() and name in ("tokenizer.json", "model.safetensors"):
        folder = Path(os.getenv("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"
        rev = TOKENIZER if name == "tokenizer.json" else CLIP
        cached = folder / ("models--" + MODEL.replace("/", "--")) / "snapshots" / rev / name
        if cached.exists():
            return cached
    return ROOT / name


def verify(p, digest):
    with p.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"가중치 파일 검증 실패 · {p.name}")


@lru_cache
def check():
    for name, (_, digest) in CHECKPOINTS.items():
        p = path(name)
        if not p.is_file():
            raise RuntimeError(
                "공개 가중치를 설치하세요. python -m vai_robotics.agentic.benchmarks.tabletop.setup --weights"
            )
        verify(p, digest)


def install():
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in CHECKPOINTS.items():
        if path(name).is_file():
            continue
        with TemporaryDirectory(dir=ROOT) as d:
            pending = Path(d) / name
            with urllib.request.urlopen(url, timeout=120) as response, pending.open("wb") as f:
                shutil.copyfileobj(response, f)
            verify(pending, digest)
            pending.replace(ROOT / name)
    check()
