"""Extract literal prompt strings from pinned, public Apache-2.0 Google demo notebooks.

Only source literals are parsed. Notebook cells are never run. The local cache is outside git.
"""

from __future__ import annotations

import ast
import base64
import hashlib
import json
import urllib.request
from functools import lru_cache

from .setup import ROOT

BLOBS = {
    "saycan": ("738afce79b1d941a29abea41164438ea11cba82c", range(48, 49)),
    "code-as-policies": ("9bc071649d7c7f88399ac524a87a0925991099f8", range(14, 20)),
}


def install():
    ROOT.mkdir(parents=True, exist_ok=True)
    for oid, _ in BLOBS.values():
        path = ROOT / (oid + ".ipynb")
        if not path.exists():
            url = "https://api.github.com/repos/google-research/google-research/git/blobs/" + oid
            with urllib.request.urlopen(url, timeout=30) as r:
                raw = base64.b64decode(json.load(r)["content"])
            verify(raw, oid)
            path.write_bytes(raw)
    for key in BLOBS:
        read(key)


def verify(raw, oid):
    if hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() != oid:
        raise ValueError("Google Research 노트북 버전이 다릅니다.")


@lru_cache
def read(study):
    oid, cells = BLOBS[study]
    path = ROOT / (oid + ".ipynb")
    if not path.is_file():
        raise RuntimeError(
            "Tabletop 연구 프롬프트를 설치하세요. python -m vai_robotics.agentic.benchmarks.tabletop.setup"
        )
    raw = path.read_bytes()
    verify(raw, oid)
    notebook = json.loads(raw)
    prompts = {}
    for index in cells:
        source = "".join(notebook["cells"][index]["source"])
        for stmt in ast.parse(source).body:
            if not isinstance(stmt, ast.Assign) or not isinstance(stmt.targets[0], ast.Name):
                continue
            name, value = stmt.targets[0].id, stmt.value
            if name == "gpt3_context" and isinstance(value, ast.Constant):
                prompts[name] = ast.literal_eval(value)
            elif name.startswith("prompt_") and isinstance(value, ast.Call):
                prompts[name[7:]] = ast.literal_eval(value.func.value).strip()
    if len(prompts) != len(cells):
        raise RuntimeError("Tabletop 프롬프트 형식이 변경되었습니다.")
    return prompts
