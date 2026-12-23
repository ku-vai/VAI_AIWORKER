"""Cache the two simulated demonstration trajectories from Listing 1, arXiv:2207.05608v1."""

import re
import subprocess
import urllib.request
from functools import lru_cache
from hashlib import sha256

from ...benchmarks.tabletop.setup import ROOT

PDF = ROOT / "2207.05608v1.pdf"
DIGEST = "ecf30268add2af672291ad65b53c9fd87801f6490b0af195b12db1dedee0f2b9"


def install():
    ROOT.mkdir(parents=True, exist_ok=True)
    if not PDF.exists():
        with urllib.request.urlopen("https://arxiv.org/pdf/2207.05608v1", timeout=60) as response:
            raw = response.read(12_000_000)
        if sha256(raw).hexdigest() != DIGEST:
            raise ValueError("Inner Monologue 논문 파일 검증 실패")
        PDF.write_bytes(raw)
    examples("scene")


@lru_cache(maxsize=4)
def examples(mode):
    if not PDF.is_file() or sha256(PDF.read_bytes()).hexdigest() != DIGEST:
        raise ValueError(
            "Inner Monologue 예시를 설치하세요. python -m vai_robotics.agentic.benchmarks.tabletop.setup"
        )
    raw = subprocess.check_output(["pdftotext", "-layout", str(PDF), "-"], text=True, timeout=10)
    text = raw.split("Listing 1: Prompt in Inner Monologue on Simulated Tabletop Rearrangement", 1)[1]
    lines = re.sub(r"\n +", " ", text.split("Listing 2:", 1)[0]).strip().splitlines()
    if sum(line.startswith("Robot action:") for line in lines) != 10:
        raise ValueError("논문의 시뮬레이션 예시를 불러오지 못했습니다.")
    if mode == "scene":
        return "\n".join(lines)
    result = []
    # Only the scene-feedback listing is published. Reuse its observable actions
    # for the ablations, without leaking any achieved goals into weaker conditions.
    for i, line in enumerate(lines):
        if line.startswith("Robot action:"):
            block = re.search("Pick the (.+?) and place", line).group(1)
            achieved = block.casefold() in lines[i + 1].casefold()
            if mode == "objects" and not achieved:
                continue
            result.append(line)
            if mode in ("success", "both"):
                result.append("Success: " + ("yes" if achieved else "no"))
        elif line.startswith("Scene: You have"):
            if mode == "both":
                result.append(line)
        elif line.startswith("Robot thought:"):
            if mode == "both" and "Goal state" in line:
                result.append(line)
        elif line:
            result.append(line)
    return "\n".join(result)
