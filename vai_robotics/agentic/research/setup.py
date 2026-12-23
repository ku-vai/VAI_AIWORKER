"""Install or check isolated sources for the RoboLab research controllers."""
from __future__ import annotations

import argparse
import errno
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from . import checkouts as repos

PARTS = {
    "ml-amp": ("src",),
    "robolab-amp": ("robolab", "analysis", "assets", "pyproject.toml"),
    "robolab-astranomy": ("robolab", "analysis", "assets", "pyproject.toml", "policies"),
}
# Only fill missing packages in the Isaac 3.11 environment, in a private directory.
SDK = ("openai==2.28.0", "distro==1.9.0", "jiter==0.17.0")


def _run(*args, env=None, cwd=None):
    subprocess.run(args, env=env, cwd=cwd, check=True)


def _source(name, install):
    path = repos.CACHE / name
    if install and not path.exists():
        url = "apple-aiml-research/ml-amp" if name == "ml-amp" else "NVlabs/RoboLab"
        with tempfile.TemporaryDirectory(dir=repos.CACHE) as tmp:
            work = Path(tmp) / name
            _run("git", "init", "-q", work)
            _run("git", "remote", "add", "origin", f"https://github.com/{url}.git", cwd=work)
            _run("git", "fetch", "--depth=1", "origin", repos.VERSIONS[name], cwd=work)
            _run("git", "checkout", "--detach", "FETCH_HEAD", cwd=work,
                 env=dict(os.environ, GIT_LFS_SKIP_SMUDGE="1"))
            if name != "ml-amp":
                _run("git", "lfs", "pull", cwd=work)
            work.rename(path)
    repos.checkout(name)
    # Don't silently replace another checkout or run a locally edited policy.
    _run("git", "diff", "--quiet", "HEAD", "--", *[p for p in PARTS[name] if p != "assets"], cwd=path)
    if name != "ml-amp":
        files = subprocess.check_output(["git", "lfs", "ls-files"], text=True, cwd=path).splitlines()
        assets = [line for line in files if " assets/" in line]
        if not assets or any(" - assets/" in line for line in assets):
            raise RuntimeError(f"RoboLab 에셋을 내려받아 주세요. git -C {path} lfs pull")
    print(f"{name}  {repos.VERSIONS[name][:7]}", flush=True)


def _link(src, dest):
    try:
        os.link(src, dest)
    except OSError as exc:
        if exc.errno not in (errno.EXDEV, errno.EPERM, errno.EMLINK, errno.EACCES):
            raise
        shutil.copy2(src, dest)


def _share(name, share, install):
    destination = share / repos.mounted(name)
    if install and not destination.exists():
        with tempfile.TemporaryDirectory(dir=share) as tmp:
            stage = Path(tmp) / "staged"
            stage.mkdir(mode=0o700)
            for part in PARTS[name]:
                path = repos.CACHE / name / part
                if path.is_dir():
                    shutil.copytree(path, stage / part, copy_function=_link, symlinks=True,
                                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
                else:
                    _link(path, stage / part)
            stage.rename(destination)
    for part in PARTS[name]:
        if not (destination / part).exists():
            raise RuntimeError(f"컨테이너 공유 폴더에 {destination / part}가 필요합니다.")


def _workspace(install):
    container, _ = repos.simulator()
    info = subprocess.check_output(["docker", "inspect", "-f", "{{.State.Running}} {{.HostConfig.NetworkMode}}",
                                    container], text=True).strip()
    if info != "true host":
        raise RuntimeError("RoboLab 컨테이너가 호스트 네트워크로 실행 중이어야 합니다.")
    share = repos.shared_root()
    if install and not share.exists():
        # The bind mount itself may be owned by root. Create just our own subdirectory.
        with tempfile.TemporaryDirectory() as tmp:
            _run("docker", "cp", "-a", tmp, container + ":" + repos.MOUNT)
    if share.is_symlink() or not share.is_dir() or share.stat().st_uid != os.getuid():
        raise RuntimeError(f"현재 사용자 소유의 공유 폴더를 확인하세요. {share}")
    work = share / "work"
    if install:
        work.mkdir(mode=0o700, exist_ok=True)
    if not work.is_dir() or not os.access(work, os.W_OK):
        raise RuntimeError(f"실험용 폴더에 쓰기 권한이 필요합니다. {work}")
    return share


def _install_dependencies(share=None):
    uv = repos.CACHE / "uv"
    if not uv.is_file():
        uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("uv를 설치해 주세요.")
    amp = repos.CACHE / "amp-env"
    if not amp.exists():
        _run(uv, "venv", "--python", "3.11", amp)
    requirements = repos.CACHE / "amp-requirements.txt"
    _run(uv, "export", "--locked", "--no-emit-project", "--no-dev", "--format", "requirements-txt",
         "--output-file", requirements, "--quiet", cwd=repos.CACHE / "ml-amp")
    _run(uv, "pip", "sync", "--python", amp / "bin/python", "--require-hashes", requirements)
    if share is not None and not (share / "sdk311").exists():
        with tempfile.TemporaryDirectory(dir=share) as tmp:
            target = Path(tmp) / "sdk311"
            _run(uv, "pip", "install", "--target", target, "--python-version", "3.11",
                 "--only-binary", ":all:", "--no-deps", *SDK)
            target.rename(share / "sdk311")


def _check():
    root = repos.CACHE / "ml-amp"
    env = dict(os.environ, PYTHONPATH=str(root / "src"))
    _run(repos.CACHE / "amp-env/bin/python", "-B", "-c",
         "import sys, cv2, numpy, scipy, yaml, PIL; assert sys.version_info[:2] == (3, 11); "
         "from amp.kernel import sandbox; sandbox.require_ok(sandbox.self_test())", cwd=root, env=env)
    print("Apple AMP · Python 3.11 · sandbox OK", flush=True)
    container, python = repos.simulator()
    amp = f"{repos.MOUNT}/{repos.mounted('ml-amp')}/src"
    for name in ("robolab-amp", "robolab-astranomy"):
        root = f"{repos.MOUNT}/{repos.mounted(name)}"
        sdk = amp if name == "robolab-amp" else f"{repos.MOUNT}/sdk311"
        imports = ("from amp.robots.robolab import run" if name == "robolab-amp" else
                   "from policies.ai_native.agentic.run_config import DEFAULT_CAMERAS; "
                   "from importlib.metadata import version; import openai; "
                   f"assert all(version(k) == v for k,v in [s.split('==') for s in {SDK!r}])")
        _run("docker", "exec", "-w", root, "-e", f"PYTHONPATH={root}:{sdk}", container, python, "-B", "-c",
             "import os, sys, cv2, robolab; assert sys.version_info[:2] == (3, 11); "
             f"assert robolab.__file__.startswith('{root}/'); assert os.access('{repos.MOUNT}/work', os.W_OK); "
             + imports)
        print(f"{name} · container OK", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="다운로드 없이 기존 설치를 검사합니다.")
    parser.add_argument("--amp1-perception", action="store_true",
                        help="실물 SG2, 티셔츠, Tabletop용 AMP1 정책과 Python SDK를 준비합니다.")
    args = parser.parse_args(argv)
    install = not args.check
    try:
        if args.amp1_perception:
            if install:
                repos.CACHE.mkdir(parents=True, exist_ok=True)
            _source("ml-amp", install)
            if install:
                _install_dependencies()
            from .amp1.policy import load
            from .amp1.presets import PRESETS
            from .amp1.sensing.scene import library
            from .interaction.kernel import Kernel

            library()
            for preset in PRESETS.values():
                policy = load(preset.apple_harness)
                print(preset.id, policy.metadata["turn1_sha256"])
            with Kernel(lambda: None, amp_sdk=policy.sdk) as kernel:
                result, failed = kernel.run("import numpy, scipy, cv2; print(rh.Episode)", None)
                if failed:
                    raise RuntimeError(result)
            from amp.harnesses._sdk_amp1_basic import robolab_harness

            print(f"AMP1 · {repos.VERSIONS['ml-amp'][:7]} · perception + {robolab_harness.render_scene.__name__} OK")
            return
        share = _workspace(install)
        if install:
            repos.CACHE.mkdir(parents=True, exist_ok=True)
        for name in PARTS:
            _source(name, install)
            _share(name, share, install)
        if install:
            _install_dependencies(share)
        _check()
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"연구 환경 검사 실패 · {exc}\n")


if __name__ == "__main__":
    main()
