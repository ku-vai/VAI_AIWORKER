"""Read-only, calibrated sensor observations for FFW-SG2."""

from __future__ import annotations

import subprocess
import time
import zlib

import cv2

from . import geometry, transport


def measure(ip, views, depth, world_from_base, check, *, snapshot=None):
    try:
        payload = snapshot() if snapshot else transport.read(ip, views, depth, check)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError("AI Worker의 SSH 센서 연결을 확인하세요.") from exc
    frames = {}
    now = time.time_ns()
    errors = dict(payload["errors"])
    for name in views:
        if name in errors:
            continue
        try:
            frames[name] = geometry.decode(name, payload["frames"][name], depth, world_from_base, now)
        except (ValueError, KeyError, TypeError, RuntimeError, cv2.error, zlib.error) as exc:
            errors[name] = str(exc)[:300]
        check()
    stamps = [f.stamp_ns for f in frames.values()]
    if stamps and max(stamps) - min(stamps) > 100_000_000:
        errors["sync"] = "선택한 카메라 간 시각 차이가 100ms를 초과했습니다."
    return frames, errors


def capture(ip, views, depth, world_from_base, check, *, snapshot=None):
    frames, errors = measure(ip, views, depth, world_from_base, check, snapshot=snapshot)
    if errors:
        raise RuntimeError(" · ".join(f"{k} — {v}" for k, v in errors.items()))
    return frames
