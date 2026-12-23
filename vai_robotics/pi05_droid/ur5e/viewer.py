"""Mirror the simulation in a separate native MuJoCo window, then replay it."""

import base64
from contextlib import contextmanager
from functools import lru_cache
from io import BytesIO
import json
import os
import subprocess
import sys
import textwrap
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .. import DROID_HZ


PANEL_SIZE = 424, 1190


@lru_cache(maxsize=8)
def _font(size, cjk=False):
    try:
        if cjk:
            return ImageFont.truetype("NotoSansCJK-Regular.ttc", size, index=1)
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size)


def panel_size(width, height):
    """Fit the panel into a window without covering more than a third of its width."""
    scale = min(1., (width * .31) / PANEL_SIZE[0], (height - 24) / PANEL_SIZE[1])
    return tuple(max(1, round(v * scale)) for v in PANEL_SIZE)


def observation_panel(obs, width, height):
    """Draw exactly the two padded RGB inputs, plus the state sampled for this action chunk."""
    rgb = Image.open(BytesIO(base64.b64decode(obs["images"]))).convert("RGB")
    panel = Image.new("RGB", PANEL_SIZE, "#10202d")
    draw = ImageDraw.Draw(panel)
    accent, light, muted = "#68e4c7", "#f1f7fb", "#a9bfd3"

    def label(x, y, text, size=20, color=light):
        draw.text((x, y), text, fill=color, font=_font(size, not text.isascii()))

    label(20, 15, f"POLICY INPUT     {obs['index']:02d} / {obs['total']:02d}", 21, accent)
    prompt = obs["prompt"]
    lines = textwrap.wrap(prompt, width=29 if prompt.isascii() else 16, max_lines=2, placeholder="...")
    for i, line in enumerate(lines):
        label(20, 49 + 28 * i, line, 23)
    for i, name in enumerate(("FRONT", "WRIST")):
        y = 116 + 430 * i
        label(20, y, name, 20, accent)
        label(236, y, "RGB    224 x 224", 19, muted)
        image = rgb.crop((224*i, 0, 224*(i+1), 224))
        panel.paste(image.resize((384, 384), Image.Resampling.NEAREST), (20, y+32))
    label(20, 978, "PANDA JOINTS    rad", 19, muted)
    for i, q in enumerate(obs["joints"]):
        label(20 + 96 * (i % 4), 1011 + 31 * (i // 4), f"{q:+.3f}", 21)
    label(20, 1087, f"Gripper closure     {obs['closure']:.1%}", 21, accent)
    label(20, 1137, f"Update every {obs['horizon']} steps at {DROID_HZ} Hz", 19, muted)
    return np.asarray(panel.resize(panel_size(width, height), Image.Resampling.LANCZOS))


def spawn_window(module, *args):
    """Keep the interactive GLFW context isolated from offscreen rendering and JAX."""
    return subprocess.Popen(
        [sys.executable, "-m", module, *args],
        env={**os.environ, "MUJOCO_GL": "glfw"},
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, start_new_session=True,
    )


@contextmanager
def open_viewer():
    process = spawn_window(__name__)

    def send(qpos, *, observation=None):
        if process.poll() is not None:
            return False
        try:
            print(json.dumps([qpos.tolist(), observation], allow_nan=False), file=process.stdin, flush=True)
        except BrokenPipeError:
            return False
        return True

    try:
        if process.stdout.readline().strip() != "ready":
            raise RuntimeError("Cannot open the MuJoCo viewer. Check the desktop display or omit --viewer.")
        yield send
    except BaseException:
        if process.poll() is None:
            process.terminate()
        process.wait()
        raise
    finally:
        process.stdout.close()
        # EOF lets the window replay independently after the policy releases GPU memory.
        try:
            process.stdin.close()
        except BrokenPipeError:
            pass


def set_default_view(camera):
    camera.lookat[:] = [-.08, .32, .32]
    camera.azimuth, camera.elevation, camera.distance = -130., -23., 1.45


def main():
    import glfw
    import mujoco
    from mujoco import viewer

    from .scene import build_model

    if not glfw.init() or not glfw.get_primary_monitor():
        raise SystemExit("The MuJoCo viewer requires an active desktop display.")
    model = build_model()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    paused = False

    def on_key(key):
        nonlocal paused
        if key == glfw.KEY_P:
            paused = not paused

    with viewer.launch_passive(model, data, key_callback=on_key,
                               show_left_ui=False, show_right_ui=False) as window:
        with window.lock():
            set_default_view(window.cam)
        window.set_texts((None, None, "UR5e  |  pi05_droid", "Waiting for inference"))
        window.sync()
        print("ready", flush=True)
        frames = []
        deadline = time.monotonic()
        panel_key = None

        def display(index, status):
            nonlocal deadline, panel_key
            data.qpos[:], observation = frames[index]
            data.time = (index + 1) / DROID_HZ
            mujoco.mj_forward(model, data)
            viewport = window.viewport
            if observation and viewport and viewport.height > 50 and viewport.width > 50:
                key = observation["index"], viewport.width, viewport.height
                if key != panel_key:
                    panel = observation_panel(observation, viewport.width, viewport.height)
                    h, w = panel.shape[:2]
                    window.set_images((mujoco.MjrRect(viewport.width - w - 12, (viewport.height-h)//2, w, h), panel))
                    panel_key = key
            window.set_texts((None, None, f"UR5e  |  pi05_droid     {status}", f"{data.time:5.1f} s"))
            window.sync()
            deadline = max(deadline + 1 / DROID_HZ, time.monotonic())
            time.sleep(max(0., deadline - time.monotonic()))

        latest = None
        for line in sys.stdin:
            if not window.is_running():
                return
            qpos, observation = json.loads(line)
            if observation is not None:
                latest = observation
            frames.append((qpos, latest))
            display(len(frames) - 1, "LIVE")
        index = 0
        while frames and window.is_running():
            display(index, "PAUSED    P to resume" if paused else "REPLAY    P to pause")
            if not paused:
                index = (index + 1) % len(frames)


if __name__ == "__main__":
    main()
