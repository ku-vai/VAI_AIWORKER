"""Draw the policy inputs and the task bar shown over the MuJoCo scene."""

import base64
from functools import lru_cache
from io import BytesIO
import textwrap

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .. import DROID_HZ


PANEL_SIZE = 424, 1190
BAR_HEIGHT = 116
_DARK, _FIELD, _LIGHT, _MUTED = "#10202d", "#0a151e", "#f1f7fb", "#a9bfd3"
_ACCENT, _STOP, _SELECTION, _HINT = "#68e4c7", "#d9584f", "#28566a", "#5d7387"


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


def draw_observation(obs, width, height):
    """Draw exactly the two padded RGB inputs, plus the state sampled for this action chunk."""
    rgb = Image.open(BytesIO(base64.b64decode(obs["images"]))).convert("RGB")
    panel = Image.new("RGB", PANEL_SIZE, _DARK)
    draw = ImageDraw.Draw(panel)

    def label(x, y, text, size=20, color=_LIGHT):
        draw.text((x, y), text, fill=color, font=_font(size, not text.isascii()))

    label(20, 15, f"POLICY INPUT     {obs['index']:02d} / {obs['total']:02d}", 21, _ACCENT)
    prompt = obs["prompt"]
    lines = textwrap.wrap(prompt, width=29 if prompt.isascii() else 16, max_lines=2, placeholder="...")
    for i, line in enumerate(lines):
        label(20, 49 + 28 * i, line, 23)
    for i, name in enumerate(("FRONT", "WRIST")):
        y = 116 + 430 * i
        label(20, y, name, 20, _ACCENT)
        label(236, y, "RGB    224 x 224", 19, _MUTED)
        image = rgb.crop((224*i, 0, 224*(i+1), 224))
        panel.paste(image.resize((384, 384), Image.Resampling.NEAREST), (20, y+32))
    label(20, 978, "PANDA JOINTS    rad", 19, _MUTED)
    for i, q in enumerate(obs["joints"]):
        label(20 + 96 * (i % 4), 1011 + 31 * (i // 4), f"{q:+.3f}", 21)
    label(20, 1087, f"Gripper closure     {obs['closure']:.1%}", 21, _ACCENT)
    label(20, 1137, f"Update every {obs['horizon']} steps at {DROID_HZ} Hz", 19, _MUTED)
    return np.asarray(panel.resize(panel_size(width, height), Image.Resampling.LANCZOS))


def draw_task_bar(line, status, button, width, scale, *, editable=True):
    """Return the RGB task bar with its text field and button rectangles, in pixels from its top left.

    An empty button leaves its place blank.
    """
    px = lambda value: round(value * scale)
    bar = Image.new("RGB", (width, px(BAR_HEIGHT)), _DARK)
    draw = ImageDraw.Draw(bar)
    draw.text((px(20), px(12)), status, fill=_MUTED, font=_font(px(20), not status.isascii()))

    top, bottom = px(48), px(100)
    push = (width - px(190), top, width - px(20), bottom)
    if button:
        draw.rounded_rectangle(push, px(8), fill=_STOP if button == "STOP" else _ACCENT)
        draw.text(((push[0] + push[2]) / 2, (top + bottom) / 2), button, anchor="mm", font=_font(px(21)),
                  fill="#ffffff" if button == "STOP" else _DARK)

    field = (px(20), top, push[0] - px(14), bottom)
    draw.rounded_rectangle(field, px(8), fill=_FIELD, outline=_ACCENT if editable else None, width=max(1, px(2)))
    font = _font(px(24), not line.text.isascii())
    inner = Image.new("RGB", (field[2] - field[0] - px(28), bottom - top - px(12)), _FIELD)
    text = ImageDraw.Draw(inner)
    middle, caret = inner.height / 2, font.getlength(line.text[:line.cursor]) if editable else 0
    left = min(0, inner.width - px(4) - caret)  # Scroll long tasks to keep the caret visible.
    if line.selected and editable:
        text.rectangle((left, 0, left + font.getlength(line.text), inner.height), fill=_SELECTION)
    if line.text:
        text.text((left, middle), line.text, anchor="lm", font=font, fill=_LIGHT)
    else:
        text.text((px(8), middle), "Describe the task in English", anchor="lm", font=font, fill=_HINT)
    if editable:
        text.rectangle((left + caret, 0, left + caret + max(1, px(2)), inner.height), fill=_ACCENT)
    bar.paste(inner, (field[0] + px(14), top + px(6)))
    return np.asarray(bar), field, push
