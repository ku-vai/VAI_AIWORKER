"""Draw the policy inputs and the task bar shown over the MuJoCo scene."""

import base64
from functools import lru_cache
from io import BytesIO
import textwrap

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from .. import DROID_HZ


PANEL_SIZE = 424, 1190
BAR_HEIGHT = 116
_DARK, _FIELD, _LIGHT, _MUTED = "#10202d", "#0a151e", "#f1f7fb", "#a9bfd3"
_ACCENT, _STOP, _SELECTION, _HINT = "#68e4c7", "#d9584f", "#28566a", "#5d7387"
_WARNING = "#ffb84d"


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


def draw_camera(name, image, width, height, error=""):
    """Draw a live camera image with its name, or the reason why there is none."""
    view = Image.new("RGB", (width, height), _FIELD)
    draw = ImageDraw.Draw(view)
    if image is not None:
        view.paste(ImageOps.contain(image, (width, height)))
    size = max(11, round(height / 20))
    text = f"{name}   {'LIVE' if image is not None else 'NO SIGNAL'}"
    draw.rectangle((0, 0, _font(size).getlength(text) + size, 1.6 * size), fill=_DARK if image is not None else _STOP)
    draw.text((size / 2, .8 * size), text, anchor="lm", font=_font(size), fill=_ACCENT if image is not None else _LIGHT)
    for i, row in enumerate(textwrap.wrap(error if image is None else "", width=max(20, round(1.6 * width / size)))[:5]):
        draw.text((size / 2, (2.6 + 1.4 * i) * size), row, font=_font(size, not row.isascii()), fill=_MUTED)
    return np.asarray(view)


def draw_sign(title, text, scale, *, alarm=False):
    """Draw a short text with a title, for example the name of the policy's model."""
    size, title = round(24 * scale), f"{title}   "
    font = _font(size)
    start = font.getlength(title) + size / 2
    sign = Image.new("RGB", (round(start + font.getlength(text) + size / 2), round(1.7 * size)),
                     _STOP if alarm else _DARK)
    draw = ImageDraw.Draw(sign)
    draw.text((size / 2, .85 * size), title, anchor="lm", font=font, fill=_LIGHT if alarm else _MUTED)
    draw.text((start, .85 * size), text, anchor="lm", font=font, fill=_LIGHT if alarm else _ACCENT)
    return np.asarray(sign)


@lru_cache(maxsize=2)
def draw_phone(url, height):
    """Draw the address of the page for phones as a QR code with the text below."""
    import cv2

    code = np.pad(cv2.QRCodeEncoder.create().encode(url), 2, constant_values=255)  # OpenCV leaves half the margin.
    size, text = max(8, round(height / 15)), url.removeprefix("http://").partition("/")[0]
    pixels = max(2, (height - 2 * size) // len(code))
    code = Image.fromarray(np.kron(code, np.ones((pixels, pixels), np.uint8)))
    width = max(code.width, round(_font(size).getlength(text)) + size)
    sign = Image.new("RGB", (width, code.height + 2 * size), _DARK)
    sign.paste(code.convert("RGB"), ((width - code.width) // 2, 0))
    ImageDraw.Draw(sign).text((width / 2, code.height + size), text, anchor="mm", font=_font(size), fill=_LIGHT)
    return np.asarray(sign)


def draw_filtered(filtered, scale):
    """Draw how many actions of the run each limit changed. A limit that changes the current one is highlighted."""
    size = round(20 * scale)
    font, height = _font(size), 1.6 * size
    columns = [size * x for x in (.6, 6.6, 9.9, 13.2, 20.)]
    total, kinds = filtered["actions"], [(k, v) for k, v in filtered.items() if k != "actions"]
    rows = [(("FILTERED", f"{total} actions", "", "", ""), _MUTED)]
    for name, kind in kinds:
        amount = lambda value: f"{value:.0f} {kind['unit']}"
        cells = (name.capitalize(), str(kind["count"]), f"{kind['count'] / max(1, total):.0%}",
                 f"max {amount(kind['largest'])}", f"now {amount(kind['now'])}" if kind["now"] else "")
        rows.append((cells, _WARNING if kind["now"] else _LIGHT if kind["count"] else _MUTED))
    sign = Image.new("RGB", (round(26.8 * size), round(height * len(rows) + .4 * size)), _DARK)
    draw = ImageDraw.Draw(sign)
    for i, (cells, colour) in enumerate(rows):
        for x, cell in zip(columns, cells):
            draw.text((x, .2 * size + (i + .5) * height), cell, anchor="lm", font=font, fill=colour)
    return np.asarray(sign)


def draw_task_bar(line, status, buttons, width, scale, *, editable=True):
    """Return the RGB task bar with the rectangles of its text field and buttons, in pixels from its top left.

    Buttons are placed from the right. An empty name leaves its place blank.
    """
    px = lambda value: round(value * scale)
    bar = Image.new("RGB", (width, px(BAR_HEIGHT)), _DARK)
    draw = ImageDraw.Draw(bar)
    draw.text((px(20), px(12)), status, fill=_MUTED, font=_font(px(20), not status.isascii()))

    top, bottom = px(48), px(100)
    places = [(width - px(172 + 162 * i), top, width - px(20 + 162 * i), bottom) for i in range(len(buttons))]
    for button, push in zip(buttons, places):
        if not button:
            continue
        draw.rounded_rectangle(push, px(8), fill=_STOP if button == "STOP" else _ACCENT)
        draw.text(((push[0] + push[2]) / 2, (top + bottom) / 2), button, anchor="mm", font=_font(px(20)),
                  fill="#ffffff" if button == "STOP" else _DARK)

    field = (px(20), top, places[-1][0] - px(14), bottom)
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
    return np.asarray(bar), field, places
