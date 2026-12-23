"""Inference for the public CLIP-conditioned Transporter parameter file in Google's demo.

No framework deserialization or upstream code execution. The Flax checkpoint contains
convolution kernels in HWIO order. The model consumes a 224 x 224 orthographic RGB
projection with two positional channels and an L2-normalized CLIP text embedding.
"""

from __future__ import annotations

import math
import os
from functools import lru_cache

import numpy as np

from . import weights


def orthographic(table, rng, pixel_noise=3.0, depth_noise=0.003):
    """Project a noisy calibrated RGB-D view into the demo's 60 cm square workspace."""
    p = table.p
    center = np.array((0.0, -0.85, 0.4))
    camera = p.getQuaternionFromEuler([math.pi / 4 + math.pi / 48, math.pi, math.pi])
    rotation = np.asarray(p.getMatrixFromQuaternion(camera)).reshape(3, 3)
    view = p.computeViewMatrix(center, center + rotation[:, 2], -rotation[:, 1])
    near, far = 0.01, 10.0
    proj = p.computeProjectionMatrixFOV(90, 1.0, near, far)
    _, _, image, zbuf, _ = p.getCameraImage(
        720,
        720,
        viewMatrix=view,
        projectionMatrix=proj,
        shadow=1,
        renderer=p.ER_TINY_RENDERER,
        physicsClientId=table.client,
    )
    rgb = np.asarray(image).reshape(720, 720, 4)[:, :, :3].astype(np.int32)
    if pixel_noise:
        rgb += rng.normal(0.0, pixel_noise, rgb.shape).astype(np.int32)
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    z = near * far / (far - np.asarray(zbuf, dtype=np.float32).reshape(720, 720) * (far - near))
    if depth_noise:
        z += rng.normal(0.0, depth_noise, z.shape)
    y, x = np.indices(z.shape, dtype=np.float32)
    xyz = (np.stack([(x - 360) * z / 360, (y - 360) * z / 360, z], axis=-1) @ rotation.T) + center
    valid = np.all((xyz >= [-0.3, -0.8, 0]) & (xyz < [0.3, -0.2, 0.15]), axis=-1)
    points, colors = xyz[valid], rgb[valid]
    x, y = np.floor((points[:, :2] + [0.3, 0.8]) / 0.00267857).astype(int).clip(0, 223).T
    z = points[:, 2]
    order = np.argsort(z)
    color = np.zeros((224, 224, 3), np.uint8)
    height = np.zeros((224, 224), np.float32)
    at = (223 - y[order], x[order])
    color[at] = colors[order]
    height[at] = z[order]
    return color, height


def unproject(pixel, height):
    y, x = pixel
    return [float(x * 0.6 / 223 - 0.30), float(-0.2 - y * 0.6 / 223), float(height[y, x])]


def kernels(device):
    import msgpack
    import torch

    def tensor(code, payload):
        if code != 1:
            raise ValueError("Unsupported checkpoint array")
        shape, dtype, raw = msgpack.unpackb(payload)
        if dtype not in ("float32", "int32", "int64"):
            raise ValueError("Unsupported checkpoint dtype")
        data = torch.from_numpy(np.frombuffer(raw, dtype).reshape(shape).copy())
        if data.ndim == 4:
            data = data.permute(3, 2, 0, 1).contiguous()
        return data.to(device)

    return msgpack.unpackb(weights.path("ckpt_40000").read_bytes(), ext_hook=tensor, raw=False)["target"]


class Transporter:
    def __init__(self):
        weights.check()
        import torch
        from safetensors import safe_open
        from tokenizers import Tokenizer
        from transformers import CLIPTextConfig, CLIPTextModelWithProjection

        self.device = os.getenv("AGENTIC_TABLE_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
        self.weights = kernels(self.device)
        self.tokenizer = Tokenizer.from_file(str(weights.path("tokenizer.json")))
        config = CLIPTextConfig(bos_token_id=49406, eos_token_id=49407)
        self.encoder = CLIPTextModelWithProjection(config)
        with safe_open(str(weights.path("model.safetensors")), framework="pt") as f:
            self.encoder.load_state_dict({key: f.get_tensor(key) for key in self.encoder.state_dict()})
        self.encoder.to(self.device).eval()
        axis = torch.linspace(-1, 1, 224, device=self.device)
        self.coords = torch.stack(torch.meshgrid(axis, axis, indexing="ij"))[None]

    def network(self, name, x, embedding):
        import torch
        from torch.nn import functional as F

        def conv(w, t, stride=1):
            return F.conv2d(t, w["kernel"], w["bias"], stride=stride, padding=w["kernel"].shape[-1] // 2)

        params = self.weights[name]
        x = conv(params["conv0"], x)
        for i in range(16):
            if i == 8:
                x = torch.cat((x, embedding[:, :, None, None].expand_as(x)), dim=1)
            if i in (10, 12, 14):
                x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
            block = params[f"block{i}"]
            stride = 2 if i in (2, 4, 6) else 1
            hidden = F.relu(x)
            skip = conv(block["conv3"], hidden, stride) if "conv3" in block else x
            branch = conv(block["conv0"], hidden, stride)
            branch = conv(block["conv1"], F.relu(branch))
            x = skip + conv(block["conv2"], F.relu(branch))
        return conv(params["conv1"], x)

    def predict(self, rgb, text, rng, noise=0.0):
        import torch
        from torch.nn import functional as F

        def heatmap(t):
            grid = t[0, 0].float().cpu().numpy()
            if noise:
                grid += rng.normal(0.0, noise, grid.shape)
            if not np.isfinite(grid).all():
                raise ValueError("Non-finite Transporter scores")
            return grid

        with torch.inference_mode():
            tokens = torch.tensor([self.tokenizer.encode(text).ids], device=self.device)
            embedding = F.normalize(self.encoder(tokens).text_embeds, dim=-1)
            pixels = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1)[None].float() / 255
            x = torch.cat([pixels, self.coords], dim=1)
            grasp = heatmap(self.network("pick_net", x, embedding))
            v, u = np.unravel_index(grasp.argmax(), grasp.shape)
            # Pad each edge with the maximum along its own axis, as in the training pipeline.
            crop = np.pad(x.cpu().numpy(), [(0, 0), (0, 0), (32, 32), (32, 32)], mode="maximum")
            crop = torch.from_numpy(crop[:, :, v : v + 64, u : u + 64].copy()).to(self.device)
            query = self.network("q_net", crop, embedding)
            key = self.network("k_net", x, embedding)
            result = F.conv2d(F.pad(key, (31, 32, 31, 32)), query) / 4096
            place = heatmap(result)
        return grasp, place


@lru_cache(maxsize=1)
def load():
    return Transporter()


def release():
    """Release the visual model before loading another GPU-backed environment."""
    if load.cache_info().currsize:
        import torch

        load.cache_clear()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()


def predict(table, action, options, rng):
    color, height = orthographic(table, rng, options["rgb_noise"], options["depth_noise_mm"] * 0.001)
    text = f"Pick the {action['pick']} and place it on the {action['place']}."
    maps = load().predict(color, text, rng, options["heatmap_noise"])
    pixels = [np.clip(np.unravel_index(v.argmax(), v.shape), 20, 204).tolist() for v in maps]
    xyz = [unproject(p, height) for p in pixels]
    return xyz, {"text": text, "pick_yx": pixels[0], "place_yx": pixels[1]}, color, maps


def skill(table, session, action, step, turn):
    """Use predicted XY directly and a fixed grasp height. Never snap to hidden simulator poses."""
    import time

    import cv2

    started = time.monotonic()
    session.update(phase="perception", step=step)
    rng = np.random.default_rng([session.record["seed"], step])
    (pick, place), info, color, maps = predict(table, action, session.options, rng)
    session.check()
    elapsed = time.monotonic() - started
    meta = session.record["tabletop"]
    meta["skill_s"] = meta.get("skill_s", 0.0) + elapsed
    meta["device"] = load().device
    info.update(
        image=f"transport-{step}.png", step=step, seconds=elapsed, pick_xyz=pick.copy(), place_xyz=place.copy()
    )
    panels = [cv2.cvtColor(color, cv2.COLOR_RGB2BGR)]
    for heat, pixel in zip(maps, (info["pick_yx"], info["place_yx"]), strict=True):
        # Relative logit intensity highlights competing peaks rather than the background.
        intensity = (255 * np.exp(np.clip((heat - heat.max()) / 3, -30, 0))).astype(np.uint8)
        overlay = cv2.applyColorMap(intensity, cv2.COLORMAP_TURBO)
        panel = cv2.addWeighted(panels[0], 0.70, overlay, 0.50, 0)
        y, x = pixel
        cv2.drawMarker(panel, (x, y), (255, 255, 255), cv2.MARKER_CROSS, 12, 1)
        panels.append(panel)
    if not cv2.imwrite(str(session.folder / info["image"]), cv2.hconcat(panels)):
        raise RuntimeError("집기 예측 영상 저장 실패")
    turn.setdefault("perception", []).append(info)
    if session.options.get("motion") == "fixed":
        pick[2] = 0.021
        place[2] = max(0.0, min(0.14, place[2] - 0.005))
    return pick, place
