"""Average a fine-tuned model with the model it started from: RETAIN, https://arxiv.org/abs/2512.08333

    merged = (1 - alpha) * base + alpha * finetuned

with separate alphas for the vision encoder, the language model and the action expert (equations 2 and 3).
Merging a model that was itself trained on a merged one gives the sequential version (equation 4).
"""

import json
import re
import shutil

import numpy as np

from ..models import INFO_FILE, MODELS, TRAINS, find_model, find_training
from .weights import read_params, write_params


PARTS = "vision", "language", "action"
_FREE_DISK_GB = 15
_FREE_MEMORY_GB = 28


def part(path):
    """Tell which part of the model a weight belongs to."""
    if path.startswith("PaliGemma/img/"):
        return "vision"
    if path.startswith("PaliGemma/llm/") and not re.fullmatch(r".*_1(/.*)?", path):
        return "language"
    return "action"  # including the projections of actions and flow matching time


def _lora_keys(path):
    """Return where OpenPI's Einsum and FeedForward layers keep the LoRA weights of this weight."""
    prefix = path.removesuffix("w") if path.endswith("/w") else path + "_"
    return prefix + "lora_a", prefix + "lora_b"


def lora_change(path, a, b):
    """Return the change of the weight that has the same effect as its LoRA weights. Their scale is 1 in OpenPI."""
    if "attn_vec_einsum" in path:
        # OpenPI sums over the heads after the first factor, so every head uses the sum of the second ones.
        b = b.sum(axis=-3, keepdims=True)
    return a @ b


def merge_params(base, trained, alphas, frozen=None):
    """Merge flat dictionaries of weights. Both are emptied to save memory.

    `trained` lacks the weights that stayed fixed, whose paths match `frozen`. They may have LoRA weights instead.
    """
    merged = {}
    for path in list(base):
        before = np.asarray(base.pop(path), np.float32)
        alpha = np.float32(alphas[part(path)])
        if path in trained:
            after = np.asarray(trained.pop(path), np.float32)
            if after.shape != before.shape:
                raise ValueError(f"{path} has another shape in the fine-tuned model.")
            merged[path] = (1 - alpha) * before + alpha * after
        elif not (frozen and re.fullmatch(frozen, path)):
            raise ValueError(f"{path} is missing in the fine-tuned model.")
        elif _lora_keys(path)[0] in trained:
            change = lora_change(path, *(np.asarray(trained.pop(key), np.float32) for key in _lora_keys(path)))
            merged[path] = before + alpha * change
        else:
            merged[path] = before
    if trained:
        raise ValueError(f"The fine-tuned model has other weights: {sorted(trained)[:3]}")
    return merged


def _check_machine():
    import psutil

    memory, disk = psutil.virtual_memory().available / 1e9, shutil.disk_usage(MODELS).free / 1e9
    if memory < _FREE_MEMORY_GB:
        raise ValueError(f"{memory:.0f} GB of memory are free, merging needs {_FREE_MEMORY_GB} GB. Close other programs.")
    if disk < _FREE_DISK_GB:
        raise ValueError(f"{disk:.0f} GB of disk are free, a merged model needs {_FREE_DISK_GB} GB.")


def merged_control(base, trained, follow):
    """Return how the arm follows the merged model: like the "trained" model or like its "base".

    Joint position models can differ here. The public one learned commands, which are ahead of the arm, ours learned
    the poses it reached. Averaged weights are in between.
    """
    control, original = trained.info.get("control"), base.info.get("control")
    if (control or {}).get("positions", False) != base.positions:
        raise ValueError("One model uses joint positions and the other velocities, so their weights do not match.")
    if follow == "base" and control:
        control = dict(control, response=original["response"])
    return control


def merge(finetuned, name, alphas, follow="trained"):
    """Save the merged model to checkpoints/pi05_droid/<name>. The base is the one recorded by the training."""
    model = find_training(finetuned)
    if alphas.keys() != set(PARTS) or not all(0 <= alpha <= 1 for alpha in alphas.values()):
        raise ValueError(f"Expected an alpha from 0 to 1 for each of {', '.join(PARTS)}.")
    record = model.info["base"]
    base = find_model(record["name"] if record["kind"] == "public" else record["path"])
    if base.info["name"] != record["name"] or base.info.get("alphas") != record.get("alphas"):
        raise ValueError(f"The base {record['name']} at {base.path} has changed since the training.")
    stats = "assets/droid/norm_stats.json"
    if json.loads((base.path / stats).read_text()) != json.loads((model.path / stats).read_text()):
        raise ValueError("The two models use different normalization statistics, so their weights do not match.")
    control = merged_control(base, model, follow)
    output = MODELS / name
    if output.exists():
        raise ValueError(f"{output} already exists. Choose another name.")
    _check_machine()
    merged = merge_params(read_params(base.path / "params"), read_params(model.path / "params"), alphas,
                           TRAINS[model.info["trains"]].frozen)
    staged = output.with_name(f".{output.name}.partial")
    if staged.exists():
        shutil.rmtree(staged)  # left by an interrupted merge
    try:
        write_params(staged / "params", merged)
        shutil.copytree(model.path / "assets", staged / "assets")
        info = dict(model.info, name=name, kind="merged", alphas=alphas, finetuned=str(model.path))
        if control:
            info.update(control=control, follow=follow)
        (staged / INFO_FILE).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        staged.rename(output)
    finally:
        shutil.rmtree(staged, ignore_errors=True)
    return output
