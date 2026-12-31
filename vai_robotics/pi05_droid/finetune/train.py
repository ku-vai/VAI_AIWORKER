"""Fine-tune a pi05_droid model with OpenPI's JAX training code.

The training step follows scripts/train.py of the pinned OpenPI commit, which its package does not contain
(Apache License 2.0). Different are the mixture of datasets, the local log instead of W&B, and that only trained
weights are averaged and saved. Averaging the fixed ones in bfloat16 would slowly change them, and copying them
for every checkpoint takes more memory than a desktop has. `merge` adds them again.
"""

import dataclasses
import functools
import json
import os
import shutil
import subprocess
import time

import numpy as np

from .. import HORIZON
from ..models import INFO_FILE, MODELS, TRAINS, find_model, steps
from ..serve import prepare_openpi
from .data import Demonstrations, robot_settings, sampling_weights
from .weights import checkpointer, read_params, write_params


_FULL_TRAINING_GB = 70  # OpenPI's README
_ACTION_DIMS = 8  # seven joints and the gripper
_GPU_SHARE = .85
_FREE_DISK_GB = 60  # Two checkpoints exist while one replaces the other. All weights take up to 27 GB each.
_GROUP_BYTES = 2e9
_FREE_MEMORY_GB = 28  # the base model in float32 and the processes that read the data


def _config(setup, base, directory, *, workers):
    from openpi.shared import nnx_utils
    from openpi.training import config, optimizer
    import flax.nnx as nnx

    language, action, frozen = TRAINS[setup.trains]
    return config.TrainConfig(
        name="vai", exp_name=directory.name, checkpoint_base_dir=str(directory.parent),
        model=dataclasses.replace(config.get_config("pi05_droid").model, paligemma_variant=language,
                                  action_expert_variant=action),
        data=config.LeRobotDROIDDataConfig(
            repo_id="local/droid", base_config=config.DataConfig(prompt_from_task=True),
            # The base's own statistics. New ones would change the meaning of the inputs and outputs it has learned.
            assets=config.AssetsConfig(assets_dir=str(base.path / "assets"), asset_id="droid")),
        freeze_filter=nnx_utils.PathRegex(frozen) if frozen else nnx.Nothing,
        lr_schedule=optimizer.CosineDecaySchedule(setup.warmup_steps, setup.peak_lr, setup.decay_steps, setup.end_lr),
        ema_decay=setup.ema_decay or None, seed=setup.seed, batch_size=setup.batch_size,
        num_workers=workers, num_train_steps=setup.steps, wandb_enabled=False,
    )


class ResumableSampler:
    """Draw frames at random by weight. A resumed training goes on with the frames it would have had next."""

    def __init__(self, weights, batch_size, seed, first=0):
        import torch

        # The loader starts again whenever this many frames are used up.
        self._batches = max(len(weights) // batch_size, 100)
        self._sampler = torch.utils.data.WeightedRandomSampler(
            torch.as_tensor(weights), num_samples=self._batches * batch_size,
            generator=torch.Generator().manual_seed(seed))
        self._batch_size, self._skip = batch_size, first

    def __len__(self):
        return len(self._sampler)

    def __iter__(self):
        while self._skip >= self._batches:
            list(self._sampler)
            self._skip -= self._batches
        skip, self._skip = self._skip, 0
        yield from list(self._sampler)[skip * self._batch_size:]


def _loader(config, data_config, tasks, pretrain, setup, *, first=0, held_out=False):
    """Yield batches of the training frames after the first ones, or of the held-out ones of our demonstrations."""
    from openpi import transforms
    from openpi.training import data_loader
    import torch

    def prepared(demonstrations):
        frames = data_loader.TransformedDataset(
            demonstrations.frames, [transforms.PromptFromLeRobotTask(demonstrations.tasks)])
        frames = data_loader.transform_dataset(frames, data_config)
        return torch.utils.data.Subset(frames, demonstrations.indices(held_out=held_out))

    parts = [[prepared(d) for d in group] for group in (tasks, [] if held_out else pretrain)]
    counts = [sum(map(len, part)) for part in parts]
    weights = sampling_weights(*counts, 1. if held_out else setup.task_share)
    sampler = ResumableSampler(weights, setup.batch_size, setup.seed, first)
    frames = torch.utils.data.ConcatDataset(sum(parts, []))
    if sum(counts) < setup.batch_size:
        raise ValueError(f"{sum(counts)} frames are less than one batch of {setup.batch_size}.")
    return data_loader.DataLoaderImpl(data_config, data_loader.TorchDataLoader(
        frames, setup.batch_size, sampler=sampler, num_workers=0 if held_out else config.num_workers, seed=setup.seed))


def _initial_state(config, base, rng, mesh):
    """Load the base model and return the state and its sharding."""
    from flax import nnx, traverse_util
    import jax
    import jax.numpy as jnp
    from openpi.shared import nnx_utils
    from openpi.training import optimizer, sharding, utils

    tx = optimizer.create_optimizer(config.optimizer, config.lr_schedule)

    def init(rng, weights=None):
        model = config.model.create(jax.random.split(rng)[1])
        if weights is not None:
            graph, state = nnx.split(model)
            state.replace_by_pure_dict(weights)
            model = nnx.merge(graph, state)
        params = nnx_utils.state_map(nnx.state(model), config.freeze_filter,
                                     lambda p: p.replace(p.value.astype(jnp.bfloat16)))
        trained = params.filter(config.trainable_filter)
        return utils.TrainState(
            step=0, params=params, model_def=nnx.graphdef(model), tx=tx, opt_state=tx.init(trained),
            ema_decay=config.ema_decay, ema_params=None if config.ema_decay is None else trained)

    shapes = jax.eval_shape(init, rng)
    state_sharding = sharding.fsdp_sharding(shapes, mesh)
    wanted = traverse_util.flatten_dict(shapes.params.to_pure_dict(), sep="/")
    weights = read_params(base.path / "params")
    # LoRA weights are not in the base. The model initializes them.
    if (weights.keys() != {key for key in wanted if "lora" not in key}
            or any(weights[key].shape != wanted[key].shape for key in weights)):
        raise ValueError(f"The weights of {base.name} do not fit this model.")
    weights = traverse_util.unflatten_dict(weights, sep="/")
    everywhere = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    state = jax.jit(init, donate_argnums=(1,), in_shardings=everywhere, out_shardings=state_sharding)(rng, weights)
    return jax.block_until_ready(state), state_sharding


def squared_errors(model, rng, observation, actions, *, train):
    """Return the flow matching errors for each action dimension, whose mean is OpenPI's Pi0.compute_loss."""
    import jax
    import jax.numpy as jnp
    from openpi.models.model import preprocess_observation
    from openpi.models.pi0 import make_attn_mask

    preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
    observation = preprocess_observation(preprocess_rng, observation, train=train)
    noise = jax.random.normal(noise_rng, actions.shape)
    time = jax.random.beta(time_rng, 1.5, 1, actions.shape[:-2]) * .999 + .001
    noisy = time[..., None, None] * noise + (1 - time[..., None, None]) * actions
    prefix, prefix_mask, prefix_ar = model.embed_prefix(observation)
    suffix, suffix_mask, suffix_ar, condition = model.embed_suffix(observation, noisy, time)
    mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
    (_, output), _ = model.PaliGemma.llm(
        [prefix, suffix], mask=make_attn_mask(mask, jnp.concatenate([prefix_ar, suffix_ar])),
        positions=jnp.cumsum(mask, axis=1) - 1, adarms_cond=[None, condition])
    return jnp.square(model.action_out_proj(output[:, -actions.shape[1]:]) - (noise - actions))


def _loss(setup, model, rng, batch, *, train):
    errors = squared_errors(model, rng, *batch, train=train)
    return errors[..., :_ACTION_DIMS if setup.ignore_padding else None].mean()


def _step(config, setup, rng, state, batch):
    from flax import nnx
    import jax
    import optax

    model = nnx.merge(state.model_def, state.params)
    model.train()

    def loss_fn(model, rng):
        return _loss(setup, model, rng, batch, train=True)

    loss, grads = nnx.value_and_grad(loss_fn, argnums=nnx.DiffState(0, config.trainable_filter))(
        model, jax.random.fold_in(rng, state.step))
    trained = state.params.filter(config.trainable_filter)
    updates, opt_state = state.tx.update(grads, state.opt_state, trained)
    trained = optax.apply_updates(trained, updates)
    nnx.update(model, trained)
    params = nnx.state(model)
    new = dataclasses.replace(state, step=state.step + 1, params=params, opt_state=opt_state)
    if state.ema_decay is not None:
        average = jax.tree.map(lambda old, new: state.ema_decay * old + (1 - state.ema_decay) * new,
                               state.ema_params, trained)
        new = dataclasses.replace(new, ema_params=average)
    return new, {"loss": loss, "grad_norm": optax.global_norm(grads)}


def _averaged(config, state):
    """Return the trained weights to keep: their moving average if there is one."""
    return state.params.filter(config.trainable_filter) if state.ema_params is None else state.ema_params


def _held_out_loss(config, setup, model_def, params, average, rng, batch):
    from flax import nnx

    model = nnx.merge(model_def, nnx.State.merge(params.filter(nnx.Not(config.trainable_filter)), average))
    model.eval()
    return _loss(setup, model, rng, batch, train=False)


def _resume_leaves(config, state):
    """Return what is needed to continue besides the kept weights: the optimizer and, with an average, the weights."""
    import jax

    weights = None if state.ema_params is None else state.params.filter(config.trainable_filter)
    return jax.tree.flatten((state.opt_state, weights))


def _resume_groups(leaves):
    """Split the arrays into groups that are small enough to copy from the GPU at once."""
    groups, size = [{}], 0
    for i, leaf in enumerate(leaves):
        if groups[-1] and size + leaf.nbytes > _GROUP_BYTES:
            groups.append({})
            size = 0
        groups[-1][str(i)] = leaf
        size += leaf.nbytes
    return {str(i): group for i, group in enumerate(groups)}


def _without_cache(array):
    """Return the same GPU memory as a new array. JAX keeps the copy in RAM for as long as the copied array exists."""
    import jax

    return jax.make_array_from_single_device_arrays(
        array.shape, array.sharding, [shard.data for shard in array.addressable_shards])


def _save(directory, state, config, data_config, info, *, keep):
    """Write <step>/ completely before it gets its name, then remove the previous one unless it is kept."""
    from flax import traverse_util
    from openpi.shared import normalize

    before, step = steps(directory), int(state.step)
    staged = directory / f".{step}.partial"
    if staged.exists():
        shutil.rmtree(staged)  # left by an interrupted run
    average = traverse_util.flatten_dict(_averaged(config, state).to_pure_dict(), sep="/")
    write_params(staged / "params", {key: _without_cache(value) for key, value in average.items()})
    del average
    with checkpointer() as writer:
        for name, group in _resume_groups(_resume_leaves(config, state)[0]).items():
            writer.save(staged / "resume" / name, {key: _without_cache(value) for key, value in group.items()})
    normalize.save(staged / "assets" / data_config.asset_id, data_config.norm_stats)
    (staged / INFO_FILE).write_text(json.dumps(dict(info, step=step), indent=2) + "\n", encoding="utf-8")
    staged.rename(directory / str(step))
    for old in before:
        shutil.rmtree(old / "resume", ignore_errors=True)
        if not (keep and int(old.name) % keep == 0):
            shutil.rmtree(old)


def _restore(path, state, config):
    """Continue from a checkpoint. The initial state gives the structure and the weights that stay fixed."""
    import jax
    import orbax.checkpoint as ocp

    def load(folder, item):
        restore = jax.tree.map(lambda _: ocp.ArrayRestoreArgs(restore_type=np.ndarray), item)
        with checkpointer() as reader:
            return reader.restore(folder, ocp.args.PyTreeRestore(item=item, restore_args=restore))

    def put(old, new):
        """Reuse the place of the old array. New ones next to it would leave no room for the training step."""
        sharding = old.sharding
        old.delete()
        return jax.device_put(new, sharding)

    leaves, structure = _resume_leaves(config, state)
    average = _averaged(config, state)
    restored = []
    for name, group in _resume_groups(leaves).items():
        saved = load(path / "resume" / name, group)
        restored += [put(old, saved[key]) for key, old in group.items()]
    opt_state, trained = jax.tree.unflatten(structure, restored)
    saved = load(path / "params", {"params": average.to_pure_dict()})["params"]
    average.replace_by_pure_dict(jax.tree.map(put, average.to_pure_dict(), saved))
    trained, ema = (average, None) if state.ema_params is None else (trained, average)
    return dataclasses.replace(state, step=int(path.name), opt_state=opt_state, ema_params=ema,
                               params=type(state.params).merge(state.params, trained))


def _check_machine(setup, directory):
    import jax
    import psutil

    if jax.default_backend() != "gpu":
        raise ValueError("Training needs an NVIDIA GPU.")
    memory = sum(device.memory_stats()["bytes_limit"] for device in jax.devices()) / _GPU_SHARE / 1e9
    if setup.trains == "all" and memory < _FULL_TRAINING_GB:
        raise ValueError(f"Training all weights needs about {_FULL_TRAINING_GB} GB of GPU memory, {memory:.0f} GB "
                         "are available. Use lora_language here or run this setup on a larger GPU.")
    free = psutil.virtual_memory().available / 1e9
    if free < _FREE_MEMORY_GB:
        raise ValueError(f"{free:.0f} GB of memory are free, {_FREE_MEMORY_GB} GB are needed. Close other programs.")
    free = shutil.disk_usage(directory.parent).free / 1e9
    if free < _FREE_DISK_GB:
        raise ValueError(f"{free:.0f} GB of disk are free, {_FREE_DISK_GB} GB are needed for checkpoints.")


def _commit():
    result = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=MODELS.parents[1], capture_output=True,
                            text=True)
    return result.stdout.strip() or None


def train(name, setup, setup_name, data, *, pretrain_data=(), base="pi05_droid", holdout=0, save_every=500,
          keep_every=None, workers=4, resume=False):
    """Train and save to checkpoints/pi05_droid/<name>/<step>. The last checkpoint can be resumed."""
    base = find_model(base)
    if base.positions:
        raise ValueError(f"{base.name} uses joint positions, but this training makes joint velocities from demonstrations.")
    directory = MODELS / name
    if directory.exists() and not resume:
        raise ValueError(f"{directory} already exists. Choose another name or use --resume.")
    prepare_openpi()
    # Allocating at once avoids fragmentation. The rest is left for the desktop. Settings of the shell that suit
    # other programs, such as the slow "platform" allocator, are replaced.
    os.environ.update(XLA_PYTHON_CLIENT_PREALLOCATE="true", XLA_PYTHON_CLIENT_ALLOCATOR="default",
                      XLA_PYTHON_CLIENT_MEM_FRACTION=str(_GPU_SHARE))
    tasks = [Demonstrations(path, holdout=holdout) for path in data]
    pretrain = [Demonstrations(path) for path in pretrain_data]
    robot = robot_settings(tasks)
    base.check_robot(**robot)
    sampling_weights(1, len(pretrain), setup.task_share)  # Report a missing dataset before loading the model.

    import jax
    from openpi.training import sharding

    MODELS.mkdir(parents=True, exist_ok=True)
    _check_machine(setup, directory)
    info = dict(name=name, kind="finetuned", trains=setup.trains, setup_name=setup_name, setup=setup.record(),
                base=base.record(), robot=robot, tasks=sorted({t for d in tasks for t in d.tasks.values()}),
                data=[d.record() for d in tasks], pretrain_data=[d.record() for d in pretrain],
                horizon=HORIZON, commit=_commit())
    if resume:
        if not steps(directory):
            raise ValueError(f"{directory} has no checkpoint to resume. Remove it and start again.")
        last = steps(directory)[-1]
        before = json.loads((last / INFO_FILE).read_text(encoding="utf-8"))
        changed = [key for key in info if key not in ("commit",) and before.get(key) != json.loads(json.dumps(info[key]))]
        if changed:
            raise ValueError(f"{name} was started with other settings: {changed}")
    config = _config(setup, base, directory, workers=workers)
    data_config = config.data.create(config.assets_dirs, config.model)
    batches = iter(_loader(config, data_config, tasks, pretrain, setup, first=int(last.name) if resume else 0))
    batch = next(batches)
    held_out = next(iter(_loader(config, data_config, tasks, [], setup, held_out=True))) if holdout else None

    mesh = sharding.make_mesh(jax.device_count())
    train_rng, init_rng = jax.random.split(jax.random.key(setup.seed))
    state, state_sharding = _initial_state(config, base, init_rng, mesh)
    if resume:
        state = _restore(last, state, config)
    directory.mkdir(exist_ok=True)
    everywhere = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    by_batch = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    step_fn = jax.jit(functools.partial(_step, config, setup), in_shardings=(everywhere, state_sharding, by_batch),
                      out_shardings=(state_sharding, everywhere), donate_argnums=(1,))
    held_out_fn = jax.jit(functools.partial(_held_out_loss, config, setup))
    trained = sum(x.size for x in jax.tree.leaves(state.params.filter(config.trainable_filter)))
    print(f"Training {trained / 1e6:.0f} M weights of {base.name} with {setup_name} on "
          f"{sum(len(d.indices()) for d in tasks)} task and {sum(len(d.indices()) for d in pretrain)} DROID frames",
          flush=True)

    losses, start, first = [], time.monotonic(), int(state.step)
    with open(directory / "log.jsonl", "a", encoding="utf-8") as log:
        for step in range(first + 1, setup.steps + 1):
            with sharding.set_mesh(mesh):
                state, metrics = step_fn(train_rng, state, batch)
            losses.append(metrics)
            save = step % save_every == 0 or step == setup.steps
            if step == first + 1 or step % 20 == 0 or save:
                row = {key: float(np.mean([jax.device_get(m[key]) for m in losses])) for key in losses[0]}
                if held_out is not None and (save or step == first + 1):
                    row["held_out_loss"] = float(held_out_fn(
                        state.model_def, state.params, _averaged(config, state), train_rng, held_out))
                losses, elapsed = [], time.monotonic() - start
                log.write(json.dumps({"step": step, "elapsed_s": round(elapsed, 1)} | row) + "\n")
                log.flush()
                left = elapsed / (step - first) * (setup.steps - step) / 60
                print(f"step {step}/{setup.steps} | " + " | ".join(f"{k} {v:.4f}" for k, v in row.items())
                      + f" | {left:.0f} min left", flush=True)
                if not np.isfinite(row["loss"]):
                    raise RuntimeError("The loss is not finite. The last checkpoint is from before this step.")
            if save:
                _save(directory, state, config, data_config, info, keep=keep_every)
            if step < setup.steps:
                batch = next(batches)
    print(f"Saved {directory / str(setup.steps)}. Make a model to run with: finetune merge {name} --alpha 1")
    return directory
