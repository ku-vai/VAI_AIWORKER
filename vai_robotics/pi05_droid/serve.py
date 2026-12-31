"""Serve an OpenPI JAX policy on loopback, independently of robot I/O."""

import dataclasses
import os
import time

from . import DROID_HZ, HORIZON
from .download import CACHE, assets_for
from .models import PUBLIC, find_model


def prepare_openpi(checkpoint=PUBLIC):
    """Check the files of a public model and point OpenPI and JAX to them. Call this before importing either."""
    for name, info in assets_for(checkpoint).items():
        path = CACHE / name
        if not path.is_file() or path.stat().st_size != info["size"]:
            raise RuntimeError(f"Missing or incomplete asset {name}. Run download {checkpoint} first.")
    os.environ["OPENPI_DATA_HOME"] = str(CACHE)
    os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(CACHE.parent / "jax-cache"))


def openpi_config(model):
    """Return OpenPI's configuration for pi05_droid, or the one it uses to serve pi05_droid_jointpos.

    The latter was trained on the distance from the current joints to every target. Its last step adds them again.
    """
    from openpi import transforms
    from openpi.policies import droid_policy
    from openpi.training import config

    droid = config.get_config("pi05_droid")
    if not model.positions:
        return droid
    outputs = [transforms.AbsoluteActions(transforms.make_bool_mask(7, -1)), droid_policy.DroidOutputs()]
    before = droid.data.data_transforms
    return dataclasses.replace(droid, data=dataclasses.replace(
        droid.data, data_transforms=lambda config: dataclasses.replace(before(config), outputs=outputs)))


def load_policy(seed=None, model=PUBLIC):
    """Load a public JAX checkpoint or one of our models. Local inference needs no server or socket.

    OpenPI starts its action noise from key 0. Give a seed to draw different noise.
    """
    model = find_model(model)
    prepare_openpi(model.public_name)
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

    try:
        import jax
        from openpi.policies import policy_config
    except ModuleNotFoundError as exc:
        raise RuntimeError(f"Install the local inference dependencies with uv. Missing {exc.name}.") from exc

    print("Loading", model.name, "on", jax.devices(), flush=True)
    policy = policy_config.create_trained_policy(openpi_config(model), model.path)
    if seed is not None:
        policy._rng = jax.random.key(seed)  # create_trained_policy does not pass a key on.
    return policy


def serve(port, model=PUBLIC):
    start = time.monotonic()
    model = find_model(model)
    policy = load_policy(model=model)
    from openpi.policies import droid_policy
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer

    example = droid_policy.make_droid_example()
    for key in ("observation/joint_position", "observation/gripper_position"):
        example[key] = example[key].astype("float32")
    actions = policy.infer(example)["actions"]
    if actions.shape != (HORIZON, 8):
        raise RuntimeError(f"Unexpected policy action shape {actions.shape}")
    print(f"{model.name} ready in {time.monotonic() - start:.1f}s on ws://127.0.0.1:{port}")
    WebsocketPolicyServer(policy, host="127.0.0.1", port=port,
                          metadata={"policy": model.public_name, "hz": DROID_HZ, "model": model.record()}).serve_forever()
