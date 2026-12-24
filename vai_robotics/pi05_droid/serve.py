"""Serve an OpenPI JAX policy on loopback, independently of robot I/O."""

import os
import time

from . import DROID_HZ, HORIZON
from .download import ASSETS, CACHE
from .models import PUBLIC, find_model


def prepare_openpi():
    """Check the downloaded files and point OpenPI and JAX to them. Call this before importing either."""
    for name, info in ASSETS.items():
        path = CACHE / name
        if not path.is_file() or path.stat().st_size != info["size"]:
            raise RuntimeError(f"Missing or incomplete asset {name}. Run the download command first.")
    os.environ["OPENPI_DATA_HOME"] = str(CACHE)
    os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(CACHE.parent / "jax-cache"))


def load_policy(seed=None, model=PUBLIC):
    """Load the public JAX checkpoint or a merged model. Local inference needs no server or socket.

    OpenPI starts its action noise from key 0. Give a seed to draw different noise.
    """
    prepare_openpi()
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    model = find_model(model)

    try:
        import jax
        from openpi.policies import policy_config
        from openpi.training import config
    except ModuleNotFoundError as exc:
        raise RuntimeError(f"Install the local inference dependencies with uv. Missing {exc.name}.") from exc

    print("Loading", model.name, "on", jax.devices(), flush=True)
    policy = policy_config.create_trained_policy(config.get_config("pi05_droid"), model.path)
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
                          metadata={"policy": "pi05_droid", "hz": DROID_HZ, "model": model.record()}).serve_forever()
