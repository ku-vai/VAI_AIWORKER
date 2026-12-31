"""Observation and action contract for the OpenPI pi05_droid checkpoint."""

from contextlib import contextmanager

import numpy as np
from openpi_client import image_tools, msgpack_numpy
from websockets.sync.client import connect

from . import DROID_HZ, HORIZON


def prepare_image(frame):
    if (not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[-1] != 3
            or frame.dtype != np.uint8 or not frame.size):
        raise ValueError("Expected a nonempty HWC RGB uint8 camera frame.")
    return image_tools.resize_with_pad(frame, 224, 224)


@contextmanager
def connect_policy(port, policies=("pi05_droid",)):
    """Use OpenPI's binary protocol with bounded connects, reads and graceful cleanup.

    `policies` names the kinds of actions the caller understands.
    """
    with connect(f"ws://127.0.0.1:{port}", compression=None, proxy=None, open_timeout=5, close_timeout=2,
                 max_size=1024 * 1024) as socket:
        metadata = msgpack_numpy.unpackb(socket.recv(timeout=10))
        if metadata.get("policy", "pi05_droid") not in policies or metadata.get("hz", DROID_HZ) != DROID_HZ:
            raise ValueError(f"Incompatible policy metadata: {metadata}")

        def infer(request):
            socket.send(msgpack_numpy.packb(request))
            reply = socket.recv(timeout=90)
            if isinstance(reply, str):
                raise RuntimeError(f"OpenPI inference failed: {reply}")
            return msgpack_numpy.unpackb(reply)

        infer.model = metadata.get("model", {"name": "pi05_droid"})  # for the record of an experiment
        yield infer


def prepare_inputs(state, images, prompt):
    """Assemble the exact observation sent to the local or remote OpenPI policy."""
    return {
        "observation/exterior_image_1_left": prepare_image(images["front"]),
        "observation/wrist_image_left": prepare_image(images["wrist"]),
        "observation/joint_position": state[:7],
        "observation/gripper_position": state[7:],
        "prompt": prompt,
    }


def infer_actions(infer, inputs):
    result = infer(inputs)
    actions = np.asarray(result.get("actions"))
    if actions.shape != (HORIZON, 8) or actions.dtype.kind != "f" or not np.isfinite(actions).all():
        raise ValueError(f"The policy must return a finite ({HORIZON}, 8) floating-point action chunk.")
    return actions
