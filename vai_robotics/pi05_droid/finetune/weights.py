"""Read and write weights a few at a time. OpenPI's own functions need twice the size of the model in memory."""

import numpy as np


_CONCURRENT_GB = 2


class _Shared(np.ndarray):
    """Orbax copies all arrays before writing, in case they change meanwhile. Ours do not."""

    def __deepcopy__(self, memo):
        return self


def checkpointer():
    import orbax.checkpoint as ocp

    # NumPy asks for 2 MB pages. After reading a checkpoint the memory is fragmented, and finding such pages made
    # copying the optimizer from the GPU take minutes instead of seconds.
    np.core.multiarray._set_madvise_hugepage(False)
    # Orbax's default OCDBT format collects all arrays in memory before it writes them. It reads both formats.
    return ocp.Checkpointer(ocp.PyTreeCheckpointHandler(
        use_ocdbt=False, save_concurrent_gb=_CONCURRENT_GB, restore_concurrent_gb=_CONCURRENT_GB))


def read_params(path):
    """Return a flat dictionary of arrays like openpi.models.model.restore_params, with paths joined by slashes."""
    from flax import traverse_util
    import jax
    import orbax.checkpoint as ocp

    with checkpointer() as reader:
        item = {"params": reader.metadata(path)["params"]}
        restore = jax.tree.map(lambda _: ocp.ArrayRestoreArgs(restore_type=np.ndarray), item)
        params = reader.restore(path, ocp.args.PyTreeRestore(item=item, restore_args=restore))["params"]
    params = traverse_util.flatten_dict(params, sep="/")
    if all(key.endswith("/value") for key in params):  # as saved by OpenPI's training
        params = {key.removesuffix("/value"): value for key, value in params.items()}
    return params


def write_params(path, params):
    """Write a flat dictionary so that OpenPI can load it."""
    from flax import traverse_util

    params = {key: value.view(_Shared) if isinstance(value, np.ndarray) else value for key, value in params.items()}
    with checkpointer() as writer:
        writer.save(path, {"params": traverse_util.unflatten_dict(params, sep="/")})
