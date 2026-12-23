"""Render the reconstructed scene using the same offline viewer as RoboLab."""

from __future__ import annotations

import numpy as np

from ...interaction.kernel import InvalidCall
from .frame import encoded


def render(scene, view, size):
    # Scene has already loaded the pinned perception package.
    from amp.harnesses._sdk_amp1_basic import robolab_harness as sdk

    if (
        not isinstance(size, list)
        or len(size) != 2
        or any(type(x) is not int or not 96 <= x <= 1280 for x in size)
    ):
        raise InvalidCall("Use [width, height] between 96 and 1280.")
    if view not in ("iso", "top", "front", "side", "back"):
        raise InvalidCall("Use iso, top, front, side or back.")
    p = scene.state.perception
    x, y, _ = np.mean(scene.bounds, axis=1)
    camera = sdk.View.standard(view, target=(x, y, p.table_z + 0.05))
    items = []
    for obj in p.objects.values():
        items.append(sdk.Obj(**scene.api.object_json(obj), verts=obj.verts, faces=obj.faces))
    data = sdk.SceneData(cloud_xyz=scene.scan.xyz, cloud_rgb=scene.scan.rgb, objects=items)
    result = sdk.render_scene(data, camera, layers=("cloud", "objects", "gizmo", "labels"), size=size)
    return encoded(np.asarray(result.convert("RGB")))
