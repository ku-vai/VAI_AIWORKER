"""Compatibility import for existing SG2 launchers. There is a single SG2 policy."""

from .sg2 import WRIST_CAMERAS, camera_views, prompt, schema, spec

__all__ = ["WRIST_CAMERAS", "camera_views", "prompt", "schema", "spec"]
