"""Robot-independent OpenPI π0.5 DROID inference and assets."""

DROID_HZ = 15
HORIZON = 15

# Keep the original public converter imports without loading robot code for serving.
__all__ = ["PandaToUR5e", "UR5eTargets", "UR5eToPanda", "PandaEpisode", "convert_recording"]


def __getattr__(name):
    if name in __all__:
        from . import ur5e

        return getattr(ur5e, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
