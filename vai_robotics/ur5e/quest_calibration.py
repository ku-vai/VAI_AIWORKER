"""AI Worker operator profiles for UR5e Quest input."""

from pathlib import Path
import sys

from VR_teleoperation.package.intent_calibration import load_intent_profile

from .inputs.quest import DEFAULT_CERT_DIR


PROJECT_DIR = Path(__file__).resolve().parents[2] / "VR_teleoperation"


def read_profile(path, *, real):
    """Validate off the robot control thread and keep only the mapping used at runtime."""
    if path is None:
        return {"path": None, "profile_id": None, "origin": None, "matrices": None}
    path = Path(path).expanduser().resolve()
    profile, matrices = load_intent_profile(path, real=real)
    return {"path": str(path), "profile_id": profile["profile_id"], "origin": profile["origin"],
            "matrices": {hand: matrix.tolist() for hand, matrix in matrices.items()}}


def capture_profile(host, port):
    """Run the shared Quest-only collector before the teleop session opens its devices."""
    vendor = str(PROJECT_DIR / "vendor")
    sys.path.insert(0, vendor)
    try:
        from VR_teleoperation.package.intent_capture_ui import run_intent_capture
    finally:
        sys.path.remove(vendor)
    result = run_intent_capture(PROJECT_DIR, host, port=port, cert_dir=DEFAULT_CERT_DIR)
    if not result["profile"]["fit_success"]:
        raise ValueError(f"보정 미완료 ({result['profile']['reason']}). 수집 경로: {result['capture_path']}")
    return result["profile_path"]
