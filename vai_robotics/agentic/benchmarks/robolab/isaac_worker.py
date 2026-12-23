"""One native RoboLab DROID episode in the container's Python interpreter.

The host streams this module to a one-line Python loader in docker exec. Isaac
Kit inspects the process command line and can crash on multiline source in -c.
After the initial observation, each JSONL action advances exactly one step.
"""
import base64
import json
import math
import os
import sys
import tempfile


CAMERAS = {"left": "over_shoulder_left_camera", "right": "over_shoulder_right_camera", "wrist": "wrist_cam"}


def read_action(stream):
    line = stream.readline(4097)
    if not line:
        return None
    if len(line) > 4096 or not line.endswith(b"\n"):
        raise ValueError("Expected a single JSONL command")
    request = json.loads(line)
    if isinstance(request, dict) and set(request) == {"close"} and request["close"] is True:
        return None
    if not isinstance(request, dict) or set(request) != {"action"}:
        raise ValueError("Expected an action or close command")
    values = request["action"]
    if (not isinstance(values, list) or len(values) != 7
            or any(type(v) not in (int, float) or not -1 <= v <= 1 for v in values)
            or math.hypot(*values[:3]) > .10 or math.hypot(*values[3:6]) > .5 or values[6] < 0):
        raise ValueError("Invalid DROID relative IK command")
    return values


def camera_jpeg(tensor):
    import cv2

    rgb = tensor[0].detach().cpu().numpy()
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, jpeg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("Could not encode RoboLab camera")
    return base64.b64encode(jpeg).decode("ascii")


def observation(obs):
    state = obs["proprio_obs"]
    images = obs["image_obs"]
    return dict(
        q=state["arm_joint_pos"][0].tolist() + state["gripper_pos"][0].tolist(),
        ee_pos=state["ee_pos"][0].tolist(),
        ee_quat=state["ee_quat"][0].tolist(),
        images={view: camera_jpeg(images[name]) for view, name in CAMERAS.items()},
    )


def serve(env, stream, emit, episode):
    import torch

    # Match robolab/eval/episode.py. The seed was set once in create_env;
    # neither reset reseeds the RNG or applies a policy action.
    env.reset()
    obs, _ = env.reset()
    step = 0
    while True:
        # RoboLab discards spurious early terminations. Its evaluator uses
        # the frozen environment result, not the raw one-step Gym flags.
        result = env.get_env_results()[0]["success"]
        sample = observation(obs)
        emit("observation", **episode, step=step, success=result is True,
             truncated=result is False, **sample)
        if result is not None:
            return
        action = read_action(stream)
        if action is None:
            return
        command = torch.tensor([action], dtype=torch.float32, device=env.device)
        obs, _, _, _, _ = env.step(command)
        step += 1


def run_episode(task, seed, folder, stream, emit, variant):
    import robolab.constants as settings

    # create_env always writes env_cfg.json. Keep it out of the user's output tree.
    settings.set_output_dir(folder)
    settings.RECORD_IMAGE_DATA = False
    from robolab.core.environments.factory import get_envs
    from robolab.core.environments.runtime import create_env
    from robolab.registrations.droid.camera_presets import WRIST_LEFT_RIGHT
    from robolab.registrations.droid.auto_env_registrations_rel_ik import auto_register_droid_rel_ik_envs as register

    register(task=task, cameras=WRIST_LEFT_RIGHT)
    names = get_envs(task=task)
    if len(names) != 1:
        raise ValueError(f"Expected one registered RoboLab environment for {task}")
    scene = names[0]
    env, cfg = create_env(scene, seed=seed, num_envs=1, use_fabric=True, instruction_type=variant)
    try:
        episode = dict(task=task, seed=cfg.seed, instruction=cfg.instruction, control="relative",
                       hz=round(1 / env.step_dt), max_steps=int(env.max_episode_length))
        serve(env, stream, emit, episode)
    finally:
        env.close()


def main():
    # Keep C++ Kit logs on stderr so they cannot interleave with large JPEGs.
    stream = sys.stdin.buffer
    with os.fdopen(os.dup(1), "w", encoding="utf-8") as channel:
        os.dup2(2, 1)

        def emit(event, **fields):
            message = json.dumps(dict(event=event, **fields), allow_nan=False, separators=(",", ":"))
            channel.write("@@AGENTIC@@" + message + "\n")
            channel.flush()

        emit("pid", pid=os.getpid())
        app = None
        try:
            task, seed, variant = sys.argv[1:]
            if variant not in ("default", "specific", "vague"):
                raise ValueError("Invalid RoboLab control interface or instruction variant")
            if not task.isidentifier() or not task.endswith("Task"):
                raise ValueError("Expected a RoboLab task class name")
            seed = int(seed)
            if not 0 <= seed < 2**31:
                raise ValueError("Invalid RoboLab seed")
            sys.argv = ["-"]  # Do not pass the task and seed to Kit's parser.
            sys.dont_write_bytecode = True
            import cv2  # noqa: F401 — RoboLab requires OpenCV before Isaac Lab.
            import torch  # noqa: F401
            from isaaclab.app import AppLauncher

            app = AppLauncher(headless=True, enable_cameras=True).app
            with tempfile.TemporaryDirectory(prefix="agentic-robolab-", dir="/tmp") as folder:
                run_episode(task, seed, folder, stream, emit, variant)
        except Exception as exc:
            emit("error", error=f"{type(exc).__name__}: {exc}"[:600])
            return 1
        finally:
            if app is not None:
                app.close()
    return 0


if __name__ == "__main__":
    __file__ = "<stdin>"
    raise SystemExit(main())
