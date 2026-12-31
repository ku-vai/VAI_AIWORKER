"""Closed-loop policy runs in MuJoCo, observing either the simulation or a real robot."""

import base64
from contextlib import nullcontext
from io import BytesIO
import time

import numpy as np
from PIL import Image

from .. import DROID_HZ
from .kinematics import Control
from .policy import DroidPolicy, Observation
from .recording import RunRecorder


class SimRobot:
    """Observe the same simulation that executes the actions."""

    mode = "sim"
    shows_images = True

    def __init__(self, sim):
        self.sim = sim

    def read(self):
        sim = self.sim
        return Observation(sim.pose(), sim.joints(), sim.width_mm(), sim.images())

    def execute(self, prediction, obs):
        return prediction.replay(self.sim)

    def result(self):
        return {"block_lift_mm": self.sim.block_lift_mm()}


class ShadowRobot:
    """Observe a real robot and only preview the actions. Its images are neither shown nor saved."""

    mode = "shadow"
    shows_images = False

    def __init__(self, sim, read):
        self.sim = sim
        self.read = read

    def execute(self, prediction, obs):
        # Every preview starts from the measured configuration. No simulated state
        # is allowed to become a future hardware observation.
        self.sim.reset(joints=obs.joints, width_mm=obs.width_mm)
        return prediction.replay(self.sim, measured_tcp=obs.pose)

    def result(self):
        return {}


def pose_values(pose):
    return np.r_[pose[0], pose[1].as_rotvec()].tolist()


def image_pair(inputs):
    """Pack the two policy images losslessly, before any of their actions run."""
    pair = np.hstack((inputs["observation/exterior_image_1_left"], inputs["observation/wrist_image_left"]))
    buffer = BytesIO()
    Image.fromarray(pair).save(buffer, format="PNG")
    return buffer.getvalue()


def input_panel(prediction, image, index, total, horizon):
    """Describe what one prediction was based on, for the window."""
    return dict(index=index, total=total, horizon=horizon, prompt=prediction.inputs["prompt"],
                joints=prediction.panda_q.tolist(), closure=prediction.gripper_position,
                images=base64.b64encode(image).decode("ascii"))


def prediction_record(prediction, obs):
    """Return the measured state and the targets of one prediction for the trajectory file."""
    return dict(
        ur_q_rad=obs.joints.tolist(), width_mm=obs.width_mm, gripper_position=prediction.gripper_position,
        tcp=pose_values(obs.pose), panda_q_rad=prediction.panda_q.tolist(),
        actions=prediction.actions.tolist(), tcp_targets=list(map(pose_values, prediction.targets)),
        rg2_targets_mm=prediction.trajectory.width_mm.tolist())


def prediction_text(prediction, obs, elapsed_ms):
    delta = 1000 * (prediction.targets[-1][0] - obs.pose[0])
    return f"actions {prediction.actions.shape} {elapsed_ms:.0f} ms | target Δxyz (mm) {delta.round(1)}"


def run_policy(robot, infer, prompt, *, yaw_deg, chunks, horizon, fingertip_offset_m=0., control=Control(),
               recorder=None, window=None):
    """Observe, predict and simulate `chunks` times. Return False if the window stopped the run."""
    obs = robot.read()
    policy = DroidPolicy(infer, obs.pose, prompt, yaw_deg=yaw_deg, horizon=horizon,
                         fingertip_offset_m=fingertip_offset_m, control=control)
    for index in range(1, chunks + 1):
        if index > 1:
            obs = robot.read()
        start = time.monotonic()
        prediction = policy.predict(obs)
        elapsed_ms = (time.monotonic() - start) * 1000
        image = image_pair(prediction.inputs) if robot.shows_images and (recorder or window) else None
        saved = {"observation_image": recorder.policy_input(index, image)} if recorder and image else {}
        panel = input_panel(prediction, image, index, chunks, horizon) if window else None

        joints = []
        for q in robot.execute(prediction, obs):
            joints.append(q.tolist())
            if window and not window.show(robot.sim.qpos(), observation=panel):
                if window.interactive or not recorder:
                    print("Stopped from the MuJoCo window.")
                    return False
                print("MuJoCo window closed. Completing the requested recording.")
                window = None
            panel = None  # The remaining actions use this same observation.
            if recorder:
                recorder.frame(robot.sim.images())

        result, width = robot.result(), robot.sim.width_mm()
        lift = f" | block {round(result['block_lift_mm']):+d} mm" if result else ""
        print(f"{robot.mode} {index}/{chunks} | {prediction_text(prediction, obs, elapsed_ms)} | "
              f"sim RG2 {width:.1f} mm{lift}")
        if recorder:
            recorder.prediction(dict(
                mode=robot.mode, prompt=policy.prompt, yaw_deg=yaw_deg, hz=DROID_HZ, elapsed_ms=elapsed_ms,
                **prediction_record(prediction, obs),
                simulated_q_rad=joints, simulated_width_mm=width, **saved, **result,
            ))
    return True


def run_tasks(robot, infer, window, *, output=None, **options):
    """Run each task entered in the window from the same start position, with the model kept loaded."""
    for number, task in enumerate(window.tasks(), 1):
        print(f"Run {number}: {task}")
        robot.sim.reset()
        try:
            with RunRecorder(output / f"run-{number:03d}") if output else nullcontext() as recorder:
                finished = run_policy(robot, infer, task, recorder=recorder, window=window, **options)
        except ValueError as exc:
            window.finish(f"Stopped. {exc}")  # Such as a pose the virtual Panda cannot reach.
        else:
            lift = round(robot.sim.block_lift_mm())
            window.finish(f"Finished. Block height {lift:+d} mm." if finished else "Stopped.")
