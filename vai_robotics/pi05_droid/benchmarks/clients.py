"""RoboLab policy clients that execute pi05_droid actions as joint position targets."""

import numpy as np
from robolab.eval.base_client import InferenceClient

from ..policy import infer_actions, prepare_inputs
from ..ur5e.kinematics import PANDA_HIGH, PANDA_LOW, RAD_PER_ACTION
from ..ur5e.policy import DroidPolicy, Observation


CAMERAS = {"front": "over_shoulder_left_camera", "wrist": "wrist_cam"}


def _numpy(group, key):
    return group[key][0].cpu().numpy()


class _Client(InferenceClient):
    """Evaluate one environment. Each inference yields joint targets for the next `horizon` steps."""

    def __init__(self, infer, horizon):
        super().__init__()
        self.open_loop_horizon = horizon
        self._infer = infer
        self.reset()

    def _pack_request(self, extracted_obs, instruction):
        return extracted_obs, instruction


class FrankaClient(_Client):
    """Integrate the normalized joint velocities on RoboLab's own Franka."""

    def reset(self, *, env_id=None):
        super().reset(env_id=env_id)
        self._target = None

    def _extract_observation(self, raw_obs, *, env_id=0):
        proprio = raw_obs["proprio_obs"]
        state = np.r_[_numpy(proprio, "arm_joint_pos"), _numpy(proprio, "gripper_pos")]
        return state, {view: _numpy(raw_obs["image_obs"], name) for view, name in CAMERAS.items()}

    def _query_server(self, request):
        (state, images), instruction = request
        if self._target is None:
            self._target = state[:7]
        return infer_actions(self._infer, prepare_inputs(state.astype(np.float32), images, instruction))

    def _unpack_response(self, response):
        targets = []
        for action in response[:self.open_loop_horizon]:
            velocity = action[:7] / max(1., np.abs(action[:7]).max())
            # Continue from the last target, since this arm trails its commands.
            self._target = np.clip(self._target + RAD_PER_ACTION * velocity, PANDA_LOW, PANDA_HIGH)
            targets.append(np.r_[self._target, action[7] > .5])
        return np.array(targets, dtype=np.float32)


class UR5eClient(_Client):
    """Run the same DroidPolicy as the MuJoCo simulation, with its flange control point.

    The policy needs the state of a virtual Panda. Where that arm cannot follow, the simulation stops.
    Here the robot holds still instead, so the episode times out and the evaluation goes on.
    """

    def __init__(self, infer, horizon, arm, *, yaw_deg):
        super().__init__(infer, horizon)
        self._arm = arm
        self._yaw_deg = yaw_deg

    def reset(self, *, env_id=None):
        super().reset(env_id=env_id)
        self._policy = None
        self._closed = False

    def _extract_observation(self, raw_obs, *, env_id=0):
        proprio = raw_obs["proprio_obs"]
        joints = _numpy(proprio, "arm_joint_pos").astype(float)
        images = {view: _numpy(raw_obs["image_obs"], name) for view, name in CAMERAS.items()}
        return Observation(self._arm.pose(joints), joints, float(_numpy(proprio, "gripper_width_mm")[0]), images)

    def _query_server(self, request):
        observation, instruction = request
        if self._policy is None:
            self._policy = DroidPolicy(self._infer, observation.pose, instruction,
                                       yaw_deg=self._yaw_deg, horizon=self.open_loop_horizon)
        try:
            self._policy.to_panda.state(observation.pose, observation.width_mm)
        except ValueError as error:
            print(f"Holding still: {error}", flush=True)
            return observation, None
        return observation, self._policy.predict(observation)

    def _unpack_response(self, response):
        observation, prediction = response
        if prediction is None:
            return np.tile(np.r_[observation.joints, self._closed], (self.open_loop_horizon, 1)).astype(np.float32)
        joints, targets = observation.joints, []
        for pose, closed in zip(prediction.targets, prediction.trajectory.closed, strict=True):
            joints = self._arm.joints(pose, joints)
            targets.append(np.r_[joints, closed])
        self._closed = closed
        return np.array(targets, dtype=np.float32)
