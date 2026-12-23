"""Container entry point. The pinned NVlabs clients own all policy and action logic."""
import base64
import http.client
import json
import os
from pathlib import Path
import sys

JOB = None


def post(path, payload, timeout=600):
    connection = http.client.HTTPConnection("127.0.0.1", JOB["port"], timeout=timeout)
    try:
        connection.request("POST", JOB[path], json.dumps(payload, allow_nan=False).encode())
        response = connection.getresponse()
        if response.status == 204:
            return None
        if response.status != 200:
            raise RuntimeError("Agentic provider stopped the trial")
        return json.loads(response.read())
    finally:
        connection.close()


def encoded(data):
    return base64.b64encode(data).decode("ascii")


class DirectProvider:
    def post(self, endpoint, *, body, cast_to):
        if endpoint != "/chat/completions":
            raise ValueError("Unexpected direct provider request")
        return post("model_path", {"kind": "direct", "payload": body})


class DecisionSession:
    """The native controller runs here. Codex, observation memory and credentials stay on the host."""

    def __init__(self, *, options, **kwargs):
        self.options = options.to_dict()
        self.last_metadata = {}

    def query(self, request):
        # Preserve pixels exactly. The native observation_blocks encoder on the
        # host performs the one resize/JPEG operation that the publication uses.
        import cv2
        observations = []
        for item in request["observations"]:
            images = {name: encoded(cv2.imencode(".png", rgb, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1])
                      for name, rgb in item["images"].items()}
            observations.append(dict(item, images=images))
        reply = post("model_path", dict(kind="agentic", options=self.options,
                                        payload=dict(request, observations=observations)))
        self.last_metadata = reply.get("metadata", {})
        return reply["name"], reply["arguments"]

    def record_host_result(self, payload):
        post("model_path", dict(kind="result", payload=payload))

    def close(self):
        pass


def observe_episode(episode_runner):
    """Mirror the three camera streams, measured state and commands at env.step boundaries."""
    import cv2

    def run(env, env_cfg, episode, client, **options):
        from robolab.core.task.instruction import primary_instruction
        from policies.ai_native.agentic.run_config import DEFAULT_CAMERAS

        selected = primary_instruction(env_cfg.instruction)[1]
        if selected != JOB["task_instruction"] or env_cfg.seed != JOB["seed"]:
            raise ValueError("Task instruction or seed does not match the selected benchmark")
        if round(1 / env.step_dt) != 15:
            raise ValueError("Unexpected DROID control rate")
        original_infer = client.infer_batch
        original_step = env.step
        frames = 0
        waiting_for_grade = False
        max_steps = int(env.max_episode_length)

        def capture(obs, action=None):
            nonlocal frames
            robot = obs["proprio_obs"]
            images = {}
            for view, name in zip(("left", "right", "wrist"), DEFAULT_CAMERAS["droid"]):
                rgb = obs["image_obs"][name][0].detach().cpu().numpy()
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                images[view] = encoded(cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])[1])
            event = dict(step=frames, task=JOB["task"], instruction=JOB["instruction"], max_steps=max_steps,
                         q=robot["arm_joint_pos"][0].tolist() + robot["gripper_pos"][0].tolist(),
                         ee_pos=robot["ee_pos"][0].tolist(), ee_quat=robot["ee_quat"][0].tolist(),
                         images=images, action=action)
            post("camera_path", event, timeout=15)
            frames += 1

        def infer(obs, instruction, *, env_ids):
            nonlocal waiting_for_grade
            if frames == 0:
                capture(obs)
            before = len(getattr(client, "decision_log", []))
            selected_instruction = instruction if JOB["instruction"] == selected else JOB["instruction"]
            result = original_infer(obs, selected_instruction, env_ids=env_ids)
            if JOB["policy"] == "agentic" and not waiting_for_grade:
                state = client._states[0]
                if (state.motion is None and state.decisions >= client.control.max_llm_calls
                        and before == len(client.decision_log)):
                    waiting_for_grade = True
                    post("model_path", dict(kind="limit"))
            return result

        def step(actions):
            result = original_step(actions)
            if frames and not waiting_for_grade:
                capture(result[0], actions[0].tolist())
            return result

        client.infer_batch = infer
        env.step = step
        try:
            return episode_runner(env, env_cfg, episode, client, **options)
        finally:
            client.infer_batch = original_infer
            env.step = original_step

    return run


def main():
    global JOB
    folder = Path(__file__).resolve().parent
    JOB = json.loads((folder / "kit.json").read_text())
    (folder / "kit.pid").write_text(str(os.getpid()))
    if (folder / "cancelled").exists():
        sys.exit(130)
    sys.argv = [sys.argv[0], *JOB["args"]]
    if JOB["policy"] == "agentic":
        from policies.ai_native.agentic import run, episode
        run.make_client = lambda args: run.build_client(
            args, spec=run.embodiment_spec, session_class=DecisionSession)
        episode.run_codex_episode = observe_episode(episode.run_codex_episode)
        run.main()
    else:
        from policies.ai_native.direct_api import run
        args = run.parse_args()
        from policies.ai_native.direct_api import episode
        episode.run_direct_api_episode = observe_episode(episode.run_direct_api_episode)
        run.run(args, clients_by_env={0: DirectProvider()})


if __name__ == "__main__":
    main()
