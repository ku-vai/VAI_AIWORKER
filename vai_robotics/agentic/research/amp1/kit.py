#!/usr/bin/env python3
"""Stand in for --robolab-python on a host that runs Isaac in Docker.

This file and its non-secret job parameters are staged next to the driver socket.
Only the container sees Isaac imports. No generated Python runs in this process.
"""
import base64
import http.client
import json
import os
from pathlib import Path
import sys


def launch(config, args):
    root = config["container_root"]
    mappings = [(config["share"], root), (config["robolab"], config["sim_root"])]

    def mapped(path):
        for src, dst in mappings:
            if path.startswith(src + "/"):
                return dst + path[len(src):]
        return path

    cmd = ["docker", "exec", "-w", config["sim_root"], "-e", "PYTHONDONTWRITEBYTECODE=1",
           "-e", f"PYTHONPATH={config['amp_root']}/src:{config['sim_root']}"]
    for name in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "AMP_KIT_START_LOCK"):
        if name in os.environ:
            cmd.extend(["-e", name + "=" + mapped(os.environ[name])])
    cmd += [config["container"], config["sim_python"], "-u"]
    if args[:2] == ["-m", "amp.robots.robolab.run"]:
        cmd += [mapped(str(Path(__file__).resolve())), "--inside", *map(mapped, args[2:])]
    elif args and args[0] in {config["robolab"] + "/analysis/" + script
                              for script in ("compile_results.py", "read_results.py")}:
        cmd += list(map(mapped, args))
    else:
        raise RuntimeError("Unexpected AMP simulator entry point")
    os.execvp(cmd[0], cmd)


def evaluate(config):
    from amp.robots.robolab import run

    original = run._evaluate

    def observed(*args, **kwargs):
        # Isaac must initialize before importing any of its environment modules.
        from amp.link.client import LinkClient
        from amp.link.wire import jsonable
        from robolab.core.environments import runtime

        if config["seed"] or config["custom_instruction"]:
            create_env = runtime.create_env

            def configured(*positional, **options):
                env, cfg = create_env(*positional, **dict(options, seed=config["seed"]))
                if config["custom_instruction"]:
                    cfg.instruction = env.cfg.instruction = config["custom_instruction"]
                return env, cfg

            runtime.create_env = configured

        step = LinkClient.step
        previous = None
        finished = False

        def capture(link, header, blobs, encodings):
            nonlocal previous, finished
            if finished:
                # After publication the SDK holds still until RoboLab grades the episode.
                return step(link, header, blobs, encodings)
            # Take a copy at the existing observation boundary. The only value returned
            # to Isaac is the original AMP link's unmodified eight-dimensional action.
            state = header["proprio"]
            images = {name: base64.b64encode(blobs["rgb/" + key]).decode("ascii")
                      for name, key in (("left", "ego_l"), ("right", "ego_r"), ("wrist", "wrist"))}
            event = jsonable(dict(step=header["step"], max_steps=header["max_steps"],
                                  instruction=header["instruction"], task=header["task"],
                                  q=[*state["q"], state["gripper"]], ee_pos=state["ee_pos"],
                                  ee_quat=state["ee_quat"], images=images, action=previous))
            client = http.client.HTTPConnection("127.0.0.1", config["port"], timeout=10)
            try:
                client.request("POST", config["camera_path"], json.dumps(event).encode())
                if client.getresponse().status != 204:
                    raise RuntimeError("Agentic observation receiver rejected a frame")
            finally:
                client.close()
            action = step(link, header, blobs, encodings)
            finished = link.finish is not None
            previous = action.tolist()
            return action

        LinkClient.step = capture
        return original(*args, **kwargs)

    run._evaluate = observed
    return run.main()


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    job = json.loads((folder / "kit.json").read_text())
    if sys.argv[1] == "--inside":
        sys.argv.pop(1)
        (folder / "kit.pid").write_text(str(os.getpid()))
        if (folder / "cancelled").exists():
            sys.exit(130)
        sys.exit(evaluate(job))
    launch(job, sys.argv[1:])
