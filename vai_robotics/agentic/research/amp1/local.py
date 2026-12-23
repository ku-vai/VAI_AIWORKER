"""Local AMP1 protocol. SG2 uses its own device API, never the simulator evaluator."""

from __future__ import annotations

import time

from ..interaction.kernel import InvalidCall, Kernel
from .broker import AmpBroker
from ..interaction.session import image_block, text_block

def names():
    # The catalog is available even on hosts without the optional Apple checkout.
    return ["python", "view_image", "finish_episode", "submit_report"]


def schema(p=None):
    from .policy import load

    return load(p.apple_harness if p else "amp1_basic").tools


def prompt(p, inputs=None, *, world=None):
    from .policy import load

    return load(p.apple_harness).system


def validate_report(args, files):
    from amp.agents.tools import validate_report as validate

    error = validate(args, ended_by_itself=False, judged_by_self=True)
    if error:
        raise InvalidCall(error)
    if any(not isinstance(im["path"], str) or im["path"] not in files for im in args["key_images"]):
        raise InvalidCall("Use paths from this episode.")


class Agent:
    def __init__(self, world, preset):
        self.world, self.p = world, preset
        self.s, self.r = world.s, world.s.record
        self.over = False
        self.broker = AmpBroker(self)

    def invoke(self, turn, item):
        name, args = item["name"], item["arguments"]
        if not isinstance(args, dict):
            raise InvalidCall("Expected a JSON object.")
        if self.over and name not in ("view_image", "submit_report"):
            raise InvalidCall("Episode ended. Only view_image and submit_report are available.")
        if name == "python" and {"code"} <= set(args) <= {"code", "timeout_s"}:
            code, timeout = args["code"], args.get("timeout_s", 600)
            if (
                not isinstance(code, str)
                or not 0 < len(code) <= 100000
                or (type(timeout) not in (int, float) or not 0 < timeout <= 600)
            ):
                raise InvalidCall("Invalid code or timeout_s.")
            return self.kernel.run(code, self.broker.dispatch, timeout=timeout)
        if name == "view_image" and set(args) == {"path"}:
            path = args["path"]
            if isinstance(path, str) and path not in self.broker.files:
                return self.kernel.run(f"show({path!r})", self.broker.dispatch)
            return self.broker.view(path), False
        if name == "finish_episode" and set(args) == {"reason"} and isinstance(args["reason"], str):
            self.r["amp1"]["finish_reason"] = args["reason"][:2000]
            self.over = True
            return "", False
        if name == "submit_report" and self.over:
            validate_report(args, self.broker.files)
            self.r.update(assessment=args["outcome_belief"], report=args)
            turn["plan"].update(assessment=args["outcome_belief"], message=args["interpretation"][:600])
            return "Report received.", False
        raise InvalidCall("Use a valid episode tool. End the episode before submitting the report.")

    def reply(self, turn, item):
        started = time.monotonic()
        self.broker.start(turn, item, self.p.horizon[1])
        try:
            text, error = self.invoke(turn, item)
        except InvalidCall as exc:
            text, error = str(exc), True
        if not self.s.steps_left:
            self.over = True
            self.r["stop_reason"] = "step_limit"
        if self.over and not self.r.get("report"):
            from amp.agents.surface import episode_over_text

            text += ("\n" if text else "") + episode_over_text(None, {}, judged_by_self=True)
        if not self.over:
            text += f"\n[step {len(self.s.actions)} of {self.r['limits']['steps']}, {self.s.steps_left} left]"
        if error:
            text = "[the tool call failed]\n" + text
        previews = self.broker.attached
        content = [text_block(text or "(no output)")]
        for path, file, caption, _ in previews:
            content.extend(
                [
                    text_block(f"image {path}" + (f": {caption}" if caption else "")),
                    image_block(
                        (self.s.folder / file).read_bytes(), "png" if file.endswith(".png") else "jpeg"
                    ),
                ]
            )
        events = [e["name"] for e in item.get("events", [])]
        item.update(result=text, failed=error, summary=" · ".join(dict.fromkeys(events))[:240])
        if previews:
            item["summary"] += f" · 이미지 {len(previews)}장"
            item["output_images"] = [dict(image=file, view=view, caption=caption, path=path)
                                     for path, file, caption, view in previews]
        item["elapsed_s"] = round(time.monotonic() - started, 6)
        self.s.publish(turn, phase="evaluating" if self.over else "tools")
        return (
            {"role": "tool", "content": content, "tool_call_id": item["id"]},
            [v for *_, v in previews],
            error,
        )

    def run(self):
        s, r = self.s, self.r
        from .policy import load

        policy = load(self.p.apple_harness)
        r.setdefault("prompt", policy.system)
        r.setdefault("schema", policy.tools)
        incoming = [{"role": "user", "content": policy.opening}]
        policy.verify([{"role": "system", "content": r["prompt"]}, *incoming], r["schema"])
        r["amp1"].update(
            **policy.metadata,
            views=list(self.world.views),
            observation_mode="requested",
            python=True,
            harness=self.p.apple_harness,
            adapter="tabletop" if self.world.tabletop else "sg2",
            paper_replication=False,
            tools=names(),
            provider="Codex App Server" if r["persistent"] else "Chat Completions",
        )
        if not self.world.tabletop:
            from .embodiment import SG2Interface

            self.broker.interface = SG2Interface(self.world, self.p)
        if self.p.calibration:
            from .sensing.episode import Sensing

            self.broker.sensing = Sensing(self.world, self.p)
            # Sensor readiness does not put any images into the model's first input.
            self.broker.sensing.snapshot()
        views, failed = [], False
        self.kernel = s.stack.enter_context(Kernel(s.check, amp_sdk=policy.sdk))
        while s.turns_left:
            turn = s.converse(incoming, views=views, failed=failed)
            incoming, views, failed = [], [], False
            for item in turn["tool_calls"]:
                if not isinstance(item.get("id"), str) or not item["id"]:
                    raise ValueError("모델이 도구 호출 ID를 제공하지 않았습니다.")
                reply, shown, error = self.reply(turn, item)
                if r.get("report"):
                    return
                incoming.append(reply)
                views.extend(shown)
                failed |= error
            if not incoming:
                note = "Call submit_report now." if self.over else (
                    "The episode is still running. Continue with the tools: python to act "
                    "and look, finish_episode to end it."
                )
                incoming.append({"role": "user", "content": note})
        r.setdefault("stop_reason", "turn_limit")
