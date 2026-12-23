"""AMP1's SDK calls are validated in the parent process, never in generated code."""

import base64
import time

from ..interaction.kernel import InvalidCall
from ..interaction.sdk import Broker


class AmpBroker(Broker):
    def __init__(self, agent):
        super().__init__(agent.world)
        self.agent = agent
        self.interface = None
        self.started = time.monotonic()
        self.frame_seq = 0

    def encode(self, data, frame):
        from amp.agents.tools import encode_image

        block, _, _ = encode_image(data.tobytes())
        extension = "png" if block["source"]["media_type"] == "image/png" else "jpg"
        return base64.b64decode(block["source"]["data"]), extension

    def _handle(self, op, args):
        from .embodiment import COMMANDS, QUERIES, budget, observation

        if op in ("show", "view_image"):
            return super()._handle(op, args)
        if op == "status" and not args:
            over = self.agent.over or self.s.steps_left <= 0
            return dict(state="over" if over else "ready", idle_timeout_s=None, idle_s=None,
                        wall_s=time.monotonic()-self.started, episode_timeout_s=None,
                        end=self.s.record.get("stop_reason"))
        if self.agent.over or self.s.steps_left <= 0:
            raise InvalidCall("Episode over.")
        if op == "finish" and not args:
            self.agent.over = True
            return {"ok": True}
        if op == "budget" and not args:
            return budget(self.s)
        if op in ("observe", "current_observation") and not args:
            data = self.sensing.observe(refresh=op == "observe") if self.sensing else self.world.observe()
            obs = observation(self.world, data, self.agent.p)
            self.frame_seq += 1
            if not self.sensing:
                obs["frame_seq"] = self.frame_seq
            return self.interface.describe(obs) if self.interface else obs
        if self.interface and len(args) == 1 and isinstance(args[0], dict) and (op in COMMANDS or op in QUERIES):
            return self.interface.request(op, args[0], self)
        if op == "stop":
            # SDK calls are synchronous. Operator stop is independent of this kernel.
            return {"ok": True, "mode": "awaiting_plan"}
        return super()._handle(op, args)
