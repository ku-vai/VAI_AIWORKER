"""Generate a program, recursively fill in missing functions, execute in a private kernel."""

from __future__ import annotations

from ...benchmarks.tabletop import prompts
from ..interaction.kernel import InvalidCall, Kernel
from ..interaction.sdk import Broker
from ..interaction.structured import TEXT, obj, sensor_context, stringify, task
from .table import PARSERS, TOOLS, table_call


def build_prompt(name, query, context, *, few_shot):
    if few_shot:
        body = prompts.read("code-as-policies")[name]
        body = body.replace("{variable_vars_imports}", "from utils import " + ", ".join(TOOLS))
    else:
        body = (
            "# Generate a Python 2D tabletop control program. numpy is np. Available functions: "
            + ", ".join(TOOLS)
            + ". get_obj_pos(name) returns XY in metres. put_first_on_second(block, target) moves "
            "a block to another object or XY. denormalize_xy([x,y]) maps the unit square to the table."
        )
        if name in PARSERS:
            body += (
                "\n# Set " + ("new_shape_pts" if name == "transform_shape_pts" else "ret_val") + " to the result."
            )
    if name == "tabletop_ui":
        body += "\n"
    if context:
        body += "\n" + context
    return body + ("\n# define function: " if name == "fgen" else "\n# ") + query + "."


def stops(name):
    if name == "fgen":
        return ["# define", "# example"]
    if name in ("parse_position", "transform_shape_pts"):
        return ["#"]
    return ["#", "objects = ["]


class Program:
    def __init__(self, world):
        self.world, self.s = world, world.s
        self.options = self.s.options
        self.broker = Broker(world)
        self.call = None

    def generate(self, name, query, context=""):
        s = self.s
        if len(s.turns) >= self.options["max_calls"]:
            s.end("code_call_limit")
        if not isinstance(query, str) or not isinstance(context, str) or len(query) + len(context) > 100000:
            raise InvalidCall("Invalid code generation query.")
        if self.world.tabletop:
            prompt = build_prompt(name, query, context, few_shot=self.options["few_shot"])
            frames = None
        else:
            shared = (
                "Write Python for a persistent robot workspace with ep, numpy as np, math and PIL Image. "
                "ep.observe() returns state. ep.rgb(camera) is an RGB array. ep.preview(actions) checks a "
                "sequence. ep.execute(actions) sends it. At most eight actions per program.\n"
                + self.world.action_spec
                + "\n"
            )
            if self.options["hierarchical"]:
                shared += (
                    "You may call new helper functions by name. Their definitions will be generated separately.\n"
                )
            prompt = shared + context + "\n"
            if name == "fgen":
                prompt += (
                    "Define only the requested Python function, with no calls outside the definition.\n" + query
                )
                frames = None
            else:
                prompt += sensor_context(self.world) + "\nInstruction: " + query
                frames = self.world.images()
        role = "cap." + name
        if self.options.get("generation") == "completion":
            choices = s.completion(
                {"prompt": prompt, "temperature": 0, "max_tokens": 512, "stop": stops(name)}, role=role
            )
            code = choices[0]["text"]
        else:
            code = s.ask(prompt, obj(code=TEXT), role=role, frames=frames)["code"]
        if not isinstance(code, str) or not code.strip() or len(code) > 100000:
            raise ValueError("모델은 실행할 Python 코드를 반환해야 합니다.")
        turn = s.turns[-1]
        self.call = turn["tool_calls"][-1]
        self.call.update(arguments={"code": code}, summary=name)
        self.broker.start(turn, self.call, 8)
        turn["plan"]["message"] = code.strip().splitlines()[0][:300]
        s.publish(turn)
        return code

    def dispatch(self, op, args):
        self.s.check()
        if op == "define" and self.options["hierarchical"] and len(args) == 2:
            name, signature = args
            if not isinstance(name, str) or not name.isidentifier() or name.startswith("_"):
                raise InvalidCall("Unsupported helper name.")
            self.s.feedback({"requested_helper": name}, summary="함수 생성 · " + name[:80])
            return self.generate("fgen", signature)
        if not self.world.tabletop:
            return self.broker.dispatch(op, args)
        if op == "subprogram" and len(args) == 3 and args[0] in PARSERS:
            self.s.feedback({"parser": args[0]}, summary="하위 프로그램 · " + args[0])
            return self.generate(*args)
        if op == "table" and len(args) == 3:
            event = {"name": args[0], "arguments": args[1], "kwargs": args[2]}
            self.call.setdefault("events", []).append(event)
            try:
                event["result"] = table_call(self.world, *args, self.s.turns[-1])
            except InvalidCall as exc:
                event["error"] = str(exc)
                raise
            self.s.publish(self.s.turns[-1])
            return event["result"]
        raise InvalidCall("Only the tabletop API is available.")

    def run(self):
        s = self.s
        kernel = s.stack.enter_context(Kernel(s.check))
        context = f"objects = {self.world.names!r}" if self.world.tabletop else ""
        repair = ""
        for attempt in range(self.options["repairs"] + 1):
            code = self.generate("tabletop_ui" if self.world.tabletop else "robot", task(s), context + repair)
            if context:
                code = context + "\n" + code
            text, failed = kernel.run(
                code,
                self.dispatch,
                helpers=self.options["hierarchical"],
                helper_depth=self.options["helper_depth"],
                tabletop=self.world.tabletop,
            )
            self.call["failed"] = failed
            s.feedback(
                {"stdout": text, "failed": failed}, summary="실행 오류" if failed else "프로그램 실행 완료"
            )
            if not failed:
                return
            s.turns[-1]["rejected"] = text[-1600:]
            s.publish(s.turns[-1])
            if attempt == self.options["repairs"]:
                raise ValueError("정책 프로그램 실행 실패 · " + (text.strip().splitlines() or [""])[-1][:300])
            repair = (
                "\nPrevious program:\n"
                + code
                + "\nError: "
                + text[-4000:]
                + "\nAlready executed actions: "
                + stringify(s.actions)
                + "\nCorrect the program for the current state. Do not repeat completed actions."
            )


def run(world, preset):
    Program(world).run()
