"""Agentic dashboard. A single local operator controls the current session."""
import asyncio
from pathlib import Path
import re
import secrets

from aiohttp import web

from ..benchmarks.robolab import catalog as benchmark
from ..benchmarks.tabletop import catalog as tabletop
from ..research import catalog as studies
from ..research.amp1 import native as apple
from ..research.interaction.kernel import kernel_info
from ..research.astranomy import native as robolab
from vai_robotics.agentic.runtime.planners import MAX_REAL_BUDGET, trial_limits
from ..runtime.study_io import IMAGE_NAME, load_input
from .joints import register_joints

STATIC = Path(__file__).with_name("dist")
CSP = "default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'"
# SHA-256 of json-formatter-js@2.5.23 dist/json-formatter.css, verified against the injected style.
JSON_FORMATTER_STYLE_HASH = "sha256-s2rHewak64b/Km8FUSEMpapw1jGw4wGPo9e/TbsWF1o="
TURN_FIELDS = ("id", "session", "mode", "scene", "model", "planner", "instruction", "preset", "study",
               "prompt", "schema", "inputs", "amp1", "astranomy", "robolab", "tabletop", "task", "seed",
               "configuration", "research", "report", "baseline","seed_count","seed_start","task_default",
               "variant", "task_instruction", "task_revision", "benchmark_success", "camera", "controller",
               "persistent", "history_mode", "limits", "stop_reason", "local_kernel")
POLICY_IMAGE = re.compile(r"policy-[0-9]{1,5}-(left|right|wrist)\.jpg|" + IMAGE_NAME)


def turn_images(record, number):
    """Names in model input order, including repeated history frames."""
    if "inputs" in record and "image" not in (record["inputs"] or ()):
        return []
    turn = record["turns"][number-1]
    if "images" not in turn:
        return [f"observation-{number}.jpg"]
    return [name for name in turn["images"] or () if isinstance(name, str) and POLICY_IMAGE.fullmatch(name)]


def recorded_file(path):
    return not path.parent.is_symlink() and not path.is_symlink() and path.is_file()


@web.middleware
async def local_only(request, handler):
    if not re.fullmatch(r"(localhost|127\.0\.0\.1)(:\d+)?", request.host):
        raise web.HTTPForbidden()
    origin = request.headers.get("Origin")
    if origin and origin != "http://" + request.host:
        raise web.HTTPForbidden()
    if request.method == "POST" and (request.content_type != "application/json"
                                     or not (request.headers.get("X-Agentic") == "1"
                                             or request.headers.get("X-AI-Worker") == "1")):
        raise web.HTTPForbidden()
    try:
        response = await handler(request)
    except (KeyError, ValueError, TypeError) as exc:
        response = web.json_response({"error": str(exc)}, status=400)
    policy = CSP
    if nonce := request.get("style_nonce"):
        policy += f"; style-src 'self' 'nonce-{nonce}' '{JSON_FORMATTER_STYLE_HASH}'"
    response.headers.update({
        "Cache-Control": "no-store",
        "Content-Security-Policy": policy,
        "Cross-Origin-Resource-Policy": "same-origin",
        "X-Content-Type-Options": "nosniff",
    })
    return response


def make_app(experiments):
    app = web.Application(client_max_size=512 * 1024, middlewares=[local_only])
    register_joints(app, experiments)

    async def index(request):
        try:
            html = await asyncio.to_thread((STATIC / "index.html").read_text, encoding="utf-8")
        except (FileNotFoundError, NotADirectoryError):
            return web.Response(status=503, content_type="text/plain", text=(
                "대시보드를 먼저 빌드하세요. 저장소 루트에서 다음 명령을 실행한 뒤 새로고침하세요.\n\n"
                "cd vai_robotics/agentic/dashboard\nnpm ci\nnpm run build\n"))
        nonce = secrets.token_urlsafe(24)
        request["style_nonce"] = nonce
        return web.Response(text=html.replace("__AGENTIC_STYLE_NONCE__", nonce), content_type="text/html")

    async def static(request):
        return web.FileResponse(STATIC / request.path[1:])

    async def geometry(request):
        from ..robots.sg2.web_scene import robot_asset
        payload = await asyncio.to_thread(robot_asset, experiments.robot.env.model)
        return web.Response(body=payload, content_type="application/octet-stream")

    async def read(request):
        if request.path == "/api/studies":
            return web.json_response({**studies.catalog(), "sg2_limits": trial_limits("sim", "shirt"),
                                      "real_budget_max": MAX_REAL_BUDGET, "local_kernel": kernel_info()})
        if request.path == "/api/apple":
            return web.json_response(apple.catalog())
        if request.path == "/api/robolab":
            return web.json_response(await asyncio.to_thread(benchmark.catalog))
        if request.path == "/api/tabletop":
            return web.json_response(tabletop.catalog(int(request.query.get("seed", "0"))))
        if request.path == "/api/astranomy":
            return web.json_response({**robolab.catalog(), "sg2_limits": trial_limits("sim", "shirt")})
        if request.path == "/api/state":
            return web.json_response(experiments.snapshot())
        if request.path == "/api/trials":
            if "after" in request.query:
                return web.json_response(experiments.gallery_changes(request.query["after"]))
            return web.json_response(experiments.summaries())
        if request.path == "/api/frame":
            frame = (experiments.wrist_frame(request.query.get("trial"), request.query["camera"])
                     if "camera" in request.query else experiments.frame)
            if not frame and experiments.scene == "tabletop" and "camera" not in request.query:
                # A rapid task switch can invalidate has_frame between polling and the JPEG request.
                session = experiments.session
                for _ in range(24):
                    if session != experiments.session or not experiments.busy or experiments.frame:
                        break
                    await asyncio.sleep(.025)
                if session != experiments.session or not experiments.frame:
                    return web.Response(status=204)
                frame = experiments.frame
            if not frame:
                raise web.HTTPNotFound()
            return web.Response(body=frame, content_type="image/jpeg")
        return web.Response(text="\ufeff" + experiments.csv(), content_type="text/csv",
                            headers={"Content-Disposition": 'attachment; filename="agentic.csv"'})

    async def export(request):
        name, task = request.match_info["name"], request.match_info["task"]
        source = request.match_info["source"]
        script = (apple if source == "apple" else robolab).script(name, task)
        return web.Response(text=script, content_type="text/plain",
                            headers={"Content-Disposition": f'attachment; filename="{source}-{name}-{task}.sh"'})

    def lookup(trial):
        if not re.fullmatch("[a-f0-9]{32}", trial):
            raise web.HTTPNotFound()
        # Publication inserts the saved record before retiring the live snapshot.
        active = experiments.active_trial
        saved = experiments.records.get(trial)
        if saved is not None:
            return saved, True
        if active and active.get("id") == trial:
            return active, False
        raise web.HTTPNotFound()

    async def turn_detail(request):
        trial, number = request.match_info["trial"], request.match_info["number"]
        record, _ = lookup(trial)
        if not re.fullmatch(r"[1-9][0-9]{0,3}", number) or int(number) > len(record["turns"]):
            raise web.HTTPNotFound()
        number = int(number)
        folder = experiments.root / trial
        names = turn_images(record, number)
        present = [i for i, name in enumerate(names) if recorded_file(folder / name)]
        attachments = dict(images=[names[i] for i in present])
        views = record["turns"][number-1].get("image_views", record.get("camera_views"))
        if views and len(views) == len(names):
            attachments["image_views"] = [views[i] for i in present]
        if request.query.get("view") in ("images", "chat"):
            # A chat preview must not transfer prompts, responses, schemas or trajectories.
            turn = record["turns"][number-1]
            previous = sum(len(turn_images(record, n)) for n in range(1, number)) if record.get("persistent") else 0
            summary = dict(attachments, control_step=turn.get("control_step"))
            if request.query.get("view") == "chat":
                summary.update({k:turn[k] for k in ("decision","feedback","perception") if k in turn})
                if turn.get("tool_calls"):
                    summary["tool_calls"] = turn["tool_calls"]
                request_data = turn.get("proposal")
                if isinstance(request_data, dict) and isinstance(request_data.get("tool"), str):
                    summary["proposal"] = {k: request_data[k] for k in ("tool", "views", "points", "actions")
                                           if k in request_data}
                    summary["rejected"] = turn.get("rejected")
                    summary["plan"] = {"preview": turn.get("plan", {}).get("preview")}
                    if "actual" in turn:
                        summary["executed_count"] = len(turn["actual"])
            return web.json_response(dict(turn=summary, earlier_images=previous))
        detail = {key: record[key] for key in TURN_FIELDS if key in record}
        if record.get("persistent"):
            earlier = record["turns"][:number-1]
            detail["thread"] = dict(
                earlier_turns=len(earlier),
                earlier_images=sum(len(turn_images(record, n+1)) for n in range(len(earlier))),
                id=next((t["raw"]["thread_id"] for t in record["turns"][:number]
                         if t.get("raw", {}).get("thread_id")), None))
        turn = await asyncio.to_thread(load_input, folder, number, record["turns"][number-1])
        detail["turn"] = dict(turn, **attachments)
        return web.json_response(detail)

    async def media(request):
        trial, name = request.match_info["trial"], request.match_info["name"]
        record, saved = lookup(trial)
        observation = re.fullmatch(r"observation-([1-9][0-9]{0,3})\.jpg", name)
        if observation:
            number = int(observation[1])
            if number > len(record["turns"]):
                raise web.HTTPNotFound()
            # Older saved trials did not record input selection.
            if (not saved or "inputs" in record) and name not in turn_images(record, number):
                raise web.HTTPNotFound()
        elif re.fullmatch(r"transport-[0-9]{1,3}\.png",name):
            if record.get("scene")!="tabletop" or not any(
                    entry.get("image")==name for turn in record["turns"] for entry in turn.get("perception",[])):
                raise web.HTTPNotFound()
        elif POLICY_IMAGE.fullmatch(name):
            returned = "image" in (record.get("inputs") or ()) and any(
                v.get("image") == name for t in record["turns"] for call in t.get("tool_calls", [])
                for v in call.get("output_images", [])
            )
            if not returned and not any(name in turn_images(record, n) for n in range(1, len(record["turns"])+1)):
                raise web.HTTPNotFound()
        elif not saved or name not in ("motion.mp4", "full.mp4", "poster.jpg", "result.json", "joints.jsonl",
                                       "final.jpg", "trajectory.npz"):
            raise web.HTTPNotFound()
        if (name in ("motion.mp4", "full.mp4", "poster.jpg")
                and record.get("video_status", "ready") != "ready"):
            raise web.HTTPNotFound()
        path = experiments.root / trial / name
        if not recorded_file(path):
            raise web.HTTPNotFound()
        return web.FileResponse(path)

    async def write(request):
        if request.path not in ("/api/tabletop/plan","/api/run") and len(await request.read()) > 32*1024:
            raise ValueError("요청이 너무 큽니다.")
        body = await request.json()
        if not isinstance(body, dict):
            raise ValueError("JSON 객체를 전송하세요.")
        if request.path == "/api/tabletop/plan":
            from ..benchmarks.tabletop import plan
            if set(body)=={"group"}:
                group = body["group"]
                if not isinstance(group,str) or not re.fullmatch("[a-f0-9]{32}",group):
                    raise ValueError("비교 실행 ID를 확인하세요.")
                rows=[r for r in experiments.gallery() if r["group"]==group]
                result=await asyncio.to_thread(plan.from_trials, rows, experiments.planners)
            else:
                result=await asyncio.to_thread(plan.validate, body, experiments.planners)
            return web.json_response(result)
        if request.path == "/api/amp1/sensors":
            if set(body)-{"session","preset","wrist_cameras"}:
                raise ValueError("세션, AMP1 프리셋, 손목 카메라만 지정할 수 있습니다.")
            return web.json_response(await asyncio.to_thread(experiments.probe_sensors,
                body["session"],body["preset"],body.get("wrist_cameras")))
        if request.path == "/api/sg2/pose":
            if set(body) not in ({"session"}, {"session", "operation"}):
                raise ValueError("관절값 확인에는 현재 세션과 수동 자세만 지정하세요.")
            return web.json_response(await asyncio.to_thread(
                experiments.inspect_pose, body["session"], body.get("operation", "reset")))
        if request.path == "/api/session":
            await asyncio.to_thread(experiments.new_session, body["mode"], body.get("scene", "arm"),
                                    body.get("inputs"), body.get("preset"), task=body.get("task"),
                                    seed=body.get("seed", 0), variant=body.get("variant", "default"))
        elif request.path in ("/api/run", "/api/bringup", "/api/reset"):
            if request.path != "/api/run":
                operation = request.path.removeprefix("/api/")
                # A legacy direct Bringup request must never trigger the wide sweep.
                unfold = operation == "bringup" and body.get("real_execution") == "unfold_from_shutdown"
                confirmation = "shutdown_pose" if operation == "reset" else operation
                if unfold:
                    confirmation = "unfold_from_shutdown"
                fields = {"session", "real_execution"}
                if operation == "reset" or unfold:
                    fields.add("fixture_confirmed")
                    if body.get("fixture_confirmed") is not True:
                        raise ValueError("양팔의 이동 경로와 실제 책상 위치를 확인하세요.")
                if set(body) != fields or body["real_execution"] != confirmation:
                    raise ValueError("선택한 실물 자세 이동을 확인하세요.")
                token = secrets.token_urlsafe(32)
                group = experiments.manual_pose(body["session"], operation, operator_token=token,
                                                unfold=unfold)
            else:
                token = secrets.token_urlsafe(32) if body.get("real_execution") == "continuous" else None
                group = await asyncio.to_thread(
                    experiments.start, body["session"], body["instruction"], body["models"],
                    body.get("repeats", 1), body.get("compare", False), presets=body.get("presets"),
                    preset=body.get("preset"), tasks=body.get("tasks"),
                    settings=body.get("settings"), variants=body.get("variants"),seed_count=body.get("seed_count",1),
                    agentic_turns=body.get("agentic_turns"),
                    real_turns=body.get("real_turns"), real_steps=body.get("real_steps"),
                    persistent=body.get("persistent", False), operator_token=token,
                    wrist_cameras=body.get("wrist_cameras"))
            # Do not expose the per-run credential through state polling, history or logs.
            state = experiments.snapshot()
            if token and state["busy"] and state["live"].get("group") == group:
                state["operator_token"] = token
            return web.json_response(state)
        elif request.path == "/api/control":
            experiments.control(body["group"], body["action"], body.get("token"), focused=body.get("focused", True))
            if body["action"] in ("pulse", "resume"):
                return web.json_response({"ok": True})
        else:
            await asyncio.to_thread(experiments.rate, body["id"], body["rating"])
        return web.json_response(experiments.snapshot())

    app.router.add_get("/", index)
    app.router.add_get("/assets/{name:[a-zA-Z0-9_-]+[.]js}", static)
    app.router.add_get("/api/sg2.bin", geometry)
    for path in ("/favicon.svg", "/agentic.js"):
        app.router.add_get(path, static)
    for path in ("state", "trials", "frame", "results.csv", "astranomy", "studies", "apple", "robolab", "tabletop"):
        app.router.add_get("/api/" + path, read)
    app.router.add_get("/api/{source:astranomy|apple}/{name}/{task}", export)
    app.router.add_get("/api/trials/{trial}/turns/{number}", turn_detail)
    app.router.add_get("/media/{trial}/{name}", media)
    for path in ("session", "run", "bringup", "reset", "control", "rate","tabletop/plan","amp1/sensors", "sg2/pose"):
        app.router.add_post("/api/" + path, write)
    return app
