"""Read-only WebSocket for the most recent SG2 pose and optional cloth mesh."""
import asyncio

from aiohttp import WSCloseCode, web

from ..runtime.joints import STREAM_HZ


def _feedback_receiver(ip):
    # The SG2 package path is set up when the robot is loaded. This independent
    # SUB socket never holds a command lease, even during an idle REAL session.
    from package.fixed_quest_transport import SG2RobotStateReceiver

    return SG2RobotStateReceiver(ip).start()


class JointSockets:
    def __init__(self, experiments):
        self.lab = experiments
        self.clients = set()
        self.receiver = self.session = None
        self.next_poll = 0.

    def _close_receiver(self):
        if self.receiver is not None:
            self.receiver.close()
        self.receiver = self.session = None

    def _sample(self):
        stream = self.lab.joint_stream
        frame = stream.latest()
        session = frame.init["session"]
        if session != self.session:
            self._close_receiver()
            if frame.init["mode"] == "real":
                self.receiver = _feedback_receiver(self.lab.robot_ip)
            self.session, self.next_poll = session, 0.
        now = asyncio.get_running_loop().time()
        if self.receiver is not None and now >= self.next_poll:
            # latest() drains the local SUB socket without blocking and applies
            # the SG2 freshness checks. Never substitute a command for missing q.
            self.next_poll = now + 1 / STREAM_HZ
            feedback = self.receiver.latest()
            stream.publish(feedback["q"] if feedback["ready"] else None, session=session)
            frame = stream.latest()
        return frame

    async def connect(self, request):
        if request.headers.get("Origin") != "http://" + request.host:
            raise web.HTTPForbidden()
        ws = web.WebSocketResponse(compress=False, heartbeat=15, max_msg_size=1024,
                                   writer_limit=16384, timeout=1)
        await ws.prepare(request)
        self.clients.add(ws)
        incoming = asyncio.create_task(ws.receive())
        previous = None
        try:
            while not ws.closed and not incoming.done():
                frame = self._sample()
                if previous is not frame:
                    # Each connection samples the latest frame independently.
                    # A slow reader skips intermediate states and has no queue.
                    async with asyncio.timeout(.25):
                        if previous is None or previous.init is not frame.init:
                            await ws.send_json(frame.init)
                        await ws.send_str(frame.payload)
                    previous = frame
                await asyncio.wait([incoming], timeout=1 / STREAM_HZ)
            if not ws.closed:
                await ws.close(code=WSCloseCode.POLICY_VIOLATION, message=b"read only")
        except (TimeoutError, ConnectionError):
            await ws.close(code=WSCloseCode.GOING_AWAY)
        finally:
            incoming.cancel()
            await asyncio.gather(incoming, return_exceptions=True)
            self.clients.discard(ws)
            if not self.clients:
                self._close_receiver()
        return ws

    async def shutdown(self, app):
        await asyncio.gather(*(ws.close(code=WSCloseCode.GOING_AWAY) for ws in tuple(self.clients)))
        self._close_receiver()


def register_joints(app, experiments):
    sockets = JointSockets(experiments)
    app.router.add_get("/api/joints", sockets.connect)
    app.on_shutdown.append(sockets.shutdown)
