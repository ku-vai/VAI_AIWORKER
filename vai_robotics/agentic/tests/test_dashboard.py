"""Test the dashboard HTTP boundary using temporary files, without a frontend build."""
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import Mock, patch

from aiohttp.test_utils import TestClient, TestServer

from vai_robotics.agentic.dashboard import server


class Dashboard(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.dist = Path(self.enterContext(tempfile.TemporaryDirectory())) / "dist"
        self.enterContext(patch.object(server, "STATIC", self.dist))
        lab = self.lab = Mock()
        lab.snapshot.return_value = {"mode": "sim"}
        self.client = await self.enterAsyncContext(TestClient(TestServer(server.make_app(lab))))

    async def test_tabletop_plan_preflight_never_starts_a_session(self):
        self.lab.planners = {"model": object()}
        catalog = await self.client.get("/api/tabletop?seed=2")
        items = await catalog.json()
        self.assertEqual(len(items), 10)
        self.assertEqual(sum(t["inner_monologue"] for t in items), 8)
        headers = {"X-Agentic": "1"}
        data = dict(format="agentic.tabletop/1", models=["model"], variants=[dict(preset="saycan")],
                    tasks=["saycan-demo"], seed=2, seed_count=3)
        response = await self.client.post("/api/tabletop/plan", json=data, headers=headers)
        self.assertEqual(response.status, 200)
        self.assertEqual((await response.json())["total"], 3)
        denied = await self.client.post("/api/tabletop/plan", json=dict(data, mode="real"), headers=headers)
        self.assertEqual(denied.status, 400)
        self.assertEqual((await self.client.post("/api/tabletop/plan", json=data)).status, 403)
        self.assertEqual((await self.client.get("/api/tabletop?seed=-1")).status, 400)
        self.lab.start.assert_not_called()
        self.lab.new_session.assert_not_called()

    async def test_nonce_is_fresh_and_limited_to_styles(self):
        self.dist.mkdir()
        (self.dist / "index.html").write_text('<meta name="style-nonce" content="__AGENTIC_STYLE_NONCE__">')
        nonces = set()
        for _ in range(2):
            response = await self.client.get("/")
            self.assertEqual(response.status, 200)
            self.assertEqual(response.content_type, "text/html")
            self.assertEqual(response.headers["Cache-Control"], "no-store")
            match = re.fullmatch(r'<meta name="style-nonce" content="([A-Za-z0-9_-]{32})">', await response.text())
            self.assertIsNotNone(match)
            nonce = match[1]
            nonces.add(nonce)
            self.assertEqual(set(response.headers["Content-Security-Policy"].split("; ")), {
                "default-src 'self'", "frame-ancestors 'none'", "object-src 'none'", "base-uri 'none'",
                f"style-src 'self' 'nonce-{nonce}' '{server.JSON_FORMATTER_STYLE_HASH}'",
            })
        self.assertEqual(len(nonces), 2)

    async def test_missing_build_keeps_api_available(self):
        response = await self.client.get("/")
        self.assertEqual(response.status, 503)
        self.assertEqual(response.content_type, "text/plain")
        text = await response.text()
        for command in ("cd vai_robotics/agentic/dashboard", "npm ci", "npm run build"):
            self.assertIn(command, text)
        response = await self.client.get("/api/state")
        self.assertEqual(response.status, 200)
        self.assertEqual(await response.json(), {"mode": "sim"})
        self.assertNotIn("nonce-", response.headers["Content-Security-Policy"])

    async def test_assets_are_allowlisted(self):
        for name in ("agentic.js", "favicon.svg", "agentic.css", "vendor/json-formatter.js",
                     "vendor/json-formatter.css", "index.html", "agentic.js.map"):
            path = self.dist / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name)
            response = await self.client.get("/" + name)
            if name in ("agentic.js", "favicon.svg"):
                self.assertEqual(response.status, 200)
                self.assertEqual(await response.text(), name)
            else:
                self.assertEqual(response.status, 404)
