"""Check asset integrity and resumption without a network or a model."""

import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from vai_robotics.pi05_droid import download, serve


class DownloadTest(unittest.TestCase):
    def setUp(self):
        self.cache = Path(self.enterContext(TemporaryDirectory()))
        self.data = b"model"
        self.name = "weights"
        self.path = self.cache / self.name
        self.part = self.cache / (self.name + ".partial")
        assets = {self.name: {"size": len(self.data), "sha256": hashlib.sha256(self.data).hexdigest()}}
        self.enterContext(patch.object(download, "CACHE", self.cache))
        self.enterContext(patch.object(download, "ASSETS", assets))
        self.urlopen = self.enterContext(patch.object(download, "urlopen"))

    def response(self, data, status=200):
        response = BytesIO(data)
        response.status = status
        response.headers = {"Content-Range": "bytes 2-4/5"}
        return response

    def test_verified_file_needs_no_network(self):
        self.path.write_bytes(self.data)
        download.fetch(self.name)
        self.urlopen.assert_not_called()

    def test_resume_short_read_and_replace_only_once_verified(self):
        self.urlopen.side_effect = [self.response(b"mo"), self.response(b"del", status=206)]
        with patch.object(download.time, "sleep"):
            download.fetch(self.name)
        self.assertEqual(self.urlopen.call_args.args[0].get_header("Range"), "bytes=2-")
        self.assertEqual(self.path.read_bytes(), self.data)
        self.assertFalse(self.part.exists())

    def test_ignored_range_restarts_the_download(self):
        self.part.write_bytes(b"mo")
        self.urlopen.return_value = self.response(self.data)
        download.fetch(self.name)
        self.assertEqual(self.path.read_bytes(), self.data)

    def test_bad_digest_never_replaces_an_existing_file(self):
        self.path.write_bytes(b"stale")
        self.urlopen.return_value = self.response(b"wrong")
        with self.assertRaisesRegex(RuntimeError, "SHA-256"):
            download.fetch(self.name)
        self.assertEqual(self.path.read_bytes(), b"stale")
        self.urlopen.return_value = self.response(self.data)
        download.fetch(self.name)
        self.assertIsNone(self.urlopen.call_args.args[0].get_header("Range"))
        self.assertEqual(self.path.read_bytes(), self.data)

    def test_missing_shard_fails_before_loading_jax(self):
        with patch.object(serve, "CACHE", self.cache), patch.object(serve, "ASSETS", download.ASSETS):
            with self.assertRaisesRegex(RuntimeError, "weights"):
                serve.load_policy()
