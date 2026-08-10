import hashlib
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import Mock, patch

import download_data
from tooluse_lab.bfcl import DataFile


class _Response:
    def __init__(
        self,
        payload: bytes,
        *,
        url: str = "https://raw.githubusercontent.com/owner/repo/commit/file.json",
        status: int = 200,
        content_length: int | None = None,
    ):
        self.payload = payload
        self.position = 0
        self.url = url
        self.status = status
        length = len(payload) if content_length is None else content_length
        self.headers = {"Content-Length": str(length)}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def geturl(self):
        return self.url

    def getcode(self):
        return self.status

    def read(self, size: int = -1):
        if self.position >= len(self.payload):
            return b""
        stop = len(self.payload) if size < 0 else min(len(self.payload), self.position + size)
        block = self.payload[self.position : stop]
        self.position = stop
        return block


class DownloadSecurityTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.url = "https://raw.githubusercontent.com/owner/repo/commit/file.json"

    def tearDown(self):
        self.temporary.cleanup()

    def opener_for(self, response: _Response):
        opener = Mock()
        opener.open.return_value = response
        return patch("download_data.urllib.request.build_opener", return_value=opener)

    def test_verified_payload_is_installed_atomically(self):
        payload = b'{"id":"row-1"}\n'
        destination = self.root / "nested" / "file.json"
        with self.opener_for(_Response(payload)):
            download_data._download(
                self.url, destination, len(payload), hashlib.sha256(payload).hexdigest()
            )
        self.assertEqual(destination.read_bytes(), payload)
        self.assertEqual(list(destination.parent.glob(".*.part")), [])

    def test_same_size_wrong_hash_is_never_installed(self):
        payload = b"wrong bytes"
        destination = self.root / "file.json"
        expected = hashlib.sha256(b"right bytes").hexdigest()
        with self.opener_for(_Response(payload)):
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                download_data._download(self.url, destination, len(payload), expected)
        self.assertFalse(destination.exists())

    def test_truncated_response_is_never_installed(self):
        payload = b"short"
        destination = self.root / "file.json"
        with self.opener_for(_Response(payload, content_length=10)):
            with self.assertRaisesRegex(ValueError, "Truncated download"):
                download_data._download(
                    self.url, destination, 10, hashlib.sha256(payload).hexdigest()
                )
        self.assertFalse(destination.exists())

    def test_unexpected_final_redirect_host_is_rejected(self):
        payload = b"content"
        response = _Response(payload, url="https://example.com/payload.json")
        with self.opener_for(response):
            with self.assertRaisesRegex(urllib.error.URLError, "Unexpected final"):
                download_data._download(
                    self.url,
                    self.root / "file.json",
                    len(payload),
                    hashlib.sha256(payload).hexdigest(),
                )

    def test_redirect_handler_rejects_http_and_other_hosts(self):
        handler = download_data._PinnedRedirectHandler()
        request = urllib.request.Request(self.url)
        for redirect in (
            "http://raw.githubusercontent.com/file",
            "https://example.com/file",
            "https://raw.githubusercontent.com:444/file",
            "https://" + "user:" + "password@" + "raw.githubusercontent.com/file",
        ):
            with self.subTest(redirect=redirect):
                with self.assertRaisesRegex(urllib.error.URLError, "pinned HTTPS host"):
                    handler.redirect_request(request, None, 302, "Found", {}, redirect)

    def test_tampered_existing_file_requires_force(self):
        expected_payload = b"expected"
        spec = DataFile(
            "BFCL_v4_example.json",
            len(expected_payload),
            hashlib.sha256(expected_payload).hexdigest(),
            1,
        )
        destination = self.root / spec.relative_path
        destination.write_bytes(b"tampered")
        with patch.object(download_data, "DATA_FILES", (spec,)):
            with self.assertRaisesRegex(ValueError, "--force"):
                download_data.acquire(self.root)

    def test_verified_existing_file_is_reused_without_network(self):
        payload = b'{"id":"one"}\n'
        spec = DataFile(
            "BFCL_v4_example.json",
            len(payload),
            hashlib.sha256(payload).hexdigest(),
            1,
        )
        (self.root / spec.relative_path).write_bytes(payload)
        verified = {
            "dataset": "fixture",
            "repository": "fixture",
            "commit": "fixture",
            "license": "Apache-2.0",
            "files": [{"records": 1}],
        }
        with (
            patch.object(download_data, "DATA_FILES", (spec,)),
            patch.object(download_data, "verify_data_files", return_value=verified),
            patch.object(download_data, "_download") as downloader,
        ):
            manifest = download_data.acquire(self.root)
        downloader.assert_not_called()
        self.assertEqual(manifest["files"][0]["records"], 1)
        self.assertTrue((self.root / ".download-manifest.json").is_file())

    def test_pinned_relative_path_cannot_escape_output_directory(self):
        spec = DataFile("../outside.json", 1, hashlib.sha256(b"x").hexdigest(), 1)
        with patch.object(download_data, "DATA_FILES", (spec,)):
            with self.assertRaisesRegex(ValueError, "Unsafe pinned relative path"):
                download_data.acquire(self.root)

    def test_failed_forced_refresh_preserves_existing_file(self):
        destination = self.root / "file.json"
        original = b"known-good"
        destination.write_bytes(original)
        replacement = b"wrong-data"
        expected = hashlib.sha256(b"right-data").hexdigest()
        with self.opener_for(_Response(replacement)):
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                download_data._download(self.url, destination, len(replacement), expected)
        self.assertEqual(destination.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
