#!/usr/bin/env python3
"""Acquire and verify the pinned BFCL V4 files used by this project."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import ssl
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request

from tooluse_lab.bfcl import (
    BFCL_COMMIT,
    BFCL_LICENSE,
    BFCL_LICENSE_URL,
    BFCL_REPOSITORY,
    DATA_FILES,
    verify_data_files,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "data" / "bfcl"
ALLOWED_HOST = "raw.githubusercontent.com"
MAX_DOWNLOAD_BYTES = 4 * 1024 * 1024


def _is_pinned_https(url: str) -> bool:
    parsed = urllib.parse.urlparse(url)
    try:
        port = parsed.port
    except ValueError:
        return False
    return (
        parsed.scheme == "https"
        and parsed.hostname == ALLOWED_HOST
        and port in {None, 443}
        and parsed.username is None
        and parsed.password is None
    )


class _PinnedRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001
        if not _is_pinned_https(newurl):
            raise urllib.error.URLError(f"Refusing redirect outside pinned HTTPS host: {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _file_identity(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as source:
        while block := source.read(64 * 1024):
            size += len(block)
            digest.update(block)
    return size, digest.hexdigest()


def _download(url: str, destination: Path, expected_size: int, expected_sha256: str) -> None:
    if not _is_pinned_https(url):
        raise ValueError(f"Refusing non-pinned download URL: {url}")
    if expected_size <= 0 or expected_size > MAX_DOWNLOAD_BYTES:
        raise ValueError(f"Invalid pinned size for {destination.name}: {expected_size}")
    if len(expected_sha256) != 64 or any(
        character not in "0123456789abcdef" for character in expected_sha256.lower()
    ):
        raise ValueError(f"Invalid pinned SHA-256 for {destination.name}")
    expected_sha256 = expected_sha256.lower()
    destination.parent.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener(
        _PinnedRedirectHandler(),
        urllib.request.HTTPSHandler(context=ssl.create_default_context()),
    )
    request = urllib.request.Request(
        url,
        headers={
            "Accept-Encoding": "identity",
            "User-Agent": "small-model-tool-use-lab/0.2 (+BFCL reproducibility)",
        },
    )
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".part", dir=destination.parent
    )
    try:
        written = 0
        digest = hashlib.sha256()
        with os.fdopen(fd, "wb") as output, opener.open(request, timeout=30) as response:
            if not _is_pinned_https(response.geturl()):
                raise urllib.error.URLError(f"Unexpected final download URL: {response.geturl()}")
            status = response.getcode()
            if status is not None and status != 200:
                raise urllib.error.HTTPError(url, status, "Unexpected HTTP status", response.headers, None)
            content_length = response.headers.get("Content-Length")
            if content_length is not None and int(content_length) != expected_size:
                raise ValueError(
                    f"Unexpected Content-Length for {destination.name}: "
                    f"{content_length} != {expected_size}"
                )
            while True:
                block = response.read(64 * 1024)
                if not block:
                    break
                written += len(block)
                if written > expected_size:
                    raise ValueError(f"Download exceeded the pinned size for {destination.name}")
                digest.update(block)
                output.write(block)
            output.flush()
            os.fsync(output.fileno())
        if written != expected_size:
            raise ValueError(
                f"Truncated download for {destination.name}: {written} != {expected_size} bytes"
            )
        observed_sha256 = digest.hexdigest()
        if observed_sha256 != expected_sha256:
            raise ValueError(
                f"SHA-256 mismatch for {destination.name}: {observed_sha256} != "
                f"{expected_sha256}"
            )
        # Replacement happens only after the complete payload is authenticated.
        # A failed forced refresh therefore leaves an existing valid file intact.
        os.replace(temporary_name, destination)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def acquire(output_dir: Path, *, force: bool = False) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_root = output_dir.resolve()
    for spec in DATA_FILES:
        relative = Path(spec.relative_path)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe pinned relative path: {spec.relative_path}")
        destination = output_dir / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            destination.parent.resolve().relative_to(resolved_root)
        except ValueError as exc:
            raise ValueError(f"Pinned destination escapes output directory: {destination}") from exc
        if destination.is_symlink():
            raise ValueError(f"Refusing symbolic-link destination: {destination}")
        if destination.exists() and not destination.is_file():
            raise ValueError(f"Pinned destination is not a regular file: {destination}")
        if destination.exists() and not force:
            size, digest = _file_identity(destination)
            if size == spec.size_bytes and digest == spec.sha256:
                continue
            raise ValueError(
                f"Existing BFCL file failed integrity verification: {destination}. "
                "Inspect it, then rerun with --force to replace it atomically."
            )
        print(f"Downloading {spec.relative_path} ...")
        _download(spec.url, destination, spec.size_bytes, spec.sha256)
    verified = verify_data_files(output_dir)
    manifest = {
        **verified,
        "license_url": BFCL_LICENSE_URL,
        "acquisition": {
            "method": "pinned HTTPS files with exact byte-size and SHA-256 verification",
            "raw_data_committed": False,
        },
    }
    path = output_dir / ".download-manifest.json"
    manifest_text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    fd, temporary_name = tempfile.mkstemp(prefix=".manifest.", suffix=".part", dir=output_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as output:
            output.write(manifest_text)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary_name, path)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise
    return manifest


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    value.add_argument(
        "--accept-license",
        action="store_true",
        help=f"confirm acceptance of the upstream {BFCL_LICENSE} license",
    )
    value.add_argument("--force", action="store_true", help="redownload every pinned file")
    return value


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if not args.accept_license:
        print(
            "BFCL is a third-party Apache-2.0 dataset. Review the pinned license and rerun "
            "with --accept-license:\n"
            f"  {BFCL_LICENSE_URL}",
            file=sys.stderr,
        )
        return 2
    try:
        manifest = acquire(args.output_dir.resolve(), force=args.force)
    except (OSError, ValueError, urllib.error.URLError) as exc:
        print(f"Data acquisition failed: {exc}", file=sys.stderr)
        return 1
    print(
        f"Verified {sum(item['records'] for item in manifest['files']):,} JSONL rows "
        f"from {BFCL_REPOSITORY} at {BFCL_COMMIT}."
    )
    print(f"Local data: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
