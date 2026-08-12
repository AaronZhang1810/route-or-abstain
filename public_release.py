#!/usr/bin/env python3
"""Fail-closed audit and source digest for publication."""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


ROOT = Path(__file__).resolve().parent
PUBLIC_ROOT_FILES = {
    ".gitattributes",
    ".gitignore",
    "CHANGELOG.md",
    "CITATION.cff",
    "CODE_OF_CONDUCT.md",
    "CONTRIBUTING.md",
    "DATA.md",
    "LICENSE",
    "LIMITATIONS.md",
    "MATH.md",
    "Makefile",
    "NOTICE.md",
    "README.md",
    "REPORT.md",
    "RESULTS.json",
    "SECURITY.md",
    "THIRD_PARTY.md",
    "download_data.py",
    "public_release.py",
    "pyproject.toml",
    "requirements-audit-lock.txt",
    "requirements-dev-lock.txt",
    "requirements-lock.txt",
    "requirements.txt",
    "run_demo.py",
    "run_demo.sh",
}

PUBLIC_GITHUB_FILES = {
    ".github/REPOSITORY_METADATA.md",
    ".github/dependabot.yml",
    ".github/workflows/ci.yml",
    ".github/workflows/pages.yml",
}

PUBLIC_DOCUMENT_FILES = {
    "assets/architecture.svg",
    "docs/.nojekyll",
    "docs/index.html",
}

PUBLIC_TEXT_SUFFIXES = {
    ".css",
    ".html",
    ".js",
    ".json",
    ".md",
    ".svg",
    ".txt",
    ".xml",
    ".yml",
    ".yaml",
}

PUBLIC_BINARY_SUFFIXES = {".gif", ".ico", ".jpeg", ".jpg", ".png", ".webp"}

# Binary assets require deliberate visual and metadata review; add an exact relative path and SHA-256 only after that review, and treat any change as a failure.
APPROVED_BINARY_SHA256: dict[str, str] = {}

FORBIDDEN_DIRECTORY_NAMES = {
    ".cache",
    ".eggs",
    ".idea",
    ".mypy_cache",
    ".nox",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    ".rproj.user",
    ".venv",
    ".vscode",
    "__pycache__",
    "artifacts",
    "build",
    "checkpoints",
    "data",
    "dist",
    "htmlcov",
    "models",
    "node_modules",
    "outputs",
    "results",
    "venv",
}

FORBIDDEN_FILE_NAMES = {".coverage", ".ds_store", ".rdata", ".rhistory"}

FORBIDDEN_DATA_FILE_PATTERNS = (
    re.compile(r"(?i)^bfcl_v\d+.*\.jsonl?$"),
    re.compile(r"(?i)^(?:base_|tuned_)?predictions\.(?:csv|json|jsonl)$"),
    re.compile(r"(?i)^(?:test_set|preferences|world)\.(?:csv|json|jsonl)$"),
    re.compile(r"(?i)^\.download-manifest\.json$"),
)

FORBIDDEN_SUFFIXES = {
    ".7z",
    ".bin",
    ".bz2",
    ".ckpt",
    ".db",
    ".dmg",
    ".egg",
    ".feather",
    ".gz",
    ".joblib",
    ".npy",
    ".npz",
    ".onnx",
    ".parquet",
    ".pickle",
    ".pkl",
    ".pt",
    ".pth",
    ".pyc",
    ".rar",
    ".rds",
    ".safetensors",
    ".sqlite",
    ".sqlite3",
    ".tar",
    ".tgz",
    ".whl",
    ".xz",
    ".zip",
}

MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_CANDIDATE_BYTES = 20 * 1024 * 1024
MAX_HISTORY_BYTES = 64 * 1024 * 1024


def _user_home_patterns() -> tuple[tuple[str, re.Pattern[str]], ...]:
    # Split sensitive path prefixes so the scanner does not flag its own source.
    mac_home = "/" + r"Users/[^/\s]+/"
    linux_home = "/" + r"home/[^/\s]+/"
    windows_home = r"[A-Za-z]:\\" + r"Users\\[^\\\s]+\\"
    file_home = "file:///" + r"(?:Users|home)/[^/\s]+/"
    return (
        ("macOS user-home path", re.compile(mac_home)),
        ("Linux user-home path", re.compile(linux_home)),
        ("Windows user-home path", re.compile(windows_home, re.IGNORECASE)),
        ("user-home file URL", re.compile(file_home, re.IGNORECASE)),
        ("tilde-relative home path", re.compile(r"(?<![\w.])" + "~" + r"/")),
    )


def _secret_patterns() -> tuple[tuple[str, re.Pattern[str]], ...]:
    private_key = "-----BEGIN " + r"(?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY-----"
    openai_style = "s" + r"k-[A-Za-z0-9_-]{20,}"
    return (
        ("private key", re.compile(private_key)),
        ("AWS access key", re.compile(r"AKIA[0-9A-Z]{16}")),
        ("AWS temporary access key", re.compile(r"ASIA[0-9A-Z]{16}")),
        ("GitHub token", re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}")),
        ("GitHub fine-grained token", re.compile(r"github_pat_[A-Za-z0-9_]{20,}")),
        ("GitLab token", re.compile(r"glpat-[A-Za-z0-9_-]{20,}")),
        ("npm token", re.compile(r"npm_[A-Za-z0-9]{20,}")),
        ("PyPI token", re.compile(r"pypi-[A-Za-z0-9_-]{20,}")),
        ("API token", re.compile(openai_style)),
        ("Google API key", re.compile(r"AIza[A-Za-z0-9_-]{20,}")),
        ("Slack token", re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}")),
        ("bearer credential", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~-]{20,}")),
        (
            "assigned credential",
            re.compile(
                r"(?ix)\b(?:api[_-]?key|client[_-]?secret|password|passwd|"
                r"access[_-]?token|auth[_-]?token)\b\s*[\"']?\s*[:=]\s*"
                r"[\"'][^\"'\n]{8,}[\"']"
            ),
        ),
        ("credential in URL", re.compile(r"(?i)https?://[^\s/:@]+:[^\s/@]+@[^\s/]+")),
    )


PERSONAL_PATH_PATTERNS = _user_home_patterns()
SECRET_PATTERNS = _secret_patterns()

BINARY_MAGIC = {
    ".gif": (b"GIF87a", b"GIF89a"),
    ".ico": (b"\x00\x00\x01\x00",),
    ".jpeg": (b"\xff\xd8\xff",),
    ".jpg": (b"\xff\xd8\xff",),
    ".png": (b"\x89PNG\r\n\x1a\n",),
    ".webp": (b"RIFF",),
}


@dataclass(frozen=True, order=True)
class Finding:
    code: str
    path: str
    detail: str


@dataclass(frozen=True)
class ScanResult:
    findings: tuple[Finding, ...]
    candidate_files: int
    candidate_bytes: int
    source_digest: str

    @property
    def clean(self) -> bool:
        return not self.findings


def _public_candidate(relative: Path) -> bool:
    portable = relative.as_posix()
    parts = relative.parts
    if len(parts) == 1:
        return portable in PUBLIC_ROOT_FILES
    if portable in PUBLIC_GITHUB_FILES:
        return True
    if parts[0] == "tooluse_lab":
        return len(parts) == 2 and relative.suffix == ".py"
    if parts[0] == "tests":
        return len(parts) == 2 and relative.suffix == ".py"
    if parts[0] in {"assets", "docs"}:
        return portable in PUBLIC_DOCUMENT_FILES or portable in APPROVED_BINARY_SHA256
    return False


def _line_number(text: str, position: int) -> int:
    return text.count("\n", 0, position) + 1


def _content_findings(relative: Path, raw: bytes) -> list[Finding]:
    portable = relative.as_posix()
    suffix = relative.suffix.lower()
    findings: list[Finding] = []

    if suffix in PUBLIC_BINARY_SUFFIXES:
        digest = hashlib.sha256(raw).hexdigest()
        if APPROVED_BINARY_SHA256.get(portable) != digest:
            findings.append(
                Finding(
                    "unexpected-binary",
                    portable,
                    "binary asset is not present in the reviewed SHA-256 allowlist",
                )
            )
        signatures = BINARY_MAGIC[suffix]
        if not any(raw.startswith(signature) for signature in signatures):
            findings.append(
                Finding("invalid-binary-format", portable, f"content does not match {suffix} magic")
            )
        if suffix == ".webp" and (len(raw) < 12 or raw[8:12] != b"WEBP"):
            findings.append(Finding("invalid-binary-format", portable, "RIFF file is not a WebP image"))
        # Compressed image bytes are not text-scanned because arbitrary byte sequences create false credential/path matches; exact-digest approval is granted only after visual inspection and an image-metadata review.
        return findings
    else:
        if b"\x00" in raw:
            findings.append(Finding("unexpected-binary", portable, "NUL byte in a declared text file"))
        try:
            text = raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            findings.append(
                Finding("non-utf8", portable, f"strict UTF-8 decoding failed at byte {exc.start}")
            )
            return findings

    if suffix == ".svg":
        active_svg_patterns = (
            r"(?i)<\s*script\b",
            r"(?i)<\s*foreignObject\b",
            r"(?i)\bon[a-z]+\s*=",
            r"(?i)javascript\s*:",
            r"(?i)(?:href|src)\s*=\s*[\"']\s*https?://",
        )
        if any(re.search(pattern, text) for pattern in active_svg_patterns):
            findings.append(
                Finding("active-svg", portable, "SVG contains scriptable or remote active content")
            )

    if relative.parts[0] == "docs" and suffix == ".html":
        active_html_patterns = (
            r"(?i)<\s*script\b",
            r"(?i)<\s*(?:iframe|object|embed)\b",
            r"(?i)\bon[a-z]+\s*=",
            r"(?i)javascript\s*:",
            r"(?i)\b(?:src|action)\s*=\s*[\"']\s*https?://",
        )
        if any(re.search(pattern, text) for pattern in active_html_patterns):
            findings.append(
                Finding("active-pages-html", portable, "Pages HTML contains active or remote content")
            )

    for label, pattern in PERSONAL_PATH_PATTERNS:
        for match in pattern.finditer(text):
            findings.append(
                Finding(
                    "personal-path",
                    portable,
                    f"{label} at line {_line_number(text, match.start())}",
                )
            )
    for label, pattern in SECRET_PATTERNS:
        for match in pattern.finditer(text):
            findings.append(
                Finding("secret", portable, f"possible {label} at line {_line_number(text, match.start())}")
            )
    return findings


def _walk_files(root: Path) -> tuple[list[Path], list[Finding]]:
    files: list[Path] = []
    findings: list[Finding] = []
    for directory, directory_names, file_names in os.walk(root, followlinks=False):
        directory_path = Path(directory)
        directory_names.sort()
        file_names.sort()
        kept_directories: list[str] = []
        for name in directory_names:
            path = directory_path / name
            relative = path.relative_to(root)
            if name == ".git":
                continue
            if path.is_symlink():
                findings.append(
                    Finding("symlink", relative.as_posix(), "symbolic-link directories are not allowed")
                )
                continue
            if name.lower() in FORBIDDEN_DIRECTORY_NAMES:
                findings.append(
                    Finding("forbidden-path", relative.as_posix(), "local/generated directory is present")
                )
                continue
            kept_directories.append(name)
        directory_names[:] = kept_directories

        for name in file_names:
            path = directory_path / name
            relative = path.relative_to(root)
            if path.is_symlink():
                findings.append(Finding("symlink", relative.as_posix(), "symbolic-link files are not allowed"))
                continue
            files.append(path)
    return files, findings


def scan_tree(
    root: str | Path = ROOT,
    *,
    strict_local_exclusions: bool = False,
) -> ScanResult:
    root = Path(root).resolve()
    files, findings = _walk_files(root)
    source_hash = hashlib.sha256()
    candidate_files = 0
    candidate_bytes = 0

    for path in sorted(files, key=lambda item: item.relative_to(root).as_posix()):
        relative = path.relative_to(root)
        portable = relative.as_posix()
        lower_name = relative.name.lower()
        suffix = relative.suffix.lower()

        if lower_name in FORBIDDEN_FILE_NAMES:
            findings.append(Finding("forbidden-path", portable, "local/generated file is present"))
            continue
        if any(pattern.fullmatch(relative.name) for pattern in FORBIDDEN_DATA_FILE_PATTERNS):
            findings.append(
                Finding("forbidden-data", portable, "raw benchmark or row-level artifact filename")
            )
            continue
        if suffix in FORBIDDEN_SUFFIXES:
            findings.append(
                Finding("forbidden-archive", portable, f"forbidden generated/archive suffix {suffix}")
            )
            continue
        if not _public_candidate(relative):
            findings.append(
                Finding("unexpected-path", portable, "path is outside the public source/docs allowlist")
            )
            continue

        try:
            raw = path.read_bytes()
        except OSError as exc:
            findings.append(Finding("read-error", portable, str(exc)))
            continue

        candidate_files += 1
        candidate_bytes += len(raw)
        source_hash.update(portable.encode("utf-8"))
        source_hash.update(b"\x00")
        source_hash.update(str(len(raw)).encode("ascii"))
        source_hash.update(b"\x00")
        source_hash.update(raw)

        if len(raw) > MAX_FILE_BYTES:
            findings.append(
                Finding(
                    "oversized-file",
                    portable,
                    f"{len(raw):,} bytes exceeds the {MAX_FILE_BYTES:,}-byte limit",
                )
            )
        findings.extend(_content_findings(relative, raw))

    if candidate_bytes > MAX_CANDIDATE_BYTES:
        findings.append(
            Finding(
                "oversized-release",
                ".",
                f"{candidate_bytes:,} candidate bytes exceeds the {MAX_CANDIDATE_BYTES:,}-byte limit",
            )
        )

    return ScanResult(
        findings=tuple(sorted(set(findings))),
        candidate_files=candidate_files,
        candidate_bytes=candidate_bytes,
        source_digest=source_hash.hexdigest(),
    )


def scan_staged(root: str | Path = ROOT) -> ScanResult:
    """Audit exactly the Git index that the next commit would contain."""

    root = Path(root).resolve()
    try:
        boundary = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--show-toplevel"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        return ScanResult(
            findings=(Finding("git-index", ".", f"could not resolve a standalone Git index: {exc}"),),
            candidate_files=0,
            candidate_bytes=0,
            source_digest=hashlib.sha256().hexdigest(),
        )
    if Path(boundary).resolve() != root:
        return ScanResult(
            findings=(Finding("git-boundary", ".", "repository root resolves outside this project"),),
            candidate_files=0,
            candidate_bytes=0,
            source_digest=hashlib.sha256().hexdigest(),
        )

    with tempfile.TemporaryDirectory(prefix="tooluse-public-index-") as temporary:
        checkout = Path(temporary) / "candidate"
        checkout.mkdir()
        prefix = f"{checkout}{os.sep}"
        try:
            subprocess.run(
                ["git", "-C", str(root), "checkout-index", "--all", f"--prefix={prefix}"],
                check=True,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError as exc:
            detail = exc.stderr.strip() or str(exc)
            return ScanResult(
                findings=(Finding("git-index", ".", f"could not materialize staged files: {detail}"),),
                candidate_files=0,
                candidate_bytes=0,
                source_digest=hashlib.sha256().hexdigest(),
            )
        return scan_tree(checkout, strict_local_exclusions=True)


def git_history_findings(root: str | Path = ROOT) -> tuple[Finding, ...]:
    """Scan every reachable path and patch for private or third-party material."""

    root = Path(root).resolve()
    try:
        boundary = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--show-toplevel"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
        if Path(boundary).resolve() != root:
            raise RuntimeError("repository root resolves outside this project")
        commit_count = subprocess.run(
            ["git", "-C", str(root), "rev-list", "--all", "--count"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
        if int(commit_count or "0") == 0:
            return ()
        object_listing = subprocess.run(
            ["git", "-C", str(root), "rev-list", "--objects", "--all"],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout
        history = subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "log",
                "--all",
                "--format=commit %H%n%B",
                "--patch",
                "--no-color",
                "--no-ext-diff",
                "--no-textconv",
            ],
            check=True,
            capture_output=True,
            timeout=60,
        ).stdout
    except (
        FileNotFoundError,
        ValueError,
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
    ) as exc:
        raise RuntimeError("could not scan complete Git history") from exc

    if len(history) > MAX_HISTORY_BYTES:
        return (
            Finding(
                "history-too-large",
                ".git-history",
                "reachable history exceeds the built-in scan limit; use a dedicated full-history scanner",
            ),
        )

    text = history.decode("utf-8", errors="replace")
    findings: list[Finding] = []
    for line in object_listing.splitlines():
        _object_id, _separator, path_text = line.partition(" ")
        if not path_text:
            continue
        path = Path(path_text)
        lower_parts = {part.lower() for part in path.parts}
        lower_name = path.name.lower()
        if any(pattern.fullmatch(path.name) for pattern in FORBIDDEN_DATA_FILE_PATTERNS):
            findings.append(
                Finding(
                    "historical-third-party-data",
                    path_text,
                    "raw BFCL data or row-level output exists in reachable Git history",
                )
            )
        elif lower_parts & FORBIDDEN_DIRECTORY_NAMES or lower_name in FORBIDDEN_FILE_NAMES:
            findings.append(
                Finding(
                    "historical-forbidden-path",
                    path_text,
                    "local or generated material exists in reachable Git history",
                )
            )
        elif path.suffix.lower() in FORBIDDEN_SUFFIXES:
            findings.append(
                Finding(
                    "historical-forbidden-file",
                    path_text,
                    "generated, archived, or serialized material exists in reachable Git history",
                )
            )

    for label, pattern in PERSONAL_PATH_PATTERNS + SECRET_PATTERNS:
        for match in pattern.finditer(text):
            findings.append(
                Finding(
                    "history-sensitive-content",
                    ".git-history",
                    f"possible {label} in reachable history at patch line "
                    f"{_line_number(text, match.start())}",
                )
            )
    return tuple(sorted(set(findings)))


def _with_findings(result: ScanResult, extra: Sequence[Finding]) -> ScanResult:
    return ScanResult(
        findings=tuple(sorted(set(result.findings).union(extra))),
        candidate_files=result.candidate_files,
        candidate_bytes=result.candidate_bytes,
        source_digest=result.source_digest,
    )


def format_result(result: ScanResult) -> str:
    status = "CLEAN" if result.clean else "BLOCKED"
    lines = [
        f"PUBLIC RELEASE CHECK: {status}",
        f"candidate files: {result.candidate_files}",
        f"candidate bytes: {result.candidate_bytes:,}",
        f"source digest: {result.source_digest}",
    ]
    if result.findings:
        lines.append("findings:")
        lines.extend(
            f"- [{finding.code}] {finding.path}: {finding.detail}" for finding in result.findings
        )
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true", help="audit the release candidate and exit")
    action.add_argument(
        "--source-digest",
        action="store_true",
        help="print the digest of a clean release candidate",
    )
    parser.add_argument(
        "--staged",
        action="store_true",
        help="audit the Git index rather than the live working tree",
    )
    parser.add_argument(
        "--history",
        action="store_true",
        help="also scan all reachable Git history for personal paths and likely secrets",
    )
    parser.add_argument("--root", type=Path, default=ROOT, help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    root = args.root.resolve()
    result = scan_staged(root) if args.staged else scan_tree(root)
    if args.history:
        try:
            result = _with_findings(result, git_history_findings(root))
        except RuntimeError as exc:
            print(f"PUBLIC RELEASE CHECK: BLOCKED\n- [git-history] .: {exc}")
            return 2

    if args.check:
        print(format_result(result))
        return 0 if result.clean else 1
    if not result.clean:
        print(format_result(result))
        return 1
    if args.source_digest:
        print(result.source_digest)
        return 0

    print(result.source_digest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
