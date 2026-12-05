"""Bump JamMate version across `pyproject.toml`, `src/jammate/__init__.py`, and `Info.plist`.

Usage:
    uv run python scripts/bump_version.py 0.2.1
"""

from __future__ import annotations

import argparse
import plistlib
import re
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
_VERSION_RE = re.compile(r"^\d+\.\d+(?:\.\d+)*(?:[a-zA-Z0-9.-]*)?$")


def bump_version_files(
    new_version: str,
    *,
    repo_root: Path = REPO_ROOT,
    sync_uv_lock: bool = True,
) -> str:
    """Update version string in `pyproject.toml`, `__init__.py`, `Info.plist`, and `uv.lock`."""
    cleaned = new_version.strip().lstrip("vV")
    if not _VERSION_RE.match(cleaned):
        raise ValueError(f"Invalid version format {new_version!r}; expected e.g. '0.2.1'")

    pyproject_path = repo_root / "pyproject.toml"
    pyproject_text = pyproject_path.read_text(encoding="utf-8")
    updated_pyproject, count_pyproject = re.subn(
        r'(?m)^version = "[^"]+"$',
        f'version = "{cleaned}"',
        pyproject_text,
        count=1,
    )
    if count_pyproject != 1:
        raise RuntimeError(f"Could not update version in {pyproject_path}")
    pyproject_path.write_text(updated_pyproject, encoding="utf-8")

    init_path = repo_root / "src" / "jammate" / "__init__.py"
    init_text = init_path.read_text(encoding="utf-8")
    updated_init, count_init = re.subn(
        r'(?m)^__version__ = "[^"]+"$',
        f'__version__ = "{cleaned}"',
        init_text,
        count=1,
    )
    if count_init != 1:
        raise RuntimeError(f"Could not update __version__ in {init_path}")
    init_path.write_text(updated_init, encoding="utf-8")

    info_path = repo_root / "packaging" / "Info.plist"
    info_data = plistlib.loads(info_path.read_bytes())
    info_data["CFBundleVersion"] = cleaned
    info_data["CFBundleShortVersionString"] = cleaned
    info_path.write_bytes(plistlib.dumps(info_data))

    if sync_uv_lock and (repo_root / "uv.lock").is_file() and shutil.which("uv") is not None:
        subprocess.run(["uv", "lock"], cwd=str(repo_root), check=True)

    return cleaned


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Update JamMate version in pyproject.toml, __init__.py, and Info.plist.",
    )
    parser.add_argument(
        "version",
        help="New semantic version without leading 'v', e.g. 0.2.1",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    ver = bump_version_files(args.version)
    tag = f"v{ver}"
    print(
        f"Updated version to {ver} in pyproject.toml, "
        "src/jammate/__init__.py, packaging/Info.plist."
    )
    print("")
    print("Next steps to publish an automatic GitHub Actions update:")
    print(f'  git add -A && git commit -m "Release {tag}"')
    print(f"  git tag {tag}")
    print("  git push origin master --tags")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
