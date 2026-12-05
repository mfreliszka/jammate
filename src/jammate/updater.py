"""In-app GitHub Releases updater and atomic macOS `.app` swapper.

Pure Python standard-library implementation (no `PySide6`, `magenta_rt`, or `sounddevice`
imports) supporting two update tiers:
1. **Fast patch (~2 MB):** When `uv.lock` SHA-256 matches the installed standalone bundle,
   downloads `JamMate-patch-arm64.tar.gz`, clones the existing `.app` via APFS copy-on-write,
   overlays `src/jammate`, `assets/`, `Info.plist`, and `build-info.json`, and ad-hoc signs.
2. **Full bundle (~350 MB):** When `uv.lock` changed (or patch is unavailable), downloads the
   complete `JamMate-macos-arm64.tar.gz` bundle, verifies SHA-256, strips quarantine xattrs,
   and atomically swaps `/Applications/JamMate.app` on relaunch.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Any

from jammate import APP_BUNDLE_NAME, __version__

logger = logging.getLogger(__name__)

DEFAULT_GITHUB_REPO = "mfreliszka/jammate"
BUNDLE_IDENTIFIER = "com.jammate.app"
PATCH_ARCHIVE_NAME = "JamMate-patch-arm64.tar.gz"
FULL_ARCHIVE_NAME = "JamMate-macos-arm64.tar.gz"
MANIFEST_FILENAME = "release-manifest.json"
BUILD_INFO_FILENAME = "build-info.json"
ADHOC_TCC_MARKER_FILENAME = "adhoc_tcc_marker.json"
DEFAULT_ADHOC_TCC_MARKER_PATH = (
    Path.home() / "Library" / "Application Support" / "JamMate" / ADHOC_TCC_MARKER_FILENAME
)

_CHUNK_SIZE_BYTES = 65_536
_USER_AGENT = "JamMate-Updater/1.0"
_VERSION_CORE_RE = re.compile(r"^[vV]?(\d+(?:\.\d+)*)")


def parse_version_tuple(version_str: str) -> tuple[int, ...]:
    """Parse a semantic version string (e.g. `'v0.2.1'`) into an integer tuple."""
    cleaned = version_str.strip()
    match = _VERSION_CORE_RE.match(cleaned)
    if match is None:
        return (0,)
    core = match.group(1)
    return tuple(int(part) for part in core.split("."))


def is_newer_version(current_version: str, candidate_version: str) -> bool:
    """Return True if `candidate_version` is strictly newer than `current_version`."""
    cur = list(parse_version_tuple(current_version))
    cand = list(parse_version_tuple(candidate_version))
    max_len = max(len(cur), len(cand))
    cur.extend([0] * (max_len - len(cur)))
    cand.extend([0] * (max_len - len(cand)))
    return tuple(cand) > tuple(cur)


def compute_file_sha256(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of `path`."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_CHUNK_SIZE_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class InstalledBuildInfo:
    """Metadata describing the currently running JamMate installation."""

    version: str
    uv_lock_sha256: str | None
    standalone: bool
    github_repo: str
    app_bundle_path: Path | None

    @property
    def can_self_update(self) -> bool:
        """Return True when running from an updatable `.app` bundle directory."""
        return (
            self.app_bundle_path is not None
            and self.app_bundle_path.suffix == ".app"
            and self.app_bundle_path.is_dir()
        )


def _find_app_bundle_from_path(path: Path) -> Path | None:
    resolved = path.resolve()
    for candidate in (resolved, *resolved.parents):
        if candidate.suffix == ".app" and (candidate / "Contents" / "Info.plist").is_file():
            return candidate
    return None


def detect_installed_build(
    *,
    module_file: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> InstalledBuildInfo:
    """Inspect environment and bundle metadata for the currently running JamMate build."""
    env_map = os.environ if env is None else env
    app_bundle_path: Path | None = None

    raw_bundle = env_map.get("JAMMATE_APP_BUNDLE")
    if raw_bundle:
        candidate = Path(raw_bundle).expanduser()
        if candidate.suffix == ".app" and candidate.is_dir():
            app_bundle_path = candidate

    if app_bundle_path is None:
        app_bundle_path = _find_app_bundle_from_path(module_file or Path(__file__))

    version = __version__
    uv_lock_sha256: str | None = None
    standalone = False
    github_repo = DEFAULT_GITHUB_REPO

    if app_bundle_path is not None:
        build_info_path = app_bundle_path / "Contents" / "Resources" / BUILD_INFO_FILENAME
        if build_info_path.is_file():
            try:
                raw = json.loads(build_info_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    if isinstance(raw.get("version"), str) and raw["version"].strip():
                        version = raw["version"].strip().lstrip("vV")
                    if isinstance(raw.get("uv_lock_sha256"), str) and raw["uv_lock_sha256"].strip():
                        uv_lock_sha256 = raw["uv_lock_sha256"].strip().lower()
                    standalone = bool(raw.get("standalone", False))
                    if isinstance(raw.get("github_repo"), str) and raw["github_repo"].strip():
                        github_repo = raw["github_repo"].strip()
            except Exception as exc:
                logger.warning("Failed to parse %s: %s", build_info_path, exc)

    env_repo = env_map.get("JAMMATE_UPDATE_REPO")
    if env_repo and env_repo.strip():
        github_repo = env_repo.strip()

    return InstalledBuildInfo(
        version=version,
        uv_lock_sha256=uv_lock_sha256,
        standalone=standalone,
        github_repo=github_repo,
        app_bundle_path=app_bundle_path,
    )


@dataclass(frozen=True, slots=True)
class ReleaseManifest:
    """Release metadata published alongside GitHub Release archives."""

    version: str
    tag_name: str
    uv_lock_sha256: str | None
    patch_url: str | None
    patch_sha256: str | None
    patch_size_bytes: int
    full_url: str | None
    full_sha256: str | None
    full_size_bytes: int
    html_url: str | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "tag_name": self.tag_name,
            "uv_lock_sha256": self.uv_lock_sha256,
            "patch_url": self.patch_url,
            "patch_sha256": self.patch_sha256,
            "patch_size_bytes": self.patch_size_bytes,
            "full_url": self.full_url,
            "full_sha256": self.full_sha256,
            "full_size_bytes": self.full_size_bytes,
            "html_url": self.html_url,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ReleaseManifest:
        raw_version = str(data.get("version", "")).strip().lstrip("vV")
        raw_tag = str(data.get("tag_name") or (f"v{raw_version}" if raw_version else "")).strip()
        if not raw_version and raw_tag:
            raw_version = raw_tag.lstrip("vV")
        raw_lock = data.get("uv_lock_sha256")
        lock_sha = str(raw_lock).strip().lower() if isinstance(raw_lock, str) and raw_lock else None
        return cls(
            version=raw_version,
            tag_name=raw_tag,
            uv_lock_sha256=lock_sha,
            patch_url=_opt_str(data.get("patch_url")),
            patch_sha256=_opt_lower_str(data.get("patch_sha256")),
            patch_size_bytes=max(0, int(data.get("patch_size_bytes") or 0)),
            full_url=_opt_str(data.get("full_url")),
            full_sha256=_opt_lower_str(data.get("full_sha256")),
            full_size_bytes=max(0, int(data.get("full_size_bytes") or 0)),
            html_url=_opt_str(data.get("html_url")),
            notes=str(data.get("notes") or ""),
        )


def _opt_str(value: Any) -> str | None:
    if isinstance(value, str):
        stripped = value.strip()
        return stripped if stripped else None
    return None


def _opt_lower_str(value: Any) -> str | None:
    val = _opt_str(value)
    return val.lower() if val is not None else None


class UpdateStatus(StrEnum):
    """Lifecycle states for the in-app self-updater."""

    IDLE = "idle"
    CHECKING = "checking"
    UP_TO_DATE = "up_to_date"
    AVAILABLE = "available"
    DOWNLOADING = "downloading"
    APPLYING = "applying"
    READY_TO_RESTART = "ready_to_restart"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class UpdateStateSnapshot:
    """Immutable snapshot polled by the Qt UI thread."""

    status: UpdateStatus
    current_version: str
    can_self_update: bool
    available_release: ReleaseManifest | None = None
    use_fast_patch: bool = False
    downloaded_bytes: int = 0
    total_bytes: int = 0
    staged_app_path: Path | None = None
    error_message: str | None = None


def _default_http_get_json(
    url: str,
    headers: dict[str, str],
    timeout_seconds: float,
) -> dict[str, Any]:
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
        raw = resp.read().decode("utf-8")
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object from {url}")
    return parsed


def _default_download_file(
    url: str,
    dest_path: Path,
    headers: dict[str, str],
    timeout_seconds: float,
    on_progress: Callable[[int, int], None] | None,
) -> None:
    req = urllib.request.Request(url, headers=headers)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(f"{dest_path.suffix}.part")
    try:
        with (
            urllib.request.urlopen(req, timeout=timeout_seconds) as resp,
            tmp_path.open("wb") as fh,
        ):
            content_len = resp.headers.get("Content-Length")
            total_bytes = int(content_len) if content_len and content_len.isdigit() else 0
            downloaded_bytes = 0
            while True:
                chunk = resp.read(_CHUNK_SIZE_BYTES)
                if not chunk:
                    break
                fh.write(chunk)
                downloaded_bytes += len(chunk)
                if on_progress is not None:
                    on_progress(downloaded_bytes, total_bytes)
        tmp_path.replace(dest_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _build_github_headers(github_token: str | None) -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": _USER_AGENT,
    }
    if github_token:
        headers["Authorization"] = f"Bearer {github_token}"
    return headers


def fetch_latest_release(
    github_repo: str = DEFAULT_GITHUB_REPO,
    *,
    manifest_url_override: str | None = None,
    github_token: str | None = None,
    timeout_seconds: float = 8.0,
    http_get_json: Callable[[str, dict[str, str], float], dict[str, Any]] | None = None,
) -> ReleaseManifest | None:
    """Query GitHub Releases (or `manifest_url_override`) for the latest release manifest."""
    getter = http_get_json or _default_http_get_json
    token = github_token or os.environ.get("JAMMATE_GITHUB_TOKEN") or os.environ.get("GITHUB_TOKEN")
    headers = _build_github_headers(token)

    override_url = manifest_url_override or os.environ.get("JAMMATE_UPDATE_MANIFEST_URL")
    if override_url:
        manifest_data = getter(override_url, headers, timeout_seconds)
        return ReleaseManifest.from_dict(manifest_data)

    api_url = f"https://api.github.com/repos/{github_repo}/releases/latest"
    try:
        release_json = getter(api_url, headers, timeout_seconds)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise

    assets_raw = release_json.get("assets")
    asset_map: dict[str, dict[str, Any]] = {}
    if isinstance(assets_raw, list):
        for asset in assets_raw:
            if isinstance(asset, dict) and isinstance(asset.get("name"), str):
                asset_map[asset["name"]] = asset

    manifest_asset = asset_map.get(MANIFEST_FILENAME)
    manifest_data: dict[str, Any]
    if manifest_asset and isinstance(manifest_asset.get("browser_download_url"), str):
        manifest_data = getter(manifest_asset["browser_download_url"], headers, timeout_seconds)
    else:
        tag_name = str(release_json.get("tag_name") or "").strip()
        manifest_data = {
            "version": tag_name.lstrip("vV"),
            "tag_name": tag_name,
        }

    manifest = ReleaseManifest.from_dict(manifest_data)

    def _resolve_asset_url(current_url: str | None, asset_name: str) -> str | None:
        if current_url and current_url.startswith(("http://", "https://", "file://")):
            return current_url
        asset = asset_map.get(asset_name)
        if asset and isinstance(asset.get("browser_download_url"), str):
            return str(asset["browser_download_url"])
        return current_url

    def _resolve_asset_size(current_size: int, asset_name: str) -> int:
        if current_size > 0:
            return current_size
        asset = asset_map.get(asset_name)
        if asset and isinstance(asset.get("size"), int):
            return max(0, int(asset["size"]))
        return 0

    patch_url = _resolve_asset_url(manifest.patch_url, PATCH_ARCHIVE_NAME)
    full_url = _resolve_asset_url(manifest.full_url, FULL_ARCHIVE_NAME)
    patch_size_bytes = _resolve_asset_size(manifest.patch_size_bytes, PATCH_ARCHIVE_NAME)
    full_size_bytes = _resolve_asset_size(manifest.full_size_bytes, FULL_ARCHIVE_NAME)
    html_url = manifest.html_url or _opt_str(release_json.get("html_url"))
    notes = manifest.notes or str(release_json.get("body") or "")

    return replace(
        manifest,
        patch_url=patch_url,
        full_url=full_url,
        patch_size_bytes=patch_size_bytes,
        full_size_bytes=full_size_bytes,
        html_url=html_url,
        notes=notes,
    )


def should_use_fast_patch(installed: InstalledBuildInfo, release: ReleaseManifest) -> bool:
    """Return True when the fast ~2 MB code patch can safely update `installed`."""
    return bool(
        installed.can_self_update
        and installed.standalone
        and release.patch_url
        and release.patch_sha256
        and installed.uv_lock_sha256
        and release.uv_lock_sha256
        and installed.uv_lock_sha256 == release.uv_lock_sha256
    )


def _safe_extract_tar(archive_path: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, mode="r:gz") as tf:
        for member in tf.getmembers():
            member_path = Path(member.name)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise ValueError(f"Unsafe archive entry path: {member.name!r}")
            target_path = (dest_dir / member_path).resolve()
            if target_path != dest_resolved and dest_resolved not in target_path.parents:
                raise ValueError(f"Archive path escapes target directory: {member.name!r}")
        tf.extractall(dest_dir, filter="tar")


def _clone_app_bundle(src_app: Path, dst_app: Path) -> None:
    if dst_app.exists():
        shutil.rmtree(dst_app)
    cp_bin = "/bin/cp"
    if Path(cp_bin).is_file():
        res = subprocess.run(
            [cp_bin, "-cR", str(src_app), str(dst_app)],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and dst_app.is_dir():
            return
    shutil.copytree(src_app, dst_app, symlinks=True)


def _apply_patch_overlay(staged_app: Path, patch_extract_dir: Path) -> None:
    source_root = patch_extract_dir
    for bundle_name in (APP_BUNDLE_NAME, "JamMate.app"):
        if (patch_extract_dir / bundle_name / "Contents").is_dir():
            source_root = patch_extract_dir / bundle_name
            break
    if not (source_root / "Contents").is_dir():
        raise ValueError("Patch archive is missing Contents/ directory")

    src_contents = source_root / "Contents"
    dst_contents = staged_app / "Contents"
    src_resources = src_contents / "Resources"
    dst_resources = dst_contents / "Resources"

    info_plist = src_contents / "Info.plist"
    if info_plist.is_file():
        shutil.copy2(info_plist, dst_contents / "Info.plist")

    launcher_src = src_contents / "MacOS" / "JamMate"
    if launcher_src.is_file():
        dst_macos = dst_contents / "MacOS"
        dst_macos.mkdir(parents=True, exist_ok=True)
        launcher_dst = dst_macos / "JamMate"
        shutil.copy2(launcher_src, launcher_dst)
        mode = launcher_dst.stat().st_mode
        launcher_dst.chmod(mode | 0o755)

    for dir_name in ("jammate", "assets"):
        src_dir = src_resources / dir_name
        if src_dir.is_dir():
            dst_dir = dst_resources / dir_name
            if dst_dir.exists():
                shutil.rmtree(dst_dir)
            shutil.copytree(src_dir, dst_dir, symlinks=True)

    for file_name in (BUILD_INFO_FILENAME, "JamMate.icns", "entitlements.plist"):
        src_file = src_resources / file_name
        if src_file.is_file():
            dst_resources.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, dst_resources / file_name)


def _find_extracted_app(extract_dir: Path) -> Path:
    for bundle_name in (APP_BUNDLE_NAME, "JamMate.app"):
        direct = extract_dir / bundle_name
        if direct.is_dir():
            return direct
    for candidate in sorted(extract_dir.rglob("*.app")):
        if candidate.is_dir() and (candidate / "Contents" / "Info.plist").is_file():
            return candidate
    raise FileNotFoundError(f"No .app bundle found inside extracted archive at {extract_dir}")


def _verify_staged_app_bundle(staged_app: Path) -> None:
    info_plist = staged_app / "Contents" / "Info.plist"
    exe_path = staged_app / "Contents" / "MacOS" / "JamMate"
    if not info_plist.is_file():
        raise FileNotFoundError(f"Staged bundle missing Info.plist: {info_plist}")
    if not exe_path.is_file() or not os.access(exe_path, os.X_OK):
        raise FileNotFoundError(f"Staged bundle missing executable launcher: {exe_path}")


def stage_release_update(
    installed: InstalledBuildInfo,
    release: ReleaseManifest,
    *,
    staging_root: Path | None = None,
    timeout_seconds: float = 120.0,
    github_token: str | None = None,
    sign: bool = True,
    on_progress: Callable[[int, int], None] | None = None,
    on_applying: Callable[[], None] | None = None,
    download_fn: Callable[
        [str, Path, dict[str, str], float, Callable[[int, int], None] | None],
        None,
    ]
    | None = None,
) -> Path:
    """Download, verify SHA-256, extract/patch, and stage the updated `JamMate.app`."""
    if not installed.can_self_update or installed.app_bundle_path is None:
        raise RuntimeError("Self-update requires JamMate to run from a packaged .app bundle")

    use_patch = should_use_fast_patch(installed, release)
    if use_patch:
        archive_url = release.patch_url
        expected_sha256 = release.patch_sha256
        archive_name = PATCH_ARCHIVE_NAME
    else:
        archive_url = release.full_url
        expected_sha256 = release.full_sha256
        archive_name = FULL_ARCHIVE_NAME

    if not archive_url:
        raise ValueError(
            f"Release {release.version} does not provide a download URL for {archive_name}"
        )
    if not expected_sha256:
        raise ValueError(
            f"Release {release.version} is missing expected SHA-256 for {archive_name}"
        )

    root = staging_root or (Path.home() / "Library" / "Caches" / "JamMate" / "updates")
    work_dir = root / f"v{release.version}"
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    archive_path = work_dir / archive_name
    downloader = download_fn or _default_download_file
    token = github_token or os.environ.get("JAMMATE_GITHUB_TOKEN") or os.environ.get("GITHUB_TOKEN")
    headers = _build_github_headers(token)
    headers["Accept"] = "application/octet-stream"

    downloader(archive_url, archive_path, headers, timeout_seconds, on_progress)

    actual_sha256 = compute_file_sha256(archive_path)
    if actual_sha256.lower() != expected_sha256.lower():
        archive_path.unlink(missing_ok=True)
        raise ValueError(
            f"SHA-256 checksum mismatch for {archive_name}: "
            f"expected {expected_sha256}, got {actual_sha256}"
        )

    if on_applying is not None:
        on_applying()

    if use_patch:
        staged_app = work_dir / installed.app_bundle_path.name
        _clone_app_bundle(installed.app_bundle_path, staged_app)
        patch_extract_dir = work_dir / "patch_extract"
        _safe_extract_tar(archive_path, patch_extract_dir)
        _apply_patch_overlay(staged_app, patch_extract_dir)
        shutil.rmtree(patch_extract_dir, ignore_errors=True)
    else:
        full_extract_dir = work_dir / "full_extract"
        _safe_extract_tar(archive_path, full_extract_dir)
        extracted_app = _find_extracted_app(full_extract_dir)
        staged_app = work_dir / extracted_app.name
        if extracted_app != staged_app:
            if staged_app.exists():
                shutil.rmtree(staged_app)
            shutil.move(str(extracted_app), str(staged_app))
            shutil.rmtree(full_extract_dir, ignore_errors=True)

    archive_path.unlink(missing_ok=True)

    xattr_bin = shutil.which("xattr")
    if xattr_bin is not None:
        subprocess.run([xattr_bin, "-cr", str(staged_app)], capture_output=True, text=True)

    if sign:
        codesign_bin = shutil.which("codesign")
        if codesign_bin is not None:
            entitlements = staged_app / "Contents" / "Resources" / "entitlements.plist"
            cmd = [codesign_bin, "--force", "--deep", "--sign", "-"]
            if entitlements.is_file():
                cmd.extend(["--entitlements", str(entitlements)])
            cmd.append(str(staged_app))
            subprocess.run(cmd, check=True, capture_output=True, text=True)

    _verify_staged_app_bundle(staged_app)
    return staged_app


def build_swap_shell_script(target_app: Path, staged_app: Path, wait_pid: int) -> str:
    """Build a POSIX shell script that waits for `wait_pid`, swaps `.app`, and relaunches."""
    target_q = shlex.quote(str(target_app))
    staged_q = shlex.quote(str(staged_app))
    backup_q = shlex.quote(f"{target_app}.bak")
    return f"""#!/bin/sh
set -u
WAIT_PID={int(wait_pid)}
TARGET_APP={target_q}
STAGED_APP={staged_q}
BACKUP_APP={backup_q}

i=0
while kill -0 "$WAIT_PID" 2>/dev/null; do
    i=$((i + 1))
    if [ "$i" -ge 75 ]; then
        break
    fi
    sleep 0.2
done

swap_direct() {{
    rm -rf "$BACKUP_APP"
    mv "$TARGET_APP" "$BACKUP_APP" || return 1
    if mv "$STAGED_APP" "$TARGET_APP"; then
        rm -rf "$BACKUP_APP"
        return 0
    fi
    mv "$BACKUP_APP" "$TARGET_APP" 2>/dev/null || true
    return 1
}}

if ! swap_direct; then
    CMD="rm -rf '$BACKUP_APP' && mv '$TARGET_APP' '$BACKUP_APP' && "
    CMD="$CMD mv '$STAGED_APP' '$TARGET_APP' && rm -rf '$BACKUP_APP'"
    /usr/bin/osascript -e "do shell script \\"$CMD\\" with administrator privileges" || {{
        if [ ! -d "$TARGET_APP" ] && [ -d "$BACKUP_APP" ]; then
            mv "$BACKUP_APP" "$TARGET_APP" 2>/dev/null || true
        fi
        exit 1
    }}
fi

/usr/bin/xattr -cr "$TARGET_APP" 2>/dev/null || true
if /usr/bin/codesign -dv "$TARGET_APP" 2>&1 | grep -q "Signature=adhoc"; then
    /usr/bin/tccutil reset Microphone {BUNDLE_IDENTIFIER} 2>/dev/null || true
fi
/usr/bin/open "$TARGET_APP"
rm -f "$0"
"""


def is_adhoc_signed_bundle(app_bundle: Path) -> bool:
    """Return True if `app_bundle` carries an ad-hoc macOS code signature (`Signature=adhoc`)."""
    codesign_bin = shutil.which("codesign")
    if codesign_bin is None or not app_bundle.is_dir():
        return False
    try:
        proc = subprocess.run(
            [codesign_bin, "-dv", str(app_bundle)],
            capture_output=True,
            text=True,
            timeout=2.0,
        )
    except Exception:
        return False
    combined = f"{proc.stdout}\n{proc.stderr}"
    return "Signature=adhoc" in combined


def compute_bundle_binary_fingerprint(app_bundle: Path, version: str) -> str:
    """Compute a SHA-256 fingerprint of the bundle's main executable, `Info.plist`, and version."""
    digest = hashlib.sha256()
    digest.update(version.encode("utf-8"))
    for rel in (
        Path("Contents") / "MacOS" / "JamMate",
        Path("Contents") / "Info.plist",
    ):
        candidate = app_bundle / rel
        if candidate.is_file():
            digest.update(compute_file_sha256(candidate).encode("ascii"))
    return digest.hexdigest()


def reset_microphone_tcc(bundle_id: str = BUNDLE_IDENTIFIER) -> bool:
    """Reset stale macOS TCC Microphone records for `bundle_id` via `/usr/bin/tccutil`."""
    tccutil_bin = shutil.which("tccutil") or "/usr/bin/tccutil"
    if not Path(tccutil_bin).is_file():
        return False
    try:
        proc = subprocess.run(
            [tccutil_bin, "reset", "Microphone", bundle_id],
            capture_output=True,
            text=True,
            timeout=3.0,
        )
    except Exception as exc:
        logger.warning("Failed to run tccutil Microphone reset for %s: %s", bundle_id, exc)
        return False
    return proc.returncode == 0


def ensure_fresh_adhoc_mic_permission(
    *,
    installed_info: InstalledBuildInfo | None = None,
    marker_path: Path = DEFAULT_ADHOC_TCC_MARKER_PATH,
    bundle_id: str = BUNDLE_IDENTIFIER,
    platform_name: str | None = None,
    is_adhoc_fn: Callable[[Path], bool] = is_adhoc_signed_bundle,
    reset_fn: Callable[[str], bool] = reset_microphone_tcc,
) -> bool:
    """Clear stale macOS Sequoia ad-hoc `CDHash` TCC Microphone state once after a bundle update.

    On macOS 15+, an ad-hoc signed `.app` whose `CDHash` changed via in-app update receives silent
    zero-filled audio frames (`-80 dBFS`) from CoreAudio without re-prompting. Resetting the
    `Microphone` TCC entry once per new ad-hoc binary fingerprint lets macOS cleanly prompt the
    user on the next `START JAM`. Never runs outside a packaged macOS `.app` bundle or on
    Developer-ID-signed builds.
    """
    plat = sys.platform if platform_name is None else platform_name
    if plat != "darwin":
        return False
    info = installed_info or detect_installed_build()
    app_bundle = info.app_bundle_path
    if not info.can_self_update or app_bundle is None:
        return False
    if not is_adhoc_fn(app_bundle):
        return False

    fingerprint = compute_bundle_binary_fingerprint(app_bundle, info.version)
    if marker_path.is_file():
        try:
            saved = json.loads(marker_path.read_text(encoding="utf-8"))
            if isinstance(saved, dict) and saved.get("fingerprint") == fingerprint:
                return False
        except Exception as exc:
            logger.debug("Could not read ad-hoc TCC marker %s: %s", marker_path, exc)

    did_reset = reset_fn(bundle_id)
    try:
        marker_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = marker_path.with_suffix(f"{marker_path.suffix}.tmp")
        payload = json.dumps({"version": info.version, "fingerprint": fingerprint}, indent=2) + "\n"
        tmp_path.write_text(payload, encoding="utf-8")
        tmp_path.replace(marker_path)
    except Exception as exc:
        logger.warning("Could not write ad-hoc TCC marker %s: %s", marker_path, exc)

    if did_reset:
        logger.info(
            "Cleared stale ad-hoc macOS Microphone TCC entry for %s (v%s).",
            bundle_id,
            info.version,
        )
    return did_reset


def spawn_atomic_swap_and_relaunch(
    target_app: Path,
    staged_app: Path,
    *,
    wait_pid: int | None = None,
) -> Path:
    """Spawn a detached shell helper that swaps `staged_app` over `target_app` and relaunches."""
    pid = os.getpid() if wait_pid is None else wait_pid
    script_text = build_swap_shell_script(target_app, staged_app, pid)
    fd, raw_path = tempfile.mkstemp(prefix="jammate_update_", suffix=".sh")
    script_path = Path(raw_path)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(script_text)
    script_path.chmod(0o700)
    subprocess.Popen(
        ["/bin/sh", str(script_path)],
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
    )
    return script_path


class AppUpdateController:
    """Coordinates background update checks, staging, and relaunch for `MainWindow`."""

    def __init__(
        self,
        *,
        installed_info: InstalledBuildInfo | None = None,
        fetch_fn: Callable[[str], ReleaseManifest | None] | None = None,
        stage_fn: Callable[
            [InstalledBuildInfo, ReleaseManifest, Callable[[int, int], None], Callable[[], None]],
            Path,
        ]
        | None = None,
        relaunch_fn: Callable[[Path, Path], object] | None = None,
    ) -> None:
        self._installed = installed_info or detect_installed_build()
        self._fetch_fn = fetch_fn or (lambda repo: fetch_latest_release(repo))
        self._stage_fn = stage_fn or (
            lambda inst, rel, on_prog, on_apply: stage_release_update(
                inst,
                rel,
                on_progress=on_prog,
                on_applying=on_apply,
            )
        )
        self._relaunch_fn = relaunch_fn or spawn_atomic_swap_and_relaunch
        self._lock = threading.Lock()
        self._snapshot = UpdateStateSnapshot(
            status=UpdateStatus.IDLE,
            current_version=self._installed.version,
            can_self_update=self._installed.can_self_update,
        )
        self._check_thread: threading.Thread | None = None
        self._install_thread: threading.Thread | None = None
        self._relaunched = False

    @property
    def installed_info(self) -> InstalledBuildInfo:
        return self._installed

    @property
    def snapshot(self) -> UpdateStateSnapshot:
        with self._lock:
            return self._snapshot

    def start_check(self) -> None:
        """Start a non-blocking check against GitHub Releases for a newer version."""
        with self._lock:
            if self._check_thread is not None and self._check_thread.is_alive():
                return
            if self._snapshot.status in (UpdateStatus.DOWNLOADING, UpdateStatus.APPLYING):
                return
            self._snapshot = UpdateStateSnapshot(
                status=UpdateStatus.CHECKING,
                current_version=self._installed.version,
                can_self_update=self._installed.can_self_update,
            )
            thread = threading.Thread(
                target=self._run_check,
                name="jammate-update-check",
                daemon=False,
            )
            self._check_thread = thread
        thread.start()

    def _run_check(self) -> None:
        try:
            release = self._fetch_fn(self._installed.github_repo)
        except Exception as exc:
            logger.warning("Update check failed: %s", exc)
            with self._lock:
                self._snapshot = UpdateStateSnapshot(
                    status=UpdateStatus.FAILED,
                    current_version=self._installed.version,
                    can_self_update=self._installed.can_self_update,
                    error_message=str(exc),
                )
            return

        with self._lock:
            if release is None or not is_newer_version(self._installed.version, release.version):
                self._snapshot = UpdateStateSnapshot(
                    status=UpdateStatus.UP_TO_DATE,
                    current_version=self._installed.version,
                    can_self_update=self._installed.can_self_update,
                    available_release=release,
                )
            else:
                use_patch = should_use_fast_patch(self._installed, release)
                total = release.patch_size_bytes if use_patch else release.full_size_bytes
                self._snapshot = UpdateStateSnapshot(
                    status=UpdateStatus.AVAILABLE,
                    current_version=self._installed.version,
                    can_self_update=self._installed.can_self_update,
                    available_release=release,
                    use_fast_patch=use_patch,
                    total_bytes=total,
                )

    def start_install(self) -> bool:
        """Download and stage the currently available release in the background."""
        with self._lock:
            if self._install_thread is not None and self._install_thread.is_alive():
                return False
            release = self._snapshot.available_release
            if release is None or not self._installed.can_self_update:
                return False
            use_patch = should_use_fast_patch(self._installed, release)
            total = release.patch_size_bytes if use_patch else release.full_size_bytes
            self._snapshot = UpdateStateSnapshot(
                status=UpdateStatus.DOWNLOADING,
                current_version=self._installed.version,
                can_self_update=self._installed.can_self_update,
                available_release=release,
                use_fast_patch=use_patch,
                downloaded_bytes=0,
                total_bytes=total,
            )
            thread = threading.Thread(
                target=self._run_install,
                args=(release, use_patch),
                name="jammate-update-install",
                daemon=False,
            )
            self._install_thread = thread
        thread.start()
        return True

    def _run_install(self, release: ReleaseManifest, use_patch: bool) -> None:
        def _on_progress(downloaded_bytes: int, total_bytes: int) -> None:
            with self._lock:
                expected_total = total_bytes if total_bytes > 0 else self._snapshot.total_bytes
                self._snapshot = replace(
                    self._snapshot,
                    status=UpdateStatus.DOWNLOADING,
                    downloaded_bytes=downloaded_bytes,
                    total_bytes=expected_total,
                )

        def _on_applying() -> None:
            with self._lock:
                self._snapshot = replace(self._snapshot, status=UpdateStatus.APPLYING)

        try:
            staged_app = self._stage_fn(self._installed, release, _on_progress, _on_applying)
        except Exception as exc:
            logger.warning("Update staging failed: %s", exc)
            with self._lock:
                self._snapshot = UpdateStateSnapshot(
                    status=UpdateStatus.FAILED,
                    current_version=self._installed.version,
                    can_self_update=self._installed.can_self_update,
                    available_release=release,
                    use_fast_patch=use_patch,
                    error_message=str(exc),
                )
            return

        with self._lock:
            self._snapshot = UpdateStateSnapshot(
                status=UpdateStatus.READY_TO_RESTART,
                current_version=self._installed.version,
                can_self_update=self._installed.can_self_update,
                available_release=release,
                use_fast_patch=use_patch,
                downloaded_bytes=self._snapshot.total_bytes,
                total_bytes=self._snapshot.total_bytes,
                staged_app_path=staged_app,
            )

    def trigger_relaunch(self) -> bool:
        """Spawn the atomic bundle swapper when an update is staged and ready."""
        with self._lock:
            if self._relaunched:
                return False
            snap = self._snapshot
            target_app = self._installed.app_bundle_path
            if (
                snap.status != UpdateStatus.READY_TO_RESTART
                or snap.staged_app_path is None
                or target_app is None
            ):
                return False
            self._relaunched = True
        self._relaunch_fn(target_app, snap.staged_app_path)
        return True

    def join(self, timeout_seconds: float = 5.0) -> UpdateStateSnapshot:
        """Join any active background update check/install threads."""
        with self._lock:
            check_t = self._check_thread
            install_t = self._install_thread
        if check_t is not None and check_t.is_alive():
            check_t.join(timeout=timeout_seconds)
        if install_t is not None and install_t.is_alive():
            install_t.join(timeout=timeout_seconds)
        return self.snapshot
