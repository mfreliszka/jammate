"""Tests for `jammate.updater` (versioning, GitHub manifest resolution, fast patch, staging)."""

from __future__ import annotations

import json
import os
import tarfile
import urllib.error
from email.message import Message
from pathlib import Path

import pytest

from jammate.updater import (
    BUILD_INFO_FILENAME,
    FULL_ARCHIVE_NAME,
    MANIFEST_FILENAME,
    PATCH_ARCHIVE_NAME,
    AppUpdateController,
    InstalledBuildInfo,
    ReleaseManifest,
    UpdateStatus,
    build_swap_shell_script,
    compute_file_sha256,
    detect_installed_build,
    ensure_fresh_adhoc_mic_permission,
    fetch_latest_release,
    is_newer_version,
    parse_version_tuple,
    should_use_fast_patch,
    stage_release_update,
)


def _create_fake_app(app_path: Path, *, version: str, lock_sha: str) -> Path:
    contents = app_path / "Contents"
    macos = contents / "MacOS"
    resources = contents / "Resources"
    pkg = resources / "jammate"
    drums = resources / "assets" / "drums"
    macos.mkdir(parents=True, exist_ok=True)
    pkg.mkdir(parents=True, exist_ok=True)
    drums.mkdir(parents=True, exist_ok=True)

    (contents / "Info.plist").write_text(f"<plist>{version}</plist>", encoding="utf-8")
    exe = macos / "JamMate"
    exe.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    exe.chmod(0o755)
    (pkg / "__init__.py").write_text(f'__version__ = "{version}"\n', encoding="utf-8")
    (pkg / "stale_removed_module.py").write_text("# should disappear on patch\n", encoding="utf-8")
    (drums / "kick.wav").write_bytes(b"RIFF")
    (resources / BUILD_INFO_FILENAME).write_text(
        json.dumps(
            {
                "version": version,
                "uv_lock_sha256": lock_sha,
                "standalone": True,
                "github_repo": "mfreliszka/jammate",
            }
        ),
        encoding="utf-8",
    )
    return app_path


def _create_tar_gz(source_dir: Path, archive_path: Path, *, arc_prefix: str = "") -> str:
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "w:gz") as tf:
        for item in sorted(source_dir.rglob("*")):
            rel = item.relative_to(source_dir)
            arcname = f"{arc_prefix}/{rel.as_posix()}" if arc_prefix else rel.as_posix()
            tf.add(item, arcname=arcname, recursive=False)
    return compute_file_sha256(archive_path)


def test_version_parsing_and_comparison() -> None:
    assert parse_version_tuple("v0.2.1") == (0, 2, 1)
    assert parse_version_tuple("0.10.2-rc1") == (0, 10, 2)
    assert is_newer_version("0.2.0", "v0.2.1") is True
    assert is_newer_version("0.2.0", "0.2.0") is False
    assert is_newer_version("0.10.0", "0.2.9") is False
    assert is_newer_version("0.2.0", "0.2.0.1") is True


def test_detect_installed_build_reads_bundle_metadata(tmp_path: Path) -> None:
    app_path = _create_fake_app(
        tmp_path / "Frelixon JamMate.app", version="0.2.0", lock_sha="abc123"
    )
    mod_file = app_path / "Contents" / "Resources" / "jammate" / "updater.py"
    mod_file.write_text("", encoding="utf-8")

    info = detect_installed_build(module_file=mod_file, env={})
    assert info.can_self_update is True
    assert info.standalone is True
    assert info.version == "0.2.0"
    assert info.uv_lock_sha256 == "abc123"
    assert info.app_bundle_path == app_path.resolve()

    dev_info = detect_installed_build(module_file=tmp_path / "repo" / "updater.py", env={})
    assert dev_info.can_self_update is False
    assert dev_info.standalone is False


def test_fetch_latest_release_resolves_github_assets_and_handles_404() -> None:
    def _fake_get(url: str, _headers: dict[str, str], _timeout: float) -> dict[str, object]:
        if url.endswith("/releases/latest"):
            return {
                "tag_name": "v0.2.1",
                "html_url": "https://github.com/mfreliszka/jammate/releases/tag/v0.2.1",
                "body": "Faster bass lock",
                "assets": [
                    {
                        "name": MANIFEST_FILENAME,
                        "browser_download_url": "https://example.test/release-manifest.json",
                    },
                    {
                        "name": PATCH_ARCHIVE_NAME,
                        "browser_download_url": "https://example.test/patch.tar.gz",
                        "size": 2048,
                    },
                    {
                        "name": FULL_ARCHIVE_NAME,
                        "browser_download_url": "https://example.test/full.tar.gz",
                        "size": 409600,
                    },
                ],
            }
        return {
            "version": "0.2.1",
            "tag_name": "v0.2.1",
            "uv_lock_sha256": "deadbeef",
            "patch_sha256": "aa11",
            "full_sha256": "bb22",
        }

    manifest = fetch_latest_release("mfreliszka/jammate", http_get_json=_fake_get)
    assert manifest is not None
    assert manifest.version == "0.2.1"
    assert manifest.patch_url == "https://example.test/patch.tar.gz"
    assert manifest.full_url == "https://example.test/full.tar.gz"
    assert manifest.patch_size_bytes == 2048
    assert manifest.full_size_bytes == 409600
    assert manifest.notes == "Faster bass lock"

    def _raise_404(url: str, _headers: dict[str, str], _timeout: float) -> dict[str, object]:
        raise urllib.error.HTTPError(url, 404, "Not Found", Message(), None)

    assert fetch_latest_release("mfreliszka/jammate", http_get_json=_raise_404) is None


def test_stage_release_update_fast_patch_and_full_fallback(tmp_path: Path) -> None:
    installed_app = _create_fake_app(
        tmp_path / "Applications" / "Frelixon JamMate.app",
        version="0.2.0",
        lock_sha="lock_v1",
    )
    installed = InstalledBuildInfo(
        version="0.2.0",
        uv_lock_sha256="lock_v1",
        standalone=True,
        github_repo="mfreliszka/jammate",
        app_bundle_path=installed_app,
    )

    # 1. Build a patch tarball matching lock_v1 -> removes stale_removed_module.py
    patch_src = tmp_path / "patch_src"
    (patch_src / "Contents" / "MacOS").mkdir(parents=True)
    (patch_src / "Contents" / "Resources" / "jammate").mkdir(parents=True)
    (patch_src / "Contents" / "Resources" / "assets" / "drums").mkdir(parents=True)
    (patch_src / "Contents" / "Info.plist").write_text("<plist>0.2.1</plist>", encoding="utf-8")
    (patch_src / "Contents" / "MacOS" / "JamMate").write_text(
        "#!/bin/sh\n# 0.2.1\n",
        encoding="utf-8",
    )
    (patch_src / "Contents" / "Resources" / "jammate" / "__init__.py").write_text(
        '__version__ = "0.2.1"\n',
        encoding="utf-8",
    )
    (patch_src / "Contents" / "Resources" / "assets" / "drums" / "kick.wav").write_bytes(b"RIFF2")
    (patch_src / "Contents" / "Resources" / BUILD_INFO_FILENAME).write_text(
        json.dumps({"version": "0.2.1", "uv_lock_sha256": "lock_v1", "standalone": True}),
        encoding="utf-8",
    )
    patch_tar = tmp_path / "downloads" / PATCH_ARCHIVE_NAME
    patch_sha = _create_tar_gz(patch_src, patch_tar)

    manifest_patch = ReleaseManifest(
        version="0.2.1",
        tag_name="v0.2.1",
        uv_lock_sha256="lock_v1",
        patch_url=patch_tar.as_uri(),
        patch_sha256=patch_sha,
        patch_size_bytes=patch_tar.stat().st_size,
        full_url=None,
        full_sha256=None,
        full_size_bytes=0,
    )
    assert should_use_fast_patch(installed, manifest_patch) is True

    staged_patch_app = stage_release_update(
        installed,
        manifest_patch,
        staging_root=tmp_path / "staging_patch",
        sign=False,
    )
    patched_exe = staged_patch_app / "Contents" / "MacOS" / "JamMate"
    assert patched_exe.is_file()
    assert os.access(patched_exe, os.X_OK)
    assert "# 0.2.1" in patched_exe.read_text(encoding="utf-8")
    assert not (
        staged_patch_app / "Contents" / "Resources" / "jammate" / "stale_removed_module.py"
    ).exists()
    assert '__version__ = "0.2.1"' in (
        staged_patch_app / "Contents" / "Resources" / "jammate" / "__init__.py"
    ).read_text(encoding="utf-8")

    # 2. Checksum mismatch must fail loudly
    bad_manifest = ReleaseManifest(
        version="0.2.1",
        tag_name="v0.2.1",
        uv_lock_sha256="lock_v1",
        patch_url=patch_tar.as_uri(),
        patch_sha256="0" * 64,
        patch_size_bytes=patch_tar.stat().st_size,
        full_url=None,
        full_sha256=None,
        full_size_bytes=0,
    )
    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        stage_release_update(
            installed,
            bad_manifest,
            staging_root=tmp_path / "staging_bad",
            sign=False,
        )

    # 3. Different uv.lock hash forces full bundle update
    full_src = tmp_path / "full_src"
    _create_fake_app(full_src / "Frelixon JamMate.app", version="0.3.0", lock_sha="lock_v2")
    full_tar = tmp_path / "downloads" / FULL_ARCHIVE_NAME
    full_sha = _create_tar_gz(full_src, full_tar)
    manifest_full = ReleaseManifest(
        version="0.3.0",
        tag_name="v0.3.0",
        uv_lock_sha256="lock_v2",
        patch_url=patch_tar.as_uri(),
        patch_sha256=patch_sha,
        patch_size_bytes=patch_tar.stat().st_size,
        full_url=full_tar.as_uri(),
        full_sha256=full_sha,
        full_size_bytes=full_tar.stat().st_size,
    )
    assert should_use_fast_patch(installed, manifest_full) is False
    staged_full_app = stage_release_update(
        installed,
        manifest_full,
        staging_root=tmp_path / "staging_full",
        sign=False,
    )
    assert "<plist>0.3.0</plist>" in (staged_full_app / "Contents" / "Info.plist").read_text(
        encoding="utf-8"
    )


def test_swap_script_and_update_controller_lifecycle(tmp_path: Path) -> None:
    app_path = _create_fake_app(
        tmp_path / "Frelixon JamMate.app", version="0.2.0", lock_sha="lock_1"
    )
    staged_path = tmp_path / "staged" / "Frelixon JamMate.app"
    _create_fake_app(staged_path, version="0.2.1", lock_sha="lock_1")

    script = build_swap_shell_script(app_path, staged_path, wait_pid=12345)
    assert "WAIT_PID=12345" in script
    assert "Frelixon JamMate.app" in script
    assert "/usr/bin/open" in script
    assert "with administrator privileges" in script

    installed = InstalledBuildInfo(
        version="0.2.0",
        uv_lock_sha256="lock_1",
        standalone=True,
        github_repo="mfreliszka/jammate",
        app_bundle_path=app_path,
    )
    release = ReleaseManifest(
        version="0.2.1",
        tag_name="v0.2.1",
        uv_lock_sha256="lock_1",
        patch_url="https://example.test/patch.tar.gz",
        patch_sha256="abc",
        patch_size_bytes=2048,
        full_url="https://example.test/full.tar.gz",
        full_sha256="def",
        full_size_bytes=4096,
    )
    relaunched_calls: list[tuple[Path, Path]] = []

    controller = AppUpdateController(
        installed_info=installed,
        fetch_fn=lambda _repo: release,
        stage_fn=lambda _inst, _rel, on_prog, on_apply: (
            on_prog(1024, 2048),
            on_apply(),
            staged_path,
        )[-1],
        relaunch_fn=lambda target, staged: relaunched_calls.append((target, staged)),
    )

    controller.start_check()
    snap = controller.join(timeout_seconds=2.0)
    assert snap.status == UpdateStatus.AVAILABLE
    assert snap.use_fast_patch is True
    assert snap.available_release is not None and snap.available_release.version == "0.2.1"

    assert controller.start_install() is True
    snap_done = controller.join(timeout_seconds=2.0)
    assert snap_done.status == UpdateStatus.READY_TO_RESTART
    assert snap_done.staged_app_path == staged_path

    assert controller.trigger_relaunch() is True
    assert controller.trigger_relaunch() is False
    assert relaunched_calls == [(app_path, staged_path)]


def test_ensure_fresh_adhoc_mic_permission_resets_only_on_bundle_change(tmp_path: Path) -> None:
    app_path = _create_fake_app(
        tmp_path / "Applications" / "Frelixon JamMate.app",
        version="0.1.5",
        lock_sha="lock_1",
    )
    installed = InstalledBuildInfo(
        version="0.1.5",
        uv_lock_sha256="lock_1",
        standalone=True,
        github_repo="mfreliszka/jammate",
        app_bundle_path=app_path,
    )
    marker_path = tmp_path / "support" / "adhoc_tcc_marker.json"
    reset_calls: list[str] = []

    # 1. First launch after updating from <= 0.1.4 (no marker yet, ad-hoc signed) -> resets once
    assert (
        ensure_fresh_adhoc_mic_permission(
            installed_info=installed,
            marker_path=marker_path,
            platform_name="darwin",
            is_adhoc_fn=lambda _p: True,
            reset_fn=lambda bid: (reset_calls.append(bid), True)[-1],
        )
        is True
    )
    assert reset_calls == ["com.jammate.app"]
    assert marker_path.is_file()

    # 2. Subsequent launch of the exact same binary -> no redundant TCC reset
    assert (
        ensure_fresh_adhoc_mic_permission(
            installed_info=installed,
            marker_path=marker_path,
            platform_name="darwin",
            is_adhoc_fn=lambda _p: True,
            reset_fn=lambda bid: (reset_calls.append(bid), True)[-1],
        )
        is False
    )
    assert reset_calls == ["com.jammate.app"]

    # 3. In-app patch replaces Contents/MacOS/JamMate -> fingerprint changes -> resets once again
    (app_path / "Contents" / "MacOS" / "JamMate").write_text(
        "#!/bin/sh\necho v0.1.6\nexit 0\n",
        encoding="utf-8",
    )
    updated = InstalledBuildInfo(
        version="0.1.6",
        uv_lock_sha256="lock_1",
        standalone=True,
        github_repo="mfreliszka/jammate",
        app_bundle_path=app_path,
    )
    assert (
        ensure_fresh_adhoc_mic_permission(
            installed_info=updated,
            marker_path=marker_path,
            platform_name="darwin",
            is_adhoc_fn=lambda _p: True,
            reset_fn=lambda bid: (reset_calls.append(bid), True)[-1],
        )
        is True
    )
    assert len(reset_calls) == 2

    # 4. Developer-ID signed builds and non-bundle dev runs never reset TCC
    assert (
        ensure_fresh_adhoc_mic_permission(
            installed_info=updated,
            marker_path=tmp_path / "other_marker.json",
            platform_name="darwin",
            is_adhoc_fn=lambda _p: False,
            reset_fn=lambda bid: (reset_calls.append(bid), True)[-1],
        )
        is False
    )
    dev_info = InstalledBuildInfo(
        version="0.1.6",
        uv_lock_sha256=None,
        standalone=False,
        github_repo="mfreliszka/jammate",
        app_bundle_path=None,
    )
    assert (
        ensure_fresh_adhoc_mic_permission(
            installed_info=dev_info,
            marker_path=tmp_path / "dev_marker.json",
            platform_name="darwin",
            is_adhoc_fn=lambda _p: True,
            reset_fn=lambda bid: (reset_calls.append(bid), True)[-1],
        )
        is False
    )
    assert len(reset_calls) == 2
