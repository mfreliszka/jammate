"""Tests for standalone macOS `.app` packaging and `scripts/build_macos_app.py`."""

from __future__ import annotations

import importlib.util
import io
import json
import plistlib
import subprocess
import sys
import tarfile
import threading
from pathlib import Path
from types import ModuleType

import pytest

from jammate.updater import (
    BUILD_INFO_FILENAME,
    FULL_ARCHIVE_NAME,
    MANIFEST_FILENAME,
    PATCH_ARCHIVE_NAME,
    compute_file_sha256,
)


def _load_build_script() -> ModuleType:
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "build_macos_app.py"
    spec = importlib.util.spec_from_file_location("build_macos_app", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_validate_packaging_config_passes_on_repository() -> None:
    mod = _load_build_script()
    report = mod.validate_packaging_config()

    assert report.ok is True
    assert report.errors == ()
    assert report.bundle_identifier == "com.jammate.app"
    assert report.executable_name == "JamMate"
    assert report.icon_file == "JamMate"
    assert report.icon_present is True
    assert "arm64" in report.architectures
    assert "USB audio interface" in report.microphone_description
    assert "com.apple.security.device.audio-input" in report.entitlements
    assert len(report.drum_assets) == 5
    assert report.native_source_present is True


def test_validate_packaging_config_detects_missing_metadata_and_assets(tmp_path: Path) -> None:
    mod = _load_build_script()
    bad_repo = tmp_path / "bad_repo"
    (bad_repo / "packaging").mkdir(parents=True)
    (bad_repo / "assets" / "drums").mkdir(parents=True)

    # Write an incomplete Info.plist (wrong bundle ID, no mic usage description, no arm64)
    bad_info = {
        "CFBundleIdentifier": "com.wrong.id",
        "CFBundleExecutable": "JamMate",
        "LSArchitecturePriority": ["x86_64"],
        "NSHighResolutionCapable": False,
    }
    (bad_repo / "packaging" / "Info.plist").write_bytes(plistlib.dumps(bad_info))
    (bad_repo / "packaging" / "entitlements.plist").write_bytes(plistlib.dumps({}))

    report = mod.validate_packaging_config(bad_repo)
    assert report.ok is False
    joined_errors = "\n".join(report.errors)
    assert "CFBundleIdentifier" in joined_errors
    assert "CFBundleIconFile" in joined_errors
    assert "arm64" in joined_errors
    assert "NSMicrophoneUsageDescription" in joined_errors
    assert "com.apple.security.device.audio-input" in joined_errors
    assert "Missing or empty drum sample" in joined_errors
    assert "Missing or empty app icon" in joined_errors


def test_build_macos_app_check_and_bundle_assembly(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_build_script()

    assert mod.main(["--check"]) == 0
    check_output = capsys.readouterr().out
    assert "JamMate macOS Packaging Check: OK" in check_output
    assert "com.jammate.app" in check_output

    dist_dir = tmp_path / "dist"
    assert mod.main(["--output-dir", str(dist_dir), "--dev-launcher", "--no-sign"]) == 0
    app_path = dist_dir / "Frelixon JamMate.app"
    assert app_path.is_dir()
    assert mod.verify_built_bundle(app_path) == ()

    info = plistlib.loads((app_path / "Contents" / "Info.plist").read_bytes())
    assert info["CFBundleIdentifier"] == "com.jammate.app"
    assert info["CFBundleName"] == "Frelixon JamMate"
    assert info["CFBundleDisplayName"] == "Frelixon JamMate"
    assert info["CFBundleIconFile"] == "JamMate"
    assert (app_path / "Contents" / "PkgInfo").read_text(encoding="utf-8") == "APPL????"
    assert (app_path / "Contents" / "MacOS" / "JamMate").is_file()
    assert (app_path / "Contents" / "Resources" / "JamMate.icns").is_file()
    assert (app_path / "Contents" / "Resources" / "assets" / "drums" / "kick.wav").is_file()
    assert (app_path / "Contents" / "Resources" / "jammate" / "main.py").is_file()
    assert (app_path / "Contents" / "Resources" / BUILD_INFO_FILENAME).is_file()


def test_standalone_bundle_prunes_pyside6_compiles_macho_and_packages_release(
    tmp_path: Path,
) -> None:
    mod = _load_build_script()

    fake_py = tmp_path / "fake_py"
    (fake_py / "bin").mkdir(parents=True)
    (fake_py / "lib" / "python3.12" / "test").mkdir(parents=True)
    (fake_py / "bin" / "python3.12").write_bytes(b"#!/bin/sh\n")
    (fake_py / "lib" / "libpython3.12.dylib").write_bytes(b"")
    (fake_py / "lib" / "python3.12" / "os.py").write_text("# os\n", encoding="utf-8")
    (fake_py / "lib" / "python3.12" / "test" / "big.py").write_text("# pruned\n", encoding="utf-8")

    fake_sp = tmp_path / "fake_sp"
    pyside = fake_sp / "PySide6"
    (pyside / "Qt" / "lib" / "QtCore.framework" / "Versions" / "A").mkdir(parents=True)
    (pyside / "Qt" / "lib" / "QtCore.framework" / "Versions" / "A" / "QtCore").write_bytes(b"core")
    (pyside / "Qt" / "lib" / "QtCore.framework" / "Versions" / "Current").symlink_to("A")
    (pyside / "Qt" / "lib" / "QtWebEngineCore.framework").mkdir(parents=True)
    (pyside / "Qt" / "plugins" / "platforms").mkdir(parents=True)
    (pyside / "Qt" / "plugins" / "platforms" / "libqcocoa.dylib").write_bytes(b"cocoa")
    (pyside / "Qt" / "plugins" / "sqldrivers").mkdir(parents=True)
    (pyside / "Assistant.app" / "Contents").mkdir(parents=True)
    (pyside / "QtWidgets.abi3.so").write_bytes(b"widgets")
    (pyside / "QtWidgets.pyi").write_text("# stub\n", encoding="utf-8")
    (pyside / "QtWebEngineCore.abi3.so").write_bytes(b"webengine")
    (fake_sp / "pytest").mkdir()
    (fake_sp / "numpy").mkdir()
    (fake_sp / "numpy" / "__init__.py").write_text("", encoding="utf-8")

    dist_dir = tmp_path / "dist"
    app_path = mod.build_app_bundle(
        dist_dir,
        sign=False,
        standalone=True,
        version="0.9.1",
        github_repo="mfreliszka/jammate",
        python_base_dir=fake_py,
        site_packages_dir=fake_sp,
    )
    assert mod.verify_built_bundle(app_path) == ()

    exe_path = app_path / "Contents" / "MacOS" / "JamMate"
    exe_bytes = exe_path.read_bytes()
    assert exe_bytes[:4] == b"\xcf\xfa\xed\xfe"  # 64-bit Mach-O little-endian magic
    assert mod.read_macho_arm64_minos(exe_path) == (14, 0)

    native_dylib = (
        app_path / "Contents" / "Resources" / "jammate" / "native" / "_jammate_native.dylib"
    )
    assert native_dylib.is_file()
    assert mod.read_macho_arm64_minos(native_dylib) == (14, 0)

    sp_out = app_path / "Contents" / "Resources" / "python" / "lib" / "python3.12" / "site-packages"
    assert (sp_out / "numpy" / "__init__.py").is_file()
    assert not (sp_out / "pytest").exists()
    assert (sp_out / "PySide6" / "QtWidgets.abi3.so").is_file()
    assert not (sp_out / "PySide6" / "QtWidgets.pyi").exists()
    assert not (sp_out / "PySide6" / "Assistant.app").exists()
    assert not (sp_out / "PySide6" / "Qt" / "lib" / "QtWebEngineCore.framework").exists()
    assert not (sp_out / "PySide6" / "Qt" / "plugins" / "sqldrivers").exists()
    assert (sp_out / "PySide6" / "Qt" / "plugins" / "platforms" / "libqcocoa.dylib").is_file()
    assert (
        sp_out / "PySide6" / "Qt" / "lib" / "QtCore.framework" / "Versions" / "Current"
    ).is_symlink()

    build_info = json.loads(
        (app_path / "Contents" / "Resources" / BUILD_INFO_FILENAME).read_text(encoding="utf-8")
    )
    assert build_info["version"] == "0.9.1"
    assert build_info["standalone"] is True
    assert build_info["uv_lock_sha256"]

    rel = mod.build_release_artifacts(app_path, dist_dir, version="0.9.1")
    assert rel.patch_archive_path.name == PATCH_ARCHIVE_NAME
    assert rel.full_archive_path.name == FULL_ARCHIVE_NAME
    assert rel.manifest_path.name == MANIFEST_FILENAME
    assert rel.patch_sha256 == compute_file_sha256(rel.patch_archive_path)
    assert rel.full_sha256 == compute_file_sha256(rel.full_archive_path)
    assert rel.patch_archive_path.stat().st_size < rel.full_archive_path.stat().st_size

    with tarfile.open(rel.patch_archive_path, "r:gz") as tf:
        names = tf.getnames()
    assert "Contents/Info.plist" in names
    assert "Contents/MacOS/JamMate" in names
    assert "Contents/Resources/jammate/main.py" in names
    assert not any("PySide6" in n for n in names)


def test_verify_built_bundle_rejects_macos26_macho_minos(tmp_path: Path) -> None:
    mod = _load_build_script()
    dist_dir = tmp_path / "dist"
    assert mod.main(["--output-dir", str(dist_dir), "--dev-launcher", "--no-sign"]) == 0
    app_path = dist_dir / "Frelixon JamMate.app"
    assert mod.verify_built_bundle(app_path) == ()

    dummy_c = tmp_path / "bad_minos.c"
    dummy_c.write_text("int jammate_dummy(void) { return 1; }\n", encoding="utf-8")
    bad_dylib = app_path / "Contents" / "Resources" / "jammate" / "native" / "bad_host_26.dylib"
    subprocess.run(
        [
            "clang",
            "-arch",
            "arm64",
            "-mmacosx-version-min=26.0",
            "-dynamiclib",
            str(dummy_c),
            "-o",
            str(bad_dylib),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert mod.read_macho_arm64_minos(bad_dylib) == (26, 0)
    errors = mod.verify_built_bundle(app_path)
    assert any("26.0" in err for err in errors)


def test_retarget_host_specific_wheels_replaces_macos26_wheel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_build_script()
    sp_dst = tmp_path / "site-packages"
    dist_info = sp_dst / "mlx-0.31.2.dist-info"
    lib_dir = sp_dst / "mlx" / "lib"
    dist_info.mkdir(parents=True)
    lib_dir.mkdir(parents=True)

    (dist_info / "WHEEL").write_text(
        "Wheel-Version: 1.0\nTag: cp312-cp312-macosx_26_0_arm64\n",
        encoding="utf-8",
    )
    (dist_info / "METADATA").write_text("Name: mlx\nVersion: 0.31.2\n", encoding="utf-8")
    (dist_info / "RECORD").write_text("mlx/lib/libmlx.dylib,,\n", encoding="utf-8")
    (lib_dir / "libmlx.dylib").write_bytes(b"old_26_0")

    calls: list[tuple[list[str], dict[str, str]]] = []

    def _fake_run(
        cmd: list[str],
        *,
        check: bool = False,
        capture_output: bool = False,
        text: bool = False,
        env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        assert check is True
        assert capture_output is True
        assert text is True
        calls.append((cmd, dict(env or {})))
        assert not (lib_dir / "libmlx.dylib").exists()
        assert not dist_info.exists()
        dist_info.mkdir(parents=True, exist_ok=True)
        (dist_info / "WHEEL").write_text(
            "Wheel-Version: 1.0\nTag: cp312-cp312-macosx_14_0_arm64\n",
            encoding="utf-8",
        )
        (lib_dir / "libmlx.dylib").write_bytes(b"portable_14_0")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(mod.shutil, "which", lambda name: "/usr/local/bin/uv")
    monkeypatch.setattr(mod.subprocess, "run", _fake_run)

    retargeted = mod._retarget_host_specific_wheels(sp_dst)
    assert retargeted == ("mlx==0.31.2",)
    assert len(calls) == 1
    cmd, env = calls[0]
    assert "--target" in cmd and str(sp_dst) in cmd
    assert "--python-platform" in cmd and "aarch64-apple-darwin" in cmd
    assert "mlx==0.31.2" in cmd
    assert env["MACOSX_DEPLOYMENT_TARGET"] == "14.0"
    assert (lib_dir / "libmlx.dylib").read_bytes() == b"portable_14_0"


def test_compute_uv_lock_sha256_ignores_jammate_version_only(tmp_path: Path) -> None:
    mod = _load_build_script()
    lock_v1 = tmp_path / "r1"
    lock_v2 = tmp_path / "r2"
    lock_dep = tmp_path / "r3"
    for d in (lock_v1, lock_v2, lock_dep):
        d.mkdir()

    (lock_v1 / "uv.lock").write_text(
        '[[package]]\nname = "jammate"\nversion = "0.1.0"\n'
        '[[package]]\nname = "mlx"\nversion = "0.31.2"\n',
        encoding="utf-8",
    )
    (lock_v2 / "uv.lock").write_text(
        '[[package]]\nname = "jammate"\nversion = "0.1.1"\n'
        '[[package]]\nname = "mlx"\nversion = "0.31.2"\n',
        encoding="utf-8",
    )
    (lock_dep / "uv.lock").write_text(
        '[[package]]\nname = "jammate"\nversion = "0.1.1"\n'
        '[[package]]\nname = "mlx"\nversion = "0.32.0"\n',
        encoding="utf-8",
    )

    assert mod.compute_uv_lock_sha256(lock_v1) == mod.compute_uv_lock_sha256(lock_v2)
    assert mod.compute_uv_lock_sha256(lock_v1) != mod.compute_uv_lock_sha256(lock_dep)


def test_terminal_progress_non_tty_and_simulated_tty_clean_shutdown(tmp_path: Path) -> None:
    mod = _load_build_script()

    non_tty_buf = io.StringIO()
    prog_plain = mod.TerminalProgress(non_tty_buf, force_tty=False)
    prog_plain.banner("Test Build")
    with prog_plain.step(1, 2, "Pierwszy krok"):
        pass
    out_plain = non_tty_buf.getvalue()
    assert "Test Build" in out_plain
    assert "[1/2] Pierwszy krok ..." in out_plain
    assert "[1/2] ✓ Pierwszy krok" in out_plain

    tty_buf = io.StringIO()
    watch_file = tmp_path / "payload.bin"
    watch_file.write_bytes(b"x" * (2 * 1024 * 1024))
    prog_tty = mod.TerminalProgress(tty_buf, force_tty=True, tick_seconds=0.05)
    with prog_tty.step(1, 2, "Klonowanie", watch_path=watch_file, expected_bytes=4 * 1024 * 1024):
        pass
    with pytest.raises(RuntimeError, match="boom"), prog_tty.step(2, 2, "Awaria"):
        raise RuntimeError("boom")

    out_tty = tty_buf.getvalue()
    assert "[1/2] ✓ Klonowanie" in out_tty
    assert "[2/2] ✗ Awaria (przerwano po" in out_tty
    assert [t for t in threading.enumerate() if t.name == "jammate-build-progress"] == []
