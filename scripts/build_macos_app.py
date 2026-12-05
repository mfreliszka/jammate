"""Build and validate the standalone Apple Silicon `JamMate.app` macOS bundle.

Usage examples:
    uv run python scripts/build_macos_app.py --check
    uv run python scripts/build_macos_app.py --output-dir dist
"""

from __future__ import annotations

import argparse
import contextlib
import fnmatch
import hashlib
import json
import os
import plistlib
import re
import shutil
import stat
import struct
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
import threading
import time
import tomllib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from jammate import APP_BUNDLE_NAME, APP_DISPLAY_NAME
from jammate.ai.model_manager import resolve_magenta_root
from jammate.drums.sampler import KIT_FILENAMES
from jammate.native.kernels import compile_native_extension
from jammate.updater import (
    BUILD_INFO_FILENAME,
    DEFAULT_GITHUB_REPO,
    FULL_ARCHIVE_NAME,
    MANIFEST_FILENAME,
    PATCH_ARCHIVE_NAME,
    ReleaseManifest,
    compute_file_sha256,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_BUNDLE_ID = "com.jammate.app"
EXPECTED_EXECUTABLE = "JamMate"
EXPECTED_ICON_NAME = "JamMate"
MACOS_MIN_DEPLOYMENT_TARGET = "14.0"
MAX_NATIVE_MINOS: tuple[int, int] = (14, 0)
MAX_BUNDLED_DEPENDENCY_MINOS: tuple[int, int] = (15, 7)

ICONSET_SIZES: tuple[tuple[str, int], ...] = (
    ("icon_16x16.png", 16),
    ("icon_16x16@2x.png", 32),
    ("icon_32x32.png", 32),
    ("icon_32x32@2x.png", 64),
    ("icon_128x128.png", 128),
    ("icon_128x128@2x.png", 256),
    ("icon_256x256.png", 256),
    ("icon_256x256@2x.png", 512),
    ("icon_512x512.png", 512),
    ("icon_512x512@2x.png", 1024),
)


@dataclass(frozen=True, slots=True)
class PackagingCheckReport:
    """Validation report for `packaging/Info.plist`, `entitlements.plist`, and bundled assets."""

    ok: bool
    bundle_identifier: str
    executable_name: str
    icon_file: str
    architectures: tuple[str, ...]
    microphone_description: str
    entitlements: tuple[str, ...]
    drum_assets: tuple[str, ...]
    icon_present: bool
    native_source_present: bool
    errors: tuple[str, ...]


def generate_guitar_icon_png(png_path: Path, *, size: int = 1024) -> Path:
    """Render the 1024x1024 electric-guitar application icon to `png_path`."""
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import (
        QBrush,
        QColor,
        QGuiApplication,
        QImage,
        QLinearGradient,
        QPainter,
        QPainterPath,
        QPen,
        QRadialGradient,
    )

    _app = QGuiApplication.instance() or QGuiApplication([])
    img = QImage(size, size, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(Qt.GlobalColor.transparent)

    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    scale = size / 1024.0
    p.scale(scale, scale)

    # 1. macOS squircle background with deep studio midnight gradient
    pad = 64.0
    rect = QRectF(pad, pad, 1024.0 - 2.0 * pad, 1024.0 - 2.0 * pad)
    bg_path = QPainterPath()
    bg_path.addRoundedRect(rect, 200.0, 200.0)

    bg_grad = QLinearGradient(pad, pad, 1024.0 - pad, 1024.0 - pad)
    bg_grad.setColorAt(0.0, QColor(18, 22, 38))
    bg_grad.setColorAt(0.5, QColor(28, 18, 48))
    bg_grad.setColorAt(1.0, QColor(12, 14, 24))
    p.fillPath(bg_path, QBrush(bg_grad))

    glow = QRadialGradient(QPointF(1024.0 * 0.48, 1024.0 * 0.56), 1024.0 * 0.42)
    glow.setColorAt(0.0, QColor(255, 95, 31, 95))
    glow.setColorAt(0.5, QColor(220, 38, 127, 45))
    glow.setColorAt(1.0, QColor(0, 0, 0, 0))
    p.fillPath(bg_path, QBrush(glow))

    p.setPen(QPen(QColor(255, 160, 90, 90), 6.0))
    p.drawPath(bg_path)

    # 2. Electric guitar diagonally across the squircle
    p.save()
    p.setClipPath(bg_path)
    p.translate(512.0, 532.0)
    p.rotate(42.0)

    for r_idx, radius in enumerate((250.0, 305.0, 360.0)):
        alpha = 120 - r_idx * 32
        arc_pen = QPen(QColor(56, 189, 248, alpha), 7.0 - r_idx * 1.2)
        arc_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(arc_pen)
        arc_rect = QRectF(-radius, -radius + 95.0, radius * 2.0, radius * 2.0)
        p.drawArc(arc_rect, -35 * 16, 70 * 16)
        p.drawArc(arc_rect, 145 * 16, 70 * 16)

    body = QPainterPath()
    body.moveTo(0.0, 290.0)
    body.cubicTo(115.0, 290.0, 195.0, 235.0, 190.0, 130.0)
    body.cubicTo(186.0, 70.0, 132.0, 42.0, 135.0, -5.0)
    body.cubicTo(138.0, -55.0, 172.0, -95.0, 152.0, -135.0)
    body.cubicTo(136.0, -160.0, 98.0, -135.0, 88.0, -85.0)
    body.cubicTo(78.0, -45.0, 52.0, -48.0, 38.0, -68.0)
    body.lineTo(-38.0, -68.0)
    body.cubicTo(-52.0, -48.0, -82.0, -45.0, -94.0, -100.0)
    body.cubicTo(-106.0, -158.0, -148.0, -185.0, -166.0, -152.0)
    body.cubicTo(-184.0, -115.0, -142.0, -55.0, -138.0, -2.0)
    body.cubicTo(-134.0, 45.0, -190.0, 72.0, -195.0, 132.0)
    body.cubicTo(-200.0, 235.0, -115.0, 290.0, 0.0, 290.0)
    body.closeSubpath()

    body_grad = QLinearGradient(-180.0, -150.0, 180.0, 290.0)
    body_grad.setColorAt(0.0, QColor(255, 120, 40))
    body_grad.setColorAt(0.45, QColor(235, 55, 35))
    body_grad.setColorAt(1.0, QColor(145, 18, 48))
    p.setPen(QPen(QColor(255, 205, 150, 220), 6.0))
    p.setBrush(QBrush(body_grad))
    p.drawPath(body)

    pg = QPainterPath()
    pg.moveTo(-36.0, -55.0)
    pg.lineTo(36.0, -55.0)
    pg.cubicTo(85.0, -35.0, 118.0, 35.0, 108.0, 125.0)
    pg.cubicTo(95.0, 175.0, 42.0, 195.0, -25.0, 175.0)
    pg.cubicTo(-75.0, 155.0, -88.0, 65.0, -65.0, -15.0)
    pg.closeSubpath()
    p.setPen(QPen(QColor(255, 255, 255, 90), 3.0))
    p.setBrush(QBrush(QColor(20, 22, 34, 215)))
    p.drawPath(pg)

    neck_rect = QRectF(-28.0, -355.0, 56.0, 300.0)
    neck_grad = QLinearGradient(-28.0, 0.0, 28.0, 0.0)
    neck_grad.setColorAt(0.0, QColor(42, 32, 28))
    neck_grad.setColorAt(0.5, QColor(68, 52, 44))
    neck_grad.setColorAt(1.0, QColor(36, 26, 22))
    p.setPen(QPen(QColor(210, 180, 145, 180), 3.0))
    p.setBrush(QBrush(neck_grad))
    p.drawRoundedRect(neck_rect, 6.0, 6.0)

    p.setPen(QPen(QColor(210, 220, 235, 150), 2.2))
    for i in range(1, 13):
        y = -355.0 + i * 23.0
        p.drawLine(QPointF(-26.0, y), QPointF(26.0, y))
        if i in (3, 5, 7, 9):
            p.setBrush(QBrush(QColor(245, 245, 255, 190)))
            p.drawEllipse(QPointF(0.0, y - 11.5), 4.0, 4.0)

    head = QPainterPath()
    head.moveTo(-28.0, -355.0)
    head.lineTo(-42.0, -475.0)
    head.cubicTo(-44.0, -502.0, -18.0, -515.0, 5.0, -500.0)
    head.cubicTo(24.0, -486.0, 32.0, -430.0, 28.0, -355.0)
    head.closeSubpath()
    head_grad = QLinearGradient(-40.0, -510.0, 30.0, -355.0)
    head_grad.setColorAt(0.0, QColor(255, 115, 40))
    head_grad.setColorAt(1.0, QColor(195, 38, 42))
    p.setPen(QPen(QColor(255, 205, 150, 210), 4.0))
    p.setBrush(QBrush(head_grad))
    p.drawPath(head)

    p.setPen(QPen(QColor(225, 232, 240), 3.0))
    p.setBrush(QBrush(QColor(225, 232, 240)))
    for i in range(6):
        py = -372.0 - i * 18.5
        px = -32.0 - i * 1.8
        p.drawLine(QPointF(px, py), QPointF(px - 14.0, py))
        p.drawEllipse(QPointF(px - 17.0, py), 4.5, 4.5)

    p.setPen(QPen(QColor(180, 195, 215, 200), 2.5))
    p.setBrush(QBrush(QColor(35, 40, 52)))
    for py in (-25.0, 35.0, 95.0):
        p.drawRoundedRect(QRectF(-44.0, py - 12.0, 88.0, 24.0), 8.0, 8.0)
        p.setBrush(QBrush(QColor(215, 225, 240)))
        for pole in range(6):
            p.drawEllipse(QPointF(-30.0 + pole * 12.0, py), 3.0, 3.0)
        p.setBrush(QBrush(QColor(35, 40, 52)))

    p.setPen(QPen(QColor(220, 230, 245), 3.0))
    p.setBrush(QBrush(QColor(150, 165, 185)))
    p.drawRoundedRect(QRectF(-48.0, 148.0, 96.0, 28.0), 6.0, 6.0)

    p.setBrush(QBrush(QColor(240, 190, 90)))
    p.setPen(QPen(QColor(40, 30, 20), 2.0))
    p.drawEllipse(QPointF(76.0, 138.0), 11.0, 11.0)
    p.drawEllipse(QPointF(92.0, 175.0), 11.0, 11.0)

    p.setPen(QPen(QColor(245, 250, 255, 210), 1.8))
    for s in range(6):
        p.drawLine(QPointF(-30.0 + s * 12.0, 155.0), QPointF(-20.0 + s * 8.0, -355.0))

    p.restore()
    p.end()

    png_path.parent.mkdir(parents=True, exist_ok=True)
    if not img.save(str(png_path)):
        raise RuntimeError(f"Failed to write icon PNG: {png_path}")
    return png_path


def build_icns_from_png(png_path: Path, icns_path: Path) -> Path:
    """Convert a 1024x1024 PNG into a macOS `.icns` bundle using `iconutil` (or Qt rescaling)."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QGuiApplication, QImage

    _app = QGuiApplication.instance() or QGuiApplication([])
    base_img = QImage(str(png_path))
    if base_img.isNull():
        raise RuntimeError(f"Could not load source PNG for .icns: {png_path}")

    icns_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="jammate_iconset_") as tmp_dir:
        iconset_dir = Path(tmp_dir) / "JamMate.iconset"
        iconset_dir.mkdir(parents=True, exist_ok=True)
        for filename, px in ICONSET_SIZES:
            scaled = base_img.scaled(
                px,
                px,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            scaled.save(str(iconset_dir / filename))

        if shutil.which("iconutil") is not None:
            subprocess.run(
                ["iconutil", "-c", "icns", str(iconset_dir), "-o", str(icns_path)],
                check=True,
                capture_output=True,
                text=True,
            )
        else:
            shutil.copy2(png_path, icns_path)
    return icns_path


def ensure_app_icon_assets(repo_root: Path = REPO_ROOT) -> tuple[Path, Path]:
    """Ensure `assets/icon/jammate_icon.png` and `packaging/JamMate.icns` exist."""
    png_path = repo_root / "assets" / "icon" / "jammate_icon.png"
    icns_path = repo_root / "packaging" / "JamMate.icns"
    if not png_path.is_file() or png_path.stat().st_size == 0:
        generate_guitar_icon_png(png_path)
    if not icns_path.is_file() or icns_path.stat().st_size == 0:
        build_icns_from_png(png_path, icns_path)
    return png_path, icns_path


def validate_packaging_config(repo_root: Path = REPO_ROOT) -> PackagingCheckReport:
    """Verify `packaging/Info.plist`, `packaging/entitlements.plist`, icon, drum WAVs, and C++."""
    if repo_root == REPO_ROOT:
        ensure_app_icon_assets(repo_root)
    errors: list[str] = []
    info_plist_path = repo_root / "packaging" / "Info.plist"
    entitlements_path = repo_root / "packaging" / "entitlements.plist"
    icns_path = repo_root / "packaging" / "JamMate.icns"
    drums_dir = repo_root / "assets" / "drums"
    cpp_path = repo_root / "src" / "jammate" / "native" / "_jammate_native.cpp"

    bundle_id = ""
    executable = ""
    icon_file = ""
    archs: tuple[str, ...] = ()
    mic_desc = ""
    entitlement_keys: tuple[str, ...] = ()
    drum_files: list[str] = []

    if not info_plist_path.is_file():
        errors.append(f"Missing Info.plist: {info_plist_path}")
    else:
        try:
            info = plistlib.loads(info_plist_path.read_bytes())
        except Exception as exc:
            errors.append(f"Invalid Info.plist XML ({exc})")
            info = {}
        if isinstance(info, dict):
            bundle_id = str(info.get("CFBundleIdentifier", ""))
            executable = str(info.get("CFBundleExecutable", ""))
            icon_file = str(info.get("CFBundleIconFile", ""))
            raw_archs = info.get("LSArchitecturePriority", [])
            if isinstance(raw_archs, list):
                archs = tuple(str(a) for a in raw_archs)
            mic_desc = str(info.get("NSMicrophoneUsageDescription", "")).strip()
            if bundle_id != EXPECTED_BUNDLE_ID:
                errors.append(
                    f"CFBundleIdentifier must be {EXPECTED_BUNDLE_ID!r}, got {bundle_id!r}"
                )
            if executable != EXPECTED_EXECUTABLE:
                errors.append(
                    f"CFBundleExecutable must be {EXPECTED_EXECUTABLE!r}, got {executable!r}"
                )
            if icon_file not in (EXPECTED_ICON_NAME, f"{EXPECTED_ICON_NAME}.icns"):
                errors.append(f"CFBundleIconFile must be {EXPECTED_ICON_NAME!r}, got {icon_file!r}")
            if "arm64" not in archs:
                errors.append(f"LSArchitecturePriority must include 'arm64', got {archs!r}")
            if not mic_desc:
                errors.append("NSMicrophoneUsageDescription must be non-empty")
            if info.get("NSHighResolutionCapable") is not True:
                errors.append("NSHighResolutionCapable must be True")

    if not entitlements_path.is_file():
        errors.append(f"Missing entitlements.plist: {entitlements_path}")
    else:
        try:
            ent = plistlib.loads(entitlements_path.read_bytes())
        except Exception as exc:
            errors.append(f"Invalid entitlements.plist XML ({exc})")
            ent = {}
        if isinstance(ent, dict):
            entitlement_keys = tuple(sorted(k for k, v in ent.items() if v is True))
            if ent.get("com.apple.security.device.audio-input") is not True:
                errors.append(
                    "entitlements.plist must enable 'com.apple.security.device.audio-input'"
                )

    for filename in KIT_FILENAMES.values():
        wav_path = drums_dir / filename
        if wav_path.is_file() and wav_path.stat().st_size > 0:
            drum_files.append(filename)
        else:
            errors.append(f"Missing or empty drum sample: {wav_path}")

    icon_present = icns_path.is_file() and icns_path.stat().st_size > 0
    if not icon_present:
        errors.append(f"Missing or empty app icon: {icns_path}")

    native_present = cpp_path.is_file()
    if not native_present:
        errors.append(f"Missing native C++ source: {cpp_path}")

    return PackagingCheckReport(
        ok=len(errors) == 0,
        bundle_identifier=bundle_id,
        executable_name=executable,
        icon_file=icon_file,
        architectures=archs,
        microphone_description=mic_desc,
        entitlements=entitlement_keys,
        drum_assets=tuple(drum_files),
        icon_present=icon_present,
        native_source_present=native_present,
        errors=tuple(errors),
    )


def format_packaging_report(report: PackagingCheckReport) -> str:
    """Render a human-readable summary of `PackagingCheckReport`."""
    status = "OK" if report.ok else "FAILED"
    lines = [
        f"JamMate macOS Packaging Check: {status}",
        f"  Bundle ID:      {report.bundle_identifier}",
        f"  Executable:     {report.executable_name}",
        f"  App icon:       {report.icon_file} ({'present' if report.icon_present else 'missing'})",
        f"  Architectures:  {', '.join(report.architectures) or '--'}",
        f"  Mic permission: {report.microphone_description}",
        f"  Entitlements:   {', '.join(report.entitlements) or '--'}",
        (
            f"  Drum assets:    {len(report.drum_assets)}/{len(KIT_FILENAMES)} "
            f"({', '.join(report.drum_assets)})"
        ),
        f"  Native C++ src: {'present' if report.native_source_present else 'missing'}",
    ]
    if report.errors:
        lines.append("  Errors:")
        for err in report.errors:
            lines.append(f"    - {err}")
    return "\n".join(lines)


def _launcher_script(python_executable: str) -> str:
    return f"""#!/bin/bash
set -euo pipefail
CONTENTS_DIR="$(cd "$(dirname "$0")/.." && pwd)"
APP_DIR="$(cd "$CONTENTS_DIR/.." && pwd)"
RESOURCES_DIR="$CONTENTS_DIR/Resources"
export JAMMATE_APP_BUNDLE="$APP_DIR"
export JAMMATE_RESOURCES_DIR="$RESOURCES_DIR"
export PYTHONPATH="$RESOURCES_DIR${{PYTHONPATH:+:$PYTHONPATH}}"
if [ -z "${{MAGENTA_HOME:-}}" ]; then
    if [ -d "$HOME/Documents/Magenta/magenta-rt-v2" ]; then
        export MAGENTA_HOME="$HOME/Documents/Magenta"
    elif [ -d "$RESOURCES_DIR/magenta-rt-v2" ]; then
        export MAGENTA_HOME="$RESOURCES_DIR"
    fi
fi
exec "{python_executable}" -m jammate.main "$@"
"""


MACOS_LAUNCHER_CPP_SOURCE = r"""
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <iostream>
#include <mach-o/dyld.h>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

using PyBytesMainFn = int (*)(int, char**);

bool dir_exists(const fs::path& p) {
    std::error_code ec;
    return fs::is_directory(p, ec);
}

void set_env_if_unset(const char* key, const std::string& value) {
    const char* existing = std::getenv(key);
    if (existing == nullptr || existing[0] == '\0') {
        setenv(key, value.c_str(), 1);
    }
}

}  // namespace

int main(int argc, char** argv) {
    uint32_t buf_size = 0;
    _NSGetExecutablePath(nullptr, &buf_size);
    std::vector<char> raw_buf(buf_size + 1, '\0');
    if (_NSGetExecutablePath(raw_buf.data(), &buf_size) != 0) {
        std::cerr << "JamMate launcher error: _NSGetExecutablePath failed\n";
        return 1;
    }

    std::error_code ec;
    fs::path exe_path = fs::canonical(raw_buf.data(), ec);
    if (ec) {
        exe_path = fs::path(raw_buf.data());
    }

    fs::path contents_dir = exe_path.parent_path().parent_path();
    fs::path app_dir = contents_dir.parent_path();
    fs::path resources_dir = contents_dir / "Resources";
    fs::path python_home = resources_dir / "python";
    fs::path site_packages = python_home / "lib" / "python3.12" / "site-packages";
    fs::path qt_plugins = site_packages / "PySide6" / "Qt" / "plugins";
    fs::path libpython = python_home / "lib" / "libpython3.12.dylib";

    setenv("JAMMATE_APP_BUNDLE", app_dir.c_str(), 1);
    setenv("JAMMATE_RESOURCES_DIR", resources_dir.c_str(), 1);
    setenv("PYTHONNOUSERSITE", "1", 1);
    setenv("PYTHONDONTWRITEBYTECODE", "1", 1);
    setenv("PYTHONHOME", python_home.c_str(), 1);
    setenv("PYTHONPATH", (resources_dir.string() + ":" + site_packages.string()).c_str(), 1);
    if (dir_exists(qt_plugins)) {
        setenv("QT_PLUGIN_PATH", qt_plugins.c_str(), 1);
    }

    const char* home_env = std::getenv("HOME");
    if (home_env != nullptr && home_env[0] != '\0') {
        fs::path user_magenta = fs::path(home_env) / "Documents" / "Magenta";
        if (dir_exists(user_magenta / "magenta-rt-v2")) {
            set_env_if_unset("MAGENTA_HOME", user_magenta.string());
        }
    }
    if (dir_exists(resources_dir / "magenta-rt-v2")) {
        set_env_if_unset("MAGENTA_HOME", resources_dir.string());
    }

    void* handle = dlopen(libpython.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (handle == nullptr) {
        std::cerr << "JamMate launcher error: dlopen(" << libpython << ") failed: "
                  << (dlerror() ? dlerror() : "unknown") << "\n";
        return 1;
    }

    auto py_bytes_main = reinterpret_cast<PyBytesMainFn>(dlsym(handle, "Py_BytesMain"));
    if (py_bytes_main == nullptr) {
        std::cerr << "JamMate launcher error: Py_BytesMain symbol not found\n";
        return 1;
    }

    std::string prog_name = exe_path.string();
    std::string dash_m = "-m";
    std::string module_name = "jammate.main";
    std::vector<char*> py_argv;
    py_argv.push_back(prog_name.data());
    py_argv.push_back(dash_m.data());
    py_argv.push_back(module_name.data());
    for (int i = 1; i < argc; ++i) {
        if (std::strncmp(argv[i], "-psn_", 5) == 0) {
            continue;
        }
        py_argv.push_back(argv[i]);
    }
    py_argv.push_back(nullptr);

    return py_bytes_main(static_cast<int>(py_argv.size() - 1), py_argv.data());
}
"""

_DEV_PACKAGE_PATTERNS: tuple[str, ...] = (
    "pytest",
    "pytest-*",
    "_pytest",
    "pyright",
    "pyright-*",
    "ruff",
    "ruff-*",
    "pluggy",
    "pluggy-*",
    "iniconfig",
    "iniconfig-*",
    "jammate",
    "jammate-*",
    "*.egg-info",
    "__pycache__",
    "*.pyc",
    "*.pyo",
)

_STDLIB_PRUNE_NAMES: frozenset[str] = frozenset(
    {
        "__pycache__",
        "test",
        "tests",
        "idlelib",
        "tkinter",
        "turtledemo",
        "ensurepip",
    }
)

_PYSIDE6_REMOVE_EXACT: tuple[str, ...] = (
    "Assistant.app",
    "Designer.app",
    "Linguist.app",
    "doc",
    "include",
    "glue",
    "typesystems",
    "scripts",
    "qmlls",
    "qmlformat",
    "qmllint",
    "lupdate",
    "lrelease",
    "balsam",
    "balsamui",
    "qsb",
    "svgtoqml",
)

_PYSIDE6_REMOVE_MODULE_PREFIXES: tuple[str, ...] = (
    "QtWebEngine",
    "Qt3D",
    "QtQuick",
    "QtQml",
    "QtPdf",
    "QtDesigner",
    "QtCharts",
    "QtDataVisualization",
    "QtGraphs",
    "QtLocation",
    "QtMultimedia",
    "QtSensors",
    "QtTextToSpeech",
    "QtBluetooth",
    "QtNfc",
    "QtPositioning",
    "QtRemoteObjects",
    "QtScxml",
    "QtSerialBus",
    "QtSerialPort",
    "QtSpatialAudio",
    "QtStateMachine",
    "QtVirtualKeyboard",
    "QtWebChannel",
    "QtWebSockets",
    "QtWebView",
    "QtHttpServer",
    "QtSql",
    "QtHelp",
    "QtShaderTools",
    "QtTest",
    "QtUiTools",
    "QtCanvasPainter",
    "QtLabsStyleKit",
    "QtNetworkAuth",
)

_PYSIDE6_REMOVE_QT_PLUGINS: tuple[str, ...] = (
    "sqldrivers",
    "webview",
    "qmltooling",
    "designer",
    "canbus",
    "geoservices",
    "multimedia",
    "position",
    "renderers",
    "renderplugins",
    "sceneparsers",
    "scxmldatamodel",
    "sensors",
    "texttospeech",
    "assetimporters",
    "geometryloaders",
    "3dinputdevices",
    "virtualkeyboard",
)


def read_project_version(repo_root: Path = REPO_ROOT) -> str:
    """Read package version from `pyproject.toml`, defaulting to `0.2.0`."""
    pyproject_path = repo_root / "pyproject.toml"
    if not pyproject_path.is_file():
        return "0.2.0"
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    project = data.get("project")
    if isinstance(project, dict) and isinstance(project.get("version"), str):
        return project["version"].strip().lstrip("vV")
    return "0.2.0"


def compute_uv_lock_sha256(repo_root: Path = REPO_ROOT) -> str | None:
    """Return SHA-256 of third-party lock state in `uv.lock` (ignoring jammate's own version)."""
    lock_path = repo_root / "uv.lock"
    if not lock_path.is_file():
        return None
    text = lock_path.read_text(encoding="utf-8")
    normalized = re.sub(
        r'(name = "jammate"\r?\nversion = )"[^"]+"',
        r'\1"0.0.0"',
        text,
        count=1,
    )
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def compile_macos_launcher(output_path: Path) -> Path:
    """Compile the native `arm64` Mach-O launcher binary targeting macOS 14.0+."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="jammate_launcher_") as tmp_dir:
        src_path = Path(tmp_dir) / "jammate_launcher.cpp"
        src_path.write_text(MACOS_LAUNCHER_CPP_SOURCE, encoding="utf-8")
        env = {**os.environ, "MACOSX_DEPLOYMENT_TARGET": MACOS_MIN_DEPLOYMENT_TARGET}
        subprocess.run(
            [
                "clang++",
                "-std=c++20",
                "-O2",
                "-arch",
                "arm64",
                f"-mmacosx-version-min={MACOS_MIN_DEPLOYMENT_TARGET}",
                str(src_path),
                "-o",
                str(output_path),
            ],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
    mode = output_path.stat().st_mode
    output_path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return output_path


_MH_MAGIC_64 = 0xFEEDFACF
_FAT_MAGIC = 0xCAFEBABE
_CPU_TYPE_ARM64 = 0x0100000C
_LC_VERSION_MIN_MACOSX = 0x24
_LC_BUILD_VERSION = 0x32


def _read_arm64_slice_offset(fh: object, file_size: int) -> int | None:
    """Locate the little-endian `arm64` Mach-O slice offset, or `None` if not arm64 Mach-O."""
    fh.seek(0)  # type: ignore[attr-defined]
    head = fh.read(8)  # type: ignore[attr-defined]
    if len(head) < 8:
        return None
    be_magic, count_or_cpu = struct.unpack(">II", head)
    if be_magic == _FAT_MAGIC:
        nfat = count_or_cpu
        for _idx in range(min(nfat, 16)):
            entry = fh.read(20)  # type: ignore[attr-defined]
            if len(entry) < 20:
                return None
            cputype, _cpusubtype, offset, size, _align = struct.unpack(">IIIII", entry)
            if cputype == _CPU_TYPE_ARM64 and offset + size <= file_size:
                return int(offset)
        return None
    le_magic, le_cputype = struct.unpack("<II", head)
    if le_magic == _MH_MAGIC_64 and le_cputype == _CPU_TYPE_ARM64:
        return 0
    return None


def read_macho_arm64_minos(path: Path) -> tuple[int, int] | None:
    """Return `(major, minor)` macOS deployment target of an `arm64` Mach-O binary, or `None`."""
    try:
        file_size = path.stat().st_size
        if file_size < 32:
            return None
        with path.open("rb") as fh:
            slice_offset = _read_arm64_slice_offset(fh, file_size)
            if slice_offset is None or slice_offset + 32 > file_size:
                return None
            fh.seek(slice_offset)
            mach_header = fh.read(32)
            if len(mach_header) < 32:
                return None
            magic, cputype, _sub, _ft, ncmds, _scmds, _flg, _res = struct.unpack(
                "<IIIIIIII", mach_header
            )
            if magic != _MH_MAGIC_64 or cputype != _CPU_TYPE_ARM64:
                return None
            pos = slice_offset + 32
            for _ in range(min(ncmds, 512)):
                if pos + 8 > file_size:
                    break
                fh.seek(pos)
                cmd_hdr = fh.read(8)
                if len(cmd_hdr) < 8:
                    break
                cmd, cmdsize = struct.unpack("<II", cmd_hdr)
                if cmdsize < 8:
                    break
                if cmd == _LC_BUILD_VERSION and cmdsize >= 24 and pos + 24 <= file_size:
                    _, minos, _sdk, _ntools = struct.unpack("<IIII", fh.read(16))
                    return ((minos >> 16) & 0xFFFF, (minos >> 8) & 0xFF)
                if cmd == _LC_VERSION_MIN_MACOSX and cmdsize >= 16 and pos + 16 <= file_size:
                    ver, _sdk = struct.unpack("<II", fh.read(8))
                    return ((ver >> 16) & 0xFFFF, (ver >> 8) & 0xFF)
                pos += cmdsize
    except OSError:
        return None
    return None


def _remove_path(path: Path) -> None:
    if not path.exists() and not path.is_symlink():
        return
    if path.is_symlink() or path.is_file():
        path.unlink()
    else:
        shutil.rmtree(path)


def prune_pyside6_bloat(pyside6_dir: Path) -> None:
    """Remove unused QtWebEngine/Quick/3D/Designer/SQL bloat from bundled `PySide6`."""
    if not pyside6_dir.is_dir():
        return

    for name in _PYSIDE6_REMOVE_EXACT:
        _remove_path(pyside6_dir / name)

    for entry in list(pyside6_dir.iterdir()):
        ename = entry.name
        if ename.endswith(".pyi") or ename.startswith("libpyside6qml"):
            _remove_path(entry)
            continue
        if any(ename.startswith(prefix) for prefix in _PYSIDE6_REMOVE_MODULE_PREFIXES):
            _remove_path(entry)

    qt_lib_dir = pyside6_dir / "Qt" / "lib"
    if qt_lib_dir.is_dir():
        for entry in list(qt_lib_dir.iterdir()):
            ename = entry.name
            if any(ename.startswith(prefix) for prefix in _PYSIDE6_REMOVE_MODULE_PREFIXES) or (
                ename.startswith(("libav", "libsw"))
            ):
                _remove_path(entry)

    qt_plugins_dir = pyside6_dir / "Qt" / "plugins"
    if qt_plugins_dir.is_dir():
        for plugin_group in _PYSIDE6_REMOVE_QT_PLUGINS:
            _remove_path(qt_plugins_dir / plugin_group)

    qt_qml_dir = pyside6_dir / "Qt" / "qml"
    _remove_path(qt_qml_dir)
    qt_translations_dir = pyside6_dir / "Qt" / "translations"
    _remove_path(qt_translations_dir)


def _ignore_site_package_entry(entry_name: str) -> bool:
    return any(fnmatch.fnmatch(entry_name, pattern) for pattern in _DEV_PACKAGE_PATTERNS)


def copytree_fast(src: Path, dst: Path) -> None:
    """Copy directory `src` to `dst` using instant APFS CoW clone (`cp -cR`) when available."""
    if dst.exists() or dst.is_symlink():
        if dst.is_symlink() or dst.is_file():
            dst.unlink()
        else:
            shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cp_bin = "/bin/cp"
    if Path(cp_bin).is_file():
        res = subprocess.run(
            [cp_bin, "-cR", str(src), str(dst)],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and dst.exists():
            return
    shutil.copytree(src, dst, symlinks=True)


def _path_size_bytes(path: Path) -> int:
    try:
        if path.is_file():
            return path.stat().st_size
        if path.is_dir():
            total = 0
            for root, _dirs, files in os.walk(path):
                for fname in files:
                    with contextlib.suppress(OSError):
                        total += (Path(root) / fname).stat().st_size
            return total
    except OSError:
        return 0
    return 0


def _format_progress_bar(current_bytes: int, expected_bytes: int, width: int = 12) -> str:
    if expected_bytes > 0:
        ratio = min(1.0, max(0.0, current_bytes / expected_bytes))
        filled = round(ratio * width)
        bar = "█" * filled + "░" * (width - filled)
        cur_mb = current_bytes / (1024.0 * 1024.0)
        exp_mb = expected_bytes / (1024.0 * 1024.0)
        return f" [{bar}] {round(ratio * 100):3d}% ({cur_mb:.0f}/{exp_mb:.0f} MB)"
    if current_bytes > 0:
        cur_mb = current_bytes / (1024.0 * 1024.0)
        return f" ({cur_mb:.0f} MB)"
    return ""


class TerminalProgress:
    """Live step-by-step terminal progress with animated dots, timer, and optional MB bar."""

    def __init__(
        self,
        stream: TextIO | None = None,
        *,
        force_tty: bool | None = None,
        tick_seconds: float = 0.25,
    ) -> None:
        self._stream = sys.stdout if stream is None else stream
        self._is_tty = bool(self._stream.isatty()) if force_tty is None else force_tty
        self._tick_seconds = tick_seconds

    def banner(self, title: str) -> None:
        line = "─" * max(40, len(title) + 4)
        self._stream.write(f"\n📦 {title}\n{line}\n")
        self._stream.flush()

    def info(self, message: str) -> None:
        self._stream.write(f"  {message}\n")
        self._stream.flush()

    @contextlib.contextmanager
    def step(
        self,
        index: int,
        total: int,
        label: str,
        *,
        watch_path: Path | None = None,
        expected_bytes: int = 0,
    ) -> Iterator[None]:
        start_ts = time.monotonic()
        if not self._is_tty:
            self._stream.write(f"  [{index}/{total}] {label} ...\n")
            self._stream.flush()
            try:
                yield
            except BaseException:
                elapsed = time.monotonic() - start_ts
                self._stream.write(f"  [{index}/{total}] ✗ {label} (przerwano po {elapsed:.1f}s)\n")
                self._stream.flush()
                raise
            elapsed = time.monotonic() - start_ts
            self._stream.write(f"  [{index}/{total}] ✓ {label} [{elapsed:.1f}s]\n")
            self._stream.flush()
            return

        stop_event = threading.Event()
        dots_frames = (".  ", ".. ", "...")

        def _render(tick: int) -> None:
            elapsed = time.monotonic() - start_ts
            dots = dots_frames[tick % len(dots_frames)]
            extra = ""
            if watch_path is not None and watch_path.exists():
                extra = _format_progress_bar(_path_size_bytes(watch_path), expected_bytes)
            self._stream.write(f"\r\033[K  [{index}/{total}] {label}{dots}{extra} [{elapsed:.1f}s]")
            self._stream.flush()

        def _ticker() -> None:
            tick = 0
            while not stop_event.is_set():
                _render(tick)
                tick += 1
                stop_event.wait(self._tick_seconds)

        thread = threading.Thread(
            target=_ticker,
            name="jammate-build-progress",
            daemon=False,
        )
        thread.start()
        try:
            yield
        except BaseException:
            stop_event.set()
            thread.join(timeout=2.0)
            elapsed = time.monotonic() - start_ts
            self._stream.write(
                f"\r\033[K  [{index}/{total}] ✗ {label} (przerwano po {elapsed:.1f}s)\n"
            )
            self._stream.flush()
            raise
        stop_event.set()
        thread.join(timeout=2.0)
        elapsed = time.monotonic() - start_ts
        self._stream.write(f"\r\033[K  [{index}/{total}] ✓ {label} [{elapsed:.1f}s]\n")
        self._stream.flush()


def _strip_pycache(root: Path) -> None:
    if not root.is_dir():
        return
    for cache_dir in list(root.rglob("__pycache__")):
        if cache_dir.is_dir():
            shutil.rmtree(cache_dir, ignore_errors=True)
    for compiled in list(root.rglob("*.py[co]")):
        with contextlib.suppress(OSError):
            compiled.unlink()


def _find_host_specific_wheel_specs(sp_dir: Path) -> list[tuple[Path, str]]:
    """Return `(dist_info_dir, 'pkg==ver')` for wheels targeting newer macOS than allowed."""
    matches: list[tuple[Path, str]] = []
    for wheel_file in sorted(sp_dir.glob("*.dist-info/WHEEL")):
        exceeds = False
        for line in wheel_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            m = re.search(r"macosx_(\d+)_(\d+)", line)
            if m and (int(m.group(1)), int(m.group(2))) > MAX_BUNDLED_DEPENDENCY_MINOS:
                exceeds = True
                break
        if not exceeds:
            continue

        dist_info = wheel_file.parent
        pkg_name = ""
        pkg_ver = ""
        meta_file = dist_info / "METADATA"
        if meta_file.is_file():
            for line in meta_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not pkg_name and line.startswith("Name:"):
                    pkg_name = line.partition(":")[2].strip()
                elif not pkg_ver and line.startswith("Version:"):
                    pkg_ver = line.partition(":")[2].strip()
                elif line == "":
                    break
        if not pkg_name or not pkg_ver:
            stem = dist_info.name.removesuffix(".dist-info")
            parts = stem.rsplit("-", 1)
            if len(parts) == 2:
                pkg_name = pkg_name or parts[0]
                pkg_ver = pkg_ver or parts[1]
        if pkg_name and pkg_ver:
            matches.append((dist_info, f"{pkg_name}=={pkg_ver}"))
    return matches


def _retarget_host_specific_wheels(sp_dst: Path) -> tuple[str, ...]:
    """Replace any bundled wheels targeting macOS > 15.7 with `macosx_14_0_arm64` wheels."""
    matches = _find_host_specific_wheel_specs(sp_dst)
    if not matches:
        return ()

    sp_resolved = sp_dst.resolve()
    for dist_info_dir, _spec in matches:
        record_file = dist_info_dir / "RECORD"
        if record_file.is_file():
            for line in record_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                rel = line.split(",", 1)[0].strip()
                if not rel:
                    continue
                target = (sp_dst / rel).resolve()
                if sp_resolved in target.parents and (target.is_file() or target.is_symlink()):
                    target.unlink()
        shutil.rmtree(dist_info_dir, ignore_errors=True)

    uv_bin = shutil.which("uv")
    if uv_bin is None:
        raise RuntimeError("uv executable not found while retargeting macOS wheels for bundle")

    specs = tuple(spec for _, spec in matches)
    env = {**os.environ, "MACOSX_DEPLOYMENT_TARGET": MACOS_MIN_DEPLOYMENT_TARGET}
    subprocess.run(
        [
            uv_bin,
            "pip",
            "install",
            "--target",
            str(sp_dst),
            "--python-platform",
            "aarch64-apple-darwin",
            "--reinstall",
            "--no-deps",
            "--only-binary",
            ":all:",
            *specs,
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    _remove_path(sp_dst / "bin")
    _strip_pycache(sp_dst)

    remaining = _find_host_specific_wheel_specs(sp_dst)
    if remaining:
        raise RuntimeError(f"Wheels still exceed macOS {MAX_BUNDLED_DEPENDENCY_MINOS}: {remaining}")
    return specs


def bundle_python_runtime(
    resources_dir: Path,
    *,
    python_base_dir: Path | None = None,
    site_packages_dir: Path | None = None,
) -> Path:
    """Copy relocatable Python 3.12 runtime and pruned site-packages into `Resources/python`."""
    base_prefix = (python_base_dir or Path(sys.base_prefix)).resolve()
    sp_src = (site_packages_dir or Path(sysconfig.get_paths()["purelib"])).resolve()
    python_dst = resources_dir / "python"
    if python_dst.exists():
        shutil.rmtree(python_dst)
    python_dst.mkdir(parents=True, exist_ok=True)

    def _stdlib_ignore(_directory: str, names: list[str]) -> set[str]:
        ignored: set[str] = set()
        for name in names:
            if name in _STDLIB_PRUNE_NAMES or name.endswith((".pyc", ".pyo", ".a")):
                ignored.add(name)
        return ignored

    for sub in ("bin", "lib"):
        src_sub = base_prefix / sub
        if src_sub.is_dir():
            shutil.copytree(src_sub, python_dst / sub, symlinks=True, ignore=_stdlib_ignore)

    libpython_dst = python_dst / "lib" / "libpython3.12.dylib"
    install_name_tool = shutil.which("install_name_tool")
    if install_name_tool is not None and libpython_dst.is_file() and not libpython_dst.is_symlink():
        with libpython_dst.open("rb") as fh:
            magic = fh.read(4)
        if magic in (b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe", b"\xca\xfe\xba\xbe"):
            libpython_dst.chmod(libpython_dst.stat().st_mode | stat.S_IWUSR)
            subprocess.run(
                [install_name_tool, "-id", "@rpath/libpython3.12.dylib", str(libpython_dst)],
                check=True,
                capture_output=True,
                text=True,
            )

    sp_dst = python_dst / "lib" / "python3.12" / "site-packages"
    if sp_dst.exists():
        shutil.rmtree(sp_dst)
    sp_dst.mkdir(parents=True, exist_ok=True)

    if sp_src.is_dir():
        for entry in sorted(sp_src.iterdir()):
            if _ignore_site_package_entry(entry.name):
                continue
            dst_entry = sp_dst / entry.name
            if entry.is_dir() and not entry.is_symlink():
                copytree_fast(entry, dst_entry)
                _strip_pycache(dst_entry)
            else:
                shutil.copy2(entry, dst_entry, follow_symlinks=False)

    _retarget_host_specific_wheels(sp_dst)
    prune_pyside6_bloat(sp_dst / "PySide6")
    return python_dst


@dataclass(frozen=True, slots=True)
class ReleaseArtifactsReport:
    """Paths and SHA-256 digests generated by `--package-release`."""

    version: str
    patch_archive_path: Path
    patch_sha256: str
    full_archive_path: Path
    full_sha256: str
    manifest_path: Path
    checksums_path: Path


def build_release_artifacts(
    app_path: Path,
    output_dir: Path,
    *,
    repo_root: Path = REPO_ROOT,
    version: str | None = None,
    github_repo: str = DEFAULT_GITHUB_REPO,
) -> ReleaseArtifactsReport:
    """Package fast-patch and full-bundle `.tar.gz` archives + `release-manifest.json`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_version = (version or read_project_version(repo_root)).strip().lstrip("vV")
    tag_name = f"v{resolved_version}"
    uv_lock_sha = compute_uv_lock_sha256(repo_root)

    patch_path = output_dir / PATCH_ARCHIVE_NAME
    full_path = output_dir / FULL_ARCHIVE_NAME

    def _tar_filter(tarinfo: tarfile.TarInfo) -> tarfile.TarInfo | None:
        name = Path(tarinfo.name)
        if "__pycache__" in name.parts or name.suffix in (".pyc", ".pyo"):
            return None
        return tarinfo

    with tarfile.open(patch_path, mode="w:gz") as tf:
        patch_rel_items = (
            "Contents/Info.plist",
            f"Contents/MacOS/{EXPECTED_EXECUTABLE}",
            "Contents/Resources/jammate",
            "Contents/Resources/assets",
            f"Contents/Resources/{BUILD_INFO_FILENAME}",
            "Contents/Resources/JamMate.icns",
            "Contents/Resources/entitlements.plist",
        )
        for rel in patch_rel_items:
            src_item = app_path / rel
            if src_item.exists():
                tf.add(src_item, arcname=rel, filter=_tar_filter)

    with tarfile.open(full_path, mode="w:gz") as tf:
        tf.add(app_path, arcname=app_path.name, filter=_tar_filter)

    patch_sha = compute_file_sha256(patch_path)
    full_sha = compute_file_sha256(full_path)
    base_dl = f"https://github.com/{github_repo}/releases/download/{tag_name}"

    manifest = ReleaseManifest(
        version=resolved_version,
        tag_name=tag_name,
        uv_lock_sha256=uv_lock_sha,
        patch_url=f"{base_dl}/{PATCH_ARCHIVE_NAME}",
        patch_sha256=patch_sha,
        patch_size_bytes=patch_path.stat().st_size,
        full_url=f"{base_dl}/{FULL_ARCHIVE_NAME}",
        full_sha256=full_sha,
        full_size_bytes=full_path.stat().st_size,
        html_url=f"https://github.com/{github_repo}/releases/tag/{tag_name}",
    )
    manifest_path = output_dir / MANIFEST_FILENAME
    manifest_path.write_text(json.dumps(manifest.to_dict(), indent=2) + "\n", encoding="utf-8")

    checksums_path = output_dir / "SHA256SUMS.txt"
    checksums_path.write_text(
        f"{patch_sha}  {PATCH_ARCHIVE_NAME}\n{full_sha}  {FULL_ARCHIVE_NAME}\n",
        encoding="utf-8",
    )

    return ReleaseArtifactsReport(
        version=resolved_version,
        patch_archive_path=patch_path,
        patch_sha256=patch_sha,
        full_archive_path=full_path,
        full_sha256=full_sha,
        manifest_path=manifest_path,
        checksums_path=checksums_path,
    )


def _bundle_magenta_models(
    resources_dir: Path,
    *,
    magenta_root: Path | None = None,
    copy_files: bool = False,
) -> Path | None:
    """Link or copy `mrt2_small`, `mrt2_base`, and resources into `Resources/magenta-rt-v2`."""
    src_root = resolve_magenta_root(magenta_root)
    if not src_root.is_dir():
        return None
    target_root = resources_dir / "magenta-rt-v2"
    model_subdirs = (
        "models/mrt2_small",
        "models/mrt2_base",
        "resources/musiccoca",
        "resources/spectrostream",
    )
    for subdir in model_subdirs:
        src_item = src_root / subdir
        if not src_item.exists():
            continue
        dst_item = target_root / subdir
        dst_item.parent.mkdir(parents=True, exist_ok=True)
        if dst_item.exists() or dst_item.is_symlink():
            if dst_item.is_symlink() or dst_item.is_file():
                dst_item.unlink()
            else:
                shutil.rmtree(dst_item)
        if copy_files:
            shutil.copytree(src_item, dst_item)
        else:
            dst_item.symlink_to(src_item.resolve(), target_is_directory=True)
    return target_root


def build_app_bundle(
    output_dir: Path = REPO_ROOT / "dist",
    *,
    repo_root: Path = REPO_ROOT,
    sign: bool = True,
    magenta_root: Path | None = None,
    copy_models: bool = False,
    standalone: bool = False,
    version: str | None = None,
    github_repo: str = DEFAULT_GITHUB_REPO,
    python_base_dir: Path | None = None,
    site_packages_dir: Path | None = None,
    progress: TerminalProgress | None = None,
    step_total: int = 4,
) -> Path:
    """Assemble `JamMate.app` in `output_dir` and optionally sign it with `entitlements.plist`."""

    @contextlib.contextmanager
    def _maybe_step(idx: int, label: str, *, watch_path: Path | None = None) -> Iterator[None]:
        if progress is None:
            yield
        else:
            with progress.step(idx, step_total, label, watch_path=watch_path):
                yield

    with _maybe_step(1, "Sprawdzanie konfiguracji, ikony i silnika C++20 DSP"):
        ensure_app_icon_assets(repo_root)
        report = validate_packaging_config(repo_root)
        if not report.ok:
            raise RuntimeError("Packaging validation failed: " + "; ".join(report.errors))

        resolved_version = (version or read_project_version(repo_root)).strip().lstrip("vV")
        uv_lock_sha = compute_uv_lock_sha256(repo_root)

        cpp_src = repo_root / "src" / "jammate" / "native" / "_jammate_native.cpp"
        dylib_out = repo_root / "src" / "jammate" / "native" / "_jammate_native.dylib"
        if cpp_src.is_file():
            compile_native_extension(cpp_src, dylib_out)

    app_path = output_dir / APP_BUNDLE_NAME
    if app_path.exists():
        shutil.rmtree(app_path)
    legacy_app_path = output_dir / "JamMate.app"
    if APP_BUNDLE_NAME != "JamMate.app" and legacy_app_path.exists():
        shutil.rmtree(legacy_app_path)

    contents_dir = app_path / "Contents"
    macos_dir = contents_dir / "MacOS"
    resources_dir = contents_dir / "Resources"
    drums_target_dir = resources_dir / "assets" / "drums"
    icon_target_dir = resources_dir / "assets" / "icon"

    with _maybe_step(2, "Kopiowanie kodu JamMate, sampli perkusyjnych i metadanych"):
        macos_dir.mkdir(parents=True, exist_ok=True)
        drums_target_dir.mkdir(parents=True, exist_ok=True)
        icon_target_dir.mkdir(parents=True, exist_ok=True)

        # 1. Info.plist (version synced), PkgInfo, entitlements.plist, and JamMate.icns
        info_data = plistlib.loads((repo_root / "packaging" / "Info.plist").read_bytes())
        info_data["CFBundleVersion"] = resolved_version
        info_data["CFBundleShortVersionString"] = resolved_version
        (contents_dir / "Info.plist").write_bytes(plistlib.dumps(info_data))
        (contents_dir / "PkgInfo").write_text("APPL????", encoding="utf-8")
        shutil.copy2(
            repo_root / "packaging" / "entitlements.plist",
            resources_dir / "entitlements.plist",
        )
        shutil.copy2(repo_root / "packaging" / "JamMate.icns", resources_dir / "JamMate.icns")
        icon_png = repo_root / "assets" / "icon" / "jammate_icon.png"
        if icon_png.is_file():
            shutil.copy2(icon_png, icon_target_dir / "jammate_icon.png")

        # 2. Bundle drum kit WAVs
        for filename in KIT_FILENAMES.values():
            shutil.copy2(repo_root / "assets" / "drums" / filename, drums_target_dir / filename)

        # 3. Copy jammate package + compiled _jammate_native.dylib into Contents/Resources/jammate
        shutil.copytree(
            repo_root / "src" / "jammate",
            resources_dir / "jammate",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )

        # 4. Write build-info.json before codesign so the bundle signature seals it
        build_info = {
            "version": resolved_version,
            "uv_lock_sha256": uv_lock_sha,
            "standalone": standalone,
            "github_repo": github_repo,
        }
        (resources_dir / BUILD_INFO_FILENAME).write_text(
            json.dumps(build_info, indent=2) + "\n",
            encoding="utf-8",
        )

    # 5. Bundle standalone Python + dependencies OR write dev launcher script
    executable_path = macos_dir / EXPECTED_EXECUTABLE
    if standalone:
        with _maybe_step(
            3,
            "Bundlowanie Pythona 3.12 + MLX + odchudzonego Qt (PySide6)",
            watch_path=resources_dir / "python",
        ):
            bundle_python_runtime(
                resources_dir,
                python_base_dir=python_base_dir,
                site_packages_dir=site_packages_dir,
            )
            compile_macos_launcher(executable_path)
    else:
        with _maybe_step(3, "Zapisywanie lekkiego launchera deweloperskiego"):
            executable_path.write_text(_launcher_script(sys.executable), encoding="utf-8")
            mode = executable_path.stat().st_mode
            executable_path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    # 6. Ad-hoc codesign with microphone/audio entitlements (before adding external model symlinks)
    with _maybe_step(4, f"Podpisywanie {APP_BUNDLE_NAME} (codesign + uprawnienia audio)"):
        if sign and shutil.which("codesign") is not None:
            entitlements_path = repo_root / "packaging" / "entitlements.plist"
            subprocess.run(
                [
                    "codesign",
                    "--force",
                    "--deep",
                    "--sign",
                    "-",
                    "--entitlements",
                    str(entitlements_path),
                    str(app_path),
                ],
                check=True,
                capture_output=True,
                text=True,
            )

        # 7. Link or copy Magenta RT2 models (mrt2_small + mrt2_base + resources) into Resources
        if copy_models or not standalone:
            _bundle_magenta_models(resources_dir, magenta_root=magenta_root, copy_files=copy_models)

    return app_path


def verify_built_bundle(app_path: Path) -> tuple[str, ...]:
    """Verify structure, plist, icon, executable, assets, and Mach-O deployment targets."""
    errors: list[str] = []
    info_path = app_path / "Contents" / "Info.plist"
    exe_path = app_path / "Contents" / "MacOS" / EXPECTED_EXECUTABLE
    icns_path = app_path / "Contents" / "Resources" / "JamMate.icns"
    drums_dir = app_path / "Contents" / "Resources" / "assets" / "drums"
    pkg_dir = app_path / "Contents" / "Resources" / "jammate"

    if not info_path.is_file():
        errors.append(f"Missing bundle Info.plist: {info_path}")
    if not icns_path.is_file() or icns_path.stat().st_size == 0:
        errors.append(f"Missing bundle icon: {icns_path}")
    if not exe_path.is_file():
        errors.append(f"Missing bundle executable: {exe_path}")
    elif not os.access(exe_path, os.X_OK):
        errors.append(f"Bundle executable is not executable: {exe_path}")
    for filename in KIT_FILENAMES.values():
        if not (drums_dir / filename).is_file():
            errors.append(f"Missing bundled drum sample: {drums_dir / filename}")
    if not (pkg_dir / "main.py").is_file():
        errors.append(f"Missing bundled package entry point: {pkg_dir / 'main.py'}")

    native_dylib = pkg_dir / "native" / "_jammate_native.dylib"
    for own_bin in (exe_path, native_dylib):
        if own_bin.is_file():
            minos = read_macho_arm64_minos(own_bin)
            if minos is not None and minos > MAX_NATIVE_MINOS:
                errors.append(
                    f"Binary {own_bin.relative_to(app_path)} targets macOS "
                    f"{minos[0]}.{minos[1]} (> {MAX_NATIVE_MINOS[0]}.{MAX_NATIVE_MINOS[1]})"
                )

    for dirpath, _dirnames, filenames in os.walk(app_path):
        for fname in filenames:
            candidate = Path(dirpath) / fname
            if candidate.is_symlink():
                continue
            minos = read_macho_arm64_minos(candidate)
            if minos is not None and minos > MAX_BUNDLED_DEPENDENCY_MINOS:
                errors.append(
                    f"Bundled Mach-O {candidate.relative_to(app_path)} targets macOS "
                    f"{minos[0]}.{minos[1]} "
                    f"(> {MAX_BUNDLED_DEPENDENCY_MINOS[0]}.{MAX_BUNDLED_DEPENDENCY_MINOS[1]})"
                )
    return tuple(errors)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build or validate the standalone macOS JamMate.app bundle.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="validate packaging configuration (Info.plist, entitlements, icon, assets) and exit",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "dist",
        help="directory where JamMate.app will be written (default: dist/)",
    )
    parser.add_argument(
        "--no-sign",
        action="store_true",
        help="skip ad-hoc codesign step",
    )
    parser.add_argument(
        "--copy-models",
        action="store_true",
        help="copy Magenta RT2 model directories into Contents/Resources instead of symlinking",
    )
    parser.add_argument(
        "--dev-launcher",
        action="store_true",
        help="build lightweight local wrapper pointing at current .venv instead of standalone app",
    )
    parser.add_argument(
        "--version",
        default=None,
        help="override app version written into Info.plist and release-manifest.json",
    )
    parser.add_argument(
        "--repo",
        default=DEFAULT_GITHUB_REPO,
        help=f"GitHub OWNER/REPO for in-app update checks (default: {DEFAULT_GITHUB_REPO})",
    )
    parser.add_argument(
        "--package-release",
        action="store_true",
        help="also generate patch/full tar.gz archives and release-manifest.json",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    ensure_app_icon_assets(REPO_ROOT)
    report = validate_packaging_config(REPO_ROOT)
    if args.check:
        print(format_packaging_report(report))
        return 0 if report.ok else 1

    if not report.ok:
        print(format_packaging_report(report), file=sys.stderr)
        return 1

    standalone = not args.dev_launcher
    ver = (args.version or read_project_version(REPO_ROOT)).strip().lstrip("vV")
    total_steps = 5 if args.package_release else 4
    progress = TerminalProgress()
    progress.banner(
        f"{APP_DISPLAY_NAME} v{ver} — Budowanie aplikacji macOS "
        f"({'standalone' if standalone else 'dev'})"
    )

    app_path = build_app_bundle(
        args.output_dir,
        repo_root=REPO_ROOT,
        sign=not args.no_sign,
        copy_models=args.copy_models,
        standalone=standalone,
        version=ver,
        github_repo=args.repo,
        progress=progress,
        step_total=total_steps,
    )
    bundle_errors = verify_built_bundle(app_path)
    if bundle_errors:
        for err in bundle_errors:
            print(f"Bundle verification error: {err}", file=sys.stderr)
        return 1

    print(f"Built {app_path} ({'standalone' if standalone else 'dev-launcher'})")
    if args.package_release:
        with progress.step(
            5,
            total_steps,
            "Pakowanie archiwów aktualizacji (patch + full + SHA256)",
            watch_path=args.output_dir / FULL_ARCHIVE_NAME,
        ):
            rel_report = build_release_artifacts(
                app_path,
                args.output_dir,
                repo_root=REPO_ROOT,
                version=ver,
                github_repo=args.repo,
            )
        print(f"Packaged release {rel_report.version}:")
        print(f"  Patch:    {rel_report.patch_archive_path}")
        print(f"  Full:     {rel_report.full_archive_path}")
        print(f"  Manifest: {rel_report.manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
