"""Build and validate the standalone Apple Silicon `JamMate.app` macOS bundle.

Usage examples:
    uv run python scripts/build_macos_app.py --check
    uv run python scripts/build_macos_app.py --output-dir dist
"""

from __future__ import annotations

import argparse
import os
import plistlib
import shutil
import stat
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from jammate.ai.model_manager import resolve_magenta_root
from jammate.drums.sampler import KIT_FILENAMES
from jammate.native.kernels import CPP_SOURCE_PATH, DYLIB_PATH, compile_native_extension

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_BUNDLE_NAME = "JamMate.app"
EXPECTED_BUNDLE_ID = "com.jammate.app"
EXPECTED_EXECUTABLE = "JamMate"
EXPECTED_ICON_NAME = "JamMate"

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
RESOURCES_DIR="$CONTENTS_DIR/Resources"
export PYTHONPATH="$RESOURCES_DIR${{PYTHONPATH:+:$PYTHONPATH}}"
export JAMMATE_RESOURCES_DIR="$RESOURCES_DIR"
if [ -z "${{MAGENTA_HOME:-}}" ]; then
    if [ -d "$RESOURCES_DIR/magenta-rt-v2" ]; then
        export MAGENTA_HOME="$RESOURCES_DIR"
    elif [ -d "$HOME/Documents/Magenta/magenta-rt-v2" ]; then
        export MAGENTA_HOME="$HOME/Documents/Magenta"
    fi
fi
exec "{python_executable}" -m jammate.main "$@"
"""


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
) -> Path:
    """Assemble `JamMate.app` in `output_dir` and optionally sign it with `entitlements.plist`."""
    ensure_app_icon_assets(repo_root)
    report = validate_packaging_config(repo_root)
    if not report.ok:
        raise RuntimeError("Packaging validation failed: " + "; ".join(report.errors))

    cpp_src = repo_root / "src" / "jammate" / "native" / "_jammate_native.cpp"
    dylib_out = repo_root / "src" / "jammate" / "native" / "_jammate_native.dylib"
    if cpp_src.is_file() and not dylib_out.is_file():
        compile_native_extension(cpp_src, dylib_out)

    app_path = output_dir / APP_BUNDLE_NAME
    if app_path.exists():
        shutil.rmtree(app_path)

    contents_dir = app_path / "Contents"
    macos_dir = contents_dir / "MacOS"
    resources_dir = contents_dir / "Resources"
    drums_target_dir = resources_dir / "assets" / "drums"
    icon_target_dir = resources_dir / "assets" / "icon"

    macos_dir.mkdir(parents=True, exist_ok=True)
    drums_target_dir.mkdir(parents=True, exist_ok=True)
    icon_target_dir.mkdir(parents=True, exist_ok=True)

    # 1. Info.plist, PkgInfo, entitlements.plist, and JamMate.icns
    shutil.copy2(repo_root / "packaging" / "Info.plist", contents_dir / "Info.plist")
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

    # 4. Write executable launcher in Contents/MacOS/JamMate
    executable_path = macos_dir / EXPECTED_EXECUTABLE
    executable_path.write_text(_launcher_script(sys.executable), encoding="utf-8")
    mode = executable_path.stat().st_mode
    executable_path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    # 5. Ad-hoc codesign with microphone/audio entitlements (before adding external model symlinks)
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

    # 6. Link or copy Magenta RT2 models (mrt2_small + mrt2_base + resources) into Resources
    _bundle_magenta_models(resources_dir, magenta_root=magenta_root, copy_files=copy_models)

    return app_path


def verify_built_bundle(app_path: Path) -> tuple[str, ...]:
    """Verify the directory structure, plist, icon, executable, and assets of `app_path`."""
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

    if CPP_SOURCE_PATH.is_file() and not DYLIB_PATH.is_file():
        compile_native_extension(CPP_SOURCE_PATH, DYLIB_PATH)

    app_path = build_app_bundle(
        args.output_dir,
        repo_root=REPO_ROOT,
        sign=not args.no_sign,
        copy_models=args.copy_models,
    )
    bundle_errors = verify_built_bundle(app_path)
    if bundle_errors:
        for err in bundle_errors:
            print(f"Bundle verification error: {err}", file=sys.stderr)
        return 1

    print(f"Built {app_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
