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
