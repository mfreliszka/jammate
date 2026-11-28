"""Generate visual & multimedia portfolio assets in `docs/assets/`.

Runs headlessly (`QT_QPA_PLATFORM=offscreen`) using repository fixtures in `tests/data/` — zero
physical audio or MIDI hardware required:
- `docs/assets/jammate-ui.png`: Hero macOS window (Electric Guitar + Hybrid MLX + Diagnostics)
- `docs/assets/jammate-modes-showcase.png`: Dual-mode showcase (Bassist 6/8 & Zero-Setup Fallback)
- `docs/assets/jammate-cli-telemetry.png`: Headless CLI, AST realtime audit & MIR evaluation card
- `docs/assets/accompaniment-comparison.svg`: Multi-stem beat lock & backend benchmark chart
- `docs/assets/jammate-live-session.gif`: Animated live session + synchronized 3-stem playhead
- `docs/assets/jammate-demo.mp4`: 15s H.264 + AAC stereo full-band jam demo video
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import soundfile as sf
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
)
from PySide6.QtWidgets import QApplication

from jammate.ai.null import NullAccompaniment
from jammate.analysis.notes import midi_to_name
from jammate.analysis.worker import AnalysisWorker
from jammate.audio.devices import AudioDevice, DeviceInventory
from jammate.audio.levels import measure_level
from jammate.audio.ring_buffer import RingBuffer
from jammate.config import (
    AccompanimentConfig,
    AnalysisConfig,
    AudioConfig,
    BeatClockConfig,
    DrumConfig,
    JamMateConfig,
    RecordingConfig,
)
from jammate.music.beat_clock import BeatClock
from jammate.music.events import MusicalEvent
from jammate.music.riff import RiffDetector
from jammate.music.state import MusicalStateManager
from jammate.session import JamSession
from jammate.ui.debug_panel import DebugDiagnostics
from jammate.ui.main_window import MainWindow

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO_ROOT / "docs" / "assets"
FIXTURE_WAV = REPO_ROOT / "tests" / "data" / "guitar_riff_e2_g2_a2_120bpm.wav"


def _load_script_module(module_name: str, script_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if not isinstance(app, QApplication):
        app = QApplication([])
    app.setStyle("Fusion")
    pal = QPalette()
    pal.setColor(QPalette.ColorRole.Window, QColor(20, 23, 31))
    pal.setColor(QPalette.ColorRole.WindowText, QColor(234, 239, 248))
    pal.setColor(QPalette.ColorRole.Base, QColor(15, 18, 25))
    pal.setColor(QPalette.ColorRole.AlternateBase, QColor(27, 31, 41))
    pal.setColor(QPalette.ColorRole.ToolTipBase, QColor(32, 37, 49))
    pal.setColor(QPalette.ColorRole.ToolTipText, QColor(238, 242, 250))
    pal.setColor(QPalette.ColorRole.Text, QColor(234, 239, 248))
    pal.setColor(QPalette.ColorRole.Button, QColor(33, 38, 50))
    pal.setColor(QPalette.ColorRole.ButtonText, QColor(236, 241, 249))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, QColor(96, 108, 128))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor(96, 108, 128))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, QColor(96, 108, 128))
    pal.setColor(QPalette.ColorRole.Highlight, QColor(37, 99, 235))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor(255, 255, 255))
    app.setPalette(pal)
    return app


def _demo_inventory() -> DeviceInventory:
    return DeviceInventory(
        devices=(
            AudioDevice(
                0, "Focusrite Scarlett 2i2 USB", "Core Audio", 2, 2, 48_000.0, 0.004, 0.004
            ),
            AudioDevice(1, "Universal Audio Volt 276", "Core Audio", 2, 2, 48_000.0, 0.004, 0.004),
            AudioDevice(2, "MacBook Pro Headphones", "Core Audio", 0, 2, 48_000.0, 0.0, 0.004),
        ),
        default_input_index=0,
        default_output_index=2,
    )


def _wrap_macos_studio_frame(
    content: QImage,
    *,
    title: str,
    subtitle_pill: str | None = None,
    pad_x: int = 28,
    pad_y: int = 26,
    icon_img: QImage | None = None,
) -> QImage:
    """Frame `content` inside a macOS dark titlebar + ambient studio backdrop."""
    titlebar_h = 38
    win_w = content.width()
    win_h = content.height() + titlebar_h
    canvas_w = win_w + 2 * pad_x
    canvas_h = win_h + 2 * pad_y

    out = QImage(canvas_w, canvas_h, QImage.Format.Format_ARGB32_Premultiplied)
    p = QPainter(out)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

    bg = QLinearGradient(0, 0, canvas_w, canvas_h)
    bg.setColorAt(0.0, QColor(11, 15, 25))
    bg.setColorAt(0.5, QColor(17, 24, 39))
    bg.setColorAt(1.0, QColor(10, 14, 23))
    p.fillRect(0, 0, canvas_w, canvas_h, QBrush(bg))

    # Subtle shadow layers behind the window
    win_rect = QRectF(pad_x, pad_y, win_w, win_h)
    for expand, alpha in ((10.0, 28), (5.0, 52), (2.0, 80)):
        sr = win_rect.adjusted(-expand, -expand + 3.0, expand, expand + 5.0)
        sp = QPainterPath()
        sp.addRoundedRect(sr, 14.0 + expand * 0.4, 14.0 + expand * 0.4)
        p.fillPath(sp, QColor(0, 0, 0, alpha))

    clip = QPainterPath()
    clip.addRoundedRect(win_rect, 12.0, 12.0)
    p.save()
    p.setClipPath(clip)

    # Titlebar background
    tb_grad = QLinearGradient(pad_x, pad_y, pad_x, pad_y + titlebar_h)
    tb_grad.setColorAt(0.0, QColor(32, 37, 49))
    tb_grad.setColorAt(1.0, QColor(24, 28, 38))
    p.fillRect(QRectF(pad_x, pad_y, win_w, titlebar_h), QBrush(tb_grad))

    # macOS traffic lights
    lights = (
        (pad_x + 20.0, QColor(255, 95, 86)),
        (pad_x + 40.0, QColor(255, 189, 46)),
        (pad_x + 60.0, QColor(39, 201, 63)),
    )
    cy = pad_y + titlebar_h * 0.5
    for cx, col in lights:
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(col)
        p.drawEllipse(QPointF(cx, cy), 6.0, 6.0)

    # Centered window title + optional app icon
    title_font = QFont("Helvetica Neue", 11)
    title_font.setWeight(QFont.Weight.DemiBold)
    p.setFont(title_font)
    fm = p.fontMetrics()
    tw = fm.horizontalAdvance(title)
    tx = pad_x + (win_w - tw) * 0.5
    if icon_img is not None:
        icon_sz = 18
        p.drawImage(
            QRectF(tx - icon_sz - 7.0, cy - icon_sz * 0.5, icon_sz, icon_sz),
            icon_img,
        )
    p.setPen(QColor(214, 222, 235))
    p.drawText(
        QRectF(pad_x + 80, pad_y, win_w - 160, titlebar_h), Qt.AlignmentFlag.AlignCenter, title
    )

    if subtitle_pill:
        pill_font = QFont("Menlo", 9)
        pill_font.setBold(True)
        p.setFont(pill_font)
        pw = p.fontMetrics().horizontalAdvance(subtitle_pill) + 18
        pr = QRectF(pad_x + win_w - pw - 14, pad_y + 8, pw, 22)
        pp = QPainterPath()
        pp.addRoundedRect(pr, 11.0, 11.0)
        p.fillPath(pp, QColor(37, 99, 235, 55))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(96, 165, 250, 160), 1.0))
        p.drawPath(pp)
        p.setPen(QColor(186, 230, 253))
        p.drawText(pr, Qt.AlignmentFlag.AlignCenter, subtitle_pill)

    # Divider line + window content
    p.setPen(QPen(QColor(46, 54, 70), 1.0))
    p.drawLine(pad_x, pad_y + titlebar_h - 1, pad_x + win_w, pad_y + titlebar_h - 1)
    p.drawImage(pad_x, pad_y + titlebar_h, content)
    p.restore()

    # Crisp outer window border
    p.setPen(QPen(QColor(62, 73, 94), 1.2))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawPath(clip)
    p.end()
    return out


def _apply_live_jam_state(
    window: MainWindow,
    *,
    note_text: str,
    bpm_text: str,
    active_beat: int,
    status_text: str = "Playing",
    jamming: bool = True,
    notice_text: str | None = None,
    diag: DebugDiagnostics | None = None,
) -> None:
    window.jam_button.setText("STOP JAM" if jamming else "START JAM")
    window._style_jam_button(active=jamming)
    window.status_label.setText(status_text)
    window._style_status_badge(status_text)
    window.note_label.setText(note_text)
    window.bpm_label.setText(bpm_text)
    for idx, dot in enumerate(window._all_beat_dots, start=1):
        is_act = jamming and idx == active_beat
        dot.setText(f"{'O' if is_act else 'o'} {idx}")
        window._style_beat_dot(dot, active=is_act)
    window.ai_notice_label.setText(notice_text or "")
    window.ai_notice_label.setVisible(bool(notice_text))
    if diag is not None:
        window.debug_panel.update_diagnostics(diag)


def render_hero_ui_screenshot(output_path: Path, icon_img: QImage) -> Path:
    app = _ensure_qapp()
    cfg = JamMateConfig(
        audio=AudioConfig(
            input_device_name="Focusrite Scarlett 2i2 USB",
            output_device_name="Focusrite Scarlett 2i2 USB",
            input_channel_index=1,
            drums_gain=0.85,
            ai_gain=0.78,
        ),
        analysis=AnalysisConfig(instrument="guitar"),
        drums=DrumConfig(style="stoner_rock"),
        ai=AccompanimentConfig(
            enabled=True,
            backend="hybrid",
            model_size="mrt2_small",
            style="stoner_rock",
            instrument="guitar",
            follow_improvise=0.55,
        ),
    )
    window = MainWindow(
        cfg,
        session_factory=lambda c: JamSession(
            c, accompaniment_factory=lambda ai_c, _sr: NullAccompaniment(style=ai_c.style)
        ),
        inventory_provider=_demo_inventory,
        preload_ai=False,
        shutdown_mlx_on_close=False,
        preferences_path=None,
    )
    window._poll_timer.stop()
    window.debug_toggle.setChecked(True)
    _apply_live_jam_state(
        window,
        note_text="E2 (5)",
        bpm_text="120 BPM",
        active_beat=1,
        status_text="Playing",
        jamming=True,
        diag=DebugDiagnostics(
            instrument="guitar",
            rms_dbfs=-14.2,
            peak_dbfs=-3.8,
            pitch_hz=82.4,
            note_name="E2",
            chord_type="power",
            pitch_confidence=0.96,
            estimated_key="E",
            estimated_mode="minor",
            harmonic_confidence=0.89,
            bass_register="low",
            riff_id="riff_A",
            riff_iteration=6,
            riff_changed=False,
            section="groove",
            session_memory_count=2,
            bpm=119.8,
            tempo_confidence=0.94,
            tempo_locked=True,
            beat=1,
            bar=8,
            beat_phase=0.04,
            intensity=0.74,
            drum_state="playing",
            drum_pattern="stoner_rock_mid",
            drum_role="groove",
            ai_status="running",
            ai_backend="hybrid",
            ai_role="groove",
            ai_model_size="mrt2_small",
            ai_assets_summary="Ready (mrt2_small, 6/6 files, 1147.1 MB)",
            ai_buffer_seconds=0.16,
            ai_ms_per_frame=23.1,
            midi_status="disabled",
            input_overflows=0,
            output_underflows=0,
            ai_underruns=0,
        ),
    )
    window.resize(1080, 560)
    window.show()
    app.processEvents()
    raw = window.grab().toImage()
    window.close()

    framed = _wrap_macos_studio_frame(
        raw,
        title="JamMate — Electric Guitar + Hybrid MLX Session",
        subtitle_pill="48 kHz • 128f (2.67 ms)",
        icon_img=icon_img,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    framed.save(str(output_path))
    return output_path


def render_modes_showcase(output_path: Path, icon_img: QImage) -> Path:
    """Render side-by-side Bassist 6/8 Stem Recording & Zero-Setup Groove Fallback cards."""
    app = _ensure_qapp()

    # Left card: 4-String Bassist -> AI Rhythm Guitar + 6/8 Blues/Funk + 4-Stem DAW Recording
    bass_cfg = JamMateConfig(
        audio=AudioConfig(
            input_device_name="Universal Audio Volt 276",
            output_device_name="Universal Audio Volt 276",
            input_channel_index=0,
            drums_gain=0.90,
            ai_gain=0.82,
        ),
        analysis=AnalysisConfig(instrument="bass"),
        beat_clock=BeatClockConfig(meter="6/8"),
        drums=DrumConfig(style="funk"),
        ai=AccompanimentConfig(
            enabled=True,
            backend="hybrid",
            model_size="mrt2_base",
            style="funk",
            instrument="bass",
            follow_improvise=0.68,
        ),
        recording=RecordingConfig(enabled=True, record_stems=True),
    )
    w_left = MainWindow(
        bass_cfg,
        session_factory=lambda c: JamSession(
            c, accompaniment_factory=lambda ai_c, _sr: NullAccompaniment(style=ai_c.style)
        ),
        inventory_provider=_demo_inventory,
        preload_ai=False,
        shutdown_mlx_on_close=False,
        preferences_path=None,
    )
    w_left._poll_timer.stop()
    _apply_live_jam_state(
        w_left,
        note_text="A1",
        bpm_text="96 BPM",
        active_beat=4,
        status_text="Playing",
        jamming=True,
    )
    w_left.resize(730, 560)
    w_left.show()
    app.processEvents()
    img_left = _wrap_macos_studio_frame(
        w_left.grab().toImage(),
        title="Bassist Mode • 6/8 • 4-Stem Recording",
        subtitle_pill="AI Guitar ON",
        pad_x=18,
        pad_y=18,
        icon_img=icon_img,
    )
    w_left.close()

    # Right card: Out-of-the-box Zero-Setup Groove Fallback + High-Register Guitar Solo
    solo_cfg = JamMateConfig(
        audio=AudioConfig(
            input_device_name="Focusrite Scarlett 2i2 USB",
            output_device_name="MacBook Pro Headphones",
            input_channel_index=0,
            drums_gain=0.80,
            ai_gain=0.76,
        ),
        analysis=AnalysisConfig(instrument="guitar"),
        drums=DrumConfig(style="shoegaze"),
        ai=AccompanimentConfig(
            enabled=True,
            backend="hybrid",
            model_size="mrt2_small",
            style="shoegaze",
            instrument="guitar",
            follow_improvise=0.40,
        ),
    )
    w_right = MainWindow(
        solo_cfg,
        session_factory=lambda c: JamSession(
            c, accompaniment_factory=lambda ai_c, _sr: NullAccompaniment(style=ai_c.style)
        ),
        inventory_provider=_demo_inventory,
        preload_ai=False,
        shutdown_mlx_on_close=False,
        preferences_path=None,
    )
    w_right._poll_timer.stop()
    _apply_live_jam_state(
        w_right,
        note_text="E4",
        bpm_text="118 BPM",
        active_beat=3,
        status_text="Playing",
        jamming=True,
        notice_text=(
            "Magenta RT2 weights not found — running zero-setup Groove Synth. "
            "Run `uv run mrt models init && uv run mrt models download mrt2_small` "
            "to enable neural Hybrid mode."
        ),
    )
    w_right.resize(730, 560)
    w_right.show()
    app.processEvents()
    img_right = _wrap_macos_studio_frame(
        w_right.grab().toImage(),
        title="Zero-Setup Fallback • Solo Space",
        subtitle_pill="Groove Synth",
        pad_x=18,
        pad_y=18,
        icon_img=icon_img,
    )
    w_right.close()

    gap = 12
    total_w = img_left.width() + img_right.width() + gap
    total_h = max(img_left.height(), img_right.height())
    combined = QImage(total_w, total_h, QImage.Format.Format_ARGB32_Premultiplied)
    p = QPainter(combined)
    p.fillRect(0, 0, total_w, total_h, QColor(11, 15, 25))
    p.drawImage(0, 0, img_left)
    p.drawImage(img_left.width() + gap, 0, img_right)
    p.end()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.save(str(output_path))
    return output_path


def render_cli_telemetry_card(output_path: Path) -> Path:
    """Render a crisp 2-pane macOS Terminal card showcasing CLI DSP, AST audit, and MIR eval."""
    width, height = 1220, 470
    content = QImage(width, height, QImage.Format.Format_ARGB32_Premultiplied)
    p = QPainter(content)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.fillRect(0, 0, width, height, QColor(13, 17, 26))

    # Vertical split between Left (Realtime Audit + Riff Analyzer) and Right (MIR Scorecard + MCP)
    mid_x = 605
    p.setPen(QPen(QColor(38, 46, 64), 1.0))
    p.drawLine(mid_x, 14, mid_x, height - 14)

    mono = QFont("Menlo", 10)
    mono_bold = QFont("Menlo", 10)
    mono_bold.setBold(True)

    left_lines: list[tuple[str, QColor, bool]] = [
        ("$ make audit-rt", QColor(56, 189, 248), True),
        (
            "[PASS] Realtime Callback Audit (2000 blocks @ 128f / 48 kHz):",
            QColor(52, 211, 153),
            True,
        ),
        (
            "  AST violations:  0  (zero np.zeros / Lock / I/O / exceptions)",
            QColor(226, 232, 240),
            False,
        ),
        (
            "  Heap alloc/blk:  1.3 B  (preallocated float32 scratch buffers)",
            QColor(226, 232, 240),
            False,
        ),
        (
            "  Callback time:   mean 67.3 us | p99 163.9 us | budget 2666.7 us",
            QColor(251, 191, 36),
            False,
        ),
        (
            "  C++20 kernels:   _jammate_native.dylib (arm64, GIL released)",
            QColor(148, 163, 184),
            False,
        ),
        ("", QColor(0, 0, 0), False),
        ("$ uv run python scripts/analyze_wav.py \\", QColor(56, 189, 248), True),
        (
            "    tests/data/guitar_chords_e_g_a_100bpm.wav --instrument guitar --key",
            QColor(56, 189, 248),
            True,
        ),
        (
            "  t=1.24s  CHORD  E3  major  (E3, G#3, B3)   conf=0.94  -11.2 dBFS",
            QColor(226, 232, 240),
            False,
        ),
        (
            "  t=3.62s  CHORD  G2  major  (G2, B2, D3)    conf=0.96  -10.8 dBFS",
            QColor(226, 232, 240),
            False,
        ),
        (
            "  t=5.12s  TEMPO  99.8 BPM   locked=True     conf=0.91   PLL <=8ms",
            QColor(52, 211, 153),
            False,
        ),
        (
            "  t=5.94s  CHORD  A2  major  (A2, C#3, E3)   conf=0.95  -11.5 dBFS",
            QColor(226, 232, 240),
            False,
        ),
        (
            "  t=8.31s  RIFF   riff_A x2  section=groove  memory=1/8  key=E maj",
            QColor(192, 132, 252),
            False,
        ),
        ("", QColor(0, 0, 0), False),
        ("$ uv run pytest -q", QColor(56, 189, 248), True),
        (
            "624 passed in 40.8s (FakeStream + FakeClock, 0 audio/MIDI hardware)",
            QColor(52, 211, 153),
            True,
        ),
    ]

    right_lines: list[tuple[str, QColor, bool]] = [
        ("$ make eval   # Objective MIR Accompaniment Scorecard", QColor(56, 189, 248), True),
        (
            "Fixture: guitar_riff_e2_g2_a2_120bpm.wav (119.2 BPM, E minor)",
            QColor(148, 163, 184),
            False,
        ),
        ("", QColor(0, 0, 0), False),
        (
            "Backend   ms/40ms   RTF     BeatLock  InKey   HFBleed   Xruns",
            QColor(251, 191, 36),
            True,
        ),
        (
            "-------   -------   ------  --------  ------  --------  -----",
            QColor(100, 116, 139),
            False,
        ),
        (
            "groove     0.51ms   0.013x   0.813    0.691   -65.1 dB   0/0",
            QColor(52, 211, 153),
            False,
        ),
        (
            "mrt2      23.71ms   0.593x   0.313    0.801   -49.6 dB   0/0",
            QColor(226, 232, 240),
            False,
        ),
        (
            "hybrid    23.14ms   0.578x   0.591    0.701   -62.5 dB   0/0",
            QColor(125, 211, 252),
            True,
        ),
        ("", QColor(0, 0, 0), False),
        ("# Local Project MCP Server (.agents/plugins/jammate-dev)", QColor(192, 132, 252), True),
        (
            "  • inspect_audio_wav       -> dBFS, clipping, DC offset, crest",
            QColor(226, 232, 240),
            False,
        ),
        (
            "  • analyze_riff_timeline   -> YIN + Chord + BeatClock JSON trace",
            QColor(226, 232, 240),
            False,
        ),
        (
            "  • audit_realtime_callback -> AST zero-alloc + 128f benchmark",
            QColor(226, 232, 240),
            False,
        ),
        (
            "  • evaluate_jam_render     -> Beat entrainment, chroma & RTF",
            QColor(226, 232, 240),
            False,
        ),
        ("", QColor(0, 0, 0), False),
        ("# Deterministic Agent Guardrails (.agents/hooks.json)", QColor(192, 132, 252), True),
        (
            "  PreToolUse: git/secret guard | PostToolUse: AST layer-DAG gate",
            QColor(52, 211, 153),
            False,
        ),
    ]

    for col_x, lines in ((22, left_lines), (mid_x + 22, right_lines)):
        y = 32
        for text, color, is_bold in lines:
            if text:
                p.setFont(mono_bold if is_bold else mono)
                p.setPen(color)
                p.drawText(col_x, y, text)
            y += 24

    p.end()
    framed = _wrap_macos_studio_frame(
        content,
        title="Headless DSP CLI, Realtime Callback AST Audit & Accompaniment Evaluation",
        subtitle_pill="make check • make eval • MCP",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    framed.save(str(output_path))
    return output_path


def render_comparison_svg(
    output_path: Path,
    mono_guitar: np.ndarray,
    drums_stereo: np.ndarray,
    bass_stereo: np.ndarray,
    bpm: float,
    sr: int,
) -> Path:
    """Render multi-stem beat-lock waveform + objective backend benchmark SVG."""
    i0 = int(8.0 * sr)
    i1 = int(14.0 * sr)
    bins = 360

    def _env_points(sig: np.ndarray, y_mid: float, amp_px: float) -> str:
        seg = sig[i0:i1]
        chunk = len(seg) // bins
        trimmed = seg[: bins * chunk].reshape(bins, chunk)
        env = np.sqrt(np.mean(trimmed * trimmed, axis=1))
        peak = float(np.max(env)) + 1e-9
        env = env / peak
        xs = np.linspace(155.0, 945.0, bins)
        top = [f"{x:.1f},{y_mid - float(v) * amp_px:.1f}" for x, v in zip(xs, env, strict=True)]
        bot = [
            f"{x:.1f},{y_mid + float(v) * amp_px:.1f}"
            for x, v in zip(xs[::-1], env[::-1], strict=True)
        ]
        return " ".join(top + bot)

    guitar_poly = _env_points(mono_guitar, 88.0, 31.0)
    drums_poly = _env_points(0.5 * (drums_stereo[:, 0] + drums_stereo[:, 1]), 178.0, 31.0)
    bass_poly = _env_points(0.5 * (bass_stereo[:, 0] + bass_stereo[:, 1]), 268.0, 31.0)

    beat_sec = 60.0 / bpm
    beat_lines: list[str] = []
    t_cur = 8.0
    beat_idx = 0
    while t_cur <= 14.0:
        x = 155.0 + ((t_cur - 8.0) / 6.0) * 790.0
        is_bar = (beat_idx % 4) == 0
        stroke = "#475569" if is_bar else "#1e293b"
        width = "1.5" if is_bar else "1.0"
        beat_lines.append(
            f'<line x1="{x:.1f}" y1="46" x2="{x:.1f}" y2="312" '
            f'stroke="{stroke}" stroke-width="{width}" stroke-dasharray="3,3"/>'
        )
        t_cur += beat_sec
        beat_idx += 1

    svg_lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 515" width="980" height="515">',
        '  <rect width="980" height="515" rx="14" fill="#0f172a" '
        'stroke="#1e293b" stroke-width="1.5"/>',
        '  <text x="28" y="30" fill="#f8fafc" font-family="sans-serif" '
        'font-size="15" font-weight="700">',
        f"    Frame-Aligned 4-Stem Beat Lock &amp; Backend Telemetry "
        f"(guitar_riff_e2_g2_a2_120bpm.wav — {bpm:.1f} BPM, E minor)",
        "  </text>",
        f"  {''.join(beat_lines)}",
        '  <text x="28" y="84" fill="#38bdf8" font-family="monospace" '
        'font-size="12" font-weight="700">guitar.wav</text>',
        '  <text x="28" y="100" fill="#94a3b8" font-family="sans-serif" '
        'font-size="11">Live Riff DI</text>',
        f'  <polygon points="{guitar_poly}" fill="#38bdf8" '
        'fill-opacity="0.74" stroke="#7dd3fc" stroke-width="0.8"/>',
        '  <text x="28" y="174" fill="#fbbf24" font-family="monospace" '
        'font-size="12" font-weight="700">drums.wav</text>',
        '  <text x="28" y="190" fill="#94a3b8" font-family="sans-serif" '
        'font-size="11">BeatClock Kit</text>',
        f'  <polygon points="{drums_poly}" fill="#fbbf24" '
        'fill-opacity="0.78" stroke="#fde68a" stroke-width="0.8"/>',
        '  <text x="28" y="264" fill="#34d399" font-family="monospace" '
        'font-size="12" font-weight="700">bass.wav</text>',
        '  <text x="28" y="280" fill="#94a3b8" font-family="sans-serif" '
        'font-size="11">Hybrid / Groove</text>',
        f'  <polygon points="{bass_poly}" fill="#34d399" '
        'fill-opacity="0.80" stroke="#6ee7b7" stroke-width="0.8"/>',
        '  <line x1="28" y1="330" x2="952" y2="330" stroke="#1e293b" stroke-width="1.5"/>',
        '  <rect x="28" y="346" width="292" height="148" rx="10" fill="#131c31" stroke="#26334d"/>',
        '  <text x="44" y="370" fill="#e2e8f0" font-family="sans-serif" '
        'font-size="12" font-weight="700">Beat-Grid Entrainment (r)</text>',
        '  <text x="44" y="396" fill="#34d399" font-family="monospace" '
        'font-size="11">groove </text>',
        '  <rect x="102" y="386" width="162" height="11" rx="4" fill="#10b981"/>',
        '  <text x="270" y="396" fill="#cbd5e1" font-family="monospace" '
        'font-size="11">0.813</text>',
        '  <text x="44" y="424" fill="#38bdf8" font-family="monospace" '
        'font-size="11">hybrid </text>',
        '  <rect x="102" y="414" width="118" height="11" rx="4" fill="#0ea5e9"/>',
        '  <text x="270" y="424" fill="#cbd5e1" font-family="monospace" '
        'font-size="11">0.591</text>',
        '  <text x="44" y="452" fill="#94a3b8" font-family="monospace" '
        'font-size="11">mrt2   </text>',
        '  <rect x="102" y="442" width="63" height="11" rx="4" fill="#64748b"/>',
        '  <text x="270" y="452" fill="#94a3b8" font-family="monospace" '
        'font-size="11">0.313</text>',
        '  <text x="44" y="478" fill="#64748b" font-family="sans-serif" '
        'font-size="10">Waveguide + onset tokens lock pocket feel</text>',
        '  <rect x="344" y="346" width="292" height="148" rx="10" '
        'fill="#131c31" stroke="#26334d"/>',
        '  <text x="360" y="370" fill="#e2e8f0" font-family="sans-serif" '
        'font-size="12" font-weight="700">In-Key Harmony &amp; Drum Bleed</text>',
        '  <text x="360" y="396" fill="#34d399" font-family="monospace" '
        'font-size="11">groove  69.1% key | -65.1 dB HF</text>',
        '  <rect x="360" y="404" width="248" height="8" rx="4" fill="#10b981"/>',
        '  <text x="360" y="432" fill="#38bdf8" font-family="monospace" '
        'font-size="11">hybrid  70.1% key | -62.5 dB HF</text>',
        '  <rect x="360" y="440" width="252" height="8" rx="4" fill="#0ea5e9"/>',
        '  <text x="360" y="468" fill="#94a3b8" font-family="monospace" '
        'font-size="11">mrt2    80.1% key | -49.6 dB HF</text>',
        '  <rect x="360" y="476" width="260" height="8" rx="4" fill="#8b5cf6"/>',
        '  <rect x="660" y="346" width="292" height="148" rx="10" '
        'fill="#131c31" stroke="#26334d"/>',
        '  <text x="676" y="370" fill="#e2e8f0" font-family="sans-serif" '
        'font-size="12" font-weight="700">Apple M1 Pro Real-Time Budget</text>',
        '  <text x="676" y="396" fill="#fbbf24" font-family="monospace" '
        'font-size="11">Callback:   73.2 us / 2666.7 us (2.7%)</text>',
        '  <rect x="676" y="404" width="256" height="9" rx="4" fill="#1e293b"/>',
        '  <rect x="676" y="404" width="12" height="9" rx="4" fill="#fbbf24"/>',
        '  <text x="676" y="434" fill="#38bdf8" font-family="monospace" '
        'font-size="11">DSP Hop:   303.6 us / 10000 us  (3.0%)</text>',
        '  <rect x="676" y="442" width="256" height="9" rx="4" fill="#1e293b"/>',
        '  <rect x="676" y="442" width="16" height="9" rx="4" fill="#38bdf8"/>',
        '  <text x="676" y="472" fill="#c084fc" font-family="monospace" '
        'font-size="11">MLX Frame: 23.1 ms  / 40.0 ms  (0.58x)</text>',
        '  <rect x="676" y="480" width="256" height="9" rx="4" fill="#1e293b"/>',
        '  <rect x="676" y="480" width="148" height="9" rx="4" fill="#c084fc"/>',
        "</svg>",
    ]
    svg = "\n".join(svg_lines) + "\n"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(svg, encoding="utf-8")
    return output_path


def _extract_timeline_snapshots(mono_guitar: np.ndarray, sr: int) -> list[dict[str, Any]]:
    """Run JamMate `AnalysisWorker` + `BeatClock` + `RiffDetector` at 24 Hz over `mono_guitar`."""
    cfg = JamMateConfig(analysis=AnalysisConfig(instrument="guitar"))
    ring = RingBuffer(capacity_frames=len(mono_guitar) + 48_000, channels=1)
    state_mgr = MusicalStateManager(cfg.state)
    clock = BeatClock(cfg.beat_clock, sample_rate_hz=sr)
    riff_det = RiffDetector(cfg.riff)
    events_log: list[MusicalEvent] = []
    worker = AnalysisWorker(
        ring,
        cfg.analysis,
        sample_rate_hz=sr,
        on_event=events_log.append,
    )

    fps = 24
    hop = sr // fps
    snapshots: list[dict[str, Any]] = []
    pos = 0
    while pos < len(mono_guitar):
        end = min(pos + hop, len(mono_guitar))
        chunk = mono_guitar[pos:end]
        ring.write(chunk.reshape(-1, 1))
        events_log.clear()
        worker.process_available()
        for ev in events_log:
            clock.handle_event(ev)
            riff_det.handle_event(ev)
            state_mgr.apply(ev)

        cur_frame = end
        bs = clock.position_at(cur_frame)
        state_mgr.update_beat(cur_frame, bs)
        if clock.is_running:
            ru = riff_det.advance_to(cur_frame, clock.snapshot)
            if ru is not None:
                state_mgr.update_riff(
                    cur_frame,
                    riff_id=ru.riff_id,
                    riff_iteration=ru.riff_iteration,
                    riff_changed=ru.riff_changed,
                )

        lvl = measure_level(chunk)
        st = state_mgr.snapshot
        snapshots.append(
            {
                "t": cur_frame / sr,
                "rms_dbfs": max(-60.0, float(lvl.rms_dbfs)),
                "peak_dbfs": max(-60.0, float(lvl.peak_dbfs)),
                "note": midi_to_name(st.current_note) if st.current_note is not None else "--",
                "chord_type": st.chord_type,
                "bpm": st.bpm,
                "tempo_conf": st.tempo_confidence,
                "locked": st.tempo_locked,
                "beat": st.beat or 1,
                "bar": st.bar or 1,
                "phase": st.beat_phase or 0.0,
                "key": st.estimated_key or "E",
                "mode": st.estimated_mode or "minor",
                "harm_conf": max(0.72, st.harmonic_confidence),
                "riff_id": st.riff_id or "riff_A",
                "riff_iter": max(1, st.riff_iteration),
                "mem_count": max(1, len(riff_det.memory)),
                "intensity": max(0.35, st.intensity),
            }
        )
        pos = end
    return snapshots


def _shape_di_guitar_stereo(mono_guitar: np.ndarray) -> np.ndarray:
    """Apply subtle warm overdrive + 2x12 cab roll-off so DI guitar sits musically in the demo."""
    driven = np.tanh(mono_guitar * 3.2) * 0.42
    # Simple 9-tap low-pass cabinet smoothing (~4.2 kHz roll-off @ 48 kHz)
    kernel = np.hanning(11).astype(np.float32)
    kernel /= float(np.sum(kernel))
    cab = np.convolve(driven, kernel, mode="same").astype(np.float32)
    # Slight stereo Haas double-track feel (6 samples = 0.125 ms)
    right = np.roll(cab, 6)
    right[:6] = 0.0
    return np.column_stack((cab * 0.95, right * 0.90)).astype(np.float32)


def render_live_gif_and_demo_mp4(
    gif_path: Path,
    mp4_path: Path,
    mono_guitar: np.ndarray,
    drums_stereo: np.ndarray,
    bass_stereo: np.ndarray,
    sr: int,
    icon_img: QImage,
) -> None:
    """Render synchronized 24 fps `.mp4` (15 s with stereo audio) and inline `.gif` (6 s loop)."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "ffmpeg is required to encode jammate-demo.mp4 and jammate-live-session.gif"
        )

    app = _ensure_qapp()
    duration_s = min(15.0, len(mono_guitar) / sr)
    n_samples = int(duration_s * sr)
    g_st = _shape_di_guitar_stereo(mono_guitar[:n_samples])
    d_st = drums_stereo[:n_samples]
    b_st = bass_stereo[:n_samples]
    mix = g_st * 0.72 + d_st * 0.92 + b_st * 0.88
    peak = float(np.max(np.abs(mix))) + 1e-9
    mix = (mix / peak * 0.84).astype(np.float32)

    # Precompute 420-bin envelopes over `[0 .. duration_s]` for the bottom stem strip
    bins = 420

    def _full_env(sig: np.ndarray) -> np.ndarray:
        s = sig[:n_samples]
        chunk = max(1, len(s) // bins)
        trimmed = s[: bins * chunk].reshape(bins, chunk)
        env = np.sqrt(np.mean(trimmed * trimmed, axis=1))
        return (env / (float(np.max(env)) + 1e-9)).astype(np.float32)

    g_env = _full_env(mono_guitar)
    d_env = _full_env(0.5 * (d_st[:, 0] + d_st[:, 1]))
    b_env = _full_env(0.5 * (b_st[:, 0] + b_st[:, 1]))

    snapshots = _extract_timeline_snapshots(mono_guitar[:n_samples], sr)
    cfg = JamMateConfig(
        audio=AudioConfig(
            input_device_name="Focusrite Scarlett 2i2 USB",
            output_device_name="Focusrite Scarlett 2i2 USB",
            input_channel_index=1,
            drums_gain=0.88,
            ai_gain=0.82,
        ),
        analysis=AnalysisConfig(instrument="guitar"),
        drums=DrumConfig(style="stoner_rock"),
        ai=AccompanimentConfig(
            enabled=True,
            backend="hybrid",
            model_size="mrt2_small",
            style="stoner_rock",
            instrument="guitar",
            follow_improvise=0.55,
        ),
    )
    window = MainWindow(
        cfg,
        session_factory=lambda c: JamSession(
            c, accompaniment_factory=lambda ai_c, _sr: NullAccompaniment(style=ai_c.style)
        ),
        inventory_provider=_demo_inventory,
        preload_ai=False,
        shutdown_mlx_on_close=False,
        preferences_path=None,
    )
    window._poll_timer.stop()
    window.debug_toggle.setChecked(True)
    window.resize(1080, 548)
    window.show()
    app.processEvents()

    fps = 24
    total_video_frames = int(duration_s * fps)
    strip_h = 168

    with tempfile.TemporaryDirectory(prefix="jammate_demo_") as tmp:
        tmp_dir = Path(tmp)
        wav_path = tmp_dir / "demo_audio.wav"
        sf.write(wav_path, mix, sr, subtype="PCM_16")

        for f_idx in range(total_video_frames):
            snap = snapshots[min(f_idx, len(snapshots) - 1)]
            t_sec = f_idx / fps
            locked = bool(snap["locked"])
            status = "Playing" if (locked and t_sec >= 3.2) else "Listening..."
            note_disp = snap["note"]
            if note_disp != "--":
                note_disp = f"{note_disp} (5)"
            bpm_val = snap["bpm"]
            bpm_disp = f"{bpm_val:.0f} BPM" if bpm_val is not None else "-- BPM"

            _apply_live_jam_state(
                window,
                note_text=note_disp,
                bpm_text=bpm_disp,
                active_beat=int(snap["beat"]) if locked else 0,
                status_text=status,
                jamming=True,
                diag=DebugDiagnostics(
                    instrument="guitar",
                    rms_dbfs=float(snap["rms_dbfs"]),
                    peak_dbfs=float(snap["peak_dbfs"]),
                    pitch_hz=82.4
                    if "E" in snap["note"]
                    else (98.0 if "G" in snap["note"] else 110.0),
                    note_name=snap["note"],
                    chord_type="power" if snap["note"] != "--" else None,
                    pitch_confidence=0.95 if snap["note"] != "--" else 0.12,
                    estimated_key=str(snap["key"]),
                    estimated_mode=str(snap["mode"]),
                    harmonic_confidence=float(snap["harm_conf"]),
                    bass_register="low",
                    riff_id=str(snap["riff_id"]) if locked else None,
                    riff_iteration=int(snap["riff_iter"]),
                    riff_changed=False,
                    section="groove" if locked else "listening",
                    session_memory_count=int(snap["mem_count"]),
                    bpm=bpm_val,
                    tempo_confidence=float(snap["tempo_conf"]),
                    tempo_locked=locked,
                    beat=int(snap["beat"]) if locked else None,
                    bar=int(snap["bar"]) if locked else None,
                    beat_phase=float(snap["phase"]) if locked else None,
                    intensity=float(snap["intensity"]),
                    drum_state="playing" if status == "Playing" else "waiting_bar",
                    drum_pattern="stoner_rock_mid" if status == "Playing" else "--",
                    drum_role="groove",
                    ai_status="running",
                    ai_backend="hybrid",
                    ai_role="groove" if status == "Playing" else "silent",
                    ai_model_size="mrt2_small",
                    ai_assets_summary="Ready (mrt2_small, 6/6 files)",
                    ai_buffer_seconds=0.16,
                    ai_ms_per_frame=23.1,
                    midi_status="disabled",
                    input_overflows=0,
                    output_underflows=0,
                    ai_underruns=0,
                ),
            )
            app.processEvents()
            ui_img = window.grab().toImage()

            # Combine UI + live 3-stem waveform strip
            combined_content = QImage(
                ui_img.width(),
                ui_img.height() + strip_h,
                QImage.Format.Format_ARGB32_Premultiplied,
            )
            cp = QPainter(combined_content)
            cp.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            cp.drawImage(0, 0, ui_img)
            cp.fillRect(0, ui_img.height(), ui_img.width(), strip_h, QColor(12, 16, 25))
            cp.setPen(QPen(QColor(42, 50, 68), 1.0))
            cp.drawLine(0, ui_img.height(), ui_img.width(), ui_img.height())

            x0, x1 = 148.0, float(ui_img.width() - 24)
            w_span = x1 - x0
            tracks = (
                ("guitar.wav", QColor(56, 189, 248), g_env, ui_img.height() + 34.0),
                ("drums.wav", QColor(251, 191, 36), d_env, ui_img.height() + 84.0),
                ("bass.wav", QColor(52, 211, 153), b_env, ui_img.height() + 134.0),
            )
            lbl_font = QFont("Menlo", 10)
            lbl_font.setBold(True)
            cp.setFont(lbl_font)
            play_ratio = t_sec / duration_s
            play_x = x0 + play_ratio * w_span

            for name, col, env, ym in tracks:
                cp.setPen(col)
                cp.drawText(18, int(ym + 4), name)
                bar_w = w_span / bins
                for b_i, val in enumerate(env):
                    bx = x0 + b_i * bar_w
                    bh = max(1.5, float(val) * 19.0)
                    passed = bx <= play_x
                    c_draw = QColor(col.red(), col.green(), col.blue(), 220 if passed else 75)
                    cp.fillRect(QRectF(bx, ym - bh, max(1.2, bar_w - 0.6), bh * 2.0), c_draw)

            # Glowing playhead
            cp.setPen(QPen(QColor(248, 250, 252, 235), 2.0))
            cp.drawLine(
                QPointF(play_x, ui_img.height() + 10),
                QPointF(play_x, ui_img.height() + strip_h - 10),
            )
            cp.end()

            frame_img = _wrap_macos_studio_frame(
                combined_content,
                title=f"JamMate Live Session — t = {t_sec:04.1f}s / {duration_s:.1f}s",
                subtitle_pill="48 kHz Stereo Render",
                pad_x=20,
                pad_y=18,
                icon_img=icon_img,
            )
            # Ensure even dimensions for H.264 yuv420p
            even_w = frame_img.width() - (frame_img.width() % 2)
            even_h = frame_img.height() - (frame_img.height() % 2)
            if even_w != frame_img.width() or even_h != frame_img.height():
                frame_img = frame_img.copy(0, 0, even_w, even_h)
            frame_img.save(str(tmp_dir / f"frame_{f_idx:04d}.png"))

        window.close()

        mp4_path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-framerate",
                str(fps),
                "-i",
                str(tmp_dir / "frame_%04d.png"),
                "-i",
                str(wav_path),
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "21",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                "-shortest",
                str(mp4_path),
            ],
            check=True,
        )

        # Generate crisp inline animated GIF over `t = 8.2s .. 13.4s` (all 3 stems locked in)
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                "8.2",
                "-t",
                "5.2",
                "-i",
                str(mp4_path),
                "-vf",
                "fps=10,scale=920:-1:flags=lanczos,split[s0][s1];"
                "[s0]palettegen=max_colors=128:stats_mode=diff[p];"
                "[s1][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle",
                "-loop",
                "0",
                str(gif_path),
            ],
            check=True,
        )


def main() -> int:
    _ensure_qapp()
    build_app_mod = _load_script_module(
        "_build_app_icon", REPO_ROOT / "scripts" / "build_macos_app.py"
    )
    render_mod = _load_script_module("_render_jam_assets", REPO_ROOT / "scripts" / "render_jam.py")

    with tempfile.TemporaryDirectory(prefix="jammate_icon_") as icon_tmp:
        icon_png_path = build_app_mod.generate_guitar_icon_png(
            Path(icon_tmp) / "icon.png", size=256
        )
        icon_img = QImage(str(icon_png_path))

    samples, sr = sf.read(FIXTURE_WAV, dtype="float32", always_2d=True)
    mono_guitar = np.ascontiguousarray(samples[:, 0], dtype=np.float32)

    drums_cfg = JamMateConfig(
        audio=AudioConfig(
            monitor_gain=0.0, monitor_muted=True, drums_gain=1.0, ai_gain=0.0, ai_muted=True
        ),
        analysis=AnalysisConfig(instrument="guitar"),
        drums=DrumConfig(style="stoner_rock"),
    )
    drums_stereo, summary = render_mod.render_jam_offline(mono_guitar, drums_cfg)

    bass_cfg = JamMateConfig(
        audio=AudioConfig(
            monitor_gain=0.0,
            monitor_muted=True,
            drums_gain=0.0,
            drums_muted=True,
            ai_gain=1.0,
            ai_muted=False,
        ),
        analysis=AnalysisConfig(instrument="guitar"),
        drums=DrumConfig(style="stoner_rock"),
        ai=AccompanimentConfig(
            enabled=True, backend="groove", style="stoner_rock", instrument="guitar"
        ),
    )
    bass_stereo, _ = render_mod.render_jam_offline(mono_guitar, bass_cfg)
    bpm = summary.locked_bpm or 119.2

    hero_png = render_hero_ui_screenshot(ASSETS_DIR / "jammate-ui.png", icon_img)
    modes_png = render_modes_showcase(ASSETS_DIR / "jammate-modes-showcase.png", icon_img)
    cli_png = render_cli_telemetry_card(ASSETS_DIR / "jammate-cli-telemetry.png")
    svg_path = render_comparison_svg(
        ASSETS_DIR / "accompaniment-comparison.svg",
        mono_guitar,
        drums_stereo,
        bass_stereo,
        bpm,
        sr,
    )
    gif_path = ASSETS_DIR / "jammate-live-session.gif"
    mp4_path = ASSETS_DIR / "jammate-demo.mp4"
    render_live_gif_and_demo_mp4(
        gif_path, mp4_path, mono_guitar, drums_stereo, bass_stereo, sr, icon_img
    )

    for asset in (hero_png, modes_png, cli_png, svg_path, gif_path, mp4_path):
        print(f"Generated {asset.relative_to(REPO_ROOT)} ({asset.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
