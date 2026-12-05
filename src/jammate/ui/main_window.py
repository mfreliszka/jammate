"""Main desktop window for JamMate."""

from __future__ import annotations

import contextlib
import logging
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QCloseEvent, QDesktopServices, QFont, QIcon
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from jammate import APP_DISPLAY_NAME
from jammate.ai.base import AccompanimentStatus
from jammate.ai.mrt import (
    default_mrt2_system_factory,
    format_missing_model_guidance,
    shutdown_mlx_runtime,
)
from jammate.analysis.notes import format_note_or_chord
from jammate.audio.devices import DeviceInventory, query_inventory, refresh_inventory
from jammate.config import (
    ACCOMPANIMENT_BACKEND_LABELS,
    DEFAULT_PREFERENCES_PATH,
    INSTRUMENT_LABELS,
    METER_BEATS_PER_BAR,
    METER_LABELS,
    MODEL_SIZE_LABELS,
    AccompanimentBackend,
    Instrument,
    JamMateConfig,
    MeterName,
    ModelSize,
    StyleFamily,
    UserPreferences,
    load_preferences,
    save_preferences,
)
from jammate.drums.engine import DrummerState
from jammate.midi.input import list_midi_inputs
from jammate.music.events import PlayingState
from jammate.music.overrides import (
    KEY_OVERRIDE_OPTIONS,
    TapTempoTracker,
    validate_manual_key,
)
from jammate.music.state import MusicalState
from jammate.music.styles import STYLE_PRESETS
from jammate.session import JamSession
from jammate.ui.debug_panel import DebugDiagnostics, DebugPanel
from jammate.updater import (
    AppUpdateController,
    UpdateStateSnapshot,
    UpdateStatus,
    ensure_fresh_adhoc_mic_permission,
)

logger = logging.getLogger(__name__)

UI_POLL_INTERVAL_MS = 33  # ~30 Hz
SLIDER_SCALE = 100  # 0..200 slider -> 0.0..2.0 gain; 0..100 slider -> 0.0..1.0 follow/improvise
MAX_BEAT_DOTS = 6

DEFAULT_ICON_CANDIDATES: tuple[Path, ...] = (
    Path(__file__).resolve().parents[2] / "packaging" / "JamMate.icns",
    Path(__file__).resolve().parents[1] / "JamMate.icns",
    Path(__file__).resolve().parents[2] / "assets" / "icon" / "jammate_icon.png",
    Path(__file__).resolve().parents[1] / "assets" / "icon" / "jammate_icon.png",
)


def resolve_app_icon_path() -> Path | None:
    """Return the first existing application icon path (`.icns` or `.png`), or `None`."""
    for candidate in DEFAULT_ICON_CANDIDATES:
        if candidate.is_file():
            return candidate
    return None


type SessionFactory = Callable[[JamMateConfig], JamSession]
type InventoryProvider = Callable[[], DeviceInventory]
type MidiInventoryProvider = Callable[[], list[str]]
type ModelWarmupFn = Callable[[str], Any]


def format_plain_status(
    *,
    session: JamSession | None,
    warming_up: bool,
    warmup_failed: bool,
    last_error: str | None,
) -> str:
    """Derive the musician-facing plain-language status string."""
    if last_error is not None:
        return f"Audio error: {last_error}"
    if session is None or not session.is_running:
        if warming_up:
            return "Loading AI model..."
        if warmup_failed:
            return "Ready (AI unavailable)"
        return "Ready"

    state = session.state
    ai_status = session.ai.status
    ai_unavail_suffix = (
        " (AI unavailable)"
        if (
            not session.engine.processor.ai_muted
            and ai_status in (AccompanimentStatus.UNAVAILABLE, AccompanimentStatus.FAILED)
        )
        else ""
    )
    drummer_state = session.drums.drummer_state
    if drummer_state in (DrummerState.PLAYING, DrummerState.HOLDING):
        return f"Playing{ai_unavail_suffix}"
    if drummer_state == DrummerState.WAITING_FOR_BAR:
        return f"Joining on next bar...{ai_unavail_suffix}"
    if state.playing_state in (PlayingState.PLAYING, PlayingState.SUSTAINING):
        return f"Listening...{ai_unavail_suffix}"
    return f"Listening...{ai_unavail_suffix}"


class MainWindow(QMainWindow):
    """Simple musician-facing jam window with toggleable developer diagnostics."""

    def __init__(
        self,
        config: JamMateConfig | None = None,
        *,
        session_factory: SessionFactory = JamSession,
        inventory_provider: InventoryProvider = query_inventory,
        refresh_inventory_provider: InventoryProvider | None = None,
        midi_inventory_provider: MidiInventoryProvider = list_midi_inputs,
        warmup_fn: ModelWarmupFn | None = default_mrt2_system_factory,
        preload_ai: bool = True,
        shutdown_mlx_on_close: bool = True,
        preferences_path: Path | None = None,
        folder_opener: Callable[[Path], None] | None = None,
        update_controller: AppUpdateController | None = None,
        auto_check_updates: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        base_config = config or JamMateConfig()
        self._preferences_path = preferences_path
        if preferences_path is not None and preferences_path.is_file():
            prefs = load_preferences(preferences_path)
            base_config = prefs.apply_to_config(base_config)
        self._base_config = base_config
        self._session_factory = session_factory
        self._inventory_provider = inventory_provider
        if refresh_inventory_provider is not None:
            self._refresh_inventory_provider = refresh_inventory_provider
        elif inventory_provider is query_inventory:
            self._refresh_inventory_provider = refresh_inventory
        else:
            self._refresh_inventory_provider = inventory_provider
        self._midi_inventory_provider = midi_inventory_provider
        self._warmup_fn = warmup_fn
        self._preload_ai = preload_ai
        self._shutdown_mlx_on_close = shutdown_mlx_on_close
        self._folder_opener = folder_opener
        self._last_recorded_path: Path | None = None
        self._last_inventory: DeviceInventory | None = None
        self._last_selected_input_max_channels: int = 1

        self._session: JamSession | None = None
        self._last_error: str | None = None
        self._warming_up = False
        self._warmup_failed = False
        self._warmup_notice: str | None = None
        self._warmup_thread: threading.Thread | None = None
        self._update_controller = update_controller or AppUpdateController()
        self._restarting_for_update = False
        self._tap_tracker = TapTempoTracker(
            min_bpm=self._base_config.analysis.tempo.min_bpm,
            max_bpm=self._base_config.analysis.tempo.max_bpm,
        )

        self.setWindowTitle(APP_DISPLAY_NAME)
        self.setMinimumWidth(460)
        icon_path = resolve_app_icon_path()
        if icon_path is not None:
            self.setWindowIcon(QIcon(str(icon_path)))

        central = QWidget(self)
        self.setCentralWidget(central)
        # Top-level horizontal split: controls on the left, DebugPanel on the right
        self.main_hbox = QHBoxLayout(central)
        self.main_hbox.setContentsMargins(16, 16, 16, 16)
        self.main_hbox.setSpacing(16)

        self.controls_panel = QWidget(central)
        root_layout = QVBoxLayout(self.controls_panel)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(12)
        self.main_hbox.addWidget(self.controls_panel, stretch=1)

        # Title + version + update button + plain-language status header
        header_layout = QHBoxLayout()
        self.title_label = QLabel(APP_DISPLAY_NAME)
        title_font = QFont()
        title_font.setPointSize(18)
        title_font.setBold(True)
        self.title_label.setFont(title_font)
        self.version_label = QLabel(f"v{self._update_controller.snapshot.current_version}")
        self.version_label.setStyleSheet("color: #94a3b8; font-size: 12px;")
        self.update_button = QPushButton("Check Update")
        self.update_button.setToolTip(
            f"Check GitHub Releases for a newer version of {APP_DISPLAY_NAME}"
        )
        self.update_button.clicked.connect(self._on_update_button_clicked)
        self.status_label = QLabel("Ready")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        header_layout.addWidget(self.title_label)
        header_layout.addWidget(self.version_label)
        header_layout.addStretch(1)
        header_layout.addWidget(self.update_button)
        header_layout.addWidget(self.status_label)
        root_layout.addLayout(header_layout)

        # Model warmup progress bar (visible only during background model warmup)
        self.warmup_progress = QProgressBar()
        self.warmup_progress.setRange(0, 0)
        self.warmup_progress.setTextVisible(False)
        self.warmup_progress.setFixedHeight(6)
        self.warmup_progress.setVisible(False)
        root_layout.addWidget(self.warmup_progress)

        # Device selectors + dynamic Input Channel + Refresh button.
        # `midi_combo` is kept hidden off-layout so `MIDI In` does not clutter the UI.
        device_grid = QGridLayout()
        device_grid.setHorizontalSpacing(10)
        device_grid.setVerticalSpacing(6)
        self.input_combo = QComboBox()
        self.input_channel_combo = QComboBox()
        self.input_channel_combo.setToolTip(
            "Select which input jack on your audio interface your guitar or bass is plugged into:\n"
            "• Channel 1: Instrument plugged into Input 1 (left/first jack).\n"
            "• Channel 2: Instrument plugged into Input 2 (right/second jack).\n"
            "• All Channels (Sum): Listens to all input channels at once — handy if you're not "
            "sure which jack is active."
        )
        self.output_combo = QComboBox()
        self.midi_combo = QComboBox(self)
        self.midi_combo.setVisible(False)
        self.refresh_devices_button = QPushButton("Refresh")
        self.refresh_devices_button.setToolTip("Rescan connected input and output audio devices")
        self.refresh_devices_button.clicked.connect(self.refresh_devices)
        device_grid.addWidget(QLabel("Input"), 0, 0)
        device_grid.addWidget(self.input_combo, 0, 1)
        device_grid.addWidget(QLabel("Input Channel"), 1, 0)
        device_grid.addWidget(self.input_channel_combo, 1, 1)
        device_grid.addWidget(QLabel("Output"), 2, 0)
        device_grid.addWidget(self.output_combo, 2, 1)
        device_grid.addWidget(self.refresh_devices_button, 0, 2, 3, 1)
        device_grid.setColumnStretch(1, 1)
        root_layout.addLayout(device_grid)
        self._populate_devices()
        self.input_combo.currentIndexChanged.connect(self._on_input_device_changed)
        self.input_channel_combo.currentIndexChanged.connect(self._on_input_channel_changed)
        self.output_combo.currentIndexChanged.connect(self._on_device_changed)
        self.midi_combo.currentIndexChanged.connect(self._on_device_changed)

        # Instrument selector (Electric Guitar / Bass Guitar)
        instrument_row = QHBoxLayout()
        instrument_row.addWidget(QLabel("Instrument"))
        self.instrument_combo = QComboBox()
        for inst_key, inst_label in INSTRUMENT_LABELS.items():
            self.instrument_combo.addItem(inst_label, userData=inst_key)
        initial_inst_idx = self.instrument_combo.findData(self._base_config.analysis.instrument)
        if initial_inst_idx >= 0:
            self.instrument_combo.setCurrentIndex(initial_inst_idx)
        self.instrument_combo.currentIndexChanged.connect(self._on_instrument_changed)
        instrument_row.addWidget(self.instrument_combo, stretch=1)
        root_layout.addLayout(instrument_row)

        # Detected Note, BPM, and dynamic beat indicator
        detected_layout = QHBoxLayout()
        self.note_label = QLabel("--")
        note_font = QFont()
        note_font.setPointSize(28)
        note_font.setBold(True)
        self.note_label.setFont(note_font)

        self.bpm_label = QLabel("-- BPM")
        bpm_font = QFont()
        bpm_font.setPointSize(20)
        bpm_font.setBold(True)
        self.bpm_label.setFont(bpm_font)
        self.bpm_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        detected_layout.addWidget(self.note_label)
        detected_layout.addStretch(1)
        detected_layout.addWidget(self.bpm_label)
        root_layout.addLayout(detected_layout)

        beat_row = QHBoxLayout()
        self._all_beat_dots: list[QLabel] = []
        dot_font = QFont()
        dot_font.setPointSize(14)
        dot_font.setBold(True)
        for beat_num in range(1, MAX_BEAT_DOTS + 1):
            dot = QLabel(f"o {beat_num}")
            dot.setFont(dot_font)
            dot.setAlignment(Qt.AlignmentFlag.AlignCenter)
            dot.setMinimumHeight(34)
            self._style_beat_dot(dot, active=False)
            self._all_beat_dots.append(dot)
            beat_row.addWidget(dot)
        root_layout.addLayout(beat_row)

        # Manual escape hatches & Groove / Beats controls
        override_row = QHBoxLayout()
        initial_manual_bpm = self._base_config.analysis.tempo.manual_bpm
        self.auto_bpm_checkbox = QCheckBox("Auto BPM")
        self.auto_bpm_checkbox.setChecked(initial_manual_bpm is None)
        self.auto_bpm_checkbox.toggled.connect(self._on_auto_bpm_toggled)

        self.manual_bpm_spinbox = QSpinBox()
        self.manual_bpm_spinbox.setRange(
            round(self._base_config.analysis.tempo.min_bpm),
            round(self._base_config.analysis.tempo.max_bpm),
        )
        self.manual_bpm_spinbox.setSuffix(" BPM")
        self.manual_bpm_spinbox.setValue(
            round(
                initial_manual_bpm
                if initial_manual_bpm is not None
                else self._base_config.analysis.tempo.preferred_bpm
            )
        )
        self.manual_bpm_spinbox.setEnabled(initial_manual_bpm is not None)
        self.manual_bpm_spinbox.valueChanged.connect(self._on_manual_bpm_changed)

        self.tap_tempo_button = QPushButton("Tap")
        self.tap_tempo_button.setToolTip("Tap 2-4 times in rhythm to set manual BPM")
        self.tap_tempo_button.clicked.connect(self._on_tap_tempo_clicked)

        override_row.addWidget(self.auto_bpm_checkbox)
        override_row.addWidget(self.manual_bpm_spinbox)
        override_row.addWidget(self.tap_tempo_button)
        override_row.addStretch(1)
        root_layout.addLayout(override_row)

        context_row = QHBoxLayout()
        self.groove_label = QLabel("Groove")
        groove_tooltip = (
            "How many beats are in each bar of the drum groove:\n"
            "• 4 Beats — Standard (4/4): used by 95% of rock, blues, funk, shoegaze, and metal "
            "songs. Keep this selected if you are unsure!\n"
            "• 3 Beats — Waltz (3/4): a swaying 1-2-3 feel.\n"
            "• 6 Beats — Slow Blues / Ballad (6/8): a rolling 6-count feel (1-2-3-4-5-6)."
        )
        self.groove_label.setToolTip(groove_tooltip)
        context_row.addWidget(self.groove_label)
        self.meter_combo = QComboBox()
        self.groove_combo = self.meter_combo
        self.meter_combo.setToolTip(groove_tooltip)
        for meter_key, meter_label in METER_LABELS.items():
            self.meter_combo.addItem(meter_label, userData=meter_key)
        initial_meter_idx = self.meter_combo.findData(self._base_config.beat_clock.meter)
        if initial_meter_idx >= 0:
            self.meter_combo.setCurrentIndex(initial_meter_idx)
        self.meter_combo.currentIndexChanged.connect(self._on_meter_changed)
        context_row.addWidget(self.meter_combo)

        context_row.addWidget(QLabel("Key"))
        self.key_override_combo = QComboBox()
        for key_label, key_value in KEY_OVERRIDE_OPTIONS:
            self.key_override_combo.addItem(key_label, userData=key_value)
        initial_key = validate_manual_key(self._base_config.analysis.key.manual_key)
        if initial_key is not None:
            initial_key_idx = self.key_override_combo.findData(initial_key)
            if initial_key_idx >= 0:
                self.key_override_combo.setCurrentIndex(initial_key_idx)
        self.key_override_combo.currentIndexChanged.connect(self._on_key_override_changed)
        context_row.addWidget(self.key_override_combo, stretch=1)

        self.reset_context_button = QPushButton("Reset Context")
        self.reset_context_button.setToolTip(
            "Reset tempo lock, BeatClock, key estimate, and riff memory without stopping audio"
        )
        self.reset_context_button.clicked.connect(self.reset_musical_context)
        context_row.addWidget(self.reset_context_button)
        root_layout.addLayout(context_row)

        self._sync_beat_dots_visibility()

        # Style selector + AI Engine + AI Model quality selectors
        style_row = QHBoxLayout()
        style_row.addWidget(QLabel("Style"))
        self.style_combo = QComboBox()
        for preset in STYLE_PRESETS.values():
            self.style_combo.addItem(preset.label, userData=preset.name)
        initial_style_idx = self.style_combo.findData(self._base_config.drums.style)
        if initial_style_idx >= 0:
            self.style_combo.setCurrentIndex(initial_style_idx)
        self.style_combo.currentIndexChanged.connect(self._on_style_changed)
        style_row.addWidget(self.style_combo, stretch=1)

        style_row.addWidget(QLabel("AI Engine"))
        self.ai_backend_combo = QComboBox()
        self.ai_backend_combo.setToolTip(
            "Select how JamMate generates Bass / Rhythm Guitar accompaniment:\n"
            "• Hybrid (Recommended): Tight BeatClock-locked physical-modeling groove blended with "
            "Magenta RT2 neural texture (auto-falls back to Groove Synth if weights are missing).\n"
            "• Groove Synth: Instant zero-setup physical-modeling Bass/Guitar (no download).\n"
            "• Magenta RT2 Neural: Pure MLX 25 Hz codec streaming."
        )
        for backend_key, backend_label in ACCOMPANIMENT_BACKEND_LABELS.items():
            self.ai_backend_combo.addItem(backend_label, userData=backend_key)
        initial_backend_idx = self.ai_backend_combo.findData(self._base_config.ai.backend)
        if initial_backend_idx >= 0:
            self.ai_backend_combo.setCurrentIndex(initial_backend_idx)
        self.ai_backend_combo.currentIndexChanged.connect(self._on_ai_backend_changed)
        style_row.addWidget(self.ai_backend_combo, stretch=1)

        style_row.addWidget(QLabel("AI Model"))
        self.model_size_combo = QComboBox()
        for size_key, size_label in MODEL_SIZE_LABELS.items():
            self.model_size_combo.addItem(size_label, userData=size_key)
        initial_model_idx = self.model_size_combo.findData(self._base_config.ai.model_size)
        if initial_model_idx >= 0:
            self.model_size_combo.setCurrentIndex(initial_model_idx)
        self.model_size_combo.currentIndexChanged.connect(self._on_model_size_changed)
        style_row.addWidget(self.model_size_combo, stretch=1)
        root_layout.addLayout(style_row)

        # Actionable guidance banner when neural model weights are missing or RTF is high
        self.ai_notice_label = QLabel("")
        self.ai_notice_label.setWordWrap(True)
        self.ai_notice_label.setStyleSheet(
            "background-color: rgba(245, 158, 11, 36); "
            "border: 1px solid rgba(245, 158, 11, 120); "
            "border-radius: 7px; padding: 6px 10px; color: #fde68a; font-size: 12px;"
        )
        self.ai_notice_label.setVisible(False)
        root_layout.addWidget(self.ai_notice_label)
        self._sync_ai_backend_controls()

        # Band Mixer — Volume: Drums, Bass (AI), and Guitar (AI) rows
        self.mixer_header_label = QLabel("Band Mixer — Volume")
        mixer_header_font = QFont()
        mixer_header_font.setBold(True)
        self.mixer_header_label.setFont(mixer_header_font)
        root_layout.addWidget(self.mixer_header_label)

        mix_grid = QGridLayout()
        mix_grid.setHorizontalSpacing(10)
        mix_grid.setVerticalSpacing(8)

        initial_drums_pct = round(self._base_config.audio.drums_gain * SLIDER_SCALE)
        self.drums_toggle = QPushButton()
        self.drums_toggle.setCheckable(True)
        self.drums_toggle.setChecked(not self._base_config.audio.drums_muted)
        self._sync_toggle_text(self.drums_toggle)
        self.drums_toggle.toggled.connect(self._on_drums_toggled)

        self.drums_volume_slider = QSlider(Qt.Orientation.Horizontal)
        self.drums_volume_slider.setRange(0, 2 * SLIDER_SCALE)
        self.drums_volume_slider.setValue(initial_drums_pct)
        self.drums_volume_slider.setToolTip("Drums volume (0% - 200%)")
        self.drums_volume_slider.valueChanged.connect(self._on_drums_volume_changed)
        self.drums_volume_label = QLabel(f"{initial_drums_pct}%")
        self.drums_volume_label.setMinimumWidth(42)
        self.drums_volume_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )

        initial_ai_pct = round(self._base_config.audio.ai_gain * SLIDER_SCALE)
        initial_ai_checked = not self._base_config.audio.ai_muted
        self._ai_enabled: bool = initial_ai_checked

        self.bass_row_label = QLabel("Bass (AI)")
        self.bass_toggle = QPushButton()
        self.bass_toggle.setCheckable(True)
        self.bass_toggle.setChecked(initial_ai_checked)
        self._sync_toggle_text(self.bass_toggle)
        self.bass_toggle.toggled.connect(self._on_ai_toggled)

        self.bass_volume_slider = QSlider(Qt.Orientation.Horizontal)
        self.bass_volume_slider.setRange(0, 2 * SLIDER_SCALE)
        self.bass_volume_slider.setValue(initial_ai_pct)
        self.bass_volume_slider.setToolTip(
            "AI Bass accompaniment volume (0% - 200%). Active when playing Electric Guitar."
        )
        self.bass_volume_slider.valueChanged.connect(self._on_ai_volume_changed)
        self.bass_volume_label = QLabel(f"{initial_ai_pct}%")
        self.bass_volume_label.setMinimumWidth(42)
        self.bass_volume_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )

        self.guitar_row_label = QLabel("Guitar (AI)")
        self.guitar_toggle = QPushButton()
        self.guitar_toggle.setCheckable(True)
        self.guitar_toggle.setChecked(initial_ai_checked)
        self._sync_toggle_text(self.guitar_toggle)
        self.guitar_toggle.toggled.connect(self._on_ai_toggled)

        self.guitar_volume_slider = QSlider(Qt.Orientation.Horizontal)
        self.guitar_volume_slider.setRange(0, 2 * SLIDER_SCALE)
        self.guitar_volume_slider.setValue(initial_ai_pct)
        self.guitar_volume_slider.setToolTip(
            "AI Rhythm Guitar accompaniment volume (0% - 200%). Active when playing Bass Guitar."
        )
        self.guitar_volume_slider.valueChanged.connect(self._on_ai_volume_changed)
        self.guitar_volume_label = QLabel(f"{initial_ai_pct}%")
        self.guitar_volume_label.setMinimumWidth(42)
        self.guitar_volume_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )

        mix_grid.addWidget(QLabel("Drums"), 0, 0)
        mix_grid.addWidget(self.drums_toggle, 0, 1)
        mix_grid.addWidget(self.drums_volume_slider, 0, 2)
        mix_grid.addWidget(self.drums_volume_label, 0, 3)

        mix_grid.addWidget(self.bass_row_label, 1, 0)
        mix_grid.addWidget(self.bass_toggle, 1, 1)
        mix_grid.addWidget(self.bass_volume_slider, 1, 2)
        mix_grid.addWidget(self.bass_volume_label, 1, 3)

        mix_grid.addWidget(self.guitar_row_label, 2, 0)
        mix_grid.addWidget(self.guitar_toggle, 2, 1)
        mix_grid.addWidget(self.guitar_volume_slider, 2, 2)
        mix_grid.addWidget(self.guitar_volume_label, 2, 3)
        mix_grid.setColumnStretch(2, 1)
        root_layout.addLayout(mix_grid)
        self._sync_instrument_mixer_controls()

        # Follow <-> Improvise slider
        fi_row = QHBoxLayout()
        fi_row.addWidget(QLabel("Follow"))
        self.follow_improvise_slider = QSlider(Qt.Orientation.Horizontal)
        self.follow_improvise_slider.setRange(0, SLIDER_SCALE)
        self.follow_improvise_slider.setValue(
            round(self._base_config.ai.follow_improvise * SLIDER_SCALE)
        )
        self.follow_improvise_slider.setToolTip(
            "Controls how closely the AI Bass/Guitar locks onto your played notes vs. "
            "adding its own fills and variations."
        )
        self.follow_improvise_slider.valueChanged.connect(self._on_follow_improvise_changed)
        fi_row.addWidget(self.follow_improvise_slider, stretch=1)
        fi_row.addWidget(QLabel("Improvise"))
        root_layout.addLayout(fi_row)

        # START / STOP JAM primary button + Record toggle + Debug panel toggle
        action_row = QHBoxLayout()
        self.jam_button = QPushButton("START JAM")
        jam_font = QFont()
        jam_font.setPointSize(14)
        jam_font.setBold(True)
        self.jam_button.setFont(jam_font)
        self.jam_button.setMinimumHeight(44)
        self._style_jam_button(active=False)
        self.jam_button.clicked.connect(self.toggle_jam)

        self.record_toggle = QPushButton()
        self.record_toggle.setCheckable(True)
        self.record_toggle.setChecked(self._base_config.recording.enabled)
        self.record_toggle.setToolTip(
            "Start or stop recording your jam session to the recordings/ folder.\n"
            "• Unchecked 'Stems': saves one stereo master WAV file.\n"
            "• Checked 'Stems': saves 4 separate WAV tracks (guitar.wav, bass.wav, "
            "drums.wav, master.wav)."
        )
        self._sync_record_text()
        self.record_toggle.toggled.connect(self._on_record_toggled)

        self.record_stems_checkbox = QCheckBox("Stems")
        self.record_stems_checkbox.setToolTip(
            "When checked, recording creates a timestamped folder with 4 separate, "
            "frame-aligned WAV files:\n"
            "• guitar.wav (Electric Guitar — yours when playing Guitar, or AI Rhythm Guitar "
            "when playing Bass)\n"
            "• bass.wav (Bass Guitar — AI Bass when playing Guitar, or yours when playing Bass)\n"
            "• drums.wav (Stereo Drum Kit)\n"
            "• master.wav (Full Stereo Mix)\n"
            "Import these into GarageBand, Logic Pro, or any DAW to remix individual tracks."
        )
        self.record_stems_checkbox.setChecked(self._base_config.recording.record_stems)
        self.record_stems_checkbox.toggled.connect(self._on_record_stems_toggled)

        self.open_recordings_button = QPushButton("Open Folder")
        self.open_recordings_button.setToolTip(
            "Open the recordings/ folder in macOS Finder to listen to or import your "
            "recorded WAV files and stem folders."
        )
        self.open_recordings_button.clicked.connect(self.open_recordings_folder)

        self.debug_toggle = QPushButton("Debug")
        self.debug_toggle.setCheckable(True)
        self.debug_toggle.setChecked(False)
        self.debug_toggle.toggled.connect(self._on_debug_toggled)

        action_row.addWidget(self.jam_button, stretch=1)
        action_row.addWidget(self.record_toggle)
        action_row.addWidget(self.record_stems_checkbox)
        action_row.addWidget(self.open_recordings_button)
        action_row.addWidget(self.debug_toggle)
        root_layout.addLayout(action_row)

        # Developer diagnostics panel on the right side (hidden by default)
        self.debug_panel = DebugPanel(self)
        self.debug_panel.setVisible(False)
        self.main_hbox.addWidget(self.debug_panel, stretch=0)

        # ~30 Hz poll timer on the GUI thread
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(UI_POLL_INTERVAL_MS)
        self._poll_timer.timeout.connect(self.poll_state)
        self._poll_timer.start()

        if preload_ai and self._warmup_fn is not None and self.selected_ai_backend != "groove":
            self._start_background_warmup()
        if auto_check_updates:
            self._update_controller.start_check()
        self.poll_state()

    @property
    def session(self) -> JamSession | None:
        return self._session

    @property
    def is_jamming(self) -> bool:
        return self._session is not None and self._session.is_running

    @property
    def beat_dots(self) -> list[QLabel]:
        """Active beat indicator labels matching the selected meter (`3`, `4`, or `6`)."""
        beats = METER_BEATS_PER_BAR.get(self.selected_meter, 4)
        return self._all_beat_dots[:beats]

    @property
    def selected_instrument(self) -> Instrument:
        data = self.instrument_combo.currentData()
        return data if data in INSTRUMENT_LABELS else "bass"

    @property
    def selected_meter(self) -> MeterName:
        data = self.meter_combo.currentData()
        return data if data in METER_BEATS_PER_BAR else "4/4"

    @property
    def selected_manual_bpm(self) -> float | None:
        if self.auto_bpm_checkbox.isChecked():
            return None
        return float(self.manual_bpm_spinbox.value())

    @property
    def selected_manual_key(self) -> str | None:
        data = self.key_override_combo.currentData()
        return str(data) if isinstance(data, str) else None

    @property
    def selected_ai_backend(self) -> AccompanimentBackend:
        data = self.ai_backend_combo.currentData()
        return data if data in ACCOMPANIMENT_BACKEND_LABELS else "hybrid"

    @property
    def selected_model_size(self) -> ModelSize:
        data = self.model_size_combo.currentData()
        return data if data in MODEL_SIZE_LABELS else "mrt2_base"

    @property
    def selected_style(self) -> StyleFamily:
        data = self.style_combo.currentData()
        return data if data in STYLE_PRESETS else "rock"

    @property
    def selected_input_device_name(self) -> str | None:
        data = self.input_combo.currentData()
        return str(data) if data is not None else None

    @property
    def selected_input_channel_index(self) -> int:
        data = self.input_channel_combo.currentData()
        return int(data) if isinstance(data, int) else 0

    @property
    def selected_output_device_name(self) -> str | None:
        data = self.output_combo.currentData()
        return str(data) if data is not None else None

    @property
    def selected_midi_input_name(self) -> str | None:
        data = self.midi_combo.currentData()
        return str(data) if data is not None else None

    @property
    def ai_toggle(self) -> QPushButton:
        """Active AI accompaniment toggle (`Bass (AI)` for Guitar, `Guitar (AI)` for Bass)."""
        return self.bass_toggle if self.selected_instrument == "guitar" else self.guitar_toggle

    @property
    def ai_volume_slider(self) -> QSlider:
        """Active AI accompaniment slider (`Bass (AI)` for Guitar, `Guitar (AI)` for Bass)."""
        return (
            self.bass_volume_slider
            if self.selected_instrument == "guitar"
            else self.guitar_volume_slider
        )

    @property
    def drums_gain(self) -> float:
        return self.drums_volume_slider.value() / SLIDER_SCALE

    @property
    def ai_gain(self) -> float:
        return self.ai_volume_slider.value() / SLIDER_SCALE

    @property
    def follow_improvise(self) -> float:
        return self.follow_improvise_slider.value() / SLIDER_SCALE

    def current_preferences(self) -> UserPreferences:
        """Build a `UserPreferences` snapshot from the current UI controls."""
        return UserPreferences(
            input_device_name=self.selected_input_device_name,
            output_device_name=self.selected_output_device_name,
            input_channel_index=self.selected_input_channel_index,
            midi_input_name=self.selected_midi_input_name,
            instrument=self.selected_instrument,
            block_size_frames=self._base_config.audio.block_size_frames,
            style=self.selected_style,
            meter=self.selected_meter,
            ai_backend=self.selected_ai_backend,
            model_size=self.selected_model_size,
            drums_gain=self.drums_gain,
            ai_gain=self.ai_gain,
        )

    def tap_tempo(self, timestamp_seconds: float | None = None) -> float | None:
        """Record a Tap Tempo press and lock manual BPM when `>= 2` taps align."""
        bpm = self._tap_tracker.tap(timestamp_seconds)
        if bpm is not None:
            rounded = round(bpm)
            self.manual_bpm_spinbox.blockSignals(True)
            self.manual_bpm_spinbox.setValue(rounded)
            self.manual_bpm_spinbox.blockSignals(False)
            if self.auto_bpm_checkbox.isChecked():
                self.auto_bpm_checkbox.setChecked(False)
            elif self._session is not None:
                self._session.set_manual_bpm(float(rounded))
            self.poll_state()
        return bpm

    def reset_musical_context(self) -> None:
        """Reset musical context without stopping the audio stream."""
        self._tap_tracker.reset()
        if self._session is not None:
            self._session.reset_musical_context()
        self.poll_state()

    def refresh_devices(self) -> None:
        """Rescan connected input/output audio and MIDI devices (hot-plug USB support)."""
        if self.is_jamming:
            return
        self._last_error = None
        preferred_in = self.selected_input_device_name or self._base_config.audio.input_device_name
        preferred_out = (
            self.selected_output_device_name or self._base_config.audio.output_device_name
        )
        preferred_ch = self.selected_input_channel_index
        preferred_midi = self.selected_midi_input_name or self._base_config.midi.input_device_name
        self._populate_devices(
            provider=self._refresh_inventory_provider,
            preferred_input=preferred_in,
            preferred_output=preferred_out,
            preferred_channel=preferred_ch,
            preferred_midi=preferred_midi,
            allow_unlisted=False,
        )
        self._save_preferences_if_enabled()
        self.poll_state()

    def toggle_jam(self) -> None:
        """Start or stop the active jam session."""
        if self.is_jamming:
            self.stop_jam()
        else:
            self.start_jam()

    def start_jam(self) -> bool:
        """Build and start a new `JamSession` using current UI settings. Returns True on success."""
        if self._session is not None:
            self.stop_jam()

        self._last_error = None
        config = self._build_session_config()
        session: JamSession | None = None
        try:
            session = self._session_factory(config)
            session.set_instrument(self.selected_instrument)
            session.set_style(self.selected_style)
            session.set_follow_improvise(self.follow_improvise)
            session.set_meter(self.selected_meter)
            session.set_manual_bpm(self.selected_manual_bpm)
            session.set_manual_key(self.selected_manual_key)
            session.start()
        except Exception as exc:
            if session is not None:
                with contextlib.suppress(Exception):
                    session.stop()
            self._last_error = str(exc)
            logger.error("Failed to start jam session: %s", exc)
            self._session = None
            self.poll_state()
            return False

        self._session = session
        self.jam_button.setText("STOP JAM")
        self._style_jam_button(active=True)
        self.input_combo.setEnabled(False)
        self.input_channel_combo.setEnabled(False)
        self.output_combo.setEnabled(False)
        self.midi_combo.setEnabled(False)
        self.refresh_devices_button.setEnabled(False)
        self.ai_backend_combo.setEnabled(False)
        self.model_size_combo.setEnabled(False)
        self.poll_state()
        return True

    def stop_jam(self) -> None:
        """Stop the current `JamSession` in reverse-startup order and re-enable device selectors."""
        session = self._session
        self._session = None
        if session is not None:
            session.stop()
        self.jam_button.setText("START JAM")
        self._style_jam_button(active=False)
        self.input_combo.setEnabled(True)
        self.input_channel_combo.setEnabled(True)
        self.output_combo.setEnabled(True)
        self.midi_combo.setEnabled(True)
        self.refresh_devices_button.setEnabled(True)
        self.ai_backend_combo.setEnabled(True)
        self._sync_ai_backend_controls()
        self.poll_state()

    def poll_state(self) -> None:
        """Read the latest `MusicalState` snapshot and update widgets on the GUI thread."""
        if (
            self._warming_up
            and self._warmup_thread is not None
            and not self._warmup_thread.is_alive()
        ):
            self._warming_up = False
            self.warmup_progress.setVisible(False)

        state = self._session.state if self._session is not None else MusicalState()
        if state.current_note is None:
            self.note_label.setText("--")
        else:
            self.note_label.setText(format_note_or_chord(state.current_note, state.chord_type))
        if state.bpm is not None:
            self.bpm_label.setText(f"{state.bpm:.0f} BPM")
        elif self.selected_manual_bpm is not None:
            self.bpm_label.setText(f"{self.selected_manual_bpm:.0f} BPM")
        else:
            self.bpm_label.setText("-- BPM")

        for idx, dot in enumerate(self._all_beat_dots, start=1):
            is_active = state.beat == idx and self.is_jamming
            symbol = "O" if is_active else "o"
            dot.setText(f"{symbol} {idx}")
            self._style_beat_dot(dot, active=is_active)

        status_text = format_plain_status(
            session=self._session,
            warming_up=self._warming_up,
            warmup_failed=self._warmup_failed and self.selected_ai_backend != "groove",
            last_error=self._last_error,
        )
        self.status_label.setText(status_text)
        self._style_status_badge(status_text)
        session_notice = self._session.ai.stats().notice if self._session is not None else None
        input_notice = self._format_input_signal_notice(state)
        active_notice = (
            session_notice
            or input_notice
            or (self._warmup_notice if self.selected_ai_backend != "groove" else None)
        )
        self.ai_notice_label.setText(active_notice or "")
        self.ai_notice_label.setVisible(bool(active_notice))
        self._sync_update_controls()
        self.debug_panel.update_diagnostics(DebugDiagnostics.from_session(self._session))

    def _format_input_signal_notice(self, state: MusicalState) -> str | None:
        """Return an actionable banner when an active jam receives zero or near-zero audio."""
        if self._session is None or not self._session.is_running:
            return None
        if state.user_is_playing:
            return None
        stats = self._session.worker.stats()
        if stats.hops_processed < 350 or stats.onsets > 0:
            return None
        if stats.max_peak_dbfs <= -75.0:
            return (
                "No input audio detected (-80 dBFS). Allow Microphone access for "
                f"{APP_DISPLAY_NAME} in macOS System Settings > Privacy & Security, or select "
                "'All Channels (Sum)' in Input Channel if plugged into Input 2."
            )
        if state.playing_state == PlayingState.TOO_QUIET or stats.max_peak_dbfs < -48.0:
            return (
                "Input signal is very quiet — raise Input Gain on your audio interface or select "
                "'All Channels (Sum)' in Input Channel."
            )
        return None

    def closeEvent(self, event: QCloseEvent) -> None:
        """Ordered shutdown on window close: stop timer, stop session, save prefs, close MLX."""
        self._poll_timer.stop()
        self.stop_jam()
        self._save_preferences_if_enabled()
        if self._warmup_thread is not None and self._warmup_thread.is_alive():
            self._warmup_thread.join(timeout=5.0)
        self._warmup_thread = None
        self._update_controller.join(timeout_seconds=3.0)
        if self._shutdown_mlx_on_close:
            shutdown_mlx_runtime()
        super().closeEvent(event)

    def _populate_devices(
        self,
        *,
        provider: InventoryProvider | None = None,
        preferred_input: str | None = None,
        preferred_output: str | None = None,
        preferred_channel: int | None = None,
        preferred_midi: str | None = None,
        allow_unlisted: bool = True,
    ) -> None:
        inv_fn = provider or self._inventory_provider
        pref_in = (
            self._base_config.audio.input_device_name
            if preferred_input is None
            else preferred_input
        )
        pref_out = (
            self._base_config.audio.output_device_name
            if preferred_output is None
            else preferred_output
        )
        pref_ch = (
            self._base_config.audio.input_channel_index
            if preferred_channel is None
            else preferred_channel
        )
        pref_midi = (
            self._base_config.midi.input_device_name if preferred_midi is None else preferred_midi
        )

        self.input_combo.blockSignals(True)
        self.output_combo.blockSignals(True)
        self.midi_combo.blockSignals(True)
        try:
            self.input_combo.clear()
            self.output_combo.clear()
            self.midi_combo.clear()
            self.input_combo.addItem("System Default", userData=None)
            self.output_combo.addItem("System Default", userData=None)
            self.midi_combo.addItem("None (Audio only)", userData=None)

            try:
                midi_ports = self._midi_inventory_provider()
            except Exception as exc:
                logger.warning("Could not query MIDI input devices for UI: %s", exc)
                midi_ports = []
            for midi_name in midi_ports:
                self.midi_combo.addItem(midi_name, userData=midi_name)
            self._select_combo_matching(self.midi_combo, pref_midi, allow_unlisted=allow_unlisted)

            try:
                inventory = inv_fn()
                self._last_inventory = inventory
            except Exception as exc:
                logger.warning("Could not query audio devices for UI: %s", exc)
                self._last_inventory = None
                self._populate_input_channels(preferred_channel=pref_ch)
                return

            for dev in inventory.devices:
                if dev.is_input:
                    self.input_combo.addItem(dev.name, userData=dev.name)
                if dev.is_output:
                    self.output_combo.addItem(dev.name, userData=dev.name)

            self._select_combo_matching(self.input_combo, pref_in, allow_unlisted=allow_unlisted)
            self._select_combo_matching(self.output_combo, pref_out, allow_unlisted=allow_unlisted)
            self._populate_input_channels(preferred_channel=pref_ch)
        finally:
            self.input_combo.blockSignals(False)
            self.output_combo.blockSignals(False)
            self.midi_combo.blockSignals(False)

    def _selected_input_max_channels(self) -> int:
        """Return the detected input channel count for the currently selected input device."""
        inventory = self._last_inventory
        if inventory is None:
            return 1
        selected_name = self.selected_input_device_name
        if selected_name is None:
            default_in = inventory.default("input")
            return (
                default_in.max_input_channels
                if default_in is not None and default_in.max_input_channels > 0
                else 1
            )
        needle = selected_name.lower()
        for dev in inventory.devices:
            if dev.is_input and dev.name == selected_name:
                return max(1, dev.max_input_channels)
        for dev in inventory.devices:
            if dev.is_input and needle in dev.name.lower():
                return max(1, dev.max_input_channels)
        return 1

    def _populate_input_channels(self, *, preferred_channel: int | None = None) -> None:
        """Populate `self.input_channel_combo` based on the selected input device's channels."""
        max_ch = self._selected_input_max_channels()
        target_ch = (
            self._base_config.audio.input_channel_index
            if preferred_channel is None
            else preferred_channel
        )
        self.input_channel_combo.blockSignals(True)
        try:
            self.input_channel_combo.clear()
            if max_ch <= 1:
                self.input_channel_combo.addItem("Channel 1 (Mono)", userData=0)
            else:
                for ch_idx in range(max_ch):
                    self.input_channel_combo.addItem(f"Channel {ch_idx + 1}", userData=ch_idx)
                self.input_channel_combo.addItem(f"All Channels (Ch 1-{max_ch} Sum)", userData=-1)
            idx = self.input_channel_combo.findData(target_ch)
            self.input_channel_combo.setCurrentIndex(idx if idx >= 0 else 0)
            self._last_selected_input_max_channels = max_ch
        finally:
            self.input_channel_combo.blockSignals(False)

    @staticmethod
    def _select_combo_matching(
        combo: QComboBox,
        query: str | None,
        *,
        allow_unlisted: bool = True,
    ) -> None:
        if not query:
            combo.setCurrentIndex(0)
            return
        needle = query.lower()
        for i in range(combo.count()):
            data = combo.itemData(i)
            if isinstance(data, str) and needle in data.lower():
                combo.setCurrentIndex(i)
                return
        if allow_unlisted:
            # Keep literal query so custom/substring names from CLI still resolve.
            combo.addItem(query, userData=query)
            combo.setCurrentIndex(combo.count() - 1)
        else:
            combo.setCurrentIndex(0)

    def _build_session_config(self) -> JamMateConfig:
        style = self.selected_style
        instrument = self.selected_instrument
        model_size = self.selected_model_size
        meter = self.selected_meter
        beats_per_bar = METER_BEATS_PER_BAR.get(meter, 4)
        manual_bpm = self.selected_manual_bpm
        manual_key = self.selected_manual_key
        audio_cfg = self._base_config.audio.model_copy(
            update={
                "input_device_name": self.selected_input_device_name,
                "output_device_name": self.selected_output_device_name,
                "input_channel_index": self.selected_input_channel_index,
                "drums_gain": self.drums_gain,
                "drums_muted": not self.drums_toggle.isChecked(),
                "ai_gain": self.ai_gain,
                "ai_muted": not self.ai_toggle.isChecked(),
            }
        )
        midi_cfg = self._base_config.midi.model_copy(
            update={"input_device_name": self.selected_midi_input_name}
        )
        tempo_cfg = self._base_config.analysis.tempo.model_copy(update={"manual_bpm": manual_bpm})
        key_cfg = self._base_config.analysis.key.model_copy(update={"manual_key": manual_key})
        analysis_cfg = self._base_config.analysis.model_copy(
            update={
                "instrument": instrument,
                "tempo": tempo_cfg,
                "key": key_cfg,
            }
        )
        beat_clock_cfg = self._base_config.beat_clock.model_copy(
            update={
                "meter": meter,
                "beats_per_bar": beats_per_bar,
            }
        )
        drum_cfg = self._base_config.drums.model_copy(update={"style": style})
        ai_cfg = self._base_config.ai.model_copy(
            update={
                "enabled": True,
                "backend": self.selected_ai_backend,
                "model_size": model_size,
                "style": style,
                "instrument": instrument,
                "follow_improvise": self.follow_improvise,
            }
        )
        recording_cfg = self._base_config.recording.model_copy(
            update={
                "enabled": self.record_toggle.isChecked(),
                "record_stems": self.record_stems_checkbox.isChecked(),
            }
        )
        return self._base_config.model_copy(
            update={
                "audio": audio_cfg,
                "midi": midi_cfg,
                "analysis": analysis_cfg,
                "beat_clock": beat_clock_cfg,
                "drums": drum_cfg,
                "ai": ai_cfg,
                "recording": recording_cfg,
            }
        )

    def _start_background_warmup(self, model_size: ModelSize | None = None) -> None:
        if self._warmup_fn is None or self.selected_ai_backend == "groove":
            return
        if self._warmup_thread is not None and self._warmup_thread.is_alive():
            self._warmup_thread.join(timeout=2.0)
        self._warmup_failed = False
        self._warmup_notice = None
        self._warming_up = True
        self.warmup_progress.setVisible(True)
        target_model = model_size if model_size is not None else self.selected_model_size
        warmup_fn = self._warmup_fn

        def _worker() -> None:
            try:
                warmup_fn(target_model)
            except Exception as exc:
                self._warmup_failed = True
                msg = str(exc)
                if "uv run mrt models" in msg:
                    self._warmup_notice = msg
                else:
                    self._warmup_notice = format_missing_model_guidance(target_model, msg)
                logger.warning("Background AI model warmup failed: %s", exc)

        self._warmup_thread = threading.Thread(
            target=_worker,
            name="jammate-ai-warmup",
            daemon=False,
        )
        self._warmup_thread.start()

    @staticmethod
    def _style_beat_dot(dot: QLabel, *, active: bool) -> None:
        if active:
            dot.setStyleSheet(
                "background-color: rgba(16, 185, 129, 48); "
                "border: 1.5px solid #10b981; border-radius: 8px; "
                "color: #6ee7b7; padding: 3px 10px;"
            )
        else:
            dot.setStyleSheet(
                "background-color: rgba(24, 28, 38, 180); "
                "border: 1px solid #2b3242; border-radius: 8px; "
                "color: #94a3b8; padding: 3px 10px;"
            )

    def _style_jam_button(self, *, active: bool) -> None:
        if active:
            self.jam_button.setStyleSheet(
                "QPushButton { background-color: #dc2626; border: 1px solid #f87171; "
                "border-radius: 8px; color: #ffffff; padding: 6px 14px; } "
                "QPushButton:hover { background-color: #b91c1c; }"
            )
        else:
            self.jam_button.setStyleSheet(
                "QPushButton { background-color: #2563eb; border: 1px solid #60a5fa; "
                "border-radius: 8px; color: #ffffff; padding: 6px 14px; } "
                "QPushButton:hover { background-color: #1d4ed8; }"
            )

    def _style_status_badge(self, status_text: str) -> None:
        if status_text == "Playing":
            self.status_label.setStyleSheet(
                "background-color: rgba(16, 185, 129, 44); border: 1px solid #10b981; "
                "border-radius: 10px; color: #6ee7b7; font-weight: 600; padding: 3px 10px;"
            )
        elif status_text.startswith("Listening") or status_text.startswith("Warming"):
            self.status_label.setStyleSheet(
                "background-color: rgba(56, 189, 248, 38); border: 1px solid #38bdf8; "
                "border-radius: 10px; color: #7dd3fc; font-weight: 600; padding: 3px 10px;"
            )
        elif status_text.startswith("Error") or "unavailable" in status_text.lower():
            self.status_label.setStyleSheet(
                "background-color: rgba(245, 158, 11, 38); border: 1px solid #f59e0b; "
                "border-radius: 10px; color: #fde68a; font-weight: 600; padding: 3px 10px;"
            )
        else:
            self.status_label.setStyleSheet(
                "background-color: rgba(51, 65, 85, 120); border: 1px solid #475569; "
                "border-radius: 10px; color: #cbd5e1; font-weight: 600; padding: 3px 10px;"
            )

    @staticmethod
    def _sync_toggle_text(button: QPushButton) -> None:
        checked = button.isChecked()
        button.setText("ON" if checked else "OFF")
        button.setMinimumWidth(58)
        if checked:
            button.setStyleSheet(
                "QPushButton { background-color: rgba(5, 150, 105, 190); "
                "border: 1px solid #34d399; border-radius: 6px; color: #ecfdf5; "
                "font-weight: 600; padding: 3px 8px; } "
                "QPushButton:disabled { background-color: rgba(30, 41, 59, 120); "
                "border: 1px solid #334155; color: #64748b; }"
            )
        else:
            button.setStyleSheet(
                "QPushButton { background-color: rgba(39, 44, 58, 190); "
                "border: 1px solid #3b4254; border-radius: 6px; color: #94a3b8; "
                "font-weight: 600; padding: 3px 8px; } "
                "QPushButton:disabled { background-color: rgba(24, 28, 38, 110); "
                "border: 1px solid #262c3a; color: #475569; }"
            )

    def _sync_record_text(self) -> None:
        recording = self.record_toggle.isChecked()
        self.record_toggle.setText("Recording" if recording else "Record")
        if recording:
            self.record_toggle.setStyleSheet(
                "QPushButton { background-color: rgba(220, 38, 38, 210); "
                "border: 1px solid #f87171; border-radius: 6px; color: #ffffff; "
                "font-weight: 600; padding: 5px 10px; }"
            )
        else:
            self.record_toggle.setStyleSheet("")

    def _sync_beat_dots_visibility(self) -> None:
        beats = METER_BEATS_PER_BAR.get(self.selected_meter, 4)
        for idx, dot in enumerate(self._all_beat_dots, start=1):
            dot.setVisible(idx <= beats)

    def _sync_instrument_mixer_controls(self) -> None:
        """Enable `Bass (AI)` when playing Electric Guitar and `Guitar (AI)` when playing Bass."""
        is_guitar_player = self.selected_instrument == "guitar"
        self.bass_row_label.setEnabled(is_guitar_player)
        self.bass_toggle.setEnabled(is_guitar_player)
        self.bass_volume_slider.setEnabled(is_guitar_player)
        self.bass_volume_label.setEnabled(is_guitar_player)

        self.guitar_row_label.setEnabled(not is_guitar_player)
        self.guitar_toggle.setEnabled(not is_guitar_player)
        self.guitar_volume_slider.setEnabled(not is_guitar_player)
        self.guitar_volume_label.setEnabled(not is_guitar_player)

        active_btn = self.bass_toggle if is_guitar_player else self.guitar_toggle
        inactive_btn = self.guitar_toggle if is_guitar_player else self.bass_toggle
        active_btn.blockSignals(True)
        active_btn.setChecked(self._ai_enabled)
        active_btn.blockSignals(False)
        self._sync_toggle_text(active_btn)

        inactive_btn.blockSignals(True)
        inactive_btn.setChecked(False)
        inactive_btn.blockSignals(False)
        self._sync_toggle_text(inactive_btn)

    def _save_preferences_if_enabled(self) -> None:
        if self._preferences_path is not None:
            save_preferences(self.current_preferences(), self._preferences_path)

    def _on_input_device_changed(self, _index: int) -> None:
        prev_ch = self.selected_input_channel_index
        prev_max_ch = self._last_selected_input_max_channels
        new_max_ch = self._selected_input_max_channels()
        target_ch = -1 if (prev_max_ch <= 1 and new_max_ch >= 2 and prev_ch == 0) else prev_ch
        self._populate_input_channels(preferred_channel=target_ch)
        self._save_preferences_if_enabled()

    def _on_input_channel_changed(self, _index: int) -> None:
        if self._session is not None:
            self._session.engine.set_input_channel_index(self.selected_input_channel_index)
        self._save_preferences_if_enabled()

    def _on_device_changed(self, _index: int) -> None:
        self._save_preferences_if_enabled()

    def _on_instrument_changed(self, _index: int) -> None:
        self._sync_instrument_mixer_controls()
        if self._session is not None:
            self._session.set_instrument(self.selected_instrument)
            self._session.engine.processor.ai_muted = not self.ai_toggle.isChecked()
            self._session.engine.processor.ai_gain = self.ai_gain
        self._save_preferences_if_enabled()

    def _on_tap_tempo_clicked(self) -> None:
        self.tap_tempo()

    def _on_auto_bpm_toggled(self, checked: bool) -> None:
        self.manual_bpm_spinbox.setEnabled(not checked)
        if self._session is not None:
            self._session.set_manual_bpm(self.selected_manual_bpm)
        self.poll_state()

    def _on_manual_bpm_changed(self, _value: int) -> None:
        if not self.auto_bpm_checkbox.isChecked() and self._session is not None:
            self._session.set_manual_bpm(self.selected_manual_bpm)
        self.poll_state()

    def _on_meter_changed(self, _index: int) -> None:
        self._sync_beat_dots_visibility()
        if self._session is not None:
            self._session.set_meter(self.selected_meter)
        self._save_preferences_if_enabled()
        self.poll_state()

    def _on_key_override_changed(self, _index: int) -> None:
        if self._session is not None:
            self._session.set_manual_key(self.selected_manual_key)
        self.poll_state()

    def _sync_ai_backend_controls(self) -> None:
        uses_neural = self.selected_ai_backend in ("hybrid", "mrt2")
        self.model_size_combo.setEnabled(uses_neural and not self.is_jamming)

    def _on_ai_backend_changed(self, _index: int) -> None:
        self._sync_ai_backend_controls()
        self._save_preferences_if_enabled()
        if (
            self._preload_ai
            and self._warmup_fn is not None
            and not self.is_jamming
            and self.selected_ai_backend != "groove"
        ):
            self._start_background_warmup(self.selected_model_size)
        self.poll_state()

    def _on_model_size_changed(self, _index: int) -> None:
        self._save_preferences_if_enabled()
        if (
            self._preload_ai
            and self._warmup_fn is not None
            and not self.is_jamming
            and self.selected_ai_backend != "groove"
        ):
            self._start_background_warmup(self.selected_model_size)
            self.poll_state()

    def _on_style_changed(self, _index: int) -> None:
        if self._session is not None:
            self._session.set_style(self.selected_style)
        self._save_preferences_if_enabled()

    def _on_drums_toggled(self, checked: bool) -> None:
        self._sync_toggle_text(self.drums_toggle)
        if self._session is not None:
            self._session.engine.processor.drums_muted = not checked

    def _on_drums_volume_changed(self, value: int) -> None:
        self.drums_volume_label.setText(f"{value}%")
        if self._session is not None:
            self._session.engine.processor.drums_gain = self.drums_gain
        self._save_preferences_if_enabled()

    def _on_ai_toggled(self, checked: bool) -> None:
        self._ai_enabled = bool(checked)
        active_btn = self.ai_toggle
        if active_btn.isChecked() != checked:
            active_btn.blockSignals(True)
            active_btn.setChecked(checked)
            active_btn.blockSignals(False)
        self._sync_toggle_text(active_btn)
        if self._session is not None:
            self._session.engine.processor.ai_muted = not checked

    def _on_ai_volume_changed(self, value: int) -> None:
        for slider in (self.bass_volume_slider, self.guitar_volume_slider):
            if slider.value() != value:
                slider.blockSignals(True)
                slider.setValue(value)
                slider.blockSignals(False)
        self.bass_volume_label.setText(f"{value}%")
        self.guitar_volume_label.setText(f"{value}%")
        if self._session is not None:
            self._session.engine.processor.ai_gain = value / SLIDER_SCALE
        self._save_preferences_if_enabled()

    def _on_follow_improvise_changed(self, _value: int) -> None:
        if self._session is not None:
            self._session.set_follow_improvise(self.follow_improvise)

    def open_recordings_folder(self) -> Path:
        """Ensure the recordings directory exists and open it in macOS Finder."""
        target_dir = self._base_config.recording.output_dir
        if self._session is not None:
            target_dir = self._session.config.recording.output_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        if self._folder_opener is not None:
            self._folder_opener(target_dir)
        else:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(target_dir.resolve())))
        return target_dir

    def _on_record_toggled(self, checked: bool) -> None:
        self._sync_record_text()
        if self._session is not None and self._session.is_running:
            if checked:
                self._session.set_record_stems(self.record_stems_checkbox.isChecked())
                self._last_recorded_path = self._session.start_recording()
            else:
                self._last_recorded_path = self._session.stop_recording()

    def _on_record_stems_toggled(self, checked: bool) -> None:
        if self._session is not None:
            self._session.set_record_stems(checked)

    def _sync_update_controls(self) -> None:
        snap: UpdateStateSnapshot = self._update_controller.snapshot
        jamming = self.is_jamming
        busy = snap.status in (
            UpdateStatus.CHECKING,
            UpdateStatus.DOWNLOADING,
            UpdateStatus.APPLYING,
        )
        self.update_button.setEnabled(not jamming and not busy)

        if snap.status == UpdateStatus.CHECKING:
            self.update_button.setText("Checking...")
            self.update_button.setStyleSheet("")
            self.update_button.setToolTip("Checking GitHub Releases for updates...")
        elif snap.status == UpdateStatus.UP_TO_DATE:
            self.update_button.setText("Up to date")
            self.update_button.setStyleSheet("")
            self.update_button.setToolTip(
                f"{APP_DISPLAY_NAME} v{snap.current_version} is up to date. Click to check again."
            )
        elif snap.status == UpdateStatus.AVAILABLE and snap.available_release is not None:
            rel = snap.available_release
            mode_label = (
                f"fast patch (~{max(1, rel.patch_size_bytes // (1024 * 1024))} MB)"
                if snap.use_fast_patch
                else "full app bundle"
            )
            self.update_button.setText(f"Update (v{rel.version})")
            self.update_button.setStyleSheet(
                "QPushButton { background-color: rgba(5, 150, 105, 210); "
                "border: 1px solid #34d399; border-radius: 6px; color: #ecfdf5; "
                "font-weight: 600; padding: 3px 10px; } "
                "QPushButton:hover { background-color: rgba(16, 185, 129, 230); } "
                "QPushButton:disabled { background-color: rgba(30, 41, 59, 120); "
                "border: 1px solid #334155; color: #64748b; }"
            )
            notes_line = f"\n\n{rel.notes[:240]}" if rel.notes else ""
            if jamming:
                self.update_button.setToolTip("Stop Jam before installing the update.")
            elif snap.can_self_update:
                self.update_button.setToolTip(
                    f"Click to install {APP_DISPLAY_NAME} v{rel.version} ({mode_label}) "
                    f"and restart automatically.{notes_line}"
                )
            else:
                self.update_button.setToolTip(
                    f"{APP_DISPLAY_NAME} v{rel.version} is available (running from source "
                    f"checkout; click to open release page).{notes_line}"
                )
        elif snap.status == UpdateStatus.DOWNLOADING:
            if snap.total_bytes > 0:
                pct = min(100, round(100.0 * snap.downloaded_bytes / snap.total_bytes))
                self.update_button.setText(f"Updating {pct}%")
                if not self._warming_up:
                    self.warmup_progress.setRange(0, 100)
                    self.warmup_progress.setValue(pct)
                    self.warmup_progress.setVisible(True)
            else:
                self.update_button.setText("Downloading...")
                if not self._warming_up:
                    self.warmup_progress.setRange(0, 0)
                    self.warmup_progress.setVisible(True)
            self.update_button.setStyleSheet("")
        elif snap.status == UpdateStatus.APPLYING:
            self.update_button.setText("Installing...")
            self.update_button.setStyleSheet("")
            if not self._warming_up:
                self.warmup_progress.setRange(0, 0)
                self.warmup_progress.setVisible(True)
        elif snap.status == UpdateStatus.READY_TO_RESTART:
            self.update_button.setText("Restarting...")
            self._complete_update_and_restart()
        elif snap.status == UpdateStatus.FAILED:
            self.update_button.setText("Retry Update")
            self.update_button.setStyleSheet(
                "QPushButton { border: 1px solid #f59e0b; border-radius: 6px; "
                "color: #fde68a; padding: 3px 10px; }"
            )
            self.update_button.setToolTip(
                f"Update failed: {snap.error_message or 'unknown error'}. Click to retry."
            )
            if not self._warming_up:
                self.warmup_progress.setRange(0, 0)
                self.warmup_progress.setVisible(False)
        else:
            self.update_button.setText("Check Update")
            self.update_button.setStyleSheet("")
            self.update_button.setToolTip(
                "Stop Jam before checking for updates."
                if jamming
                else f"Check GitHub Releases for a newer version of {APP_DISPLAY_NAME}"
            )
            if not self._warming_up:
                self.warmup_progress.setRange(0, 0)
                self.warmup_progress.setVisible(False)

    def _on_update_button_clicked(self) -> None:
        if self.is_jamming:
            return
        snap = self._update_controller.snapshot
        if snap.status == UpdateStatus.AVAILABLE:
            if snap.can_self_update:
                self._update_controller.start_install()
                self.poll_state()
                return
            if snap.available_release is not None and snap.available_release.html_url:
                QDesktopServices.openUrl(QUrl(snap.available_release.html_url))
            return
        self._update_controller.start_check()
        self.poll_state()

    def _complete_update_and_restart(self) -> None:
        if self._restarting_for_update:
            return
        self._restarting_for_update = True
        self.stop_jam()
        self._save_preferences_if_enabled()
        if self._update_controller.trigger_relaunch():
            self.close()

    def _on_debug_toggled(self, checked: bool) -> None:
        self.debug_panel.setVisible(checked)
        self.adjustSize()


def run_gui(
    config: JamMateConfig,
    *,
    session_factory: SessionFactory = JamSession,
    inventory_provider: InventoryProvider = query_inventory,
    refresh_inventory_provider: InventoryProvider | None = None,
    warmup_fn: ModelWarmupFn | None = default_mrt2_system_factory,
    preload_ai: bool = True,
    preferences_path: Path | None = DEFAULT_PREFERENCES_PATH,
) -> int:
    """Create (or reuse) `QApplication`, show `MainWindow`, and run the Qt event loop."""
    ensure_fresh_adhoc_mic_permission()
    app = QApplication.instance()
    owns_app = app is None
    if app is None:
        app = QApplication(sys.argv)
    icon_path = resolve_app_icon_path()
    if isinstance(app, QApplication):
        app.setApplicationName(APP_DISPLAY_NAME)
        app.setApplicationDisplayName(APP_DISPLAY_NAME)
        if icon_path is not None:
            app.setWindowIcon(QIcon(str(icon_path)))
    window = MainWindow(
        config,
        session_factory=session_factory,
        inventory_provider=inventory_provider,
        refresh_inventory_provider=refresh_inventory_provider,
        warmup_fn=warmup_fn,
        preload_ai=preload_ai,
        preferences_path=preferences_path,
        auto_check_updates=True,
    )
    window.show()
    if owns_app:
        return int(app.exec())
    return 0
