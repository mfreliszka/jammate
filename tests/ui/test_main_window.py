"""Tests for MainWindow and DebugPanel."""

from __future__ import annotations

import os
import threading
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication
from tests.fakes import INPUT_DEVICE, OUTPUT_DEVICE, make_device

from jammate.ai.null import NullAccompaniment
from jammate.audio.devices import DeviceInventory
from jammate.audio.engine import AudioEngine
from jammate.config import AccompanimentConfig, JamMateConfig, TempoConfig, load_preferences
from jammate.music.events import PitchEvent, TempoUpdate
from jammate.session import JamSession
from jammate.ui.debug_panel import DebugDiagnostics, DebugPanel
from jammate.ui.main_window import MainWindow
from jammate.updater import AppUpdateController, InstalledBuildInfo, ReleaseManifest


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


def _fake_inventory() -> DeviceInventory:
    return DeviceInventory(
        devices=(
            make_device(0, "Built-in Microphone", inputs=1, outputs=0),
            make_device(1, "Built-in Output", inputs=0, outputs=2),
            make_device(2, "USB Audio CODEC", inputs=2, outputs=2),
        ),
        default_input_index=0,
        default_output_index=1,
    )


def _null_session_factory(config: JamMateConfig) -> JamSession:
    return JamSession(
        config,
        engine_factory=lambda audio: AudioEngine(audio, INPUT_DEVICE, OUTPUT_DEVICE),
        accompaniment_factory=lambda ai_cfg, _sr: NullAccompaniment(
            style=ai_cfg.style,
            follow_improvise=ai_cfg.follow_improvise,
        ),
    )


def test_main_window_controls_full_jam_lifecycle_and_closes_cleanly(
    qapp: QApplication,
    fake_stream,
) -> None:
    del qapp, fake_stream
    cfg = JamMateConfig()
    window = MainWindow(
        cfg,
        session_factory=_null_session_factory,
        inventory_provider=_fake_inventory,
        preload_ai=False,
        shutdown_mlx_on_close=False,
    )
    window.show()

    assert window.windowTitle() == "Frelixon JamMate"
    assert window.title_label.text() == "Frelixon JamMate"
    assert window.status_label.text() == "Ready"
    assert window.jam_button.text() == "START JAM"
    assert window.note_label.text() == "--"
    assert window.bpm_label.text() == "-- BPM"
    assert [dot.text() for dot in window.beat_dots] == ["o 1", "o 2", "o 3", "o 4"]
    assert not window.debug_panel.isVisible()

    # Select USB Audio CODEC and start jamming
    usb_in_idx = window.input_combo.findData("USB Audio CODEC")
    usb_out_idx = window.output_combo.findData("USB Audio CODEC")
    assert usb_in_idx >= 0
    assert usb_out_idx >= 0
    window.input_combo.setCurrentIndex(usb_in_idx)
    window.output_combo.setCurrentIndex(usb_out_idx)

    assert window.start_jam()
    assert window.is_jamming
    assert window.jam_button.text() == "STOP JAM"
    assert not window.input_combo.isEnabled()
    assert not window.output_combo.isEnabled()
    assert window.status_label.text() == "Listening..."

    session = window.session
    assert session is not None
    assert session.config.audio.input_device_name == "USB Audio CODEC"
    assert session.config.audio.output_device_name == "USB Audio CODEC"

    # Feed events into the session and poll the UI
    session._handle_event(
        PitchEvent(
            frame_index=4_800,
            timestamp_seconds=0.1,
            midi_note=40,
            frequency_hz=82.41,
            confidence=0.95,
        )
    )
    session._handle_event(
        TempoUpdate(
            frame_index=9_600,
            timestamp_seconds=0.2,
            bpm=100.0,
            confidence=0.88,
            locked=True,
        )
    )
    window.poll_state()
    assert window.note_label.text() == "E"
    assert window.bpm_label.text() == "100 BPM"
    assert any(dot.text().startswith("O ") for dot in window.beat_dots)

    # Toggle style, Drums ON/OFF + volume, AI ON/OFF + volume, Follow<->Improvise, Debug panel
    stoner_idx = window.style_combo.findData("stoner_rock")
    window.style_combo.setCurrentIndex(stoner_idx)
    assert session.style == "stoner_rock"

    window.drums_toggle.setChecked(False)
    assert window.drums_toggle.text() == "OFF"
    assert session.engine.processor.drums_muted is True
    window.drums_volume_slider.setValue(120)
    assert session.engine.processor.drums_gain == pytest.approx(1.2)

    window.ai_toggle.setChecked(False)
    assert window.ai_toggle.text() == "OFF"
    assert session.engine.processor.ai_muted is True
    window.ai_volume_slider.setValue(90)
    assert session.engine.processor.ai_gain == pytest.approx(0.9)

    window.follow_improvise_slider.setValue(80)
    assert session.follow_improvise == pytest.approx(0.8)

    window.debug_toggle.setChecked(True)
    assert window.debug_panel.isVisible()
    window.poll_state()
    assert "100.0 BPM" in window.debug_panel.tempo_label.text()

    # Closing the window while jamming stops the session and leaves no worker threads
    window.close()
    assert not window.is_jamming
    assert not session.is_running
    assert session.note_tracker.active_note is None
    jammate_threads = [
        t for t in threading.enumerate() if t.name.startswith("jammate-") and t.is_alive()
    ]
    assert jammate_threads == []


def test_main_window_reports_background_warmup_and_unavailable_ai(
    qapp: QApplication,
    fake_stream,
) -> None:
    del qapp, fake_stream
    gate = threading.Event()

    def slow_failing_warmup(_size: str) -> None:
        gate.wait(timeout=2.0)
        raise RuntimeError("weights missing")

    window = MainWindow(
        JamMateConfig(
            analysis={"tempo": TempoConfig(manual_bpm=100.0)},
            ai=AccompanimentConfig(enabled=True),
        ),
        session_factory=lambda cfg: JamSession(
            cfg,
            engine_factory=lambda audio: AudioEngine(audio, INPUT_DEVICE, OUTPUT_DEVICE),
            accompaniment_factory=lambda ai_cfg, _sr: NullAccompaniment(
                unavailable_reason="weights missing",
                style=ai_cfg.style,
                follow_improvise=ai_cfg.follow_improvise,
            ),
        ),
        inventory_provider=_fake_inventory,
        warmup_fn=slow_failing_warmup,
        preload_ai=True,
        shutdown_mlx_on_close=False,
    )
    window.show()
    try:
        assert window.status_label.text() == "Loading AI model..."
        assert window.warmup_progress.isVisible()

        gate.set()
        if window._warmup_thread is not None:
            window._warmup_thread.join(timeout=2.0)
        window.poll_state()
        assert window.status_label.text() == "Ready (AI unavailable)"
        assert not window.warmup_progress.isVisible()
        assert window.ai_notice_label.isVisible()
        assert "uv run mrt models download" in window.ai_notice_label.text()

        assert window.start_jam()
        window.poll_state()
        assert "AI unavailable" in window.status_label.text()
    finally:
        gate.set()
        window.close()


def test_debug_panel_formats_default_and_populated_diagnostics(qapp: QApplication) -> None:
    del qapp
    panel = DebugPanel()
    assert "-- Hz" in panel.pitch_label.text()
    assert "-- BPM" in panel.tempo_label.text()

    panel.update_diagnostics(
        DebugDiagnostics(
            rms_dbfs=-18.4,
            peak_dbfs=-6.2,
            pitch_hz=82.4,
            note_name="E2",
            pitch_confidence=0.92,
            bpm=92.5,
            tempo_confidence=0.85,
            tempo_locked=True,
            beat=3,
            bar=4,
            beat_phase=0.61,
            intensity=0.73,
            drum_state="playing",
            drum_pattern="stoner_rock_mid",
            ai_status="running",
            ai_buffer_seconds=0.32,
            ai_ms_per_frame=24.1,
            input_overflows=0,
            output_underflows=1,
            ai_underruns=2,
        )
    )
    assert panel.pitch_label.text() == "E2 (82.4 Hz, conf 0.92)"
    assert panel.tempo_label.text() == "92.5 BPM (conf 0.85, locked: yes)"
    assert panel.beat_label.text() == "beat 3/4, bar 4, phase 0.61"
    assert panel.drum_pattern_label.text() == "stoner_rock_mid (playing)"
    assert panel.ai_label.text() == "running | buf 320 ms | 24.1 ms/frame"
    assert panel.xruns_label.text() == "1 (in 0, out 1, ai 2)"


def test_main_window_record_toggle_and_preferences_persistence(
    qapp: QApplication,
    fake_stream,
    tmp_path,
) -> None:
    del qapp, fake_stream
    import numpy as np
    import soundfile as sf

    from jammate.config import RecordingConfig, load_preferences

    prefs_path = tmp_path / "settings.json"
    recordings_dir = tmp_path / "recordings"
    base_cfg = JamMateConfig(recording=RecordingConfig(output_dir=recordings_dir))

    opened_folders: list = []

    window1 = MainWindow(
        base_cfg,
        session_factory=_null_session_factory,
        inventory_provider=_fake_inventory,
        preload_ai=False,
        shutdown_mlx_on_close=False,
        preferences_path=prefs_path,
        folder_opener=lambda p: opened_folders.append(p),
    )
    window1.show()
    try:
        assert window1.open_recordings_button.text() == "Open Folder"
        assert "guitar.wav" in window1.record_stems_checkbox.toolTip()
        assert "bass.wav" in window1.record_stems_checkbox.toolTip()
        assert "drums.wav" in window1.record_stems_checkbox.toolTip()
        assert "master.wav" in window1.record_stems_checkbox.toolTip()
        assert "recordings/" in window1.record_toggle.toolTip()
        assert "Finder" in window1.open_recordings_button.toolTip()
        window1.open_recordings_button.click()
        assert opened_folders == [recordings_dir]
        assert recordings_dir.is_dir()

        # Change devices, style, and volumes; verify preferences save on change
        usb_in = window1.input_combo.findData("USB Audio CODEC")
        usb_out = window1.output_combo.findData("USB Audio CODEC")
        window1.input_combo.setCurrentIndex(usb_in)
        window1.output_combo.setCurrentIndex(usb_out)
        window1.style_combo.setCurrentIndex(window1.style_combo.findData("funk"))
        window1.drums_volume_slider.setValue(110)
        window1.ai_volume_slider.setValue(60)

        saved = load_preferences(prefs_path)
        assert saved.input_device_name == "USB Audio CODEC"
        assert saved.output_device_name == "USB Audio CODEC"
        assert saved.style == "funk"
        assert saved.drums_gain == pytest.approx(1.1)
        assert saved.ai_gain == pytest.approx(0.6)

        # Toggle recording on during a jam and feed a callback block
        assert window1.record_toggle.text() == "Record"
        assert window1.start_jam()
        session = window1.session
        assert session is not None
        assert not session.is_recording

        window1.record_toggle.setChecked(True)
        assert window1.record_toggle.text() == "Recording"
        assert session.is_recording
        rec_path = session.recorder.file_path
        assert rec_path is not None

        indata = np.full((128, 1), 0.25, dtype=np.float32)
        outdata = np.zeros((128, 2), dtype=np.float32)
        session.engine.processor.process(indata, outdata)

        # Stop master recording, enable Stems checkbox, and record 128 frames of stems
        window1.record_toggle.setChecked(False)
        assert not session.is_recording
        window1.record_stems_checkbox.setChecked(True)
        window1.record_toggle.setChecked(True)
        assert session.is_recording
        assert session.stem_recorder.is_recording
        stem_dir = session.stem_recorder.dir_path
        assert stem_dir is not None
        session.engine.processor.process(indata, outdata)
    finally:
        window1.close()
    assert rec_path.is_file()
    info = sf.info(rec_path)
    assert info.frames == 128
    assert info.channels == 2
    assert (stem_dir / "guitar.wav").is_file()
    assert (stem_dir / "drums.wav").is_file()
    assert (stem_dir / "bass.wav").is_file()
    assert (stem_dir / "master.wav").is_file()
    assert sf.info(stem_dir / "bass.wav").frames == 128
    assert sf.info(stem_dir / "bass.wav").channels == 1
    assert sf.info(stem_dir / "guitar.wav").frames == 128
    assert sf.info(stem_dir / "guitar.wav").channels == 2
    assert sf.info(stem_dir / "master.wav").frames == 128

    # A second MainWindow launched with the same preferences_path restores all saved settings
    window2 = MainWindow(
        JamMateConfig(),
        session_factory=_null_session_factory,
        inventory_provider=_fake_inventory,
        preload_ai=False,
        shutdown_mlx_on_close=False,
        preferences_path=prefs_path,
    )
    try:
        assert window2.selected_input_device_name == "USB Audio CODEC"
        assert window2.selected_output_device_name == "USB Audio CODEC"
        assert window2.selected_style == "funk"
        assert window2.drums_gain == pytest.approx(1.1)
        assert window2.ai_gain == pytest.approx(0.6)
    finally:
        window2.close()


def test_main_window_instrument_model_quality_and_hotplug_device_refresh(
    qapp: QApplication,
    fake_stream,
    tmp_path,
) -> None:
    del qapp, fake_stream
    from jammate.config import load_preferences

    prefs_path = tmp_path / "settings.json"
    usb_connected = False

    def dynamic_inventory() -> DeviceInventory:
        devs = [
            make_device(0, "Built-in Microphone", inputs=1, outputs=0),
            make_device(1, "Built-in Output", inputs=0, outputs=2),
        ]
        if usb_connected:
            devs.append(make_device(2, "USB Audio CODEC", inputs=2, outputs=2))
        return DeviceInventory(
            devices=tuple(devs),
            default_input_index=0,
            default_output_index=1,
        )

    window = MainWindow(
        JamMateConfig(),
        session_factory=_null_session_factory,
        inventory_provider=dynamic_inventory,
        preload_ai=False,
        shutdown_mlx_on_close=False,
        preferences_path=prefs_path,
    )
    window.show()
    try:
        # Initially USB Audio CODEC is not plugged in
        assert window.input_combo.findData("USB Audio CODEC") == -1
        assert window.output_combo.findData("USB Audio CODEC") == -1

        # Plug in USB Audio CODEC and click the Refresh button
        usb_connected = True
        window.refresh_devices_button.click()
        usb_in = window.input_combo.findData("USB Audio CODEC")
        usb_out = window.output_combo.findData("USB Audio CODEC")
        assert usb_in >= 0
        assert usb_out >= 0
        window.input_combo.setCurrentIndex(usb_in)
        window.output_combo.setCurrentIndex(usb_out)

        # Select Electric Guitar and High Quality (mrt2_base)
        guitar_idx = window.instrument_combo.findData("guitar")
        base_model_idx = window.model_size_combo.findData("mrt2_base")
        assert guitar_idx >= 0
        assert base_model_idx >= 0
        window.instrument_combo.setCurrentIndex(guitar_idx)
        window.model_size_combo.setCurrentIndex(base_model_idx)
        assert window.selected_instrument == "guitar"
        assert window.selected_model_size == "mrt2_base"

        saved = load_preferences(prefs_path)
        assert saved.instrument == "guitar"
        assert saved.model_size == "mrt2_base"

        # Start jamming: Refresh and AI Model combo are disabled while jamming
        assert window.start_jam()
        assert not window.refresh_devices_button.isEnabled()
        assert not window.model_size_combo.isEnabled()
        session = window.session
        assert session is not None
        assert session.instrument == "guitar"
        assert session.config.ai.model_size == "mrt2_base"

        # Feed a guitar power chord event and verify chord display in MainWindow + DebugPanel
        session._handle_event(
            PitchEvent(
                frame_index=4_800,
                timestamp_seconds=0.1,
                midi_note=40,
                frequency_hz=82.41,
                confidence=0.93,
                chord_notes=(40, 47, 52),
                chord_type="power",
            )
        )
        window.poll_state()
        assert window.note_label.text() == "E5"
        assert window.debug_panel.instrument_label.text() == "guitar (power)"
        assert window.debug_panel.ai_model_label.text() == "mrt2_base"

        # Live switch to bass during the session
        bass_idx = window.instrument_combo.findData("bass")
        window.instrument_combo.setCurrentIndex(bass_idx)
        assert session.instrument == "bass"

        # Stop jamming, unplug USB Audio CODEC, and click Refresh -> falls back to System Default
        window.stop_jam()
        assert window.refresh_devices_button.isEnabled()
        assert window.model_size_combo.isEnabled()
        usb_connected = False
        window.refresh_devices_button.click()
        assert window.input_combo.findData("USB Audio CODEC") == -1
        assert window.output_combo.findData("USB Audio CODEC") == -1
        assert window.selected_input_device_name is None
        assert window.selected_output_device_name is None
    finally:
        window.close()


def test_main_window_manual_overrides_tap_tempo_meter_and_reset_context(
    qapp: QApplication,
    fake_stream,
    tmp_path,
) -> None:
    del qapp, fake_stream
    from jammate.config import load_preferences

    prefs_path = tmp_path / "settings.json"
    window = MainWindow(
        JamMateConfig(),
        session_factory=_null_session_factory,
        inventory_provider=_fake_inventory,
        preload_ai=False,
        shutdown_mlx_on_close=False,
        preferences_path=prefs_path,
    )
    window.show()
    try:
        # Initially Auto BPM is checked, meter is 4/4 (4 beat dots), Key is Auto
        assert window.auto_bpm_checkbox.isChecked()
        assert not window.manual_bpm_spinbox.isEnabled()
        assert window.selected_meter == "4/4"
        assert len(window.beat_dots) == 4
        assert window.selected_manual_key is None

        # Start jamming
        assert window.start_jam()
        session = window.session
        assert session is not None

        # Tap tempo 4 times spaced 0.5 s apart -> 120 BPM, unchecks Auto BPM and locks session
        assert window.tap_tempo(10.0) is None
        assert window.tap_tempo(10.5) == pytest.approx(120.0)
        assert window.tap_tempo(11.0) == pytest.approx(120.0)
        assert window.tap_tempo(11.5) == pytest.approx(120.0)
        assert not window.auto_bpm_checkbox.isChecked()
        assert window.manual_bpm_spinbox.isEnabled()
        assert window.manual_bpm_spinbox.value() == 120
        assert session.state.bpm == pytest.approx(120.0)
        assert session.state.tempo_locked is True
        assert window.bpm_label.text() == "120 BPM"

        # Adjust manual BPM spinbox directly -> 132 BPM
        window.manual_bpm_spinbox.setValue(132)
        assert session.state.bpm == pytest.approx(132.0)
        assert window.bpm_label.text() == "132 BPM"

        # Switch meter to 3/4 -> 3 beat dots visible, then 6/8 -> 6 beat dots visible
        idx_3_4 = window.meter_combo.findData("3/4")
        assert idx_3_4 >= 0
        window.meter_combo.setCurrentIndex(idx_3_4)
        assert window.selected_meter == "3/4"
        assert len(window.beat_dots) == 3
        assert session.meter == "3/4"
        assert session.beat_clock.beats_per_bar == 3
        assert load_preferences(prefs_path).meter == "3/4"

        idx_6_8 = window.meter_combo.findData("6/8")
        assert idx_6_8 >= 0
        window.meter_combo.setCurrentIndex(idx_6_8)
        assert window.selected_meter == "6/8"
        assert len(window.beat_dots) == 6
        assert session.meter == "6/8"
        assert session.beat_clock.beats_per_bar == 6

        # Select manual Key override -> E minor
        key_idx = window.key_override_combo.findData("E minor")
        assert key_idx >= 0
        window.key_override_combo.setCurrentIndex(key_idx)
        assert window.selected_manual_key == "E minor"
        assert session.state.estimated_key == "E"
        assert session.state.estimated_mode == "minor"
        assert session.state.harmonic_confidence == pytest.approx(1.0)

        # Re-enable Auto BPM and click Reset Context -> clears tempo lock while stream stays running
        window.auto_bpm_checkbox.setChecked(True)
        assert not window.manual_bpm_spinbox.isEnabled()
        window.key_override_combo.setCurrentIndex(0)  # Auto
        window.reset_context_button.click()
        assert window.is_jamming
        assert session.state.tempo_locked is False
        assert session.state.bpm is None
        assert session.state.estimated_key is None
        assert window.debug_panel.midi_label.text() == "disabled"
    finally:
        window.close()


def test_midi_input_selector_in_gui(
    qapp: QApplication,
    fake_stream,
    tmp_path: Path,
) -> None:
    from PySide6.QtWidgets import QLabel

    prefs_path = tmp_path / "settings.json"
    window = MainWindow(
        JamMateConfig(),
        session_factory=_null_session_factory,
        inventory_provider=_fake_inventory,
        midi_inventory_provider=lambda: ["KeyStep 37", "Launchkey Mini"],
        preload_ai=False,
        shutdown_mlx_on_close=False,
        preferences_path=prefs_path,
    )
    window.show()
    try:
        # MIDI In is hidden from the visible UI layout (Issue #1)
        assert not window.midi_combo.isVisible()
        visible_labels = [lbl.text() for lbl in window.findChildren(QLabel) if lbl.isVisible()]
        assert "MIDI In" not in visible_labels

        assert window.selected_midi_input_name is None
        keystep_idx = window.midi_combo.findData("KeyStep 37")
        assert keystep_idx >= 0
        window.midi_combo.setCurrentIndex(keystep_idx)
        assert window.selected_midi_input_name == "KeyStep 37"
        assert load_preferences(prefs_path).midi_input_name == "KeyStep 37"
    finally:
        window.close()


def test_step_8_3_input_channels_band_mixer_groove_shoegaze_and_right_debug_panel(
    qapp: QApplication,
    fake_stream,
    tmp_path: Path,
) -> None:
    del qapp, fake_stream
    prefs_path = tmp_path / "settings.json"
    window = MainWindow(
        JamMateConfig(),
        session_factory=_null_session_factory,
        inventory_provider=_fake_inventory,
        preload_ai=False,
        shutdown_mlx_on_close=False,
        preferences_path=prefs_path,
    )
    window.show()
    try:
        # 1. Right-side DebugPanel layout (Issue #5)
        assert window.main_hbox.count() == 2
        assert window.main_hbox.itemAt(0).widget() is window.controls_panel
        assert window.main_hbox.itemAt(1).widget() is window.debug_panel
        assert not window.debug_panel.isVisible()
        window.debug_toggle.setChecked(True)
        assert window.debug_panel.isVisible()
        window.debug_toggle.setChecked(False)
        assert not window.debug_panel.isVisible()

        # 2. Beginner-friendly Groove combo (Issue #6) & Shoegaze genre (Follow-up #1)
        assert window.groove_label.text() == "Groove"
        assert "4 Beats" in window.meter_combo.itemText(window.meter_combo.findData("4/4"))
        assert "3 Beats" in window.meter_combo.itemText(window.meter_combo.findData("3/4"))
        assert "6 Beats" in window.meter_combo.itemText(window.meter_combo.findData("6/8"))
        assert "Standard" in window.meter_combo.toolTip()
        shoegaze_idx = window.style_combo.findData("shoegaze")
        assert shoegaze_idx >= 0
        assert window.style_combo.itemText(shoegaze_idx) == "Shoegaze"

        # 3. Dynamic Input Channel detection & selector (Follow-up #2)
        # Default input is Built-in Microphone (1 channel) -> only "Channel 1 (Mono)"
        assert window.input_channel_combo.count() == 1
        assert window.input_channel_combo.itemText(0) == "Channel 1 (Mono)"
        assert window.selected_input_channel_index == 0

        # Select USB Audio CODEC (2 input channels) -> Channel 1, Channel 2, All Channels (Sum)
        usb_in_idx = window.input_combo.findData("USB Audio CODEC")
        window.input_combo.setCurrentIndex(usb_in_idx)
        assert window.input_channel_combo.count() == 3
        assert window.input_channel_combo.itemText(0) == "Channel 1"
        assert window.input_channel_combo.itemData(0) == 0
        assert window.input_channel_combo.itemText(1) == "Channel 2"
        assert window.input_channel_combo.itemData(1) == 1
        assert "All Channels" in window.input_channel_combo.itemText(2)
        assert window.input_channel_combo.itemData(2) == -1

        # Select Channel 2 (index 1) and verify it persists and passes into JamSession
        ch2_idx = window.input_channel_combo.findData(1)
        window.input_channel_combo.setCurrentIndex(ch2_idx)
        assert window.selected_input_channel_index == 1
        assert load_preferences(prefs_path).input_channel_index == 1

        # 4. Separate Drums, Bass (AI), and Guitar (AI) mixer rows with live % labels (Issue #4b)
        assert window.mixer_header_label.text() == "Band Mixer — Volume"
        assert window.drums_volume_label.text() == "80%"
        assert window.bass_volume_label.text() == "70%"
        assert window.guitar_volume_label.text() == "70%"

        # Default instrument is "bass" -> Guitar (AI) enabled, Bass (AI) disabled
        assert window.selected_instrument == "bass"
        assert window.guitar_toggle.isEnabled()
        assert window.guitar_volume_slider.isEnabled()
        assert not window.bass_toggle.isEnabled()
        assert not window.bass_volume_slider.isEnabled()

        # Switch to Electric Guitar -> Bass (AI) enabled, Guitar (AI) disabled
        guitar_idx = window.instrument_combo.findData("guitar")
        window.instrument_combo.setCurrentIndex(guitar_idx)
        assert window.selected_instrument == "guitar"
        assert window.bass_toggle.isEnabled()
        assert window.bass_volume_slider.isEnabled()
        assert not window.guitar_toggle.isEnabled()
        assert not window.guitar_volume_slider.isEnabled()

        # Adjust Drums and Bass (AI) volume sliders -> live percentage labels update
        window.drums_volume_slider.setValue(135)
        window.bass_volume_slider.setValue(95)
        assert window.drums_volume_label.text() == "135%"
        assert window.bass_volume_label.text() == "95%"
        assert window.guitar_volume_label.text() == "95%"

        assert window.start_jam()
        assert not window.input_channel_combo.isEnabled()
        assert window.session is not None
        assert window.session.config.audio.input_channel_index == 1
        assert not window.session.engine.processor.ai_muted

        # Switch back to Bass live during jam -> Guitar (AI) toggle active, AI stays unmuted
        bass_idx = window.instrument_combo.findData("bass")
        window.instrument_combo.setCurrentIndex(bass_idx)
        assert window.selected_instrument == "bass"
        assert window.guitar_toggle.isEnabled()
        assert window.guitar_toggle.isChecked()
        assert not window.bass_toggle.isEnabled()
        assert not window.bass_toggle.isChecked()
        assert window.session.worker.instrument == "bass"
        assert not window.session.engine.processor.ai_muted

        window.stop_jam()
        assert window.input_channel_combo.isEnabled()
    finally:
        window.close()


def test_switching_model_size_triggers_background_warmup(
    qapp: QApplication,
    fake_stream,
    tmp_path: Path,
) -> None:
    del qapp, fake_stream
    warmed_models: list[str] = []
    prefs_path = tmp_path / "settings.json"
    window = MainWindow(
        JamMateConfig(),
        session_factory=_null_session_factory,
        inventory_provider=_fake_inventory,
        warmup_fn=warmed_models.append,
        preload_ai=True,
        shutdown_mlx_on_close=False,
        preferences_path=prefs_path,
    )
    window.show()
    try:
        if window._warmup_thread is not None:
            window._warmup_thread.join(timeout=2.0)
        assert warmed_models == ["mrt2_base"]

        small_idx = window.model_size_combo.findData("mrt2_small")
        assert small_idx >= 0
        window.model_size_combo.setCurrentIndex(small_idx)
        if window._warmup_thread is not None:
            window._warmup_thread.join(timeout=2.0)
        window.poll_state()
        assert warmed_models == ["mrt2_base", "mrt2_small"]
        assert load_preferences(prefs_path).model_size == "mrt2_small"
        assert window.status_label.text() == "Ready"
    finally:
        window.close()


def test_main_window_update_button_workflow_and_jam_lock(
    qapp: QApplication,
    fake_stream,
    tmp_path: Path,
) -> None:
    del qapp, fake_stream
    app_bundle = tmp_path / "Applications" / "Frelixon JamMate.app"
    (app_bundle / "Contents" / "MacOS").mkdir(parents=True)
    staged_app = tmp_path / "staged" / "Frelixon JamMate.app"
    staged_app.mkdir(parents=True)
    relaunched: list[tuple[Path, Path]] = []

    installed = InstalledBuildInfo(
        version="0.2.0",
        uv_lock_sha256="lock_1",
        standalone=True,
        github_repo="mfreliszka/jammate",
        app_bundle_path=app_bundle,
    )
    release = ReleaseManifest(
        version="9.9.9",
        tag_name="v9.9.9",
        uv_lock_sha256="lock_1",
        patch_url="https://example.test/patch.tar.gz",
        patch_sha256="abc",
        patch_size_bytes=2 * 1024 * 1024,
        full_url="https://example.test/full.tar.gz",
        full_sha256="def",
        full_size_bytes=10 * 1024 * 1024,
        notes="Bug fixes",
    )
    controller = AppUpdateController(
        installed_info=installed,
        fetch_fn=lambda _repo: release,
        stage_fn=lambda _inst, _rel, on_prog, on_apply: (
            on_prog(1024 * 1024, 2 * 1024 * 1024),
            on_apply(),
            staged_app,
        )[-1],
        relaunch_fn=lambda target, staged: relaunched.append((target, staged)),
    )

    window = MainWindow(
        JamMateConfig(),
        session_factory=_null_session_factory,
        inventory_provider=_fake_inventory,
        preload_ai=False,
        shutdown_mlx_on_close=False,
        update_controller=controller,
        auto_check_updates=True,
    )
    window.show()
    try:
        controller.join(timeout_seconds=2.0)
        window.poll_state()
        assert window.version_label.text() == "v0.2.0"
        assert window.update_button.text() == "Update (v9.9.9)"
        assert window.update_button.isEnabled()

        # Disabled while actively jamming
        assert window.start_jam()
        window.poll_state()
        assert not window.update_button.isEnabled()

        window.stop_jam()
        window.poll_state()
        assert window.update_button.isEnabled()

        # Click Update -> installs, triggers relaunch callback, closes cleanly
        window.update_button.click()
        controller.join(timeout_seconds=2.0)
        window.poll_state()
        assert relaunched == [(app_bundle, staged_app)]
        jammate_threads = [
            t for t in threading.enumerate() if t.name.startswith("jammate-") and t.is_alive()
        ]
        assert jammate_threads == []
    finally:
        window.close()


def test_main_window_mid_jam_toggles_usb_channel_auto_sum_and_silent_input_notice(
    qapp: QApplication,
    fake_stream,
    tmp_path: Path,
) -> None:
    del qapp, fake_stream
    import numpy as np

    prefs_path = tmp_path / "settings.json"
    window = MainWindow(
        JamMateConfig(),
        session_factory=_null_session_factory,
        inventory_provider=_fake_inventory,
        preload_ai=False,
        shutdown_mlx_on_close=False,
        preferences_path=prefs_path,
    )
    window.show()
    try:
        # Switching from 1-ch Built-in Mic to 2-ch USB Audio CODEC auto-selects All Channels (-1)
        usb_in = window.input_combo.findData("USB Audio CODEC")
        window.input_combo.setCurrentIndex(usb_in)
        assert window.selected_input_channel_index == -1

        # Start jam with BOTH Drums and Guitar (AI) toggled OFF, then toggle both ON mid-jam
        window.drums_toggle.setChecked(False)
        window.ai_toggle.setChecked(False)
        assert window.start_jam()
        session = window.session
        assert session is not None
        assert session.config.ai.enabled is True
        assert session.engine.processor.drums_muted is True
        assert session.engine.processor.ai_muted is True

        window.drums_toggle.setChecked(True)
        window.ai_toggle.setChecked(True)
        assert session.engine.processor.drums_muted is False
        assert session.engine.processor.ai_muted is False

        # Feed >= 3.6 s of dead-silent zeros (-80 dBFS) -> actionable Microphone / Channel notice
        silent_chunks = np.zeros((360 * 480, 1), dtype=np.float32)
        for offset in range(0, len(silent_chunks), 4800):
            session.engine.input_ring.write(silent_chunks[offset : offset + 4800])
            session.worker.process_available()
        window.poll_state()
        assert window.ai_notice_label.isVisible()
        assert "Microphone" in window.ai_notice_label.text()
        assert "All Channels" in window.ai_notice_label.text()
    finally:
        window.close()
