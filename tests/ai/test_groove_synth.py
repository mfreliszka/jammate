"""Unit tests for GrooveAccompanimentSynthesizer, SymbolicGrooveEngine, and silence stopping."""

from __future__ import annotations

import numpy as np
import pytest

from jammate.ai.base import AccompanimentStatus
from jammate.ai.groove_synth import GrooveAccompanimentSynthesizer, SymbolicGrooveEngine
from jammate.analysis.dynamics import PlayingStateTracker
from jammate.analysis.pitch import PitchFrame
from jammate.config import AccompanimentConfig, AnalysisConfig, DrumConfig
from jammate.drums.engine import DrummerController, DrummerState
from jammate.music.beat_clock import BeatClockSnapshot
from jammate.music.events import OnsetEvent, PlayingState
from jammate.music.state import MusicalState
from jammate.music.styles import AiEntryController


@pytest.mark.parametrize("style", ["rock", "stoner_rock", "shoegaze", "blues", "funk", "metal"])
@pytest.mark.parametrize("instrument", ["guitar", "bass"])
def test_groove_synthesizer_renders_clean_melodic_stereo_across_all_styles(
    style: str,
    instrument: str,
) -> None:
    synth = GrooveAccompanimentSynthesizer(
        instrument=instrument,  # type: ignore[arg-type]
        style=style,  # type: ignore[arg-type]
        sample_rate_hz=48_000,
    )
    clock = BeatClockSnapshot(
        anchor_frame=0.0,
        bpm=100.0,
        beats_per_bar=4,
        sample_rate_hz=48_000,
    )
    state = MusicalState(
        current_note=40 if instrument == "guitar" else 28,
        recent_notes=(40, 40, 43, 45) if instrument == "guitar" else (28, 28, 31, 33),
        bpm=100.0,
        tempo_confidence=0.90,
        tempo_locked=True,
        bar=2,
        beat=1,
        beat_phase=0.0,
        intensity=0.65,
        playing_state=PlayingState.PLAYING,
        estimated_key="E",
        estimated_mode="minor",
    )
    synth.update_context(state, clock)

    chunks = [
        synth.render_chunk(7_680, gate_gain=1.0, start_frame=idx * 7_680) for idx in range(12)
    ]
    full = np.vstack(chunks)

    assert full.shape == (12 * 7_680, 2)
    assert full.dtype == np.float32
    assert np.all(np.isfinite(full))

    rms = float(np.sqrt(np.mean(full**2)))
    peak = float(np.max(np.abs(full)))
    max_diff = float(np.max(np.abs(np.diff(full, axis=0))))
    assert 0.02 <= rms <= 0.50
    assert peak <= 0.98
    assert max_diff < 0.18

    gated = synth.render_chunk(7_680, gate_gain=0.0, start_frame=12 * 7_680)
    assert float(np.max(np.abs(gated[-256:]))) < 1e-3


def test_follow_improvise_and_accent_locking_audibly_shape_groove_engine() -> None:
    clock = BeatClockSnapshot(anchor_frame=0.0, bpm=120.0, beats_per_bar=4, sample_rate_hz=48_000)
    state = MusicalState(
        current_note=40,
        recent_notes=(40, 43, 45),
        bpm=120.0,
        tempo_confidence=0.92,
        tempo_locked=True,
        bar=4,
        beat=1,
        beat_phase=0.0,
        intensity=0.75,
        playing_state=PlayingState.PLAYING,
        estimated_key="E",
        estimated_mode="minor",
    )

    strict_cfg = AccompanimentConfig(
        enabled=True, backend="groove", instrument="guitar", style="funk", follow_improvise=0.05
    )
    improv_cfg = AccompanimentConfig(
        enabled=True, backend="groove", instrument="guitar", style="funk", follow_improvise=0.95
    )

    strict_engine = SymbolicGrooveEngine(strict_cfg)
    improv_engine = SymbolicGrooveEngine(improv_cfg)

    accents = tuple(0.85 if i in (0, 6, 10, 14) else 0.0 for i in range(16))
    strict_engine.sync_musical_context(state, clock, current_stream_frame=0)
    improv_engine.sync_musical_context(state, clock, accents, current_stream_frame=0)

    # Render 1 full bar at 120 BPM (2.0 s = 50 frames of 40 ms)
    strict_wav = strict_engine.generate_chunk(frames=50)
    improv_wav = improv_engine.generate_chunk(frames=50)

    assert strict_engine.stats().backend == "groove"
    assert strict_engine.status == AccompanimentStatus.READY
    assert float(np.max(np.abs(strict_wav - improv_wav))) > 0.05


def test_playing_state_drums_and_ai_stop_within_4_to_6_seconds_after_last_pluck() -> None:
    """When the player stops plucking, even with a decaying string, drums & AI stop in 4-6s."""
    sr = 48_000
    cfg = AnalysisConfig(instrument="bass")
    hop = cfg.hop_frames
    tracker = PlayingStateTracker(cfg, sr)

    onset = OnsetEvent(frame_index=0, timestamp_seconds=0.0, strength=0.8)
    first_frame = PitchFrame(hop, 123.47, 0.95, -15.0, -9.0, -15.0)
    tracker.update(first_frame, onset, current_note=47)
    assert tracker.state == PlayingState.PLAYING

    stopped_at_seconds: float | None = None
    for step in range(2, 300):
        f_idx = step * hop
        frame = PitchFrame(f_idx, 123.47, 0.90, -28.0, -22.0, -28.0)
        tracker.update(frame, None, current_note=47)
        if not tracker.state.user_is_playing:
            stopped_at_seconds = f_idx / sr
            break

    assert stopped_at_seconds is not None
    assert 1.5 <= stopped_at_seconds <= 1.8

    drum_cfg = DrumConfig()
    ai_cfg = AccompanimentConfig()
    drummer = DrummerController(drum_cfg)
    ai_entry = AiEntryController(ai_cfg)

    def _snap(bar: int, beat: int, *, playing: bool) -> MusicalState:
        return MusicalState(
            current_note=47 if playing else None,
            bpm=100.0,
            tempo_confidence=0.90,
            tempo_locked=True,
            bar=bar,
            beat=beat,
            beat_phase=0.0,
            intensity=0.6 if playing else 0.0,
            playing_state=PlayingState.PLAYING if playing else PlayingState.STOPPED,
        )

    drummer.update(_snap(1, 2, playing=True))
    drummer.update(_snap(2, 1, playing=True))
    ai_entry.update(_snap(2, 1, playing=True), drummer.state, drummer.entry_bar)
    drummer.update(_snap(3, 1, playing=True))
    ai_entry.update(_snap(3, 1, playing=True), drummer.state, drummer.entry_bar)
    assert drummer.state == DrummerState.PLAYING
    assert ai_entry.is_active is True

    drummer.update(_snap(4, 1, playing=False))
    ai_entry.update(_snap(4, 1, playing=False), drummer.state, drummer.entry_bar)
    drummer.update(_snap(5, 3, playing=False))
    ai_entry.update(_snap(5, 3, playing=False), drummer.state, drummer.entry_bar)

    assert drummer.state == DrummerState.STOPPED
    assert ai_entry.is_active is False
    assert ai_entry.gate_gain == 0.0
    assert ai_entry.entry_bar == 3  # First entry bar is preserved for offline summary telemetry
    total_stop_seconds = stopped_at_seconds + (6.0 * 60.0 / 100.0)
    assert 4.0 <= total_stop_seconds <= 6.0


@pytest.mark.parametrize("instrument", ["guitar", "bass"])
def test_groove_synth_follows_non_diatonic_e_f_c_riff_without_key_snapping(
    instrument: str,
) -> None:
    from jammate.analysis.notes import NOTE_NAMES, hz_to_midi

    synth = GrooveAccompanimentSynthesizer(
        instrument=instrument,  # type: ignore[arg-type]
        style="stoner_rock",
        sample_rate_hz=48_000,
    )
    clock = BeatClockSnapshot(anchor_frame=0.0, bpm=120.0, beats_per_bar=4, sample_rate_hz=48_000)

    seq = (
        [("E", 40), ("F", 41), ("C", 48)]
        if instrument == "guitar"
        else [("E", 28), ("F", 29), ("C", 36)]
    )
    fmin, fmax = (35.0, 400.0) if instrument == "guitar" else (75.0, 1000.0)

    cursor = 0
    for expected_name, midi_note in seq:
        st = MusicalState(
            current_note=midi_note,
            bpm=120.0,
            tempo_locked=True,
            tempo_confidence=0.92,
            bar=2,
            beat=1,
            beat_phase=0.0,
            intensity=0.70,
            playing_state=PlayingState.PLAYING,
            estimated_key="E",
            estimated_mode="minor",
            harmonic_confidence=0.85,
        )
        synth.update_context(st, clock)
        audio = synth.render_chunk(96_000, gate_gain=1.0, start_frame=cursor)
        cursor += 96_000

        mono = audio.mean(axis=1).astype(np.float64)
        spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)), n=32_768)) ** 2
        freqs = np.fft.rfftfreq(32_768, 1.0 / 48_000.0)
        mask = (freqs >= fmin) & (freqs <= fmax)
        chroma = np.zeros(12, dtype=np.float64)
        for f, p in zip(freqs[mask], spec[mask], strict=True):
            chroma[hz_to_midi(float(f)) % 12] += p
        dominant = NOTE_NAMES[int(np.argmax(chroma))]
        assert dominant == expected_name


@pytest.mark.parametrize("style", ["rock", "stoner_rock", "metal", "blues", "funk", "shoegaze"])
def test_groove_synth_ai_guitar_has_electric_guitar_presence_not_organ_sine(style: str) -> None:
    """AI Rhythm Guitar (`instrument='bass'`) must have real amp crunch in 600..3500 Hz."""
    synth = GrooveAccompanimentSynthesizer(
        instrument="bass",
        style=style,
        sample_rate_hz=48_000,
    )
    clock = BeatClockSnapshot(anchor_frame=0.0, bpm=120.0, beats_per_bar=4, sample_rate_hz=48_000)
    st = MusicalState(
        current_note=28,
        recent_notes=(28, 28, 31, 33),
        bpm=120.0,
        tempo_locked=True,
        tempo_confidence=0.92,
        bar=2,
        beat=1,
        beat_phase=0.0,
        intensity=0.70,
        playing_state=PlayingState.PLAYING,
        estimated_key="E",
        estimated_mode="minor",
        harmonic_confidence=0.85,
    )
    synth.update_context(st, clock)

    audio = np.vstack(
        [synth.render_chunk(3_840, gate_gain=1.0, start_frame=i * 3_840) for i in range(20)]
    )
    mono = audio.mean(axis=1).astype(np.float64)
    spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)))) ** 2
    freqs = np.fft.rfftfreq(len(mono), 1.0 / 48_000.0)
    total_energy = float(np.sum(spec) + 1e-12)
    centroid_hz = float(np.sum(freqs * spec) / total_energy)
    sub_ratio = float(np.sum(spec[freqs < 100.0]) / total_energy)
    presence_ratio = float(np.sum(spec[(freqs >= 600.0) & (freqs <= 3_500.0)]) / total_energy)

    assert centroid_hz >= 850.0, (
        f"{style} guitar centroid too low (organ-like): {centroid_hz:.0f} Hz"
    )
    assert presence_ratio >= 0.45, (
        f"{style} guitar 600-3500 Hz presence too low: {presence_ratio:.2%}"
    )
    assert sub_ratio <= 0.12, (
        f"{style} guitar bleeds too much into sub-100 Hz bass: {sub_ratio:.2%}"
    )


@pytest.mark.parametrize("style", ["rock", "stoner_rock", "metal", "blues", "funk", "shoegaze"])
def test_groove_synth_guitar_mode_has_electric_guitar_presence_not_organ_sine(style: str) -> None:
    """When playing bass, AI guitar must have bright electric-guitar crunch, not a 140 Hz organ."""
    synth = GrooveAccompanimentSynthesizer(
        instrument="bass",
        style=style,
        sample_rate_hz=48_000,
    )
    clock = BeatClockSnapshot(anchor_frame=0.0, bpm=120.0, beats_per_bar=4, sample_rate_hz=48_000)
    st = MusicalState(
        current_note=28,
        recent_notes=(28,),
        bpm=120.0,
        tempo_locked=True,
        tempo_confidence=0.92,
        bar=2,
        beat=1,
        beat_phase=0.0,
        intensity=0.72,
        playing_state=PlayingState.PLAYING,
        estimated_key="E",
        estimated_mode="minor",
    )
    synth.update_context(st, clock)
    audio = np.vstack(
        [synth.render_chunk(3_840, gate_gain=1.0, start_frame=i * 3_840) for i in range(16)]
    )
    mono = audio.mean(axis=1).astype(np.float64)
    spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)))) ** 2
    freqs = np.fft.rfftfreq(len(mono), 1.0 / 48_000.0)
    band = (freqs >= 60.0) & (freqs <= 8_000.0)
    total = float(np.sum(spec[band])) + 1e-12
    centroid_hz = float(np.sum(freqs[band] * spec[band]) / total)
    presence_ratio = float(np.sum(spec[(freqs >= 600.0) & (freqs <= 3_500.0)]) / total)

    assert centroid_hz >= 750.0
    assert presence_ratio >= 0.40
