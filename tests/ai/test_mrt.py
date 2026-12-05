"""Tests for Mrt2Accompaniment, HybridAccompanimentEngine, and create_accompaniment_engine."""

from __future__ import annotations

import ast
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from magenta_rt.config import DRUM_PIANOROLL, MUSICCOCA, PIANOROLL_WITH_ONSETS

from jammate.ai.base import TOKEN_HELD, TOKEN_MASKED, TOKEN_OFF, TOKEN_ONSET, AccompanimentStatus
from jammate.ai.groove_synth import SymbolicGrooveEngine
from jammate.ai.mrt import (
    GUITAR_PIANOROLL_UPPER_CUTOFF_MIDI,
    MRT2_SAMPLES_PER_FRAME,
    AccompanimentToneFilter,
    HybridAccompanimentEngine,
    Mrt2Accompaniment,
    beat_crosses_window,
    create_accompaniment_engine,
)
from jammate.ai.null import NullAccompaniment
from jammate.config import AccompanimentConfig, JamMateConfig
from jammate.music.beat_clock import BeatClockSnapshot
from jammate.music.events import PlayingState
from jammate.music.state import MusicalState
from jammate.music.styles import get_style_preset
from jammate.session import JamSession


@dataclass(frozen=True)
class FakeWaveform:
    samples: np.ndarray
    sample_rate: int = 48_000


class FakeMrtSystem:
    """Fast deterministic double for `MagentaRT2System`."""

    def __init__(self, *, fail_after_calls: int | None = None, target_calls: int = 2) -> None:
        self.embedded_prompts: list[str] = []
        self.embed_use_mapper: list[bool] = []
        self.generate_calls: list[dict[str, Any]] = []
        self.fail_after_calls = fail_after_calls
        self._target_calls = target_calls
        self.reached_target = threading.Event()

    def embed_style(self, text_or_audio: str, *, use_mapper: bool = False) -> np.ndarray:
        self.embedded_prompts.append(text_or_audio)
        self.embed_use_mapper.append(bool(use_mapper))
        return np.array([len(text_or_audio), 1, 2, 3], dtype=np.int32)

    def tokenize_style(self, embedding: np.ndarray) -> np.ndarray:
        return embedding

    def generate(
        self,
        conditioning: dict[str, list[int] | np.ndarray] | None = None,
        cfg_scales: dict[str, float] | None = None,
        temperature: float | None = None,
        top_k: int | None = None,
        frames: int = 25,
        state: Any = None,
    ) -> tuple[FakeWaveform, int]:
        call_index = len(self.generate_calls)
        if self.fail_after_calls is not None and call_index >= self.fail_after_calls:
            raise RuntimeError("simulated MLX inference failure")
        cond_copy: dict[str, Any] = {}
        if conditioning is not None:
            for k, v in conditioning.items():
                cond_copy[k] = np.array(v, copy=True) if isinstance(v, np.ndarray) else list(v)
        self.generate_calls.append(
            {
                "conditioning": cond_copy,
                "cfg_scales": dict(cfg_scales or {}),
                "temperature": temperature,
                "top_k": top_k,
                "frames": frames,
                "state": state,
            }
        )
        if len(self.generate_calls) >= self._target_calls:
            self.reached_target.set()
        next_state = 1 if state is None else int(state) + 1
        t = np.arange(frames * MRT2_SAMPLES_PER_FRAME, dtype=np.float32) / 48_000.0
        wave = 0.22 * np.sin(2.0 * np.pi * 82.41 * t)
        samples = np.column_stack((wave, wave)).astype(np.float32)
        return FakeWaveform(samples=samples), next_state


def test_only_ai_mrt_imports_magenta_rt_in_src() -> None:
    """Architectural rule: no module outside `ai/mrt.py` imports `magenta_rt`."""
    src_root = Path(__file__).resolve().parents[2] / "src" / "jammate"
    offenders: list[str] = []
    for path in src_root.rglob("*.py"):
        if path.name == "mrt.py" and path.parent.name == "ai":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "magenta_rt" or alias.name.startswith("magenta_rt."):
                        offenders.append(str(path.relative_to(src_root)))
            elif (
                isinstance(node, ast.ImportFrom)
                and node.module
                and (node.module == "magenta_rt" or node.module.startswith("magenta_rt."))
            ):
                offenders.append(str(path.relative_to(src_root)))
    assert offenders == []


def test_mrt2_accompaniment_caches_styles_and_conditions_notes_and_drums() -> None:
    fake_sys = FakeMrtSystem()
    cfg = AccompanimentConfig(
        enabled=True,
        backend="mrt2",
        style="stoner_rock",
        instrument="guitar",
        chunk_frames=2,
        drum_token=0,
        follow_improvise=0.25,
    )
    engine = Mrt2Accompaniment(
        cfg,
        system_factory=lambda _size: fake_sys,
        preload_presets=True,
    )
    assert engine.status == AccompanimentStatus.READY
    assert len(fake_sys.embedded_prompts) == 6
    assert all(fake_sys.embed_use_mapper)

    engine.set_style("funk")
    engine.set_style("shoegaze")
    engine.set_style("stoner_rock")
    assert len(fake_sys.embedded_prompts) == 6

    engine.note_on(40)
    chunk1 = engine.generate_chunk()
    assert chunk1.shape == (2 * MRT2_SAMPLES_PER_FRAME, 2)
    assert engine.output_ring is not None
    assert engine.output_ring.available_frames() == 2 * MRT2_SAMPLES_PER_FRAME

    chunk2 = engine.generate_chunk()
    assert chunk2.shape == (2 * MRT2_SAMPLES_PER_FRAME, 2)

    engine.note_off(40)
    engine.generate_chunk()

    assert len(fake_sys.generate_calls) == 3
    call0, call1, call2 = fake_sys.generate_calls
    assert call0["state"] is None
    assert call1["state"] == 1
    assert call2["state"] == 2

    roll0 = call0["conditioning"][PIANOROLL_WITH_ONSETS.key]
    roll1 = call1["conditioning"][PIANOROLL_WITH_ONSETS.key]
    roll2 = call2["conditioning"][PIANOROLL_WITH_ONSETS.key]
    assert roll0[28] == TOKEN_ONSET
    assert roll1[28] == TOKEN_HELD
    assert np.all(roll2 == TOKEN_MASKED)

    assert call0["conditioning"][DRUM_PIANOROLL.key] == [0]
    assert MUSICCOCA.key in call0["conditioning"]
    assert call0["cfg_scales"]["drums"] == pytest.approx(6.0)

    engine.set_instrument("bass")
    assert engine.instrument == "bass"
    assert fake_sys.embedded_prompts[-1] == get_style_preset("stoner_rock").guitar_prompt
    engine.note_on(28)
    engine.generate_chunk()
    roll_bass_mode = fake_sys.generate_calls[-1]["conditioning"][PIANOROLL_WITH_ONSETS.key]
    assert roll_bass_mode[40] == TOKEN_ONSET
    assert roll_bass_mode[47] == TOKEN_ONSET
    assert roll_bass_mode[28] == TOKEN_MASKED


def test_mrt2_runs_genuine_neural_inference_and_beat_entrained_onset_pulsing() -> None:
    """Regression test: `sync_musical_context` must NOT bypass MLX `system.generate`."""
    fake_sys = FakeMrtSystem()
    cfg = AccompanimentConfig(enabled=True, backend="mrt2", chunk_frames=2)
    engine = Mrt2Accompaniment(
        cfg,
        system_factory=lambda _size: fake_sys,
        preload_presets=False,
    )
    clock = BeatClockSnapshot(anchor_frame=0.0, bpm=120.0, beats_per_bar=4, sample_rate_hz=48_000)
    assert beat_crosses_window(clock, 0, 3_840) is True
    assert beat_crosses_window(clock, 3_840, 7_680) is False

    state = MusicalState(
        playing_state=PlayingState.PLAYING,
        tempo_locked=True,
        bpm=120.0,
        tempo_confidence=0.9,
        beat=1,
        bar=1,
        beat_phase=0.0,
        intensity=0.7,
        current_note=40,
    )
    # Chunk 0 `[0, 3840)` crosses beat 1 -> TOKEN_ONSET (2)
    engine.sync_musical_context(state, clock, current_stream_frame=0)
    engine.generate_chunk()
    # Drain ring so available_frames == 0; advance stream to frame 3840 (`[3840, 7680)` mid-beat)
    buf = np.zeros((3_840, 2), dtype=np.float32)
    assert engine.output_ring is not None
    engine.output_ring.read(buf)
    engine.sync_musical_context(state, clock, current_stream_frame=3_840)
    engine.generate_chunk()
    engine.output_ring.read(buf)
    # Advance stream to frame 23,040 (`[23040, 26880)` crosses beat 2 @ 24,000) -> TOKEN_ONSET!
    engine.sync_musical_context(state, clock, current_stream_frame=23_040)
    engine.generate_chunk()

    assert len(fake_sys.generate_calls) == 3
    r0 = fake_sys.generate_calls[0]["conditioning"][PIANOROLL_WITH_ONSETS.key]
    r1 = fake_sys.generate_calls[1]["conditioning"][PIANOROLL_WITH_ONSETS.key]
    r2 = fake_sys.generate_calls[2]["conditioning"][PIANOROLL_WITH_ONSETS.key]
    assert r0[28] == TOKEN_ONSET
    assert r1[28] == TOKEN_HELD
    assert r2[28] == TOKEN_ONSET


def test_accompaniment_tone_filter_attenuates_high_frequencies_in_bass_mode() -> None:
    sr = 48_000
    t = np.arange(int(sr * 0.5), dtype=np.float64) / sr
    bass_100hz = np.column_stack(
        (np.sin(2 * np.pi * 100.0 * t), np.sin(2 * np.pi * 100.0 * t))
    ).astype(np.float32)
    high_2000hz = np.column_stack(
        (np.sin(2 * np.pi * 2000.0 * t), np.sin(2 * np.pi * 2000.0 * t))
    ).astype(np.float32)

    tone_filter = AccompanimentToneFilter(instrument="guitar", sample_rate_hz=sr)
    out_bass = tone_filter.process(bass_100hz)
    tone_filter.reset()
    out_high = tone_filter.process(high_2000hz)

    half = len(t) // 2
    rms_in = float(np.sqrt(np.mean(bass_100hz[half:] ** 2)))
    rms_bass = float(np.sqrt(np.mean(out_bass[half:] ** 2)))
    rms_high = float(np.sqrt(np.mean(out_high[half:] ** 2)))

    assert rms_bass / rms_in > 0.95
    attenuation_db = -20.0 * np.log10(max(rms_high, 1e-9) / rms_in)
    assert attenuation_db >= 24.0


def test_mrt2_worker_thread_maintains_lead_buffer_and_stops_cleanly() -> None:
    fake_sys = FakeMrtSystem(target_calls=2)
    cfg = AccompanimentConfig(
        enabled=True,
        backend="mrt2",
        chunk_frames=2,
        target_lead_seconds=0.16,
        ring_capacity_seconds=1.0,
    )
    engine = Mrt2Accompaniment(
        cfg,
        system_factory=lambda _size: fake_sys,
        preload_presets=False,
    )
    engine.start()
    try:
        assert fake_sys.reached_target.wait(timeout=2.0)
        assert engine.output_ring is not None
        assert engine.output_ring.available_frames() >= 3_840
    finally:
        engine.stop()
    assert not engine.is_running
    assert engine.status == AccompanimentStatus.STOPPED


def test_missing_weights_degrade_hybrid_to_groove_and_mrt2_to_null_with_guidance(
    fake_stream,
) -> None:
    del fake_stream

    def broken_factory(_size: str) -> FakeMrtSystem:
        raise FileNotFoundError("mrt2_small.safetensors not found")

    # 1. Explicit `backend="mrt2"` falls back to `NullAccompaniment(UNAVAILABLE)` with install cmd
    mrt2_cfg = JamMateConfig(ai=AccompanimentConfig(enabled=True, backend="mrt2"))
    session_mrt2 = JamSession(
        mrt2_cfg,
        accompaniment_factory=lambda ai_cfg, sr: create_accompaniment_engine(
            ai_cfg, sr, system_factory=broken_factory
        ),
    )
    assert isinstance(session_mrt2.ai.inner, NullAccompaniment)
    assert session_mrt2.ai.status == AccompanimentStatus.UNAVAILABLE
    assert "uv run mrt models download mrt2_base" in (session_mrt2.ai.stats().notice or "")
    session_mrt2.start()
    assert session_mrt2.is_running
    session_mrt2.stop()

    # 2. Default `backend="hybrid"` degrades to working `SymbolicGrooveEngine` with install notice!
    hybrid_cfg = JamMateConfig(ai=AccompanimentConfig(enabled=True, backend="hybrid"))
    engine_hybrid = create_accompaniment_engine(
        hybrid_cfg.ai, 48_000, system_factory=broken_factory
    )
    assert isinstance(engine_hybrid, SymbolicGrooveEngine)
    assert engine_hybrid.status == AccompanimentStatus.READY
    assert engine_hybrid.stats().backend == "groove"
    assert "uv run mrt models download mrt2_base" in (engine_hybrid.stats().notice or "")


def test_hybrid_engine_blends_groove_and_mrt2_and_conceals_neural_underrun() -> None:
    fake_sys = FakeMrtSystem()
    cfg = AccompanimentConfig(enabled=True, backend="hybrid", chunk_frames=2, style="shoegaze")
    engine = create_accompaniment_engine(
        cfg,
        48_000,
        system_factory=lambda _size: fake_sys,
        preload_presets=False,
    )
    assert isinstance(engine, HybridAccompanimentEngine)
    clock = BeatClockSnapshot(anchor_frame=0.0, bpm=110.0, beats_per_bar=4, sample_rate_hz=48_000)
    state = MusicalState(
        playing_state=PlayingState.PLAYING,
        tempo_locked=True,
        bpm=110.0,
        tempo_confidence=0.9,
        beat=1,
        bar=1,
        beat_phase=0.0,
        intensity=0.7,
        current_note=40,
    )
    engine.sync_musical_context(state, clock, current_stream_frame=0)
    chunk_with_neural = engine.generate_chunk(frames=2, sync_neural=True)
    assert len(fake_sys.generate_calls) == 1
    assert float(np.sqrt(np.mean(chunk_with_neural**2))) > 0.02

    # Simulate an async neural lag (`mrt2.output_ring` empty while `is_running=True` mocked):
    # PLC must transition into pure groove audio with zero clicks or silence gaps.
    engine._thread = threading.current_thread()
    try:
        chunk_plc = engine.generate_chunk(frames=2, sync_neural=False)
    finally:
        engine._thread = None
    assert float(np.sqrt(np.mean(chunk_plc**2))) > 0.02
    boundary_jump = float(np.max(np.abs(chunk_plc[0] - chunk_with_neural[-1])))
    assert boundary_jump < 0.25


def test_mrt2_gate_gain_scales_output_when_gated() -> None:
    fake_sys = FakeMrtSystem()
    cfg = AccompanimentConfig(enabled=True, backend="mrt2", chunk_frames=1)
    engine = Mrt2Accompaniment(
        cfg,
        system_factory=lambda _size: fake_sys,
        preload_presets=False,
    )
    engine.set_gate_gain(0.0)
    gated_samples = engine.generate_chunk()
    assert np.all(gated_samples == 0.0)

    engine.set_gate_gain(1.0)
    active_samples = engine.generate_chunk()
    assert float(np.max(np.abs(active_samples))) > 0.05


def test_thread_bound_mrt_system_dispatches_on_single_thread_and_shuts_down() -> None:
    from jammate.ai.mrt import _get_mlx_executor, _ThreadBoundMrtSystem, shutdown_mlx_runtime

    seen_threads: set[int] = set()

    class ThreadRecordingSystem(FakeMrtSystem):
        def embed_style(self, text_or_audio: str, *, use_mapper: bool = False) -> np.ndarray:
            seen_threads.add(threading.get_ident())
            return super().embed_style(text_or_audio, use_mapper=use_mapper)

        def tokenize_style(self, embedding: np.ndarray) -> np.ndarray:
            seen_threads.add(threading.get_ident())
            return super().tokenize_style(embedding)

        def generate(self, **kwargs: Any) -> tuple[FakeWaveform, int]:
            seen_threads.add(threading.get_ident())
            return super().generate(**kwargs)

    try:
        executor = _get_mlx_executor()
        bound = _ThreadBoundMrtSystem(executor, ThreadRecordingSystem())
        emb = bound.embed_style("stoner rock", use_mapper=True)
        _ = bound.tokenize_style(emb)
        wav, _ = bound.generate(frames=1)
        assert wav.samples.shape == (MRT2_SAMPLES_PER_FRAME, 2)
        assert len(seen_threads) == 1
        assert next(iter(seen_threads)) != threading.get_ident()
    finally:
        shutdown_mlx_runtime()
        assert not any(t.name.startswith("jammate-mlx") for t in threading.enumerate())


def test_mrt2_guitar_mode_blocks_upper_piano_organ_register_and_shapes_guitar_cabinet() -> None:
    fake_sys = FakeMrtSystem()
    cfg = AccompanimentConfig(
        enabled=True,
        backend="mrt2",
        instrument="bass",
        style="stoner_rock",
        chunk_frames=2,
        follow_improvise=0.4,
    )
    engine = Mrt2Accompaniment(
        cfg,
        system_factory=lambda _size: fake_sys,
        preload_presets=False,
    )
    engine.note_on(28)
    engine.generate_chunk()

    call = fake_sys.generate_calls[-1]
    roll = call["conditioning"][PIANOROLL_WITH_ONSETS.key]
    assert roll[40] == TOKEN_ONSET
    assert roll[47] == TOKEN_ONSET
    assert np.all(roll[GUITAR_PIANOROLL_UPPER_CUTOFF_MIDI:] == TOKEN_OFF)
    assert call["cfg_scales"]["musiccoca"] > call["cfg_scales"]["notes"]

    # Guitar cabinet tone filter: boosts 1.65 kHz guitar presence over 420 Hz organ mud & 50 Hz sub
    sr = 48_000
    t = np.arange(sr // 2, dtype=np.float64) / sr
    half = len(t) // 2

    def _filtered_rms(freq_hz: float) -> float:
        tf = AccompanimentToneFilter(instrument="bass", sample_rate_hz=sr)
        sig = np.column_stack(
            (np.sin(2 * np.pi * freq_hz * t), np.sin(2 * np.pi * freq_hz * t))
        ).astype(np.float32)
        out = tf.process(sig)
        return float(np.sqrt(np.mean(out[half:] ** 2)))

    assert _filtered_rms(1_650.0) > _filtered_rms(420.0) * 1.6
    assert _filtered_rms(50.0) < _filtered_rms(1_650.0) * 0.25

    # Forward-decaying bridge must never reverse a decaying guitar pluck into a backwards swell
    decaying_pluck = np.linspace(1.0, 0.2, 3_840, dtype=np.float32)[:, np.newaxis] * np.ones(
        (1, 2), dtype=np.float32
    )
    bridge = engine._make_bridge_segment(decaying_pluck, 3_840)
    assert float(np.mean(np.abs(bridge[512:1_024]))) > float(np.mean(np.abs(bridge[-512:])))
