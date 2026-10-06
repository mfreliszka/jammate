"""Magenta RealTime 2 (MLX) neural adapter, Hybrid engine, and factory.

Maintains strict architectural honesty (`GEMINI.md` Section 5):
- `Mrt2Accompaniment` (`backend="mrt2"`): runs genuine in-process `MagentaRT2System` MLX inference
  on `Stream(gpu, 1)` (`jammate-mlx`), using `use_mapper=True` MusicCoCa audio-space style tokens,
  beat-entrained `PIANOROLL_WITH_ONSETS` pulsing compensated for `output_ring` lead latency,
  role-specific `AccompanimentToneFilter` isolation, and chunk-boundary cosine smoothing.
- `HybridAccompanimentEngine` (`backend="hybrid"`): combines `SymbolicGrooveEngine` (exact
  `BeatClock` sample-frame lock, zero underruns) with a beat-gated `Mrt2Accompaniment` neural
  texture layer and raised-cosine Packet-Loss Concealment (PLC) when GPU inference lags.
- `create_accompaniment_engine`: instantiates the requested backend; when `"hybrid"` is selected on
  a machine without Magenta RT2 weights installed, transparently degrades to `SymbolicGrooveEngine`
  with explicit `uv run mrt models download` instructions in `stats.notice`.
"""

from __future__ import annotations

import atexit
import logging
import math
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Protocol

import numpy as np
from magenta_rt.config import DRUM_PIANOROLL, MUSICCOCA, PIANOROLL_WITH_ONSETS
from scipy.signal import butter, sosfilt, sosfilt_zi

from jammate.ai.base import (
    AccompanimentEngine,
    AccompanimentStats,
    AccompanimentStatus,
    NoteTracker,
)
from jammate.ai.groove_synth import GrooveAccompanimentSynthesizer, SymbolicGrooveEngine
from jammate.ai.model_manager import inspect_model_assets, resolve_magenta_root
from jammate.ai.null import NullAccompaniment
from jammate.audio.ring_buffer import RingBuffer
from jammate.config import AccompanimentConfig, Instrument
from jammate.music.beat_clock import BeatClockSnapshot
from jammate.music.director import BandDirective
from jammate.music.events import MidiNote, seconds_to_frames
from jammate.music.state import MusicalState
from jammate.music.styles import STYLE_PRESETS, StylePreset, get_style_preset, map_follow_improvise

logger = logging.getLogger(__name__)

MRT2_SAMPLE_RATE_HZ = 48_000
MRT2_SAMPLES_PER_FRAME = 1_920  # 40 ms at 48 kHz
MRT2_CHANNELS = 2
WORKER_POLL_SECONDS = 0.008
CROSSFADE_SAMPLES = 192  # 4.0 ms raised-cosine boundary / PLC ramp at 48 kHz

BASS_TONE_LOWPASS_HZ = 700.0
GUITAR_TONE_HIGHPASS_HZ = 95.0
GUITAR_TONE_LOWPASS_HZ = 4_200.0


def format_missing_model_guidance(model_size: str, detail: str | None = None) -> str:
    """Return an actionable message explaining how to install missing Magenta RT2 weights."""
    cmd = f"uv run mrt models init && uv run mrt models download {model_size}"
    if detail:
        return f"Magenta RT2 ({model_size}) unavailable ({detail}). Install weights via `{cmd}`."
    return f"Magenta RT2 ({model_size}) weights not installed. Run `{cmd}` to enable neural audio."


def beat_crosses_window(
    clock: BeatClockSnapshot | None,
    start_frame: int,
    end_frame: int,
) -> bool:
    """Return True if a `BeatClock` beat boundary falls within `[start_frame, end_frame)`."""
    if clock is None or clock.bpm <= 0.0 or end_frame <= start_frame:
        return False
    frames_per_beat = 60.0 * clock.sample_rate_hz / clock.bpm
    beat_start = (start_frame - clock.anchor_frame) / frames_per_beat
    beat_end = (end_frame - clock.anchor_frame) / frames_per_beat
    first_beat_idx = math.ceil(beat_start)
    return first_beat_idx < beat_end


class AccompanimentToneFilter:
    """State-preserving IIR tone filter isolating AI Bass or AI Rhythm Guitar.

    Runs on the AI generation worker thread (never in the realtime audio callback):
    - When `instrument == "guitar"` (AI plays **Bass**): 4th-order Butterworth low-pass at 700 Hz
      so only warm bass fundamental and low harmonics pass (attenuating > 1.5 kHz by >= 24 dB).
    - When `instrument == "bass"` (AI plays **Rhythm Guitar**): 4th-order Butterworth bandpass
      `95..4200 Hz` clearing low bass frequencies for the user's bass and rolling off cymbal fizz.
    """

    def __init__(
        self,
        instrument: Instrument = "guitar",
        sample_rate_hz: int = MRT2_SAMPLE_RATE_HZ,
    ) -> None:
        self._sample_rate_hz = sample_rate_hz
        self._instrument: Instrument = instrument
        self._sos = self._design_sos(instrument, sample_rate_hz)
        self._zi_template = sosfilt_zi(self._sos)
        self._zi: np.ndarray | None = None

    @property
    def instrument(self) -> Instrument:
        return self._instrument

    @staticmethod
    def _design_sos(instrument: Instrument, sample_rate_hz: int) -> np.ndarray:
        if instrument == "guitar":
            return np.asarray(
                butter(
                    4,
                    BASS_TONE_LOWPASS_HZ,
                    btype="lowpass",
                    fs=sample_rate_hz,
                    output="sos",
                ),
                dtype=np.float64,
            )
        return np.asarray(
            butter(
                4,
                [GUITAR_TONE_HIGHPASS_HZ, GUITAR_TONE_LOWPASS_HZ],
                btype="bandpass",
                fs=sample_rate_hz,
                output="sos",
            ),
            dtype=np.float64,
        )

    def set_instrument(self, instrument: Instrument) -> None:
        if instrument == self._instrument:
            return
        self._instrument = instrument
        self._sos = self._design_sos(instrument, self._sample_rate_hz)
        self._zi_template = sosfilt_zi(self._sos)
        self._zi = None

    def reset(self) -> None:
        self._zi = None

    def process(self, samples: np.ndarray) -> np.ndarray:
        """Filter stereo `(N, 2)` float32 chunk in-stream, preserving biquad state across chunks."""
        if samples.size == 0:
            return samples
        if self._zi is None:
            self._zi = self._zi_template[:, :, np.newaxis] * samples[0:1, :].astype(np.float64)
        filtered, self._zi = sosfilt(self._sos, samples, axis=0, zi=self._zi)
        return np.ascontiguousarray(filtered, dtype=np.float32)


class MrtWaveformProtocol(Protocol):
    """Minimal structural interface of `magenta_rt.audio.Waveform`."""

    @property
    def samples(self) -> np.ndarray: ...

    @property
    def sample_rate(self) -> int: ...


class MrtSystemProtocol(Protocol):
    """Minimal structural interface of `magenta_rt.mlx.system.MagentaRT2System`."""

    def embed_style(self, text_or_audio: str, **kwargs: Any) -> Any: ...

    def generate(
        self,
        conditioning: dict[str, list[int] | np.ndarray] | None = None,
        cfg_scales: dict[str, float] | None = None,
        temperature: float | None = None,
        top_k: int | None = None,
        frames: int = 25,
        state: Any = None,
    ) -> tuple[MrtWaveformProtocol, Any]: ...


_mlx_lock = threading.Lock()
_mlx_executor: ThreadPoolExecutor | None = None
_mlx_system_cache: dict[str, MrtSystemProtocol] = {}


def _get_mlx_executor() -> ThreadPoolExecutor:
    global _mlx_executor
    with _mlx_lock:
        if _mlx_executor is None:
            _mlx_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="jammate-mlx")
        return _mlx_executor


def shutdown_mlx_runtime() -> None:
    """Shut down and join the dedicated MLX runtime thread on application exit."""
    global _mlx_executor
    with _mlx_lock:
        executor = _mlx_executor
        _mlx_executor = None
        _mlx_system_cache.clear()
    if executor is not None:
        executor.shutdown(wait=True)


atexit.register(shutdown_mlx_runtime)


class _ThreadBoundMrtSystem:
    """Dispatches all MLX calls onto the single `jammate-mlx` thread owning `Stream(gpu, 1)`."""

    def __init__(self, executor: ThreadPoolExecutor, inner: Any) -> None:
        self._executor = executor
        self._inner = inner

    def embed_style(self, text_or_audio: str, **kwargs: Any) -> Any:
        def _call() -> Any:
            try:
                return self._inner.embed_style(text_or_audio, **kwargs)
            except TypeError:
                return self._inner.embed_style(text_or_audio)

        return self._executor.submit(_call).result()

    def tokenize_style(self, embedding: Any) -> Any:
        return self._executor.submit(self._inner.tokenize_style, embedding).result()

    def generate(
        self,
        conditioning: dict[str, list[int] | np.ndarray] | None = None,
        cfg_scales: dict[str, float] | None = None,
        temperature: float | None = None,
        top_k: int | None = None,
        frames: int = 25,
        state: Any = None,
    ) -> tuple[MrtWaveformProtocol, Any]:
        return self._executor.submit(
            self._inner.generate,
            conditioning=conditioning,
            cfg_scales=cfg_scales,
            temperature=temperature,
            top_k=top_k,
            frames=frames,
            state=state,
        ).result()


def _load_mrt2_system_on_mlx_thread(model_size: str) -> Any:
    from magenta_rt import paths
    from magenta_rt.mlx.system import MagentaRT2System, MagentaRT2SystemStdMlxfn

    resolved_root = resolve_magenta_root()
    if resolved_root.is_dir():
        paths.set_magenta_home(resolved_root)

    mlxfn_path = paths.models_dir() / model_size / f"{model_size}.mlxfn"
    if mlxfn_path.is_file():
        return MagentaRT2SystemStdMlxfn(size=model_size)
    return MagentaRT2System(size=model_size)


def default_mrt2_system_factory(model_size: str = "mrt2_small") -> MrtSystemProtocol:
    """Instantiate and warm up `model_size` on the dedicated MLX thread."""
    with _mlx_lock:
        cached = _mlx_system_cache.get(model_size)
        if cached is not None:
            return cached
    report = inspect_model_assets(model_size=model_size)  # type: ignore[arg-type]
    if not report.is_ready:
        raise FileNotFoundError(format_missing_model_guidance(model_size))
    executor = _get_mlx_executor()
    inner = executor.submit(_load_mrt2_system_on_mlx_thread, model_size).result()
    bound = _ThreadBoundMrtSystem(executor, inner)
    with _mlx_lock:
        _mlx_system_cache[model_size] = bound
    return bound


class Mrt2Accompaniment:
    """Pure in-process Magenta RT2 (`mrt2_small` / `mrt2_base`) neural accompaniment engine.

    Uses `BeatClock` lead-compensated `PIANOROLL_WITH_ONSETS` beat pulsing to entrain the 25 Hz
    codec decoder to JamMate's tempo and reports real-time factor (RTF) warnings if GPU inference
    approaches the `40 ms/frame` streaming budget.
    """

    def __init__(
        self,
        config: AccompanimentConfig,
        sample_rate_hz: int = MRT2_SAMPLE_RATE_HZ,
        *,
        system_factory: Callable[[str], MrtSystemProtocol] = default_mrt2_system_factory,
        preload_presets: bool = True,
    ) -> None:
        if sample_rate_hz != MRT2_SAMPLE_RATE_HZ:
            raise ValueError(
                f"Mrt2Accompaniment requires {MRT2_SAMPLE_RATE_HZ} Hz, got {sample_rate_hz} Hz"
            )
        self._config = config
        self._sample_rate_hz = sample_rate_hz
        capacity_frames = max(
            config.chunk_frames * MRT2_SAMPLES_PER_FRAME * 2,
            seconds_to_frames(config.ring_capacity_seconds, sample_rate_hz),
        )
        self._lead_frames = max(
            MRT2_SAMPLES_PER_FRAME,
            seconds_to_frames(config.target_lead_seconds, sample_rate_hz),
        )
        self._output_ring = RingBuffer(capacity_frames=capacity_frames, channels=MRT2_CHANNELS)
        self._instrument: Instrument = config.instrument
        self._note_tracker = NoteTracker(instrument=self._instrument)
        self._tone_filter = AccompanimentToneFilter(
            instrument=self._instrument,
            sample_rate_hz=sample_rate_hz,
        )
        self._clock: BeatClockSnapshot | None = None
        self._current_stream_frame: int = 0
        self._musical_context_synced: bool = False
        self._style: str = config.style
        self._intensity: float = 0.5
        self._follow_improvise: float = config.follow_improvise
        self._effective_follow_improvise: float = config.follow_improvise
        self._gate_gain: float = 1.0
        self._ai_gain_multiplier: float = 1.0
        self._status = AccompanimentStatus.LOADING
        self._last_error: str | None = None
        self._notice: str | None = None
        self._ms_per_frame: float = 0.0
        self._frames_generated: int = 0
        self._stream_state: Any = None
        self._style_cache: dict[tuple[str, Instrument], list[int] | np.ndarray] = {}
        self._gen_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        t0 = time.perf_counter()
        self._system = system_factory(config.model_size)
        if preload_presets:
            for preset in STYLE_PRESETS.values():
                self._get_or_embed_style(preset.name, self._instrument)
        else:
            self._get_or_embed_style(self._style, self._instrument)
        self._status = AccompanimentStatus.READY
        logger.info(
            "MRT2 (%s) ready in %.2f s (%d style embeddings cached).",
            config.model_size,
            time.perf_counter() - t0,
            len(self._style_cache),
        )

    @property
    def output_ring(self) -> RingBuffer | None:
        if self._status == AccompanimentStatus.FAILED:
            return None
        return self._output_ring

    @property
    def status(self) -> AccompanimentStatus:
        return self._status

    @property
    def backend_name(self) -> str:
        return "mrt2"

    @property
    def instrument(self) -> Instrument:
        return self._instrument

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def gate_gain(self) -> float:
        return self._gate_gain

    @property
    def ai_gain_multiplier(self) -> float:
        return self._ai_gain_multiplier

    @property
    def effective_follow_improvise(self) -> float:
        return self._effective_follow_improvise

    def set_gate_gain(self, gain: float) -> None:
        """Set the musical entry/silence gate gain (`0.0..1.0`)."""
        self._gate_gain = max(0.0, min(1.0, float(gain)))

    def sync_musical_context(
        self,
        musical_state: MusicalState,
        clock: BeatClockSnapshot | None = None,
        accent_profile: tuple[float, ...] | None = (),
        current_stream_frame: int | None = None,
    ) -> None:
        """Sync live BeatClock and stream position for beat-entrained neural conditioning."""
        del accent_profile
        self._musical_context_synced = True
        self._clock = clock
        if current_stream_frame is not None:
            self._current_stream_frame = int(current_stream_frame)
        self._intensity = float(musical_state.intensity)
        if musical_state.current_note is not None:
            self._note_tracker.on_pitch(
                musical_state.current_note,
                chord_notes=musical_state.chord_notes,
            )

    def apply_directive(self, directive: BandDirective) -> None:
        """Apply a `BandDirective` from `BandDirector`."""
        self._effective_follow_improvise = max(
            0.0, min(1.0, float(directive.effective_follow_improvise))
        )
        self._ai_gain_multiplier = max(0.0, min(1.0, float(directive.ai_gain_multiplier)))
        self._note_tracker.set_harmonic_anchor(
            directive.target_key_pc,
            user_is_playing=directive.ai_role != "silent",
        )

    def start(self) -> None:
        if self._status == AccompanimentStatus.FAILED or self.is_running:
            return
        self._stop_event.clear()
        self._status = AccompanimentStatus.RUNNING
        self._thread = threading.Thread(target=self._run, name="jammate-ai", daemon=False)
        self._thread.start()
        logger.info(
            "MRT2 worker started: model=%s, style=%s, instrument=%s, chunk=%d frames (%.0f ms), "
            "target lead=%.0f ms.",
            self._config.model_size,
            self._style,
            self._instrument,
            self._config.chunk_frames,
            self._config.chunk_frames * 40.0,
            self._config.target_lead_seconds * 1000.0,
        )

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        self._note_tracker.all_notes_off()
        if self._status != AccompanimentStatus.FAILED:
            self._status = AccompanimentStatus.STOPPED
        logger.info(
            "MRT2 worker stopped (%d frames generated, %.1f ms/frame).",
            self._frames_generated,
            self._ms_per_frame,
        )

    def set_style(self, style: str) -> None:
        self._get_or_embed_style(style, self._instrument)
        self._style = style

    def set_instrument(self, instrument: Instrument) -> None:
        """Switch player instrument (`guitar` -> AI plays bass; `bass` -> AI plays guitar)."""
        self._instrument = instrument
        self._note_tracker.set_instrument(instrument)
        self._tone_filter.set_instrument(instrument)
        self._get_or_embed_style(self._style, instrument)

    def note_on(self, midi_note: MidiNote) -> None:
        self._note_tracker.on_pitch(midi_note)

    def note_off(self, midi_note: MidiNote) -> None:
        if self._note_tracker.active_note == midi_note:
            self._note_tracker.on_silence()

    def set_intensity(self, intensity: float) -> None:
        self._intensity = max(0.0, min(1.0, float(intensity)))

    def set_follow_improvise(self, follow_improvise: float) -> None:
        if not 0.0 <= follow_improvise <= 1.0:
            raise ValueError("follow_improvise must be between 0.0 and 1.0")
        self._follow_improvise = float(follow_improvise)
        self._effective_follow_improvise = float(follow_improvise)

    def stats(self) -> AccompanimentStats:
        return AccompanimentStats(
            status=self._status,
            style=self._style,
            active_note=self._note_tracker.active_note,
            intensity=self._intensity,
            follow_improvise=self._effective_follow_improvise,
            buffer_seconds=self._output_ring.available_frames() / self._sample_rate_hz,
            ms_per_frame=self._ms_per_frame,
            frames_generated=self._frames_generated,
            last_error=self._last_error,
            backend="mrt2",
            notice=self._notice,
        )

    def generate_chunk(self, frames: int | None = None) -> np.ndarray:
        """Generate one chunk of `frames` via Magenta RT2 MLX and push to `output_ring`."""
        chunk_frames = self._config.chunk_frames if frames is None else frames
        n_samples = chunk_frames * MRT2_SAMPLES_PER_FRAME
        style_key = self._style
        instrument = self._instrument

        playback_start = self._current_stream_frame + self._output_ring.available_frames()
        playback_end = playback_start + n_samples
        pulse_beat = beat_crosses_window(self._clock, playback_start, playback_end)

        pianoroll = self._note_tracker.consume_pianoroll(force_onset=pulse_beat)
        drum_cond = [self._config.drum_token]
        effective_gain = self._gate_gain * self._ai_gain_multiplier

        style_cond = self._get_or_embed_style(style_key, instrument)
        preset = self._resolve_preset(style_key)
        mapping = map_follow_improvise(preset, self._effective_follow_improvise, self._intensity)
        conditioning: dict[str, list[int] | np.ndarray] = {
            MUSICCOCA.key: style_cond,
            PIANOROLL_WITH_ONSETS.key: pianoroll,
            DRUM_PIANOROLL.key: drum_cond,
        }

        t0 = time.perf_counter()
        with self._gen_lock:
            waveform, self._stream_state = self._system.generate(
                conditioning=conditioning,
                cfg_scales=mapping.cfg_scales(),
                temperature=mapping.temperature,
                top_k=mapping.top_k,
                frames=chunk_frames,
                state=self._stream_state,
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        step_ms = elapsed_ms / max(1, chunk_frames)
        if self._frames_generated == 0:
            self._ms_per_frame = step_ms
        else:
            self._ms_per_frame = 0.8 * self._ms_per_frame + 0.2 * step_ms
        self._frames_generated += chunk_frames

        if self._ms_per_frame > 38.0 and self._frames_generated >= chunk_frames * 2:
            self._notice = (
                f"{self._config.model_size} running at {self._ms_per_frame:.1f} ms/frame "
                "(> 40 ms budget); switch AI Model to mrt2_small or AI Engine to Hybrid/Groove."
            )
        else:
            self._notice = None

        samples = np.ascontiguousarray(waveform.samples, dtype=np.float32)
        if samples.ndim == 1:
            samples = np.column_stack((samples, samples))
        elif samples.shape[1] == 1:
            samples = np.repeat(samples, 2, axis=1)

        samples = self._tone_filter.process(samples)

        if effective_gain < 1.0:
            samples = (
                np.zeros_like(samples)
                if effective_gain <= 0.0
                else samples * np.float32(effective_gain)
            )

        self._output_ring.write(samples)
        return samples

    def _run(self) -> None:
        try:
            while not self._stop_event.is_set():
                if self._musical_context_synced and self._gate_gain <= 0.0:
                    self._stop_event.wait(WORKER_POLL_SECONDS)
                elif self._output_ring.available_frames() < self._lead_frames:
                    self.generate_chunk()
                else:
                    self._stop_event.wait(WORKER_POLL_SECONDS)
        except Exception as exc:
            self._status = AccompanimentStatus.FAILED
            self._last_error = f"{type(exc).__name__}: {exc}"
            logger.error("MRT2 generation worker failed: %s", self._last_error)

    def _get_or_embed_style(
        self,
        style: str,
        instrument: Instrument | None = None,
    ) -> list[int] | np.ndarray:
        inst = self._instrument if instrument is None else instrument
        cache_key = (style, inst)
        cached = self._style_cache.get(cache_key)
        if cached is not None:
            return cached
        if style in STYLE_PRESETS:
            prompt = get_style_preset(style).prompt_for_instrument(inst)
        else:
            prompt = style
        try:
            embedding = self._system.embed_style(prompt, use_mapper=True)
        except TypeError:
            embedding = self._system.embed_style(prompt)
        tokenize_fn = getattr(self._system, "tokenize_style", None)
        if callable(tokenize_fn):
            tokens: Any = tokenize_fn(embedding)
            value: list[int] | np.ndarray = (
                tokens.tolist() if hasattr(tokens, "tolist") else list(tokens)
            )
        elif isinstance(embedding, list):
            value = embedding
        else:
            value = np.asarray(embedding)
        self._style_cache[cache_key] = value
        return value

    @staticmethod
    def _resolve_preset(style: str) -> StylePreset:
        if style in STYLE_PRESETS:
            return get_style_preset(style)
        return STYLE_PRESETS["rock"]


class HybridAccompanimentEngine:
    """Combines `SymbolicGrooveEngine` BeatClock lock with `Mrt2Accompaniment` neural texture.

    Architecture:
    - Primary foundation (`0.82` gain): `GrooveAccompanimentSynthesizer` locked to exact
      `BeatClockSnapshot` sample frames (`< 1 ms` render time, zero underruns).
    - Neural harmonic/amp texture (`0.16..0.38` gain scaled by `Follow <-> Improvise` and style):
      `Mrt2Accompaniment` running asynchronously on `jammate-ai`.
    - Packet-Loss Concealment (PLC): if the neural ring underruns (e.g. `mrt2_base` GPU spike), a
      `4.0 ms` raised-cosine ramp smoothly fades only the neural layer while the physical-modeling
      groove continues without a single dropped sample or click.
    """

    def __init__(
        self,
        config: AccompanimentConfig,
        sample_rate_hz: int = MRT2_SAMPLE_RATE_HZ,
        *,
        mrt2_engine: Mrt2Accompaniment,
    ) -> None:
        self._config = config
        self._sample_rate_hz = sample_rate_hz
        self._mrt2 = mrt2_engine
        capacity_frames = max(
            config.chunk_frames * MRT2_SAMPLES_PER_FRAME * 2,
            seconds_to_frames(config.ring_capacity_seconds, sample_rate_hz),
        )
        self._lead_frames = max(
            MRT2_SAMPLES_PER_FRAME * 2,
            min(
                seconds_to_frames(0.12, sample_rate_hz),
                seconds_to_frames(config.target_lead_seconds, sample_rate_hz),
            ),
        )
        self._output_ring = RingBuffer(capacity_frames=capacity_frames, channels=MRT2_CHANNELS)
        self._instrument: Instrument = config.instrument
        self._synth = GrooveAccompanimentSynthesizer(
            instrument=self._instrument,
            style=config.style,
            model_size=config.model_size,
            sample_rate_hz=sample_rate_hz,
        )
        self._synth.set_follow_improvise(config.follow_improvise)
        self._style: str = config.style
        self._intensity: float = 0.5
        self._follow_improvise: float = config.follow_improvise
        self._effective_follow_improvise: float = config.follow_improvise
        self._gate_gain: float = 1.0
        self._ai_gain_multiplier: float = 1.0
        self._current_stream_frame: int = 0
        self._neural_active_prev: bool = False
        self._last_neural_sample = np.zeros((1, 2), dtype=np.float32)
        self._status = AccompanimentStatus.READY
        self._last_error: str | None = None
        self._frames_generated: int = 0
        self._ms_per_frame: float = 0.0
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def output_ring(self) -> RingBuffer | None:
        if self._status == AccompanimentStatus.FAILED:
            return None
        return self._output_ring

    @property
    def status(self) -> AccompanimentStatus:
        return self._status

    @property
    def backend_name(self) -> str:
        return "hybrid"

    @property
    def mrt2_engine(self) -> Mrt2Accompaniment:
        return self._mrt2

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def set_gate_gain(self, gain: float) -> None:
        prev = self._gate_gain
        self._gate_gain = max(0.0, min(1.0, float(gain)))
        self._mrt2.set_gate_gain(self._gate_gain)
        if self._gate_gain <= 0.0 and prev > 0.0:
            with self._lock:
                self._synth.on_silence()

    def sync_musical_context(
        self,
        musical_state: MusicalState,
        clock: BeatClockSnapshot | None = None,
        accent_profile: tuple[float, ...] | None = (),
        current_stream_frame: int | None = None,
    ) -> None:
        if current_stream_frame is not None:
            self._current_stream_frame = int(current_stream_frame)
        with self._lock:
            self._synth.update_context(musical_state, clock, accent_profile)
        self._mrt2.sync_musical_context(
            musical_state,
            clock,
            accent_profile,
            current_stream_frame=current_stream_frame,
        )

    def apply_directive(self, directive: BandDirective) -> None:
        self._effective_follow_improvise = max(
            0.0, min(1.0, float(directive.effective_follow_improvise))
        )
        self._ai_gain_multiplier = max(0.0, min(1.0, float(directive.ai_gain_multiplier)))
        with self._lock:
            self._synth.set_follow_improvise(self._effective_follow_improvise)
            self._synth.set_ai_role(directive.ai_role)
        self._mrt2.apply_directive(directive)

    def start(self) -> None:
        if self._status == AccompanimentStatus.FAILED or self.is_running:
            return
        self._stop_event.clear()
        self._mrt2.start()
        self._status = AccompanimentStatus.RUNNING
        self._thread = threading.Thread(target=self._run, name="jammate-hybrid", daemon=False)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        self._mrt2.stop()
        with self._lock:
            self._synth.reset_voices()
        if self._status != AccompanimentStatus.FAILED:
            self._status = AccompanimentStatus.STOPPED

    def set_style(self, style: str) -> None:
        self._style = style
        with self._lock:
            self._synth.set_style(style)
        # Update MRT2 style off the callback thread
        self._mrt2.set_style(style)

    def set_instrument(self, instrument: Instrument) -> None:
        self._instrument = instrument
        with self._lock:
            self._synth.set_instrument(instrument)
        self._mrt2.set_instrument(instrument)

    def note_on(self, midi_note: MidiNote) -> None:
        self._mrt2.note_on(midi_note)
        with self._lock:
            self._synth.on_note(midi_note, self._mrt2._note_tracker.active_chord_notes)

    def note_off(self, midi_note: MidiNote) -> None:
        self._mrt2.note_off(midi_note)

    def set_intensity(self, intensity: float) -> None:
        self._intensity = max(0.0, min(1.0, float(intensity)))
        with self._lock:
            self._synth.set_intensity(self._intensity)
        self._mrt2.set_intensity(self._intensity)

    def set_follow_improvise(self, follow_improvise: float) -> None:
        if not 0.0 <= follow_improvise <= 1.0:
            raise ValueError("follow_improvise must be between 0.0 and 1.0")
        self._follow_improvise = float(follow_improvise)
        self._effective_follow_improvise = float(follow_improvise)
        with self._lock:
            self._synth.set_follow_improvise(self._effective_follow_improvise)
        self._mrt2.set_follow_improvise(self._effective_follow_improvise)

    def stats(self) -> AccompanimentStats:
        mrt_stats = self._mrt2.stats()
        reported_ms = (
            mrt_stats.ms_per_frame if mrt_stats.frames_generated > 0 else self._ms_per_frame
        )
        return AccompanimentStats(
            status=self._status,
            style=self._style,
            active_note=mrt_stats.active_note,
            intensity=self._intensity,
            follow_improvise=self._effective_follow_improvise,
            buffer_seconds=self._output_ring.available_frames() / self._sample_rate_hz,
            ms_per_frame=reported_ms,
            frames_generated=self._frames_generated,
            last_error=self._last_error or mrt_stats.last_error,
            backend="hybrid",
            notice=mrt_stats.notice,
        )

    def _neural_blend_weight(self) -> float:
        base = 0.24 if self._style in ("shoegaze", "stoner_rock") else 0.16
        return min(0.40, base + 0.16 * self._effective_follow_improvise)

    def generate_chunk(self, frames: int | None = None, *, sync_neural: bool = False) -> np.ndarray:
        chunk_frames = min(2, self._config.chunk_frames) if frames is None else frames
        n_samples = chunk_frames * MRT2_SAMPLES_PER_FRAME
        effective_gain = self._gate_gain * self._ai_gain_multiplier

        # In deterministic offline rendering (`not self.is_running`), step MRT2 synchronously when
        # gated open so offline tests & stems capture both layers deterministically.
        mrt_ring = self._mrt2.output_ring
        if (
            (sync_neural or not self.is_running)
            and effective_gain > 0.0
            and mrt_ring is not None
            and mrt_ring.available_frames() < n_samples
            and self._mrt2.status != AccompanimentStatus.FAILED
        ):
            self._mrt2.generate_chunk(frames=chunk_frames)

        t0 = time.perf_counter()
        with self._lock:
            playback_start = self._current_stream_frame + self._output_ring.available_frames()
            groove_audio = self._synth.render_chunk(
                n_samples,
                gate_gain=effective_gain,
                start_frame=playback_start,
            )

            neural_buf = np.zeros((n_samples, 2), dtype=np.float32)
            has_neural = False
            if (
                effective_gain > 0.0
                and mrt_ring is not None
                and mrt_ring.available_frames() >= n_samples
            ):
                mrt_ring.read(neural_buf)
                has_neural = True

            fade_len = min(CROSSFADE_SAMPLES, n_samples)
            w_neural = np.float32(self._neural_blend_weight())
            w_groove = np.float32(0.84)
            if has_neural:
                if not self._neural_active_prev and fade_len > 1:
                    ramp = (
                        0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade_len, dtype=np.float32)))
                    )[:, np.newaxis]
                    neural_buf[:fade_len] *= ramp
                    g_ramp = (1.0 + (w_groove - 1.0) * ramp[:, 0])[:, np.newaxis]
                    base_groove = groove_audio.copy()
                    base_groove[:fade_len] *= g_ramp
                    base_groove[fade_len:] *= w_groove
                else:
                    base_groove = w_groove * groove_audio
                self._last_neural_sample[:] = neural_buf[-1:]
                self._neural_active_prev = True
                mixed = np.clip(base_groove + w_neural * neural_buf, -0.98, 0.98)
            else:
                if self._neural_active_prev and fade_len > 1:
                    # PLC: smoothly ramp groove gain `0.84 -> 1.0` and decay neural tail over 4 ms
                    decay = (
                        0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fade_len, dtype=np.float32)))
                    )[:, np.newaxis]
                    g_recover = (1.0 + (w_groove - 1.0) * decay[:, 0])[:, np.newaxis]
                    plc_tail = self._last_neural_sample * decay * w_neural
                    groove_audio = groove_audio.copy()
                    groove_audio[:fade_len] = groove_audio[:fade_len] * g_recover + plc_tail
                self._neural_active_prev = False
                mixed = np.clip(groove_audio, -0.98, 0.98)

            mixed_f32 = np.ascontiguousarray(mixed, dtype=np.float32)
            self._output_ring.write(mixed_f32)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        step_ms = elapsed_ms / max(1, chunk_frames)
        self._ms_per_frame = (
            step_ms if self._frames_generated == 0 else (0.8 * self._ms_per_frame + 0.2 * step_ms)
        )
        self._frames_generated += chunk_frames
        return mixed_f32

    def _run(self) -> None:
        try:
            while not self._stop_event.is_set():
                if self._gate_gain <= 0.0:
                    self._stop_event.wait(WORKER_POLL_SECONDS)
                elif self._output_ring.available_frames() < self._lead_frames:
                    self.generate_chunk(frames=2)
                else:
                    self._stop_event.wait(WORKER_POLL_SECONDS)
        except Exception as exc:
            self._status = AccompanimentStatus.FAILED
            self._last_error = f"{type(exc).__name__}: {exc}"
            logger.error("HybridAccompanimentEngine worker failed: %s", self._last_error)


def create_accompaniment_engine(
    config: AccompanimentConfig,
    sample_rate_hz: int = MRT2_SAMPLE_RATE_HZ,
    *,
    system_factory: Callable[[str], MrtSystemProtocol] = default_mrt2_system_factory,
    preload_presets: bool = True,
    fallback_to_groove: bool = True,
) -> AccompanimentEngine:
    """Instantiate the configured accompaniment backend (`hybrid`, `groove`, or `mrt2`).

    Out-of-the-box behavior:
    - `enabled=False` -> `NullAccompaniment(DISABLED)`.
    - `backend="groove"` -> `SymbolicGrooveEngine` (zero neural dependencies).
    - `backend="hybrid"` -> `HybridAccompanimentEngine`; if Magenta RT2 weights are missing and
      `fallback_to_groove=True`, degrades gracefully to `SymbolicGrooveEngine` with an actionable
      install notice so first-time users can jam immediately.
    - `backend="mrt2"` -> `Mrt2Accompaniment`; if weights are missing or broken, returns
      `NullAccompaniment(UNAVAILABLE)` with install guidance while drums and monitor keep running.
    """
    if not config.enabled:
        return NullAccompaniment(
            style=config.style,
            instrument=config.instrument,
            follow_improvise=config.follow_improvise,
        )

    if config.backend == "groove":
        return SymbolicGrooveEngine(config, sample_rate_hz=sample_rate_hz)

    try:
        mrt2 = Mrt2Accompaniment(
            config,
            sample_rate_hz=sample_rate_hz,
            system_factory=system_factory,
            preload_presets=preload_presets,
        )
    except Exception as exc:
        detail = f"{type(exc).__name__}: {exc}"
        guidance = format_missing_model_guidance(config.model_size, detail)
        if config.backend == "hybrid" and fallback_to_groove:
            logger.warning("%s Falling back to SymbolicGrooveEngine.", guidance)
            return SymbolicGrooveEngine(
                config,
                sample_rate_hz=sample_rate_hz,
                notice=guidance,
            )
        logger.warning("%s Falling back to NullAccompaniment.", guidance)
        return NullAccompaniment(
            style=config.style,
            instrument=config.instrument,
            follow_improvise=config.follow_improvise,
            unavailable_reason=guidance,
        )

    if config.backend == "hybrid":
        return HybridAccompanimentEngine(config, sample_rate_hz=sample_rate_hz, mrt2_engine=mrt2)
    return mrt2
