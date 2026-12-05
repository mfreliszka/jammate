"""Magenta RealTime 2 (MLX) neural adapter, Hybrid engine, and factory.

Maintains strict architectural honesty (`GEMINI.md` Section 5) with `mrt2_base` as standard:
- `Mrt2Accompaniment` (`backend="mrt2"`): runs genuine in-process `MagentaRT2System` MLX inference
  on `Stream(gpu, 1)` (`jammate-mlx`), using `use_mapper=True` MusicCoCa audio-space style tokens,
  strong `PIANOROLL_WITH_ONSETS` pitch locking compensated for `output_ring` lead latency,
  role-specific `AccompanimentToneFilter` isolation, and a non-blocking neural continuity feeder
  (`jammate-ai-feeder`) that prevents digital zero-gap chopper underruns when `mrt2_base` runs
  above `40 ms/frame` on earlier Apple Silicon chips.
- `HybridAccompanimentEngine` (`backend="hybrid"`): combines the exact-tuned, BeatClock-locked
  `GrooveAccompanimentSynthesizer` foundation with a pitch-coherent `Mrt2Accompaniment` neural
  texture layer that automatically flushes stale chords on riff changes (`E -> F -> C`) and
  smoothly crossfades via raised-cosine Packet-Loss Concealment (PLC).
- `create_accompaniment_engine`: instantiates the requested backend; when `"hybrid"` is selected on
  a machine without Magenta RT2 weights installed, transparently degrades to `SymbolicGrooveEngine`
  with explicit `uv run mrt models download mrt2_base` instructions in `stats.notice`.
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
    TOKEN_OFF,
    AccompanimentEngine,
    AccompanimentStats,
    AccompanimentStatus,
    NoteTracker,
)
from jammate.ai.groove_synth import (
    CURSOR_RESYNC_THRESHOLD_FRAMES,
    GrooveAccompanimentSynthesizer,
    SymbolicGrooveEngine,
    _peaking_eq_sos,
)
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
FEEDER_POLL_SECONDS = 0.006
CROSSFADE_SAMPLES = 384  # 8.0 ms raised-cosine boundary / PLC / bridge ramp at 48 kHz

BASS_TONE_HIGHPASS_HZ = 38.0
BASS_TONE_LOWPASS_HZ = 680.0
GUITAR_TONE_HIGHPASS_HZ = 110.0
GUITAR_TONE_LOWPASS_HZ = 4_000.0
GUITAR_PIANOROLL_UPPER_CUTOFF_MIDI = 68  # G#4: block piano/organ upper voices in AI guitar mode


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


def _is_pitch_compatible(neural_pc: int | None, live_pc: int) -> bool:
    """Return True if `neural_pc` matches `live_pc` (unison or perfect fifth)."""
    if neural_pc is None:
        return True
    diff = (neural_pc - live_pc) % 12
    return diff in (0, 7)


def _neural_guitar_presence_ratio(samples: np.ndarray, sample_rate_hz: int) -> float:
    """Return fraction of `100..3800 Hz` energy inside electric-guitar presence (`600..3500 Hz`)."""
    if len(samples) < 64:
        return 1.0
    mono = samples.mean(axis=1).astype(np.float64)
    energy = float(np.dot(mono, mono))
    if energy < 1e-10:
        return 1.0
    spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)))) ** 2
    freqs = np.fft.rfftfreq(len(mono), 1.0 / float(sample_rate_hz))
    band = float(np.sum(spec[(freqs >= 100.0) & (freqs <= 3_800.0)])) + 1e-12
    pres = float(np.sum(spec[(freqs >= 600.0) & (freqs <= 3_500.0)]))
    return pres / band


def _raised_cosine_fade_in(length: int) -> np.ndarray:
    return (0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, length, dtype=np.float32))))[
        :, np.newaxis
    ]


def _raised_cosine_fade_out(length: int) -> np.ndarray:
    return (0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, length, dtype=np.float32))))[
        :, np.newaxis
    ]


class AccompanimentToneFilter:
    """State-preserving IIR tone filter isolating AI Bass or AI Rhythm Guitar.

    Runs on the AI generation worker thread (never in the realtime audio callback):
    - When `instrument == "guitar"` (AI plays **Bass**): 2nd-order high-pass at 38 Hz + 4th-order
      Butterworth low-pass at 680 Hz so sub-DC rumble is removed and only warm bass fundamental
      and low harmonics pass (attenuating > 1.5 kHz by >= 24 dB).
    - When `instrument == "bass"` (AI plays **Rhythm Guitar**): 2nd-order high-pass at 110 Hz +
      anti-organ low-mid scoop (`420 Hz`, `-3 dB`) + guitar speaker presence peak (`1650 Hz`,
      `+4 dB`) + 4th-order low-pass at 4000 Hz clearing low bass frequencies for the user's bass
      and rolling off codec fizz.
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
            hp = np.asarray(
                butter(2, BASS_TONE_HIGHPASS_HZ, btype="highpass", fs=sample_rate_hz, output="sos"),
                dtype=np.float64,
            )
            lp = np.asarray(
                butter(4, BASS_TONE_LOWPASS_HZ, btype="lowpass", fs=sample_rate_hz, output="sos"),
                dtype=np.float64,
            )
            return np.vstack((hp, lp))
        hp = np.asarray(
            butter(2, GUITAR_TONE_HIGHPASS_HZ, btype="highpass", fs=sample_rate_hz, output="sos"),
            dtype=np.float64,
        )
        anti_organ = _peaking_eq_sos(420.0, -3.0, 1.0, sample_rate_hz)
        presence = _peaking_eq_sos(1_650.0, 4.0, 1.0, sample_rate_hz)
        lp = np.asarray(
            butter(4, GUITAR_TONE_LOWPASS_HZ, btype="lowpass", fs=sample_rate_hz, output="sos"),
            dtype=np.float64,
        )
        return np.vstack((hp, anti_organ, presence, lp))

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


def default_mrt2_system_factory(model_size: str = "mrt2_base") -> MrtSystemProtocol:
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
    """In-process Magenta RT2 (`mrt2_base` standard) neural accompaniment engine.

    Uses `BeatClock` lead-compensated `PIANOROLL_WITH_ONSETS` beat pulsing with strong `notes_cfg`
    to keep the 25 Hz codec locked to the player's actual chord/riff roots, plus a non-blocking
    feeder thread (`jammate-ai-feeder`) that bridges GPU latency with raised-cosine crossfaded
    neural sustain whenever inference exceeds `40 ms/frame` (zero digital-zero chopper underruns).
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
            MRT2_SAMPLES_PER_FRAME * 2,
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

        # Pitch coherence & neural continuity bridge state
        self._ring_write_lock = threading.Lock()
        self._last_generated_root_pc: int | None = None
        self._last_output_sample = np.zeros((1, MRT2_CHANNELS), dtype=np.float32)
        self._recent_neural_chunk: np.ndarray | None = None
        self._recent_neural_pc: int | None = None
        self._bridge_decay: float = 1.0

        self._gen_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._feeder_thread: threading.Thread | None = None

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

    @property
    def last_generated_root_pc(self) -> int | None:
        return self._last_generated_root_pc

    def set_gate_gain(self, gain: float) -> None:
        """Set the musical entry/silence gate gain (`0.0..1.0`)."""
        prev = self._gate_gain
        self._gate_gain = max(0.0, min(1.0, float(gain)))
        if self._gate_gain <= 0.0 and prev > 0.0:
            with self._ring_write_lock:
                self._recent_neural_chunk = None
                self._bridge_decay = 1.0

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
        self._feeder_thread = threading.Thread(
            target=self._run_feeder, name="jammate-ai-feeder", daemon=False
        )
        self._thread.start()
        self._feeder_thread.start()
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
        if self._feeder_thread is not None:
            self._feeder_thread.join()
            self._feeder_thread = None
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        with self._ring_write_lock:
            self._recent_neural_chunk = None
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

    def _current_target_root_pc(self) -> int | None:
        active = self._note_tracker.active_note
        if active is not None:
            return int(active) % 12
        return self._note_tracker.target_key_pc

    def _generate_neural_samples(self, frames: int | None = None) -> tuple[np.ndarray, int | None]:
        """Run one `MagentaRT2System.generate()` step and return `(filtered_stereo, root_pc)`."""
        chunk_frames = self._config.chunk_frames if frames is None else frames
        n_samples = chunk_frames * MRT2_SAMPLES_PER_FRAME
        style_key = self._style
        instrument = self._instrument

        playback_start = self._current_stream_frame + self._output_ring.available_frames()
        playback_end = playback_start + n_samples
        pulse_beat = beat_crosses_window(self._clock, playback_start, playback_end)

        cond_root_pc = self._current_target_root_pc()
        pianoroll = self._note_tracker.consume_pianoroll(force_onset=pulse_beat)
        if instrument == "bass" and bool(np.any(pianoroll > 0)):
            # Block piano right-hand / organ upper-drawbar harmonics above G4 (MIDI 67)
            pianoroll[GUITAR_PIANOROLL_UPPER_CUTOFF_MIDI:] = TOKEN_OFF
        drum_cond = [self._config.drum_token]
        effective_gain = self._gate_gain * self._ai_gain_multiplier

        style_cond = self._get_or_embed_style(style_key, instrument)
        preset = self._resolve_preset(style_key)
        mapping = map_follow_improvise(
            preset,
            self._effective_follow_improvise,
            self._intensity,
            instrument=instrument,
        )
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

        if self._ms_per_frame > 39.0 and self._frames_generated >= chunk_frames * 2:
            self._notice = (
                f"{self._config.model_size} at {self._ms_per_frame:.1f} ms/frame — "
                "neural continuity bridge active for glitch-free audio."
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
        return samples, cond_root_pc

    def _write_smoothed(self, samples: np.ndarray, root_pc: int | None) -> np.ndarray:
        """Apply a short raised-cosine boundary smooth when needed and write to `output_ring`."""
        out = samples
        if len(out) > 1:
            jump = float(np.max(np.abs(out[0:1] - self._last_output_sample)))
            if jump > 0.06:
                fade_len = min(CROSSFADE_SAMPLES, len(out))
                ramp = _raised_cosine_fade_in(fade_len)
                out = out.copy()
                out[:fade_len] = self._last_output_sample * (1.0 - ramp) + out[:fade_len] * ramp
            self._last_output_sample[:] = out[-1:]
        self._last_generated_root_pc = root_pc
        self._output_ring.write(out)
        return out

    def generate_chunk(self, frames: int | None = None) -> np.ndarray:
        """Generate one chunk of `frames` via Magenta RT2 MLX and push to `output_ring`."""
        samples, cond_root_pc = self._generate_neural_samples(frames=frames)
        with self._ring_write_lock:
            self._recent_neural_chunk = samples
            self._recent_neural_pc = cond_root_pc
            self._bridge_decay = 1.0
            return self._write_smoothed(samples, cond_root_pc)

    def _make_bridge_segment(self, src: np.ndarray, length: int) -> np.ndarray:
        """Build a click-free forward-decaying neural sustain bridge (no reversed organ swells)."""
        n = min(length, len(src))
        if n <= 0:
            return np.zeros((length, MRT2_CHANNELS), dtype=np.float32)
        grain = src[-n:].copy()
        fade_len = min(CROSSFADE_SAMPLES, n // 2)
        if fade_len > 1:
            ramp_in = _raised_cosine_fade_in(fade_len)
            grain[:fade_len] = (
                self._last_output_sample * (1.0 - ramp_in) + grain[:fade_len] * ramp_in
            )
        self._bridge_decay = max(0.25, self._bridge_decay * 0.86)
        env = np.linspace(1.0, 0.78, n, dtype=np.float32)[:, np.newaxis] * np.float32(
            self._bridge_decay
        )
        grain *= env
        return np.ascontiguousarray(grain, dtype=np.float32)

    def _run(self) -> None:
        """MLX producer thread: generates fresh neural chunks directly into `output_ring`."""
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
            self._stop_event.set()
            logger.error("MRT2 generation worker failed: %s", self._last_error)

    def _run_feeder(self) -> None:
        """Non-blocking neural continuity bridge preventing underruns when MLX RTF > 1.0."""
        bridge_len = MRT2_SAMPLES_PER_FRAME * 2  # 80 ms bridge grain
        try:
            while not self._stop_event.is_set():
                if (
                    self._musical_context_synced and self._gate_gain <= 0.0
                ) or self._status == AccompanimentStatus.FAILED:
                    self._stop_event.wait(FEEDER_POLL_SECONDS)
                    continue

                if self._output_ring.available_frames() >= bridge_len:
                    self._stop_event.wait(FEEDER_POLL_SECONDS)
                    continue

                with self._ring_write_lock:
                    if (
                        self._output_ring.available_frames() < bridge_len
                        and self._recent_neural_chunk is not None
                        and self._gate_gain > 0.0
                    ):
                        target_pc = self._current_target_root_pc()
                        if target_pc is None or _is_pitch_compatible(
                            self._recent_neural_pc, target_pc
                        ):
                            bridge = self._make_bridge_segment(
                                self._recent_neural_chunk, bridge_len
                            )
                            self._write_smoothed(bridge, self._recent_neural_pc)
                self._stop_event.wait(FEEDER_POLL_SECONDS)
        except Exception as exc:
            self._status = AccompanimentStatus.FAILED
            self._last_error = f"{type(exc).__name__}: {exc}"
            self._stop_event.set()
            logger.error("MRT2 feeder thread failed: %s", self._last_error)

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
    """Combines exact-tuned `GrooveAccompanimentSynthesizer` with pitch-coherent `mrt2_base`.

    Architecture:
    - Primary foundation (`0.84` gain): rebuilt `GrooveAccompanimentSynthesizer` locked to exact
      `BeatClockSnapshot` sample frames via a continuous monotonic render cursor (`< 1 ms`, zero
      underruns, follows `E -> F -> C` and all non-diatonic riffs instantaneously).
    - Neural harmonic/amp texture (`0.22..0.38` gain scaled by `Follow <-> Improvise` and style):
      `Mrt2Accompaniment` (`mrt2_base`) running asynchronously, gated by a **pitch-coherence
      check** so stale neural audio from a previous chord never bleeds over a new chord.
    - Packet-Loss Concealment (PLC): `8.0 ms` raised-cosine ramps smoothly fade neural texture in
      and out on chord transitions or GPU lag with zero clicks or dropped samples.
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
                seconds_to_frames(0.10, sample_rate_hz),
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
        self._render_cursor_frame: int | None = None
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
                self._render_cursor_frame = None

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
            self._render_cursor_frame = None
        if self._status != AccompanimentStatus.FAILED:
            self._status = AccompanimentStatus.STOPPED

    def set_style(self, style: str) -> None:
        self._style = style
        with self._lock:
            self._synth.set_style(style)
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
        if self._instrument == "bass":
            base = 0.18 if self._style in ("shoegaze", "stoner_rock") else 0.15
            return min(0.26, base + 0.10 * self._effective_follow_improvise)
        base = 0.26 if self._style in ("shoegaze", "stoner_rock") else 0.20
        return min(0.38, base + 0.14 * self._effective_follow_improvise)

    def generate_chunk(self, frames: int | None = None, *, sync_neural: bool = False) -> np.ndarray:
        chunk_frames = min(2, self._config.chunk_frames) if frames is None else frames
        n_samples = chunk_frames * MRT2_SAMPLES_PER_FRAME
        effective_gain = self._gate_gain * self._ai_gain_multiplier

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
            target_start = self._current_stream_frame + self._output_ring.available_frames()
            if (
                self._render_cursor_frame is None
                or abs(target_start - self._render_cursor_frame) > CURSOR_RESYNC_THRESHOLD_FRAMES
            ):
                self._render_cursor_frame = target_start
            playback_start = self._render_cursor_frame
            groove_audio = self._synth.render_chunk(
                n_samples,
                gate_gain=effective_gain,
                start_frame=playback_start,
            )
            self._render_cursor_frame = playback_start + n_samples

            neural_buf = np.zeros((n_samples, 2), dtype=np.float32)
            has_neural = False
            if (
                effective_gain > 0.0
                and mrt_ring is not None
                and mrt_ring.available_frames() >= n_samples
            ):
                mrt_ring.read(neural_buf)
                # Pitch-coherence gate: only blend neural audio that matches the player's live
                # chord root so stale MLX chunks never clash after a chord change (`E -> F -> C`).
                if _is_pitch_compatible(
                    self._mrt2.last_generated_root_pc,
                    self._synth.live_root_pc,
                ):
                    has_neural = True

            fade_len = min(CROSSFADE_SAMPLES, n_samples)
            raw_w_neural = self._neural_blend_weight()
            if has_neural and self._instrument == "bass":
                # Anti-organ timbral guard: if neural chunk lacks electric-guitar presence
                # (`600..3500 Hz`), duck its mix weight so organ/pad drift never leaks through.
                pres_ratio = _neural_guitar_presence_ratio(neural_buf, self._sample_rate_hz)
                if pres_ratio < 0.22:
                    raw_w_neural *= 0.30
            w_neural = np.float32(raw_w_neural)
            w_groove = np.float32(0.88 if self._instrument == "bass" else 0.84)
            if has_neural:
                if not self._neural_active_prev and fade_len > 1:
                    ramp = _raised_cosine_fade_in(fade_len)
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
                    decay = _raised_cosine_fade_out(fade_len)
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

    Out-of-the-box behavior (`mrt2_base` standard):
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
