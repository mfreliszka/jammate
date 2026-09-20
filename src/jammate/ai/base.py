"""AccompanimentEngine Protocol, NoteTracker, and failure boundary."""

from __future__ import annotations

import contextlib
import logging
import threading
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol, runtime_checkable

import numpy as np

from jammate.audio.ring_buffer import RingBuffer
from jammate.config import Instrument
from jammate.music.events import (
    IntensityUpdate,
    MidiNote,
    MusicalEvent,
    OnsetEvent,
    PitchEvent,
    PlayingStateUpdate,
    SilenceEvent,
)

logger = logging.getLogger(__name__)

PIANOROLL_PITCHES = 128
TOKEN_MASKED = -1
TOKEN_OFF = 0
TOKEN_HELD = 1
TOKEN_ONSET = 2

BASS_REGISTER_MIN_MIDI = 28  # E1 (lowest string on standard 4-string bass)
BASS_REGISTER_MAX_MIDI = 39  # D#2
GUITAR_CHORD_MIN_MIDI = 40  # E2 (lowest string on standard 6-string guitar)
GUITAR_CHORD_MAX_MIDI = 59  # B3


def voice_for_bass_accompaniment(midi_note: MidiNote) -> tuple[MidiNote, ...]:
    """Map a player's guitar root note into the AI bass fundamental register (`28..39`, E1..D#2)."""
    pc = int(midi_note) % 12
    bass_root = BASS_REGISTER_MIN_MIDI + ((pc - (BASS_REGISTER_MIN_MIDI % 12)) % 12)
    return (bass_root,)


def voice_for_guitar_accompaniment(
    midi_note: MidiNote,
    chord_notes: tuple[MidiNote, ...] = (),
) -> tuple[MidiNote, ...]:
    """Map a player's bass note into the AI rhythm-guitar chord register (`40..59`, E2..B3)."""
    if chord_notes:
        in_register = tuple(
            int(n) for n in chord_notes if GUITAR_CHORD_MIN_MIDI <= int(n) <= GUITAR_CHORD_MAX_MIDI
        )
        if in_register:
            return in_register
    pc = int(midi_note) % 12
    guitar_root = GUITAR_CHORD_MIN_MIDI + ((pc - (GUITAR_CHORD_MIN_MIDI % 12)) % 12)
    fifth = guitar_root + 7
    if fifth <= GUITAR_CHORD_MAX_MIDI:
        return (guitar_root, fifth)
    return (guitar_root,)


class AccompanimentStatus(StrEnum):
    """Lifecycle and health state of the AI accompaniment subsystem."""

    DISABLED = "disabled"
    LOADING = "loading"
    READY = "ready"
    RUNNING = "running"
    STOPPED = "stopped"
    UNAVAILABLE = "unavailable"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class AccompanimentStats:
    """Diagnostic snapshot of the AI accompaniment subsystem."""

    status: AccompanimentStatus
    style: str
    active_note: MidiNote | None
    intensity: float
    follow_improvise: float
    buffer_seconds: float
    ms_per_frame: float
    frames_generated: int
    last_error: str | None = None
    backend: str = "mrt2"
    notice: str | None = None


@runtime_checkable
class AccompanimentEngine(Protocol):
    """Model-independent interface for realtime generative accompaniment."""

    @property
    def output_ring(self) -> RingBuffer | None: ...

    @property
    def status(self) -> AccompanimentStatus: ...

    def start(self) -> None: ...

    def stop(self) -> None: ...

    def set_style(self, style: str) -> None: ...

    def set_instrument(self, instrument: Instrument) -> None: ...

    def note_on(self, midi_note: MidiNote) -> None: ...

    def note_off(self, midi_note: MidiNote) -> None: ...

    def set_intensity(self, intensity: float) -> None: ...

    def set_follow_improvise(self, follow_improvise: float) -> None: ...

    def stats(self) -> AccompanimentStats: ...


class NoteTracker:
    """Monophonic note-lifecycle tracker turning analysis events into `note_on` / `note_off`.

    Guarantees:
    - At most one note is active at any time.
    - When changing pitch (`old -> new`), `note_off(old)` is always called before `note_on(new)`.
    - Repeating the already-active `midi_note` is a no-op (no duplicate `note_on`).
    - `SilenceEvent` ends the active note with `note_off`.
    - `all_notes_off` ends any active note on session stop or error cleanup.
    - Also maintains a 128-slot pianoroll helper (`consume_pianoroll`) where non-active pitches are
      `-1` (`TOKEN_MASKED`) and the active voiced backing note(s) report `2` (`TOKEN_ONSET`) on the
      first chunk and `1` (`TOKEN_HELD`) while held.
    """

    def __init__(
        self,
        engine: AccompanimentEngine | None = None,
        *,
        instrument: Instrument = "bass",
    ) -> None:
        self._engine = engine
        self._instrument: Instrument = instrument
        self._lock = threading.Lock()
        self._active_note: MidiNote | None = None
        self._active_chord_notes: tuple[MidiNote, ...] = ()
        self._onset_pending: bool = False
        self._target_key_pc: int | None = None
        self._phrase_active: bool = False
        self._last_octave_base: int = 36

    @property
    def instrument(self) -> Instrument:
        return self._instrument

    @property
    def active_note(self) -> MidiNote | None:
        return self._active_note

    @property
    def active_chord_notes(self) -> tuple[MidiNote, ...]:
        return self._active_chord_notes

    @property
    def target_key_pc(self) -> int | None:
        return self._target_key_pc

    def set_engine(self, engine: AccompanimentEngine | None) -> None:
        self._engine = engine

    def set_instrument(self, instrument: Instrument) -> None:
        """Select the player's instrument (`guitar` -> AI plays bass; `bass` -> AI plays guitar)."""
        with self._lock:
            self._instrument = instrument

    def set_harmonic_anchor(
        self,
        target_key_pc: int | None,
        *,
        user_is_playing: bool = True,
    ) -> None:
        """Supply or clear `target_key_pc` (`0..11`) to anchor brief rests in a phrase."""
        if target_key_pc is not None and not 0 <= target_key_pc < 12:
            raise ValueError(f"target_key_pc must be in 0..11 or None, got {target_key_pc}")
        with self._lock:
            self._target_key_pc = target_key_pc
            self._phrase_active = bool(user_is_playing)

    def handle_event(self, event: MusicalEvent) -> None:
        """Process a `MusicalEvent` (`PitchEvent`, `OnsetEvent`, `SilenceEvent`, etc.)."""
        if isinstance(event, PitchEvent):
            self.on_pitch(event.midi_note, chord_notes=event.chord_notes)
        elif isinstance(event, OnsetEvent):
            self.on_onset()
        elif isinstance(event, SilenceEvent):
            self.on_silence()
        elif isinstance(event, PlayingStateUpdate):
            with self._lock:
                self._phrase_active = event.user_is_playing
            if not event.user_is_playing:
                self.on_silence()
        elif isinstance(event, IntensityUpdate) and self._engine is not None:
            self._engine.set_intensity(event.intensity)

    def on_onset(self) -> None:
        """Mark a re-attack on the currently held note so the next chunk emits `TOKEN_ONSET`."""
        with self._lock:
            if self._active_note is not None:
                self._onset_pending = True
        engine = self._engine
        if engine is not None:
            inner = getattr(engine, "inner", engine)
            inner_tracker = getattr(inner, "_note_tracker", None)
            if isinstance(inner_tracker, NoteTracker) and inner_tracker is not self:
                inner_tracker.on_onset()

    def on_pitch(
        self,
        midi_note: MidiNote,
        *,
        chord_notes: tuple[MidiNote, ...] = (),
    ) -> None:
        if not 0 <= midi_note < PIANOROLL_PITCHES:
            raise ValueError(f"midi_note must be in 0..127, got {midi_note}")
        valid_chord = tuple(n for n in chord_notes if 0 <= n < PIANOROLL_PITCHES)
        with self._lock:
            previous = self._active_note
            prev_chord = self._active_chord_notes
            self._last_octave_base = max(24, min(72, (midi_note // 12) * 12))
            if previous == midi_note and prev_chord == valid_chord:
                return
            self._active_note = midi_note
            self._active_chord_notes = valid_chord
            self._onset_pending = True

        engine = self._engine
        if engine is not None:
            inner = getattr(engine, "inner", engine)
            inner_tracker = getattr(inner, "_note_tracker", None)
            if isinstance(inner_tracker, NoteTracker) and inner_tracker is not self:
                with inner_tracker._lock:
                    inner_tracker._active_chord_notes = valid_chord
                    inner_tracker._onset_pending = True
            if previous != midi_note:
                if previous is not None:
                    engine.note_off(previous)
                engine.note_on(midi_note)

    def on_silence(self) -> None:
        """Release the active note while preserving `_phrase_active` for harmonic anchoring."""
        with self._lock:
            previous = self._active_note
            if previous is None:
                return
            self._active_note = None
            self._active_chord_notes = ()
            self._onset_pending = False

        if self._engine is not None:
            self._engine.note_off(previous)

    def all_notes_off(self) -> None:
        """Turn off any active note (called on stop/shutdown)."""
        with self._lock:
            self._target_key_pc = None
            self._phrase_active = False
        self.on_silence()

    def consume_pianoroll(self, *, force_onset: bool = False) -> np.ndarray:
        """Return a 128-int32 pianoroll (`2`=onset, `1`=held, `-1`=masked).

        When `force_onset=True` (used by beat-entrained conditioning on BeatClock subdivisions),
        active or anchored pitches emit `TOKEN_ONSET (2)` to entrain the codec rhythmically.
        """
        roll = np.full(PIANOROLL_PITCHES, TOKEN_MASKED, dtype=np.int32)
        with self._lock:
            note = self._active_note
            instrument = self._instrument
            if note is not None:
                token = TOKEN_ONSET if (self._onset_pending or force_onset) else TOKEN_HELD
                if instrument == "guitar":
                    voiced = voice_for_bass_accompaniment(note)
                else:
                    voiced = voice_for_guitar_accompaniment(note, self._active_chord_notes)
                for v in voiced:
                    if 0 <= v < PIANOROLL_PITCHES:
                        roll[v] = token
                self._onset_pending = False
            elif self._target_key_pc is not None and self._phrase_active:
                token = TOKEN_ONSET if force_onset else TOKEN_HELD
                if instrument == "guitar":
                    voiced = voice_for_bass_accompaniment(self._target_key_pc)
                else:
                    voiced = voice_for_guitar_accompaniment(self._target_key_pc)
                for v in voiced:
                    if 0 <= v < PIANOROLL_PITCHES:
                        roll[v] = token
        return roll


class GuardedAccompaniment:
    """Failure boundary around an `AccompanimentEngine`.

    Catches any exception from the underlying adapter, logs it outside the audio callback, marks
    `status = AccompanimentStatus.FAILED`, and stops forwarding calls so bass monitoring and drums
    continue unaffected.
    """

    def __init__(self, inner: AccompanimentEngine) -> None:
        self._inner = inner
        self._failed = False
        self._last_error: str | None = None

    @property
    def inner(self) -> AccompanimentEngine:
        return self._inner

    @property
    def output_ring(self) -> RingBuffer | None:
        if self._failed or self._inner.status == AccompanimentStatus.FAILED:
            return None
        return self._inner.output_ring

    @property
    def status(self) -> AccompanimentStatus:
        if self._failed:
            return AccompanimentStatus.FAILED
        return self._inner.status

    @property
    def last_error(self) -> str | None:
        return self._last_error or self._inner.stats().last_error

    def start(self) -> None:
        if self._failed:
            return
        try:
            self._inner.start()
        except Exception as exc:
            self._trip("start", exc)

    def stop(self) -> None:
        try:
            self._inner.stop()
        except Exception as exc:
            self._trip("stop", exc)

    def set_style(self, style: str) -> None:
        if self._failed:
            return
        try:
            self._inner.set_style(style)
        except Exception as exc:
            self._trip("set_style", exc)

    def set_instrument(self, instrument: Instrument) -> None:
        if self._failed:
            return
        set_inst = getattr(self._inner, "set_instrument", None)
        if not callable(set_inst):
            return
        try:
            set_inst(instrument)
        except Exception as exc:
            self._trip("set_instrument", exc)

    def note_on(self, midi_note: MidiNote) -> None:
        if self._failed:
            return
        try:
            self._inner.note_on(midi_note)
        except Exception as exc:
            self._trip("note_on", exc)

    def note_off(self, midi_note: MidiNote) -> None:
        if self._failed:
            return
        try:
            self._inner.note_off(midi_note)
        except Exception as exc:
            self._trip("note_off", exc)

    def set_intensity(self, intensity: float) -> None:
        if self._failed:
            return
        try:
            self._inner.set_intensity(intensity)
        except Exception as exc:
            self._trip("set_intensity", exc)

    def set_follow_improvise(self, follow_improvise: float) -> None:
        if self._failed:
            return
        try:
            self._inner.set_follow_improvise(follow_improvise)
        except Exception as exc:
            self._trip("set_follow_improvise", exc)

    def stats(self) -> AccompanimentStats:
        try:
            inner_stats = self._inner.stats()
        except Exception as exc:
            self._trip("stats", exc)
            return AccompanimentStats(
                status=AccompanimentStatus.FAILED,
                style="rock",
                active_note=None,
                intensity=0.0,
                follow_improvise=0.5,
                buffer_seconds=0.0,
                ms_per_frame=0.0,
                frames_generated=0,
                last_error=self._last_error,
            )
        if self._failed:
            return AccompanimentStats(
                status=AccompanimentStatus.FAILED,
                style=inner_stats.style,
                active_note=inner_stats.active_note,
                intensity=inner_stats.intensity,
                follow_improvise=inner_stats.follow_improvise,
                buffer_seconds=0.0,
                ms_per_frame=inner_stats.ms_per_frame,
                frames_generated=inner_stats.frames_generated,
                last_error=self._last_error or inner_stats.last_error,
            )
        return inner_stats

    def _trip(self, operation: str, exc: Exception) -> None:
        self._failed = True
        self._last_error = f"{type(exc).__name__}: {exc}"
        logger.error("AI accompaniment failed during %s: %s", operation, self._last_error)
        with contextlib.suppress(Exception):
            self._inner.stop()
