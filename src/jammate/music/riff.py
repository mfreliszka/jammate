"""Bar-quantized riff fingerprinting, detection, and bounded session memory.

At each bar boundary from `BeatClock`, `RiffDetector` quantizes the completed bar's onsets and
notes into a 16-step `BarFingerprint`:
- `onset_mask`: 16-step normalized onset-strength mask (`0.0..1.0`);
- `pitch_classes`: 16-step relative pitch-class contour (`-1` for rest, `0..11` relative to
  `root_pc`);
- `root_pc`: dominant pitch class (`0..11`) of the bar;
- `mean_intensity`: average intensity across the bar (`0.0..1.0`).

It compares 1-bar and 2-bar sliding windows using a weighted similarity metric combining rhythmic
cosine similarity, pitch-contour agreement, and root pitch-class agreement. Consecutive matching
windows lock `riff_id` (`"riff_A"`, `"riff_B"`,...) and increment `riff_iteration`. When a
playing bar diverges below `riff_change_threshold`, `RiffDetector` flags `riff_changed = True` and
either recalls a matching riff from `SessionMemory` (`max_riffs = 16`) or mints a new `riff_id`.

Realtime safety: runs on the analysis worker thread (never in the audio callback).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, replace

from jammate.analysis.key import BassRegister
from jammate.config import RiffConfig
from jammate.music.beat_clock import BeatClockSnapshot
from jammate.music.events import (
    IntensityUpdate,
    MidiNote,
    MusicalEvent,
    OnsetEvent,
    PitchEvent,
    PlayingStateUpdate,
    SampleFrame,
    SilenceEvent,
)


@dataclass(frozen=True, slots=True)
class BarFingerprint:
    """Quantized 1-bar musical fingerprint."""

    bar_index: int
    onset_mask: tuple[float, ...]
    pitch_classes: tuple[int, ...]
    root_pc: int | None
    mean_intensity: float = 0.0

    def __post_init__(self) -> None:
        if len(self.onset_mask) == 0 or len(self.onset_mask) != len(self.pitch_classes):
            raise ValueError("onset_mask and pitch_classes must be non-empty and equal length")
        if self.root_pc is not None and not 0 <= self.root_pc < 12:
            raise ValueError(f"root_pc must be in 0..11 or None, got {self.root_pc}")

    @property
    def steps_per_bar(self) -> int:
        return len(self.onset_mask)

    @property
    def active_steps(self) -> int:
        return sum(
            1
            for onset, pc in zip(self.onset_mask, self.pitch_classes, strict=True)
            if onset > 0.0 or pc >= 0
        )

    @property
    def is_silent(self) -> bool:
        return self.active_steps == 0

    @property
    def absolute_pitch_classes(self) -> tuple[int, ...]:
        if self.root_pc is None:
            return (-1,) * len(self.pitch_classes)
        return tuple(-1 if pc < 0 else (self.root_pc + pc) % 12 for pc in self.pitch_classes)


@dataclass(frozen=True, slots=True)
class RiffMemoryEntry:
    """Canonical fingerprint and musical preferences stored for a riff in `SessionMemory`."""

    riff_id: str
    fingerprint: BarFingerprint
    second_bar_fingerprint: BarFingerprint | None = None
    accent_mask: tuple[float, ...] = ()
    preferred_drum_pattern_id: str | None = None
    preferred_intensity_tier: str | None = None
    estimated_key: str | None = None
    bass_register: BassRegister = "low"
    times_played: int = 1
    last_seen_bar: int = 0

    @property
    def window_bars(self) -> int:
        return 2 if self.second_bar_fingerprint is not None else 1


@dataclass(frozen=True, slots=True)
class RiffDetectionResult:
    """Result of evaluating a completed bar in `RiffDetector`."""

    bar_index: int
    fingerprint: BarFingerprint
    riff_id: str | None
    riff_iteration: int
    riff_changed: bool
    similarity: float
    recalled_entry: RiffMemoryEntry | None = None
