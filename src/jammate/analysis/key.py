"""Key and tonal-center estimation over a rolling musical window.

Runs on the analysis worker thread, never in the audio callback. Maintains an exponentially
decaying 12-bin pitch-class histogram (`C, C#,..., B`) alongside a tonic-anchor histogram that
weights:
- note duration (sustained notes outweigh brief chromatic passing tones);
- metric placement (`downbeat_weight = 1.5x` near beat-1 downbeats or phrase starts after silence);
- phrase-ending stability (`phrase_end_weight = 1.3x` when a note resolves into a silence gap
  `>= phrase_end_silence_seconds`);
- onset velocity / attack strength and polyphonic guitar chord tones;
- lowest-note bass root prior (guitar and bass riffs anchor the tonic at the bottom of the riff).

Scores all 12 pitch classes against minor/pentatonic/blues and major tonal profiles and applies
switching hysteresis (`switch_margin`, `min_confidence`) so chromatic passing tones never flip
a locked key.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from jammate.analysis.notes import NOTE_NAMES
from jammate.config import AnalysisConfig, Instrument
from jammate.music.events import (
    KeyUpdate,
    MidiNote,
    OnsetEvent,
    PitchEvent,
    SampleFrame,
    SilenceEvent,
    frames_to_seconds,
)

type KeyMode = Literal["minor", "major"]
