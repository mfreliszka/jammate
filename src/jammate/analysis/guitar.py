"""Polyphonic electric guitar power-chord and chord root extraction.

Runs on the analysis worker thread when `config.instrument == "guitar"`, never in the audio
callback. Complements monophonic YIN (`analysis/pitch.py`) in two ways:

1. **Power-chord subharmonic & harmonic correction (when YIN is voiced):**
   - A power chord's root (`f0`) and fifth (`~1.5 * f0`) share a composite period of `2 / f0`
     (frequency `0.5 * f0`), causing raw YIN to report an octave below the root (`E1..D2`, below
     standard guitar `E2 = 82.4 Hz`) when searching down to `60 Hz` (or `35 Hz`). By checking
     whether the fundamental at `f_yin` is absent (`a1 << a2`) while `2 * f_yin` and `3 * f_yin`
     carry the chord energy, `GuitarChordAnalyzer` corrects the subharmonic trap to the true root.
   - Conversely, when a full chord (`root + fifth + octave`, e.g. `A2 + E3 + A3`) causes YIN to
     lock onto the octave (`2 * f0 = A3`) or fifth (`1.5 * f0 = E3`), `GuitarChordAnalyzer` checks
     whether both the lower root (`0.5 * f_yin`) and lower fifth (`0.75 * f_yin`) have true local
     spectral peaks, recovering the true bass root (`A2`) without ever affecting single notes.

2. **Polyphonic chord root & quality extraction (when YIN is unvoiced or a chord is played):**
   Multi-string open/barre major and minor chords often have YIN aperiodicity above the monophonic
   threshold (`frequency_hz = None`). Using parabolic local-maximum peak detection
   (`_local_peak_near`) so adjacent semitones never bleed across the Hann mainlobe,
   `GuitarChordAnalyzer` extracts the chord root (`root_midi`, `root_hz`), quality (`"power"`,
   `"major"`, `"minor"`), and active chord tones (`chord_notes`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from jammate.analysis.notes import hz_to_midi_float, midi_to_hz
from jammate.analysis.pitch import YinResult
from jammate.config import AnalysisConfig
from jammate.music.events import MidiNote

type ChordType = Literal["single", "power", "major", "minor"]

FFT_FRAMES = 8192
CHORD_WINDOW_SECONDS = 0.085  # 4080 frames at 48 kHz: sine mainlobe half-width = 17.6 Hz
