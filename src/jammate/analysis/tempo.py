"""Tempo estimation and locking.

Runs on the analysis worker thread, once per onset; it never sees audio. Estimation is a pure
function of onset times in seconds (`estimate_tempo`), so tests drive it with synthetic onset
lists. `TempoTracker` adds the lock/unlock hysteresis and the gradual adaptation.

Estimation looks at the onsets of the last `window_seconds`. Their weights fall off with age
(`recency_seconds`), so the evidence rolls forward with the playing. For a grid of period p, it
measures two things:

- Alignment (`mean_resultants`). Every onset becomes a phase on a circle of circumference p. The
  alignment is the length of the onsets' weighted mean resultant, |sum w·exp(2πi·t/p)| / sum w:
  1 when all onsets sit on one grid of period p, near 0 when they spread around it. Squared, it
  is the sum over all pairs of onsets of w_i·w_j·cos(2π·Δt/p), so inter-onset intervals that are
  whole multiples of p raise it and the others lower it. The resultant's angle is the grid's
  phase.
- Fit (`grid_fit`). The weighted share of onsets within about `timing_tolerance_seconds` of that
  phased grid, minus the share that random onsets would reach: a fine grid is hit by chance, so
  it can score little. Its tolerance is absolute, like human timing errors. The alignment's is
  relative: an onset 77 ms off a 0.6 s grid still counts 0.7 there. So by alignment, a grid of
  three beats per bar fits a 3+3+2 riff almost as well as the real one; by fit it doesn't.

Candidates, with half/double normalization. A beat period B is scored by the summed fit of its
grid and of its 8th, 16th and 32nd subdivisions (B, B/2, B/4, B/8, down to MIN_PULSE_SECONDS).
Whichever of these the riff fills, its grid shows up in the sum; a period that fits only by
coincidence (3:2 against the played grid, say) gets little support at any level. Beats are scored
only within one octave around a reference tempo, so B never competes with 2B or B/2, which fit
8th-note playing equally well: the octave is the normalization. Before a lock the reference
is `preferred_bpm`, so 8th notes at 92 BPM read as 92, not 184. Once locked it is the locked
tempo, so a half-time passage can't halve it.

The best beat is interpolated between candidate steps: on the recorded riffs, within ±1 BPM. Its
`clarity` is the alignment at its best-filled level: 0.6-0.97 on the recorded riffs and chords.
A few random onsets always fit some grid, so `significance` (effective onset count x clarity
squared, the Rayleigh statistic) also says how many onsets back the estimate.
"""

import math
from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.special import erf

from jammate.config import AnalysisConfig, TempoConfig
from jammate.music.events import OnsetEvent, SampleFrame, TempoUpdate, frames_to_seconds

STEPS_PER_OCTAVE = 144  # beat candidates 0.5% apart
EDGE_STEPS = 1  # a candidate past each end of the octave, so a peak at its edge interpolates
GRID_LEVELS = 4  # the beat and its 8th, 16th and 32nd subdivisions
MIN_PULSE_SECONDS = 0.07  # finer grids drown in timing jitter (16ths at 214 BPM)
