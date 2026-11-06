# analysis/ — Streaming Instrument Understanding

Transforms raw mono `48 kHz` input audio into structured musical observations (`PitchEvent`,
`OnsetEvent`, `IntensityUpdate`, `PlayingStateUpdate`, `TempoUpdate`, `KeyUpdate`). Analysis reports
observations with confidence scores; it makes no arrangement decisions and renders no audio.

| Module | Thread | Responsibility |
|---|---|---|
| `notes.py` | Any thread | Pure `hz_to_midi`, `midi_to_hz`, `midi_to_name`, and cents-offset math (`A4 = 440 Hz = MIDI 69`) |
| `worker.py` | `jammate-analysis` | Streaming hop worker (`1 ms` poll) with explicit `start()`/`stop()` and `analyze_offline` driver |
| `pitch.py` | `jammate-analysis` | Band-limited streaming YIN pitch estimator (`35–400 Hz` bass, `60–1400 Hz` guitar) |
| `guitar.py` | `jammate-analysis` | `GuitarChordAnalyzer`: resolves the `0.5 * f0` power-chord subharmonic trap and extracts polyphonic chord roots & qualities (`single`, `power`, `major`, `minor`) |
| `stabilizer.py` | `jammate-analysis` | Confidence gating, cents hysteresis, minimum note duration, and octave-jump suppression |
| `onset.py` | `jammate-analysis` | Band-wise log spectral flux + RMS rise with adaptive `median + k * MAD` thresholding (`~1.3 ms` refinement) |
| `dynamics.py` | `jammate-analysis` | Smoothed `0.0..1.0` playing intensity and `PlayingStateTracker` (`max_sustain_seconds` decay guard) |
| `tempo.py` | `jammate-analysis` | Pure onset-grid alignment (`25 ms` tolerance), single-octave disambiguation around `preferred_bpm`, and lock/unlock hysteresis |
| `key.py` | `jammate-analysis` | Rolling 12-bin pitch-class & tonic-anchor histogram (`KeyEstimator`) with switching hysteresis |

## Invariants

- Nothing in `analysis/` runs on the PortAudio callback thread.
- `AnalysisWorker` is the **sole reader** of `AudioEngine.input_ring` (`RingBuffer` is strictly SPSC).
- Every emitted event carries `frame_index` anchored to the audio stream's sample-frame clock.
- `AnalysisWorker` wakes every `1 ms` (`POLL_SECONDS`) to avoid Apple Silicon core sleep-wake throttling that would delay callback GIL acquisition.
- Keep DSP math in pure functions taking NumPy arrays and explicit sample frames; test deterministically with `tests/signals.py` and `tests/data/*.wav`.
