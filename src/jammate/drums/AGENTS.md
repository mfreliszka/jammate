# drums/ — Deterministic Virtual Drummer & Sample Voice Pool

Renders sample-accurate drum accompaniment driven by `BeatClock` and `MusicalState`. Drums are
always symbolic sample-frame events rendered by `DrumSampler`, never generated neural audio.

| Module | Thread | Responsibility |
|---|---|---|
| `sampler.py` | Init on main; `push` on `jammate-drums`; `render_block` on callback | Preloaded `48 kHz` `float32` kit samples, lock-free SPSC `DrumEventRing`, and preallocated polyphonic voice mixer |
| `patterns.py` | Any thread | 16-step (`4/4`) and 12-step (`3/4`, `6/8`) pattern grids across 6 styles, 3 intensity tiers, swing math, and fills |
| `adaptive.py` | `jammate-analysis` / `jammate-drums` | `AccentTracker` (rolling 4-bar player onset grid) and `adapt_pattern_to_accents` kick/hi-hat locking with refractory step gap |
| `humanize.py` | `jammate-drums` | Seeded 64-bit SplitMix64 microtiming (`0 ms` on beat-1 downbeats), metric velocity hierarchy, and ghost-snare synthesis |
| `engine.py` | `jammate-drums` | `DrummerController` state machine (`LISTENING -> WAITING_FOR_BAR -> PLAYING -> HOLDING -> STOPPED`) and look-ahead `DrumStepScheduler` |

## Invariants

- All kit WAV files are loaded and resampled (`scipy.signal.resample_poly`) during initialization before the PortAudio stream opens.
- `DrumEventRing` is strictly SPSC; `DrumStepScheduler` sorts intra-step humanized hits chronologically by `frame_index` before pushing.
- `DrumSampler.render_block` executes inside the PortAudio callback and must remain non-blocking and allocation-free (preallocated voice slots + C++20 `mix_drum_voices_f32` or in-place NumPy fallback).
- `DrumSampler.render_block` runs on every callback block even when `drums_muted` is `True` so scheduled events drain cleanly without overflowing `DrumEventRing`.
