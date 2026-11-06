# music/ — Musical Domain Model, BeatClock & Band Director

Defines the shared musical domain types used across JamMate: immutable observation events,
`MusicalState` snapshots, `BeatClock`, style presets, bar-quantized riff memory, manual studio
overrides, and `BandDirector`. Processes zero raw audio.

| Module | Thread | Responsibility |
|---|---|---|
| `events.py` | Any thread | Frozen observation dataclasses (`PitchEvent`, `OnsetEvent`, `TempoUpdate`, `IntensityUpdate`, `PlayingStateUpdate`, `KeyUpdate`, `SilenceEvent`) & frame/second conversions |
| `state.py` | Written by `jammate-analysis`; read by any | Frozen `MusicalState` snapshot and single-writer `MusicalStateManager` publishing via atomic reference swap |
| `beat_clock.py` | Updated on `jammate-analysis`; snapshots on any | Sample-frame-anchored `BeatClock` with bounded PLL phase correction (`<= 8 ms`/onset) and drift-free beat math |
| `styles.py` | Any thread | `StylePreset` (`rock`, `stoner_rock`, `shoegaze`, `blues`, `funk`, `metal`), `map_follow_improvise`, and `AiEntryController` |
| `riff.py` | `jammate-analysis` | 16/12-step bar fingerprinting (`BarFingerprint`), `RiffDetector`, and bounded `SessionMemory` (`A -> B -> A` groove recall) |
| `director.py` | `jammate-analysis` | `BandDirector` evaluating `MusicalState` + `SessionMemory` into `BandDirective` (transitions, fills, solo `open_space`, harmonic anchor) |
| `overrides.py` | Main / worker threads | `TapTempoTracker`, `ManualOverrides`, and multi-meter helpers (`4/4`, `3/4`, `6/8`) |

## Invariants

- Every event and snapshot is `@dataclass(frozen=True)`. Consumers never mutate musical state.
- `events.py` has zero internal `jammate.*` imports to prevent circular dependencies with `analysis/notes.py`.
- Every event carries `frame_index` (the master sample-frame clock) and `timestamp_seconds` derived via `frames_to_seconds`.
- `MusicalStateManager` enforces single-writer ownership and publishes snapshots lock-free so readers never block or contend.
- `BeatClock` computes beat positions via `round(anchor_frame + k * frames_per_beat)` to guarantee zero cumulative floating-point drift over multi-minute sessions.
