# ui/ — PySide6 / Qt Widgets Desktop Interface

Provides the musician-facing `MainWindow` and the toggleable right-side developer `DebugPanel`.

| Module | Thread | Responsibility |
|---|---|---|
| `main_window.py` | Qt GUI main thread | Device & dynamic input-channel selectors, Instrument (`Guitar` / `Bass`), Style, Groove, Band Mixer (`Drums`, `Bass (AI)`, `Guitar (AI)`), `Follow↔Improvise`, Tap Tempo, Master/Stem recording, and `UserPreferences` persistence |
| `debug_panel.py` | Qt GUI main thread | Live real-time telemetry (`DebugDiagnostics`: dBFS, pitch/chord confidence, BPM lock, BeatClock bar/beat/phase, key, riff/director state, AI `ms/frame` & buffer lead, xruns) |

## Invariants

- All Qt widget creation and mutations occur **exclusively** on the Qt GUI main thread.
- No worker or audio module outside `ui/` may import `PySide6`.
- A `33 ms` (~30 Hz) `QTimer` polls `JamSession.state` (frozen `MusicalState` snapshots) and non-blocking diagnostics.
- User controls mutate `JamSession` solely through thread-safe setters and atomic mixer fields (`drums_muted`, `drums_gain`, `ai_muted`, `ai_gain`).
- `closeEvent` executes deterministic shutdown: stops the UI poll timer, stops `JamSession` in reverse startup order, joins background warmup threads, saves `settings.json`, and shuts down the MLX executor.
