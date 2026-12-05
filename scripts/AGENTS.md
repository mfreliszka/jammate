# scripts/ — Offline Evaluation, Capture & Packaging CLI Tools

Standalone developer and CI scripts driving `jammate.*` libraries outside the live GUI. The runtime
package (`src/jammate/`) never imports from `scripts/`.

| Script | Purpose |
|---|---|
| `capture_input.py` | Record raw mono `48 kHz` instrument audio through `RingBuffer` to WAV for `tests/data/` fixtures |
| `analyze_wav.py` | Stream a WAV file through `AnalysisWorker` in block-sized chunks and print the event timeline (`--hops`, `--tempo`, `--key`) |
| `make_placeholder_kit.py` | Synthesize license-clean acoustic-style placeholder drum kit WAVs into `assets/drums/` |
| `render_jam.py` | Offline end-to-end jam renderer: streams an input WAV through analysis, BeatClock, drummer, and optional accompaniment into a mixed WAV |
| `benchmark_system.py` | Reproducible Apple Silicon benchmark suite (`128`-frame callback latency, C++20 vs NumPy DSP speedup, `AnalysisWorker` hop time, and accompaniment RTF) |
| `generate_showcase_assets.py` | Headless generator for `docs/assets/` UI screenshots (`jammate-ui.png`, `jammate-modes-showcase.png`, `jammate-cli-telemetry.png`), `accompaniment-comparison.svg`, `jammate-live-session.gif`, and `jammate-demo.mp4` |
| `build_macos_app.py` | Validate packaging assets (`--check`), generate `JamMate.icns`, assemble & sign standalone `dist/Frelixon JamMate.app`, and build `--package-release` update archives |
| `build_macos_installer.py` | Assemble `dist/Frelixon-JamMate-Full-Installer.pkg` for USB pendrive sharing (installs `/Applications/Frelixon JamMate.app` and seeds `mrt2_base` into `~/Documents/Magenta/magenta-rt-v2`) |
| `bump_version.py` | Synchronize package version across `pyproject.toml`, `src/jammate/__init__.py`, and `packaging/Info.plist` prior to tagging a GitHub Release |

## Invariants

- Execute via `uv run python scripts/<name>.py ...`; every script exposes `--help`.
- Keep scripts thin: delegate DSP, scheduling, and rendering logic to `src/jammate/`.
- Never overwrite curated fixtures in `tests/data/` unless explicitly requested.
