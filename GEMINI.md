# GEMINI.md — JamMate Engineering Constitution

Authoritative architecture, real-time audio safety rules, and development workflows for AI agents
(`GEMINI.md` / `AGENTS.md`) working in the **JamMate** repository.

## 1. Product & Engineering Scope

**JamMate** is a **local, offline, real-time AI jam band desktop application for macOS on Apple Silicon (`arm64`)**.
A guitarist or bassist connects via a USB audio interface, presses **Start Jam**, and plays an unconfigured riff. JamMate:
1. Extracts pitch, guitar power-chord/triad roots, attack onsets, RMS dynamics, tempo, beat phase, and key using streaming deterministic DSP (`analysis/`).
2. Publishes lock-free, immutable `MusicalState` snapshots (`music/state.py`).
3. Schedules sample-accurate, accent-locked, deterministically humanized drums (`drums/`).
4. Coordinates section transitions, groove recall (`SessionMemory`), and solo space via `BandDirector` (`music/director.py`).
5. Generates complementary bass (for guitarists) or rhythm guitar (for bassists) accompaniment via pluggable backends (`SymbolicGrooveEngine`, `Mrt2Accompaniment` on Apple Silicon MLX, or `HybridAccompanimentEngine`).

**Strict Non-Goals:** Do not introduce web backends (FastAPI/Django), databases, Docker, cloud inference, Electron/webviews, or DAW timeline editing.

---

## 2. Layered Architecture & Dependency DAG

Keep signal transport, observation, state, musical decision-making, and audio rendering strictly separated:

```text
RAW AUDIO ──► MUSICAL OBSERVATIONS ──► IMMUTABLE MUSICAL STATE ──► BAND DECISIONS ──► AUDIO RENDERING
(audio/)      (analysis/, midi/)       (music/state.py)            (director, drums)   (sampler, ai, mixer)
```

Enforced import boundaries (verified by `.agents/skills/pre-review-gate`):
- `jammate.audio`: PortAudio streams, SPSC ring buffers, dBFS math, WAV/stem recorders. **Never** imports `analysis`, `music`, `drums`, `ai`, or `ui`.
- `jammate.music`: Frozen events, `MusicalState`, `BeatClock`, `RiffDetector`, `BandDirector`, `StylePreset`. **Never** imports `sounddevice`, `magenta_rt`, or `PySide6`.
- `jammate.ai`: `AccompanimentEngine` Protocol, `NoteTracker`, `GuardedAccompaniment`, `SymbolicGrooveEngine`, `Mrt2Accompaniment`. **Only `jammate/ai/mrt.py` may import `magenta_rt`.**
- `jammate.ui`: PySide6 / Qt Widgets (`MainWindow`, `DebugPanel`). **No module outside `jammate/ui/` may import `PySide6`.**
- `jammate.native`: Optional C++20 `ctypes` DSP/mixer kernels (`_jammate_native.cpp`) releasing the GIL, with exact pure-NumPy fallbacks (`< 1e-6` parity).

---

## 3. Thread Model & Lifecycle Ownership

`JamSession` (`src/jammate/session.py`) is the single owner of component lifecycles:
- **Startup order:** Preload drum samples & warm up AI models -> start workers (`analysis`, `midi`, `drums`, `ai`, optional `recorder`) -> open PortAudio stream last.
- **Shutdown order:** Stop `midi` -> `all_notes_off()` -> stop `ai` -> stop `drums` -> stop `analysis` -> close PortAudio stream -> drain & flush `recorder`. All threads use explicit `join()` (**never** rely on daemon threads for cleanup).

| Thread | Responsibility | Cross-Thread Contract |
|---|---|---|
| **PortAudio Callback** | Copy input to `input_ring`; mix monitor, `DrumSampler`, and `ai_ring`; write `record_ring` / `stem_record_ring`; update counters. | SPSC rings & atomic scalar fields only. |
| **`jammate-analysis`** | 1 ms poll; YIN + `GuitarChordAnalyzer`, onsets, dynamics, tempo, key, `BeatClock`, `RiffDetector`, `BandDirector`; sole writer of `MusicalStateManager`. | Reads `input_ring`; publishes frozen `MusicalState` via atomic reference swap. |
| **`jammate-drums`** | Look-ahead step scheduler (`100 ms` window); adaptive kick locking & SplitMix64 humanization. | Reads `MusicalState` & `BeatClockSnapshot`; pushes sample-frame hits to `DrumEventRing`. |
| **`jammate-ai` / `jammate-mlx`** | Chunked accompaniment synthesis / MLX `Stream(gpu, 1)` neural inference (`48 kHz` stereo `float32`). | Writes `output_ring` (`RingBuffer(channels=2)`); wrapped by `GuardedAccompaniment`. |
| **`jammate-recorder`** | Streams stereo master or 4 sample-aligned stems (`guitar.wav`, `bass.wav`, `drums.wav`, `master.wav`) to disk. | Drains `record_ring` / `stem_record_ring` off-thread. |
| **Qt Main Thread** | ~30 Hz `QTimer` polling `session.state` & non-blocking stats; dispatches user control updates. | Never blocks the callback; zero Qt calls from workers. |

---

## 4. Real-Time Audio Callback Rules (Hard Invariants)

At `48 kHz` and `128` frames, the callback budget is **`2.67 ms`** (target execution `< 150 µs`).
Everything reachable from `AudioEngine._callback` -> `BlockProcessor.process` -> `DrumSampler.render_block` **must be bounded, non-blocking, and zero-allocation**:

- **FORBIDDEN in callback path:** Heap/NumPy allocations (`np.zeros`, `np.array`, `np.concatenate`, slicing copies), `threading.Lock` / `Condition` / `Queue`, `logging` / `print`, file/disk/network I/O, `PySide6`, MIDI calls, FFTs/`scipy.signal`, Python per-sample loops, and raising exceptions.
- **REQUIRED in callback path:** Preallocate all scratch arrays in `__init__`; zero-fill `outdata` first; write in place (`np.copyto`, `np.multiply(..., out=...)`, `np.add(..., out=...)` or C++20 `mix_drum_voices_f32`); drop oldest frames and increment counters on ring overrun/underrun.

---

## 5. Timing, Units & Domain Conventions

- **Master clock:** Audio stream sample-frame index (`SampleFrame`). Never use `time.monotonic()` for musical scheduling; use wall-clock time only for recording filenames.
- **Smooth `BeatClock`:** Bounded PLL-like phase correction per onset (`<= 8 ms`); never hard-reset beat phase on minor BPM jitter.
- **Explicit units in identifiers:** Always suffix physical/musical units: `sample_rate_hz`, `frequency_hz`, `frame_index`, `duration_frames`, `window_seconds`, `rms_dbfs`, `gain_db`, `bpm`.
- **Sounding pitch (`A4 = 440 Hz = MIDI 69`):** Guitar open strings = `E2 A2 D3 G3 B3 E4` (`MIDI 40..64`, `60–1400 Hz`); 4-string bass open strings = `E1 A1 D2 G2` (`MIDI 28..43`, `35–400 Hz`). Centralize all conversions in `src/jammate/analysis/notes.py`.
- **Architectural honesty in `ai/`:** Never disguise procedural synthesis as neural model output. `Mrt2Accompaniment` runs genuine Magenta RT2 MLX inference; `SymbolicGrooveEngine` runs deterministic/stochastic BeatClock-locked physical-modeling synthesis; `HybridAccompanimentEngine` explicitly layers both.

---

## 6. Commands & Verification Gate

Always use `uv` (never `pip` or `poetry`). Run the full quality gate before completing any code change:

```bash
uv sync                                        # Install / sync locked dependencies
make check                                     # Gate: ruff lint + format check + pyright + pytest
uv run pytest                                  # Hardware-free deterministic test suite (FakeStream/FakeClock)
uv run ruff check . && uv run ruff format --check .

# Developer & offline evaluation tools (no live audio hardware required)
uv run python scripts/analyze_wav.py tests/data/guitar_riff_e2_g2_a2_120bpm.wav --instrument guitar
uv run python scripts/render_jam.py tests/data/guitar_riff_e2_g2_a2_120bpm.wav out.wav --instrument guitar
uv run jammate --headless --input usb --output usb --instrument guitar
```

**Testing rules:** Never call `time.sleep` in tests (use explicit sample frames or `tests.fakes.FakeClock`). Never require physical audio/MIDI hardware in `pytest` (`QT_QPA_PLATFORM=offscreen` for UI tests).

---

## 7. Progressive-Disclosure Skills & Documentation

Keep root context lean. Load specialized workflows from `.agents/skills/` only when relevant:
- **`.agents/skills/realtime-audio-audit`**: Static AST callback safety check & 128-frame latency micro-benchmark.
- **`.agents/skills/accompaniment-eval`**: Objective offline audio evaluation (beat lock, key harmony, spectral bleed, underrun clicks, RTF).
- **`.agents/skills/mrt2-conditioning-lab`**: Magenta RT2 MLX conditioning (`mapper.tflite`, RVQ pianoroll tokens, CFG scales, `Stream(gpu, 1)` thread affinity).
- **`.agents/skills/pre-review-gate`**: Pre-review architectural DAG check, naming audit, typing, and test verification.

Module-level invariants live in `src/jammate/*/AGENTS.md` and `scripts/AGENTS.md`. System design,
AI accompaniment engineering, agentic setup, and `.app` packaging docs live in `docs/`.
