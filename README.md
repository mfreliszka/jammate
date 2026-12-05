# Frelixon JamMate

**Start playing. Your band joins in.**

[![CI](https://github.com/mfreliszka/jammate/actions/workflows/ci.yml/badge.svg)](https://github.com/mfreliszka/jammate/actions/workflows/ci.yml)
![Platform](https://img.shields.io/badge/platform-macOS%20Apple%20Silicon%20(arm64)-111827)
![Python](https://img.shields.io/badge/python-3.12-3776AB)
![C++20](https://img.shields.io/badge/DSP%20kernels-C%2B%2B20%20ctypes-00599C)
![AI](https://img.shields.io/badge/AI-Magenta%20RT2%20(MLX)%20%2B%20Waveguide%20DSP-7C3AED)
![Tests](https://img.shields.io/badge/tests-624%20deterministic%20%7C%20pyright%200%20errors-10B981)

**JamMate** is a local, offline, real-time AI jam band desktop application for **Electric Guitar** and **Bass Guitar** on macOS Apple Silicon (`arm64`). Plug into a USB audio interface, click **START JAM**, and play an unconfigured riff — no BPM, key, or backing track setup required:

1. **Streaming DSP (`analysis/`)** extracts fundamental pitch, polyphonic guitar power-chord and triad roots, pick onsets, RMS dynamics, locked BPM, beat phase, and tonal center in **`303.6 µs`** per `10 ms` hop (`31x` faster than real time).
2. **Sample-Accurate Virtual Drummer (`drums/`)** locks a bounded-PLL `BeatClock` (`<= 8 ms` per-onset phase nudge) to your groove, enters on the next downbeat with a crash, locks kick hits to syncopated player accents, and mixes 8 polyphonic voices in C++20.
3. **Complementary AI Accompaniment (`ai/`)** generates **Bass** when you play Electric Guitar (or **Rhythm Guitar** when you play Bass) via a hybrid architecture pairing a `BeatClock`-locked **Karplus-Strong plucked-string waveguide + 96-tap speaker cabinet FIR** with **Google Magenta RealTime 2 (`magenta-rt[mlx]`)** streaming on Apple Silicon GPU.
4. **Band Director (`music/director.py`)** fingerprints bars into bounded `SessionMemory` (`A -> B -> A` groove recall), coordinates transition fills, and opens sonic space during high-register solos.

![JamMate Live Session — Real-Time DSP, Beat Lock & Multi-Stem Waveforms](./docs/assets/jammate-live-session.gif)

> **Listen with Stereo Audio (`15s`, `48 kHz`):** [**`docs/assets/jammate-demo.mp4`**](./docs/assets/jammate-demo.mp4) — rendered end-to-end from a clean DI electric guitar recording ([`guitar_riff_e2_g2_a2_120bpm.wav`](./tests/data/guitar_riff_e2_g2_a2_120bpm.wav)) with JamMate's `BeatClock` drum engine and hybrid bass accompaniment.

---

## Quickstart (Zero Hardware or 4.5 GB Model Download Required to Try)

Requires **macOS on Apple Silicon (`M1`–`M4`)** and [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Clone and sync locked Python 3.12 environment (compiles C++20 kernels automatically on first run)
git clone https://github.com/mfreliszka/jammate.git && cd jammate
uv sync

# 2. Launch the desktop app (works immediately via zero-setup Groove Synth if MLX weights aren't installed)
uv run jammate --instrument guitar

# 3. Render an offline full-band jam from a real recorded guitar riff (no guitar or audio interface needed)
uv run python scripts/render_jam.py \
  tests/data/guitar_riff_e2_g2_a2_120bpm.wav out_jam.wav \
  --instrument guitar --style stoner_rock --ai --ai-backend groove

# 4. (Optional) Download Magenta RT2 weights (~1.15 GB) to unlock neural Hybrid & MRT2 modes
uv run mrt models init && uv run mrt models download mrt2_small
uv run jammate --check-models --model-size mrt2_small
```

---

## Product & Studio Workflow

### Electric Guitar + Hybrid MLX Session & Live Developer Diagnostics
Real-time chord/note tracking (`E2 (5)` power chord), meter-aware beat indicators, independent **Band Mixer** (`Drums`, `Bass (AI)`, `Guitar (AI)`), `Follow <-> Improvise` macro control, and a collapsible 15-metric **Developer Diagnostics** panel exposing RMS/peak dBFS, YIN confidence, `SessionMemory`, MLX frame latency, and PortAudio xrun counters:

![JamMate Desktop UI & Developer Diagnostics](./docs/assets/jammate-ui.png)

### Complementary Bassist Mode (`6/8` + 4-Stem DAW Recording) & Zero-Setup Fallback
- **Left — Bassist Mode & Multi-Track Stems:** Selecting `Bass Guitar` automatically switches the AI bus from Bass to **AI Rhythm Guitar**, adapts beat LEDs to `4/4`, `3/4`, or `6/8`, and records **4 sample-aligned WAV stems** (`bass.wav`, `guitar.wav`, `drums.wav`, `master.wav`) for Logic Pro / Ableton Live.
- **Right — Graceful Zero-Setup Fallback & Solo Arrangement:** If neural weights are not yet present in `~/Documents/Magenta`, `"hybrid"` degrades cleanly to the deterministic physical-modeling `Groove Synth` with copy-paste setup instructions while `BandDirector` opens harmonic space on upper-neck solos (`E4`):

![JamMate Bassist 6/8 Stem Recording & Zero-Setup Groove Fallback](./docs/assets/jammate-modes-showcase.png)

---

## System Architecture: Deterministic DSP Meets Generative Audio

Real-time musical jamming has a hard **`2.67 ms`** audio callback deadline (`128` frames @ `48 kHz`) where even a `15 ms` timing slip ruins pocket feel. JamMate strictly separates lock-free signal transport, deterministic DSP observation, immutable musical state, and off-thread audio synthesis:

```mermaid
flowchart LR
    IN["USB Audio Input (48 kHz)"] --> CB["Lock-Free PortAudio Callback (73 us mean)"]
    CB -->|"SPSC input_ring"| DSP["AnalysisWorker (10 ms hop: YIN + Chords + Onset + Tempo + Key)"]
    DSP --> STATE["Immutable MusicalState + Bounded-PLL BeatClock + SessionMemory"]
    STATE --> DIR["BandDirector (Groove / Fill / Solo Space)"]
    DIR --> DRUMS["DrumEngine + DrumSampler (Sample-Frame Ring + C++20 Mixer)"]
    DIR --> ACC["AccompanimentEngine (Groove | Hybrid | Magenta RT2 MLX)"]
    DRUMS --> CB
    ACC -->|"SPSC output_ring"| CB
    CB --> OUT["Headphones + 4-Track Stems (guitar, bass, drums, master.wav)"]
```

![Frame-Aligned 4-Stem Beat Lock & Backend Telemetry](./docs/assets/accompaniment-comparison.svg)

---

## Key Engineering Highlights

### 1. Zero-Allocation `2.67 ms` Real-Time Callback & GIL-Free C++20 Kernels
- Every function reachable from `AudioEngine._callback` -> `BlockProcessor.process` -> `DrumSampler.render_block` operates strictly in place on preallocated `float32` scratch buffers with **zero NumPy/heap allocations, zero locks, zero logging, and zero I/O** — enforced in CI by AST call-graph inspection ([`audit_realtime_safety.py`](./.agents/skills/realtime-audio-audit/scripts/audit_realtime_safety.py)).
- Hot inner loops ([`_jammate_native.cpp`](./src/jammate/native/_jammate_native.cpp) compiled to `_jammate_native.dylib` via `clang++ -std=c++20 -O3`) release the Python GIL during `ctypes.CDLL` calls for YIN cumulative mean normalized difference, biquad filtering, polyphonic drum voice interpolation, and soft-clipping — verified to `< 1e-6` parity against pure-NumPy fallbacks.
- Cross-thread audio transport uses optimistic lock-free SPSC `RingBuffer`s (`audio/ring_buffer.py`) with post-read lap detection so `AnalysisWorker`, `MasterRecorder`/`StemRecorder`, and `Mrt2Accompaniment` never contend with CoreAudio.

### 2. Taming an Un-Clocked `25 Hz` Audio Codec (`HybridAccompanimentEngine`)
Raw `MagentaRT2` (`magenta-rt[mlx]`) is an **un-clocked `25 Hz` (`40 ms/frame`) full-mix SpectroStream RVQ codec language model** with no BPM or beat-phase input tensor. Making accompaniment musically usable required diagnosing and fixing four ML/systems bottlenecks (full postmortem in [`docs/ai-accompaniment-engineering.md`](./docs/ai-accompaniment-engineering.md)):

1. **MusicCoCa Audio-Space Projection:** Calling `embed_style(prompt, use_mapper=True)` (`mapper.tflite`) so style embeddings are projected from text space into joint audio space prior to RVQ quantization.
2. **CFG Pianoroll Masking (`-1` vs. `0`):** Initializing inactive pitches in `PIANOROLL_WITH_ONSETS` to `TOKEN_MASKED (-1)` rather than `TOKEN_OFF (0)` so `notes` classifier-free guidance reinforces target roots/power-dyads without penalizing natural harmonic overtones.
3. **Latency-Compensated Beat Entrainment:** Computing the predicted headphone playback window `[stream_frame + ring_available_frames, + chunk_samples)` and pulsing `TOKEN_ONSET (2)` whenever a `BeatClock` beat boundary crosses that window.
4. **Hybrid Waveguide Layering & Packet-Loss Concealment (PLC):** Pairing a fractional-delay, zero-phase-damped **Karplus-Strong waveguide + 96-tap speaker cabinet FIR** (`0.813` beat lock at `0.013x` RTF) with `Mrt2Accompaniment` MLX stereo texture (`Stream(gpu, 1)` thread-pinned) and a `4.0 ms` raised-cosine PLC crossfader — eliminating `4.7 Hz` zero-gap underrun clicks even under GPU contention.

| Backend (`Stoner Rock`, `119.2 BPM`) | Speed (`ms / 40ms frame`) | RTF | Beat Lock (`r`) | In-Key Ratio | HF Drum Bleed | Underruns / Dropouts |
|---|---|---|---|---|---|---|
| **`groove`** (`SymbolicGrooveEngine`) | **`0.51 ms`** | **`0.013x`** | **`0.813`** | `0.691` | **`-65.1 dB`** | `0 / 0` |
| **`mrt2`** (`Mrt2Accompaniment`, MLX) | `23.71 ms` | `0.593x` | `0.313` | **`0.801`** | `-49.6 dB` | `0 / 0` |
| **`hybrid`** (`HybridAccompanimentEngine`) | `23.14 ms` | `0.578x` | **`0.591`** | **`0.701`** | **`-62.5 dB`** | `0 / 0` |

### 3. Polyphonic Guitar Power-Chord Subharmonic Disambiguation (`analysis/guitar.py`)
A root-fifth guitar power chord (`f0` + `1.5 * f0`, e.g. `E2 = 82.4 Hz` + `B2 = 123.5 Hz`) creates a composite waveform period at **`0.5 * f0` (`41.2 Hz`)**, fooling time-domain YIN into reporting an octave-low phantom bass note. `GuitarChordAnalyzer` inspects spectral peak ratios at `f_yin`, `2 * f_yin`, `3 * f_yin`, and `5 * f_yin` to recover true chord roots and classify `"single"`, `"power"`, `"major"`, and `"minor"` voicings while keeping monophonic 4-string bass (`E1..G2`) accurate.

---

## Performance Benchmarks (Apple M1 Pro, `arm64`, Python 3.12)

Reproduce locally via `uv run python scripts/benchmark_system.py --include-mlx`:

| Subsystem | Metric | Measured | Real-Time Budget |
|---|---|---|---|
| **PortAudio Callback** (`128` frames @ `48 kHz`, 7-ch stem tap active) | Mean / p99 | **`67.3–73.2 µs`** / `183.8 µs` | `2,666.7 µs` (**`2.7%` used**) |
| **8-Voice Polyphonic Drum Mixer** (`128` stereo frames) | C++20 (GIL-free) / NumPy | `21.6 µs` / `16.4 µs` | `< 150 µs` |
| **Streaming DSP Hop** (`AnalysisWorker`: YIN + Chords + Onsets + Tempo + Key) | Mean (`31x` faster than RT) | **`303.6 µs`** | `10,000 µs` (`10 ms` hop) |
| **Groove Accompaniment** (`SymbolicGrooveEngine` Karplus-Strong + Cab FIR) | Per `40 ms` frame (RTF) | **`0.44 ms`** (`0.011x`) | `40.0 ms` (`< 1.0x`) |
| **Neural Accompaniment** (`Mrt2Accompaniment`, `mrt2_small` MLX GPU) | Per `40 ms` frame (RTF) | **`23.7–26.3 ms`** (`0.60x`) | `40.0 ms` (`< 1.0x`) |

---

## AI-Native Engineering Harness (`.agents/`, `GEMINI.md` & MCP)

JamMate is structured with verifiable guardrails for AI coding agents across Google Antigravity, Gemini CLI, Codex, and Cursor (detailed in [`docs/agentic-engineering.md`](./docs/agentic-engineering.md)):

![Headless DSP CLI, Realtime Callback AST Audit & Accompaniment Evaluation](./docs/assets/jammate-cli-telemetry.png)

- **Context-Budgeted Constitution:** Concise root [`GEMINI.md`](./GEMINI.md) (`~6.2 KB`) symlinked to [`AGENTS.md`](./AGENTS.md) (zero duplicate token injection via canonical-path deduplication) paired with module-scoped contracts in `src/jammate/*/AGENTS.md`.
- **Progressive-Disclosure Skills (`.agents/skills/`):** On-demand runbooks backed by executable static/DSP verifiers (`realtime-audio-audit`, `accompaniment-eval`, `mrt2-conditioning-lab`, `pre-review-gate`).
- **Deterministic Lifecycle Hooks (`.agents/hooks.json`):** `PreToolUse` destructive-git/secret guard and `PostToolUse` automatic AST dependency-DAG verification on every `.py` file edit.
- **Local Project MCP Server (`tools/mcp/jammate_mcp.py`):** JSON-RPC 2.0 Stdio Model Context Protocol server exposing `inspect_audio_wav`, `analyze_riff_timeline`, `audit_realtime_callback`, and `evaluate_jam_render`.
- **624 Hardware-Free Deterministic Tests:** Driven by `FakeStream`, `FakeClock`, synthetic plucked-string generators (`tests/signals.py`), real DI guitar WAV fixtures (`tests/data/`), and `QT_QPA_PLATFORM=offscreen` Qt tests — zero `time.sleep` calls and zero physical audio/MIDI hardware required in CI.

---

## Repository Layout & Developer Commands

```text
src/jammate/
├── audio/      # Lock-free SPSC RingBuffer, PortAudio BlockProcessor, Master & 4-Stem WAV recorders
├── analysis/   # Streaming YIN pitch, GuitarChordAnalyzer, spectral-flux onsets, tempo & key tracking
├── music/      # Frozen events, MusicalState, bounded-PLL BeatClock, RiffDetector & BandDirector
├── drums/      # Sample-frame DrumEventRing, accent-locking DrummerController, polyphonic DrumSampler
├── ai/         # SymbolicGrooveEngine (Karplus-Strong), Mrt2Accompaniment (MLX), HybridAccompanimentEngine
├── native/     # Optional GIL-releasing C++20 DSP & voice-mixing kernels (_jammate_native.cpp)
├── midi/       # External MIDI input worker mapped to audio-stream sample frames
└── ui/         # PySide6 dark-studio MainWindow & toggleable 15-row DebugPanel
.agents/        # Skills, PreToolUse/PostToolUse hooks, and local jammate-dev MCP plugin
tools/mcp/      # Stdio Model Context Protocol server for offline WAV, riff & callback inspection
scripts/        # Headless WAV analyzer, offline jam renderer, benchmark suite & .app bundle builder
```

```bash
make check        # Gate: ruff lint/format + pyright + AST architecture/callback audit + 624 pytest tests
make eval         # Objective offline accompaniment scorecard on recorded DI guitar WAV fixture
make audit-rt     # Static AST callback verifier + 2,000-block (128-frame) latency & heap benchmark
make app          # Build & ad-hoc codesign standalone Apple Silicon dist/JamMate.app bundle
```

---

## Engineering Documentation

- **[System Architecture & DSP Pipeline](./docs/architecture.md)** — Layered import DAG, lock-free SPSC rings, power-chord disambiguation, and `BeatClock` PLL math.
- **[AI Accompaniment Engineering Case Study](./docs/ai-accompaniment-engineering.md)** — Root-cause postmortem of `25 Hz` RVQ codec drift/underruns and the hybrid waveguide + MLX architecture.
- **[AI-Native Engineering Setup (`.agents/`)](./docs/agentic-engineering.md)** — Context budgeting, executable skills, lifecycle hooks, local MCP server, and deterministic testing.
- **[Usage, Multi-Track Stems & macOS Packaging](./docs/macos-packaging-and-usage.md)** — Multi-channel USB interfaces, 4-stem DAW exports, and standalone `JamMate.app` build guide.

## License

MIT License — Copyright (c) 2026 Michał Freliszka. See [`LICENSE`](./LICENSE).
