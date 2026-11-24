# Engineering Case Study: Real-Time Generative Audio Accompaniment

A core engineering goal of JamMate is turning an unconfigured live guitar or bass riff into a responsive rhythm section: **when the musician plays Electric Guitar, JamMate plays Drums + Bass; when the musician plays Bass, JamMate plays Drums + Rhythm Guitar.**

During development with **Google Magenta RealTime 2 (`magenta-rt[mlx]`)** — an autoregressive `25 Hz` (`40 ms/frame`) stereo audio codec language model built on **SpectroStream RVQ** and **MusicCoCa** — naive model integration produced unusable accompaniment: rhythmically un-locked textures, synthetic noise, phantom percussion, and harsh chopping artifacts.

This document details the **four root causes** uncovered through instrumentation and offline signal analysis, and the hybrid architecture built to solve them.

---

## 1. Root-Cause Analysis of Raw Audio Codec Failure Modes

### Failure Mode 1: Unprojected MusicCoCa Style Embeddings (`use_mapper=False`)
- **Symptom:** Metallic synth noise and non-instrumental sound effects regardless of text prompt.
- **Root Cause:** `MusicCoCa` encodes text prompts in text-embedding space and requires projection through `mapper.tflite` (`embed_style(prompt, use_mapper=True)`) into joint audio-embedding space *before* residual vector quantization (`pretrained_vector_quantizer.tflite`). Calling `embed_style(prompt)` with the default `use_mapper=False` quantized unmapped text vectors into corrupted RVQ style tokens.

### Failure Mode 2: Classifier-Free Guidance Negative-Token Collapse (`0` vs. `-1`)
- **Symptom:** High `notes` CFG (`4.0`) suppressed pitched basslines and forced unpitched fret/percussion noise.
- **Root Cause:** In `PIANOROLL_WITH_ONSETS` (`128` MIDI pitch slots), token `0` (`TOKEN_OFF`) means *"this pitch is explicitly forbidden"*, whereas `-1` (`TOKEN_MASKED`) means *"unconstrained"*. Initializing the 127 inactive slots to `0` caused classifier-free guidance to penalize harmonic overtones and natural bass/guitar voicings across the spectrum.
- **Fix:** Initialize all 128 slots to `TOKEN_MASKED (-1)`, voice target notes into the backing instrument's physical register (`MIDI 28..39` `E1..D#2` for AI Bass; `MIDI 40..59` `E2..B3` power dyads for AI Rhythm Guitar), set `DRUM_PIANOROLL = [0]` with `drums_cfg = 5.0`, and isolate role frequencies via a state-preserving 4th-order Butterworth cabinet filter (`AccompanimentToneFilter`).

### Failure Mode 3: Un-Clocked 25 Hz Codec Phase Drift (`r = 0.313` Beat Alignment)
- **Symptom:** Even with clean tone and in-key pitch conditioning (`in_key_ratio = 0.801`), raw `MagentaRT2` drifted out of pocket against JamMate's sample-accurate `DrumSampler`.
- **Root Cause:** `MagentaRT2` has **no BPM, beat-phase, or bar-boundary input tensor** — its decoder free-runs at `25 Hz` (`1,920` samples/frame) guided only by its internal latent audio history. When `NoteTracker` emitted `TOKEN_ONSET (2)` once on note change and static `TOKEN_HELD (1)` thereafter, the model received zero tempo entrainment cues.
- **Fix (`BeatEntrainedConditioner`):** `Mrt2Accompaniment` computes the **predicted headphone playback window** `[stream_frame + ring_available_frames, + chunk_samples)` and pulses `TOKEN_ONSET (2)` whenever a `BeatClock` beat boundary crosses that latency-compensated window.

### Failure Mode 4: Real-Time Factor (`RTF > 1.0`) Chopper Underruns on `mrt2_base`
- **Symptom:** Selecting `mrt2_base` (`3.36 GB`) produced a `4.7 Hz` buzz/chopping artifact in recorded stems.
- **Root Cause:** Waveform inspection revealed `160 ms` (`7,680` samples) of generated audio followed by `50.7 ms` (`2,432` samples) of exact digital `0.0`s — because `mrt2_base` required `~52.5 ms/frame` (`1.31x` RTF > `40.0 ms` budget) on mid-tier GPUs, starving `output_ring` every chunk.

---

## 2. Production Solution: Honest Pluggable & Hybrid Accompaniment

Rather than disguising procedural synthesis as neural inference or forcing an un-clocked full-mix codec to carry sub-millisecond bass-kick lock alone, JamMate exposes three explicit, architecturally honest backends behind `AccompanimentEngine`:

1. **`SymbolicGrooveEngine` (`backend="groove"`, Zero Setup):**
   - Locks directly to `BeatClockSnapshot` sample frames (`< 1 ms` alignment with `DrumSampler`, zero drift).
   - Synthesizes warm fingerstyle Electric Bass and picked Rhythm Guitar via a **fractional-delay, zero-phase-damped Karplus-Strong plucked-string waveguide** (`period + frac_delay == sr / f0`) paired with a magnetic-pickup fundamental body oscillator and a **96-tap speaker cabinet FIR impulse response** (`4x10` Bass Cab / `2x12` Guitar Cab).
   - Tracks live chord/riff roots on beat boundaries, locks syncopated hits to `AccentTracker.accent_profile`, honors `BandDirector` (`tight_root` on transitions, `open_space` during high-register solos), and maps `Follow <-> Improvise` (`0.0..1.0`) via seeded SplitMix64 rules.
2. **`Mrt2Accompaniment` (`backend="mrt2"`, Pure Apple Silicon MLX Codec):**
   - Runs genuine in-process `MagentaRT2System` inference on `Stream(gpu, 1)` with `use_mapper=True`, `-1` masked pianoroll tokens, `BeatClock` lead-compensated `TOKEN_ONSET` pulsing, and automatic RTF telemetry warnings (`> 38 ms/frame`).
3. **`HybridAccompanimentEngine` (`backend="hybrid"`, Default):**
   - Pairs the phase-locked `SymbolicGrooveEngine` low-end foundation (`0.84` weight) with an asynchronous `Mrt2Accompaniment` stereo harmonic/amp-ambience layer (`0.16..0.40` weight scaled by `Follow <-> Improvise` and style).
   - **Packet-Loss Concealment (PLC):** If the neural ring ever lags behind real time, a `4.0 ms` (`192`-sample) raised-cosine crossfader smoothly decays the neural tail and ramps the physical-modeling groove with **zero clicks and zero dropout gaps**.
   - **Out-of-the-Box Graceful Fallback:** On machines without the `1.15–3.36 GB` Magenta RT2 weights installed, `"hybrid"` automatically degrades to `SymbolicGrooveEngine` and surfaces the exact `uv run mrt models download` command in the UI and CLI.

---

## 3. Quantitative Evaluation Results (`eval_accompaniment.py`)

Measured deterministically on Apple M1 Pro (`arm64`) using [`.agents/skills/accompaniment-eval/scripts/eval_accompaniment.py`](../.agents/skills/accompaniment-eval/scripts/eval_accompaniment.py) on the recorded electric guitar fixture `tests/data/guitar_riff_e2_g2_a2_120bpm.wav` (`Stoner Rock`, `119.2 BPM`, `E minor`):

| Accompaniment Engine | Render Speed (`ms / 40ms frame`) | Real-Time Factor (`RTF`) | Beat Alignment (`r`) | Harmonic In-Key Ratio | HF Drum Bleed (`> 1.5 kHz`) | Underruns / Zero-Gap Dropouts |
|---|---|---|---|---|---|---|
| *Legacy Prototype (Pre-Fix)* | `0.79 ms` | `0.020x` | `0.185` | `0.652` | `-59.3 dB` | `0 / 0` *(100% bypassed MLX)* |
| **`mrt2` (`Mrt2Accompaniment`, MLX)** | `23.71 ms` | `0.593x` | `0.313` | **`0.801`** | `-49.6 dB` | **`0 / 0`** |
| **`groove` (`SymbolicGrooveEngine`)** | **`0.51 ms`** | **`0.013x`** | **`0.813`** | `0.691` | **`-65.1 dB`** | **`0 / 0`** |
| **`hybrid` (`HybridAccompanimentEngine`)** | `23.14 ms` | `0.578x` | **`0.591`** | **`0.701`** | **`-62.5 dB`** | **`0 / 0`** |

![Multi-Stem Beat Alignment](./assets/accompaniment-comparison.svg)
