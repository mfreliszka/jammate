# System Architecture & Real-Time Audio Pipeline

JamMate is designed around a strict separation of concerns: **deterministic sub-millisecond DSP and sample-frame scheduling** own timing-critical tasks, while **generative neural codecs and stochastic physical-modeling engines** own musical accompaniment off the real-time audio thread.

---

## 1. Layered Dependency DAG

All internal imports follow a directed acyclic graph enforced in CI by [`.agents/skills/pre-review-gate/scripts/check_architecture.py`](../.agents/skills/pre-review-gate/scripts/check_architecture.py) and [`tests/test_architecture.py`](../tests/test_architecture.py):

```mermaid
flowchart LR
    subgraph Transport["1. Audio Transport (audio/)"]
        PA["PortAudio Duplex Stream (48 kHz, 128f / 2.67 ms)"]
        BP["BlockProcessor (Zero-Alloc Callback)"]
        IR["input_ring (SPSC float32)"]
        SR["stem_record_ring (7-ch SPSC float32)"]
    end

    subgraph Observation["2. Streaming DSP (analysis/, midi/)"]
        AW["AnalysisWorker (10 ms hop: YIN + Chords + Onset + Tempo + Key)"]
    end

    subgraph Domain["3. Musical Domain (music/)"]
        MS["MusicalStateManager (Immutable Snapshots)"]
        BC["BeatClock (Bounded PLL <= 8 ms)"]
        RD["RiffDetector & SessionMemory (16-step Fingerprints)"]
        BD["BandDirector (Section & Role Directives)"]
    end

    subgraph Rendering["4. Band Engines (drums/, ai/, native/)"]
        DE["DrumEngine (100 ms Lookahead + SplitMix64)"]
        DS["DrumSampler + C++20 Voice Mixer"]
        AI["AccompanimentEngine (Groove | Hybrid | Magenta RT2 MLX)"]
    end

    subgraph Desktop["5. Desktop UI (ui/)"]
        QT["PySide6 MainWindow & DebugPanel (30 Hz Poll)"]
    end

    PA --> BP --> IR --> AW
    AW --> MS & BC & RD
    MS & RD --> BD
    BC & BD --> DE --> DS --> BP
    MS & BC & BD --> AI -->|"output_ring (2-ch SPSC)"| BP
    BP --> SR
    MS -.->|"Lock-Free Read"| QT
```

### Enforced Module Boundaries
- **`jammate.audio`** knows nothing about notes, beats, drums, AI models, or Qt. It interacts with upstream synthesis solely through preallocated `RingBuffer` instances and the structural `BlockRenderSource` Protocol.
- **`jammate.music`** contains pure frozen dataclasses (`PitchEvent`, `OnsetEvent`, `MusicalState`, `BandDirective`) and deterministic state machines (`BeatClock`, `RiffDetector`, `BandDirector`). It never imports `sounddevice`, `magenta_rt`, or `PySide6`.
- **`jammate.ai`** isolates `magenta_rt` strictly inside `src/jammate/ai/mrt.py`; all callers depend only on the runtime-checkable `AccompanimentEngine` Protocol.
- **`jammate.ui`** is the sole consumer of `PySide6`.

---

## 2. Concurrency, Lock-Free Rings & Thread Lifecycle

`JamSession` (`src/jammate/session.py`) owns deterministic startup and shutdown across all threads:

1. **Startup:** Preload 48 kHz drum samples & warm up accompaniment engines -> start worker threads (`jammate-analysis`, `jammate-midi`, `jammate-drums`, `jammate-ai`/`jammate-hybrid`, optional `jammate-recorder`) -> open the PortAudio stream **last** so workers are ready before block `0` arrives.
2. **Shutdown:** Stop `jammate-midi` -> `NoteTracker.all_notes_off()` -> stop accompaniment worker -> stop `jammate-drums` -> stop `jammate-analysis` -> close PortAudio stream -> drain and flush `MasterRecorder` / `StemRecorder`. Every thread uses `daemon=False` and explicit `join()`.

### Lock-Free Cross-Thread Communication
- **Optimistic SPSC `RingBuffer` (`audio/ring_buffer.py`):** Because NumPy releases the Python GIL during contiguous memory copies, `RingBuffer.write` announces `_write_end = position + frame_count` *before* writing into circular storage, and `RingBuffer.read` re-verifies `_write_end - capacity` *after* copying. If the producer lapped a slow consumer mid-copy, the overwritten prefix is discarded and counted in `overrun_count` without locks or blocking.
- **Immutable `MusicalState` Snapshots (`music/state.py`):** `AnalysisWorker` is the single writer of `MusicalStateManager`. Every musical update constructs a new `@dataclass(frozen=True)` snapshot and swaps a single reference; `DrumEngine`, `AccompanimentEngine`, and the 30 Hz Qt `QTimer` read `session.state` with zero contention.
- **MLX GPU Stream Affinity (`ai/mrt.py`):** Apple Silicon MLX assigns thread-local Metal GPU stream IDs (`Stream(gpu, 1)`, `Stream(gpu, 3)`, ...) monotonically to threads touching MLX, while compiled `.mlxfn` graphs (`mrt2_small.mlxfn`, `mrt2_base.mlxfn`) hardcode `Stream(gpu, 1)`. `_ThreadBoundMrtSystem` pins all model loads, `embed_style`, and `generate` calls onto a single persistent `ThreadPoolExecutor(max_workers=1, thread_name_prefix="jammate-mlx")` across session restarts.

---

## 3. Streaming Guitar & Bass DSP Highlights

### Resolving the Guitar Power-Chord Subharmonic Trap (`analysis/guitar.py`)
When an electric guitarist plays a root-fifth power chord (e.g., `E5` = `E2` at `82.41 Hz` + `B2` at `123.6 Hz`), the composite waveform repeats at the greatest common divisor of the two frequencies:

$$f_{\text{composite}} = \gcd(f_0, \tfrac{3}{2} f_0) = \tfrac{1}{2} f_0 = 41.20\text{ Hz (E1)}$$

Standard autocorrelation / YIN pitch detectors either report a false note an octave below the guitar's lowest string or drop periodicity confidence on full triad chords. `GuitarChordAnalyzer` inspects local parabolic spectral peaks at $f_{\text{yin}}$, $2 f_{\text{yin}}$, $3 f_{\text{yin}}$, and $5 f_{\text{yin}}$ over an `85 ms` sine-tapered window to:
1. Disambiguate genuine bass fundamentals (`E1..D2` when strong fundamental peak energy is present) from guitar power-chord subharmonics (`< 78 Hz`);
2. Classify chord qualities (`"single"`, `"power"`, `"major"`, `"minor"`) and pass full chord tone sets (`chord_notes`) downstream to `KeyEstimator` and `NoteTracker`.

### Drift-Free Sample-Frame `BeatClock` (`music/beat_clock.py`)
Musical events are never scheduled with `time.monotonic()`. Every beat boundary is computed directly from the audio stream's monotonic sample-frame counter:

$$\text{frame}(k) = \operatorname{round}\!\left(\text{anchor\_frame} + k \cdot \frac{60 \cdot f_s}{\text{BPM}}\right)$$

Incoming player `OnsetEvent`s apply a bounded phase-locked loop (PLL) nudge (`<= 8 ms` per onset, `< 10 ms` hop size) to `anchor_frame`, keeping the virtual drummer locked to natural human tempo breathing without ever jumping backwards or accumulating floating-point drift over multi-minute jams.
