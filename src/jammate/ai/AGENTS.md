# ai/ — Generative & Symbolic Accompaniment Engines

Isolates all accompaniment synthesis and neural model inference behind the `AccompanimentEngine`
Protocol, managing the note-conditioning lifecycle (`NoteTracker`) and fault-isolation boundary
(`GuardedAccompaniment`).

| Module | Thread | Responsibility |
|---|---|---|
| `base.py` | Analysis worker & shutdown | `AccompanimentEngine` Protocol, `NoteTracker` (zero hanging notes, `-1` masked 128-bin pianoroll), and `GuardedAccompaniment` fault boundary |
| `null.py` | Any thread | No-op `NullAccompaniment` fallback when accompaniment is disabled or model assets are unavailable |
| `groove_synth.py` | `jammate-ai` worker | BeatClock-locked physical-modeling / harmonic Electric Bass (for guitarists) & Rhythm Guitar (for bassists) groove engine |
| `mrt.py` | Startup warmup + `jammate-ai` / `jammate-mlx` | In-process Magenta RealTime 2 (`mrt2_small` / `mrt2_base`, MLX `Stream(gpu, 1)`) neural codec streaming & `AccompanimentToneFilter` |
| `native_bridge.py` | `jammate-native-ai-bridge` | Lock-free `SharedMemoryAudioRing` (`multiprocessing.shared_memory`) + out-of-process accompaniment bridge |
| `model_manager.py` | Main / `jammate-model-setup` | `MAGENTA_HOME` asset inspection (`models/<size>/<size>.mlxfn`, `resources/`) and non-blocking setup verification |

## Invariants

- **Strict import isolation:** No module outside `ai/mrt.py` may import `magenta_rt`.
- **Architectural honesty:** `Mrt2Accompaniment` performs genuine Magenta RT2 MLX neural generation; deterministic/stochastic physical-modeling synthesis lives in `SymbolicGrooveEngine` (`groove_synth.py`), never disguised inside `Mrt2Accompaniment`.
- **Callback isolation:** The PortAudio callback **never** calls into `AccompanimentEngine` or `NoteTracker`; it only reads pre-rendered `48 kHz` stereo `float32` samples from `output_ring` (`RingBuffer(channels=2)`).
- **Zero hanging notes:** `NoteTracker` guarantees `note_off` precedes every pitch change, `SilenceEvent` releases active notes, and `all_notes_off()` clears state on session stop or shutdown.
- **Graceful degradation:** Any exception inside an adapter or generation thread trips `GuardedAccompaniment` (`AccompanimentStatus.FAILED`), detaches `output_ring`, and keeps live instrument monitoring and drums running uninterrupted.
