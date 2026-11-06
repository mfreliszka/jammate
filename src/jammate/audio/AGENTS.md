# audio/ — Real-Time Audio Transport, Ring Buffers & Recording

Owns everything touching PortAudio / CoreAudio: device discovery, the duplex real-time stream and
its callback, single-producer/single-consumer (SPSC) ring buffers, dBFS level math, and WAV/stem
recording. Performs zero musical analysis and makes zero arrangement decisions.

| Module | Thread | Responsibility |
|---|---|---|
| `devices.py` | Main / Qt thread (stream closed) | `AudioDevice` inventory, substring resolution (`resolve_device`), and hot-plug rescan (`refresh_inventory`) |
| `ring_buffer.py` | 1 writer + 1 reader | Preallocated `float32` SPSC ring buffer with monotonically increasing `frames_written` and non-blocking overrun drop counting |
| `engine.py` | Main thread (`AudioEngine`); PortAudio thread (`BlockProcessor`) | Duplex `48 kHz` stream (`128` frames, fallback `256`), single-channel or `All Channels` (`index -1`) input capture, bus mixing, and tanh soft-clipping |
| `levels.py` | Any thread | Pure dBFS conversion math for meters and noise gates |
| `recorder.py` | Callback -> `jammate-recorder` / `jammate-stem-recorder` | Lock-free stereo `MasterRecorder` and 7-channel / 4-file sample-aligned `StemRecorder` |

## Invariants

- Resolve devices by name or unique substring (`resolve_device`), never by transient PortAudio device indices.
- `RingBuffer` is strictly SPSC: never share one reader or writer across multiple threads.
- `BlockProcessor.process` runs on the PortAudio callback thread under the root `GEMINI.md` / `AGENTS.md` real-time rules: preallocated scratch buffers (`_mono_scratch`, `_drum_scratch`, `_ai_scratch`, `_stem_scratch`), in-place `np.copyto` / `np.multiply` / `np.add`, zero heap allocations, zero locks, and zero logging or disk I/O.
- Callback counters (`input_overflows`, `output_underflows`, `startup_xruns`, `ai_underruns`, `errors`) are mutated solely by the callback thread and read atomically by diagnostics.

## CoreAudio Operational Notes

- Hot-plugged USB interfaces appear only after `sd._terminate()` + `sd._initialize()` (`refresh_inventory()`), which is safe **only** when no stream is open.
- `sd.check_input_settings` / `sd.check_output_settings` do not catch sample-rate mismatches on macOS CoreAudio; `AudioEngine` verifies `stream.samplerate == sample_rate_hz` immediately after opening.
- Dual-endpoint USB codecs exposing separate input and output entries under the same display name require explicit `device=(input_index, output_index)` duplex pairing.
