---
name: realtime-audio-audit
description: >-
  Audits JamMate's real-time PortAudio callback path and C++20 kernels for real-time safety
  violations (heap/NumPy allocations, locks, logging, I/O, exceptions) and benchmarks 128-frame
  callback latency. Use whenever modifying src/jammate/audio/, src/jammate/drums/sampler.py, or
  src/jammate/native/, or before signing off on audio engine changes.
---

# Real-Time Audio Callback Audit

At `48 kHz` with `128`-frame blocks, `AudioEngine._callback` fires every **`2.67 ms`**. Any heap
allocation, lock acquisition, logging call, or unchunked GIL hold causes audible dropouts (`xruns`).

## Audit Procedure

1. **Run the static AST & micro-benchmark verifier**:
   ```bash
   uv run python .agents/skills/realtime-audio-audit/scripts/audit_realtime_safety.py
   ```
2. **Inspect transitive call reachability from `BlockProcessor.process`:**
   - `RingBuffer.write` / `RingBuffer.read_into` (`src/jammate/audio/ring_buffer.py`)
   - `DrumSampler.render_block` / `DrumEventRing.pop_due` (`src/jammate/drums/sampler.py`)
   - `mix_drum_voices_f32` / `ring_write_f32` (`src/jammate/native/kernels.py`)
   - `soft_clip_inplace` (`src/jammate/audio/engine.py`)
3. **Checklist of zero-tolerance violations on the callback path:**
   - `np.zeros`, `np.ones`, `np.empty`, `np.array`, `np.concatenate`, `np.column_stack`, `np.repeat`, or fancy indexing that allocates a copy.
   - `threading.Lock`, `RLock`, `Condition`, `Event.wait`, `queue.Queue`, `time.sleep`.
   - `logging.*`, `print`, `open`, `Path.*`, `soundfile.*`, `sd.query_*`.
   - `PySide6`, `mido`, `rtmidi`, `magenta_rt`, `scipy.signal`.
   - Python `for` loops over audio sample indices (`0..frames`).
4. **Performance Acceptance Criteria:**
   - Mean 128-frame `BlockProcessor.process` duration (monitor + 8 active drum voices + stereo AI ring + 7-channel stem ring): **`< 150 µs`** (`< 6%` of the `2,667 µs` block budget).
   - Zero newly allocated NumPy buffers across 10,000 consecutive blocks (`tracemalloc` delta == `0` bytes after warmup block).
