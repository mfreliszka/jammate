# Magenta RealTime 2 — RVQ Codec, Conditioning & Latency Reference

## 1. Frame & Audio Geometry
- **Sample rate:** `48,000 Hz`, stereo `float32`.
- **Codec frame rate:** `25 Hz` -> **`1 frame = 40 ms = 1,920 stereo samples`**.
- **Chunk trade-off (`chunk_frames`):** Conditioning is constant across a single `system.generate(frames=N, state=state)` call:
  - `N = 2` (`80 ms`): Tightest harmonic & rhythmic steering (`12.5 Hz` control update rate), slightly higher Python/MLX dispatch overhead.
  - `N = 4` (`160 ms`): Lower dispatch overhead (`~23–24 ms/frame` on `mrt2_small`), coarser harmonic steering.

## 2. Lead-Buffer Phase Alignment
Because `Mrt2Accompaniment` maintains `target_lead_seconds` (e.g., `0.24–0.32 s`) in `output_ring` ahead of the PortAudio callback:
- A chunk generated when the audio stream is at `current_frame` will actually be heard by the musician approximately `lead_frames = available_frames_in_ring` later (`playback_frame = current_frame + available_frames`).
- To align neural attacks with `BeatClock` beats in the headphones, evaluate `BeatClock.position_at(playback_frame)` rather than `current_frame` when deciding whether to emit `TOKEN_ONSET (2)`.

## 3. Real-Time Throughput & Underrun Concealment
- **`mrt2_small` (`~1.15 GB`):** Typically `22–25 ms/frame` (`~0.58x` RTF) on Apple Silicon -> safe for continuous real-time streaming.
- **`mrt2_base` (`~3.36 GB`):** Can exceed `40 ms/frame` (`~50–53 ms/frame`, `1.3x` RTF) depending on M-series GPU core count.
- Never allow raw digital `0.0` gaps between `160 ms` chunks when `output_ring` underruns (which creates a harsh `1 / 0.21s ≈ 4.7 Hz` buzz). Apply short raised-cosine tail damping / crossfade concealment and surface `RTF > 0.95` warnings in `DebugPanel`.
