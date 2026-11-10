---
name: mrt2-conditioning-lab
description: >-
  Technical runbook for Google Magenta RealTime 2 (magenta-rt[mlx]) integration in src/jammate/ai/mrt.py:
  MusicCoCa mapper projection, 128-pitch PIANOROLL_WITH_ONSETS conditioning, beat-entrained onset
  pulsing, CFG calibration, lead-buffer latency compensation, and Apple Silicon MLX GPU stream
  affinity. Use whenever editing or debugging Magenta RT2 inference or conditioning.
---

# Magenta RealTime 2 (MLX) Conditioning Runbook

All `magenta_rt` imports and model-specific logic live strictly in `src/jammate/ai/mrt.py`.
Read [mrt2_rvq_conditioning.md](./references/mrt2_rvq_conditioning.md) when modifying token
formatting, CFG scales, or MLX threading.

## Critical Integration Rules

1. **Always project text prompts with `use_mapper=True`:**
   - `MusicCoCa` text embeddings live in text space until projected through `mapper.tflite` into audio embedding space prior to RVQ quantization (`pretrained_vector_quantizer.tflite`).
   - Calling `embed_style(prompt)` with `use_mapper=False` feeds unmapped vectors into RVQ and produces synthetic noise artifacts.
2. **Pianoroll token semantics (`PIANOROLL_WITH_ONSETS`, length 128):**
   - `-1` (`TOKEN_MASKED`): Unconstrained pitch (default background fill!).
   - `0` (`TOKEN_OFF`): Pitch explicitly forbidden. Filling all 127 non-active slots with `0` at high `notes` CFG suppresses pitched tones and forces unpitched percussion/noise.
   - `1` (`TOKEN_HELD`): Sustained active pitch.
   - `2` (`TOKEN_ONSET`): Re-attacked pitch onset. Pulse `2` at `BeatClock`-aligned subdivisions offset by `target_lead_seconds` to entrain MRT2's un-clocked 25 Hz (`40 ms/frame`) decoder to JamMate's tempo.
3. **Drum suppression (`DRUM_PIANOROLL = [0]`):**
   - JamMate's deterministic `DrumSampler` owns all percussion. Keep `DRUM_PIANOROLL = [0]` with strong `drums` CFG (`>= 4.5`) and post-filter via `AccompanimentToneFilter`.
4. **MLX GPU Stream Affinity (`_ThreadBoundMrtSystem`):**
   - Exported `.mlxfn` graphs (`mrt2_small.mlxfn`, `mrt2_base.mlxfn`) bind to `Stream(gpu, 1)`, which MLX assigns to the **first** thread touching MLX in the process.
   - Dispatch **every** MLX load, warmup, `embed_style`, and `generate` call onto the single persistent `jammate-mlx` `ThreadPoolExecutor(max_workers=1)` and shut it down cleanly on exit via `shutdown_mlx_runtime()`.
