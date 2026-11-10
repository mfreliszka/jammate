---
name: accompaniment-eval
description: >-
  Evaluates the musical quality, beat-grid alignment, harmonic in-key accuracy, spectral isolation,
  underrun continuity, and real-time factor (RTF) of JamMate's bass and guitar accompaniment
  engines on recorded WAV fixtures. Use when modifying src/jammate/ai/, src/jammate/music/styles.py,
  or src/jammate/music/director.py, or when comparing groove, mrt2, and hybrid backends.
---

# Offline Accompaniment Evaluation

Subjective listening alone is slow and non-reproducible. Use deterministic offline rendering over
`tests/data/*.wav` to measure musical and signal-integrity metrics before and after any `ai/` or
`music/` change.

## Evaluation Workflow

1. **Run the automated evaluation harness**:
   ```bash
   uv run python .agents/skills/accompaniment-eval/scripts/eval_accompaniment.py \
     --fixture tests/data/guitar_riff_e2_g2_a2_120bpm.wav \
     --instrument guitar \
     --style stoner_rock
   ```
2. **Core Metrics & Pass Thresholds:**
   - **Continuity / Zero Underrun Chopping:** `zero_gap_events == 0` while accompaniment gate is open, and max sample-to-sample step discontinuity `< 0.35` (catches buffer underruns and un-damped voice steals).
   - **Beat-Grid Alignment (`beat_alignment_corr`):** Normalized cross-correlation between accompaniment onset flux and `BeatClock` beat impulses post-entry (`>= 0.45` for `groove` and `hybrid` modes).
   - **Harmonic In-Key Ratio (`in_key_energy_ratio`):** Fraction of low/mid chromagram energy falling on diatonic pitch classes of the ground-truth riff key (`>= 0.75` on `E minor` / `E-G-A` fixtures).
   - **Spectral Role Isolation (`hf_bleed_ratio_db`):** In Guitar mode (AI plays Bass), energy above `1.5 kHz` must sit at least `24 dB` below fundamental bass band energy (`35–350 Hz`) so zero phantom hi-hats/cymbals bleed into `bass.wav`.
   - **Real-Time Factor (`rtf`):** `ms_per_frame / 40.0` must stay `< 0.85` (`< 34 ms/frame`) for glitch-free streaming.
3. **Stem Inspection:**
   Render isolated stems via `scripts/render_jam.py` and verify that `bass.wav` / `guitar.wav` enters cleanly on the expected bar (`drummer_entry_bar + entry_delay_bars`) and fades out within `4–6 s` of player silence.
