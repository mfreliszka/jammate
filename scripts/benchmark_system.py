"""Reproducible Apple Silicon real-time audio, C++20 DSP, and accompaniment benchmark suite.

Measures and prints Markdown + JSON latency tables across all performance-critical subsystems:
1. 128-frame (`2.67 ms` @ 48 kHz) `BlockProcessor` callback latency (`mean`, `p50`, `p99`).
2. C++20 `ctypes` (`_jammate_native.dylib`) vs. pure-NumPy kernel latency (`mix_drum_voices_f32`,
   `yin_estimate`).
3. End-to-end streaming DSP hop latency (`AnalysisWorker` on `guitar_riff_e2_g2_a2_120bpm.wav`).
4. Accompaniment generation speed (`ms / 40ms-frame` and RTF) for `SymbolicGrooveEngine` (and
   `Mrt2Accompaniment` / `HybridAccompanimentEngine` when `--include-mlx` is passed).
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import soundfile as sf

from jammate.ai.groove_synth import SymbolicGrooveEngine
from jammate.ai.mrt import Mrt2Accompaniment, create_accompaniment_engine, shutdown_mlx_runtime
from jammate.analysis.worker import analyze_offline
from jammate.audio.engine import BlockProcessor
from jammate.audio.recorder import STEM_RECORDER_CHANNELS
from jammate.audio.ring_buffer import RingBuffer
from jammate.config import AccompanimentConfig, AnalysisConfig, DrumConfig
from jammate.drums.sampler import DrumPiece, DrumSampler
from jammate.music.beat_clock import BeatClockSnapshot
from jammate.music.events import PlayingState
from jammate.music.state import MusicalState
from jammate.native.kernels import (
    compile_native_extension,
    get_native_lib,
    mix_drum_voices_f32,
    yin_estimate,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_WAV = REPO_ROOT / "tests" / "data" / "guitar_riff_e2_g2_a2_120bpm.wav"


def _cpu_model() -> str:
    if sys.platform == "darwin":
        try:
            proc = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                check=True,
                capture_output=True,
                text=True,
            )
            brand = proc.stdout.strip()
            if brand:
                return f"{brand} ({platform.machine()})"
        except Exception:
            pass
    return f"{platform.processor() or 'CPU'} ({platform.machine()})"


def _bench_callback(blocks: int = 4_000) -> dict[str, float]:
    sr = 48_000
    block_frames = 128
    in_ring = RingBuffer(capacity_frames=96_000, channels=1)
    ai_ring = RingBuffer(capacity_frames=blocks * block_frames + 4_096, channels=2)
    stem_ring = RingBuffer(
        capacity_frames=blocks * block_frames + 4_096, channels=STEM_RECORDER_CHANNELS
    )
    sampler = DrumSampler.from_config(DrumConfig(), sample_rate_hz=sr)
    ai_ring.write(np.full((blocks * block_frames, 2), 0.05, dtype=np.float32))
    proc = BlockProcessor(
        in_ring,
        input_channel_index=-1,
        monitor_gain=0.9,
        drums_gain=0.8,
        drum_sampler=sampler,
        ai_gain=0.7,
        ai_ring=ai_ring,
        stem_record_ring=stem_ring,
    )
    indata = np.full((block_frames, 2), 0.12, dtype=np.float32)
    outdata = np.zeros((block_frames, 2), dtype=np.float32)

    for i in range(64):
        if i % 8 == 0:
            sampler.schedule(proc.frames_processed + 16, DrumPiece.KICK, 0.9)
            sampler.schedule(proc.frames_processed + 64, DrumPiece.CLOSED_HAT, 0.6)
        proc.process(indata, outdata)

    times_us = np.empty(blocks, dtype=np.float64)
    for b in range(blocks):
        if b % 10 == 0:
            sampler.schedule(proc.frames_processed + 12, DrumPiece.KICK, 0.85)
            sampler.schedule(proc.frames_processed + 76, DrumPiece.SNARE, 0.75)
        t0 = time.perf_counter_ns()
        proc.process(indata, outdata)
        times_us[b] = (time.perf_counter_ns() - t0) / 1_000.0

    budget_us = 128.0 / 48_000.0 * 1e6
    mean_us = float(np.mean(times_us))
    return {
        "mean_us": round(mean_us, 2),
        "p50_us": round(float(np.percentile(times_us, 50)), 2),
        "p99_us": round(float(np.percentile(times_us, 99)), 2),
        "budget_us": round(budget_us, 1),
        "budget_pct": round(100.0 * mean_us / budget_us, 2),
    }


def _bench_native_vs_numpy() -> dict[str, dict[str, float]]:
    if get_native_lib(auto_compile=False) is None:
        compile_native_extension()
    sr = 48_000
    t = np.arange(2_400, dtype=np.float64) / sr
    guitar_win = 0.7 * np.sin(2.0 * np.pi * 110.0 * t) + 0.3 * np.sin(2.0 * np.pi * 220.0 * t)

    # Warmup
    yin_estimate(guitar_win, sr, 60.0, 1400.0, 0.2, use_native=True)
    yin_estimate(guitar_win, sr, 60.0, 1400.0, 0.2, use_native=False)

    iters_yin = 400
    t0 = time.perf_counter_ns()
    for _ in range(iters_yin):
        yin_estimate(guitar_win, sr, 60.0, 1400.0, 0.2, use_native=False)
    yin_np_us = (time.perf_counter_ns() - t0) / (1_000.0 * iters_yin)

    t0 = time.perf_counter_ns()
    for _ in range(iters_yin):
        yin_estimate(guitar_win, sr, 60.0, 1400.0, 0.2, use_native=True)
    yin_cpp_us = (time.perf_counter_ns() - t0) / (1_000.0 * iters_yin)

    # 8 active drum voices over 128 stereo frames
    samples = [np.linspace(0.5, -0.5, 24_000, dtype=np.float32) for _ in range(5)]
    out = np.zeros((128, 2), dtype=np.float32)
    scratch = np.zeros(128, dtype=np.float32)
    iters_mix = 2_000

    t0 = time.perf_counter_ns()
    for _ in range(iters_mix):
        active = [True] * 8
        pieces = [i % 5 for i in range(8)]
        gains = [0.7] * 8
        pos = [0] * 8
        mix_drum_voices_f32(
            samples, active, pieces, gains, pos, out, 0, 128, use_native=False, mono_scratch=scratch
        )
    mix_np_us = (time.perf_counter_ns() - t0) / (1_000.0 * iters_mix)

    t0 = time.perf_counter_ns()
    for _ in range(iters_mix):
        active = [True] * 8
        pieces = [i % 5 for i in range(8)]
        gains = [0.7] * 8
        pos = [0] * 8
        mix_drum_voices_f32(
            samples, active, pieces, gains, pos, out, 0, 128, use_native=True, mono_scratch=scratch
        )
    mix_cpp_us = (time.perf_counter_ns() - t0) / (1_000.0 * iters_mix)

    return {
        "yin_2400f": {
            "numpy_us": round(yin_np_us, 1),
            "cpp20_us": round(yin_cpp_us, 1),
            "speedup_x": round(yin_np_us / max(0.1, yin_cpp_us), 2),
        },
        "drum_mix_8v_128f": {
            "numpy_us": round(mix_np_us, 1),
            "cpp20_us": round(mix_cpp_us, 1),
            "speedup_x": round(mix_np_us / max(0.1, mix_cpp_us), 2),
        },
    }


def _bench_analysis_pipeline() -> dict[str, float]:
    samples, sr = sf.read(FIXTURE_WAV, dtype="float32", always_2d=True)
    mono = np.ascontiguousarray(samples[:, 0], dtype=np.float32)
    cfg = AnalysisConfig(instrument="guitar")
    t0 = time.perf_counter()
    _events, stats = analyze_offline(mono, cfg, sr)
    wall_s = time.perf_counter() - t0
    dur_s = len(mono) / sr
    return {
        "hop_mean_us": round(stats.hop_mean_seconds * 1e6, 1),
        "hop_max_us": round(stats.hop_max_seconds * 1e6, 1),
        "hop_budget_us": 10_000.0,
        "realtime_speedup_x": round(dur_s / max(1e-6, wall_s), 1),
    }


def _bench_accompaniment(*, include_mlx: bool) -> dict[str, dict[str, float]]:
    clock = BeatClockSnapshot(anchor_frame=0.0, bpm=120.0, beats_per_bar=4, sample_rate_hz=48_000)
    state = MusicalState(
        playing_state=PlayingState.PLAYING,
        tempo_locked=True,
        bpm=120.0,
        tempo_confidence=0.92,
        beat=1,
        bar=2,
        beat_phase=0.0,
        intensity=0.7,
        current_note=40,
        estimated_key="E",
        estimated_mode="minor",
    )

    groove_cfg = AccompanimentConfig(enabled=True, backend="groove", style="stoner_rock")
    groove = SymbolicGrooveEngine(groove_cfg)
    groove.sync_musical_context(state, clock, current_stream_frame=0)
    groove.generate_chunk(frames=4)  # warmup
    t0 = time.perf_counter()
    for i in range(40):
        groove.sync_musical_context(state, clock, current_stream_frame=i * 7_680)
        groove.generate_chunk(frames=4)
    groove_ms = (time.perf_counter() - t0) * 1000.0 / (40 * 4)

    results: dict[str, dict[str, float]] = {
        "groove": {
            "ms_per_40ms_frame": round(groove_ms, 2),
            "rtf": round(groove_ms / 40.0, 4),
        }
    }
    if include_mlx:
        try:
            mrt_cfg = AccompanimentConfig(
                enabled=True,
                backend="mrt2",
                model_size="mrt2_small",
                style="stoner_rock",
                chunk_frames=4,
            )
            mrt_engine = create_accompaniment_engine(
                mrt_cfg, preload_presets=False, fallback_to_groove=False
            )
            if isinstance(mrt_engine, Mrt2Accompaniment):
                mrt_engine.sync_musical_context(state, clock, current_stream_frame=0)
                mrt_engine.generate_chunk(4)  # warmup
                t0 = time.perf_counter()
                for i in range(6):
                    mrt_engine.sync_musical_context(
                        state, clock, current_stream_frame=(i + 1) * 7_680
                    )
                    mrt_engine.generate_chunk(4)
                mrt_ms = (time.perf_counter() - t0) * 1000.0 / (6 * 4)
                results["mrt2_small_mlx"] = {
                    "ms_per_40ms_frame": round(mrt_ms, 2),
                    "rtf": round(mrt_ms / 40.0, 3),
                }
        finally:
            shutdown_mlx_runtime()
    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run JamMate system & DSP benchmarks.")
    parser.add_argument("--include-mlx", action="store_true", help="Also benchmark mrt2_small MLX.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args(argv)

    payload = {
        "hardware": _cpu_model(),
        "python": platform.python_version(),
        "callback_128f_48khz": _bench_callback(),
        "native_vs_numpy": _bench_native_vs_numpy(),
        "analysis_hop_10ms": _bench_analysis_pipeline(),
        "accompaniment": _bench_accompaniment(include_mlx=args.include_mlx),
    }

    if args.json:
        print(json.dumps(payload, indent=2))
        return 0

    cb = payload["callback_128f_48khz"]
    nv = payload["native_vs_numpy"]
    an = payload["analysis_hop_10ms"]
    acc = payload["accompaniment"]
    print(f"Hardware: {payload['hardware']} | Python {payload['python']}\n")
    print("| Subsystem | Metric | Measured | Real-Time Budget |")
    print("|---|---|---|---|")
    print(
        f"| PortAudio Callback (`128` frames @ `48 kHz`) | Mean / p99 | "
        f"`{cb['mean_us']} µs` / `{cb['p99_us']} µs` | `2,666.7 µs` (`{cb['budget_pct']}%` used) |"
    )
    print(
        f"| 8-Voice Drum Mixer (`128` stereo frames) | C++20 vs NumPy | "
        f"`{nv['drum_mix_8v_128f']['cpp20_us']} µs` vs `{nv['drum_mix_8v_128f']['numpy_us']} µs` "
        f"(`{nv['drum_mix_8v_128f']['speedup_x']}x`) | `< 150 µs` |"
    )
    print(
        f"| YIN Pitch Kernel (`2,400`-frame window) | C++20 vs NumPy | "
        f"`{nv['yin_2400f']['cpp20_us']} µs` vs `{nv['yin_2400f']['numpy_us']} µs` "
        f"(`{nv['yin_2400f']['speedup_x']}x`) | `10,000 µs` hop |"
    )
    print(
        f"| Full DSP Analysis Hop (`AnalysisWorker`) | Mean (`{an['realtime_speedup_x']}x` RT) | "
        f"`{an['hop_mean_us']} µs` | `10,000 µs` (`10 ms` hop) |"
    )
    for name, row in acc.items():
        print(
            f"| Accompaniment (`{name}`) | Per `40 ms` frame (RTF) | "
            f"`{row['ms_per_40ms_frame']} ms` (`{row['rtf']}x`) | `40.0 ms` (`< 1.0x`) |"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
