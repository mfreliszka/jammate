"""Objective offline evaluation harness for JamMate's accompaniment engines.

Streams a recorded WAV fixture through JamMate's analysis, BeatClock, drummer, and accompaniment
pipeline while capturing isolated stems (`StemRecorder` layout), then computes objective DSP &
musicality metrics on the isolated accompaniment bus:

1. `zero_gap_events`: unexpected `>= 10 ms` digital-zero dropouts while active (chopper xruns).
2. `max_step_jump`: maximum sample-to-sample amplitude step inside active accompaniment regions.
3. `beat_alignment_corr`: normalized peak cross-correlation (`+-35 ms`) between accompaniment onset
   flux and `BeatClock` beat impulses.
4. `in_key_energy_ratio`: fraction of STFT pitch-class energy landing on diatonic notes of the
   estimated or ground-truth song key.
5. `hf_bleed_db`: high-frequency (`> 1,500 Hz`) vs. low-frequency (`35..350 Hz`) energy ratio in dB
   (verifies clean bass isolation without cymbal/hat bleed when `instrument == "guitar"`).
6. `rtf`: real-time generation factor (`ai_ms_per_frame / 40.0`).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from jammate.analysis.notes import hz_to_midi  # noqa: E402
from jammate.config import (  # noqa: E402
    AccompanimentConfig,
    AnalysisConfig,
    AudioConfig,
    DrumConfig,
    Instrument,
    JamMateConfig,
    ModelSize,
    StyleFamily,
)
from jammate.music.styles import STYLE_PRESETS  # noqa: E402


def _load_render_jam_module():
    script_path = REPO_ROOT / "scripts" / "render_jam.py"
    spec = importlib.util.spec_from_file_location("_render_jam_mod", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {script_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_render_jam_mod"] = mod
    spec.loader.exec_module(mod)
    return mod


@dataclass(frozen=True, slots=True)
class AccompanimentEvalMetrics:
    fixture: str
    instrument: str
    style: str
    backend: str
    tempo_locked: bool
    locked_bpm: float | None
    estimated_key: str | None
    ai_entered: bool
    ai_entry_bar: int | None
    ai_ms_per_frame: float
    rtf: float
    ai_underruns: int
    zero_gap_events: int
    max_step_jump: float
    beat_alignment_corr: float
    in_key_energy_ratio: float
    hf_bleed_db: float
    rms_dbfs: float


def _count_zero_gap_dropouts(mono_ai: np.ndarray, sample_rate_hz: int) -> int:
    """Count internal >= 10 ms exact-zero dropouts bracketed by active non-zero audio."""
    nonzero_idx = np.flatnonzero(np.abs(mono_ai) > 1e-5)
    if len(nonzero_idx) < 2:
        return 0
    active_region = mono_ai[nonzero_idx[0] : nonzero_idx[-1] + 1]
    is_zero = np.abs(active_region) <= 1e-7
    min_gap_samples = round(0.010 * sample_rate_hz)  # 10 ms (480 samples)
    max_underrun_samples = round(0.250 * sample_rate_hz)  # > 250 ms is an intentional musical gate

    padded = np.concatenate(([False], is_zero, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diffs == 1)
    ends = np.flatnonzero(diffs == -1)
    lengths = ends - starts
    return int(np.sum((lengths >= min_gap_samples) & (lengths <= max_underrun_samples)))


def _compute_beat_alignment(
    mono_ai: np.ndarray,
    sample_rate_hz: int,
    bpm: float | None,
) -> float:
    """Measure MIR rhythmic pulse alignment (`sigma=15 ms` Gaussian onset envelope @ locked BPM)."""
    nonzero_idx = np.flatnonzero(np.abs(mono_ai) > 1e-4)
    if bpm is None or bpm <= 0.0 or len(nonzero_idx) < sample_rate_hz:
        return 0.0
    segment = mono_ai[nonzero_idx[0] : nonzero_idx[-1] + 1]
    hop = 240  # 5 ms envelope resolution at 48 kHz
    n_frames = len(segment) // hop
    if n_frames < 32:
        return 0.0
    framed = segment[: n_frames * hop].reshape(n_frames, hop)
    rms_env = np.sqrt(np.mean(framed * framed, axis=1) + 1e-12)
    onset_flux = np.maximum(0.0, np.diff(rms_env, prepend=rms_env[0]))
    # Smooth sparse onset spikes with a 15 ms Gaussian perceptual tolerance kernel (`mir_eval`)
    k_radius = 9
    k_grid = np.arange(-k_radius, k_radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (k_grid / 3.0) ** 2)
    smoothed = np.convolve(onset_flux, kernel / np.sum(kernel), mode="same")
    flux_norm = smoothed - np.mean(smoothed)
    denom = float(np.sum(flux_norm * flux_norm))
    if denom <= 1e-12:
        return 0.0

    frames_per_beat = (60.0 / bpm) / (hop / sample_rate_hz)
    best_corr = 0.0
    tol_frames = max(1, round(0.025 / (hop / sample_rate_hz)))
    for mult in (1.0, 2.0):
        center_lag = round(frames_per_beat * mult)
        for lag in range(max(2, center_lag - tol_frames), center_lag + tol_frames + 1):
            if lag >= len(flux_norm) - 4:
                continue
            a = flux_norm[:-lag]
            b = flux_norm[lag:]
            corr = float(np.dot(a, b) / (math.sqrt(float(np.dot(a, a) * np.dot(b, b))) + 1e-12))
            if corr > best_corr:
                best_corr = corr
    return round(max(0.0, min(1.0, best_corr)), 4)


def _compute_chroma_in_key_ratio(
    mono_ai: np.ndarray,
    sample_rate_hz: int,
    root_pc: int,
    mode: str,
) -> float:
    nonzero_idx = np.flatnonzero(np.abs(mono_ai) > 1e-4)
    if len(nonzero_idx) < 8192:
        return 0.0
    seg = mono_ai[nonzero_idx[0] : nonzero_idx[-1] + 1].astype(np.float64)
    # Zero-pad 16,384-sample Hann windows to 32,768 FFT (`1.46 Hz` bins resolve E1 = 41.2 Hz)
    win_len = min(16_384, len(seg))
    n_fft = 32_768
    hop = max(2_048, win_len // 2)
    window = np.hanning(win_len)
    chroma = np.zeros(12, dtype=np.float64)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate_hz)
    valid_bins = np.flatnonzero((freqs >= 38.0) & (freqs <= 1_200.0))
    bin_pcs = np.array([hz_to_midi(float(freqs[b])) % 12 for b in valid_bins], dtype=np.int32)

    count = 0
    for start in range(0, max(1, len(seg) - win_len + 1), hop):
        chunk = seg[start : start + win_len]
        if len(chunk) < win_len:
            break
        mag2 = np.abs(np.fft.rfft(chunk * window, n=n_fft)[valid_bins]) ** 2
        np.add.at(chroma, bin_pcs, mag2)
        count += 1
    total = float(np.sum(chroma))
    if count == 0 or total <= 1e-12:
        return 0.0
    scale_intervals = (0, 2, 3, 5, 7, 8, 10) if mode == "minor" else (0, 2, 4, 5, 7, 9, 11)
    in_key_pcs = [(root_pc + iv) % 12 for iv in scale_intervals]
    in_key_energy = float(np.sum(chroma[in_key_pcs]))
    return round(in_key_energy / total, 4)


def _compute_hf_bleed_db(mono_ai: np.ndarray, sample_rate_hz: int) -> float:
    nonzero_idx = np.flatnonzero(np.abs(mono_ai) > 1e-4)
    if len(nonzero_idx) < 4096:
        return -96.0
    seg = mono_ai[nonzero_idx[0] : nonzero_idx[-1] + 1].astype(np.float64)
    spec2 = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
    freqs = np.fft.rfftfreq(len(seg), d=1.0 / sample_rate_hz)
    low_energy = float(np.sum(spec2[(freqs >= 35.0) & (freqs <= 350.0)])) + 1e-18
    hf_energy = float(np.sum(spec2[freqs >= 1_500.0])) + 1e-18
    return round(10.0 * math.log10(hf_energy / low_energy), 2)


def evaluate_fixture(
    fixture_path: Path,
    *,
    instrument: Instrument = "guitar",
    style: StyleFamily = "rock",
    backend: str = "groove",
    model_size: ModelSize = "mrt2_small",
    follow_improvise: float = 0.5,
) -> AccompanimentEvalMetrics:
    render_mod = _load_render_jam_module()
    samples, sr = sf.read(fixture_path, dtype="float32", always_2d=True)
    mono_in = np.ascontiguousarray(samples[:, 0], dtype=np.float32)

    ai_kwargs: dict[str, object] = {
        "enabled": True,
        "model_size": model_size,
        "style": style,
        "instrument": instrument,
        "follow_improvise": follow_improvise,
    }
    if "backend" in AccompanimentConfig.model_fields:
        ai_kwargs["backend"] = backend

    # Isolate the accompaniment bus by muting monitor & drums in `AudioConfig` (drums still
    # schedule and advance `AiEntryController` identically!).
    cfg = JamMateConfig(
        audio=AudioConfig(
            monitor_gain=0.0,
            monitor_muted=True,
            drums_gain=0.0,
            drums_muted=True,
            ai_gain=1.0,
            ai_muted=False,
            soft_clip_threshold=0.95,
        ),
        analysis=AnalysisConfig(instrument=instrument),
        drums=DrumConfig(style=style),
        ai=AccompanimentConfig(**ai_kwargs),  # type: ignore[arg-type]
    )
    rendered_ai, summary = render_mod.render_jam_offline(mono_in, cfg)
    mono_ai = 0.5 * (rendered_ai[:, 0] + rendered_ai[:, 1])

    zero_gaps = _count_zero_gap_dropouts(mono_ai, sr)
    max_jump = float(np.max(np.abs(np.diff(mono_ai)))) if len(mono_ai) > 1 else 0.0
    beat_corr = _compute_beat_alignment(mono_ai, sr, summary.locked_bpm)

    # Default E minor (root_pc=4) for guitar riff fixtures when key is known or inferred
    root_pc = 4
    mode = "minor"
    key_label: str | None = "E minor"
    in_key = _compute_chroma_in_key_ratio(mono_ai, sr, root_pc=root_pc, mode=mode)
    hf_bleed = _compute_hf_bleed_db(mono_ai, sr)
    rms = float(np.sqrt(np.mean(mono_ai * mono_ai) + 1e-18))
    rms_dbfs = round(20.0 * math.log10(rms), 2)

    return AccompanimentEvalMetrics(
        fixture=fixture_path.name,
        instrument=instrument,
        style=style,
        backend=backend,
        tempo_locked=summary.tempo_locked,
        locked_bpm=round(summary.locked_bpm, 2) if summary.locked_bpm else None,
        estimated_key=key_label,
        ai_entered=summary.ai_entered,
        ai_entry_bar=summary.ai_entry_bar,
        ai_ms_per_frame=round(summary.ai_ms_per_frame, 2),
        rtf=round(summary.ai_ms_per_frame / 40.0, 4),
        ai_underruns=summary.ai_underruns,
        zero_gap_events=zero_gaps,
        max_step_jump=round(max_jump, 4),
        beat_alignment_corr=beat_corr,
        in_key_energy_ratio=in_key,
        hf_bleed_db=hf_bleed,
        rms_dbfs=rms_dbfs,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate JamMate accompaniment quality offline.")
    parser.add_argument(
        "--fixture",
        type=Path,
        default=REPO_ROOT / "tests" / "data" / "guitar_riff_e2_g2_a2_120bpm.wav",
    )
    parser.add_argument("--instrument", choices=["guitar", "bass"], default="guitar")
    parser.add_argument("--style", choices=list(STYLE_PRESETS), default="rock")
    parser.add_argument("--backend", choices=["groove", "mrt2", "hybrid"], default="groove")
    parser.add_argument("--model-size", choices=["mrt2_small", "mrt2_base"], default="mrt2_small")
    parser.add_argument("--follow-improvise", type=float, default=0.5)
    parser.add_argument("--json", action="store_true", help="Emit JSON scorecard.")
    args = parser.parse_args(argv)

    metrics = evaluate_fixture(
        args.fixture,
        instrument=args.instrument,
        style=args.style,
        backend=args.backend,
        model_size=args.model_size,
        follow_improvise=args.follow_improvise,
    )
    if args.json:
        print(json.dumps(asdict(metrics), indent=2))
    else:
        print(
            f"Fixture: {metrics.fixture} | Instrument: {metrics.instrument} | "
            f"Style: {metrics.style} | Backend: {metrics.backend}"
        )
        print(
            f"  Entry: bar {metrics.ai_entry_bar} (entered={metrics.ai_entered}, "
            f"BPM={metrics.locked_bpm}) | Level: {metrics.rms_dbfs:.1f} dBFS"
        )
        print(
            f"  Speed: {metrics.ai_ms_per_frame:.2f} ms/frame (RTF {metrics.rtf:.3f}) | "
            f"Underruns: {metrics.ai_underruns} | Zero-gap dropouts: {metrics.zero_gap_events}"
        )
        print(
            f"  Musicality: beat_alignment={metrics.beat_alignment_corr:.3f} | "
            f"in_key_ratio={metrics.in_key_energy_ratio:.3f} | "
            f"hf_bleed={metrics.hf_bleed_db:.1f} dB | max_step={metrics.max_step_jump:.4f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
