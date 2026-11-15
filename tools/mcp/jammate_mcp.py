"""Local Model Context Protocol (MCP) developer server for JamMate.

Implements JSON-RPC 2.0 over Stdio (MCP 2024-11-05 / 2025-03-26 newline-delimited JSON transport)
exposing deterministic audio, DSP, and real-time safety inspection tools to coding agents:

- `inspect_audio_wav`: sample rate, channels, duration, RMS/peak dBFS, and zero-gap dropout count.
- `analyze_riff_timeline`: runs JamMate's streaming `AnalysisWorker` over a WAV file and returns
  detected notes/chords, onset count, locked BPM, and estimated key.
- `audit_realtime_callback`: executes the AST callback safety verifier + 128-frame benchmark.
- `evaluate_jam_render`: renders an offline jam and returns objective musicality & RTF metrics.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from jammate.analysis.notes import midi_to_name  # noqa: E402
from jammate.analysis.worker import analyze_offline  # noqa: E402
from jammate.audio.levels import measure_level  # noqa: E402
from jammate.config import AnalysisConfig, Instrument, StyleFamily  # noqa: E402
from jammate.music.events import OnsetEvent, PitchEvent  # noqa: E402
from jammate.music.state import replay  # noqa: E402

SERVER_NAME = "jammate-dev"
SERVER_VERSION = "0.2.0"
PROTOCOL_VERSION = "2025-03-26"


def _load_script_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _resolve_repo_path(raw_path: str) -> Path:
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = (REPO_ROOT / candidate).resolve()
    else:
        candidate = candidate.resolve()
    return candidate


def tool_inspect_audio_wav(path: str) -> dict[str, Any]:
    wav_path = _resolve_repo_path(path)
    if not wav_path.is_file():
        raise FileNotFoundError(f"WAV file not found: {wav_path}")
    samples, sr = sf.read(wav_path, dtype="float32", always_2d=True)
    level = measure_level(samples)
    eval_mod = _load_script_module(
        "_eval_acc",
        REPO_ROOT
        / ".agents"
        / "skills"
        / "accompaniment-eval"
        / "scripts"
        / "eval_accompaniment.py",
    )
    mono = samples[:, 0] if samples.shape[1] == 1 else samples.mean(axis=1)
    zero_gaps = eval_mod._count_zero_gap_dropouts(mono, sr)
    return {
        "path": str(wav_path.relative_to(REPO_ROOT))
        if wav_path.is_relative_to(REPO_ROOT)
        else str(wav_path),
        "sample_rate_hz": int(sr),
        "channels": int(samples.shape[1]),
        "frames": int(samples.shape[0]),
        "duration_seconds": round(samples.shape[0] / sr, 3),
        "peak_dbfs": round(level.peak_dbfs, 2),
        "rms_dbfs": round(level.rms_dbfs, 2),
        "zero_gap_dropouts": int(zero_gaps),
    }


def tool_analyze_riff_timeline(path: str, instrument: Instrument = "guitar") -> dict[str, Any]:
    wav_path = _resolve_repo_path(path)
    if not wav_path.is_file():
        raise FileNotFoundError(f"WAV file not found: {wav_path}")
    samples, sr = sf.read(wav_path, dtype="float32", always_2d=True)
    mono = np.ascontiguousarray(samples[:, 0], dtype=np.float32)
    cfg = AnalysisConfig(instrument=instrument)
    emitted, stats = analyze_offline(mono, cfg, sr)
    events = [e.event for e in emitted]
    final_state = replay(events)
    pitch_events = [e for e in events if isinstance(e, PitchEvent)]
    onset_events = [e for e in events if isinstance(e, OnsetEvent)]
    note_counts = Counter(midi_to_name(e.midi_note) for e in pitch_events)
    return {
        "path": wav_path.name,
        "instrument": instrument,
        "duration_seconds": round(len(mono) / sr, 2),
        "notes_detected": len(pitch_events),
        "top_notes": dict(note_counts.most_common(8)),
        "onsets_detected": len(onset_events),
        "tempo_locked": final_state.tempo_locked,
        "bpm": round(final_state.bpm, 2) if final_state.bpm is not None else None,
        "tempo_confidence": round(final_state.tempo_confidence, 3),
        "estimated_key": final_state.key_label,
        "harmonic_confidence": round(final_state.harmonic_confidence, 3),
        "hop_mean_us": round(stats.hop_mean_seconds * 1e6, 1),
    }


def tool_audit_realtime_callback(blocks: int = 1_000, budget_us: float = 500.0) -> dict[str, Any]:
    audit_mod = _load_script_module(
        "_rt_audit",
        REPO_ROOT
        / ".agents"
        / "skills"
        / "realtime-audio-audit"
        / "scripts"
        / "audit_realtime_safety.py",
    )
    report = audit_mod.run_audit(
        blocks=max(64, min(10_000, int(blocks))),
        budget_us=max(50.0, float(budget_us)),
    )
    return asdict(report)


def tool_evaluate_jam_render(
    path: str,
    instrument: Instrument = "guitar",
    style: StyleFamily = "rock",
    backend: str = "groove",
) -> dict[str, Any]:
    wav_path = _resolve_repo_path(path)
    if not wav_path.is_file():
        raise FileNotFoundError(f"WAV file not found: {wav_path}")
    eval_mod = _load_script_module(
        "_eval_acc",
        REPO_ROOT
        / ".agents"
        / "skills"
        / "accompaniment-eval"
        / "scripts"
        / "eval_accompaniment.py",
    )
    metrics = eval_mod.evaluate_fixture(
        wav_path,
        instrument=instrument,
        style=style,
        backend=backend,
    )
    return asdict(metrics)


TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "name": "inspect_audio_wav",
        "description": "Inspect WAV metadata, peak/RMS dBFS levels, and zero-gap dropouts.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Repo-relative or absolute WAV path."}
            },
            "required": ["path"],
        },
    },
    {
        "name": "analyze_riff_timeline",
        "description": "Run JamMate's streaming YIN/chord/onset/tempo/key DSP over a WAV fixture.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Repo-relative or absolute WAV path."},
                "instrument": {"type": "string", "enum": ["guitar", "bass"], "default": "guitar"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "audit_realtime_callback",
        "description": "Run AST realtime callback safety check and 128-frame latency benchmark.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "blocks": {"type": "integer", "default": 1000, "minimum": 64, "maximum": 10000}
            },
        },
    },
    {
        "name": "evaluate_jam_render",
        "description": "Render an offline jam and score beat alignment, key harmony, and RTF.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Repo-relative or absolute WAV path."},
                "instrument": {"type": "string", "enum": ["guitar", "bass"], "default": "guitar"},
                "style": {
                    "type": "string",
                    "enum": ["rock", "stoner_rock", "shoegaze", "blues", "funk", "metal"],
                    "default": "rock",
                },
                "backend": {
                    "type": "string",
                    "enum": ["groove", "mrt2", "hybrid"],
                    "default": "groove",
                },
            },
            "required": ["path"],
        },
    },
]


def handle_rpc_message(msg: dict[str, Any]) -> dict[str, Any] | None:
    """Process a single JSON-RPC 2.0 request/notification; returns None for notifications."""
    method = msg.get("method")
    msg_id = msg.get("id")
    params = msg.get("params") or {}

    if msg_id is None:
        return None

    try:
        if method == "initialize":
            result: dict[str, Any] = {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            }
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": TOOLS_SPEC}
        elif method == "tools/call":
            tool_name = params.get("name")
            tool_args = params.get("arguments") or {}
            if tool_name == "inspect_audio_wav":
                payload = tool_inspect_audio_wav(str(tool_args["path"]))
            elif tool_name == "analyze_riff_timeline":
                payload = tool_analyze_riff_timeline(
                    str(tool_args["path"]),
                    instrument=tool_args.get("instrument", "guitar"),
                )
            elif tool_name == "audit_realtime_callback":
                payload = tool_audit_realtime_callback(int(tool_args.get("blocks", 1000)))
            elif tool_name == "evaluate_jam_render":
                payload = tool_evaluate_jam_render(
                    str(tool_args["path"]),
                    instrument=tool_args.get("instrument", "guitar"),
                    style=tool_args.get("style", "rock"),
                    backend=tool_args.get("backend", "groove"),
                )
            else:
                raise ValueError(f"Unknown MCP tool: {tool_name!r}")
            result = {
                "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                "isError": False,
            }
        else:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        return {"jsonrpc": "2.0", "id": msg_id, "result": result}
    except Exception as exc:
        if method == "tools/call":
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}],
                    "isError": True,
                },
            }
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": {"code": -32603, "message": f"{type(exc).__name__}: {exc}"},
        }


def serve_stdio() -> int:
    for line in sys.stdin:
        stripped = line.strip()
        if not stripped:
            continue
        msg = json.loads(stripped)
        response = handle_rpc_message(msg)
        if response is not None:
            sys.stdout.write(json.dumps(response) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(serve_stdio())
