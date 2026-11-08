"""Static AST callback safety audit & 128-frame latency benchmark for JamMate.

Inspects every function reachable from the PortAudio callback path:
- `AudioEngine._callback` (`src/jammate/audio/engine.py`)
- `BlockProcessor.process` & `soft_clip_inplace` (`src/jammate/audio/engine.py`)
- `RingBuffer.write`, `RingBuffer.read`, `RingBuffer._consume`, `RingBuffer._copy_range`
  (`src/jammate/audio/ring_buffer.py`)
- `DrumSampler.render_block`, `DrumSampler._mix_slice`, `DrumSampler._start_voice`
  (`src/jammate/drums/sampler.py`)
- `mix_drum_voices_f32` (`src/jammate/native/kernels.py`)

Also benchmarks 2,000 consecutive 128-frame (`2.67 ms` @ 48 kHz) callback blocks with active
polyphonic drum voices, stereo AI bus, and 7-channel stem recording, asserting `< 150 us` mean
execution time and `0` callback errors.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
import time
import tracemalloc
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from jammate.audio.engine import BlockProcessor  # noqa: E402
from jammate.audio.recorder import STEM_RECORDER_CHANNELS  # noqa: E402
from jammate.audio.ring_buffer import RingBuffer  # noqa: E402
from jammate.config import DrumConfig  # noqa: E402
from jammate.drums.sampler import DrumPiece, DrumSampler  # noqa: E402

CALLBACK_TARGETS: tuple[tuple[str, str | None, str], ...] = (
    ("src/jammate/audio/engine.py", "AudioEngine", "_callback"),
    ("src/jammate/audio/engine.py", "BlockProcessor", "process"),
    ("src/jammate/audio/engine.py", None, "soft_clip_inplace"),
    ("src/jammate/audio/ring_buffer.py", "RingBuffer", "write"),
    ("src/jammate/audio/ring_buffer.py", "RingBuffer", "read"),
    ("src/jammate/audio/ring_buffer.py", "RingBuffer", "_consume"),
    ("src/jammate/audio/ring_buffer.py", "RingBuffer", "_copy_range"),
    ("src/jammate/drums/sampler.py", "DrumSampler", "render_block"),
    ("src/jammate/drums/sampler.py", "DrumSampler", "_mix_slice"),
    ("src/jammate/drums/sampler.py", "DrumSampler", "_start_voice"),
    ("src/jammate/native/kernels.py", None, "mix_drum_voices_f32"),
)

FORBIDDEN_NP_ALLOCS = frozenset(
    {
        "zeros",
        "zeros_like",
        "ones",
        "ones_like",
        "empty",
        "empty_like",
        "full",
        "full_like",
        "array",
        "asarray",
        "ascontiguousarray",
        "concatenate",
        "column_stack",
        "vstack",
        "hstack",
        "stack",
        "repeat",
        "tile",
        "linspace",
        "arange",
    }
)
FORBIDDEN_NAMES = frozenset({"print", "open", "Lock", "RLock", "Condition", "Queue", "sleep"})
FORBIDDEN_LOG_RECEIVERS = frozenset({"logger", "logging"})

MEAN_BUDGET_US = 150.0
MAX_RETAINED_BYTES_PER_BLOCK = 8.0
BLOCK_BUDGET_US = 2_666.7  # 128 frames @ 48 kHz


@dataclass(frozen=True, slots=True)
class AuditViolation:
    file: str
    target: str
    line: int
    detail: str


@dataclass(frozen=True, slots=True)
class CallbackAuditReport:
    ok: bool
    violations: list[AuditViolation]
    blocks_benchmarked: int
    mean_us: float
    p99_us: float
    max_us: float
    budget_us: float
    heap_alloc_bytes_per_block: float


def _find_function_node(
    tree: ast.Module, class_name: str | None, func_name: str
) -> ast.FunctionDef | None:
    if class_name is None:
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == func_name:
                return node
        return None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == func_name:
                    return item
    return None


def audit_callback_ast(repo_root: Path = REPO_ROOT) -> list[AuditViolation]:
    violations: list[AuditViolation] = []
    parsed_cache: dict[str, ast.Module] = {}

    for rel_path, class_name, func_name in CALLBACK_TARGETS:
        if rel_path not in parsed_cache:
            full = repo_root / rel_path
            parsed_cache[rel_path] = ast.parse(full.read_text(encoding="utf-8"), filename=rel_path)
        tree = parsed_cache[rel_path]
        target_label = f"{class_name}.{func_name}" if class_name else func_name
        fn_node = _find_function_node(tree, class_name, func_name)
        if fn_node is None:
            violations.append(
                AuditViolation(rel_path, target_label, 1, f"Target {target_label} not found")
            )
            continue

        for node in ast.walk(fn_node):
            if isinstance(node, ast.Raise):
                violations.append(
                    AuditViolation(
                        rel_path,
                        target_label,
                        node.lineno,
                        "Raising exceptions is forbidden on the audio callback path",
                    )
                )
            elif isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Name) and func.id in FORBIDDEN_NAMES:
                    violations.append(
                        AuditViolation(
                            rel_path,
                            target_label,
                            node.lineno,
                            f"Forbidden blocking/I/O call `{func.id}(...)` in callback path",
                        )
                    )
                elif isinstance(func, ast.Attribute):
                    if isinstance(func.value, ast.Name):
                        recv = func.value.id
                        if recv == "np" and func.attr in FORBIDDEN_NP_ALLOCS:
                            violations.append(
                                AuditViolation(
                                    rel_path,
                                    target_label,
                                    node.lineno,
                                    f"Forbidden NumPy allocation `np.{func.attr}(...)`",
                                )
                            )
                        elif recv in FORBIDDEN_LOG_RECEIVERS:
                            violations.append(
                                AuditViolation(
                                    rel_path,
                                    target_label,
                                    node.lineno,
                                    f"Forbidden logging call `{recv}.{func.attr}(...)`",
                                )
                            )
                    if func.attr == "copy":
                        violations.append(
                            AuditViolation(
                                rel_path,
                                target_label,
                                node.lineno,
                                "Forbidden `.copy()` allocation in callback path",
                            )
                        )
    return violations


def benchmark_callback(
    blocks: int = 2_000, block_frames: int = 128
) -> tuple[float, float, float, float]:
    sample_rate_hz = 48_000
    input_ring = RingBuffer(capacity_frames=96_000, channels=1)
    ai_ring = RingBuffer(capacity_frames=blocks * block_frames + 4_096, channels=2)
    stem_ring = RingBuffer(
        capacity_frames=blocks * block_frames + 4_096, channels=STEM_RECORDER_CHANNELS
    )
    sampler = DrumSampler.from_config(DrumConfig(), sample_rate_hz=sample_rate_hz)

    ai_preload = np.full((blocks * block_frames, 2), 0.05, dtype=np.float32)
    ai_ring.write(ai_preload)

    processor = BlockProcessor(
        input_ring,
        input_channel_index=-1,
        monitor_gain=0.9,
        drums_gain=0.8,
        drum_sampler=sampler,
        ai_gain=0.7,
        ai_ring=ai_ring,
        stem_record_ring=stem_ring,
    )
    indata = np.full((block_frames, 2), 0.1, dtype=np.float32)
    outdata = np.zeros((block_frames, 2), dtype=np.float32)

    # Warmup 32 blocks
    for i in range(32):
        if i % 8 == 0:
            sampler.schedule(processor.frames_processed + 16, DrumPiece.KICK, 0.9)
            sampler.schedule(processor.frames_processed + 64, DrumPiece.CLOSED_HAT, 0.6)
        processor.process(indata, outdata)

    # Measure Python heap delta across 256 steady-state blocks
    for i in range(256):
        if i % 16 == 0:
            sampler.schedule(
                processor.frames_processed + i * block_frames + 8, DrumPiece.SNARE, 0.8
            )
    tracemalloc.start()
    snap_before = tracemalloc.take_snapshot()
    for _ in range(256):
        processor.process(indata, outdata)
    snap_after = tracemalloc.take_snapshot()
    tracemalloc.stop()
    stats_diff = snap_after.compare_to(snap_before, "lineno")
    engine_alloc_bytes = sum(
        max(0, s.size_diff)
        for s in stats_diff
        if "jammate/audio/" in str(s.traceback) or "jammate/drums/sampler.py" in str(s.traceback)
    )
    alloc_per_block = engine_alloc_bytes / 256.0

    # Latency benchmark across `blocks`
    durations_us = np.empty(blocks, dtype=np.float64)
    for b in range(blocks):
        if b % 12 == 0:
            sampler.schedule(processor.frames_processed + 24, DrumPiece.KICK, 0.85)
            sampler.schedule(processor.frames_processed + 88, DrumPiece.CLOSED_HAT, 0.55)
        t0 = time.perf_counter_ns()
        processor.process(indata, outdata)
        durations_us[b] = (time.perf_counter_ns() - t0) / 1_000.0

    if processor.errors != 0:
        raise RuntimeError(f"Callback recorded {processor.errors} errors: {processor.last_error}")

    mean_us = float(np.mean(durations_us))
    p99_us = float(np.percentile(durations_us, 99))
    max_us = float(np.max(durations_us))
    return mean_us, p99_us, max_us, alloc_per_block


def run_audit(blocks: int = 2_000, budget_us: float = MEAN_BUDGET_US) -> CallbackAuditReport:
    violations = audit_callback_ast(REPO_ROOT)
    mean_us, p99_us, max_us, alloc_per_block = benchmark_callback(blocks=blocks)
    ok = (
        len(violations) == 0
        and mean_us <= budget_us
        and alloc_per_block <= MAX_RETAINED_BYTES_PER_BLOCK
    )
    return CallbackAuditReport(
        ok=ok,
        violations=violations,
        blocks_benchmarked=blocks,
        mean_us=round(mean_us, 2),
        p99_us=round(p99_us, 2),
        max_us=round(max_us, 2),
        budget_us=budget_us,
        heap_alloc_bytes_per_block=round(alloc_per_block, 2),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit JamMate realtime audio callback safety.")
    parser.add_argument("--blocks", type=int, default=2_000, help="Number of 128-frame blocks.")
    parser.add_argument(
        "--budget-us",
        type=float,
        default=MEAN_BUDGET_US,
        help=f"Mean callback execution budget in microseconds (default: {MEAN_BUDGET_US:.0f}).",
    )
    parser.add_argument("--json", action="store_true", help="Print JSON report.")
    args = parser.parse_args(argv)

    report = run_audit(blocks=args.blocks, budget_us=args.budget_us)
    if args.json:
        print(json.dumps(asdict(report), indent=2))
    else:
        status = "PASS" if report.ok else "FAIL"
        print(
            f"[{status}] Realtime Callback Audit "
            f"({report.blocks_benchmarked} blocks @ 128 frames / 48 kHz):"
        )
        print(
            f"  AST violations: {len(report.violations)} | "
            f"Heap allocs/block: {report.heap_alloc_bytes_per_block:.1f} B"
        )
        print(
            f"  Latency: mean {report.mean_us:.1f} us (budget <= {report.budget_us:.0f} us, "
            f"period {BLOCK_BUDGET_US:.1f} us), p99 {report.p99_us:.1f} us, "
            f"max {report.max_us:.1f} us"
        )
        for v in report.violations:
            print(f"  - {v.file}:{v.line} [{v.target}]: {v.detail}", file=sys.stderr)
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
