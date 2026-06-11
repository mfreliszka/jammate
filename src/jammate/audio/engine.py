"""Realtime audio engine: owns the PortAudio duplex stream and the per-block callback work.

`BlockProcessor` holds everything that runs on the PortAudio callback thread. It is plain NumPy so
tests can drive it without hardware. `AudioEngine` owns the stream lifecycle and runs on the
main thread.
"""

import logging
import math
import time
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Protocol, Self

import numpy as np
import sounddevice as sd

from jammate.audio.devices import AudioDevice, query_inventory, resolve_device
from jammate.audio.recorder import STEM_RECORDER_CHANNELS
from jammate.audio.ring_buffer import RingBuffer
from jammate.config import AudioConfig

logger = logging.getLogger(__name__)

MAX_RENDER_BLOCK_FRAMES = 4096
MAX_OUTPUT_CHANNELS = 2


class BlockRenderSource(Protocol):
    """Callback-safe audio source rendering into a preallocated output slice."""

    def render_block(self, out: np.ndarray, block_start_frame: int) -> None: ...


CALLBACK_TIMING_WINDOW_BLOCKS = 2048
# CoreAudio reports an input overflow on the first block(s) of every stream start. Xruns within
# this window are counted as `startup_xruns`, so they don't mask real dropouts.
STARTUP_SETTLE_SECONDS = 0.05


def soft_clip_inplace(samples: np.ndarray, threshold: float, scratch: np.ndarray) -> None:
    """Apply a C1-continuous soft-clip in place with zero allocations.

    Linear (exact identity) for `|x| <= threshold`; above `threshold`, excess is compressed via a
    smooth `tanh` knee approaching `±1.0`. `scratch` must be preallocated with the same shape as
    `samples`.
    """
    headroom = 1.0 - threshold
    np.clip(samples, -threshold, threshold, out=scratch)
    np.subtract(samples, scratch, out=samples)
    np.divide(samples, headroom, out=samples)
    np.tanh(samples, out=samples)
    np.multiply(samples, headroom, out=samples)
    np.add(scratch, samples, out=samples)


class AudioEngineError(RuntimeError):
    """The audio stream could not be opened or does not run with the requested settings."""


@dataclass(frozen=True)
class CallbackTiming:
    """Duration of the per-block work over the most recent blocks."""

    blocks_measured: int
    mean_seconds: float
    max_seconds: float


@dataclass(frozen=True)
class StreamInfo:
    """What the opened stream actually runs with (may differ from what was requested)."""

    sample_rate_hz: int
    block_size_frames: int
    input_channels: int
    output_channels: int
    input_latency_seconds: float
    output_latency_seconds: float

    @property
    def block_period_seconds(self) -> float:
        return self.block_size_frames / self.sample_rate_hz


@dataclass(frozen=True)
class EngineStats:
    frames_processed: int
    blocks_processed: int
    input_overflows: int
    output_underflows: int
    startup_xruns: int
    callback_errors: int
    callback_timing: CallbackTiming
    ai_underruns: int = 0


class BlockProcessor:
    """Work done for every audio block, on the PortAudio callback thread.

    Must stay non-blocking and allocation-free (root AGENTS.md realtime rules). Counters are
    written only here and read by other threads for diagnostics.
    """

    def __init__(
        self,
        input_ring: RingBuffer,
        input_channel_index: int,
        monitor_gain: float,
        timing_window_blocks: int = CALLBACK_TIMING_WINDOW_BLOCKS,
        *,
        monitor_muted: bool = False,
        drums_gain: float = 0.8,
        drums_muted: bool = False,
        drum_sampler: BlockRenderSource | None = None,
        ai_gain: float = 0.7,
        ai_muted: bool = False,
        ai_ring: RingBuffer | None = None,
        record_ring: RingBuffer | None = None,
        stem_record_ring: RingBuffer | None = None,
        soft_clip_threshold: float = 0.85,
        max_block_frames: int = MAX_RENDER_BLOCK_FRAMES,
    ) -> None:
        self.input_ring = input_ring
        self.input_channel_index = input_channel_index
        # Bus controls are set from other threads by plain assignment (atomic under the GIL).
        self.monitor_gain = monitor_gain
        self.monitor_muted = monitor_muted
        self.drums_gain = drums_gain
        self.drums_muted = drums_muted
        self.drum_sampler = drum_sampler
        self.ai_gain = ai_gain
        self.ai_gate_gain = 1.0
        self.ai_muted = ai_muted
        self.ai_ring = ai_ring
        self.record_ring = record_ring
        self.stem_record_ring = stem_record_ring
        self.soft_clip_threshold = soft_clip_threshold

        self.frames_processed = 0
        self.blocks_processed = 0
        self.input_overflows = 0
        self.output_underflows = 0
        self.startup_xruns = 0
        self.ai_underruns = 0
        self.errors = 0
        self._settle_until_block = 0
        self.last_error: Exception | None = None
        self._timing_window_blocks = timing_window_blocks
        self._durations_ns = np.zeros(timing_window_blocks, dtype=np.int64)
        self._input_mono_scratch = np.zeros((max_block_frames, 1), dtype=np.float32)
        self._bus_scratch = np.zeros((max_block_frames, MAX_OUTPUT_CHANNELS), dtype=np.float32)
        self._clip_scratch = np.zeros((max_block_frames, MAX_OUTPUT_CHANNELS), dtype=np.float32)
        self._stem_scratch = np.zeros((max_block_frames, STEM_RECORDER_CHANNELS), dtype=np.float32)

    def process(
        self,
        indata: np.ndarray,
        outdata: np.ndarray,
        input_overflow: bool = False,
        output_underflow: bool = False,
    ) -> None:
        """Handle one block: `indata` is `(frames, input_channels)`, `outdata` is written fully."""
        start_ns = time.perf_counter_ns()
        block_frames = outdata.shape[0]
        out_channels = outdata.shape[1]
        block_start_frame = self.frames_processed
        try:
            channel = self.input_channel_index
            in_channels = indata.shape[1]
            if channel < 0 and in_channels > 1:
                mono_buf = self._input_mono_scratch[:block_frames]
                np.copyto(mono_buf, indata[:, 0:1])
                for ch in range(1, in_channels):
                    np.add(mono_buf, indata[:, ch : ch + 1], out=mono_buf)
                bass = mono_buf
            else:
                safe_ch = 0 if channel < 0 else min(channel, in_channels - 1)
                bass = indata[:, safe_ch : safe_ch + 1]
            self.input_ring.write(bass)

            stem_ring = self.stem_record_ring
            stem_buf = self._stem_scratch[:block_frames] if stem_ring is not None else None

            # 1. Monitor bus: writes every output sample, replacing an explicit zero-fill.
            monitor_gain = 0.0 if self.monitor_muted else self.monitor_gain
            if monitor_gain == 0.0:
                outdata.fill(0.0)
                if stem_buf is not None:
                    stem_buf[:, 0:1].fill(0.0)
            else:
                np.multiply(bass, monitor_gain, out=outdata)
                if stem_buf is not None:
                    np.copyto(stem_buf[:, 0:1], outdata[:, 0:1])

            # 2. Drums bus: always advance the sampler so muted events never pile up in the ring.
            sampler = self.drum_sampler
            if sampler is not None:
                bus = self._bus_scratch[:block_frames, :out_channels]
                sampler.render_block(bus, block_start_frame)
                drums_gain = 0.0 if self.drums_muted else self.drums_gain
                if drums_gain > 0.0:
                    np.multiply(bus, drums_gain, out=bus)
                    np.add(outdata, bus, out=outdata)
                    if stem_buf is not None:
                        np.copyto(
                            stem_buf[:, 1:3],
                            bus[:, :2] if out_channels >= 2 else bus[:, :1],
                        )
                elif stem_buf is not None:
                    stem_buf[:, 1:3].fill(0.0)
            elif stem_buf is not None:
                stem_buf[:, 1:3].fill(0.0)

            # 3. AI accompaniment bus: consume from the AI ring when present.
            ai_ring = self.ai_ring
            ai_gate = self.ai_gate_gain
            if ai_ring is not None:
                ring_channels = ai_ring.channels
                ai_buf = self._bus_scratch[:block_frames, :ring_channels]
                read = ai_ring.read(ai_buf)
                if read.frame_count < block_frames:
                    ai_buf[read.frame_count :].fill(0.0)
                    if ai_gate > 0.0:
                        self.ai_underruns += 1
                ai_gain = 0.0 if self.ai_muted else (self.ai_gain * ai_gate)
                if ai_gain > 0.0 and read.frame_count > 0:
                    bus = ai_buf[:, :out_channels]
                    np.multiply(bus, ai_gain, out=bus)
                    np.add(outdata, bus, out=outdata)
                    if stem_buf is not None:
                        np.copyto(
                            stem_buf[:, 3:5],
                            bus[:, :2] if out_channels >= 2 else bus[:, :1],
                        )
                elif stem_buf is not None:
                    stem_buf[:, 3:5].fill(0.0)
            elif stem_buf is not None:
                stem_buf[:, 3:5].fill(0.0)

            # 4. Master safety soft-clip.
            clip_scratch = self._clip_scratch[:block_frames, :out_channels]
            soft_clip_inplace(outdata, self.soft_clip_threshold, clip_scratch)

            # 5. Master stereo recording tap & 7-channel stem tap.
            record_ring = self.record_ring
            if record_ring is not None:
                if out_channels == record_ring.channels:
                    record_ring.write(outdata)
                else:
                    rec_buf = self._bus_scratch[:block_frames, : record_ring.channels]
                    np.copyto(rec_buf, outdata[:, :1])
                    record_ring.write(rec_buf)

            if stem_ring is not None and stem_buf is not None:
                np.copyto(
                    stem_buf[:, 5:7],
                    outdata[:, :2] if out_channels >= 2 else outdata[:, :1],
                )
                stem_ring.write(stem_buf)
        except Exception as exc:
            # Never let an exception reach PortAudio; the main thread reports `errors`.
            outdata.fill(0.0)
            self.errors += 1
            self.last_error = exc

        self.frames_processed = block_start_frame + block_frames
        if input_overflow or output_underflow:
            if self.blocks_processed < self._settle_until_block:
                self.startup_xruns += 1
            else:
                self.input_overflows += input_overflow
                self.output_underflows += output_underflow
        slot = self.blocks_processed % self._timing_window_blocks
        self._durations_ns[slot] = time.perf_counter_ns() - start_ns
        self.blocks_processed += 1

    def begin_settling(self, block_count: int) -> None:
        """Treat xruns in the next `block_count` blocks as start-up transients.

        Call from the main thread while the stream is stopped.
        """
        self._settle_until_block = self.blocks_processed + block_count

    def timing(self) -> CallbackTiming:
        """Read the timing window (not on the callback thread). Values may be one block stale."""
        measured = min(self.blocks_processed, self._timing_window_blocks)
        if measured == 0:
            return CallbackTiming(0, 0.0, 0.0)
        durations_ns = self._durations_ns[:measured].copy()
        return CallbackTiming(
            blocks_measured=measured,
            mean_seconds=float(durations_ns.mean()) / 1e9,
            max_seconds=float(durations_ns.max()) / 1e9,
        )
