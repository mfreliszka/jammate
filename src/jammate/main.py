"""Command-line entry point (`uv run jammate`)."""

import argparse
import logging
import sys
from collections.abc import Sequence

from pydantic import ValidationError

from jammate.ai.model_manager import format_model_status, inspect_model_assets
from jammate.audio.devices import (
    AudioDevice,
    DeviceKind,
    DeviceResolutionError,
    format_device_list,
    query_inventory,
    resolve_device,
    supports_settings,
)
from jammate.config import (
    ACCOMPANIMENT_BACKEND_LABELS,
    INSTRUMENT_PITCH_RANGES_HZ,
    METER_BEATS_PER_BAR,
    MODEL_SIZE_LABELS,
    AccompanimentConfig,
    AnalysisConfig,
    AudioConfig,
    BeatClockConfig,
    JamMateConfig,
    MidiConfig,
    RecordingConfig,
)
from jammate.headless import run_headless
from jammate.midi.input import (
    MidiDeviceResolutionError,
    format_midi_device_list,
    list_midi_inputs,
    resolve_midi_input,
)
from jammate.ui.main_window import run_gui

logger = logging.getLogger(__name__)

LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be 1 or more, got {value}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jammate",
        description="Start playing. Your band joins in.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="run the jam engine from the terminal without the GUI",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="list available audio input and output devices and exit",
    )
    parser.add_argument(
        "--list-midi",
        action="store_true",
        help="list available MIDI input devices and exit",
    )
    parser.add_argument(
        "--check-models",
        action="store_true",
        help="verify Magenta RT2 model and resource files in MAGENTA_HOME and exit",
    )
    parser.add_argument(
        "--input",
        metavar="NAME",
        help="input device name or unique substring (default: system default input)",
    )
    parser.add_argument(
        "--output",
        metavar="NAME",
        help="output device name or unique substring (default: system default output)",
    )
    parser.add_argument(
        "--midi-input",
        metavar="NAME",
        help="optional MIDI keyboard input port name or unique substring",
    )
    parser.add_argument(
        "--input-channel",
        type=_positive_int,
        metavar="N",
        help="input channel carrying the instrument, 1 = first input (default: 1)",
    )
    parser.add_argument(
        "--monitor-gain",
        type=float,
        metavar="GAIN",
        help=(
            "linear gain of the instrument in the output, 0 to 4; use 0 with an interface's "
            f"direct monitoring (default: {AudioConfig().monitor_gain})"
        ),
    )
    parser.add_argument(
        "--block-size",
        type=int,
        metavar="FRAMES",
        help=f"audio block size in frames (default: {AudioConfig().block_size_frames})",
    )
    parser.add_argument(
        "--instrument",
        choices=sorted(INSTRUMENT_PITCH_RANGES_HZ),
        help=(
            "instrument plugged in; selects the pitch range "
            f"(default: {AnalysisConfig().instrument})"
        ),
    )
    parser.add_argument(
        "--bpm",
        type=float,
        metavar="BPM",
        help="lock tempo to BPM manually, bypassing tempo estimation",
    )
    parser.add_argument(
        "--meter",
        choices=list(METER_BEATS_PER_BAR),
        help=f"time signature meter (default: {BeatClockConfig().meter})",
    )
    parser.add_argument(
        "--key",
        metavar="KEY",
        help="lock tonal center manually (e.g. 'E minor', 'C major', 'A minor')",
    )
    parser.add_argument(
        "--ai-backend",
        choices=list(ACCOMPANIMENT_BACKEND_LABELS),
        help=(
            "accompaniment backend: hybrid (Groove + Magenta RT2), groove (zero-setup "
            f"physical modeling), or mrt2 (pure neural) (default: {AccompanimentConfig().backend})"
        ),
    )
    parser.add_argument(
        "--model-size",
        choices=list(MODEL_SIZE_LABELS),
        help=(
            "AI accompaniment model quality: mrt2_base (standard) or mrt2_small "
            f"(legacy low-memory) (default: {AccompanimentConfig().model_size})"
        ),
    )
    parser.add_argument(
        "--record-stems",
        action="store_true",
        help="record 4 frame-aligned WAV stems (bass, drums, ai_guitar, master)",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="logging verbosity (default: INFO)",
    )
    return parser


def build_config(args: argparse.Namespace) -> JamMateConfig:
    """Build the validated configuration from defaults plus command-line overrides."""
    audio_overrides: dict[str, object] = {
        "input_device_name": args.input,
        "output_device_name": args.output,
    }
    if args.input_channel is not None:
        # Channels are numbered from 1 on the command line, as on the interface.
        audio_overrides["input_channel_index"] = args.input_channel - 1
    if args.monitor_gain is not None:
        audio_overrides["monitor_gain"] = args.monitor_gain
    if args.block_size is not None:
        # An explicitly requested block size must never fall back to a smaller one.
        audio_overrides["block_size_frames"] = args.block_size
        audio_overrides["fallback_block_size_frames"] = max(
            args.block_size, AudioConfig().fallback_block_size_frames
        )
    midi_overrides: dict[str, object] = {}
    if getattr(args, "midi_input", None) is not None:
        midi_overrides["input_device_name"] = args.midi_input
    analysis_overrides: dict[str, object] = {}
    if args.instrument is not None:
        analysis_overrides["instrument"] = args.instrument
    if args.bpm is not None:
        analysis_overrides["tempo"] = {"manual_bpm": args.bpm}
    if getattr(args, "key", None) is not None:
        analysis_overrides["key"] = {"manual_key": args.key}
    beat_clock_overrides: dict[str, object] = {}
    if getattr(args, "meter", None) is not None:
        beat_clock_overrides["meter"] = args.meter
    ai_overrides: dict[str, object] = {}
    if getattr(args, "ai_backend", None) is not None:
        ai_overrides["backend"] = args.ai_backend
    if getattr(args, "model_size", None) is not None:
        ai_overrides["model_size"] = args.model_size
    recording_overrides: dict[str, object] = {}
    if getattr(args, "record_stems", False):
        recording_overrides["enabled"] = True
        recording_overrides["record_stems"] = True
    return JamMateConfig(
        audio=AudioConfig.model_validate(audio_overrides),
        midi=MidiConfig.model_validate(midi_overrides),
        analysis=AnalysisConfig.model_validate(analysis_overrides),
        beat_clock=BeatClockConfig.model_validate(beat_clock_overrides),
        ai=AccompanimentConfig.model_validate(ai_overrides),
        recording=RecordingConfig.model_validate(recording_overrides),
    )


def configure_logging(level_name: str) -> None:
    logging.basicConfig(level=level_name, format=LOG_FORMAT)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)

    try:
        config = build_config(args)
    except ValidationError as exc:
        details = "; ".join(
            f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
            for error in exc.errors()
        )
        parser.error(f"invalid configuration: {details}")

    logger.debug("Configuration: %s", config.model_dump())

    if args.list_devices:
        return list_devices(config)
    if getattr(args, "list_midi", False):
        return list_midi(config)
    if getattr(args, "check_models", False):
        return check_models(config)
    if args.headless:
        return run_headless(config)
    return run_gui(config)


def check_models(config: JamMateConfig) -> int:
    """Inspect MAGENTA_HOME for the configured model_size and print status."""
    report = inspect_model_assets(model_size=config.ai.model_size)
    print(format_model_status(report))
    return 0 if report.is_ready else 1


def list_devices(config: JamMateConfig) -> int:
    """Print the device table and the devices that --input/--output would select."""
    inventory = query_inventory()
    sample_rate_hz = config.audio.sample_rate_hz

    def is_rate_supported(device: AudioDevice, kind: DeviceKind) -> bool:
        channels = 1 if kind == "input" else min(2, device.max_output_channels)
        return supports_settings(device, kind, sample_rate_hz, channels)

    print(format_device_list(inventory, sample_rate_hz, is_rate_supported))
    print()

    exit_code = 0
    selections: tuple[tuple[DeviceKind, str | None], ...] = (
        ("input", config.audio.input_device_name),
        ("output", config.audio.output_device_name),
    )
    for kind, query in selections:
        try:
            device = resolve_device(inventory, kind, query)
        except DeviceResolutionError as exc:
            print(f"Selected {kind}: error: {exc}", file=sys.stderr)
            exit_code = 1
        else:
            print(f"Selected {kind}: {device.name}")
    return exit_code


def list_midi(config: JamMateConfig) -> int:
    """Print available MIDI input ports and what `--midi-input` selects."""
    ports = list_midi_inputs()
    query = config.midi.input_device_name
    selected: str | None = None
    exit_code = 0
    if query is not None:
        try:
            selected = resolve_midi_input(query, ports)
        except MidiDeviceResolutionError as exc:
            print(format_midi_device_list(ports))
            print()
            print(f"Selected MIDI input: error: {exc}", file=sys.stderr)
            return 1
    print(format_midi_device_list(ports, selected))
    if selected is not None:
        print()
        print(f"Selected MIDI input: {selected}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
