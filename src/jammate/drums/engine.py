"""Look-ahead drum scheduler, decision state machine and worker thread.

Separates musical decisions (`DrummerController`) from sample-frame scheduling
(`DrumStepScheduler`) and audio rendering (`DrumSampler`):

- `DrummerController` is a pure state machine over `MusicalState` snapshots:
  `LISTENING -> WAITING_FOR_BAR -> PLAYING -> HOLDING -> STOPPED`.
- `DrumStepScheduler` converts upcoming 16-step bar positions into exact stream sample frames via
  `BeatClockSnapshot` and pushes each hit into `DrumEventRing` at most once.
"""

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from jammate.config import DrumConfig
from jammate.drums.adaptive import AccentTracker, adapt_pattern_to_accents
from jammate.drums.humanize import Humanizer
from jammate.drums.patterns import (
    INTENSITY_TIERS,
    STYLE_FAMILIES,
    DrumPattern,
    IntensityTier,
    StepHit,
    StyleFamily,
    get_fill_pattern,
    get_pattern,
    step_beat_offset,
    steps_per_bar_for_beats,
)
from jammate.drums.sampler import DrumEvent, DrumEventRing, DrumPiece
from jammate.music.beat_clock import BeatClock, BeatClockSnapshot, beat_to_frame
from jammate.music.director import BandDirective
from jammate.music.events import MusicalEvent, OnsetEvent, SampleFrame, seconds_to_frames
from jammate.music.state import MusicalState

logger = logging.getLogger(__name__)


class DrummerState(StrEnum):
    """Lifecycle states of the virtual drummer."""

    LISTENING = "listening"
    WAITING_FOR_BAR = "waiting_for_bar"
    PLAYING = "playing"
    HOLDING = "holding"
    STOPPED = "stopped"


@dataclass(frozen=True)
class DrummerDecision:
    """Decision output of `DrummerController.update` for the current `MusicalState`."""

    state: DrummerState
    style: StyleFamily
    tier: IntensityTier
    entry_bar: int | None
    pattern: DrumPattern | None
    is_fill: bool
    crash_on_downbeat: bool


def select_intensity_tier(
    intensity: float,
    current_tier: IntensityTier,
    config: DrumConfig,
) -> IntensityTier:
    """Map `intensity` (`0.0..1.0`) to a tier with hysteresis around `current_tier`."""
    low_mid = config.low_mid_intensity_threshold
    mid_high = config.mid_high_intensity_threshold
    hyst = config.intensity_hysteresis

    if current_tier == "low":
        if intensity >= mid_high + hyst:
            return "high"
        if intensity >= low_mid + hyst:
            return "mid"
        return "low"
    if current_tier == "mid":
        if intensity < low_mid - hyst:
            return "low"
        if intensity >= mid_high + hyst:
            return "high"
        return "mid"
    # current_tier == "high"
    if intensity < low_mid - hyst:
        return "low"
    if intensity < mid_high - hyst:
        return "mid"
    return "high"


class DrummerController:
    """Musical decision state machine for the virtual drummer.

    Transitions:
    - `LISTENING -> WAITING_FOR_BAR`: once `tempo_locked` holds, `tempo_confidence >= threshold`,
      and `user_is_playing` is True, schedules entry for `bar + 1`.
    - `WAITING_FOR_BAR -> PLAYING`: on reaching `entry_bar`, enters with a crash on beat 1.
    - `PLAYING`: updates intensity tier with hysteresis at bar boundaries only, plays a fill every
      `fill_every_bars` bars, and monitors silence:
      - `< silence_hold_bars` (e.g. 1 beat): stays in `PLAYING`;
      - `>= silence_hold_bars` (2 bars): transitions to `HOLDING` (plays lighter `low` pattern);
      - `>= silence_stop_bars` (8 bars): transitions to `STOPPED`.
    - `HOLDING -> PLAYING`: immediately when the player resumes (`user_is_playing` becomes True).
    - `HOLDING -> STOPPED`: when silence reaches `silence_stop_bars`.
    - `STOPPED -> WAITING_FOR_BAR`: when the player resumes with locked tempo, re-enters on the
      next bar boundary with a crash.
    """

    def __init__(
        self,
        config: DrumConfig,
        *,
        beats_per_bar: int = 4,
        manual_bpm_active: bool = False,
    ) -> None:
        self._config = config
        self._beats_per_bar = beats_per_bar
        self._manual_bpm_active = manual_bpm_active
        self._style: StyleFamily = config.style
        self._fill_every_bars: int = config.fill_every_bars
        self._state: DrummerState = (
            DrummerState.PLAYING if manual_bpm_active else DrummerState.LISTENING
        )
        self._active_tier: IntensityTier = "mid"
        self._pending_tier: IntensityTier = "mid"
        self._entry_bar: int | None = 1 if manual_bpm_active else None
        self._last_bar: int | None = 1 if manual_bpm_active else None
        self._silent_since_bar_pos: float | None = None
        self._manual_seen_playing: bool = False
        self._crash_bars: set[int] = {1} if manual_bpm_active else set()
        self._forced_fill_bars: set[int] = set()
        self.accent_tracker = AccentTracker(
            steps_per_bar=steps_per_bar_for_beats(beats_per_bar),
            window_bars=config.accent_window_bars,
            decay=config.accent_decay,
        )

    @property
    def beats_per_bar(self) -> int:
        return self._beats_per_bar

    def set_beats_per_bar(self, beats_per_bar: int) -> None:
        """Update `beats_per_bar` (`4`, `3`, or `6`) and sync the accent grid resolution."""
        if beats_per_bar < 1:
            raise ValueError(f"beats_per_bar must be >= 1, got {beats_per_bar}")
        self._beats_per_bar = int(beats_per_bar)
        self.accent_tracker.set_steps_per_bar(steps_per_bar_for_beats(self._beats_per_bar))

    @property
    def manual_bpm_active(self) -> bool:
        return self._manual_bpm_active

    def set_manual_bpm_active(self, active: bool) -> None:
        """Enable or disable manual BPM mode."""
        self._manual_bpm_active = bool(active)
        self._manual_seen_playing = False
        if self._manual_bpm_active and self._state in (
            DrummerState.LISTENING,
            DrummerState.STOPPED,
        ):
            self._state = DrummerState.PLAYING
            if self._entry_bar is None:
                self._entry_bar = 1
            if self._last_bar is None:
                self._last_bar = 1
            self._crash_bars.add(self._entry_bar)

    @property
    def state(self) -> DrummerState:
        return self._state

    @property
    def style(self) -> StyleFamily:
        return self._style

    def set_style(self, style: StyleFamily) -> None:
        self._style = style

    @property
    def fill_every_bars(self) -> int:
        return self._fill_every_bars

    def set_fill_every_bars(self, bars: int) -> None:
        if bars < 1:
            raise ValueError("fill_every_bars must be >= 1")
        self._fill_every_bars = int(bars)

    @property
    def active_tier(self) -> IntensityTier:
        return self._active_tier

    def set_tier(self, tier: IntensityTier) -> None:
        self._active_tier = tier
        self._pending_tier = tier

    @property
    def entry_bar(self) -> int | None:
        return self._entry_bar

    @property
    def crash_bars(self) -> frozenset[int]:
        return frozenset(self._crash_bars)

    @property
    def accent_profile(self) -> tuple[float, ...]:
        return self.accent_tracker.accent_profile

    def record_onset(self, onset: OnsetEvent, clock: BeatClockSnapshot | None) -> None:
        self.accent_tracker.record_onset(onset, clock)

    def handle_event(self, event: MusicalEvent, clock: BeatClockSnapshot | None) -> None:
        self.accent_tracker.handle_event(event, clock)

    def apply_directive(
        self,
        directive: BandDirective,
        current_bar: int | None = None,
    ) -> None:
        """Apply a `BandDirective` from `BandDirector`."""
        if (
            directive.recalled_accent_mask is not None
            and len(directive.recalled_accent_mask) == self.accent_tracker.steps_per_bar
        ):
            self.accent_tracker.set_accent_profile(directive.recalled_accent_mask)
        if directive.recalled_pattern_id is not None:
            pat_id = directive.recalled_pattern_id
            for meter_suffix in ("_3_4", "_6_8"):
                if pat_id.endswith(meter_suffix):
                    pat_id = pat_id[: -len(meter_suffix)]
                    break
            for candidate_tier in INTENSITY_TIERS:
                suffix = f"_{candidate_tier}"
                if pat_id.endswith(suffix):
                    style_prefix = pat_id[: -len(suffix)]
                    if style_prefix in STYLE_FAMILIES:
                        self._style = style_prefix  # type: ignore[assignment]
                    self._active_tier = candidate_tier
                    self._pending_tier = candidate_tier
                    break
        if current_bar is not None and current_bar >= 1:
            if directive.trigger_crash_now:
                self._crash_bars.add(current_bar)
            if directive.trigger_fill_now and directive.drum_role == "fill":
                self._forced_fill_bars.add(current_bar)

    def reset(self) -> None:
        self._state = DrummerState.PLAYING if self._manual_bpm_active else DrummerState.LISTENING
        self._active_tier = "mid"
        self._pending_tier = "mid"
        self._entry_bar = 1 if self._manual_bpm_active else None
        self._last_bar = 1 if self._manual_bpm_active else None
        self._silent_since_bar_pos = None
        self._manual_seen_playing = False
        self._crash_bars = {1} if self._manual_bpm_active else set()
        self._forced_fill_bars.clear()
        self.accent_tracker.reset()

    def update(self, musical_state: MusicalState) -> DrummerDecision:
        """Advance the decision state machine from `musical_state` and return a decision."""
        if self._manual_bpm_active:
            if musical_state.user_is_playing:
                self._manual_seen_playing = True
            if (
                not self._manual_seen_playing
                or musical_state.bar is None
                or musical_state.beat is None
            ):
                bar = musical_state.bar or 1
                self._update_tier(musical_state.intensity, bar)
                return self._decision_for_bar(bar)

        if (
            (not musical_state.tempo_locked and not self._manual_bpm_active)
            or musical_state.bar is None
            or musical_state.beat is None
        ):
            self._state = DrummerState.LISTENING
            self._entry_bar = None
            self._last_bar = None
            self._silent_since_bar_pos = None
            return self._decision_for_bar(musical_state.bar)

        bar = musical_state.bar
        beat = musical_state.beat
        phase = musical_state.beat_phase or 0.0
        bar_pos = (bar - 1) + ((beat - 1) + phase) / self._beats_per_bar
        ready_to_enter = (
            self._manual_bpm_active
            or (
                musical_state.tempo_locked
                and musical_state.tempo_confidence >= self._config.entry_tempo_confidence
            )
        ) and musical_state.user_is_playing

        if self._state == DrummerState.LISTENING:
            if ready_to_enter:
                self._arm_entry(bar, musical_state.intensity)

        elif self._state == DrummerState.WAITING_FOR_BAR:
            if self._entry_bar is not None and bar >= self._entry_bar:
                self._state = DrummerState.PLAYING
                self._last_bar = bar
                self._silent_since_bar_pos = None if musical_state.user_is_playing else bar_pos

        elif self._state == DrummerState.PLAYING:
            self._update_tier(musical_state.intensity, bar)
            if musical_state.user_is_playing:
                self._silent_since_bar_pos = None
            else:
                if self._silent_since_bar_pos is None:
                    self._silent_since_bar_pos = bar_pos
                silent_bars = bar_pos - self._silent_since_bar_pos
                if silent_bars >= self._config.silence_stop_bars:
                    self._state = DrummerState.STOPPED
                elif silent_bars >= self._config.silence_hold_bars:
                    self._state = DrummerState.HOLDING

        elif self._state == DrummerState.HOLDING:
            self._update_tier(musical_state.intensity, bar)
            if musical_state.user_is_playing:
                self._silent_since_bar_pos = None
                self._state = DrummerState.PLAYING
            else:
                if self._silent_since_bar_pos is None:
                    self._silent_since_bar_pos = bar_pos
                silent_bars = bar_pos - self._silent_since_bar_pos
                if silent_bars >= self._config.silence_stop_bars:
                    self._state = DrummerState.STOPPED

        elif self._state == DrummerState.STOPPED and ready_to_enter:
            self._arm_entry(bar, musical_state.intensity)

        return self._decision_for_bar(bar)

    def pattern_for_bar(self, bar: int) -> DrumPattern | None:
        """Return the pattern to schedule for `bar` (1-based), or None when silent."""
        if bar < 1:
            return None
        if self._state in (DrummerState.LISTENING, DrummerState.STOPPED):
            return None
        if self._state == DrummerState.WAITING_FOR_BAR:
            if self._entry_bar is None or bar < self._entry_bar:
                return None
            return self._build_playing_pattern(bar, self._active_tier)
        if self._state == DrummerState.HOLDING:
            swing = self._config.blues_swing if self._style == "blues" else None
            return get_pattern(
                self._style,
                "low",
                swing=swing,
                beats_per_bar=self._beats_per_bar,
            )
        # PLAYING
        if self._entry_bar is not None and bar < self._entry_bar:
            return None
        return self._build_playing_pattern(bar, self._active_tier)

    def is_fill_bar(self, bar: int) -> bool:
        if self._state != DrummerState.PLAYING or self._entry_bar is None or bar < self._entry_bar:
            return False
        if bar in self._forced_fill_bars:
            return True
        bars_since_entry = bar - self._entry_bar + 1
        return bars_since_entry > 0 and bars_since_entry % self._fill_every_bars == 0

    def _arm_entry(self, current_bar: int, intensity: float) -> None:
        entry_bar = current_bar + 1
        initial_tier = select_intensity_tier(intensity, "mid", self._config)
        self._active_tier = initial_tier
        self._pending_tier = initial_tier
        self._entry_bar = entry_bar
        self._last_bar = current_bar
        self._silent_since_bar_pos = None
        self._crash_bars.add(entry_bar)
        self._state = DrummerState.WAITING_FOR_BAR
        logger.info(
            "Drummer armed to enter on bar %d (tier=%s, style=%s).",
            entry_bar,
            initial_tier,
            self._style,
        )

    def _update_tier(self, intensity: float, bar: int) -> None:
        self._pending_tier = select_intensity_tier(intensity, self._pending_tier, self._config)
        if self._last_bar is None or bar > self._last_bar:
            self._active_tier = self._pending_tier
            self._last_bar = bar

    def _build_playing_pattern(self, bar: int, tier: IntensityTier) -> DrumPattern:
        swing = self._config.blues_swing if self._style == "blues" else None
        base = get_pattern(
            self._style,
            tier,
            swing=swing,
            beats_per_bar=self._beats_per_bar,
        )
        if self._config.adaptive_accents_enabled:
            base = adapt_pattern_to_accents(base, self.accent_tracker.accent_profile, self._config)
        if self._entry_bar is not None and bar >= self._entry_bar:
            bars_since_entry = bar - self._entry_bar + 1
            if bar in self._forced_fill_bars or (
                bars_since_entry > 0 and bars_since_entry % self._fill_every_bars == 0
            ):
                return get_fill_pattern(
                    base,
                    swing=swing,
                    beats_per_bar=self._beats_per_bar,
                )
        return base

    def _decision_for_bar(self, bar: int | None) -> DrummerDecision:
        effective_tier: IntensityTier = (
            "low" if self._state == DrummerState.HOLDING else self._active_tier
        )
        pattern = (
            self.pattern_for_bar(bar)
            if bar is not None and self._state in (DrummerState.PLAYING, DrummerState.HOLDING)
            else None
        )
        is_fill = bar is not None and self.is_fill_bar(bar)
        crash = bar is not None and bar in self._crash_bars and pattern is not None
        return DrummerDecision(
            state=self._state,
            style=self._style,
            tier=effective_tier,
            entry_bar=self._entry_bar,
            pattern=pattern,
            is_fill=is_fill,
            crash_on_downbeat=crash,
        )


def step_to_frame(
    global_step: int,
    clock: BeatClockSnapshot,
    swing: float = 0.0,
) -> SampleFrame:
    """Convert global step (`bar_index * steps_per_bar + step_index`) to a stream frame."""
    if global_step < 0:
        raise ValueError(f"global_step must be >= 0, got {global_step}")
    steps_per_bar = steps_per_bar_for_beats(clock.beats_per_bar)
    bar_index = global_step // steps_per_bar
    step_index = global_step % steps_per_bar
    beat_offset = step_beat_offset(
        step_index,
        swing=swing,
        beats_per_bar=clock.beats_per_bar,
        steps_per_bar=steps_per_bar,
    )
    beat_zero_based = int(beat_offset)
    beat_phase = beat_offset - beat_zero_based
    return beat_to_frame(
        bar=bar_index + 1,
        beat=beat_zero_based + 1,
        beat_phase=beat_phase,
        anchor_frame=clock.anchor_frame,
        bpm=clock.bpm,
        sample_rate_hz=clock.sample_rate_hz,
        beats_per_bar=clock.beats_per_bar,
    )
