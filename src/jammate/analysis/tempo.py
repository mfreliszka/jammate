"""Tempo estimation and locking.

Runs on the analysis worker thread, once per onset; it never sees audio. Estimation is a pure
function of onset times in seconds (`estimate_tempo`), so tests drive it with synthetic onset
lists. `TempoTracker` adds the lock/unlock hysteresis and the gradual adaptation.

Estimation looks at the onsets of the last `window_seconds`. Their weights fall off with age
(`recency_seconds`), so the evidence rolls forward with the playing. For a grid of period p, it
measures two things:

- Alignment (`mean_resultants`). Every onset becomes a phase on a circle of circumference p. The
  alignment is the length of the onsets' weighted mean resultant, |sum w·exp(2πi·t/p)| / sum w:
  1 when all onsets sit on one grid of period p, near 0 when they spread around it. Squared, it
  is the sum over all pairs of onsets of w_i·w_j·cos(2π·Δt/p), so inter-onset intervals that are
  whole multiples of p raise it and the others lower it. The resultant's angle is the grid's
  phase.
- Fit (`grid_fit`). The weighted share of onsets within about `timing_tolerance_seconds` of that
  phased grid, minus the share that random onsets would reach: a fine grid is hit by chance, so
  it can score little. Its tolerance is absolute, like human timing errors. The alignment's is
  relative: an onset 77 ms off a 0.6 s grid still counts 0.7 there. So by alignment, a grid of
  three beats per bar fits a 3+3+2 riff almost as well as the real one; by fit it doesn't.

Candidates, with half/double normalization. A beat period B is scored by the summed fit of its
grid and of its 8th, 16th and 32nd subdivisions (B, B/2, B/4, B/8, down to MIN_PULSE_SECONDS).
Whichever of these the riff fills, its grid shows up in the sum; a period that fits only by
coincidence (3:2 against the played grid, say) gets little support at any level. Beats are scored
only within one octave around a reference tempo, so B never competes with 2B or B/2, which fit
8th-note playing equally well: the octave is the normalization. Before a lock the reference
is `preferred_bpm`, so 8th notes at 92 BPM read as 92, not 184. Once locked it is the locked
tempo, so a half-time passage can't halve it.

The best beat is interpolated between candidate steps: on the recorded riffs, within ±1 BPM. Its
`clarity` is the alignment at its best-filled level: 0.6-0.97 on the recorded riffs and chords.
A few random onsets always fit some grid, so `significance` (effective onset count x clarity
squared, the Rayleigh statistic) also says how many onsets back the estimate.
"""

import math
from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.special import erf

from jammate.config import AnalysisConfig, Instrument, TempoConfig
from jammate.music.events import OnsetEvent, SampleFrame, TempoUpdate, frames_to_seconds

STEPS_PER_OCTAVE = 144  # beat candidates 0.5% apart
EDGE_STEPS = 1  # a candidate past each end of the octave, so a peak at its edge interpolates
GRID_LEVELS = 3  # beat, 8th, and 16th subdivisions (uniform across 50-200 BPM, no cliff at 107 BPM)
_LEVEL_WEIGHTS = np.array([[1.0], [0.92], [0.68]], dtype=np.float64)
MIN_PULSE_SECONDS = (
    0.065  # 16ths at 230 BPM; keeps all 3 levels active across full 50-200 BPM range
)
MAX_ONSETS_PER_SECOND = 16  # bounds the onset history (onsets are at least 80 ms apart)
DOUBLE_TRIGGER_MAX_SECONDS = 0.115  # coalesce pick/fret-buzz double triggers in quarter/8th grooves
SEARCH_SILENCE_RESET_SECONDS = 2.5  # clear stale unlocked onset history after a playing pause
FAST_RIFF_IOI_THRESHOLD_SECONDS = 0.21  # >= ~4.8 attacks/s indicates fast 8th-note riff (143+ BPM)
SLOW_BALLAD_IOI_THRESHOLD_SECONDS = 0.72  # <= ~83 attacks/min indicates slow quarter-note pulse
CONSENSUS_MIN_ONSETS = 7  # sustained live playing fallback for syncopated/human-feel grooves
CONSENSUS_MIN_SPAN_SECONDS = 3.0
CONSENSUS_MIN_CLARITY = 0.48
CONSENSUS_MIN_SIGNIFICANCE = 4.0
CONSENSUS_AGREEMENT_PERCENT = 3.8
CONSENSUS_MIN_ESTIMATES = 5


@dataclass(frozen=True)
class TempoEstimate:
    bpm: float
    clarity: float  # 0-1: alignment of the onsets with the beat's grid at its best-filled level
    significance: float  # effective onset count x clarity squared


@dataclass(frozen=True)
class TempoState:
    """What the tracker currently believes. `bpm` is None until the first estimate."""

    bpm: float | None
    confidence: float
    locked: bool


def mean_resultants(
    onset_seconds: np.ndarray, weights: np.ndarray, periods_seconds: np.ndarray
) -> np.ndarray:
    """Per period, the weighted mean of exp(2πi·t/p) over the onsets. Its length is the grid
    alignment (0-1), its angle the grid's phase."""
    phases = np.exp(np.outer(2j * np.pi / periods_seconds, onset_seconds))
    return (phases @ weights) / np.sum(weights)


def grid_fit(
    onset_seconds: np.ndarray,
    weights: np.ndarray,
    periods_seconds: np.ndarray,
    resultants: np.ndarray,
    tolerance_seconds: float,
) -> np.ndarray:
    """Per period, the weighted share of onsets near the grid of that period, phased by
    `resultants` (from `mean_resultants`), beyond the share that random onsets would reach.
    Between 0 (no better than chance) and 1 minus that chance share."""
    grid_seconds = np.angle(resultants) / (2.0 * np.pi) * periods_seconds
    half_periods = periods_seconds[:, np.newaxis] / 2.0
    offsets = onset_seconds - grid_seconds[:, np.newaxis] + half_periods
    offsets = offsets % (2.0 * half_periods) - half_periods
    near = np.exp(-0.5 * (offsets / tolerance_seconds) ** 2) @ weights / np.sum(weights)
    # The expected `near` of an onset at a random position.
    chance = (
        math.sqrt(2.0 * math.pi)
        * tolerance_seconds
        / periods_seconds
        * erf(periods_seconds / (2.0 * math.sqrt(2.0) * tolerance_seconds))
    )
    return np.maximum(near - chance, 0.0)


def phrase_period_fit(
    recent: np.ndarray,
    weights: np.ndarray,
    beats_seconds: np.ndarray,
    *,
    beats_per_bar: int = 4,
    tolerance_seconds: float = 0.045,
) -> np.ndarray:
    """Measure how strongly onsets repeat at 1-bar (`beats_per_bar * B`) and 2-bar lags beyond
    Poisson chance. Disambiguates sparse syncopated 4/4 riffs from 3:2 (6/4) and 7:8/9:8 aliases."""
    n = len(recent)
    span = float(recent[-1] - recent[0]) if n >= 2 else 0.0
    bar_periods = beats_per_bar * beats_seconds
    # Only activate bar-cycle scoring once the window spans at least one full bar of EVERY
    # candidate in the octave, so faster candidates never gain an unfair advantage early on.
    if n < 5 or span < float(np.max(bar_periods)) + 2.0 * tolerance_seconds:
        return np.zeros_like(beats_seconds)

    diffs_matrix = recent[:, np.newaxis] - recent[np.newaxis, :]
    lower_diffs = np.where(np.tril(np.ones((n, n), dtype=bool), k=-1), diffs_matrix, np.inf)
    rate = (n - 1) / max(span, 1e-3)

    best_excess = np.zeros_like(beats_seconds)
    for mult, mult_weight in ((1.0, 1.0), (2.0, 0.75)):
        lag = mult * bar_periods
        if span < float(np.max(lag)) + 2.0 * tolerance_seconds:
            continue
        tol = np.maximum(tolerance_seconds, 0.022 * lag)
        eligible = (recent[np.newaxis, :] - recent[0]) >= (
            lag[:, np.newaxis] - 2.0 * tol[:, np.newaxis]
        )
        elig_weights = eligible * weights[np.newaxis, :]
        w_sum = elig_weights.sum(axis=1)
        valid = (w_sum > 0.0) & (eligible.sum(axis=1) >= 3)
        if not np.any(valid):
            continue

        lag_valid = lag[valid][:, np.newaxis, np.newaxis]
        min_err = np.min(np.abs(lower_diffs[np.newaxis, :, :] - lag_valid), axis=2)
        tol_valid = tol[valid][:, np.newaxis]
        matched = np.exp(-0.5 * (min_err / tol_valid) ** 2)
        near_share = (matched * elig_weights[valid]).sum(axis=1) / w_sum[valid]
        chance = 1.0 - np.exp(-math.sqrt(2.0 * math.pi) * tol[valid] * rate)

        excess = np.zeros_like(beats_seconds)
        excess[valid] = mult_weight * np.maximum(near_share - chance, 0.0)
        best_excess = np.maximum(best_excess, excess)
    return best_excess


def _resolve_tempo_octave(
    bpm: float,
    recent: np.ndarray,
    weights: np.ndarray,
    diffs: np.ndarray,
    med_ioi: float,
    config: TempoConfig,
) -> float:
    """Resolve half/double tempo ambiguity using inter-onset interval pulse evidence.

    Used while searching (unlocked) so fast rock/metal riffs (`145-190 BPM`) never get trapped at
    half speed (`72-95 BPM`) and slow ballads (`60-80 BPM`) played as sparse quarter notes never
    double-time into `120-160 BPM`.
    """
    double_bpm = 2.0 * bpm
    if bpm < 100.0 and double_bpm <= config.max_bpm:
        p75_ioi = float(np.percentile(diffs, 75))
        # 1. Fast steady 8th-note riff (168-200 BPM): both median and 75th-percentile IOI are fast
        #    (<= ~0.20 s, distinguishing genuine 170-200 BPM 8ths from 85-95 BPM 16th-note gallops
        #    whose p75 IOI is ~0.34 s).
        if p75_ioi <= FAST_RIFF_IOI_THRESHOLD_SECONDS:
            eighth_period = np.array([30.0 / double_bpm], dtype=np.float64)
            res = mean_resultants(recent, weights, eighth_period)
            if float(np.abs(res[0])) >= config.min_clarity:
                return double_bpm

    # 2. Slow ballad check: sparse quarter-note attacks (<= ~83/min) that landed above 135 BPM
    #    have their true beat at 0.5x BPM when median IOI matches 60/half_bpm directly.
    half_bpm = 0.5 * bpm
    if bpm > 135.0 and half_bpm >= config.min_bpm and med_ioi >= SLOW_BALLAD_IOI_THRESHOLD_SECONDS:
        half_beat_s = 60.0 / half_bpm
        if abs(med_ioi / half_beat_s - 1.0) <= 0.15:
            periods = np.array([half_beat_s, 60.0 / bpm], dtype=np.float64)
            res = mean_resultants(recent, weights, periods)
            fits = grid_fit(recent, weights, periods, res, config.timing_tolerance_seconds)
            if float(fits[0]) > float(fits[1]) and float(np.abs(res[0])) >= config.min_clarity:
                return half_bpm

    return bpm


def estimate_tempo(
    onset_seconds: np.ndarray,
    reference_bpm: float,
    config: TempoConfig,
    *,
    resolve_octave: bool = False,
    beats_per_bar: int | None = None,
    inertia_bpm: float | None = None,
) -> TempoEstimate | None:
    """The tempo of `onset_seconds` (ascending; the last one is now) in the octave around
    `reference_bpm`, or None while the recent onsets are too few or too sparse to show a pulse.
    See the module docstring."""
    now_seconds = onset_seconds[-1]
    recent = onset_seconds[onset_seconds > now_seconds - config.window_seconds] - now_seconds
    if len(recent) < config.min_onsets:
        return None
    diffs = np.diff(recent)
    med_ioi = float(np.median(diffs))
    if med_ioi >= 0.42:
        short_count = int(np.sum(diffs < DOUBLE_TRIGGER_MAX_SECONDS))
        if 0 < short_count <= 2:
            dedup = [float(recent[0])]
            for t in recent[1:]:
                if float(t) - dedup[-1] >= DOUBLE_TRIGGER_MAX_SECONDS:
                    dedup.append(float(t))
            if len(dedup) >= config.min_onsets:
                recent = np.asarray(dedup, dtype=float)
                diffs = np.diff(recent)
                med_ioi = float(np.median(diffs))
    if med_ioi > config.max_median_interval_seconds:
        return None
    weights = np.exp(recent / config.recency_seconds)

    # Keep the whole octave inside min_bpm-max_bpm.
    reference_bpm = min(
        max(reference_bpm, config.min_bpm * math.sqrt(2)), config.max_bpm / math.sqrt(2)
    )
    half = STEPS_PER_OCTAVE // 2 + EDGE_STEPS
    beats_seconds = 60.0 / reference_bpm * 2.0 ** (np.arange(-half, half + 1) / STEPS_PER_OCTAVE)
    periods_seconds = beats_seconds / (2.0 ** np.arange(GRID_LEVELS))[:, np.newaxis]
    usable = periods_seconds >= MIN_PULSE_SECONDS
    periods = periods_seconds[usable]
    resultants = mean_resultants(recent, weights, periods)
    alignment = np.zeros(periods_seconds.shape)
    alignment[usable] = np.abs(resultants)
    fit = np.zeros(periods_seconds.shape)
    fit[usable] = grid_fit(recent, weights, periods, resultants, config.timing_tolerance_seconds)
    grid_score = (fit * _LEVEL_WEIGHTS).sum(axis=0)

    bpb = config.beats_per_bar if beats_per_bar is None else max(1, int(beats_per_bar))
    bar_fit = phrase_period_fit(recent, weights, beats_seconds, beats_per_bar=bpb)
    combined_score = grid_score + 1.85 * bar_fit

    selection_score = combined_score
    if inertia_bpm is not None and inertia_bpm > 0.0:
        cand_bpms = 60.0 / beats_seconds
        prior = np.exp(-0.5 * (np.log2(cand_bpms / inertia_bpm) / 0.16) ** 2)
        selection_score = combined_score * (0.85 + 0.15 * prior)

    # The edge candidates only serve the interpolation, so the result stays in the octave.
    coarse_best = EDGE_STEPS + int(np.argmax(selection_score[EDGE_STEPS:-EDGE_STEPS]))
    best = coarse_best
    interp_curve = combined_score
    if grid_score[coarse_best] > 0.25 * float(np.max(grid_score)):
        lo = max(EDGE_STEPS, coarse_best - 2)
        hi = min(len(grid_score) - EDGE_STEPS - 1, coarse_best + 2)
        local_idx = lo + int(np.argmax(grid_score[lo : hi + 1]))
        if grid_score[local_idx] >= 0.90 * grid_score[coarse_best]:
            best = local_idx
            interp_curve = grid_score

    offset_steps = _parabolic_peak(
        interp_curve[best - 1], interp_curve[best], interp_curve[best + 1]
    )
    beat_seconds = beats_seconds[best] * 2.0 ** (offset_steps / STEPS_PER_OCTAVE)
    bpm = min(max(60.0 / beat_seconds, config.min_bpm), config.max_bpm)
    clarity = float(max(alignment[:, best].max(), min(0.98, float(bar_fit[best]) * 1.35)))
    if resolve_octave:
        resolved_bpm = _resolve_tempo_octave(bpm, recent, weights, diffs, med_ioi, config)
        if resolved_bpm != bpm:
            bpm = resolved_bpm
            resolved_periods = (60.0 / bpm) / (2.0 ** np.arange(GRID_LEVELS))
            resolved_usable = resolved_periods[resolved_periods >= MIN_PULSE_SECONDS]
            if resolved_usable.size > 0:
                clarity = float(np.max(np.abs(mean_resultants(recent, weights, resolved_usable))))
    effective_onsets = float(np.sum(weights) ** 2 / np.sum(weights * weights))
    return TempoEstimate(bpm=bpm, clarity=clarity, significance=effective_onsets * clarity**2)


def _parabolic_peak(before: float, peak: float, after: float) -> float:
    """Offset (-0.5 to 0.5 steps) of the vertex of the parabola through three samples. Clamped:
    at the octave's edge the middle sample need not be the highest."""
    curvature = before - 2.0 * peak + after
    if curvature >= 0.0:
        return 0.0
    return min(0.5, max(-0.5, 0.5 * (before - after) / curvature))


class TempoTracker:
    """Turns per-onset estimates into a stable tempo.

    - Searching (unlocked): each estimate is made in the octave around the current run of
      estimates, or around `preferred_bpm` when there is none, and compared with the run. An
      estimate agrees when it is within `agreement_percent` and at least `min_clarity`. A run
      that lasts `lock_seconds` and `lock_estimates` estimates locks the tempo. The reported tempo
      is the latest estimate.
    - Locked: estimates are made in the octave around the locked tempo. An agreeing one moves the
      tempo `adaptation` of the way towards it, so slow drift is followed and one odd onset barely
      moves it. Disagreeing ones leave it alone. After `unlock_seconds` with no agreeing estimate,
      the lock is dropped and the search restarts from the latest onsets.
    - Silence changes nothing: no onsets, no evidence either way.
    - Confidence moves `confidence_rate` of the way towards each estimate's clarity if it agreed,
      and towards 0 if it didn't.

    Emits a `TempoUpdate` when the lock changes, the tempo moved `report_bpm_step` or the
    confidence `report_confidence_step` since the last update.
    """

    def __init__(self, config: AnalysisConfig, sample_rate_hz: int) -> None:
        self._analysis_config = config
        self._config = config.effective_tempo_config
        self._sample_rate_hz = sample_rate_hz
        self._onset_seconds: deque[float] = deque(
            maxlen=math.ceil(self._config.window_seconds * MAX_ONSETS_PER_SECOND)
        )
        self._manual_bpm: float | None = (
            float(self._config.manual_bpm) if self._config.manual_bpm is not None else None
        )
        if self._manual_bpm is not None:
            self._bpm: float | None = self._manual_bpm
            self._locked = True
            self._confidence = 1.0
        else:
            self._bpm = None
            self._locked = False
            self._confidence = 0.0
        self._beats_per_bar: int = self._config.beats_per_bar
        self._run_estimates = 0  # agreeing estimates in the current run (searching)
        self._run_start_seconds = 0.0
        self._search_misses = 0
        self._consensus_bpm: float | None = None
        self._consensus_count = 0
        self._consensus_start_seconds = 0.0
        self._disagreeing_since_seconds: float | None = None  # locked only
        self._locked_since_seconds: float | None = None
        self._last_track_seconds: float | None = None
        self._reported = self.state

    def set_instrument(self, instrument: Instrument) -> None:
        """Update active instrument (`guitar` or `bass`) and refresh adapted tempo tolerances."""
        if instrument == self._analysis_config.instrument:
            return
        self._analysis_config = self._analysis_config.model_copy(update={"instrument": instrument})
        self._config = self._analysis_config.effective_tempo_config

    @property
    def manual_bpm(self) -> float | None:
        return self._manual_bpm

    @property
    def state(self) -> TempoState:
        return TempoState(bpm=self._bpm, confidence=self._confidence, locked=self._locked)

    @property
    def beats_per_bar(self) -> int:
        return self._beats_per_bar

    def set_beats_per_bar(self, beats_per_bar: int) -> None:
        """Update active meter `beats_per_bar` (`4` for `4/4`, `3` for `3/4`, `6` for `6/8`)."""
        if beats_per_bar < 1:
            raise ValueError(f"beats_per_bar must be >= 1, got {beats_per_bar}")
        self._beats_per_bar = int(beats_per_bar)

    def set_manual_bpm(self, manual_bpm: float | None) -> TempoState:
        """Set or clear a manual BPM override."""
        if manual_bpm is None:
            if self._manual_bpm is not None:
                self._manual_bpm = None
                self._bpm = None
                self._locked = False
                self._confidence = 0.0
                self._run_estimates = 0
                self._search_misses = 0
                self._consensus_bpm = None
                self._consensus_count = 0
                self._disagreeing_since_seconds = None
                self._locked_since_seconds = None
                self._last_track_seconds = None
                self._reported = self.state
            return self.state
        clamped = float(manual_bpm)
        if not self._config.min_bpm <= clamped <= self._config.max_bpm:
            raise ValueError(
                f"manual_bpm must be in [{self._config.min_bpm}, {self._config.max_bpm}], "
                f"got {manual_bpm}"
            )
        self._manual_bpm = clamped
        self._bpm = clamped
        self._locked = True
        self._confidence = 1.0
        self._search_misses = 0
        self._consensus_bpm = None
        self._consensus_count = 0
        self._disagreeing_since_seconds = None
        self._locked_since_seconds = None
        self._last_track_seconds = None
        self._reported = self.state
        return self.state

    def reset(self) -> TempoState:
        """Clear accumulated onset history and tempo search state while preserving manual BPM."""
        self._onset_seconds.clear()
        self._run_estimates = 0
        self._run_start_seconds = 0.0
        self._search_misses = 0
        self._consensus_bpm = None
        self._consensus_count = 0
        self._consensus_start_seconds = 0.0
        self._disagreeing_since_seconds = None
        self._locked_since_seconds = None
        self._last_track_seconds = None
        if self._manual_bpm is not None:
            self._bpm = self._manual_bpm
            self._locked = True
            self._confidence = 1.0
        else:
            self._bpm = None
            self._locked = False
            self._confidence = 0.0
        self._reported = self.state
        return self.state

    def update(self, onset: OnsetEvent | None, frame_index: SampleFrame) -> TempoUpdate | None:
        """Feed this hop's onset, if any; `frame_index` is the hop's position, used for the
        update's timestamp."""
        if onset is None or self._manual_bpm is not None:
            return None
        now_seconds = frames_to_seconds(onset.frame_index, self._sample_rate_hz)
        if (
            not self._locked
            and self._onset_seconds
            and now_seconds - self._onset_seconds[-1] > SEARCH_SILENCE_RESET_SECONDS
        ):
            self._onset_seconds.clear()
            self._run_estimates = 0
            self._search_misses = 0
            self._consensus_bpm = None
            self._consensus_count = 0
        self._onset_seconds.append(now_seconds)
        while self._onset_seconds[0] <= now_seconds - self._config.window_seconds:
            self._onset_seconds.popleft()
        onset_seconds = np.fromiter(self._onset_seconds, dtype=float)
        if self._locked:
            self._track(onset_seconds, now_seconds)
        else:
            self._search(onset_seconds, now_seconds)
        return self._report(frame_index)

    def _agrees(self, estimate: TempoEstimate, bpm: float) -> bool:
        config = self._config
        return (
            estimate.clarity >= config.min_clarity
            and abs(estimate.bpm / bpm - 1.0) * 100.0 <= config.agreement_percent
        )

    def _update_consensus(self, onset_seconds: np.ndarray, now_seconds: float) -> bool:
        """Track sustained multi-bar BPM agreement for human syncopated playing in silence."""
        config = self._config
        if (
            len(onset_seconds) < CONSENSUS_MIN_ONSETS
            or float(onset_seconds[-1] - onset_seconds[0]) < CONSENSUS_MIN_SPAN_SECONDS
        ):
            self._consensus_bpm = None
            self._consensus_count = 0
            return False
        est = estimate_tempo(
            onset_seconds,
            config.preferred_bpm,
            config,
            resolve_octave=True,
            beats_per_bar=self._beats_per_bar,
        )
        if (
            est is None
            or est.clarity < CONSENSUS_MIN_CLARITY
            or est.significance < CONSENSUS_MIN_SIGNIFICANCE
        ):
            self._consensus_bpm = None
            self._consensus_count = 0
            return False
        if (
            self._consensus_bpm is not None
            and abs(est.bpm / self._consensus_bpm - 1.0) * 100.0 <= CONSENSUS_AGREEMENT_PERCENT
        ):
            self._consensus_bpm = 0.75 * self._consensus_bpm + 0.25 * est.bpm
            self._consensus_count += 1
        else:
            self._consensus_bpm = est.bpm
            self._consensus_count = 1
            self._consensus_start_seconds = now_seconds
        return (
            self._consensus_count >= CONSENSUS_MIN_ESTIMATES
            and now_seconds - self._consensus_start_seconds >= config.lock_seconds
        )

    def _lock_at(self, bpm: float, now_seconds: float, clarity: float) -> None:
        self._bpm = bpm
        self._locked = True
        self._locked_since_seconds = now_seconds
        self._last_track_seconds = now_seconds
        self._confidence = max(self._confidence, clarity, 0.70, self._config.min_clarity)
        self._disagreeing_since_seconds = None
        self._consensus_bpm = None
        self._consensus_count = 0

    def _search(self, onset_seconds: np.ndarray, now_seconds: float) -> None:
        config = self._config
        consensus_ready = self._update_consensus(onset_seconds, now_seconds)
        if self._run_estimates > 0 and self._bpm is not None:
            estimate = estimate_tempo(
                onset_seconds,
                self._bpm,
                config,
                resolve_octave=True,
                beats_per_bar=self._beats_per_bar,
            )
            if estimate is None:
                return
            if not self._agrees(estimate, self._bpm):
                pref_est = estimate_tempo(
                    onset_seconds,
                    config.preferred_bpm,
                    config,
                    resolve_octave=True,
                    beats_per_bar=self._beats_per_bar,
                )
                if pref_est is not None and self._agrees(pref_est, self._bpm):
                    estimate = pref_est
            if self._agrees(estimate, self._bpm):
                self._bpm = estimate.bpm
                self._run_estimates += 1
                self._search_misses = 0
                self._move_confidence(estimate.clarity)
                if (
                    self._run_estimates >= config.lock_estimates
                    and now_seconds - self._run_start_seconds >= config.lock_seconds
                    and estimate.significance >= config.lock_significance
                ):
                    self._lock_at(estimate.bpm, now_seconds, estimate.clarity)
                return
            if self._run_estimates >= 2 and self._search_misses == 0:
                self._search_misses = 1
                self._move_confidence(0.0)
                if consensus_ready and self._consensus_bpm is not None:
                    self._lock_at(self._consensus_bpm, now_seconds, 0.72)
                return
        if consensus_ready and self._consensus_bpm is not None:
            self._lock_at(self._consensus_bpm, now_seconds, 0.72)
            return
        self._start_run(onset_seconds, now_seconds)

    def _start_run(self, onset_seconds: np.ndarray, now_seconds: float) -> None:
        estimate = estimate_tempo(
            onset_seconds,
            self._config.preferred_bpm,
            self._config,
            resolve_octave=True,
            beats_per_bar=self._beats_per_bar,
        )
        if estimate is None:
            return
        self._bpm = estimate.bpm
        self._move_confidence(0.0)
        clear = estimate.clarity >= self._config.min_clarity
        self._run_estimates = 1 if clear else 0
        self._search_misses = 0
        self._run_start_seconds = now_seconds

    def _track(self, onset_seconds: np.ndarray, now_seconds: float) -> None:
        assert self._bpm is not None
        config = self._config
        estimate = estimate_tempo(
            onset_seconds,
            self._bpm,
            config,
            beats_per_bar=self._beats_per_bar,
            inertia_bpm=self._bpm,
        )
        if estimate is None:
            return

        bar_seconds = max(0.5, self._beats_per_bar * 60.0 / self._bpm)
        in_hold = (
            self._locked_since_seconds is not None
            and (now_seconds - self._locked_since_seconds)
            < config.hold_bars_after_lock * bar_seconds
        )
        prev_t = self._last_track_seconds if self._last_track_seconds is not None else now_seconds
        dt_seconds = max(0.05, now_seconds - prev_t)
        self._last_track_seconds = now_seconds

        locked_floor = max(0.65, config.min_clarity)
        if self._agrees(estimate, self._bpm):
            if not in_hold or estimate.clarity >= 0.85:
                slew_rate = (
                    min(0.6, config.max_bpm_slew_per_bar)
                    if in_hold
                    else config.max_bpm_slew_per_bar
                )
                max_delta = slew_rate * (dt_seconds / bar_seconds)
                gain = min(0.05, config.adaptation) if in_hold else config.adaptation
                raw_delta = gain * (estimate.bpm - self._bpm)
                self._bpm += max(-max_delta, min(max_delta, raw_delta))
            self._disagreeing_since_seconds = None
            self._move_confidence(max(estimate.clarity, locked_floor))
            return

        if in_hold:
            # Hold the initial tempo decision steady across the post-lock stabilization window.
            self._disagreeing_since_seconds = None
            return

        # Keep confidence above the drummer/AI entry threshold while locked so loose fills or
        # post-pause re-entries never deadlock with `tempo_locked=True` and `confidence < 0.60`.
        self._move_confidence(locked_floor)
        if self._disagreeing_since_seconds is None:
            self._disagreeing_since_seconds = now_seconds
        elif now_seconds - self._disagreeing_since_seconds >= config.unlock_seconds:
            self._locked = False
            self._locked_since_seconds = None
            self._confidence = 0.0
            self._start_run(onset_seconds, now_seconds)

    def _move_confidence(self, support: float) -> None:
        self._confidence += self._config.confidence_rate * (support - self._confidence)

    def _report(self, frame_index: SampleFrame) -> TempoUpdate | None:
        config = self._config
        state = self.state
        last = self._reported
        if state.bpm is None:
            return None
        changed = (
            state.locked != last.locked
            or last.bpm is None
            or abs(state.bpm - last.bpm) >= config.report_bpm_step
            or abs(state.confidence - last.confidence) >= config.report_confidence_step
        )
        if not changed:
            return None
        self._reported = state
        return TempoUpdate(
            frame_index=frame_index,
            timestamp_seconds=frames_to_seconds(frame_index, self._sample_rate_hz),
            bpm=state.bpm,
            confidence=min(1.0, max(0.0, state.confidence)),
            locked=state.locked,
        )
