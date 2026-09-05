"""Realtime drum sample player and lock-free SPSC event ring.

Samples are loaded and resampled to 48 kHz float32 at startup, before the stream opens. The
scheduler thread pushes `(frame_index, piece, gain)` events into `DrumEventRing`. On the audio
callback thread, `DrumSampler.render_block` starts voices at their exact intra-block offset and
mixes all active voices in place with vectorized NumPy and zero allocations.
"""

import math
from enum import IntEnum
from pathlib import Path
from typing import NamedTuple, Self

import numpy as np
import soundfile as sf
from scipy import signal

from jammate.config import DEFAULT_KIT_DIR, DrumConfig
from jammate.music.events import SampleFrame
