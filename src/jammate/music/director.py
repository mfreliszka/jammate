"""Band Director musical orchestration layer.

Sits between `MusicalState` / `SessionMemory` and the rendering engines (`DrumEngine`,
`AccompanimentEngine`). Evaluates on beat/bar boundaries and publishes an immutable
`BandDirective` coordinating:
1. Riff transition fills/crashes and tighter AI root locking (`ai_role="tight_root"`).
2. Groove recall (`recalled_pattern_id` and `recalled_accent_mask`) when returning to a memorized
   riff in `SessionMemory`.
3. High-register solo space (`ai_role="open_space"`, `ai_gain_multiplier=0.7`) when the player
   moves up the neck (`bass_register == "high"`).
4. Phrase breathing (`"variation"` on 4-bar boundaries and `"fill"` on 8-bar boundaries of a
   steady riff).
5. Harmonic key anchoring (`target_key_pc`) when `harmonic_confidence >= 0.65`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from jammate.analysis.notes import NOTE_NAMES
from jammate.music.riff import SessionMemory
from jammate.music.state import MusicalState, SectionType

if TYPE_CHECKING:
    from jammate.music.styles import StylePreset
