---
name: pre-review-gate
description: >-
  Runs JamMate's automated pre-review engineering gate before finishing a task or opening a commit:
  layered architecture DAG import verification, real-time callback safety check, ruff lint/format,
  pyright static typing, and hardware-free pytest suite. Activate before concluding any multi-file
  code change.
---

# Automated Pre-Review Gate

Run all automated checks derived from code-review invariants before reporting any implementation step complete.

## Gate Checklist

1. **Architecture & Import-Boundary Verification:**
   - `jammate.audio` imports **none** of `analysis`, `music`, `drums`, `ai`, `midi`, `ui`.
   - `jammate.music` imports **none** of `sounddevice`, `magenta_rt`, `PySide6`.
   - `magenta_rt` is imported **exclusively** in `src/jammate/ai/mrt.py`.
   - `PySide6` is imported **exclusively** under `src/jammate/ui/`.
2. **Domain & Code Quality Checks:**
   - All new timing/audio identifiers carry explicit unit suffixes (`_hz`, `_frames`, `_seconds`, `_ms`, `_dbfs`, `_db`, `_bpm`).
   - All new worker threads implement explicit `start()` and `stop()` (`join()`), with `daemon=False`.
   - Zero `time.sleep` calls or physical audio/MIDI device dependencies in `tests/`.
3. **Single-Command Verification Gate:**
   ```bash
   make check
   ```
   *(Executes `ruff check .`, `ruff format --check .`, `pyright`, architecture/realtime AST checks, and `QT_QPA_PLATFORM=offscreen uv run pytest`.)*
4. **Privacy Check Before Any Git Operation:**
   - Confirm `git status --ignored` keeps `job.md`, `SHOWCASE_PLAN.md`, `.DS_Store`, and `recordings/` untracked.
