# AI-Native Software Engineering Architecture (`.agents/` & `GEMINI.md`)

JamMate is structured as a reference repository for **disciplined, verifiable AI-assisted systems engineering** — combining Google Antigravity / Gemini customizations with open cross-agent standards (`AGENTS.md`, Agent Skills `SKILL.md`, and the Model Context Protocol).

---

## 1. Context-Window Budgeting & Canonical Rule Deduplication

Large monolithic instruction files waste context tokens on every turn and degrade agent adherence on domain-critical rules (such as zero-allocation real-time audio callbacks). JamMate partitions instructions across three tiers:

1. **Always-On Root Constitution ([`GEMINI.md`](../GEMINI.md) + [`AGENTS.md`](../AGENTS.md) symlink, `~6.2 KB`):**
   - Stays well below the `24 KB` per-file truncation limit.
   - Defines only global invariants: layered DAG boundaries, thread ownership, hard `128`-frame PortAudio callback rules, unit-suffixed naming conventions, and `make check`.
   - `AGENTS.md` is a POSIX symlink to `GEMINI.md`. Because Antigravity deduplicates rules by canonical `realpath`, both `GEMINI.md`-native tools (Google Antigravity, Gemini CLI) and `AGENTS.md`-native tools (Codex, Cursor, Copilot) load the exact same constitution with **zero file drift and zero double-token injection**.
2. **Directory-Scoped Module Contracts (`src/jammate/*/AGENTS.md` & `scripts/AGENTS.md`):**
   - Loaded hierarchically when an agent works inside a specific subpackage (`audio/`, `analysis/`, `music/`, `drums/`, `ai/`, `midi/`, `native/`, `ui/`), documenting local thread contracts and macOS CoreAudio / MLX operational gotchas.
3. **Progressive-Disclosure Skills (`.agents/skills/*/SKILL.md`):**
   - Only each skill's short YAML `name` and `description` are injected at session start; full runbooks, scripts, and reference manuals load **on demand** only when activated.

---

## 2. Executable Skills & Static Verifiers (`.agents/skills/`)

| Skill | Purpose | Executable Verifier / Reference |
|---|---|---|
| [`realtime-audio-audit`](../.agents/skills/realtime-audio-audit/SKILL.md) | Audits every function reachable from `AudioEngine._callback` for NumPy/heap allocations, locks, logging, I/O, or `raise` statements, and benchmarks `2,000` consecutive `128`-frame blocks. | [`audit_realtime_safety.py`](../.agents/skills/realtime-audio-audit/scripts/audit_realtime_safety.py) |
| [`accompaniment-eval`](../.agents/skills/accompaniment-eval/SKILL.md) | Streams recorded WAV fixtures offline and computes objective MIR & signal-integrity scorecards (beat alignment, 32k-FFT in-key chroma ratio, `> 1.5 kHz` bleed, dropout count, RTF). | [`eval_accompaniment.py`](../.agents/skills/accompaniment-eval/scripts/eval_accompaniment.py) |
| [`mrt2-conditioning-lab`](../.agents/skills/mrt2-conditioning-lab/SKILL.md) | Runbook for `MagentaRT2` MLX conditioning (`mapper.tflite`, RVQ pianoroll masking, lead-latency beat alignment, `Stream(gpu, 1)` thread binding). | [`mrt2_rvq_conditioning.md`](../.agents/skills/mrt2-conditioning-lab/references/mrt2_rvq_conditioning.md) |
| [`pre-review-gate`](../.agents/skills/pre-review-gate/SKILL.md) | Pre-review gate derived from code-review failure modes: AST import-DAG check, unit-suffixed identifiers, `ruff`, `pyright`, and deterministic `pytest`. | [`check_architecture.py`](../.agents/skills/pre-review-gate/scripts/check_architecture.py) |

> **Real bugs caught by these verifiers:** On its very first run, `check_architecture.py` caught two hidden layer-DAG leaks (`audio/engine.py` importing `DrumSampler` instead of a structural `BlockRenderSource` Protocol, and `audio/recorder.py` importing `jammate.music.events`), while `eval_accompaniment.py` caught fractional-delay flat detuning in the initial Karplus-Strong waveguide loop.

---

## 3. Deterministic Lifecycle Hooks (`.agents/hooks.json`)

Prompt instructions alone are advisory; **lifecycle hooks** make critical guardrails deterministic:

- **`PreToolUse` ([`pre_tool_guard.py`](../.agents/hooks/pre_tool_guard.py)):** Intercepts `run_command` calls in `< 15 ms` to block destructive git commands (`git reset --hard`, `git push --force`, `git clean -f`) and prevent force-staging gitignored local files.
- **`PostToolUse` ([`post_edit_check.py`](../.agents/hooks/post_edit_check.py)):** Automatically runs `check_architecture.py` whenever `edit_file` or `write_file` modifies a `.py` file, surfacing any layer-boundary violation immediately in the same turn.

---

## 4. Local Project MCP Server (`tools/mcp/jammate_mcp.py`)

Packaged via [`.agents/plugins/jammate-dev/`](../.agents/plugins/jammate-dev/plugin.json), [`tools/mcp/jammate_mcp.py`](../tools/mcp/jammate_mcp.py) implements a lightweight JSON-RPC 2.0 Stdio **Model Context Protocol (MCP)** server giving AI agents structured, hardware-free audio inspection tools:

- `inspect_audio_wav(path)` — sample rate, channels, peak/RMS dBFS, and `>= 10 ms` zero-gap underrun detection.
- `analyze_riff_timeline(path, instrument)` — runs JamMate's streaming `AnalysisWorker` over a WAV fixture and returns detected notes/chords, onset count, locked BPM, and estimated key.
- `audit_realtime_callback(blocks)` — executes the AST callback safety verifier + `128`-frame latency benchmark.
- `evaluate_jam_render(path, instrument, style, backend)` — renders an offline jam and returns the objective musicality & RTF scorecard.

---

## 5. Hardware-Free Deterministic Simulation

AI agents and CI runners cannot plug in a physical Fender Stratocaster or Focusrite Scarlett interface. Every subsystem in JamMate is testable deterministically in `< 40 s` (`QT_QPA_PLATFORM=offscreen uv run pytest`):
- **`FakeStream` & `FakeClock` (`tests/fakes.py`):** Simulates PortAudio callbacks and monotonic clocks by explicit sample-frame advancement (`0` `time.sleep` calls permitted across `tests/`).
- **Synthetic Instrument Generators (`tests/signals.py`) & Recorded Fixtures (`tests/data/*.wav`):** Tests monophonic bass, overdriven guitar power chords (`E5`, `A5`, `G5`), open triads, tempo drift, and 10-minute (`28,800,000`-frame) continuous endurance runs with `0` xruns.
