# midi/ — External MIDI Controller Input

Optional MIDI keyboard / controller input (`mido` + `python-rtmidi`) accessible via CLI
(`--list-midi`, `--midi-input`). Translates live `note_on` / `note_off` messages into `MusicalEvent`s
stamped with the audio stream's `frame_index`.

| Module | Thread | Responsibility |
|---|---|---|
| `input.py` | Main thread (enumeration); `jammate-midi` worker | Port discovery, triad/power-chord root & quality analysis (`analyze_midi_notes`), `MidiInputWorker`, and `FakeMidiPort` |

## Invariants

- Never invoke MIDI port I/O on the PortAudio callback thread.
- Every emitted event is stamped with `AudioEngine.processor.frames_processed`.
- `stop()`, MIDI CC `120` / `123`, or unexpected USB disconnect immediately emits `SilenceEvent` + `PlayingStateUpdate(STOPPED)` so zero notes hang.
- Unit tests use `FakeMidiPort` without physical MIDI hardware.
