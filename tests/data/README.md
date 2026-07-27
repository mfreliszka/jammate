# `tests/data` — Real Electric Guitar DI Recordings

Short direct-input (DI) electric guitar recordings used to validate pitch tracking, polyphonic chord root disambiguation, onset detection, tempo lock, and offline full-band rendering (`scripts/render_jam.py`) against real instrument acoustics. Synthetic plucked-string generators live in `tests/signals.py`.

## Format

- Mono WAV, `48 kHz`, `PCM_24` (default output of `scripts/capture_input.py`).
- `10–20 s` per fixture.
- Clean DI signal directly from a USB audio interface (no distortion pedals, amp simulation, or metronome bleed).
- Normal playing peaks around `-10` to `-6 dBFS` with zero digital clipping.
- Naming convention: `<instrument>_<content>[_<bpm>bpm].wav`.

Capture new fixtures via:

```bash
make capture FILE=tests/data/guitar_riff_e2_g2_a2_92bpm.wav DURATION=20
```

## Fixture Ground Truth

Notes use scientific sounding pitch (`A4 = 440 Hz = MIDI 69`). Electric guitar open strings are `E2 A2 D3 G3 B3 E4`; 12th fret harmonics/fretted notes are `E3 A3 D4 G4 B4 E5`.

| File | Played Content | Nominal / Measured BPM | Test Coverage |
|---|---|---|---|
| `guitar_open_strings.wav` | Open strings, **high to low**, ~2 s each with ~1 s gaps. Starts: `E4` 1.52 s, `B3` 4.75 s, `G3` 7.61 s, `D3` 10.76 s, `A2` 13.86 s, `E2` 16.70 s. | – | Monophonic YIN accuracy & octave stability |
| `guitar_12th_fret.wav` | 12th fret, **high to low**, ~2 s each. Starts: `E5` 0.60 s, `B4` 3.35 s, `G4` 6.70 s, `D4` 10.26 s, `A3` 13.54 s, `E3` 17.20 s (`D4` slightly sharp on attack). | – | Upper-register tracking & vibrato/intonation tolerance |
| `guitar_riff_e2_g2_a2_92bpm.wav` | Low E string 8th notes: `E2` x8, `G2` x8, `A2` x8, played twice (48 notes from 2.68 s to 18.05 s, with a `G2 -> A2` slide at 7.83 s and 15.68 s). | `92` (`91.9`) | Onset gating, slide transient handling, tempo lock, offline jam render |
| `guitar_riff_e2_g2_a2_120bpm.wav` | Same riff at 120 BPM: `E2` x8, `G2` x8, `A2` x8, played twice (48 notes from 1.23 s to 12.98 s, pick-transient double attacks ~35 ms apart). | `120` (`119.2`) | Pick-transient refractory window, `BeatClock` PLL, accompaniment benchmark |
| `guitar_chords_e_g_a_100bpm.wav` | Strummed **open major chords**, 8th notes: `E` x8, `G` x8, `A` x8, played twice (1.2 s to 15.07 s; `E = E G# B`, `G = G B D`, `A = A C# E`). | `100` (`99.8`) | Polyphonic chord root extraction, Krumhansl-Schmuckler key estimation |

Real-world acoustic artifacts preserved intentionally in every file:
- **Stream startup/close padding:** 512 leading and 3,328 trailing zero samples.
- **Sympathetic open-string ring:** `-49` to `-55 dBFS` pitched decay between fretted notes.
- **Analog preamp noise floor:** `~ -62 dBFS`.
