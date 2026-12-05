# JamMate — Usage, Stem Recording & macOS `.app` Packaging Guide

This guide covers multi-channel USB audio interfaces, multi-track stem recording, band mixer controls, and building the standalone Apple Silicon `JamMate.app` bundle.

---

## 1. Multi-Channel Audio Input (`Input Channel`) & Optional MIDI

### Selecting the Right Input Channel
Many USB audio interfaces (Focusrite Scarlett 2i2, Universal Audio Volt 2, Steinberg UR22, Behringer U-Phoria, etc.) expose **2 or more input channels**:
- **Input 1 (`Channel 1`):** Often a Mic/Line combo jack.
- **Input 2 (`Channel 2`):** Often the dedicated Hi-Z (`INST`) guitar/bass input on 2-channel interfaces.

JamMate inspects the selected **Input** device's channel count (`max_input_channels`) via CoreAudio/PortAudio and dynamically populates the **`Input Channel`** selector:
- **1-channel device:** `Channel 1 (Mono)`.
- **2+ channel device:**
  - **`Channel 1`** (`index 0`) — listens exclusively to Input 1;
  - **`Channel 2`** (`index 1`) — listens exclusively to Input 2;
  - **`Channel N`** (`index N - 1`) — for multi-input studio interfaces;
  - **`All Channels (Ch 1-N Sum)`** (`index -1`) — averages all active input channels in real time inside a preallocated callback buffer with zero heap allocations.

The selected input channel is persisted automatically in `~/Library/Application Support/JamMate/settings.json`.

### External MIDI Input (CLI)
JamMate's desktop UI stays focused on live electric guitar and bass audio input. For testing or driving harmonic state from a USB MIDI controller or virtual IAC bus, MIDI input remains supported via the CLI:
```bash
uv run jammate --list-midi
uv run jammate --midi-input "<Port Name>"
```

---

## 2. Master & Multi-Track Stem Recording (`Record` & `Stems`)

### Master Stereo Mix (`Stems` Unchecked)
When `Stems` is unchecked, `MasterRecorder` (`src/jammate/audio/recorder.py`) streams a single 48 kHz stereo WAV file containing the full band mix (instrument monitor + drums + accompaniment) via a lock-free SPSC ring buffer:
```text
recordings/
  YYYY-MM-DD_HH-MM-jam.wav
```

### Multi-Track Studio Stems (`Stems` Checked)
When `Stems` is checked, `StemRecorder` writes **4 sample-frame-aligned WAV files** into a timestamped session folder so you can mix, re-amp, or edit individual tracks in Logic Pro, Reaper, or Ableton Live:

- **When `Instrument: Electric Guitar` is selected:**
  ```text
  recordings/YYYY-MM-DD_HH-MM-SS-jam/
    guitar.wav      # Mono:   isolated live electric guitar input
    drums.wav       # Stereo: isolated sample-accurate drum bus
    bass.wav        # Stereo: isolated AI/groove bass accompaniment bus
    master.wav      # Stereo: full post-limiter stereo mix
  ```
- **When `Instrument: Bass Guitar` is selected:**
  ```text
  recordings/YYYY-MM-DD_HH-MM-SS-jam/
    bass.wav        # Mono:   isolated live bass guitar input
    drums.wav       # Stereo: isolated sample-accurate drum bus
    guitar.wav      # Stereo: isolated AI/groove rhythm guitar bus
    master.wav      # Stereo: full post-limiter stereo mix
  ```

All four files start at `frame 0` and share the exact same sample count, captured from a preallocated 7-channel ring buffer with zero disk I/O on the PortAudio callback thread.

---

## 3. Building the Standalone macOS Bundle (`JamMate.app`)

`scripts/build_macos_app.py` and the `Makefile` assemble and ad-hoc sign `dist/JamMate.app` for Apple Silicon (`arm64`), bundling the custom app icon (`packaging/JamMate.icns`), entitlements (`packaging/entitlements.plist`), drum samples, C++20 native DSP library, and links (or copies) of the Magenta RT2 model weights.

### Step 1: Verify Magenta RT2 Model Assets (Optional for Neural / Hybrid Modes)
```bash
uv run jammate --check-models --model-size mrt2_small
uv run jammate --check-models --model-size mrt2_base
```
If missing, initialize and download via:
```bash
uv run mrt models init
uv run mrt models download mrt2_small
uv run mrt models download mrt2_base
```

### Step 2: Validate Packaging Configuration
```bash
uv run python scripts/build_macos_app.py --check
```

### Step 3: Build & Launch `dist/Frelixon JamMate.app` (Standalone Apple Silicon Bundle)
```bash
make app
open "dist/Frelixon JamMate.app"
```
*(Builds a self-contained `Frelixon JamMate.app` with relocatable Python 3.12, pruned PySide6, MLX, and a compiled `arm64` Mach-O launcher. Pass `--dev-launcher` to `scripts/build_macos_app.py` for a lightweight `.venv` wrapper, or `--package-release` to generate GitHub Releases update tarballs + `release-manifest.json`.)*

---

## 4. Sharing on a USB Pendrive & In-App Self-Updates

- **Pendrive `.pkg` installer (includes `mrt2_base` AI model automatically):**
  ```bash
  make installer
  ```
  Produces `dist/Frelixon-JamMate-Full-Installer.pkg` (~4 GB), which installs `/Applications/Frelixon JamMate.app` and seeds `mrt2_base`, `musiccoca`, and `spectrostream` into `~/Documents/Magenta/magenta-rt-v2/`. See [INSTALACJA_I_AKTUALIZACJE.md](../INSTALACJA_I_AKTUALIZACJE.md) for the concise Polish end-user guide.

- **Publishing an update for the in-app `Update` button:**
  ```bash
  make bump VERSION=0.1.1
  git add -A && git commit -m "Release v0.1.1"
  git tag v0.1.1 && git push origin master --tags
  ```
  GitHub Actions (`.github/workflows/release.yml`) builds and publishes both a fast ~2 MB code patch (`JamMate-patch-arm64.tar.gz`) and a full fallback bundle (`JamMate-macos-arm64.tar.gz`).

---

## 5. Installing & Running From Source on Another Apple Silicon Mac

1. **Install `uv`:**
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
2. **Clone the repository and sync the environment:**
   ```bash
   git clone git@github.com:mfreliszka/jammate.git
   cd jammate
   uv sync
   ```
3. **(Optional) Download Magenta RT2 weights:**
   ```bash
   uv run mrt models init
   uv run mrt models download mrt2_small
   ```
4. **Build and install `Frelixon JamMate.app`:**
   ```bash
   make app
   cp -R "dist/Frelixon JamMate.app" /Applications/
   ```
