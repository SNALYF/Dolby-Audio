# Music Dulby

A stereo-to-spatial binaural audio processing pipeline that transforms ordinary stereo music into immersive 3D binaural audio.

[中文文档](README.zh.md)

## Overview

Music Dulby processes audio through four sequential steps:

1. **DAC Encode/Decode** (Descript Audio Codec) — Neural codec compression and reconstruction
2. **Source Separation** (HTDemucs) — Split audio into vocals, drums, bass, and other stems
3. **Spatial Positioning** — Assign fixed 3D spatial coordinates to each stem
4. **HRTF Binaural Rendering** — Convolve each stem with MIT KEMAR head-related transfer functions

## Pipeline

```
Input Stereo Audio
    ↓
[Step 1] DAC Encode/Decode (semantic compression)
    ↓
[Step 2] HTDemucs Source Separation → vocals / drums / bass / other
    ↓
[Step 3] Spatial Positioning
    Vocals:  azimuth   0°, elevation +10°, distance 1.5m  (front center, slightly above)
    Drums:   azimuth 180°, elevation   0°, distance 2.0m  (rear center)
    Bass:    azimuth   0°, elevation -10°, distance 1.8m  (front center, slightly below)
    Other:   azimuth -30°, elevation +20°, distance 2.5m  (left front, elevated)
    ↓
[Step 4] HRTF Binaural Rendering (MIT KEMAR)
    ↓
Output Binaural Audio
```

## Requirements

- Python ≥ 3.10
- [uv](https://github.com/astral-sh/uv) package manager

## Installation

```bash
uv sync
```

On first run, the HRTF rendering step will automatically download the MIT KEMAR dataset (~3 MB) into the `hrtf/kemar/` directory.

## Usage

```bash
uv run music-dulby <input.wav> [options]
```

### Options

| Argument | Default | Description |
|----------|---------|-------------|
| `input` | — | Input stereo `.wav` file path (required) |
| `--output` | `<input>_binaural.wav` | Output binaural audio path |
| `--workdir` | `./work` | Directory for intermediate files |
| `--device` | `cpu` | Compute device: `cpu` or `cuda` |
| `--skip-dac` | — | Skip the DAC step and use original audio directly |

### Examples

```bash
# Basic usage (CPU)
uv run music-dulby song.wav

# Custom output path with GPU acceleration
uv run music-dulby song.wav --output song_spatial.wav --device cuda

# Skip DAC for faster processing
uv run music-dulby song.wav --skip-dac
```

## Running Tests

```bash
uv run python -m pytest tests/
```

Tests use synthetic audio (no KEMAR download required) to validate each module.

## Project Structure

```
Music Dulby/
├── src/
│   └── music_dulby/
│       ├── __init__.py
│       ├── pipeline.py        # Pipeline orchestration & CLI entry point
│       ├── step1_dac.py       # DAC encode/decode
│       ├── step2_demucs.py    # HTDemucs source separation
│       ├── step3_positions.py # 3D spatial coordinate definitions
│       ├── step4_hrtf.py      # HRTF binaural rendering
│       └── hrtf_loader.py     # MIT KEMAR dataset loader
├── tests/
│   └── test_pipeline.py       # Smoke test suite
├── .gitignore
├── pyproject.toml             # Project config, dependencies, and script entry
├── uv.lock                    # Pinned dependency lock file
├── README.md
└── README.zh.md
```

> **Runtime directories** (not committed):
> - `hrtf/kemar/` — KEMAR HRTF data, auto-downloaded on first run
> - `work/` — Intermediate files generated during the pipeline run

## Dependencies

| Library | Purpose |
|---------|---------|
| `torch` / `torchaudio` | Deep learning framework and audio processing |
| `demucs` | HTDemucs source separation model |
| `descript-audio-codec` | Neural audio codec (DAC) |
| `scipy` | FFT convolution for HRTF rendering |
| `soundfile` | WAV file I/O |
| `numpy` | Numerical computing |

## Technical Notes

- **HRTF Data**: MIT KEMAR anthropomorphic mannequin; elevation range -40° to 90°, azimuth at 5° resolution
- **Azimuth Mirroring**: KEMAR only includes 0°–180°; angles >180° are handled by mirroring with L/R channels swapped
- **Nearest-Neighbor Interpolation**: Applied for both elevation and azimuth lookups
- **Distance Attenuation**: Simple 1/r model normalized to gain 1.0 at 1m
- **Clip Prevention**: Peak normalization with a 0.95 safety margin applied to the final output
