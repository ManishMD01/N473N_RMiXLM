# Vocal-to-Remix: AI Music Generation Pipeline

An end-to-end Python machine learning pipeline that transforms isolated vocal tracks into full stereo remixes using a fine-tuned MusicGen Melody model.

hd

## Architecture Overview

```
Input Vocal (.wav/.mp3) + Style Prompt
        │
        ▼
┌───────────────────────┐
│  Fine-tuned MusicGen  │  ──►  EnCodec Tokens  ──►  Waveform Decoder
│  Melody (LoRA)        │
└───────────────────────┘
        │
        ▼
Output Remix (.wav/.mp3)  ◄──  Loudness Normalization  ◄──  Crossfade Merge
```

## Features

- **Stem Separation**: Uses Demucs (htdemucs) to extract clean vocals from full mixes for training data
- **MusicGen Melody Backbone**: Leverages Meta's `facebook/musicgen-melody` for melody-conditioned generation
- **LoRA Fine-tuning**: Memory-efficient training on 16-24GB VRAM GPUs using PEFT
- **30s Chunk Processing**: Handles arbitrary-length inputs with crossfade overlap
- **Audio Export**: Outputs both WAV (lossless) and MP3 (320kbps) formats
- **Loudness Normalization**: LUFS-targeted (-14 LUFS) and peak normalization

## Installation

### Prerequisites

- Python 3.10+
- CUDA 11.8+ (for GPU training)
- FFmpeg (for MP3 support): `sudo apt install ffmpeg` / `brew install ffmpeg`

### Install the LLM / core model only (no GUI)

Two independent installers — the core setup never installs GUI
dependencies, and GUI setup never installs the model stack. Train and
use the CLI without any GUI; add a GUI only when you want one.

```bash
cd vocal_to_remix
./setup.sh                     # core LLM: venv + PyTorch/AudioCraft/Demucs (requirements.txt)
# equivalently, manual install:
# pip install -r requirements.txt
# pip install --no-deps xformers==0.0.36 audiocraft==1.3.0
source activate.sh
python src/3_train.py --config configs/train_config.yaml   # train (no GUI needed)
```

### Install a GUI only when wanted

```bash
./setup_gui.sh                 # PHP GUI: installs/checks PHP 8+ only, no pip packages
./setup_gui.sh --install-gradio  # additionally: Gradio deps for src/5_gui.py (needs core venv)
php -S 127.0.0.1:8080 -t .     # serve PHP GUI -> http://127.0.0.1:8080/php_gui/
```

(Or pass `--with-gui` to `setup.sh` to install the Gradio deps together
with the core stack.)

### Verify Installation

```bash
python -c "import torch; import audiocraft; import demucs; print('All packages OK')"
```

## Directory Structure

```
vocal_to_remix/
├── configs/
│   └── train_config.yaml       # All hyperparameters
├── data/
│   ├── raw_remixes/            # PUT NEW FULL REMIX FILES HERE
│   ├── processed_archive/      # Raw files moved here after processing (auto)
│   └── processed/              # Generated .flac training pairs + train/val.jsonl
├── src/
│   ├── 1_prepare_dataset.py    # Data preparation pipeline
│   ├── 2_dataset_loader.py     # PyTorch Dataset & Collator
│   ├── 3_train.py              # Training loop with LoRA
│   ├── 4_inference.py          # Generation CLI
│   └── 5_gui.py                # Gradio GUI for testing the model
├── php_gui/                    # PHP GUI (recommended): index.php + api/
├── checkpoints/                # Model checkpoints (auto-created)
├── requirements.txt            # Core LLM deps only
├── requirements-gui.txt        # Optional Gradio GUI deps (install on demand)
├── setup.sh / setup.py         # Core LLM installer (--with-gui optional)
├── setup_gui.sh                # GUI-only installer (PHP + optional Gradio)
└── README.md
```

## Quick Start

### 1. Prepare Training Data

Place your full remix tracks (with vocals) in `data/raw_remixes/`:

```bash
# Supported formats: .wav, .mp3, .flac, .ogg
ls data/raw_remixes/
# track1.wav  track2.mp3  track3.flac ...
```

Run the data preparation pipeline (uses GPU for Demucs):

```bash
python src/1_prepare_dataset.py --config configs/train_config.yaml
```

This will:
- Separate vocals from instrumentals using Demucs
- Resample everything to 32kHz
- Slice into 30-second synchronized chunks
- Save chunks as lossless **FLAC** (`.flac`, ~35–45% smaller than WAV,
  fast read/write via soundfile; set `processed_format: "ogg"` in the
  config only if you prefer much smaller lossy files)
- Generate `data/processed/train.jsonl` and `val.jsonl` (incremental:
  existing pairs/manifests are kept and appended to)
- **Move each successfully processed raw file to
  `data/processed_archive/`**, so re-running the script only processes
  newly added files. Use `--no-archive` to keep raw files in place.

### 2. Train the Model

```bash
# Basic training (24GB VRAM recommended)
python src/3_train.py --config configs/train_config.yaml

# Resume from checkpoint
python src/3_train.py --config configs/train_config.yaml --resume checkpoints/checkpoint_epoch_5.pt

# CPU-only (very slow)
python src/3_train.py --config configs/train_config.yaml --device cpu
```

Training outputs checkpoints to `checkpoints/` every epoch.

### 2b. Test the Model in the GUI (PHP — recommended)

A PHP frontend (`php_gui/`) uploads the vocal to the server and runs the
Python inference CLI (`src/4_inference.py`) as a background job, polling
for completion in the browser:

```bash
# From the project root (parent of vocal_to_remix/), after ./setup.sh + source activate.sh:
php -S 127.0.0.1:8080 -t vocal_to_remix
# → open http://127.0.0.1:8080/php_gui/
```

Upload a vocal → style preset/prompt → checkpoint (or base pretrained
model) → **Generate remix** → play/download WAV/MP3. Jobs and logs live
in `outputs/jobs/<id>/`. The Python binary is auto-detected
(`$VOCAL_PY` env → `venv/bin/python` → `python3`; override in
`php_gui/config.php`). For Apache/nginx+php-fpm, point the document root
at the project root and allow PHP execution under `php_gui/` (details in
`php_gui/README.md`).
MP3 output additionally needs `ffmpeg` on the server.

### 2c. Alternative: Gradio GUI

```bash
python src/5_gui.py                       # http://127.0.0.1:7860
python src/5_gui.py --server-name 0.0.0.0 --server-port 7860 --share  # network/public link
```

Upload a vocal, choose a style preset or type a prompt, pick a checkpoint
(or the base pretrained model for a first smoke test before training),
then **Generate remix**. Play/download WAV or MP3 in the browser;
generations are also saved under `outputs/`. The model loads lazily on
the first Generate click, and reloads only when checkpoint/device changes.

### 3. Generate Remixes

```bash
# Basic inference
python src/4_inference.py \
  --vocal_path path/to/vocal.wav \
  --prompt "upbeat house remix, 128 bpm, energetic" \
  --output_path output/remix.wav

# Generate MP3
python src/4_inference.py \
  --vocal_path vocal.mp3 \
  --prompt "chill lo-fi beat, 90 bpm" \
  --output_path remix.mp3 \
  --format mp3

# Custom generation parameters
python src/4_inference.py \
  --vocal_path vocal.wav \
  --prompt "aggressive dubstep drop, 140 bpm" \
  --output_path remix.wav \
  --temperature 1.2 \
  --top_k 300 \
  --cfg_coef 4.0
```

## Configuration

All hyperparameters in `configs/train_config.yaml`:

```yaml
# Audio
sample_rate: 32000
chunk_duration: 30.0
min_chunk_duration: 10.0
silence_threshold: 0.01
processed_format: "flac"     # flac (lossless) | wav | ogg (lossy)
compression_level: 1.0       # 0.0-1.0 for FLAC/OGG
move_processed_to_archive: true
archive_data_dir: "data/processed_archive"

# Training
batch_size: 2
gradient_accumulation_steps: 4
learning_rate: 1e-4
num_epochs: 10
mixed_precision: "bf16"  # "fp16", "bf16", or "no"

# LoRA
use_lora: true
lora_rank: 16
lora_alpha: 32

# Paths
raw_data_dir: "data/raw_remixes"
processed_data_dir: "data/processed"
checkpoint_dir: "checkpoints"
```

## GPU Memory Requirements

| Configuration | VRAM Usage | Notes |
|---------------|------------|-------|
| LoRA (rank=16), batch=2, grad_accum=4, bf16 | ~18GB | Recommended for 24GB cards |
| LoRA (rank=8), batch=1, grad_accum=8, bf16 | ~12GB | Works on 16GB cards |
| Full fine-tune, batch=1 | ~28GB+ | Requires 40GB+ (A100/H100) |

## Training on Instruments (piano, bass, drums, ...)

The conditioning input doesn't have to be vocals. `1_prepare_dataset.py`
takes a `--condition-stem` (Demucs `htdemucs` stems); the training target
is always the remaining stems summed:

```bash
python src/1_prepare_dataset.py --condition-stem drums   # also: bass, other
# or set condition_stem in configs/train_config.yaml
```

| Conditioning | Works? | Notes |
|---|---|---|
| Piano / keys, guitar, synths | ✅ Yes | Use stem `other` (htdemucs has no piano stem). Melodic content matches MusicGen's chroma/melody conditioning. |
| Bass lines/loops | ✅ Yes | Stem `bass`. Melodic + rhythmic, transfers well. Lower `silence_threshold` if bass is sparse. |
| Drum **loops** | ⚠️ Partially | Stem `drums`. Chroma carries pitch, not rhythm/timbre, so expect loose groove following. Lower `silence_threshold` (e.g. 0.002) — hits are sparse. |
| One-shot samples (single kick/hat/pluck) | ❌ Not directly | A <1s hit has no melody/context. First sequence one-shots into a bar/loop pattern at your target BPM (e.g. kick on every beat), or use loop packs. |

Tips: you can mix stems in one dataset across runs (each manifest row
records `condition_stem`, and the prompt is prefixed, e.g. "drum groove
electronic remix…" / "bassline electronic remix…"). Good paired sources:
MusDB18 / Demucs stems from your own mixes, Slakh2100 (synthetic
multitracks with piano/bass/drums stems), MAESTRO (piano), Freesound loops.
At inference the GUI/CLI conditioning file simply becomes your
piano/bass/drum-loop recording instead of a vocal.

## Prompt Engineering Tips

Effective prompts for MusicGen:

```
# Genre + Energy + BPM
"energetic house remix, 128 bpm, driving bassline"
"melodic techno, 125 bpm, atmospheric pads"
"aggressive dubstep drop, 140 bpm, heavy bass"
"chill lo-fi hip hop beat, 90 bpm, vinyl crackle"
"uplifting trance, 138 bpm, euphoric breakdown"
"minimal deep house, 122 bpm, subtle percussion"

# Add instrumentation hints
"with punchy kick and crisp hi-hats"
"featuring lush synth pads and arpeggios"
"with distorted bass and vocal chops"
```

## Troubleshooting

### Demucs Separation Fails
```bash
# Ensure ffmpeg is installed
ffmpeg -version

# Try CPU mode if OOM
# Edit 1_prepare_dataset.py: separator = DemucsSeparator(device="cpu")
```

### CUDA Out of Memory
- Reduce `batch_size` to 1
- Increase `gradient_accumulation_steps` to 8
- Enable `mixed_precision: "bf16"`
- Reduce `lora_rank` to 8

### Poor Generation Quality
- Train for more epochs (20+)
- Use more diverse training data
- Adjust `cfg_coef` (2.5-5.0)
- Try different `temperature` (0.8-1.2)

## License

MIT License - see LICENSE file for details.

## Acknowledgments

- [AudioCraft](https://github.com/facebookresearch/audiocraft) by Meta Research
- [Demucs](https://github.com/facebookresearch/demucs) by Meta Research
- [PEFT](https://github.com/huggingface/peft) by Hugging Face