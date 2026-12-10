# Vocal-to-Remix: AI Music Generation Pipeline

An end-to-end Python machine learning pipeline that transforms isolated vocal tracks into full stereo remixes using a fine-tuned MusicGen Melody model.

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

### Install Dependencies

```bash
cd vocal_to_remix
pip install -r requirements.txt
pip install --no-deps xformers==0.0.36 audiocraft==1.3.0
```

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
│   ├── raw_remixes/            # PUT YOUR FULL REMIX FILES HERE
│   └── processed/              # Generated training pairs (auto-created)
├── src/
│   ├── 1_prepare_dataset.py    # Data preparation pipeline
│   ├── 2_dataset_loader.py     # PyTorch Dataset & Collator
│   ├── 3_train.py              # Training loop with LoRA
│   └── 4_inference.py          # Generation CLI
├── checkpoints/                # Model checkpoints (auto-created)
├── requirements.txt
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
- Generate `data/processed/train.jsonl` and `val.jsonl`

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