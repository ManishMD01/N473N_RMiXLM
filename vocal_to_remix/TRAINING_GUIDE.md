# Vocal-to-Remix Training Guide: Complete Step-by-Step

This guide walks you through training the Vocal-to-Remix model on your own dataset of vocal + remix pairs.

---

## Prerequisites Checklist

Before starting, ensure you have:

- [ ] **NVIDIA GPU** with 16-24GB VRAM (RTX 3090/4090, A10G, A100)
- [ ] **CUDA 11.8+** and cuDNN installed
- [ ] **FFmpeg** for audio processing: `sudo apt install ffmpeg` (Linux) / `brew install ffmpeg` (macOS)
- [ ] **Python 3.10+** with `pip` and `venv`
- [ ] **~50-100GB disk space** for dataset + checkpoints
- [ ] **Your remix collection**: Full tracks (vocals + instrumental) in `.wav`, `.mp3`, or `.flac`

---

## Step 1: Environment Setup

```bash
# 1. Clone/navigate to project
cd /path/to/vocal_to_remix

# 2. Create virtual environment
python3 -m venv venv
source venv/bin/activate  # Linux/macOS
# venv\Scripts\activate   # Windows

# 3. Upgrade pip and install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Verify key packages
python -c "
import torch
import torchaudio
import audiocraft
import demucs
print(f'PyTorch: {torch.__version__}')
print(f'CUDA: {torch.version.cuda}')
print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only"}')
print(f'AudioCraft: {audiocraft.__version__}')
"
```

**Expected output:** PyTorch 2.3+, CUDA 11.8+, GPU detected.

---

## Step 2: Prepare Your Training Data

### 2.1 Organize Source Files

Place your **full remix tracks** (with vocals baked in) into `data/raw_remixes/`:

```bash
mkdir -p data/raw_remixes

# Example: copy your tracks
cp ~/Music/my_remixes/*.wav data/raw_remixes/
cp ~/Music/my_remixes/*.mp3 data/raw_remixes/
cp ~/Music/my_remixes/*.flac data/raw_remixes/

# Verify
ls data/raw_remixes/ | head -20
# track_01.wav
# track_02.mp3
# track_03.flac
```

**Requirements for source tracks:**
- Must contain **vocals + full instrumental** (the final remix)
- Duration: **30 seconds to 10+ minutes** each
- Quality: 44.1kHz or 48kHz, 16/24-bit preferred
- Genre diversity helps: house, techno, dubstep, trance, lo-fi, etc.
- **Minimum 20 tracks** for usable results; **100+ tracks** for good results

### 2.2 Configure Data Processing

Edit `configs/train_config.yaml` if needed:

```yaml
# Key settings for data prep
sample_rate: 32000           # MusicGen native rate (don't change)
chunk_duration: 30.0         # Max context window (don't change)
min_chunk_duration: 10.0     # Discard chunks shorter than this
silence_threshold: 0.01      # RMS threshold to skip silent vocal chunks

# Data paths
raw_data_dir: "data/raw_remixes"
processed_data_dir: "data/processed"
train_manifest: "data/processed/train.jsonl"
val_manifest: "data/processed/val.jsonl"
val_split_ratio: 0.1         # 10% for validation

# Processed chunk storage: flac = lossless & ~40% smaller than WAV (recommended)
processed_format: "flac"     # flac | wav | ogg (lossy)
compression_level: 1.0       # 0.0 fastest - 1.0 smallest

# Move each processed raw file out of raw_data_dir into the archive so
# re-running data prep never re-processes the same track
move_processed_to_archive: true
archive_data_dir: "data/processed_archive"
```

### 2.3 Run Data Preparation

```bash
# This uses GPU for Demucs separation (takes 2-5 min per track)
python src/1_prepare_dataset.py --config configs/train_config.yaml
```

**What happens:**
1. Demucs separates each track → `vocals.wav` + `no_vocals.wav`
2. Both resampled to 32kHz mono
3. Sliced into synchronized 30-second chunks
4. Silent vocal chunks discarded (RMS < 0.01)
5. Pairs saved as compressed `pair_XXXX_vocal.flac` + `pair_XXXX_remix.flac`
   (lossless FLAC via libsndfile: ~35–45% smaller than WAV, fast read/write;
   the loader reads `.flac` transparently)
6. Manifests written: `train.jsonl` (~90%) + `val.jsonl` (~10%)
7. Each successfully processed raw file is **moved** from
   `data/raw_remixes/` to `data/processed_archive/`, so re-running this
   script only processes newly added files. Pair numbering and manifests
   are incremental (existing pairs are kept, never overwritten).
   Failed/empty tracks stay in `raw_remixes/` for retry; use
   `--no-archive` to disable the move.

**Expected output:**
```
Found 25 new audio file(s) to process (format=flac, ...)
Processing: track_01.wav
Created 8 chunk pair(s); archived raw file -> data/processed_archive/track_01.wav
...
Done! Added 187 training + 21 validation pairs (format=flac)
Totals: 187 train + 21 val pairs
```

### 2.4 Verify Processed Data

```bash
# Check manifest format
head -3 data/processed/train.jsonl
# {"vocal_path": "processed/pair_0000_vocal.flac", "remix_path": "processed/pair_0000_remix.flac", "duration": 30.0, "description": "energetic house remix, 128 bpm", "source_file": "track_01.wav"}

# Count pairs
wc -l data/processed/train.jsonl data/processed/val.jsonl

# Listen to a sample pair
ffplay -nodisp -autoexit data/processed/pair_0000_vocal.flac
ffplay -nodisp -autoexit data/processed/pair_0000_remix.flac

# Confirm processed raw files were archived (raw_remixes/ should be empty)
ls data/raw_remixes/        # -> nothing (new tracks go here)
ls data/raw_remixes/ >/dev/null; ls data/processed_archive/ | head
```

---

## Step 3: Configure Training

### 3.1 Review Training Config

Key parameters in `configs/train_config.yaml`:

```yaml
# Model
model_name: "facebook/musicgen-melody"   # Pretrained backbone
use_lora: true                           # Enable LoRA (required for <24GB VRAM)
lora_rank: 16                            # LoRA rank (8=less VRAM, 32=more capacity)
lora_alpha: 32                           # LoRA scaling
lora_dropout: 0.1
lora_target_modules: ["q_proj", "v_proj", "k_proj", "out_proj"]

# Training
batch_size: 2                            # Per-GPU batch size
gradient_accumulation_steps: 4           # Effective batch = 2*4=8
learning_rate: 1e-4                      # LoRA learning rate
weight_decay: 0.01
num_epochs: 10                           # Increase to 20-30 for better quality
warmup_steps: 500
max_grad_norm: 1.0

# Precision
mixed_precision: "bf16"                  # "bf16" (Ampere+), "fp16" (older), "no"

# Checkpointing
save_every_n_epochs: 1
checkpoint_dir: "checkpoints"
max_checkpoints: 3

# Hardware
num_workers: 4                           # DataLoader workers
pin_memory: true
prefetch_factor: 2
device: "cuda"                           # Auto-detected if not set
```

### 3.2 Adjust for Your GPU

| GPU VRAM | batch_size | grad_accum | lora_rank | mixed_precision |
|----------|------------|------------|-----------|-----------------|
| 24GB (3090/4090) | 2 | 4 | 16 | bf16 |
| 16GB (3080/4080) | 1 | 8 | 8 | bf16 |
| 12GB (3060) | 1 | 16 | 8 | fp16 |
| 40GB+ (A100) | 4 | 2 | 32 | bf16 |

**Effective batch size** = `batch_size × gradient_accumulation_steps` (aim for 8-16)

---

## Step 4: Start Training

### 4.1 Basic Training Run

To commit and push checkpoint files automatically while training, start the
watcher in a separate terminal first:

```bash
python3 sync_checkpoints.py
```

Then run training in another terminal from `vocal_to_remix/`:

```bash
# Start training (logs to console + checkpoints/training.log)
python src/3_train.py --config configs/train_config.yaml
```

The watcher checks every 30 seconds, waits until checkpoint files stop changing,
and commits/pushes only `checkpoints/*.pt`. Stop it with Ctrl+C after training.
Use `python sync_checkpoints.py --once` to check and push one time. Checkpoints
over 95 MiB must be configured with Git LFS before they can be synced; from the
repository root, for example:

```bash
git lfs install
git lfs track "vocal_to_remix/checkpoints/*.pt"
git add .gitattributes
git commit -m "chore: track model checkpoints with Git LFS"
git push
```

Git LFS has separate storage and bandwidth quotas. If a normal GitHub push
rejects a checkpoint for exceeding its file-size limit, configure LFS before
training or adding that checkpoint.

### 4.2 Resume from Checkpoint

```bash
# If interrupted, resume from latest checkpoint
python src/3_train.py --config configs/train_config.yaml --resume checkpoints/checkpoint_epoch_5.pt
```

### 4.3 Monitor Training

**Watch logs in another terminal:**
```bash
tail -f checkpoints/training.log
```

**Key metrics to watch:**
```
Step 500 | Loss: 2.145 | PPL: 8.54 | LR: 1.00e-04
Step 1000 | Loss: 1.823 | PPL: 6.19 | LR: 9.80e-05
Epoch 1 Val Loss: 1.756 | Val PPL: 5.79
```

- **Loss** should decrease from ~3.0 → ~1.5 over epochs
- **Perplexity (PPL)** should drop from ~20 → ~5
- **Val loss** should track train loss (gap < 0.3 = no overfitting)

### 4.4 Expected Timeline

| Dataset Size | Epochs | Time (RTX 4090) | Time (A10G) |
|--------------|--------|-----------------|-------------|
| 200 pairs | 10 | ~2 hours | ~3 hours |
| 500 pairs | 15 | ~6 hours | ~9 hours |
| 1000 pairs | 20 | ~15 hours | ~22 hours |

---

## Step 5: Evaluate & Select Best Model

### 5.1 Check Validation Loss

```bash
# View final validation metrics
grep "Val Loss" checkpoints/training.log

# Best model is auto-saved as checkpoints/best_model.pt
ls -la checkpoints/
# checkpoint_epoch_1.pt
# checkpoint_epoch_2.pt
# ...
# best_model.pt
# final_model.pt
```

### 5.2 Quick Inference Test

```bash
# Test with a vocal sample (not from training set!)
python src/4_inference.py \
  --vocal_path /path/to/test_vocal.wav \
  --prompt "energetic house remix, 128 bpm" \
  --output_path test_output.wav \
  --checkpoint checkpoints/best_model.pt

# Listen
ffplay -nodisp -autoexit test_output.wav
```

Or test interactively in the browser GUI (upload vocal → prompt/preset →
pick checkpoint → Generate; also works with the base pretrained model
before training):

```bash
python src/5_gui.py    # then open http://127.0.0.1:7860
```

### 5.3 Quality Checklist

- [ ] Vocals remain **intelligible and in-time**
- [ ] Instrumental matches **prompt style/genre**
- [ ] No **artifacts** (clicks, distortion, repetition)
- [ ] **Stereo width** sounds natural
- [ ] **Loudness** is reasonable (-14 LUFS target)

If quality is poor → train more epochs, add more data, or adjust prompt.

---

## Step 6: Advanced Training Tips

### 6.1 Curriculum Learning

Start with easier data, progress to harder:
```yaml
# configs/train_config.yaml - modify dataset loading
# Epoch 1-5: Only high-confidence pairs (high vocal RMS, clear genre tags)
# Epoch 6-10: Add medium-quality pairs
# Epoch 11+: All pairs
```

### 6.2 Data Augmentation

Enable in `VocalRemixDataset`:
```python
# In 2_dataset_loader.py, augment=True applies:
# - Random gain (±6dB)
# - Random polarity flip
# Add more: pitch shift, time stretch, noise injection
```

### 6.3 Better Prompts for Training Data

The `description` field in JSONL becomes the training prompt. Improve it:

```bash
# Option A: Manual curation
# Edit data/processed/train.jsonl - replace generic descriptions

# Option B: Auto-tag with Essentia/MSD (requires separate script)
# python scripts/auto_tag.py --input data/processed/ --output tagged.jsonl
```

**Good training prompts:**
```
"driving techno remix, 126 bpm, rolling bassline, minimal percussion"
"uplifting progressive house, 128 bpm, euphoric supersaw lead, sidechain kick"
"aggressive dubstep, 140 bpm, half-time drums, growl bass, vocal chops"
"chill lo-fi hip hop, 85 bpm, dusty drums, jazz chords, vinyl texture"
```

### 6.4 LoRA Rank Tuning

| Rank | Parameters | VRAM | Capacity | Best For |
|------|------------|------|----------|----------|
| 8 | ~0.5M | Low | Limited | Small datasets (<200 pairs) |
| 16 | ~1M | Medium | Good | Standard (200-1000 pairs) |
| 32 | ~2M | High | High | Large datasets (1000+ pairs) |
| 64 | ~4M | Very High | Very High | Full fine-tune territory |

---

## Step 7: Production Inference

### 7.1 Optimized Generation Script

For production use, create a batch inference script:

```python
# scripts/batch_inference.py
from src.inference import RemixGenerator

generator = RemixGenerator(
    checkpoint_path="checkpoints/best_model.pt",
    config_path="configs/train_config.yaml"
)

vocal_files = [
    ("vocal_1.wav", "energetic house, 128 bpm"),
    ("vocal_2.wav", "melodic techno, 125 bpm"),
    ("vocal_3.wav", "chill lo-fi, 90 bpm"),
]

for vocal_path, prompt in vocal_files:
    out_path = vocal_path.replace(".wav", "_remix.wav")
    generator.generate(vocal_path, prompt, out_path, format="wav")
```

### 7.2 Handling Long Vocals (>30s)

The inference script automatically chunks with crossfade:
- **Chunk duration**: 30s (configurable)
- **Overlap**: 5s crossfade (configurable in `inference_overlap`)
- **No manual splitting needed**

### 7.3 Output Formats

```bash
# WAV (lossless, for further processing)
--format wav

# MP3 (320kbps, for distribution)
--format mp3
```

---

## Step 8: Troubleshooting

### 8.1 Common Errors

| Error | Cause | Fix |
|-------|-------|-----|
| `CUDA OOM` | Batch too large | Reduce `batch_size`, increase `gradient_accumulation_steps` |
| `Demucs not found` | Missing dependency | `pip install demucs` |
| `ffmpeg not found` | Missing system dep | `sudo apt install ffmpeg` |
| `Loss NaN` | LR too high / bad data | Lower LR to 5e-5, check data for silence |
| `Val loss >> Train loss` | Overfitting | Add dropout, more data, reduce epochs |
| `Vocals drift out of sync` | Chunk alignment issue | Check `slice_chunks` sync logic |

### 8.2 Debug Commands

```bash
# Check GPU memory
nvidia-smi -l 1

# Profile data loading
python -c "
from src.dataset_loader import VocalRemixDataset
ds = VocalRemixDataset('data/processed/train.jsonl')
print(len(ds))
print(ds[0].vocal_waveform.shape)
"

# Test single batch
python -c "
import torch
from src.dataset_loader import VocalRemixDataset, MusicGenCollator
from audiocraft.models import MusicGen
model = MusicGen.get_pretrained('facebook/musicgen-melody', device='cpu')
ds = VocalRemixDataset('data/processed/train.jsonl')
collator = MusicGenCollator(model, device='cpu')
batch = collator([ds[0], ds[1]])
print({k: v.shape for k, v in batch.items()})
"
```

---

## Step 9: Experiment Tracking (Optional)

### 9.1 Weights & Biases

Enable in config:
```yaml
use_wandb: true
wandb_project: "vocal-to-remix"
```

Then:
```bash
wandb login
python src/3_train.py --config configs/train_config.yaml
```

### 9.2 TensorBoard

```bash
# Add to training loop (modify 3_train.py)
from torch.utils.tensorboard import SummaryWriter
writer = SummaryWriter('runs/vocal_to_remix')
writer.add_scalar('Loss/train', loss, step)
writer.add_scalar('Loss/val', val_loss, epoch)

# View
tensorboard --logdir runs/
```

---

## Step 10: Checklist for Release

Before considering model "done":

- [ ] **Data**: 500+ training pairs, diverse genres
- [ ] **Training**: 15-20 epochs, val loss converged
- [ ] **Quality**: Manual listening test on 10+ unseen vocals
- [ ] **Prompts**: Test 5+ distinct style prompts per vocal
- [ ] **Artifacts**: No clicks, repetition, or vocal corruption
- [ ] **Latency**: Generation < 30s per 30s chunk on target hardware
- [ ] **Export**: WAV + MP3 both work, correct sample rate
- [ ] **Checkpoint**: `best_model.pt` copied to production location

---

## Appendix: File Reference

```
vocal_to_remix/
├── configs/train_config.yaml      # ← EDIT THIS for your setup
├── data/
│   ├── raw_remixes/               # ← PUT NEW TRACKS HERE (emptied into archive after prep)
│   ├── processed_archive/         # Processed raw files (auto-moved here)
│   └── processed/                 # Generated .flac pairs + manifests (don't edit)
├── src/
│   ├── 1_prepare_dataset.py       # Run per batch of new tracks (incremental)
│   ├── 2_dataset_loader.py        # Dataset + collator
│   ├── 3_train.py                 # ← RUN THIS to train
│   ├── 4_inference.py             # ← RUN THIS to generate (CLI)
│   └── 5_gui.py                   # ← RUN THIS to test in browser (Gradio GUI)
├── checkpoints/                   # Model weights (auto)
│   ├── best_model.pt              # ← USE THIS for inference/GUI
│   └── training.log               # Training metrics
├── outputs/                       # GUI generations (auto)
├── requirements.txt
└── README.md
```

---

## Support

- **Issues**: Check `checkpoints/training.log` for errors
- **Logs**: `tail -f checkpoints/training.log` during training
- **Community**: AudioCraft Discord, Demucs GitHub Discussions

---

*Happy training! 🎵*