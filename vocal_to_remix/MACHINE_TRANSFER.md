# Machine Transfer Quick Reference

## Option 1: Docker (Recommended - Most Reliable)

### On Source Machine
```bash
# Build image
docker build -t vocal-to-remix:latest .

# Save image to file
docker save vocal-to-remix:latest | gzip > vocal-to-remix.tar.gz

# Copy checkpoints separately (or mount at runtime)
tar -czf checkpoints.tar.gz checkpoints/
```

### On Target Machine
```bash
# Load image
docker load < vocal-to-remix.tar.gz

# Extract checkpoints
tar -xzf checkpoints.tar.gz

# Run with docker-compose
docker-compose up -d dev

# Enter container
docker-compose exec dev bash

# Or run training directly
docker-compose run --rm train

# Or run inference
docker-compose run --rm infer python src/4_inference.py --vocal_path /app/data/raw_remixes/vocal.wav --prompt "house 128bpm" --output_path /app/output/remix.wav
```

---

## Option 2: Automated Setup Script (Linux/macOS)

### On Source Machine - Prepare Transfer Package
```bash
cd vocal_to_remix

# Export trained model
python export_model.py export --checkpoint checkpoints/best_model.pt --config configs/train_config.yaml --output ~/vocal_to_remix_model.tar.gz

# Create transfer package (exclude venv, __pycache__, data/processed)
tar --exclude='venv' --exclude='__pycache__' --exclude='data/processed' --exclude='*.pyc' -czf ~/vocal_to_remix_transfer.tar.gz .
```

### On Target Machine
```bash
# Extract
tar -xzf ~/vocal_to_remix_transfer.tar.gz -C ~/vocal_to_remix
cd ~/vocal_to_remix

# Run setup (auto-detects GPU, installs correct PyTorch)
./setup.sh --model-path ~/vocal_to_remix_model.tar.gz

# Activate
source activate.sh

# Verify
python -c "import torch; print(torch.cuda.get_device_name(0))"
```

---

## Option 3: Python Setup Script (Cross-platform)

### On Target Machine
```bash
cd vocal_to_remix

# Run Python setup (works on Windows too)
python setup.py --model-path ~/vocal_to_remix_model.tar.gz

# Activate
# Windows:
activate.bat
# Linux/macOS:
source activate.sh
```

---

## Option 4: Manual Transfer (Minimal)

### Files to Copy
```
vocal_to_remix/
├── configs/train_config.yaml      ✓ Required
├── src/                           ✓ Required
├── requirements.txt               ✓ Required
├── README.md                      ✓ Helpful
├── TRAINING_GUIDE.md              ✓ Helpful
├── checkpoints/best_model.pt      ✓ Required (your trained model)
├── export_model.py                ✓ For future exports
├── setup.sh / setup.py            ✓ For target setup
└── Dockerfile                     ✓ For containerization
```

### Don't Copy
```
├── venv/                          ✗ Recreate on target
├── __pycache__/                   ✗ Recreate on target
├── data/processed/                ✗ Regenerate on target
├── *.pyc                          ✗ Recreate on target
└── .git/                          ✗ Optional
```

---

## GPU-Specific Config Adjustments

After transfer, edit `configs/train_config.yaml` for target GPU:

| GPU VRAM | batch_size | grad_accum | lora_rank | mixed_precision |
|----------|------------|------------|-----------|-----------------|
| 24GB+    | 2          | 4          | 16        | bf16            |
| 16GB     | 1          | 8          | 8         | bf16            |
| 12GB     | 1          | 16         | 8         | fp16            |
| 8GB      | 1          | 32         | 4         | fp16            |
| CPU only | 1          | 1          | 4         | no              |

**Effective batch size** = batch_size × grad_accum (target: 8-16)

---

## Verify Transfer Works

```bash
# 1. Check environment
source activate.sh
python -c "
import torch, audiocraft, demucs
print(f'PyTorch: {torch.__version__}')
print(f'CUDA: {torch.version.cuda}')
print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU\"}')
"

# 2. Test model loads
python -c "
from audiocraft.models import MusicGen
model = MusicGen.get_pretrained('facebook/musicgen-melody', device='cpu')
print('✓ Pretrained model loads')
"

# 3. Test your checkpoint
python -c "
import torch
ckpt = torch.load('checkpoints/best_model.pt', map_location='cpu')
print(f'Checkpoint keys: {list(ckpt.keys())}')
print(f'Epoch: {ckpt.get(\"epoch\", \"unknown\")}')
print(f'Best val loss: {ckpt.get(\"best_val_loss\", \"unknown\")}')
"

# 4. Quick inference test
python src/4_inference.py --vocal_path data/raw_remixes/test_vocal.wav --prompt "test" --output_path /tmp/test.wav --checkpoint checkpoints/best_model.pt
```

---

## Common Issues & Fixes

| Issue | Fix |
|-------|-----|
| `CUDA out of memory` | Reduce batch_size, increase grad_accum, use fp16 |
| `ffmpeg not found` | `apt install ffmpeg` / `brew install ffmpeg` |
| `Demucs separation fails` | Check ffmpeg, try `--device cpu` in 1_prepare_dataset.py |
| `Model loads but poor quality` | Train more epochs, check prompt format, verify data preprocessing |
| `Import errors` | Run `pip install -r requirements.txt` in activated venv |
| `Permission denied` | `chmod +x setup.sh activate.sh` |

---

## Cloud Deployment (RunPod, Lambda, Vast.ai)

```bash
# On cloud instance with GPU
git clone <your-repo> vocal_to_remix
cd vocal_to_remix

# Quick setup
./setup.sh

# Or with Docker
docker run --gpus all -it -v $(pwd)/data:/app/data -v $(pwd)/checkpoints:/app/checkpoints vocal-to-remix:latest bash

# Train
python src/3_train.py --config configs/train_config.yaml

# Download results
scp user@cloud:~/vocal_to_remix/checkpoints/best_model.pt ./checkpoints/
```