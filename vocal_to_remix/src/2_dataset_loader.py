#!/usr/bin/env python3
"""
Custom PyTorch Dataset for Vocal-to-Remix Training

Loads paired vocal/remix audio chunks and text prompts,
returns tensors formatted for MusicGen Melody fine-tuning.

Chunks are read with soundfile/libsndfile, so the compressed .flac
files written by 1_prepare_dataset.py (lossless, ~40% smaller than
.wav) load transparently - legacy .wav pairs keep working too.
"""

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass

import torch
import torchaudio
import soundfile as sf
from torch.utils.data import Dataset, DataLoader
import numpy as np
from tqdm import tqdm

from audiocraft.data.audio import audio_read
from audiocraft.data.audio_utils import convert_audio
from audiocraft.models import MusicGen


@dataclass
class DatasetItem:
    """Single dataset item returned by __getitem__."""
    vocal_waveform: torch.Tensor      # [1, T] - conditioning vocal audio
    remix_waveform: torch.Tensor      # [1, T] - target remix audio
    text_prompt: str                  # Style description
    duration: float                   # Duration in seconds


class VocalRemixDataset(Dataset):
    """
    PyTorch Dataset for vocal-conditioned remix generation.
    
    Each item contains:
    - vocal_waveform: Mono audio at 32kHz for melody conditioning
    - remix_waveform: Target full remix audio at 32kHz
    - text_prompt: Style/genre description
    """
    
    def __init__(
        self,
        manifest_path: Union[str, Path],
        sample_rate: int = 32000,
        segment_duration: float = 30.0,
        max_length: Optional[int] = None,
        random_crop: bool = True,
        augment: bool = False,
    ):
        """
        Args:
            manifest_path: Path to JSONL manifest with vocal_path, remix_path, duration, description
            sample_rate: Target sample rate (32000 for MusicGen)
            segment_duration: Duration of each segment in seconds
            max_length: Maximum number of samples to load (for debugging)
            random_crop: Whether to randomly crop segments during training
            augment: Whether to apply audio augmentations
        """
        self.sample_rate = sample_rate
        self.segment_samples = int(segment_duration * sample_rate)
        self.random_crop = random_crop
        self.augment = augment
        self.manifest_path = Path(manifest_path)

        self.items = self._load_manifest(manifest_path, max_length)
        print(f"Loaded {len(self.items)} samples from {manifest_path}")
    
    def _load_manifest(self, manifest_path: Union[str, Path], max_length: Optional[int]) -> List[Dict]:
        """Load JSONL manifest file."""
        items = []
        with open(manifest_path, 'r') as f:
            for i, line in enumerate(f):
                if max_length and i >= max_length:
                    break
                item = json.loads(line.strip())
                items.append(item)
        return items
    
    def __len__(self) -> int:
        return len(self.items)
    
    def _load_audio(self, path: Union[str, Path]) -> torch.Tensor:
        """Load audio via soundfile (fast libsndfile reader).

        Format-agnostic: reads the compressed .flac chunks produced by
        1_prepare_dataset.py as well as legacy .wav (and .ogg/.mp3).
        """
        audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
        waveform = torch.from_numpy(audio.T.copy())
        
        if sr != self.sample_rate:
            resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
            waveform = resampler(waveform)
        
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        
        return waveform
    
    def _crop_or_pad(self, waveform: torch.Tensor, target_length: int) -> torch.Tensor:
        """Crop or pad waveform to target length."""
        current_length = waveform.shape[-1]
        
        if current_length == target_length:
            return waveform
        elif current_length > target_length:
            if self.random_crop:
                start = random.randint(0, current_length - target_length)
            else:
                start = (current_length - target_length) // 2
            return waveform[:, start:start + target_length]
        else:
            padding = target_length - current_length
            return torch.nn.functional.pad(waveform, (0, padding))
    
    def _apply_augmentation(self, waveform: torch.Tensor) -> torch.Tensor:
        """Apply random audio augmentations."""
        if not self.augment:
            return waveform
        
        # Random gain
        if random.random() < 0.3:
            gain_db = random.uniform(-6, 6)
            gain = 10 ** (gain_db / 20)
            waveform = waveform * gain
        
        # Random polarity flip
        if random.random() < 0.1:
            waveform = -waveform
        
        return waveform
    
    def _resolve_path(self, manifest_entry_path: Union[str, Path]) -> Path:
        """Resolve a manifest-relative audio path robustly.

        Manifests written by 1_prepare_dataset.py store paths relative to
        the data folder (e.g. ``processed/pair_0000_vocal.flac``), while the
        manifest itself lives at ``data/processed/train.jsonl``.  Try, in
        order: as-is (absolute or CWD-relative), relative to the manifest's
        parent folder, and relative to its grandparent (the data folder -
        the case above).  The first existing candidate wins.
        """
        path = Path(manifest_entry_path)
        if path.is_absolute():
            return path
        candidates = [
            path,
            self.manifest_path.parent / path,
            self.manifest_path.parent.parent / path,
            Path.cwd() / "data" / path,
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
        return self.manifest_path.parent.parent / path

    def __getitem__(self, idx: int) -> DatasetItem:
        item = self.items[idx]

        vocal_path = self._resolve_path(item['vocal_path'])
        remix_path = self._resolve_path(item['remix_path'])
        
        vocal_wave = self._load_audio(vocal_path)
        remix_wave = self._load_audio(remix_path)
        
        min_len = min(vocal_wave.shape[-1], remix_wave.shape[-1])
        vocal_wave = vocal_wave[:, :min_len]
        remix_wave = remix_wave[:, :min_len]
        
        vocal_wave = self._crop_or_pad(vocal_wave, self.segment_samples)
        remix_wave = self._crop_or_pad(remix_wave, self.segment_samples)
        
        vocal_wave = self._apply_augmentation(vocal_wave)
        remix_wave = self._apply_augmentation(remix_wave)
        
        text_prompt = item.get('description', 'electronic remix')
        duration = item.get('duration', self.segment_samples / self.sample_rate)
        
        return DatasetItem(
            vocal_waveform=vocal_wave,
            remix_waveform=remix_wave,
            text_prompt=text_prompt,
            duration=duration
        )


class MusicGenCollator:
    """
    Collator that prepares batches for MusicGen training.
    Handles tokenization of target audio and conditioning preparation.
    """
    
    def __init__(
        self,
        musicgen_model: MusicGen,
        max_text_tokens: int = 256,
        device: str = "cuda"
    ):
        self.model = musicgen_model
        self.max_text_tokens = max_text_tokens
        self.device = device
        self.text_tokenizer = musicgen_model.lm.tokenizer
        self.audio_tokenizer = musicgen_model.compression_model
    
    def __call__(self, batch: List[DatasetItem]) -> Dict[str, torch.Tensor]:
        vocal_waves = torch.stack([item.vocal_waveform for item in batch])
        remix_waves = torch.stack([item.remix_waveform for item in batch])
        text_prompts = [item.text_prompt for item in batch]
        durations = torch.tensor([item.duration for item in batch])
        
        vocal_waves = vocal_waves.to(self.device)
        remix_waves = remix_waves.to(self.device)
        
        with torch.no_grad():
            remix_codes, remix_scale = self.audio_tokenizer.encode(remix_waves)
            vocal_codes, vocal_scale = self.audio_tokenizer.encode(vocal_waves)
        
        text_tokens = self.text_tokenizer(text_prompts, padding=True, 
                                          truncation=True, max_length=self.max_text_tokens,
                                          return_tensors="pt").to(self.device)
        
        return {
            'vocal_codes': vocal_codes,
            'vocal_scale': vocal_scale,
            'remix_codes': remix_codes,
            'remix_scale': remix_scale,
            'text_tokens': text_tokens,
            'durations': durations,
            'vocal_waveforms': vocal_waves,
            'remix_waveforms': remix_waves,
        }


def create_dataloaders(
    train_manifest: Union[str, Path],
    val_manifest: Union[str, Path],
    config: Dict,
    musicgen_model: MusicGen,
) -> Tuple[DataLoader, DataLoader]:
    """Create train and validation dataloaders."""
    
    train_dataset = VocalRemixDataset(
        manifest_path=train_manifest,
        sample_rate=config['sample_rate'],
        segment_duration=config['chunk_duration'],
        random_crop=True,
        augment=True,
    )
    
    val_dataset = VocalRemixDataset(
        manifest_path=val_manifest,
        sample_rate=config['sample_rate'],
        segment_duration=config['chunk_duration'],
        random_crop=False,
        augment=False,
    )
    
    collator = MusicGenCollator(musicgen_model, device=config.get('device', 'cuda'))
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=config['num_workers'],
        pin_memory=config['pin_memory'],
        prefetch_factor=config['prefetch_factor'],
        collate_fn=collator,
        drop_last=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['num_workers'],
        pin_memory=config['pin_memory'],
        prefetch_factor=config['prefetch_factor'],
        collate_fn=collator,
        drop_last=False,
    )
    
    return train_loader, val_loader


if __name__ == "__main__":
    import yaml
    
    with open("configs/train_config.yaml", 'r') as f:
        config = yaml.safe_load(f)
    
    dataset = VocalRemixDataset(
        manifest_path=config['train_manifest'],
        sample_rate=config['sample_rate'],
        segment_duration=config['chunk_duration'],
    )
    
    print(f"Dataset size: {len(dataset)}")
    if len(dataset) > 0:
        sample = dataset[0]
        print(f"Sample shapes - vocal: {sample.vocal_waveform.shape}, remix: {sample.remix_waveform.shape}")
        print(f"Sample prompt: {sample.text_prompt}")
        print(f"Sample duration: {sample.duration}")