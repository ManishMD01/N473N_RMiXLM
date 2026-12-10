#!/usr/bin/env python3
"""
Data Preparation Script for Vocal-to-Remix Pipeline

This script:
1. Scans raw remix audio files
2. Uses Demucs to separate vocals from instrumental
3. Resamples to 32kHz (MusicGen native rate)
4. Slices into 30-second synchronized chunks
5. Generates AudioCraft-compatible JSONL manifest
"""

import os
import json
import argparse
import subprocess
import warnings
from pathlib import Path
from typing import List, Tuple, Optional
from dataclasses import dataclass, asdict

import torch
import torchaudio
import soundfile as sf
import numpy as np
from tqdm import tqdm
import librosa

warnings.filterwarnings("ignore", category=UserWarning)


@dataclass
class AudioPair:
    """Represents a paired vocal/remix audio chunk."""
    vocal_path: str
    remix_path: str
    duration: float
    description: str = "energetic electronic remix"


class AudioProcessor:
    """Handles audio loading, resampling, and chunking."""
    
    def __init__(self, target_sr: int = 32000, chunk_duration: float = 30.0, 
                 min_chunk_duration: float = 10.0, silence_threshold: float = 0.01):
        self.target_sr = target_sr
        self.chunk_samples = int(chunk_duration * target_sr)
        self.min_chunk_samples = int(min_chunk_duration * target_sr)
        self.silence_threshold = silence_threshold
    
    def load_audio(self, path: str) -> Tuple[torch.Tensor, int]:
        """Load audio file and return waveform tensor and sample rate."""
        audio, sr = sf.read(path, dtype="float32", always_2d=True)
        waveform = torch.from_numpy(audio.T.copy())
        return waveform, sr
    
    def resample(self, waveform: torch.Tensor, orig_sr: int) -> torch.Tensor:
        """Resample waveform to target sample rate."""
        if orig_sr != self.target_sr:
            resampler = torchaudio.transforms.Resample(orig_sr, self.target_sr)
            waveform = resampler(waveform)
        return waveform
    
    def to_mono(self, waveform: torch.Tensor) -> torch.Tensor:
        """Convert to mono by averaging channels."""
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        return waveform
    
    def compute_rms(self, waveform: torch.Tensor, frame_length: int = 1024, hop_length: int = 512) -> np.ndarray:
        """Compute RMS energy for silence detection."""
        if waveform.dim() > 1:
            waveform = waveform.squeeze(0)
        waveform_np = waveform.numpy()
        rms = librosa.feature.rms(y=waveform_np, frame_length=frame_length, hop_length=hop_length)[0]
        return rms
    
    def is_silent(self, waveform: torch.Tensor) -> bool:
        """Check if audio chunk is mostly silent based on RMS."""
        rms = self.compute_rms(waveform)
        return np.mean(rms) < self.silence_threshold
    
    def slice_chunks(self, vocal: torch.Tensor, remix: torch.Tensor) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """Slice vocal and remix into synchronized chunks."""
        assert vocal.shape == remix.shape, "Vocal and remix must have same shape"
        
        total_samples = vocal.shape[-1]
        chunks = []
        
        for start in range(0, total_samples, self.chunk_samples):
            end = min(start + self.chunk_samples, total_samples)
            chunk_len = end - start
            
            if chunk_len < self.min_chunk_samples:
                continue
            
            vocal_chunk = vocal[:, start:end]
            remix_chunk = remix[:, start:end]
            
            if self.is_silent(vocal_chunk):
                continue
            
            chunks.append((vocal_chunk, remix_chunk))
        
        return chunks
    
    def save_chunk(self, waveform: torch.Tensor, path: Path):
        """Save audio chunk to file."""
        audio = waveform.detach().cpu().numpy().T
        sf.write(str(path), audio, self.target_sr, format="WAV", subtype="PCM_16")


class DemucsSeparator:
    """Wrapper for Demucs stem separation."""
    
    def __init__(self, model: str = "htdemucs", device: str = "cuda"):
        self.model = model
        self.device = device
        self._check_demucs()
    
    def _check_demucs(self):
        """Verify Demucs is available."""
        try:
            import demucs
        except ImportError:
            raise RuntimeError("Demucs not installed. Run: pip install demucs")
    
    def separate(self, input_path: str, output_dir: Path) -> Tuple[Path, Path]:
        """
        Separate audio into vocals and no_vocals (instrumental).
        Returns paths to vocals.wav and no_vocals.wav
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        cmd = [
            "python", "-m", "demucs.separate",
            "-n", self.model,
            "-d", self.device,
            "-o", str(output_dir),
            "--two-stems", "vocals",
            input_path
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"Demucs separation failed: {result.stderr}")
        
        input_stem = Path(input_path).stem
        vocals_path = output_dir / self.model / input_stem / "vocals.wav"
        no_vocals_path = output_dir / self.model / input_stem / "no_vocals.wav"
        
        if not vocals_path.exists() or not no_vocals_path.exists():
            raise FileNotFoundError(f"Demucs output not found at {vocals_path} or {no_vocals_path}")
        
        return vocals_path, no_vocals_path


def generate_description_from_filename(filename: str) -> str:
    """Generate a basic description from filename. Can be enhanced with tagging models."""
    stem = Path(filename).stem.lower()
    tags = []
    
    genre_keywords = {
        "house": "house", "techno": "techno", "trance": "trance",
        "dubstep": "dubstep", "dnb": "drum and bass", "drum and bass": "drum and bass",
        "ambient": "ambient", "chill": "chill", "lofi": "lo-fi",
        "pop": "pop", "rock": "rock", "hip hop": "hip hop", "rap": "rap",
        "edm": "electronic dance music", "electronic": "electronic"
    }
    
    for kw, tag in genre_keywords.items():
        if kw in stem:
            tags.append(tag)
    
    bpm = None
    import re
    bpm_match = re.search(r'(\d{2,3})\s?bpm', stem)
    if bpm_match:
        bpm = int(bpm_match.group(1))
    
    desc_parts = []
    if tags:
        desc_parts.append(", ".join(tags[:2]) + " remix")
    else:
        desc_parts.append("electronic remix")
    
    if bpm:
        desc_parts.append(f"{bpm} bpm")
    
    return ", ".join(desc_parts)


def prepare_dataset(config_path: str):
    """Main dataset preparation pipeline."""
    import yaml
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    raw_dir = Path(config['raw_data_dir'])
    processed_dir = Path(config['processed_data_dir'])
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    target_sr = config['sample_rate']
    chunk_duration = config['chunk_duration']
    min_chunk_duration = config['min_chunk_duration']
    silence_threshold = config['silence_threshold']
    
    processor = AudioProcessor(target_sr, chunk_duration, min_chunk_duration, silence_threshold)
    separator = DemucsSeparator(device="cuda" if torch.cuda.is_available() else "cpu")
    
    audio_files = list(raw_dir.glob("*.wav")) + list(raw_dir.glob("*.mp3")) + \
                  list(raw_dir.glob("*.flac")) + list(raw_dir.glob("*.ogg"))
    
    if not audio_files:
        print(f"No audio files found in {raw_dir}")
        return
    
    print(f"Found {len(audio_files)} audio files to process")
    
    all_pairs = []
    pair_counter = 0
    
    for audio_file in tqdm(audio_files, desc="Processing tracks"):
        try:
            print(f"\nProcessing: {audio_file.name}")
            
            with tempfile.TemporaryDirectory() as tmpdir:
                vocals_path, no_vocals_path = separator.separate(str(audio_file), Path(tmpdir))
                
                vocal_wave, vocal_sr = processor.load_audio(str(vocals_path))
                remix_wave, remix_sr = processor.load_audio(str(no_vocals_path))
                
                vocal_wave = processor.resample(vocal_wave, vocal_sr)
                remix_wave = processor.resample(remix_wave, remix_sr)
                
                vocal_wave = processor.to_mono(vocal_wave)
                remix_wave = processor.to_mono(remix_wave)
                
                min_len = min(vocal_wave.shape[-1], remix_wave.shape[-1])
                vocal_wave = vocal_wave[:, :min_len]
                remix_wave = remix_wave[:, :min_len]
                
                chunks = processor.slice_chunks(vocal_wave, remix_wave)
                
                description = generate_description_from_filename(audio_file.name)
                
                for i, (vocal_chunk, remix_chunk) in enumerate(chunks):
                    pair_id = f"pair_{pair_counter:04d}"
                    vocal_out = processed_dir / f"{pair_id}_vocal.wav"
                    remix_out = processed_dir / f"{pair_id}_remix.wav"
                    
                    processor.save_chunk(vocal_chunk, vocal_out)
                    processor.save_chunk(remix_chunk, remix_out)
                    
                    duration = vocal_chunk.shape[-1] / target_sr
                    pair = AudioPair(
                        vocal_path=str(vocal_out.relative_to(processed_dir.parent)),
                        remix_path=str(remix_out.relative_to(processed_dir.parent)),
                        duration=duration,
                        description=description
                    )
                    all_pairs.append(pair)
                    pair_counter += 1
                    
        except Exception as e:
            print(f"Error processing {audio_file.name}: {e}")
            continue

    if not all_pairs:
        raise RuntimeError(
            "No training pairs were created. Check the per-track errors above and "
            "ensure FFmpeg is available for MP3 input."
        )
    
    train_manifest = Path(config['train_manifest'])
    val_manifest = Path(config['val_manifest'])
    val_ratio = config['val_split_ratio']
    
    np.random.shuffle(all_pairs)
    val_size = int(len(all_pairs) * val_ratio)
    val_pairs = all_pairs[:val_size]
    train_pairs = all_pairs[val_size:]
    
    def write_manifest(pairs, path):
        with open(path, 'w') as f:
            for pair in pairs:
                f.write(json.dumps(asdict(pair)) + '\n')
    
    write_manifest(train_pairs, train_manifest)
    write_manifest(val_pairs, val_manifest)
    
    print(f"\nDone! Created {len(train_pairs)} training pairs and {len(val_pairs)} validation pairs")
    print(f"Manifests saved to {train_manifest} and {val_manifest}")


if __name__ == "__main__":
    import tempfile
    import yaml
    
    parser = argparse.ArgumentParser(description="Prepare Vocal-to-Remix Dataset")
    parser.add_argument("--config", type=str, default="configs/train_config.yaml",
                        help="Path to config YAML")
    args = parser.parse_args()
    
    prepare_dataset(args.config)