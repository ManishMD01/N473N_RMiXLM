#!/usr/bin/env python3
"""
Inference Script for Vocal-to-Remix Generation

Takes an input vocal file and generates a full stereo remix
using the fine-tuned MusicGen model.
"""

import os
import argparse
import logging
import warnings
from pathlib import Path
from typing import Optional, Tuple, List

import torch
import torchaudio
import numpy as np
from tqdm import tqdm
from pydub import AudioSegment

from audiocraft.models import MusicGen
from audiocraft.data.audio import audio_write
from audiocraft.modules.conditioners import ConditioningAttributes

warnings.filterwarnings("ignore", category=UserWarning)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class RemixGenerator:
    """Handles remix generation from vocal input."""
    
    def __init__(
        self,
        checkpoint_path: str,
        config_path: str,
        device: str = "cuda"
    ):
        self.device = device
        self.config = self._load_config(config_path)
        self.model = self._load_model(checkpoint_path)
        self.sample_rate = self.config['sample_rate']
        self.chunk_samples = int(self.config['inference_chunk_duration'] * self.sample_rate)
        self.overlap_samples = int(self.config['inference_overlap'] * self.sample_rate)
        
    def _load_config(self, config_path: str) -> dict:
        import yaml
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def _load_model(self, checkpoint_path: str) -> MusicGen:
        logger.info(f"Loading model from {checkpoint_path}")

        model = MusicGen.get_pretrained(self.config['model_name'], device=self.device)

        # No checkpoint (None / "" / "pretrained") -> use the base pretrained
        # model unmodified. This is what the GUI uses for a first smoke test
        # before any fine-tuning has been done.
        if not checkpoint_path or str(checkpoint_path).lower() in ("pretrained", "none"):
            logger.info("No checkpoint given - using base pretrained model as-is")
            model.lm.eval()
            model.compression_model.eval()
            for param in model.parameters():
                param.requires_grad = False
            logger.info("Model loaded successfully")
            return model

        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        if self.config['use_lora']:
            from peft import PeftModel
            model.lm = PeftModel.from_pretrained(model.lm, checkpoint_path)
            model.lm = model.lm.merge_and_unload()
        else:
            model.lm.load_state_dict(checkpoint['model_state_dict'])
        
        model.lm.eval()
        model.compression_model.eval()
        
        for param in model.parameters():
            param.requires_grad = False
        
        logger.info("Model loaded successfully")
        return model
    
    def load_vocal(self, vocal_path: str) -> torch.Tensor:
        """Load and preprocess vocal audio."""
        logger.info(f"Loading vocal: {vocal_path}")
        
        waveform, sr = torchaudio.load(vocal_path)
        
        if sr != self.sample_rate:
            resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
            waveform = resampler(waveform)
        
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        
        waveform = waveform.to(self.device)
        logger.info(f"Vocal shape: {waveform.shape}, duration: {waveform.shape[-1]/self.sample_rate:.2f}s")
        
        return waveform
    
    def chunk_with_overlap(self, waveform: torch.Tensor) -> List[Tuple[torch.Tensor, int, int]]:
        """Split waveform into overlapping chunks."""
        total_samples = waveform.shape[-1]
        chunks = []
        
        if total_samples <= self.chunk_samples:
            return [(waveform, 0, total_samples)]
        
        step = self.chunk_samples - self.overlap_samples
        
        for start in range(0, total_samples, step):
            end = min(start + self.chunk_samples, total_samples)
            chunk = waveform[:, start:end]
            
            if chunk.shape[-1] < self.sample_rate:
                continue
            
            chunks.append((chunk, start, end))
            
            if end == total_samples:
                break
        
        return chunks
    
    def crossfade_chunks(self, chunks: List[torch.Tensor], positions: List[Tuple[int, int]]) -> torch.Tensor:
        """Merge overlapping chunks with crossfade."""
        if len(chunks) == 1:
            return chunks[0]
        
        total_length = positions[-1][1]
        output = torch.zeros(1, total_length, device=self.device)
        weight_sum = torch.zeros(total_length, device=self.device)
        
        fade_len = self.overlap_samples // 2
        fade_in = torch.linspace(0, 1, fade_len, device=self.device)
        fade_out = torch.linspace(1, 0, fade_len, device=self.device)
        
        for i, (chunk, start, end) in enumerate(zip(chunks, positions)):
            chunk_len = chunk.shape[-1]
            weights = torch.ones(chunk_len, device=self.device)
            
            if i > 0:
                overlap = min(fade_len, chunk_len)
                weights[:overlap] = fade_in[:overlap]
            
            if i < len(chunks) - 1:
                overlap = min(fade_len, chunk_len)
                weights[-overlap:] = fade_out[-overlap:]
            
            output[:, start:end] += chunk * weights
            weight_sum[start:end] += weights
        
        weight_sum = weight_sum.clamp(min=1e-8)
        output = output / weight_sum
        
        return output
    
    def generate_chunk(
        self,
        vocal_chunk: torch.Tensor,
        prompt: str,
        max_new_tokens: int = 1500,
        temperature: float = 1.0,
        top_k: int = 250,
        top_p: float = 0.0,
        cfg_coef: float = 3.0,
    ) -> torch.Tensor:
        """Generate remix for a single vocal chunk."""
        with torch.no_grad():
            vocal_codes, vocal_scale = self.model.compression_model.encode(vocal_chunk)
            
            conditions = [ConditioningAttributes(
                text={'description': prompt},
                wav=vocal_codes
            )]
            
            generated_codes = self.model.lm.generate(
                prompt=None,
                conditions=conditions,
                max_gen_len=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                cfg_coef=cfg_coef,
            )
            
            generated_audio = self.model.compression_model.decode(
                generated_codes, vocal_scale
            )
        
        return generated_audio.squeeze(0)
    
    def generate(
        self,
        vocal_path: str,
        prompt: str,
        output_path: str,
        format: str = "wav",
        **gen_kwargs
    ):
        """Main generation pipeline."""
        vocal = self.load_vocal(vocal_path)
        
        chunks_data = self.chunk_with_overlap(vocal)
        logger.info(f"Processing {len(chunks_data)} chunks...")
        
        generated_chunks = []
        positions = []
        
        for i, (chunk, start, end) in enumerate(tqdm(chunks_data, desc="Generating")):
            logger.info(f"Generating chunk {i+1}/{len(chunks_data)} ({chunk.shape[-1]/self.sample_rate:.1f}s)")
            
            generated = self.generate_chunk(chunk, prompt, **gen_kwargs)
            generated_chunks.append(generated)
            positions.append((start, end))
        
        logger.info("Merging chunks with crossfade...")
        full_remix = self.crossfade_chunks(generated_chunks, positions)
        
        logger.info("Applying loudness normalization...")
        full_remix = self.normalize_loudness(full_remix)
        
        if format == "mp3":
            self.save_mp3(full_remix, output_path)
        else:
            self.save_wav(full_remix, output_path)
        
        logger.info(f"Remix saved to {output_path}")
    
    def normalize_loudness(self, waveform: torch.Tensor) -> torch.Tensor:
        """Apply LUFS and peak normalization."""
        target_lufs = self.config.get('target_lufs', -14.0)
        peak_normalize = self.config.get('peak_normalize', True)
        
        waveform_np = waveform.cpu().numpy().squeeze()
        
        import pyloudnorm as pyln
        meter = pyln.Meter(self.sample_rate)
        current_lufs = meter.integrated_loudness(waveform_np)
        
        if not np.isfinite(current_lufs) or current_lufs < -70:
            logger.warning("Could not measure loudness, skipping LUFS normalization")
        else:
            gain_db = target_lufs - current_lufs
            waveform = waveform * (10 ** (gain_db / 20))
            logger.info(f"LUFS normalization: {current_lufs:.1f} -> {target_lufs} LUFS (gain: {gain_db:.1f}dB)")
        
        if peak_normalize:
            peak = waveform.abs().max().item()
            if peak > 0:
                waveform = waveform / peak * 0.99
                logger.info(f"Peak normalized to -0.09 dBFS")
        
        return waveform
    
    def save_wav(self, waveform: torch.Tensor, path: str):
        """Save as WAV file."""
        torchaudio.save(path, waveform.cpu(), self.sample_rate)
    
    def save_mp3(self, waveform: torch.Tensor, path: str):
        """Save as MP3 file using pydub."""
        import tempfile
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
            self.save_wav(waveform, tmp.name)
            audio = AudioSegment.from_wav(tmp.name)
            audio.export(path, format="mp3", bitrate="320k")
            os.unlink(tmp.name)


def main():
    parser = argparse.ArgumentParser(description="Generate remix from vocal input")
    parser.add_argument("--vocal_path", type=str, required=True, help="Input vocal audio file (.wav/.mp3)")
    parser.add_argument("--prompt", type=str, default="energetic electronic remix, 128 bpm", 
                        help="Style prompt for generation")
    parser.add_argument("--output_path", type=str, required=True, help="Output file path")
    parser.add_argument("--format", type=str, choices=["wav", "mp3"], default="wav", help="Output format")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/final_model.pt", help="Model checkpoint path")
    parser.add_argument("--config", type=str, default="configs/train_config.yaml", help="Config file path")
    parser.add_argument("--device", type=str, default=None, help="Device (cuda/cpu)")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature")
    parser.add_argument("--top_k", type=int, default=250, help="Top-k sampling")
    parser.add_argument("--top_p", type=float, default=0.0, help="Top-p sampling")
    parser.add_argument("--cfg_coef", type=float, default=3.0, help="Classifier-free guidance coefficient")
    parser.add_argument("--max_new_tokens", type=int, default=1500, help="Max tokens to generate")
    
    args = parser.parse_args()
    
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    
    generator = RemixGenerator(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        device=device
    )
    
    generator.generate(
        vocal_path=args.vocal_path,
        prompt=args.prompt,
        output_path=args.output_path,
        format=args.format,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        cfg_coef=args.cfg_coef,
        max_new_tokens=args.max_new_tokens,
    )


if __name__ == "__main__":
    main()