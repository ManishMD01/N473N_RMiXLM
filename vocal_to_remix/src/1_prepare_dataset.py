#!/usr/bin/env python3
"""
Data Preparation Script for Vocal-to-Remix Pipeline

This script:
1. Scans raw remix audio files
2. Uses Demucs to separate the conditioning stem (vocals by default, or
   drums/bass/other via --condition-stem) from the remaining stems
3. Resamples to 32kHz (MusicGen native rate)
4. Slices into 30-second synchronized chunks
5. Saves chunks as compressed FLAC (lossless, much smaller than WAV)
6. Generates AudioCraft-compatible JSONL manifest (incremental)
7. Moves each successfully processed raw file to the archive folder
   (data/processed_archive/) so re-running never re-processes it

Processed-chunk format (config: processed_format)
--------------------------------------------------
flac : lossless FLAC, PCM_16 via libsndfile (soundfile). ~35-45% smaller
       than WAV on typical music, bit-exact 16-bit audio, fast read/write
       (~35 ms to write a 30 s chunk). Recommended for training data.
ogg  : lossy Ogg Vorbis. ~85% smaller than WAV but lossy - only use if
       disk space matters more than fidelity of the training targets.
wav  : legacy uncompressed PCM_16 WAV.

Re-running this script is incremental: files already moved to the archive
are not seen again, pair numbering continues after the highest existing
pair, and existing train/val manifests are kept and appended to.
"""

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import tempfile
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import librosa
import numpy as np
import soundfile as sf
import torch
import torchaudio
from tqdm import tqdm

warnings.filterwarnings("ignore", category=UserWarning)

AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}

# processed_format -> (extension, soundfile format, subtype, lossy?)
FORMAT_OPTIONS: Dict[str, Tuple[str, str, Optional[str], bool]] = {
    "flac": (".flac", "FLAC", "PCM_16", False),
    "wav": (".wav", "WAV", "PCM_16", False),
    "ogg": (".ogg", "OGG", "VORBIS", True),
}

# Conditioning stem extracted from each mix (htdemucs 4-stem output).
# The conditioning audio becomes the model's input at inference time and
# the remaining stems summed become the training target - exactly like
# vocals/no_vocals, generalized:
#   vocals - singing voice (default, original behaviour)
#   drums  - drum kit stem (rhythm conditioning; chroma is weak for
#            percussion, expect partial results - see README)
#   bass   - bass stem (melodic/rhythmic, works well)
#   other  - everything else: piano, guitar, synths, strings...
#            (htdemucs has no dedicated piano stem - piano lands here)
CONDITION_STEMS = ("vocals", "drums", "bass", "other")
STEM_LABELS = {
    "vocals": "vocal",
    "drums": "drum groove",
    "bass": "bassline",
    "other": "melodic instrument",
}


@dataclass
class AudioPair:
    """Represents a paired conditioning/remix audio chunk.

    vocal_path/remix_path keep their historical field names for loader
    compatibility; vocal_path is whatever conditioning stem was selected
    (vocals by default, or drums/bass/other - see condition_stem).
    """
    vocal_path: str
    remix_path: str
    duration: float
    description: str = "energetic electronic remix"
    source_file: str = ""  # raw file this chunk came from (now in the archive)
    condition_stem: str = "vocals"


def normalize_compression_level(level) -> float:
    """Normalize a compression level to libsndfile's 0.0-1.0 float range.

    Accepts either 0.0-1.0 (libsndfile/soundfile convention) or an integer
    0-8 (native FLAC level convention), which is mapped onto 0.0-1.0.
    """
    try:
        level = float(level)
    except (TypeError, ValueError):
        return 1.0
    if level > 1.0:  # e.g. user wrote FLAC level 8
        level = level / 8.0
    return min(1.0, max(0.0, level))


class AudioProcessor:
    """Handles audio loading, resampling, chunking and compressed saving."""

    def __init__(self, target_sr: int = 32000, chunk_duration: float = 30.0,
                 min_chunk_duration: float = 10.0, silence_threshold: float = 0.01,
                 processed_format: str = "flac", compression_level: float = 1.0):
        fmt = str(processed_format).lower()
        if fmt not in FORMAT_OPTIONS:
            raise ValueError(
                f"Unsupported processed_format '{processed_format}'. "
                f"Choose one of: {', '.join(FORMAT_OPTIONS)}")
        self.extension, self.sf_format, self.sf_subtype, self.lossy = FORMAT_OPTIONS[fmt]
        self.processed_format = fmt
        self.compression_level = normalize_compression_level(compression_level)
        self.target_sr = target_sr
        self.chunk_samples = int(chunk_duration * target_sr)
        self.min_chunk_samples = int(min_chunk_duration * target_sr)
        self.silence_threshold = silence_threshold

    def load_audio(self, path: str) -> Tuple[torch.Tensor, int]:
        """Load audio file (any libsndfile format) via soundfile - fast C reader."""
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
        """Check if a chunk has no usable conditioning content.

        Uses the 90th-percentile frame RMS rather than the mean, so sparse
        conditioning audio (verses with gaps, piano phrases, drum hits with
        silence between them) is kept as long as it actually plays
        somewhere in the chunk. Lower silence_threshold in the config for
        sparse stems such as drums.
        """
        rms = self.compute_rms(waveform)
        return float(np.percentile(rms, 90)) < self.silence_threshold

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
        """Save a chunk compressed (FLAC by default), atomically.

        Writes to a temporary sibling file first and then os.replace()s it
        into place, so a crash/interruption never leaves a truncated chunk
        that a later run would mistake for a finished pair.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        audio = waveform.detach().cpu().numpy().T  # soundfile wants [samples, channels]
        kwargs: Dict[str, object] = {}
        if self.sf_subtype is not None:
            kwargs["subtype"] = self.sf_subtype
        if self.sf_format in ("FLAC", "OGG"):
            kwargs["compression_level"] = self.compression_level

        tmp_path = path.with_name(f".tmp_{path.name}")
        try:
            sf.write(str(tmp_path), audio, self.target_sr, format=self.sf_format, **kwargs)
            os.replace(tmp_path, path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()


class DemucsSeparator:
    """Wrapper for Demucs stem separation."""

    def __init__(self, model: str = "htdemucs", device: str = "cuda"):
        self.model = model
        self.device = device
        self._check_demucs()

    def _check_demucs(self):
        """Verify Demucs is available."""
        try:
            import demucs  # noqa: F401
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

    def separate_stems(self, input_path: str, output_dir: Path) -> Dict[str, Path]:
        """
        Separate audio into all four htdemucs stems.
        Returns {"drums": ..., "bass": ..., "other": ..., "vocals": ...}.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            "python", "-m", "demucs.separate",
            "-n", self.model,
            "-d", self.device,
            "-o", str(output_dir),
            input_path
        ]

        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"Demucs separation failed: {result.stderr}")

        input_stem = Path(input_path).stem
        stem_dir = output_dir / self.model / input_stem
        stems = {name: stem_dir / f"{name}.wav" for name in CONDITION_STEMS}
        missing = [name for name, path in stems.items() if not path.exists()]
        if missing:
            raise FileNotFoundError(
                f"Demucs stem(s) not found under {stem_dir}: {missing} "
                f"(model '{self.model}' must be a 4-stem model like htdemucs)")

        return stems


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


def archive_processed_file(raw_file: Path, archive_dir: Path) -> Path:
    """Move a successfully processed raw file into the archive folder.

    Name collisions get a timestamp (and counter if needed) suffix instead
    of overwriting an already-archived file. Moving out of raw_remixes/ is
    what makes re-runs incremental: the scanner only looks in raw_remixes/.
    """
    archive_dir = Path(archive_dir)
    archive_dir.mkdir(parents=True, exist_ok=True)

    dest = archive_dir / raw_file.name
    if dest.exists():
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dest = archive_dir / f"{raw_file.stem}_{stamp}{raw_file.suffix}"
        counter = 1
        while dest.exists():
            dest = archive_dir / f"{raw_file.stem}_{stamp}_{counter}{raw_file.suffix}"
            counter += 1

    shutil.move(str(raw_file), str(dest))
    return dest


def load_existing_pairs(manifest_path: Path) -> List[Dict]:
    """Load an existing JSONL manifest (empty list if it does not exist)."""
    if not manifest_path.exists():
        return []
    pairs = []
    with open(manifest_path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                pairs.append(json.loads(line))
    return pairs


def next_pair_index(processed_dir: Path, existing_pairs: List[Dict]) -> int:
    """Continue pair numbering after the highest existing pair index.

    Prevents a second (incremental) run from overwriting pair_0000... of
    the first run - the old behaviour when the counter restarted at 0.
    """
    highest = -1
    pattern = re.compile(r"pair_(\d+)")
    for path in processed_dir.glob("pair_*"):
        match = pattern.search(path.name)
        if match:
            highest = max(highest, int(match.group(1)))
    for pair in existing_pairs:
        for key in ("vocal_path", "remix_path"):
            match = pattern.search(str(pair.get(key, "")))
            if match:
                highest = max(highest, int(match.group(1)))
    return highest + 1


def prepare_dataset(config_path: str, archive: Optional[bool] = None,
                    archive_dir_override: Optional[str] = None,
                    format_override: Optional[str] = None,
                    compression_override: Optional[float] = None,
                    condition_stem_override: Optional[str] = None):
    """Main dataset preparation pipeline (incremental)."""
    import yaml

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    raw_dir = Path(config.get('raw_data_dir', 'data/raw_remixes'))
    processed_dir = Path(config.get('processed_data_dir', 'data/processed'))
    processed_dir.mkdir(parents=True, exist_ok=True)

    archive_dir = Path(archive_dir_override or config.get('archive_data_dir', 'data/processed_archive'))
    move_to_archive = config.get('move_processed_to_archive', True)
    if archive is not None:
        move_to_archive = archive
    if move_to_archive:
        if archive_dir.resolve() == raw_dir.resolve() or raw_dir.resolve() in archive_dir.resolve().parents:
            raise ValueError(
                f"Archive folder ({archive_dir}) must not be inside the raw "
                f"folder ({raw_dir}), otherwise archived files would be "
                "scanned and processed again.")

    condition_stem = str(condition_stem_override or config.get('condition_stem', 'vocals')).lower()
    if condition_stem not in CONDITION_STEMS:
        raise ValueError(
            f"Unsupported condition_stem '{condition_stem}'. "
            f"Choose one of: {', '.join(CONDITION_STEMS)} "
            "(note: htdemucs has no piano stem - piano/guitar/synths are in 'other')")

    target_sr = config['sample_rate']
    processor = AudioProcessor(
        target_sr=target_sr,
        chunk_duration=config['chunk_duration'],
        min_chunk_duration=config['min_chunk_duration'],
        silence_threshold=config['silence_threshold'],
        processed_format=format_override or config.get('processed_format', 'flac'),
        compression_level=(compression_override if compression_override is not None
                           else config.get('compression_level', 1.0)),
    )
    if processor.lossy:
        print(f"WARNING: processed_format='{processor.processed_format}' is LOSSY. "
              "Training targets will contain compression artifacts. "
              "Use 'flac' for lossless training data.")

    separator = DemucsSeparator(device="cuda" if torch.cuda.is_available() else "cpu")

    train_manifest = Path(config['train_manifest'])
    val_manifest = Path(config['val_manifest'])
    val_ratio = float(config.get('val_split_ratio', 0.1))

    existing_train = load_existing_pairs(train_manifest)
    existing_val = load_existing_pairs(val_manifest)
    pair_counter = next_pair_index(processed_dir, existing_train + existing_val)
    split_rng = random.Random(42)

    audio_files = sorted(
        p for p in raw_dir.iterdir()
        if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS)

    if not audio_files:
        total_existing = len(existing_train) + len(existing_val)
        if total_existing:
            print(f"No new files in {raw_dir} (already-processed files live in "
                  f"{archive_dir}). Existing manifests unchanged: "
                  f"{len(existing_train)} train + {len(existing_val)} val pairs.")
        else:
            print(f"No audio files found in {raw_dir}. "
                  f"Drop new tracks there and re-run; processed ones are "
                  f"moved to {archive_dir} automatically.")
        return

    print(f"Found {len(audio_files)} new audio file(s) to process "
          f"(format={processor.processed_format}, compression_level={processor.compression_level}, "
          f"condition_stem={condition_stem}, move_to_archive={move_to_archive}, "
          f"archive_dir={archive_dir})")

    new_train_pairs: List[AudioPair] = []
    new_val_pairs: List[AudioPair] = []

    for audio_file in tqdm(audio_files, desc="Processing tracks"):
        try:
            print(f"\nProcessing: {audio_file.name}")

            chunks_saved = 0
            with tempfile.TemporaryDirectory() as tmpdir:
                if condition_stem == "vocals":
                    # Original behaviour: 2-stem separation (faster).
                    vocals_path, no_vocals_path = separator.separate(str(audio_file), Path(tmpdir))
                    stem_paths = {"vocals": vocals_path}
                    target_paths = [no_vocals_path]
                else:
                    # Generalized: 4-stem separation, conditioning = chosen
                    # stem, target = sum of the remaining stems.
                    all_stems = separator.separate_stems(str(audio_file), Path(tmpdir))
                    stem_paths = {condition_stem: all_stems[condition_stem]}
                    target_paths = [p for name, p in all_stems.items() if name != condition_stem]

                def load_processed(path: Path) -> torch.Tensor:
                    wave, wave_sr = processor.load_audio(str(path))
                    wave = processor.resample(wave, wave_sr)
                    return processor.to_mono(wave)

                vocal_wave = load_processed(next(iter(stem_paths.values())))
                stem_waves = [load_processed(p) for p in target_paths]

                min_len = min([vocal_wave.shape[-1]] + [w.shape[-1] for w in stem_waves])
                vocal_wave = vocal_wave[:, :min_len]
                stem_waves = [w[:, :min_len] for w in stem_waves]

                if len(stem_waves) == 1:
                    remix_wave = stem_waves[0]
                else:
                    remix_wave = stem_waves[0]
                    for extra in stem_waves[1:]:
                        remix_wave = remix_wave + extra
                    remix_wave = remix_wave.clamp(-1.0, 1.0)

                chunks = processor.slice_chunks(vocal_wave, remix_wave)
                description = generate_description_from_filename(audio_file.name)
                if condition_stem != "vocals":
                    description = f"{STEM_LABELS[condition_stem]} {description}"

                for vocal_chunk, remix_chunk in chunks:
                    pair_id = f"pair_{pair_counter:04d}"
                    vocal_out = processed_dir / f"{pair_id}_vocal{processor.extension}"
                    remix_out = processed_dir / f"{pair_id}_remix{processor.extension}"

                    processor.save_chunk(vocal_chunk, vocal_out)
                    processor.save_chunk(remix_chunk, remix_out)

                    duration = vocal_chunk.shape[-1] / target_sr
                    pair = AudioPair(
                        vocal_path=str(vocal_out.relative_to(processed_dir.parent)),
                        remix_path=str(remix_out.relative_to(processed_dir.parent)),
                        duration=duration,
                        description=description,
                        source_file=audio_file.name,
                        condition_stem=condition_stem,
                    )
                    if split_rng.random() < val_ratio:
                        new_val_pairs.append(pair)
                    else:
                        new_train_pairs.append(pair)
                    chunks_saved += 1
                    pair_counter += 1

            if chunks_saved > 0:
                if move_to_archive:
                    try:
                        archived = archive_processed_file(audio_file, archive_dir)
                    except Exception as arch_err:
                        # Chunks ARE saved; only the move failed. Report it
                        # loudly (not as a processing error) so the user can
                        # move the file manually and avoid re-processing.
                        print(f"WARNING: saved {chunks_saved} chunk pair(s) for "
                              f"{audio_file.name} but archiving FAILED: {arch_err}. "
                              f"Raw file left in {audio_file}; move it to "
                              f"{archive_dir} manually to avoid re-processing.")
                    else:
                        if audio_file.exists():
                            print(f"WARNING: archive reported success but the raw "
                                  f"file still exists: {audio_file}")
                        print(f"Created {chunks_saved} chunk pair(s); archived raw file -> {archived}")
                else:
                    print(f"Created {chunks_saved} chunk pair(s); --no-archive set, "
                          "raw file left in place (it WILL be re-processed next run)")
            else:
                print(f"No usable chunks from {audio_file.name} (silent/too short); "
                      "raw file left in place for inspection/retry")

        except Exception as e:
            print(f"Error processing {audio_file.name}: {e} "
                  "(raw file left in place for retry)")
            continue

    if not new_train_pairs and not new_val_pairs:
        if existing_train or existing_val:
            print("No new pairs created; existing manifests left unchanged.")
            return
        raise RuntimeError(
            "No training pairs were created. Check the per-track errors above and "
            "ensure FFmpeg is available for MP3 input.")

    def write_manifest(pairs, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        seen = set()
        unique = []
        for pair in pairs:
            key = (pair.get("vocal_path"), pair.get("remix_path"))
            if key not in seen:
                seen.add(key)
                unique.append(pair)
        tmp_path = path.with_name(f".tmp_{path.name}")
        try:
            with open(tmp_path, 'w') as f:
                for pair in unique:
                    f.write(json.dumps(pair) + '\n')
            os.replace(tmp_path, path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()
        return unique

    train_pairs = write_manifest(
        existing_train + [asdict(p) for p in new_train_pairs], train_manifest)
    val_pairs = write_manifest(
        existing_val + [asdict(p) for p in new_val_pairs], val_manifest)

    print(f"\nDone! Added {len(new_train_pairs)} training + {len(new_val_pairs)} validation pairs "
          f"(format={processor.processed_format})")
    print(f"Totals: {len(train_pairs)} train + {len(val_pairs)} val pairs")
    print(f"Manifests saved to {train_manifest} and {val_manifest}")
    if move_to_archive:
        print(f"Processed raw files archived in {archive_dir} "
              "(re-running now only processes newly added files)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare Vocal-to-Remix Dataset")
    parser.add_argument("--config", type=str, default="configs/train_config.yaml",
                        help="Path to config YAML")
    parser.add_argument("--no-archive", action="store_true",
                        help="Keep raw files in raw_remixes/ after processing "
                             "(they will be re-processed on the next run)")
    parser.add_argument("--archive-dir", type=str, default=None,
                        help="Archive folder for processed raw files "
                             "(default: config archive_data_dir, data/processed_archive)")
    parser.add_argument("--format", type=str, default=None, choices=list(FORMAT_OPTIONS),
                        help="Processed chunk format: flac (lossless, default), wav, ogg (lossy)")
    parser.add_argument("--compression-level", type=float, default=None,
                        help="Compression level 0.0-1.0 (or FLAC 0-8); default from config")
    parser.add_argument("--condition-stem", type=str, default=None, choices=list(CONDITION_STEMS),
                        help="Conditioning stem to extract: vocals (default), drums, bass, "
                             "other (piano/guitar/synths). Target = remaining stems summed.")
    args = parser.parse_args()

    prepare_dataset(args.config,
                    archive=False if args.no_archive else None,
                    archive_dir_override=args.archive_dir,
                    format_override=args.format,
                    compression_override=args.compression_level,
                    condition_stem_override=args.condition_stem)
