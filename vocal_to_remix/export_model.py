#!/usr/bin/env python3
"""
Model Export/Import Script for Vocal-to-Remix

Bundles trained model checkpoint + config for easy transfer between machines.
"""

import argparse
import json
import shutil
import tarfile
from pathlib import Path
from datetime import datetime


def export_model(checkpoint_path: str, config_path: str, output_path: str, include_pretrained: bool = False):
    """Export model checkpoint and config as a portable tarball."""

    checkpoint_path = Path(checkpoint_path)
    config_path = Path(config_path)
    output_path = Path(output_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    # Create temporary export directory
    export_dir = Path(f"/tmp/vocal_to_remix_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    export_dir.mkdir(parents=True, exist_ok=True)

    model_dir = export_dir / "model"
    model_dir.mkdir()

    # Copy checkpoint
    if checkpoint_path.is_dir():
        # Copy all .pt files
        for pt_file in checkpoint_path.glob("*.pt"):
            shutil.copy2(pt_file, model_dir / pt_file.name)
            print(f"Copied: {pt_file.name}")
    else:
        shutil.copy2(checkpoint_path, model_dir / checkpoint_path.name)
        print(f"Copied: {checkpoint_path.name}")

    # Copy config
    shutil.copy2(config_path, model_dir / "train_config.yaml")
    print(f"Copied: train_config.yaml")

    # Create model metadata
    metadata = {
        "exported_at": datetime.now().isoformat(),
        "model_type": "vocal_to_remix",
        "base_model": "facebook/musicgen-melody",
        "checkpoint_files": [f.name for f in model_dir.glob("*.pt")],
        "config_file": "train_config.yaml",
    }

    if include_pretrained:
        metadata["includes_pretrained"] = True
    else:
        metadata["includes_pretrained"] = False
        metadata["note": "Pretrained weights (facebook/musicgen-melody) will be downloaded on first use (~1.5GB)"]

    with open(model_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    # Create tarball
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output_path, "w:gz") as tar:
        tar.add(export_dir, arcname="vocal_to_remix_model")

    # Cleanup
    shutil.rmtree(export_dir)

    print(f"\n✓ Model exported to: {output_path}")
    print(f"  Size: {output_path.stat().st_size / 1e6:.1f} MB")
    print(f"  Contains: {metadata['checkpoint_files']}")


def import_model(archive_path: str, destination: str):
    """Import model from tarball."""

    archive_path = Path(archive_path)
    destination = Path(destination)

    if not archive_path.exists():
        raise FileNotFoundError(f"Archive not found: {archive_path}")

    destination.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Extracting {archive_path} to {destination}")

    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(destination)

    # Find extracted model directory
    model_dirs = list(destination.glob("vocal_to_remix_model"))
    if not model_dirs:
        model_dirs = list(destination.glob("*/model"))

    if model_dirs:
        model_dir = model_dirs[0]
        print(f"[SUCCESS] Model imported to: {model_dir}")

        # Show metadata
        metadata_file = model_dir / "metadata.json"
        if metadata_file.exists():
            with open(metadata_file) as f:
                metadata = json.load(f)
            print(f"  Exported: {metadata.get('exported_at', 'unknown')}")
            print(f"  Base model: {metadata.get('base_model', 'unknown')}")
            print(f"  Checkpoints: {metadata.get('checkpoint_files', [])}")
            print(f"  Includes pretrained: {metadata.get('includes_pretrained', False)}")

        return model_dir
    else:
        raise RuntimeError("Could not find model directory in archive")


def main():
    parser = argparse.ArgumentParser(description="Export/Import Vocal-to-Remix Models")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Export command
    export_parser = subparsers.add_parser("export", help="Export model for transfer")
    export_parser.add_argument("--checkpoint", required=True, help="Path to checkpoint file or directory")
    export_parser.add_argument("--config", default="configs/train_config.yaml", help="Path to config file")
    export_parser.add_argument("--output", required=True, help="Output .tar.gz path")
    export_parser.add_argument("--include-pretrained", action="store_true", help="Note: pretrained weights not actually included (too large)")

    # Import command
    import_parser = subparsers.add_parser("import", help="Import model from archive")
    import_parser.add_argument("--archive", required=True, help="Path to .tar.gz archive")
    import_parser.add_argument("--destination", default=".", help="Destination directory")

    args = parser.parse_args()

    if args.command == "export":
        export_model(args.checkpoint, args.config, args.output, args.include_pretrained)
    elif args.command == "import":
        import_model(args.archive, args.destination)


if __name__ == "__main__":
    main()