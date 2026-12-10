#!/usr/bin/env bash
# Vocal-to-Remix Environment Activation
# Usage: source activate.sh

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${PROJECT_DIR}/venv"

if [[ ! -d "$VENV_DIR" ]]; then
    echo "Virtual environment not found. Run setup.sh first."
    return 1
fi

source "$VENV_DIR/bin/activate"
export PYTHONPATH="${PROJECT_DIR}/src:${PYTHONPATH}"

echo "✓ Vocal-to-Remix environment activated"
echo "  Project: $PROJECT_DIR"
echo "  Python: $(which python)"
echo ""
echo "Quick commands:"
echo "  python src/1_prepare_dataset.py --config configs/train_config.yaml"
echo "  python src/3_train.py --config configs/train_config.yaml"
echo "  python src/4_inference.py --vocal_path vocal.wav --prompt \"house 128bpm\" --output_path remix.wav"
