#!/usr/bin/env bash
# =============================================================================
# Vocal-to-Remix: LLM/Core Setup Script for New Machine
# =============================================================================
# This installs ONLY the model stack (PyTorch, AudioCraft, Demucs, ...) -
# no GUI dependencies. Install a GUI later, on demand, with ./setup_gui.sh
# (PHP GUI: no pip packages; --install-gradio for the optional Gradio UI),
# or add --with-gui here to also install the Gradio dependencies now.
#
# Usage: 
#   chmod +x setup.sh
#   ./setup.sh [--cpu-only] [--skip-system] [--with-gui] [--model-path /path/to/checkpoints]
#
# Options:
#   --cpu-only       Skip CUDA checks, install CPU-only PyTorch
#   --skip-system    Skip system package installation (apt/brew)
#   --with-gui       Also install optional Gradio GUI deps (requirements-gui.txt)
#   --model-path     Path to existing checkpoints to copy/link
#   --help           Show this help
# =============================================================================

set -euo pipefail

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Default options
CPU_ONLY=false
SKIP_SYSTEM=false
WITH_GUI=false
MODEL_PATH=""
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${PROJECT_DIR}/venv"
PYTHON_BIN_OVERRIDE="${PYTHON_BIN:-}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

# =============================================================================
# Helper Functions
# =============================================================================
log_info() { echo -e "${BLUE}[INFO]${NC} $*"; }
log_success() { echo -e "${GREEN}[SUCCESS]${NC} $*"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $*"; }
log_error() { echo -e "${RED}[ERROR]${NC} $*"; }

show_help() {
    grep '^#' "${BASH_SOURCE[0]}" | cut -c4-
    exit 0
}

check_command() {
    command -v "$1" >/dev/null 2>&1
}

run_privileged() {
    if [[ $EUID -eq 0 ]]; then
        "$@"
    else
        sudo "$@"
    fi
}

# =============================================================================
# Parse Arguments
# =============================================================================
while [[ $# -gt 0 ]]; do
    case $1 in
        --cpu-only) CPU_ONLY=true; shift ;;
        --skip-system) SKIP_SYSTEM=true; shift ;;
        --with-gui) WITH_GUI=true; shift ;;
        --model-path) MODEL_PATH="$2"; shift 2 ;;
        --help|-h) show_help ;;
        *) log_error "Unknown option: $1"; show_help ;;
    esac
done

# =============================================================================
# System Detection
# =============================================================================
detect_os() {
    if [[ "$OSTYPE" == "linux-gnu"* ]]; then
        if [[ -f /etc/os-release ]]; then
            . /etc/os-release
            OS=$ID
            OS_VERSION=$VERSION_ID
        else
            OS="linux"
        fi
    elif [[ "$OSTYPE" == "darwin"* ]]; then
        OS="macos"
    else
        OS="unknown"
    fi
    log_info "Detected OS: $OS"
}

# =============================================================================
# System Dependencies
# =============================================================================
install_system_deps() {
    if [[ "$SKIP_SYSTEM" == true ]]; then
        log_warn "Skipping system package installation (--skip-system)"
        return
    fi

    log_info "Installing system dependencies..."

    case $OS in
        ubuntu|debian|pop|linuxmint|ol|fedora|rhel|centos|rocky|almalinux|arch|manjaro)
            if [[ $EUID -ne 0 ]] && ! check_command sudo; then
                log_warn "sudo is unavailable and this shell is not root; skipping system packages. Install ffmpeg, libsndfile, sox, git, and build tools as an administrator."
                return
            fi
            ;;
    esac

    case $OS in
        ubuntu|debian|pop|linuxmint)
            run_privileged apt-get update
            run_privileged apt-get install -y \
                ffmpeg \
                libsndfile1 \
                libsox-dev \
                git \
                curl \
                wget \
                build-essential \
                python3-venv \
                python3-dev
            ;;
        ol|fedora|rhel|centos|rocky|almalinux)
            run_privileged dnf install -y \
                ffmpeg \
                libsndfile \
                sox-devel \
                git \
                curl \
                wget \
                gcc \
                gcc-c++ \
                make \
                python3-venv \
                python3-devel
            ;;
        arch|manjaro)
            run_privileged pacman -S --needed --noconfirm \
                ffmpeg \
                libsndfile \
                sox \
                git \
                curl \
                wget \
                base-devel \
                python-virtualenv
            ;;
        macos)
            if ! check_command brew; then
                log_error "Homebrew not found. Install from https://brew.sh"
                exit 1
            fi
            brew install ffmpeg libsndfile sox git python@3.11
            ;;
        *)
            log_warn "Unknown OS: $OS. Please install manually: ffmpeg, libsndfile, sox, git, python3-venv"
            ;;
    esac

    log_success "System dependencies installed"
}

# =============================================================================
# CUDA / GPU Detection
# =============================================================================
detect_cuda() {
    if [[ "$CPU_ONLY" == true ]]; then
        log_warn "CPU-only mode enabled, skipping CUDA detection"
        CUDA_AVAILABLE=false
        return
    fi

    if check_command nvidia-smi; then
        CUDA_VERSION=$(nvidia-smi | grep "CUDA Version" | sed 's/.*CUDA Version: \([0-9]\+\.[0-9]\+\).*/\1/')
        GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
        VRAM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
        log_success "GPU detected: $GPU_NAME (${VRAM}MB VRAM, CUDA $CUDA_VERSION)"
        CUDA_AVAILABLE=true
    else
        log_warn "nvidia-smi not found. No NVIDIA GPU or drivers not installed."
        CUDA_AVAILABLE=false
    fi
}

# =============================================================================
# Python Environment
# =============================================================================
setup_python_env() {
    log_info "Setting up Python virtual environment..."

    # Check Python version
    if ! check_command "$PYTHON_BIN"; then
        log_error "Python interpreter not found: $PYTHON_BIN"
        return 1
    fi

    PYTHON_VERSION=$("$PYTHON_BIN" --version 2>&1 | cut -d' ' -f2)
    log_info "Python version: $PYTHON_VERSION"

    PYTHON_MAJOR=$(echo "$PYTHON_VERSION" | cut -d. -f1)
    PYTHON_MINOR=$(echo "$PYTHON_VERSION" | cut -d. -f2)
    if [[ $PYTHON_MAJOR -lt 3 || ( $PYTHON_MAJOR -eq 3 && $PYTHON_MINOR -lt 10 ) ]]; then
        if [[ -z "$PYTHON_BIN_OVERRIDE" ]]; then
            for candidate in python3.12 python3.11 python3.10; do
                if check_command "$candidate"; then
                    candidate_version=$("$candidate" --version 2>&1 | cut -d' ' -f2)
                    candidate_minor=$(echo "$candidate_version" | cut -d. -f2)
                    if [[ "$candidate_version" == 3.* && $candidate_minor -ge 10 ]]; then
                        PYTHON_BIN="$candidate"
                        PYTHON_VERSION="$candidate_version"
                        log_info "Using supported interpreter: $PYTHON_BIN ($PYTHON_VERSION)"
                        break
                    fi
                fi
            done
        fi

        PYTHON_MAJOR=$(echo "$PYTHON_VERSION" | cut -d. -f1)
        PYTHON_MINOR=$(echo "$PYTHON_VERSION" | cut -d. -f2)
        if [[ $PYTHON_MAJOR -lt 3 || ( $PYTHON_MAJOR -eq 3 && $PYTHON_MINOR -lt 10 ) ]]; then
            log_error "Python 3.10 or newer is required (found $PYTHON_VERSION). Install a supported Python or set PYTHON_BIN, then rerun setup.sh."
            return 1
        fi
    fi

    # Create venv
    if [[ -d "$VENV_DIR" ]]; then
        log_warn "Virtual environment already exists at $VENV_DIR"
        read -p "Recreate? (y/N): " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            rm -rf "$VENV_DIR"
        else
            log_info "Using existing environment"
            if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
                log_error "Existing virtual environment has no Python interpreter: ${VENV_DIR}/bin/python"
                return 1
            fi
            local existing_version existing_major existing_minor
            existing_version=$("${VENV_DIR}/bin/python" -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])')
            existing_major=$(echo "$existing_version" | cut -d. -f1)
            existing_minor=$(echo "$existing_version" | cut -d. -f2)
            if [[ $existing_major -lt 3 || ( $existing_major -eq 3 && $existing_minor -lt 10 ) ]]; then
                log_error "Existing virtual environment uses Python ${existing_version}; Python 3.10+ is required. Re-run and choose Y to recreate it."
                return 1
            fi
            if ! "${VENV_DIR}/bin/python" -m pip --version >/dev/null 2>&1; then
                "${VENV_DIR}/bin/python" -m ensurepip --upgrade
            fi
            "${VENV_DIR}/bin/python" -m pip install --upgrade pip setuptools wheel
            return
        fi
    fi

    "$PYTHON_BIN" -m venv "$VENV_DIR"
    source "$VENV_DIR/bin/activate"

    # Upgrade pip
    "${VENV_DIR}/bin/python" -m pip install --upgrade pip setuptools wheel

    log_success "Virtual environment created at $VENV_DIR"
}

# =============================================================================
# PyTorch Installation
# =============================================================================
install_pytorch() {
    log_info "Installing PyTorch..."

    source "$VENV_DIR/bin/activate"

    if [[ "$CPU_ONLY" == true ]] || [[ "$CUDA_AVAILABLE" == false ]]; then
        log_warn "Installing CPU-only PyTorch"
        pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
    else
        # Detect CUDA version for PyTorch
        CUDA_MAJOR=$(echo "$CUDA_VERSION" | cut -d. -f1)
        CUDA_MINOR=$(echo "$CUDA_VERSION" | cut -d. -f2)

        if [[ $CUDA_MAJOR -ge 12 ]]; then
            # CUDA 12.x
            pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
        elif [[ $CUDA_MAJOR -eq 11 && $CUDA_MINOR -ge 8 ]]; then
            # CUDA 11.8
            pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118
        else
            log_warn "CUDA $CUDA_VERSION may not be fully supported. Trying CUDA 11.8 wheels."
            pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118
        fi
    fi

    # Verify
    python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.version.cuda}'); print(f'MPS: {torch.backends.mps.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU\"}')"

    log_success "PyTorch installed"
}

# =============================================================================
# Python Dependencies
# =============================================================================
install_python_deps() {
    log_info "Installing Python dependencies..."

    source "$VENV_DIR/bin/activate"

    # AudioCraft 1.3 pins PyAV 11 and PyTorch 2.1, which conflict with this
    # project's newer PyTorch stack and require unavailable FFmpeg headers.
    pip install --only-binary=av 'av>=12.0.0,<13.0.0'

    # Core requirements
    pip install -r "${PROJECT_DIR}/requirements.txt"

    pip install --no-deps 'xformers==0.0.36' 'audiocraft==1.3.0'

    # GUI dependencies are optional and installed separately (see setup_gui.sh).
    # The PHP GUI needs no pip packages; this only covers the Gradio GUI.
    if [[ "$WITH_GUI" == true ]]; then
        log_info "Installing optional Gradio GUI dependencies (--with-gui)..."
        pip install -r "${PROJECT_DIR}/requirements-gui.txt"
    else
        log_info "Skipping GUI dependencies (core LLM only). Install a GUI anytime with ./setup_gui.sh"
    fi

    log_success "Python dependencies installed"
}

# =============================================================================
# Model Checkpoints
# =============================================================================
setup_checkpoints() {
    log_info "Setting up model checkpoints..."

    CHECKPOINT_DIR="${PROJECT_DIR}/checkpoints"
    mkdir -p "$CHECKPOINT_DIR"

    if [[ -n "$MODEL_PATH" ]]; then
        MODEL_PATH=$(realpath "$MODEL_PATH")
        if [[ -d "$MODEL_PATH" ]]; then
            log_info "Linking checkpoints from $MODEL_PATH"
            # Copy or symlink model files
            for f in "$MODEL_PATH"/*.pt; do
                if [[ -f "$f" ]]; then
                    ln -sf "$f" "$CHECKPOINT_DIR/"
                    log_info "Linked: $(basename "$f")"
                fi
            done
        elif [[ -f "$MODEL_PATH" ]]; then
            ln -sf "$MODEL_PATH" "$CHECKPOINT_DIR/$(basename "$MODEL_PATH")"
            log_info "Linked: $(basename "$MODEL_PATH")"
        else
            log_warn "Model path not found: $MODEL_PATH"
        fi
    else
        log_info "No existing model provided. Will download pretrained weights on first run."
        log_info "Pretrained model: facebook/musicgen-melody (~1.5GB download)"
    fi

    log_success "Checkpoint directory ready at $CHECKPOINT_DIR"
}

# =============================================================================
# Data Directories
# =============================================================================
setup_data_dirs() {
    log_info "Creating data directories..."

    mkdir -p "${PROJECT_DIR}/data/raw_remixes"
    mkdir -p "${PROJECT_DIR}/data/processed"

    log_success "Data directories created"
}

# =============================================================================
# Verification
# =============================================================================
verify_installation() {
    log_info "Verifying installation..."

    source "$VENV_DIR/bin/activate"

    python << 'EOF'
import sys
import torch
import torchaudio
import audiocraft
import demucs
import librosa
import soundfile
import pydub
import accelerate
import peft
import tqdm
import numpy
import scipy
import einops
import omegaconf
import hydra
import pydantic
import pyloudnorm

print("✓ All imports successful")

# Check CUDA
if torch.cuda.is_available():
    print(f"✓ CUDA available: {torch.cuda.get_device_name(0)}")
    print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
else:
    print("⚠ CUDA not available (CPU mode)")

# Check AudioCraft model loading
try:
    from audiocraft.models import MusicGen
    print("✓ MusicGen import successful")
except Exception as e:
    print(f"✗ MusicGen import failed: {e}")
    sys.exit(1)

# Check Demucs
try:
    import demucs.separate
    print("✓ Demucs import successful")
except Exception as e:
    print(f"✗ Demucs import failed: {e}")
    sys.exit(1)

# Check FFmpeg for pydub
from pydub.utils import which
if which("ffmpeg"):
    print("✓ FFmpeg found")
else:
    print("✗ FFmpeg NOT found - MP3 export will fail")

print("\n✓ All verification checks passed!")
EOF

    log_success "Installation verified"
}

# =============================================================================
# Create Activation Script
# =============================================================================
create_activation_script() {
    cat > "${PROJECT_DIR}/activate.sh" << 'EOF'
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
EOF

    chmod +x "${PROJECT_DIR}/activate.sh"
    log_success "Created activate.sh - run 'source activate.sh' to activate environment"
}

# =============================================================================
# Print Summary
# =============================================================================
print_summary() {
    echo ""
    echo "============================================================================="
    echo -e "${GREEN}Setup Complete!${NC}"
    echo "============================================================================="
    echo ""
    echo "Project directory: $PROJECT_DIR"
    echo "Virtual env: $VENV_DIR"
    echo ""
    echo -e "${BLUE}Next steps:${NC}"
    echo "  1. Activate environment:"
    echo "     source activate.sh"
    echo ""
    echo "  2. Add your training data:"
    echo "     cp /path/to/your/remixes/* data/raw_remixes/"
    echo ""
    echo "  3. Prepare dataset (run once):"
    echo "     python src/1_prepare_dataset.py --config configs/train_config.yaml"
    echo ""
    echo "  4. Train model:"
    echo "     python src/3_train.py --config configs/train_config.yaml"
    echo ""
    echo "  5. Generate remix:"
    echo "     python src/4_inference.py --vocal_path vocal.wav --prompt \"energetic house, 128 bpm\" --output_path remix.wav"
    echo ""
    echo -e "${BLUE}GUI (optional, install only when wanted):${NC}"
    if [[ "$WITH_GUI" == true ]]; then
        echo "  Gradio dependencies installed (--with-gui). PHP GUI needs no pip deps."
    else
        echo "  Not installed by this core setup - training/inference work without a GUI."
    fi
    echo "  PHP GUI (recommended):  ./setup_gui.sh   then   php -S 127.0.0.1:8080 -t .   -> http://127.0.0.1:8080/php_gui/"
    echo "  Gradio GUI (optional):  ./setup_gui.sh --install-gradio   then   python src/5_gui.py"
    echo ""
    echo -e "${BLUE}Configuration:${NC}"
    echo "  Edit configs/train_config.yaml for your GPU:"
    if [[ "$CUDA_AVAILABLE" == true ]]; then
        echo "  - GPU: $GPU_NAME (${VRAM}MB)"
        if [[ $VRAM -ge 20000 ]]; then
            echo "  - Recommended: batch_size=2, grad_accum=4, lora_rank=16, mixed_precision=bf16"
        elif [[ $VRAM -ge 14000 ]]; then
            echo "  - Recommended: batch_size=1, grad_accum=8, lora_rank=8, mixed_precision=bf16"
        else
            echo "  - Recommended: batch_size=1, grad_accum=16, lora_rank=8, mixed_precision=fp16"
        fi
    else
        echo "  - CPU mode: batch_size=1, grad_accum=1, mixed_precision=no (very slow)"
    fi
    echo ""
    echo -e "${BLUE}Documentation:${NC}"
    echo "  - README.md: Quick start guide"
    echo "  - TRAINING_GUIDE.md: Detailed training instructions"
    echo ""
}

# =============================================================================
# Main
# =============================================================================
main() {
    echo "============================================================================="
    echo "Vocal-to-Remix Setup Script"
    echo "============================================================================="
    echo ""

    detect_os
    install_system_deps
    detect_cuda
    setup_python_env
    install_pytorch
    install_python_deps
    setup_checkpoints
    setup_data_dirs
    verify_installation
    create_activation_script
    print_summary
}

main "$@"