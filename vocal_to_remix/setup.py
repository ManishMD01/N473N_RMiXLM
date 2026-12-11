#!/usr/bin/env python3
"""
Vocal-to-Remix: Cross-platform Python Setup Script (core LLM only)
Alternative to setup.sh for Windows or systems without bash.
Installs the model stack only; GUI deps are separate - use
setup_gui.sh (--install-gradio) when wanted, or --with-gui here.
"""

import argparse
import subprocess
import sys
import os
import platform
import venv
import shutil
from pathlib import Path

PROJECT_DIR = Path(__file__).parent.absolute()
VENV_DIR = PROJECT_DIR / "venv"
REQUIREMENTS_FILE = PROJECT_DIR / "requirements.txt"
GUI_REQUIREMENTS_FILE = PROJECT_DIR / "requirements-gui.txt"


def run_cmd(cmd, check=True, capture=False):
    """Run shell command."""
    print(f"$ {' '.join(cmd) if isinstance(cmd, list) else cmd}")
    result = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=capture, text=True)
    if check and result.returncode != 0:
        raise RuntimeError(f"Command failed: {cmd}\n{result.stderr}")
    return result


def detect_os():
    """Detect operating system."""
    system = platform.system().lower()
    if system == "linux":
        # Try to detect distro
        try:
            with open("/etc/os-release") as f:
                content = f.read().lower()
                if "ubuntu" in content or "debian" in content:
                    return "ubuntu"
                elif "oracle" in content:
                    return "ol"
                elif "fedora" in content or "rhel" in content:
                    return "fedora"
                elif "arch" in content:
                    return "arch"
        except:
            pass
        return "linux"
    elif system == "darwin":
        return "macos"
    elif system == "windows":
        return "windows"
    return "unknown"


def check_command(cmd):
    """Check if command exists."""
    return shutil.which(cmd) is not None


def install_system_deps(os_type, skip_system):
    """Install system dependencies."""
    if skip_system:
        print("[WARN] Skipping system package installation")
        return

    print(f"[INFO] Installing system dependencies for {os_type}...")

    linux_distros = ["ubuntu", "debian", "ol", "fedora", "arch"]
    if os_type in linux_distros and os.name == "posix" and os.geteuid() != 0:
        if not check_command("sudo"):
            print("[WARN] sudo is unavailable and this shell is not root; skipping system packages.")
            print("[WARN] Install ffmpeg, libsndfile, sox, git, and build tools as an administrator if needed.")
            return
        privilege = "sudo "
    else:
        privilege = ""

    if os_type in ["ubuntu", "debian"]:
        run_cmd(f"{privilege}apt-get update && {privilege}apt-get install -y ffmpeg libsndfile1 libsox-dev git curl wget build-essential python3-venv python3-dev")
    elif os_type in ["ol", "fedora"]:
        run_cmd(f"{privilege}dnf install -y ffmpeg libsndfile sox-devel git curl wget gcc gcc-c++ make python3-venv python3-devel")
    elif os_type == "arch":
        run_cmd(f"{privilege}pacman -S --needed --noconfirm ffmpeg libsndfile sox git curl wget base-devel python-virtualenv")
    elif os_type == "macos":
        if not check_command("brew"):
            raise RuntimeError("Homebrew not found. Install from https://brew.sh")
        run_cmd("brew install ffmpeg libsndfile sox git python@3.11")
    elif os_type == "windows":
        print("[WARN] Windows: Please install manually:")
        print("  - FFmpeg: https://ffmpeg.org/download.html (add to PATH)")
        print("  - Git: https://git-scm.com/")
        print("  - Python 3.10+: https://python.org/")
        print("  - Visual C++ Build Tools: https://visualstudio.microsoft.com/visual-cpp-build-tools/")
    else:
        print(f"[WARN] Unknown OS: {os_type}. Please install manually: ffmpeg, libsndfile, sox, git, python3-venv")


def detect_cuda(cpu_only):
    """Detect CUDA availability."""
    if cpu_only:
        print("[WARN] CPU-only mode enabled")
        return False, None, None, None

    if check_command("nvidia-smi"):
        result = run_cmd("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader", capture=True)
        if result.returncode == 0:
            parts = result.stdout.strip().split(", ")
            gpu_name = parts[0]
            vram_mb = int(parts[1].replace(" MiB", ""))
            driver = parts[2]

            # Get CUDA version
            result2 = run_cmd("nvidia-smi | grep 'CUDA Version'", capture=True, check=False)
            cuda_version = "unknown"
            if result2.returncode == 0:
                import re
                match = re.search(r'CUDA Version: (\d+\.\d+)', result2.stdout)
                if match:
                    cuda_version = match.group(1)

            print(f"[SUCCESS] GPU: {gpu_name} ({vram_mb}MB VRAM, Driver {driver}, CUDA {cuda_version})")
            return True, cuda_version, gpu_name, vram_mb

    print("[WARN] No NVIDIA GPU or drivers found")
    return False, None, None, None


def setup_venv(recreate=False):
    """Create virtual environment."""
    if VENV_DIR.exists():
        if recreate:
            print("[INFO] Removing existing virtual environment...")
            shutil.rmtree(VENV_DIR)
        else:
            print("[INFO] Virtual environment already exists")
            return

    print("[INFO] Creating virtual environment...")
    venv.create(VENV_DIR, with_pip=True)
    print(f"[SUCCESS] Virtual environment created at {VENV_DIR}")


def get_pip():
    """Get pip executable path."""
    if platform.system() == "Windows":
        return str(VENV_DIR / "Scripts" / "pip.exe")
    return str(VENV_DIR / "bin" / "pip")


def get_python():
    """Get python executable path."""
    if platform.system() == "Windows":
        return str(VENV_DIR / "Scripts" / "python.exe")
    return str(VENV_DIR / "bin" / "python")


def install_pytorch(pip, cuda_available, cuda_version):
    """Install PyTorch with appropriate CUDA version."""
    print("[INFO] Installing PyTorch...")

    if not cuda_available:
        print("[WARN] Installing CPU-only PyTorch")
        run_cmd([pip, "install", "torch", "torchaudio", "--index-url", "https://download.pytorch.org/whl/cpu"])
    else:
        # Parse CUDA version
        try:
            major, minor = map(int, cuda_version.split(".")[:2])
            if major >= 12:
                url = "https://download.pytorch.org/whl/cu121"
            elif major == 11 and minor >= 8:
                url = "https://download.pytorch.org/whl/cu118"
            else:
                print(f"[WARN] CUDA {cuda_version} may not be supported, trying cu118")
                url = "https://download.pytorch.org/whl/cu118"
        except:
            url = "https://download.pytorch.org/whl/cu118"

        run_cmd([pip, "install", "torch", "torchaudio", "--index-url", url])

    # Verify
    python = get_python()
    result = run_cmd([python, "-c", "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.version.cuda}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU\"}')"], capture=True)
    print(result.stdout)


def install_requirements(pip):
    """Install Python requirements."""
    print("[INFO] Installing Python dependencies...")
    run_cmd([pip, "install", "--upgrade", "pip", "setuptools", "wheel"])
    run_cmd([pip, "install", "--only-binary=av", "av>=12.0.0,<13.0.0"])
    run_cmd([pip, "install", "-r", str(REQUIREMENTS_FILE)])
    run_cmd([pip, "install", "--no-deps", "xformers==0.0.36", "audiocraft==1.3.0"])


def setup_checkpoints(model_path):
    """Setup model checkpoints."""
    checkpoint_dir = PROJECT_DIR / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)

    if model_path:
        model_path = Path(model_path).resolve()
        if model_path.is_dir():
            print(f"[INFO] Linking checkpoints from {model_path}")
            for f in model_path.glob("*.pt"):
                link = checkpoint_dir / f.name
                if link.exists():
                    link.unlink()
                link.symlink_to(f)
                print(f"  Linked: {f.name}")
        elif model_path.is_file():
            link = checkpoint_dir / model_path.name
            if link.exists():
                link.unlink()
            link.symlink_to(model_path)
            print(f"  Linked: {model_path.name}")
        else:
            print(f"[WARN] Model path not found: {model_path}")
    else:
        print("[INFO] No existing model provided. Will download pretrained weights on first run.")


def setup_data_dirs():
    """Create data directories."""
    (PROJECT_DIR / "data" / "raw_remixes").mkdir(parents=True, exist_ok=True)
    (PROJECT_DIR / "data" / "processed").mkdir(parents=True, exist_ok=True)
    print("[SUCCESS] Data directories created")


def verify_installation(python):
    """Verify installation works."""
    print("[INFO] Verifying installation...")

    verify_code = """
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

if torch.cuda.is_available():
    print(f"✓ CUDA available: {torch.cuda.get_device_name(0)}")
    print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
else:
    print("⚠ CUDA not available (CPU mode)")

try:
    from audiocraft.models import MusicGen
    print("✓ MusicGen import successful")
except Exception as e:
    print(f"✗ MusicGen import failed: {e}")
    sys.exit(1)

try:
    import demucs.separate
    print("✓ Demucs import successful")
except Exception as e:
    print(f"✗ Demucs import failed: {e}")
    sys.exit(1)

from pydub.utils import which
if which("ffmpeg"):
    print("✓ FFmpeg found")
else:
    print("✗ FFmpeg NOT found - MP3 export will fail")

print("\\n✓ All verification checks passed!")
"""

    result = run_cmd([python, "-c", verify_code], capture=True)
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError("Verification failed")


def create_activate_script():
    """Create activation script."""
    if platform.system() == "Windows":
        script = PROJECT_DIR / "activate.bat"
        content = f"""@echo off
call "{VENV_DIR}\\Scripts\\activate.bat"
set PYTHONPATH={PROJECT_DIR}\\src;%PYTHONPATH%
echo ✓ Vocal-to-Remix environment activated
echo   Project: {PROJECT_DIR}
echo   Python: %PYTHON%
echo.
echo Quick commands:
echo   python src/1_prepare_dataset.py --config configs/train_config.yaml
echo   python src/3_train.py --config configs/train_config.yaml
echo   python src/4_inference.py --vocal_path vocal.wav --prompt "house 128bpm" --output_path remix.wav
"""
    else:
        script = PROJECT_DIR / "activate.sh"
        content = f"""#!/usr/bin/env bash
# Vocal-to-Remix Environment Activation
# Usage: source activate.sh

PROJECT_DIR="{PROJECT_DIR}"
VENV_DIR="{VENV_DIR}"

if [[ ! -d "$VENV_DIR" ]]; then
    echo "Virtual environment not found. Run setup.py first."
    return 1
fi

source "$VENV_DIR/bin/activate"
export PYTHONPATH="${{PROJECT_DIR}}/src:${{PYTHONPATH}}"

echo "✓ Vocal-to-Remix environment activated"
echo "  Project: $PROJECT_DIR"
echo "  Python: $(which python)"
echo ""
echo "Quick commands:"
echo "  python src/1_prepare_dataset.py --config configs/train_config.yaml"
echo "  python src/3_train.py --config configs/train_config.yaml"
echo "  python src/4_inference.py --vocal_path vocal.wav --prompt \"house 128bpm\" --output_path remix.wav
"""

    script.write_text(content)
    if platform.system() != "Windows":
        script.chmod(0o755)
    print(f"[SUCCESS] Created {script.name}")


def print_summary(cuda_available, gpu_name, vram_mb):
    """Print setup summary."""
    print("\n" + "=" * 70)
    print("SETUP COMPLETE!")
    print("=" * 70)
    print(f"\nProject directory: {PROJECT_DIR}")
    print(f"Virtual env: {VENV_DIR}")
    print()
    print("Next steps:")
    print("  1. Activate environment:")
    if platform.system() == "Windows":
        print("     activate.bat")
    else:
        print("     source activate.sh")
    print()
    print("  2. Add your training data:")
    print(f"     cp /path/to/your/remixes/* {PROJECT_DIR}/data/raw_remixes/")
    print()
    print("  3. Prepare dataset (run once):")
    print("     python src/1_prepare_dataset.py --config configs/train_config.yaml")
    print()
    print("  4. Train model:")
    print("     python src/3_train.py --config configs/train_config.yaml")
    print()
    print("  5. Generate remix:")
    print("     python src/4_inference.py --vocal_path vocal.wav --prompt \"energetic house, 128 bpm\" --output_path remix.wav")
    print()
    print("GUI (optional, install only when wanted):")
    print("  Not installed by this core setup - training/inference work without a GUI.")
    print("  PHP GUI (recommended):  ./setup_gui.sh   then   php -S 127.0.0.1:8080 -t .   -> http://127.0.0.1:8080/php_gui/")
    print("  Gradio GUI (optional):  ./setup_gui.sh --install-gradio   then   python src/5_gui.py")
    print()

    if cuda_available:
        print("GPU Configuration Recommendations:")
        print(f"  GPU: {gpu_name} ({vram_mb}MB)")
        if vram_mb >= 20000:
            print("  - batch_size=2, grad_accum=4, lora_rank=16, mixed_precision=bf16")
        elif vram_mb >= 14000:
            print("  - batch_size=1, grad_accum=8, lora_rank=8, mixed_precision=bf16")
        else:
            print("  - batch_size=1, grad_accum=16, lora_rank=8, mixed_precision=fp16")
    else:
        print("CPU Mode: batch_size=1, grad_accum=1, mixed_precision=no (very slow)")

    print()
    print("Documentation:")
    print("  - README.md: Quick start guide")
    print("  - TRAINING_GUIDE.md: Detailed training instructions")


def main():
    parser = argparse.ArgumentParser(description="Vocal-to-Remix Setup Script")
    parser.add_argument("--cpu-only", action="store_true", help="Force CPU-only installation")
    parser.add_argument("--skip-system", action="store_true", help="Skip system package installation")
    parser.add_argument("--model-path", type=str, help="Path to existing checkpoints to link")
    parser.add_argument("--recreate-venv", action="store_true", help="Recreate virtual environment")
    parser.add_argument("--with-gui", action="store_true",
                        help="Also install optional Gradio GUI deps (requirements-gui.txt); "
                             "PHP GUI never needs pip packages (see setup_gui.sh)")
    args = parser.parse_args()

    print("=" * 70)
    print("Vocal-to-Remix Setup Script (Python)")
    print("=" * 70)

    os_type = detect_os()
    print(f"[INFO] Detected OS: {os_type}")

    install_system_deps(os_type, args.skip_system)
    cuda_available, cuda_version, gpu_name, vram_mb = detect_cuda(args.cpu_only)
    setup_venv(args.recreate_venv)

    pip = get_pip()
    python = get_python()

    install_pytorch(pip, cuda_available, cuda_version)
    install_requirements(pip)
    if args.with_gui:
        print("[INFO] Installing optional Gradio GUI dependencies (--with-gui)...")
        run_cmd([pip, "install", "-r", str(GUI_REQUIREMENTS_FILE)])
    else:
        print("[INFO] Skipping GUI dependencies (core LLM only). Install a GUI anytime with setup_gui.sh")
    setup_checkpoints(args.model_path)
    setup_data_dirs()
    verify_installation(python)
    create_activate_script()
    print_summary(cuda_available, gpu_name, vram_mb)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[ERROR] Setup interrupted")
        sys.exit(1)
    except Exception as e:
        print(f"\n[ERROR] Setup failed: {e}")
        sys.exit(1)