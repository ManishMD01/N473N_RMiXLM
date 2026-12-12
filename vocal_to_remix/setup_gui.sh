#!/usr/bin/env bash
# =============================================================================
# Vocal-to-Remix: GUI-Only Setup Script
# =============================================================================
# Installs ONLY what a GUI needs, on demand:
#   - PHP (for the recommended PHP GUI in php_gui/) - no pip packages needed
#   - optionally Gradio (for src/5_gui.py) with --install-gradio
# It never installs the LLM stack - run ./setup.sh for that (training and
# CLI inference work without any GUI). The GUI page loads without the core
# venv, but actual generation needs it, so this script warns if it's absent.
#
# Usage:
#   chmod +x setup_gui.sh
#   ./setup_gui.sh [--install-gradio] [--skip-system]
#   ./setup_gui.sh --start [--port 8080]
#
# Options:
#   --install-gradio  Also pip-install requirements-gui.txt into ../venv
#                     (requires the core venv from ./setup.sh to exist)
#   --start           Start PHP, or Gradio when PHP is unavailable
#   --port N          Port for --start (default 8080)
#   --skip-system     Don't install PHP via apt/dnf/pacman/brew (check only)
#   --help            Show this help
# =============================================================================

set -euo pipefail

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; BLUE='\033[0;34m'; NC='\033[0m'

INSTALL_GRADIO=false
START_SERVER=false
SKIP_SYSTEM=false
PORT=8080
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${PROJECT_DIR}/venv"

log_info()    { echo -e "${BLUE}[INFO]${NC} $*"; }
log_success() { echo -e "${GREEN}[SUCCESS]${NC} $*"; }
log_warn()    { echo -e "${YELLOW}[WARN]${NC} $*"; }
log_error()   { echo -e "${RED}[ERROR]${NC} $*"; }

show_help() { grep '^#' "${BASH_SOURCE[0]}" | cut -c4-; exit 0; }
check_command() { command -v "$1" >/dev/null 2>&1; }
gradio_installed() {
    [[ -x "${VENV_DIR}/bin/python" ]] && "${VENV_DIR}/bin/python" -c 'import gradio' >/dev/null 2>&1
}
run_privileged() {
    if [[ $EUID -eq 0 ]]; then "$@"; else sudo "$@"; fi
}

while [[ $# -gt 0 ]]; do
    case $1 in
        --install-gradio) INSTALL_GRADIO=true; shift ;;
        --start) START_SERVER=true; shift ;;
        --port) PORT="$2"; shift 2 ;;
        --skip-system) SKIP_SYSTEM=true; shift ;;
        --help|-h) show_help ;;
        *) log_error "Unknown option: $1"; show_help ;;
    esac
done

detect_os() {
    if [[ "$OSTYPE" == "linux-gnu"* && -f /etc/os-release ]]; then
        . /etc/os-release
        OS=$ID
    elif [[ "$OSTYPE" == "darwin"* ]]; then
        OS="macos"
    else
        OS="unknown"
    fi
    log_info "Detected OS: $OS"
}

install_php() {
    if check_command php; then
        log_success "PHP already installed: $(php -r 'echo PHP_VERSION;')"
        return
    fi
    if [[ "$SKIP_SYSTEM" == true ]]; then
        log_warn "PHP not found and --skip-system set."
        return
    fi
    if [[ $EUID -ne 0 ]] && ! check_command sudo; then
        if [[ "$INSTALL_GRADIO" == true || "$START_SERVER" == true ]]; then
            log_warn "Cannot install PHP without root or sudo; continuing with the available GUI setup."
            return
        fi
        log_error "Cannot install PHP: this shell is not root and sudo is unavailable."
        log_error "Ask an administrator to install PHP 8.0+ (including php-cli and php-mbstring), then re-run."
        exit 1
    fi

    log_info "Installing PHP..."
    case $OS in
        ubuntu|debian|pop|linuxmint)
            run_privileged apt-get update
            run_privileged apt-get install -y php-cli php-mbstring ;;
        ol|fedora|rhel|centos|rocky|almalinux)
            run_privileged dnf install -y php-cli php-mbstring ;;
        arch|manjaro)
            run_privileged pacman -S --needed --noconfirm php ;;
        macos)
            if ! check_command brew; then
                log_error "Homebrew not found. Install from https://brew.sh, then: brew install php"
                exit 1
            fi
            brew install php ;;
        *)
            log_error "Unknown OS '$OS'. Install PHP 8.0+ manually (php-cli, php-mbstring), then re-run."
            exit 1 ;;
    esac
    log_success "PHP installed: $(php -r 'echo PHP_VERSION;')"
}

check_php() {
    if ! check_command php; then
        log_error "PHP is still not available - cannot continue."
        exit 1
    fi
    local version major
    version=$(php -r 'echo PHP_VERSION;')
    major=$(echo "$version" | cut -d. -f1)
    if [[ "$major" -lt 8 ]]; then
        log_error "PHP $version found, but the GUI needs PHP >= 8.0. Please upgrade."
        exit 1
    fi
    log_success "PHP $version OK"

    local missing=()
    for ext in fileinfo mbstring json; do
        php -r "exit(extension_loaded('${ext}') ? 0 : 1);" || missing+=("$ext")
    done
    if [[ ${#missing[@]} -gt 0 ]]; then
        log_error "Missing PHP extension(s): ${missing[*]}"
        log_error "Install e.g.: sudo apt install php-mbstring  (fileinfo ships with php-common)"
        exit 1
    fi
    log_success "PHP extensions OK (fileinfo, mbstring, json)"
}

lint_gui() {
    log_info "Syntax-checking PHP GUI files..."
    local failed=0
    for f in "${PROJECT_DIR}/php_gui/index.php" "${PROJECT_DIR}/php_gui/lib.php" \
             "${PROJECT_DIR}/php_gui/config.php" "${PROJECT_DIR}/php_gui/api/generate.php" \
             "${PROJECT_DIR}/php_gui/api/status.php" "${PROJECT_DIR}/php_gui/api/download.php"; do
        if ! php -l "$f" >/dev/null; then
            log_error "Syntax error in $f"
            failed=1
        fi
    done
    [[ $failed -eq 0 ]] || exit 1
    log_success "PHP GUI files OK"
}

prepare_outputs() {
    mkdir -p "${PROJECT_DIR}/outputs/jobs"
    chmod 775 "${PROJECT_DIR}/outputs" "${PROJECT_DIR}/outputs/jobs" 2>/dev/null || true
    log_success "Outputs directory ready: ${PROJECT_DIR}/outputs/jobs"
}

check_core() {
    if [[ -x "${VENV_DIR}/bin/python" ]]; then
        log_success "Core LLM venv found (${VENV_DIR}/bin/python) - generation will work."
    else
        log_warn "Core LLM venv NOT found. The GUI page will load, but generation needs the model stack:"
        log_warn "  ./setup.sh            # core LLM setup (no GUI deps)"
    fi
}

install_gradio() {
    if [[ "$INSTALL_GRADIO" != true ]]; then
        log_info "Skipping Gradio (--install-gradio not set). The PHP GUI needs no pip packages."
        return
    fi
    if [[ ! -x "${VENV_DIR}/bin/pip" ]]; then
        log_warn "No venv pip found - run ./setup.sh (core) first, then: ./setup_gui.sh --install-gradio"
        return
    fi
    log_info "Installing Gradio GUI dependencies into venv..."
    # NOTE: pip may print "ERROR: dependency resolver ... audiocraft 1.3.0
    # requires torch==2.1.0 ..." warnings here. Those are EXPECTED and
    # harmless: audiocraft is installed --no-deps by setup.sh on purpose
    # (its PyPI pins conflict with this stack). The import check below is
    # what actually verifies a working install.
    "${VENV_DIR}/bin/pip" install -r "${PROJECT_DIR}/requirements-gui.txt"
    if "${VENV_DIR}/bin/python" -c "import torch, audiocraft" 2>/dev/null; then
        log_success "Core imports OK (torch, audiocraft)"
    else
        log_warn "Core import check failed (torch/audiocraft) - re-run ./setup.sh to repair the core venv."
    fi
    if "${VENV_DIR}/bin/python" -c "import gradio; print('gradio', gradio.__version__)" 2>/dev/null; then
        log_success "Gradio installed. Run it with: source activate.sh && python src/5_gui.py"
    else
        log_warn "Gradio import check failed - see the pip output above."
    fi
}

print_summary() {
    echo ""
    echo "============================================================================="
    echo -e "${GREEN}GUI Setup Complete!${NC} (core LLM untouched)"
    echo "============================================================================="
    echo ""
    if check_command php; then
        echo "Start the PHP GUI:"
        echo "  php -S 127.0.0.1:${PORT} -t ${PROJECT_DIR}"
        echo "  -> open http://127.0.0.1:${PORT}/php_gui/"
        echo ""
    else
        echo "PHP GUI unavailable; install PHP 8.0+ to use it."
        echo ""
    fi
    if [[ "$INSTALL_GRADIO" == true ]]; then
        echo "Gradio GUI (optional): source activate.sh && python src/5_gui.py"
    else
        echo "Gradio GUI not installed. Add anytime: ./setup_gui.sh --install-gradio"
    fi
    echo ""
}

main() {
    echo "============================================================================="
    echo "Vocal-to-Remix GUI Setup (PHP GUI + optional Gradio)"
    echo "============================================================================="
    echo ""

    detect_os
    install_php
    if check_command php; then
        check_php
        lint_gui
        prepare_outputs
    elif [[ "$INSTALL_GRADIO" == true || "$START_SERVER" == true ]]; then
        log_warn "Skipping PHP GUI checks; PHP is not installed."
    else
        check_php
    fi
    check_core
    install_gradio
    print_summary

    if [[ "$START_SERVER" == true ]]; then
        if check_command php; then
            log_info "Starting PHP server on http://127.0.0.1:${PORT}/php_gui/ (Ctrl+C to stop)"
            exec php -S "127.0.0.1:${PORT}" -t "${PROJECT_DIR}"
        elif gradio_installed; then
            log_info "PHP is unavailable; starting Gradio on http://127.0.0.1:${PORT}/ (Ctrl+C to stop)"
            exec "${VENV_DIR}/bin/python" "${PROJECT_DIR}/src/5_gui.py" --server-port "$PORT"
        else
            log_error "Cannot start a GUI: install PHP 8.0+ or install Gradio with ./setup_gui.sh --install-gradio."
            exit 1
        fi
    fi
}

main "$@"