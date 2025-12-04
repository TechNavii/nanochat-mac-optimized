#!/bin/bash
# =============================================================================
# setup.sh - Setup nanochat with Mac optimizations
# =============================================================================
# This script:
#   1. Clones the official karpathy/nanochat repository
#   2. Applies MPS optimizations to training scripts
#   3. Sets up the Python environment
#   4. Builds the Rust tokenizer
#
# Usage:
#   chmod +x setup.sh
#   ./setup.sh
# =============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NANOCHAT_DIR="$SCRIPT_DIR/nanochat"
NANOCHAT_REPO="https://github.com/karpathy/nanochat.git"

echo "=============================================="
echo "   nanochat Mac Optimization Setup"
echo "=============================================="
echo ""

# -----------------------------------------------------------------------------
# Step 1: Clone nanochat repository
# -----------------------------------------------------------------------------
echo "[1/6] Cloning nanochat repository..."

if [ -d "$NANOCHAT_DIR" ]; then
    echo "  Directory 'nanochat' already exists."
    read -p "  Delete and re-clone? (y/N): " confirm
    if [[ $confirm == [yY] ]]; then
        rm -rf "$NANOCHAT_DIR"
        git clone "$NANOCHAT_REPO" "$NANOCHAT_DIR"
        echo "  Cloned fresh copy of nanochat"
    else
        echo "  Keeping existing directory"
    fi
else
    git clone "$NANOCHAT_REPO" "$NANOCHAT_DIR"
    echo "  Cloned nanochat successfully"
fi

# -----------------------------------------------------------------------------
# Step 2: Apply MPS optimizations
# -----------------------------------------------------------------------------
echo ""
echo "[2/6] Applying MPS optimizations..."

# Copy optimized training scripts
cp "$SCRIPT_DIR/patches/scripts/base_train.py" "$NANOCHAT_DIR/scripts/base_train.py"
cp "$SCRIPT_DIR/patches/scripts/mid_train.py" "$NANOCHAT_DIR/scripts/mid_train.py"
cp "$SCRIPT_DIR/patches/scripts/chat_sft.py" "$NANOCHAT_DIR/scripts/chat_sft.py"
echo "  Applied MPS autocast optimizations to training scripts"

# Copy our run script
cp "$SCRIPT_DIR/run_mac_studio.sh" "$NANOCHAT_DIR/run_mac_studio.sh"
chmod +x "$NANOCHAT_DIR/run_mac_studio.sh"
echo "  Added run_mac_studio.sh training pipeline"

# -----------------------------------------------------------------------------
# Step 3: Install uv package manager
# -----------------------------------------------------------------------------
echo ""
echo "[3/6] Installing uv package manager..."

if command -v uv &>/dev/null; then
    echo "  uv is already installed: $(uv --version)"
else
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
    echo "  Installed uv package manager"
fi

# -----------------------------------------------------------------------------
# Step 4: Create Python virtual environment
# -----------------------------------------------------------------------------
echo ""
echo "[4/6] Setting up Python virtual environment..."

cd "$NANOCHAT_DIR"

if [ -d ".venv" ]; then
    echo "  Virtual environment already exists"
else
    uv venv
    echo "  Created virtual environment"
fi

# Install dependencies (use cpu extra for Mac - includes MPS support)
uv sync --extra cpu
echo "  Installed Python dependencies"

# -----------------------------------------------------------------------------
# Step 5: Install Rust and build tokenizer
# -----------------------------------------------------------------------------
echo ""
echo "[5/6] Setting up Rust tokenizer..."

if command -v rustc &>/dev/null; then
    echo "  Rust is already installed: $(rustc --version)"
else
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
    source "$HOME/.cargo/env"
    echo "  Installed Rust"
fi

# Build the tokenizer
export PATH="$HOME/.cargo/bin:$PATH"
unset CONDA_PREFIX  # Prevent maturin issues
source .venv/bin/activate
maturin develop --release --manifest-path rustbpe/Cargo.toml
echo "  Built rustbpe tokenizer"

# -----------------------------------------------------------------------------
# Step 6: Verify MPS
# -----------------------------------------------------------------------------
echo ""
echo "[6/6] Verifying MPS availability..."

python3 -c "
import torch
mps_available = torch.backends.mps.is_available()
print(f'  PyTorch version: {torch.__version__}')
print(f'  MPS available: {mps_available}')
if not mps_available:
    print('  WARNING: MPS not available, training will use CPU (very slow)')
"

# -----------------------------------------------------------------------------
# Done!
# -----------------------------------------------------------------------------
echo ""
echo "=============================================="
echo "   Setup Complete!"
echo "=============================================="
echo ""
echo "To start training:"
echo ""
echo "  cd nanochat"
echo "  source .venv/bin/activate"
echo "  ./run_mac_studio.sh              # Standard (~1.5-2 hrs)"
echo "  ./run_mac_studio.sh --extended   # Better (~4-6 hrs)"
echo "  ./run_mac_studio.sh --extreme    # High quality (~10-14 hrs)"
echo ""
echo "After training, chat with your model:"
echo ""
echo "  python -m scripts.chat_web       # Web UI at http://localhost:8000"
echo "  python -m scripts.chat_cli       # Command line"
echo ""
