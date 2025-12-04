#!/bin/bash
# =============================================================================
# run_mac_studio.sh - Training pipeline for nanochat on Apple Mac Studio
# =============================================================================
# This script runs the complete nanochat training pipeline optimized for
# Apple Silicon (M1/M2/M3) with Metal Performance Shaders (MPS).
#
# Prerequisites:
#   - Run setup_mac.sh first to install all dependencies
#   - Activate the virtual environment: source .venv/bin/activate
#
# Usage:
#   ./run_mac_studio.sh              # Full pipeline with defaults
#   ./run_mac_studio.sh --quick      # Quick demo (fewer iterations)
#   ./run_mac_studio.sh --depth 4    # Custom model depth
#   ./run_mac_studio.sh --help       # Show all options
#
# Estimated time (Mac Studio M3 Ultra @ ~650 iterations/minute):
#   Quick mode:  ~20 minutes (basic responses)
#   Default:     ~1.5-2 hours (functional conversations)
#   Extended:    ~4-6 hours (better quality)
#   Extreme:     ~16-20 hours (high quality, near nanochat defaults)
# =============================================================================

set -e  # Exit on any error

# -----------------------------------------------------------------------------
# Verify we're in the correct directory (must contain nanochat/ folder)
# -----------------------------------------------------------------------------
if [ ! -d "nanochat" ] || [ ! -f "nanochat/__init__.py" ]; then
    echo "ERROR: This script must be run from the nanochat repository root."
    echo "       (the directory containing the 'nanochat/' folder)"
    echo ""
    echo "Current directory: $(pwd)"
    echo ""
    echo "Please run:"
    echo "  cd /path/to/nanochat"
    echo "  ./run_mac_studio.sh"
    exit 1
fi

# -----------------------------------------------------------------------------
# Configuration (can be overridden via command line)
# -----------------------------------------------------------------------------
# Training quality levels (M3 Ultra benchmarks: ~650 iterations/minute):
#   --quick:    ~20 min, basic model for testing
#   default:    ~1.5-2 hours, FUNCTIONAL model, can hold conversations
#   --extended: ~4-6 hours, BETTER quality model with more coherent responses
#   --extreme:  ~16-20 hours, HIGH quality model (near nanochat defaults)

DEPTH=6                    # Model depth (layers). 4=tiny, 6=small, 8=medium, 12=large
MAX_SEQ_LEN=1024           # Context length
DEVICE_BATCH_SIZE=4        # Batch size per device (reduce if OOM)
TOTAL_BATCH_SIZE=4096      # Total batch size (tokens)

# CRITICAL: These iteration counts determine model quality!
# M3 Ultra can do ~650 iterations/minute, so we can train MUCH more
BASE_ITERATIONS=25000      # Base training: ~100M tokens, ratio ~1.6 for d6 (~40 min)
MID_ITERATIONS=15000       # Midtraining: ~60M tokens (~25 min)
SFT_ITERATIONS=5000        # SFT: ~5000 examples (~15 min)

TOKENIZER_CHARS=1000000000 # Characters for tokenizer training (1B)
DATA_SHARDS=40             # Number of data shards (~4GB, enough for 100M+ tokens)
QUICK_MODE=false           # Quick demo mode (NOT recommended for actual use)
EXTENDED_MODE=false        # Extended training for better quality
EXTREME_MODE=false         # Extreme training for high quality (overnight)

# -----------------------------------------------------------------------------
# Parse command line arguments
# -----------------------------------------------------------------------------
while [[ $# -gt 0 ]]; do
    case $1 in
        --quick)
            # Quick mode: Just tests the pipeline, NOT for real use
            echo "WARNING: Quick mode produces a low quality model!"
            echo "         Use default mode for a functional model."
            QUICK_MODE=true
            DEPTH=4
            BASE_ITERATIONS=5000    # ~20M tokens, ~8 min on M3 Ultra
            MID_ITERATIONS=3000     # ~12M tokens, ~5 min
            SFT_ITERATIONS=1000     # ~3 min
            TOKENIZER_CHARS=200000000
            DATA_SHARDS=10
            shift
            ;;
        --extended)
            # Extended mode: Better quality, longer training
            EXTENDED_MODE=true
            DEPTH=8
            BASE_ITERATIONS=75000   # ~300M tokens, ratio ~3.3 for d8 (~2 hours)
            MID_ITERATIONS=30000    # ~120M tokens (~50 min)
            SFT_ITERATIONS=10000    # ~20 min
            TOKENIZER_CHARS=2000000000
            DATA_SHARDS=80          # ~8GB, enough for 300M+ tokens
            shift
            ;;
        --extreme)
            # Extreme mode: Near nanochat defaults, overnight training
            # d12 model (~194M params) with ratio ~10 (2B tokens)
            EXTREME_MODE=true
            DEPTH=12                 # Larger model (~194M params)
            BASE_ITERATIONS=500000   # ~2B tokens, ratio ~10 for d12 (~13 hours)
            MID_ITERATIONS=100000    # ~400M tokens (~2.5 hours)
            SFT_ITERATIONS=30000     # ~1 hour
            TOKENIZER_CHARS=2000000000
            DATA_SHARDS=200          # ~20GB, enough for 2B+ tokens
            shift
            ;;
        --depth)
            DEPTH="$2"
            shift 2
            ;;
        --base-iterations)
            BASE_ITERATIONS="$2"
            shift 2
            ;;
        --batch-size)
            DEVICE_BATCH_SIZE="$2"
            shift 2
            ;;
        --help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Training Modes (times for M3 Ultra @ ~650 iter/min):"
            echo "  (default)         Standard training (~1.5-2 hours), functional model"
            echo "  --quick           Quick mode (~20 min), basic responses"
            echo "  --extended        Extended training (~4-6 hours), better quality"
            echo "  --extreme         Extreme training (~16-20 hours), near nanochat defaults"
            echo ""
            echo "Custom Options:"
            echo "  --depth N            Model depth/layers (default: 6)"
            echo "  --base-iterations N  Base training iterations (default: 25000)"
            echo "  --batch-size N       Device batch size (default: 4, reduce if OOM)"
            echo "  --help               Show this help message"
            echo ""
            echo "Examples:"
            echo "  $0                              # Standard (~1.5-2 hrs)"
            echo "  $0 --extended                   # Better quality (~4-6 hrs)"
            echo "  $0 --extreme                    # High quality (~16-20 hrs)"
            echo "  $0 --depth 8 --base-iterations 50000  # Custom"
            echo ""
            echo "Training tokens (ratio = tokens/params, need 1+ for basic, 10+ for good):"
            echo "  Quick:    d4, ~32M tokens (ratio ~1.9)"
            echo "  Default:  d6, ~160M tokens (ratio ~2.6)"
            echo "  Extended: d8, ~420M tokens (ratio ~4.6)"
            echo "  Extreme:  d12, ~2B tokens (ratio ~10, near Chinchilla optimal)"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

# -----------------------------------------------------------------------------
# Setup environment
# -----------------------------------------------------------------------------
# Calculate estimated training tokens and time
TOTAL_BASE_TOKENS=$((BASE_ITERATIONS * TOTAL_BATCH_SIZE))
TOTAL_MID_TOKENS=$((MID_ITERATIONS * TOTAL_BATCH_SIZE))
TOTAL_SFT_TOKENS=$((SFT_ITERATIONS * TOTAL_BATCH_SIZE))

echo "=============================================="
echo "   nanochat Mac Studio Training Pipeline"
echo "=============================================="
echo ""
echo "Configuration:"
echo "  Model depth:      $DEPTH layers (~$((DEPTH * DEPTH * 64 * 64 / 1000000))M params)"
echo "  Sequence length:  $MAX_SEQ_LEN"
echo "  Batch size:       $DEVICE_BATCH_SIZE (device) / $TOTAL_BATCH_SIZE (total)"
echo ""
echo "Training Plan:"
echo "  Base training:    $BASE_ITERATIONS iterations (~$((TOTAL_BASE_TOKENS / 1000000))M tokens)"
echo "  Midtraining:      $MID_ITERATIONS iterations (~$((TOTAL_MID_TOKENS / 1000000))M tokens)"
echo "  SFT:              $SFT_ITERATIONS iterations"
echo "  Data shards:      $DATA_SHARDS (~$((DATA_SHARDS * 100))MB download)"
echo ""
if $QUICK_MODE; then
    echo "  Mode:             QUICK (basic quality, ~20 min)"
elif $EXTENDED_MODE; then
    echo "  Mode:             EXTENDED (better quality, ~4-6 hrs)"
elif $EXTREME_MODE; then
    echo "  Mode:             EXTREME (high quality, ~16-20 hrs)"
else
    echo "  Mode:             STANDARD (functional model, ~1.5-2 hrs)"
fi
echo ""

# Environment setup
export NANOCHAT_BASE_DIR="$HOME/.cache/nanochat"
export OMP_NUM_THREADS=$(sysctl -n hw.ncpu 2>/dev/null || echo 8)
mkdir -p "$NANOCHAT_BASE_DIR"

# Prevent maturin confusion with conda
unset CONDA_PREFIX

# Activate virtual environment if not already active
if [[ -z "$VIRTUAL_ENV" ]]; then
    if [[ -f ".venv/bin/activate" ]]; then
        echo "Activating virtual environment..."
        source .venv/bin/activate
    else
        echo "ERROR: Virtual environment not found. Run setup_mac.sh first."
        exit 1
    fi
fi

# Record start time
START_TIME=$(date +%s)

# -----------------------------------------------------------------------------
# Reset report
# -----------------------------------------------------------------------------
echo ""
echo "[Stage 0/5] Resetting report..."
python -m nanochat.report reset

# -----------------------------------------------------------------------------
# Stage 1: Download data and train tokenizer
# -----------------------------------------------------------------------------
echo ""
echo "[Stage 1/5] Downloading data and training tokenizer..."
echo "  Downloading $DATA_SHARDS data shards..."
python -m nanochat.dataset -n $DATA_SHARDS

echo "  Training tokenizer on ${TOKENIZER_CHARS} characters..."
python -m scripts.tok_train --max_chars=$TOKENIZER_CHARS
python -m scripts.tok_eval
echo "  Tokenizer training complete!"

# -----------------------------------------------------------------------------
# Stage 2: Base model training (pretraining)
# -----------------------------------------------------------------------------
echo ""
echo "[Stage 2/5] Base model training (pretraining)..."
echo "  Model: depth=$DEPTH (~$((DEPTH * DEPTH * 64 * 64 / 1000000))M params)"
echo "  This may take a while..."

# Calculate eval frequency (every ~10% of training)
BASE_EVAL_EVERY=$((BASE_ITERATIONS / 10))
if [ $BASE_EVAL_EVERY -lt 50 ]; then BASE_EVAL_EVERY=50; fi

python -m scripts.base_train \
    --depth=$DEPTH \
    --max_seq_len=$MAX_SEQ_LEN \
    --device_batch_size=$DEVICE_BATCH_SIZE \
    --total_batch_size=$TOTAL_BATCH_SIZE \
    --eval_every=$BASE_EVAL_EVERY \
    --eval_tokens=8192 \
    --core_metric_every=-1 \
    --sample_every=$((BASE_ITERATIONS / 4)) \
    --num_iterations=$BASE_ITERATIONS

echo "  Base training complete!"
echo "  Trained on ~$((BASE_ITERATIONS * TOTAL_BATCH_SIZE / 1000000))M tokens"

# -----------------------------------------------------------------------------
# Stage 3: Midtraining
# -----------------------------------------------------------------------------
echo ""
echo "[Stage 3/5] Midtraining..."

# Download identity conversations if not present
IDENTITY_FILE="$NANOCHAT_BASE_DIR/identity_conversations.jsonl"
if [[ ! -f "$IDENTITY_FILE" ]]; then
    echo "  Downloading identity conversations..."
    curl -L -o "$IDENTITY_FILE" https://karpathy-public.s3.us-west-2.amazonaws.com/identity_conversations.jsonl
fi

# Calculate eval frequency
MID_EVAL_EVERY=$((MID_ITERATIONS / 10))
if [ $MID_EVAL_EVERY -lt 50 ]; then MID_EVAL_EVERY=50; fi

python -m scripts.mid_train \
    --max_seq_len=$MAX_SEQ_LEN \
    --device_batch_size=$DEVICE_BATCH_SIZE \
    --eval_every=$MID_EVAL_EVERY \
    --eval_tokens=8192 \
    --total_batch_size=$TOTAL_BATCH_SIZE \
    --num_iterations=$MID_ITERATIONS

echo "  Midtraining complete!"
echo "  Trained on ~$((MID_ITERATIONS * TOTAL_BATCH_SIZE / 1000000))M tokens"

# -----------------------------------------------------------------------------
# Stage 4: Supervised Fine-Tuning (SFT)
# -----------------------------------------------------------------------------
echo ""
echo "[Stage 4/5] Supervised Fine-Tuning (SFT)..."

# Calculate eval frequency
SFT_EVAL_EVERY=$((SFT_ITERATIONS / 10))
if [ $SFT_EVAL_EVERY -lt 20 ]; then SFT_EVAL_EVERY=20; fi

python -m scripts.chat_sft \
    --device_batch_size=$DEVICE_BATCH_SIZE \
    --target_examples_per_step=8 \
    --num_iterations=$SFT_ITERATIONS \
    --eval_every=$SFT_EVAL_EVERY \
    --eval_steps=10 \
    --eval_metrics_max_problems=32

echo "  SFT complete!"

# -----------------------------------------------------------------------------
# Stage 5: Generate report
# -----------------------------------------------------------------------------
echo ""
echo "[Stage 5/5] Generating report..."
python -m nanochat.report generate

# Copy report to current directory for easy access
if [[ -f "$NANOCHAT_BASE_DIR/report/report.md" ]]; then
    cp "$NANOCHAT_BASE_DIR/report/report.md" ./training_report.md
    echo "  Report saved to: ./training_report.md"
fi

# -----------------------------------------------------------------------------
# Done!
# -----------------------------------------------------------------------------
END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
MINUTES=$((ELAPSED / 60))
SECONDS=$((ELAPSED % 60))

echo ""
echo "=============================================="
echo "   Training Complete!"
echo "=============================================="
echo ""
echo "Total time: ${MINUTES}m ${SECONDS}s"
echo ""
echo "Your model is ready! To chat with it:"
echo ""
echo "  1. Web interface (recommended):"
echo "     python -m scripts.chat_web"
echo "     Then open http://localhost:8000 in your browser"
echo ""
echo "  2. Command line:"
echo "     python -m scripts.chat_cli -p 'Hello, who are you?'"
echo ""
echo "  3. Interactive CLI:"
echo "     python -m scripts.chat_cli"
echo ""
echo "Model checkpoints saved to: $NANOCHAT_BASE_DIR"
echo ""
