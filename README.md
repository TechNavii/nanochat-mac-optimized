# nanochat-mac-optimized

**Apple Silicon optimizations for [karpathy/nanochat](https://github.com/karpathy/nanochat)**

Train your own ChatGPT-like model locally on Mac Studio (M1/M2/M3 Ultra) with Metal GPU acceleration.

## What is this?

This repository contains optimizations and scripts to run [nanochat](https://github.com/karpathy/nanochat) efficiently on Apple Silicon Macs. It does **not** include the original nanochat code - you'll clone that separately.

### Key Optimizations

1. **MPS Autocast Enabled** - The original nanochat disables mixed precision on MPS, but we enable it for significant performance gains
2. **Proper MPS Functions** - Uses `torch.mps.synchronize()` and `torch.mps.current_allocated_memory()` for accurate metrics
3. **Optimized Training Scripts** - Pre-configured for different quality levels based on M3 Ultra benchmarks (~650 iter/min)

## Requirements

- **macOS** 12.3+ (Monterey or later)
- **Apple Silicon** Mac (M1/M2/M3, ideally Ultra variant)
- **Python** 3.10+
- **Memory**: 32GB+ recommended (64GB+ for extended/extreme modes)
- **Disk**: ~20GB free space

## Quick Start

### 1. Clone this repository

```bash
git clone https://github.com/YOUR_USERNAME/nanochat-mac-optimized.git
cd nanochat-mac-optimized
```

### 2. Run setup (clones nanochat and applies optimizations)

```bash
chmod +x setup.sh
./setup.sh
```

This will:
- Clone the official nanochat repository
- Apply MPS optimizations to training scripts
- Set up Python virtual environment
- Install Rust and build the tokenizer

### 3. Train your model

```bash
cd nanochat
source .venv/bin/activate

# Choose a training mode based on your time/quality needs:
./run_mac_studio.sh              # Standard: ~1.5-2 hours, functional model
./run_mac_studio.sh --extended   # Extended: ~4-6 hours, better quality
./run_mac_studio.sh --extreme    # Extreme: ~10-14 hours, high quality (overnight)
./run_mac_studio.sh --quick      # Quick: ~20 min, basic testing only
```

### 4. Chat with your model

```bash
# Web interface (recommended)
python -m scripts.chat_web
# Open http://localhost:8000 in your browser

# Or command line
python -m scripts.chat_cli -p "Hello, who are you?"
```

## Training Modes

| Mode | Time (M3 Ultra) | Model | Tokens | Quality |
|------|-----------------|-------|--------|---------|
| `--quick` | ~30 min | d4 (17M) | 32M | Basic |
| (default) | ~2 hrs | d6 (61M) | 160M | Functional |
| `--extended` | ~12-18 hrs | d8 (92M) | 420M | Better |
| `--extreme` | ~60 hrs | d10 (110M) | 840M | High |

**Default Mode (d6, ~62M params)**

|Chip             │ GPU TFLOPS │ Est. Total Time|
|-----------------|------------|----------------|
|**M3 Ultra**     │ ~27        │ **~1.0-1.5h**|
|M4 Max (40-core) │ 18.4       │ ~1.5-2.2h|
|M3 Max (40-core) │ 16.4       │ ~1.7-2.5h|
|M4 Pro           │ 9.2        │ ~3-4.5h|
|M3 Pro           │ 7.4        │ ~3.5-5h|
|M4/M3 (base)     │ ~4.3       │ ~6-9h|

**Extended Mode (d8, ~91M params)**

|Chip             │ GPU TFLOPS │ Est. Total Time|
|-----------------|------------|----------------|
|**M3 Ultra**     │ ~27        │ **~4-5h**|
|M4 Max (40-core) │ 18.4       │ ~6-7.5h|
|M3 Max (40-core) │ 16.4       │ ~7-8h|
|M4 Pro           │ 9.2        │ ~12-15h|
|M3 Pro           │ 7.4        │ ~15-18h|
|M4/M3 (base)     │ ~4.3       │ ~24-30h|

**Extreme Mode (d12, ~186M params)** - Your Run

|Chip             │ GPU TFLOPS │ Est. Total Time|  
|-----------------|------------|------------------|
|**M3 Ultra**     │ ~27        │ **65h** (actual)|
|M4 Max (40-core) │ 18.4       │ ~96h (~4 days)|
|M3 Max (40-core) │ 16.4       │ ~108h (~4.5 days)|
|M4 Pro           │ 9.2        │ ~192h (~8 days)|
|M3 Pro           │ 7.4        │ ~238h (~10 days)|
|M4/M3 (base)     │ ~4.3       │ ~400h+ (~17 days)|


## Training Time by Chip

**Standard Mode (d6, ~61M params)**

| Chip             | GPU TFLOPS | Est. Total Time |
|------------------|------------|-----------------|
| **M3 Ultra**     | ~27        | **~1.0-1.5h**   |
| M4 Max (40-core) | 18.4       | ~1.5-2.2h       |
| M3 Max (40-core) | 16.4       | ~1.7-2.5h       |
| M4 Pro           | 9.2        | ~3-4.5h         |
| M3 Pro           | 7.4        | ~3.5-5h         |
| M4/M3 (base)     | ~4.3       | ~6-9h           |

**Extended Mode (d8, ~91M params)**

| Chip             | GPU TFLOPS | Est. Total Time |
|------------------|------------|-----------------|
| **M3 Ultra**     | ~27        | **~4-5h**       |
| M4 Max (40-core) | 18.4       | ~6-7.5h         |
| M3 Max (40-core) | 16.4       | ~7-8h           |
| M4 Pro           | 9.2        | ~12-15h         |
| M3 Pro           | 7.4        | ~15-18h         |
| M4/M3 (base)     | ~4.3       | ~24-30h         |

**Extreme Mode (d12, ~186M params)**

| Chip             | GPU TFLOPS | Est. Total Time    |
|------------------|------------|--------------------|
| **M3 Ultra**     | ~27        | **65h** (actual)   |
| M4 Max (40-core) | 18.4       | ~96h (~4 days)     |
| M3 Max (40-core) | 16.4       | ~108h (~4.5 days)  |
| M4 Pro           | 9.2        | ~192h (~8 days)    |
| M3 Pro           | 7.4        | ~238h (~10 days)   |
| M4/M3 (base)     | ~4.3       | ~400h+ (~17 days)  |

## Benchmark Results (M3 Ultra, 512GB RAM)

```
Training speed: ~650 iterations/minute
Peak memory: ~670 MiB (d6 model)

Standard mode (d6, 2 hours):
- Tokens:Params ratio: 2.6
- Final validation loss: 2.75
- Can hold basic conversations
```

## Repository Structure

```
nanochat-mac-optimized/
├── README.md                 # This file
├── setup.sh                  # Main setup script
├── run_mac_studio.sh         # Training pipeline script
├── patches/
│   └── scripts/
│       ├── base_train.py     # MPS-optimized base training
│       ├── mid_train.py      # MPS-optimized midtraining
│       └── chat_sft.py       # MPS-optimized SFT
└── docs/
    └── analysis.md           # Detailed technical analysis
```

## How It Works

The `setup.sh` script:
1. Clones the official [karpathy/nanochat](https://github.com/karpathy/nanochat) repository
2. Copies our MPS-optimized training scripts over the originals
3. Adds our `run_mac_studio.sh` training pipeline
4. Runs the standard nanochat setup (venv, Rust, tokenizer)

This approach keeps our repo small and ensures you always get the latest nanochat updates.

## Customization

### Custom training parameters

```bash
./run_mac_studio.sh --depth 8 --base-iterations 50000
```

### Available options

| Option | Default | Description |
|--------|---------|-------------|
| `--depth N` | 6 | Model layers (4=tiny, 6=small, 8=medium, 10=large) |
| `--base-iterations N` | 25000 | Base training iterations |
| `--batch-size N` | 4 | Device batch size (reduce if OOM) |

## Troubleshooting

### Out of Memory (OOM)

```bash
# Reduce batch size
./run_mac_studio.sh --batch-size 2
```

### MPS not available

```bash
# Check PyTorch installation
python -c "import torch; print(torch.backends.mps.is_available())"

# Should print: True
```

### Slow training

Ensure you're using MPS, not CPU:
```bash
# The script auto-detects, but you can verify in the output
# Look for "Autodetected device type: mps"
```

## Technical Details

### MPS Optimization

The key change is enabling `torch.amp.autocast` for MPS:

```python
# Original (disabled on MPS):
autocast_ctx = ... if device_type == "cuda" else nullcontext()

# Optimized (enabled on MPS):
elif device_type == "mps":
    autocast_ctx = torch.amp.autocast(device_type="mps", dtype=torch.bfloat16)
    synchronize = torch.mps.synchronize
    get_max_memory = torch.mps.current_allocated_memory
```

## Credits

- **[Andrej Karpathy](https://github.com/karpathy)** - Original nanochat project
- **nanochat contributors** - MPS support foundation (PR #88)

## License

This project is MIT licensed (same as nanochat).

The original nanochat code is maintained by Andrej Karpathy under MIT license.
