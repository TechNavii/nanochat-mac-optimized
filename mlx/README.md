# nanochat MLX Conversion

Convert and run nanochat models with Apple's MLX framework for native Apple Silicon inference.

## Overview

This directory contains tools to:
1. Convert nanochat PyTorch checkpoints to MLX format
2. Run inference with the converted model using MLX

## Requirements

```bash
pip install mlx safetensors tokenizers
```

## Usage

### 1. Convert Model

After training a model with nanochat, convert it to MLX format:

```bash
# From the nanochat-mac-optimized directory
cd mlx

# Convert the SFT checkpoint (default)
python convert_to_mlx.py --source sft --output ./mlx_model

# Or convert a specific checkpoint
python convert_to_mlx.py --source mid --output ./mlx_model_mid

# Or specify a custom checkpoint path
python convert_to_mlx.py --source ~/.cache/nanochat/chatsft_checkpoints/d6 --output ./mlx_model
```

This creates:
```
mlx_model/
├── weights.safetensors   # Model weights
├── config.json           # Model configuration
└── tokenizer.json        # Tokenizer (copied from nanochat)
```

### 2. Chat with Model

```bash
# Single prompt
python chat_mlx.py --model ./mlx_model --prompt "Hello, who are you?"

# Interactive mode
python chat_mlx.py --model ./mlx_model --interactive

# With custom parameters
python chat_mlx.py --model ./mlx_model -i --temperature 0.8 --top-k 40 --max-tokens 512
```

## Options

### convert_to_mlx.py

| Option | Default | Description |
|--------|---------|-------------|
| `--source` | `sft` | Source: `base`, `mid`, `sft`, `rl`, or checkpoint path |
| `--model-tag` | auto | Model tag (e.g., `d6`). Auto-detected if not specified |
| `--output` | `./mlx_model` | Output directory |

### chat_mlx.py

| Option | Default | Description |
|--------|---------|-------------|
| `--model` | `./mlx_model` | Path to MLX model directory |
| `--prompt`, `-p` | None | Single prompt |
| `--interactive`, `-i` | False | Interactive chat mode |
| `--max-tokens`, `-m` | 256 | Maximum tokens to generate |
| `--temperature`, `-t` | 0.7 | Sampling temperature (0 = greedy) |
| `--top-k`, `-k` | 50 | Top-k sampling |

## Architecture Notes

The MLX model mirrors nanochat's exact architecture:

- **RoPE**: Rotary Position Embedding
- **QK Norm**: Normalizes Q and K after RoPE (unique to nanochat)
- **ReLU²**: Squared ReLU activation in MLP
- **Functional RMSNorm**: No learnable parameters
- **GQA**: Group-Query Attention support
- **Logits Softcap**: Softcap of 15.0

## Troubleshooting

### "Config not found" error

Make sure you've trained a model first:
```bash
cd ../nanochat
./run_mac_studio.sh
```

### "Tokenizer not found" error

The tokenizer should be at `~/.cache/nanochat/tokenizer/tokenizer.json`. 
If missing, run training first to create it.

### Import errors

Install required packages:
```bash
pip install mlx safetensors tokenizers
```

## Performance

MLX is optimized for Apple Silicon and provides:
- Native Metal GPU acceleration
- Unified memory architecture
- Lazy evaluation for efficiency

Typical inference speed on M3 Ultra: ~50-100 tokens/second (varies by model size).
