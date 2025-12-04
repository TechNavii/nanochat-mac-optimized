#!/usr/bin/env python3
"""
Convert nanochat PyTorch checkpoint to MLX format.

Usage:
    python convert_to_mlx.py --source sft --output ./mlx_model
    python convert_to_mlx.py --checkpoint ~/.cache/nanochat/chatsft_checkpoints/d6 --output ./mlx_model
"""

import argparse
import json
import os
import shutil
from pathlib import Path

# Check for required dependencies
try:
    import torch
except ImportError:
    print("Error: PyTorch is required for conversion.")
    print("Please run this from the nanochat environment: source nanochat/.venv/bin/activate")
    exit(1)

try:
    import mlx.core as mx
    from mlx.utils import tree_flatten
except ImportError:
    print("Error: MLX is required. Install with: pip install mlx")
    exit(1)

try:
    from safetensors.numpy import save_file as save_safetensors
except ImportError:
    print("Error: safetensors is required. Install with: pip install safetensors")
    exit(1)


def get_nanochat_base_dir() -> Path:
    """Get the nanochat base directory."""
    return Path.home() / ".cache" / "nanochat"


def find_checkpoint(source: str, model_tag: str = None) -> tuple[Path, int]:
    """Find the checkpoint directory and latest step."""
    base_dir = get_nanochat_base_dir()
    
    checkpoint_dirs = {
        "base": "base_checkpoints",
        "mid": "mid_checkpoints", 
        "sft": "chatsft_checkpoints",
        "rl": "chatrl_checkpoints",
    }
    
    if source in checkpoint_dirs:
        checkpoint_dir = base_dir / checkpoint_dirs[source]
    else:
        checkpoint_dir = Path(source)
    
    if not checkpoint_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")
    
    # Find model tag (largest depth)
    if model_tag is None:
        model_tags = [d.name for d in checkpoint_dir.iterdir() if d.is_dir()]
        if not model_tags:
            raise FileNotFoundError(f"No model directories found in {checkpoint_dir}")
        # Sort by depth number
        model_tags.sort(key=lambda x: int(x[1:]) if x.startswith('d') and x[1:].isdigit() else 0, reverse=True)
        model_tag = model_tags[0]
        print(f"Using model tag: {model_tag}")
    
    model_dir = checkpoint_dir / model_tag
    
    # Find latest step
    model_files = list(model_dir.glob("model_*.pt"))
    if not model_files:
        raise FileNotFoundError(f"No model files found in {model_dir}")
    
    steps = [int(f.stem.split('_')[1]) for f in model_files]
    latest_step = max(steps)
    print(f"Using step: {latest_step}")
    
    return model_dir, latest_step


def load_pytorch_checkpoint(checkpoint_dir: Path, step: int) -> tuple[dict, dict]:
    """Load PyTorch checkpoint and metadata."""
    model_path = checkpoint_dir / f"model_{step:06d}.pt"
    meta_path = checkpoint_dir / f"meta_{step:06d}.json"
    
    print(f"Loading PyTorch checkpoint from: {model_path}")
    state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
    
    # Remove _orig_mod prefix if present (from torch.compile)
    state_dict = {k.removeprefix("_orig_mod."): v for k, v in state_dict.items()}
    
    print(f"Loading metadata from: {meta_path}")
    with open(meta_path, 'r') as f:
        meta = json.load(f)
    
    return state_dict, meta


def convert_weights(state_dict: dict) -> dict:
    """Convert PyTorch weights to MLX format with proper key mapping."""
    mlx_weights = {}
    
    # Weight key mapping from nanochat to MLX model structure
    # nanochat: transformer.wte.weight -> MLX: wte.weight
    # nanochat: transformer.h.{i}.attn.c_q.weight -> MLX: layers.{i}.attn.c_q.weight
    # nanochat: lm_head.weight -> MLX: lm_head.weight
    
    for key, value in state_dict.items():
        # Convert to float32 numpy then to MLX
        np_value = value.float().numpy()
        
        # Map keys
        new_key = key
        
        # transformer.wte -> wte
        if key.startswith("transformer.wte"):
            new_key = key.replace("transformer.wte", "wte")
        
        # transformer.h.{i} -> layers.{i}
        elif key.startswith("transformer.h."):
            new_key = key.replace("transformer.h.", "layers.")
        
        # lm_head stays the same
        
        mlx_weights[new_key] = np_value
        
    return mlx_weights


def save_mlx_model(weights: dict, config: dict, output_dir: Path, tokenizer_dir: Path = None):
    """Save MLX model weights and config."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save weights as safetensors (using numpy format)
    weights_path = output_dir / "weights.safetensors"
    print(f"Saving weights to: {weights_path}")
    save_safetensors(weights, str(weights_path))
    
    # Save config
    config_path = output_dir / "config.json"
    print(f"Saving config to: {config_path}")
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    # Copy tokenizer if available
    if tokenizer_dir is None:
        tokenizer_dir = get_nanochat_base_dir() / "tokenizer"
    
    if tokenizer_dir.exists():
        tokenizer_src = tokenizer_dir / "tokenizer.json"
        if tokenizer_src.exists():
            tokenizer_dst = output_dir / "tokenizer.json"
            print(f"Copying tokenizer to: {tokenizer_dst}")
            shutil.copy(tokenizer_src, tokenizer_dst)
    else:
        print(f"Warning: Tokenizer not found at {tokenizer_dir}")


def main():
    parser = argparse.ArgumentParser(description="Convert nanochat checkpoint to MLX format")
    parser.add_argument(
        "--source",
        type=str,
        default="sft",
        help="Source checkpoint: 'base', 'mid', 'sft', 'rl', or path to checkpoint dir"
    )
    parser.add_argument(
        "--model-tag",
        type=str,
        default=None,
        help="Model tag (e.g., 'd6'). Auto-detected if not specified."
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./mlx_model",
        help="Output directory for MLX model"
    )
    args = parser.parse_args()
    
    # Find checkpoint
    checkpoint_dir, step = find_checkpoint(args.source, args.model_tag)
    
    # Load PyTorch checkpoint
    state_dict, meta = load_pytorch_checkpoint(checkpoint_dir, step)
    
    # Extract model config
    model_config = meta.get("model_config", {})
    config = {
        "vocab_size": model_config.get("vocab_size", 65536),
        "n_layer": model_config.get("n_layer", 6),
        "n_head": model_config.get("n_head", 6),
        "n_kv_head": model_config.get("n_kv_head", 6),
        "n_embd": model_config.get("n_embd", 384),
        "sequence_len": model_config.get("sequence_len", 1024),
        "rope_theta": 10000.0,
        "softcap": 15.0,
    }
    
    print(f"\nModel config:")
    for k, v in config.items():
        print(f"  {k}: {v}")
    
    # Count parameters
    total_params = sum(v.numel() for v in state_dict.values())
    print(f"\nTotal parameters: {total_params:,} ({total_params/1e6:.1f}M)")
    
    # Convert weights
    print("\nConverting weights...")
    mlx_weights = convert_weights(state_dict)
    
    # Save MLX model
    output_dir = Path(args.output)
    save_mlx_model(mlx_weights, config, output_dir)
    
    print(f"\n✓ Conversion complete!")
    print(f"  Output: {output_dir}")
    print(f"\nTo use the model:")
    print(f"  python chat_mlx.py --model {output_dir}")


if __name__ == "__main__":
    main()
