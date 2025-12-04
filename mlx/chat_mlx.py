#!/usr/bin/env python3
"""
Chat with nanochat model using MLX on Apple Silicon.

Usage:
    python chat_mlx.py --model ./mlx_model --prompt "Hello!"
    python chat_mlx.py --model ./mlx_model --interactive
"""

import argparse
import json
import time
from pathlib import Path
from typing import Optional

try:
    import mlx.core as mx
except ImportError:
    print("Error: MLX is required. Install with: pip install mlx")
    exit(1)

from nanochat_mlx import Nanochat, NanochatConfig


class Tokenizer:
    """Tokenizer wrapper supporting both nanochat pickle and HuggingFace JSON formats."""
    
    def __init__(self, tokenizer_path: str):
        self.tokenizer = None
        self.enc = None  # tiktoken encoding
        
        if tokenizer_path.endswith('.pkl'):
            # Load nanochat's pickle-based tokenizer (tiktoken)
            try:
                import pickle
                import tiktoken
            except ImportError:
                print("Error: tiktoken is required for nanochat tokenizer.")
                print("Install with: pip install tiktoken")
                exit(1)
            
            with open(tokenizer_path, 'rb') as f:
                self.enc = pickle.load(f)
            
            # Get special token IDs from tiktoken
            self.bos_id = self.enc.encode_single_token("<|bos|>")
            self.user_start_id = self.enc.encode_single_token("<|user_start|>")
            self.user_end_id = self.enc.encode_single_token("<|user_end|>")
            self.assistant_start_id = self.enc.encode_single_token("<|assistant_start|>")
            self.assistant_end_id = self.enc.encode_single_token("<|assistant_end|>")
        else:
            # Load HuggingFace tokenizer.json format
            try:
                from tokenizers import Tokenizer as HFTokenizer
            except ImportError:
                print("Error: tokenizers is required. Install with: pip install tokenizers")
                exit(1)
            
            self.tokenizer = HFTokenizer.from_file(tokenizer_path)
            
            # Get special token IDs
            vocab = self.tokenizer.get_vocab()
            self.bos_id = vocab.get("<|bos|>", 0)
            self.user_start_id = vocab.get("<|user_start|>", 1)
            self.user_end_id = vocab.get("<|user_end|>", 2)
            self.assistant_start_id = vocab.get("<|assistant_start|>", 3)
            self.assistant_end_id = vocab.get("<|assistant_end|>", 4)
    
    def encode(self, text: str) -> list[int]:
        """Encode text to token IDs."""
        if self.enc is not None:
            return self.enc.encode_ordinary(text)
        return self.tokenizer.encode(text).ids
    
    def decode(self, ids: list[int]) -> str:
        """Decode token IDs to text."""
        if self.enc is not None:
            return self.enc.decode(ids)
        return self.tokenizer.decode(ids)
    
    def format_chat(self, user_message: str) -> list[int]:
        """Format a user message for chat inference."""
        tokens = [self.bos_id, self.user_start_id]
        tokens.extend(self.encode(user_message))
        tokens.extend([self.user_end_id, self.assistant_start_id])
        return tokens


def load_model(model_dir: str) -> tuple[Nanochat, Tokenizer, NanochatConfig]:
    """Load model, tokenizer, and config from directory."""
    model_path = Path(model_dir)
    
    # Load config
    config_path = model_path / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    
    with open(config_path) as f:
        config_dict = json.load(f)
    
    config = NanochatConfig(**config_dict)
    print(f"Model config: {config.n_layer} layers, {config.n_embd} dim, {config.n_head} heads")
    
    # Load tokenizer - try multiple locations
    tokenizer_path = None
    
    # 1. Check for tokenizer.pkl in model directory
    if (model_path / "tokenizer.pkl").exists():
        tokenizer_path = model_path / "tokenizer.pkl"
    # 2. Check for tokenizer.json in model directory
    elif (model_path / "tokenizer.json").exists():
        tokenizer_path = model_path / "tokenizer.json"
    # 3. Check nanochat's default tokenizer location
    else:
        nanochat_tokenizer = Path.home() / ".cache" / "nanochat" / "tokenizer" / "tokenizer.pkl"
        if nanochat_tokenizer.exists():
            tokenizer_path = nanochat_tokenizer
            print(f"Using nanochat tokenizer: {tokenizer_path}")
    
    if tokenizer_path is None:
        raise FileNotFoundError(
            f"Tokenizer not found. Expected at:\n"
            f"  {model_path / 'tokenizer.pkl'}\n"
            f"  {model_path / 'tokenizer.json'}\n"
            f"  ~/.cache/nanochat/tokenizer/tokenizer.pkl"
        )
    
    tokenizer = Tokenizer(str(tokenizer_path))
    print(f"Tokenizer loaded: vocab size {config.vocab_size}")
    
    # Load model
    weights_path = model_path / "weights.safetensors"
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")
    
    print(f"Loading model weights...")
    model = Nanochat(config)
    weights = mx.load(str(weights_path))
    model.load_weights(list(weights.items()))
    mx.eval(model.parameters())
    
    # Calculate model size
    from mlx.utils import tree_flatten
    total_params = sum(p.size for _, p in tree_flatten(model.parameters()))
    print(f"Model loaded: {total_params:,} parameters ({total_params/1e6:.1f}M)")
    
    return model, tokenizer, config


def generate_response(
    model: Nanochat,
    tokenizer: Tokenizer,
    prompt: str,
    max_tokens: int = 256,
    temperature: float = 0.7,
    top_k: Optional[int] = 50,
    stream: bool = True,
) -> str:
    """Generate a response to a prompt."""
    # Format as chat
    tokens = tokenizer.format_chat(prompt)
    
    if stream:
        print("Assistant: ", end="", flush=True)
    
    start_time = time.time()
    generated_tokens = []
    
    for token in model.generate(tokens, max_tokens, temperature, top_k):
        generated_tokens.append(token)
        
        # Check for end token
        if token == tokenizer.assistant_end_id:
            break
        
        # Decode and print incrementally
        if stream:
            text = tokenizer.decode(generated_tokens)
            # Print only new characters
            print(tokenizer.decode([token]), end="", flush=True)
    
    elapsed = time.time() - start_time
    
    if stream:
        print()  # Newline after response
    
    response = tokenizer.decode(generated_tokens)
    
    # Remove end token from response if present
    if response.endswith("<|assistant_end|>"):
        response = response[:-len("<|assistant_end|>")]
    
    tokens_per_sec = len(generated_tokens) / elapsed if elapsed > 0 else 0
    print(f"[{len(generated_tokens)} tokens in {elapsed:.2f}s = {tokens_per_sec:.1f} tok/s]")
    
    return response


def interactive_chat(
    model: Nanochat,
    tokenizer: Tokenizer,
    max_tokens: int = 256,
    temperature: float = 0.7,
    top_k: Optional[int] = 50,
):
    """Interactive chat loop."""
    print("\n" + "="*50)
    print("nanochat MLX Interactive Chat")
    print("="*50)
    print("Type 'quit' or 'exit' to end the conversation.")
    print("Type 'clear' to clear conversation history.")
    print()
    
    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break
        
        if not user_input:
            continue
        
        if user_input.lower() in ['quit', 'exit']:
            print("Goodbye!")
            break
        
        if user_input.lower() == 'clear':
            print("[Conversation cleared]")
            continue
        
        generate_response(
            model, tokenizer, user_input,
            max_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            stream=True,
        )
        print()


def main():
    parser = argparse.ArgumentParser(description="Chat with nanochat using MLX")
    parser.add_argument(
        "--model",
        type=str,
        default="./mlx_model",
        help="Path to MLX model directory"
    )
    parser.add_argument(
        "--prompt", "-p",
        type=str,
        default=None,
        help="Single prompt to generate response for"
    )
    parser.add_argument(
        "--interactive", "-i",
        action="store_true",
        help="Start interactive chat session"
    )
    parser.add_argument(
        "--max-tokens", "-m",
        type=int,
        default=256,
        help="Maximum tokens to generate"
    )
    parser.add_argument(
        "--temperature", "-t",
        type=float,
        default=0.7,
        help="Sampling temperature (0 = greedy)"
    )
    parser.add_argument(
        "--top-k", "-k",
        type=int,
        default=50,
        help="Top-k sampling (None = disabled)"
    )
    args = parser.parse_args()
    
    # Load model
    model, tokenizer, config = load_model(args.model)
    
    if args.interactive:
        interactive_chat(
            model, tokenizer,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
    elif args.prompt:
        generate_response(
            model, tokenizer, args.prompt,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            stream=True,
        )
    else:
        # Default: interactive mode
        interactive_chat(
            model, tokenizer,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )


if __name__ == "__main__":
    main()
