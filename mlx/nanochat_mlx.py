"""
nanochat model implementation in MLX for Apple Silicon inference.

This mirrors the nanochat GPT architecture:
- Rotary embeddings (RoPE)
- QK norm after RoPE
- ReLU² activation in MLP
- Functional RMSNorm (no learnable params)
- No bias in linear layers
- Group-Query Attention (GQA) support
- Logits softcap
"""

import math
from dataclasses import dataclass
from typing import Optional, Tuple, List

import mlx.core as mx
import mlx.nn as nn


@dataclass
class NanochatConfig:
    """Configuration for nanochat model."""
    vocab_size: int = 65536
    n_layer: int = 6
    n_head: int = 6
    n_kv_head: int = 6
    n_embd: int = 384
    sequence_len: int = 1024
    rope_theta: float = 10000.0
    softcap: float = 15.0

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head


def rms_norm(x: mx.array) -> mx.array:
    """Functional RMSNorm without learnable parameters (matches nanochat)."""
    return mx.fast.rms_norm(x, weight=None, eps=1e-5)


class RoPE(nn.Module):
    """Rotary Position Embedding matching nanochat's implementation."""
    
    def __init__(self, head_dim: int, max_seq_len: int = 10240, base: float = 10000.0):
        super().__init__()
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.base = base
        # Precompute frequencies
        self._freqs = None
    
    def _compute_freqs(self, seq_len: int) -> Tuple[mx.array, mx.array]:
        """Compute cos/sin frequencies for rotary embeddings."""
        d = self.head_dim // 2
        inv_freq = 1.0 / (self.base ** (mx.arange(0, d, dtype=mx.float32) / d))
        t = mx.arange(seq_len, dtype=mx.float32)
        freqs = mx.outer(t, inv_freq)
        cos = mx.cos(freqs)
        sin = mx.sin(freqs)
        # Add batch and head dims: (1, seq_len, 1, head_dim/2)
        cos = cos[None, :, None, :]
        sin = sin[None, :, None, :]
        return cos, sin
    
    def __call__(self, x: mx.array, offset: int = 0) -> mx.array:
        """Apply rotary embeddings to input tensor.
        
        Args:
            x: Input tensor of shape (B, T, n_heads, head_dim)
            offset: Position offset for KV cache
        """
        seq_len = x.shape[1] + offset
        cos, sin = self._compute_freqs(seq_len)
        cos = cos[:, offset:offset+x.shape[1], :, :]
        sin = sin[:, offset:offset+x.shape[1], :, :]
        
        # Split into two halves
        d = x.shape[-1] // 2
        x1, x2 = x[..., :d], x[..., d:]
        
        # Apply rotation
        y1 = x1 * cos + x2 * sin
        y2 = x1 * (-sin) + x2 * cos
        
        return mx.concatenate([y1, y2], axis=-1)


class Attention(nn.Module):
    """Multi-head attention with GQA support, matching nanochat."""
    
    def __init__(self, config: NanochatConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.head_dim = config.head_dim
        self.n_embd = config.n_embd
        self.scale = self.head_dim ** -0.5
        
        # Projections (no bias)
        self.c_q = nn.Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = nn.Linear(self.n_embd, self.n_embd, bias=False)
        
        # RoPE
        self.rope = RoPE(self.head_dim, base=config.rope_theta)
    
    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Tuple[mx.array, mx.array]] = None,
    ) -> Tuple[mx.array, Tuple[mx.array, mx.array]]:
        B, T, _ = x.shape
        
        # Project to Q, K, V
        q = self.c_q(x).reshape(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).reshape(B, T, self.n_kv_head, self.head_dim)
        v = self.c_v(x).reshape(B, T, self.n_kv_head, self.head_dim)
        
        # Apply RoPE
        # cache shape is (B, n_kv_heads, seq_len, head_dim), so seq_len is at index 2
        offset = cache[0].shape[2] if cache is not None else 0
        q = self.rope(q, offset=offset)
        k = self.rope(k, offset=offset)
        
        # QK norm (key difference from standard transformers!)
        q = rms_norm(q)
        k = rms_norm(k)
        
        # Transpose: (B, T, H, D) -> (B, H, T, D)
        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)
        
        # Handle KV cache
        if cache is not None:
            k_cache, v_cache = cache
            k = mx.concatenate([k_cache, k], axis=2)
            v = mx.concatenate([v_cache, v], axis=2)
        
        # GQA: repeat KV heads if needed
        if self.n_kv_head < self.n_head:
            repeats = self.n_head // self.n_kv_head
            k = mx.repeat(k, repeats, axis=1)
            v = mx.repeat(v, repeats, axis=1)
        
        # Scaled dot-product attention
        scores = (q @ k.transpose(0, 1, 3, 2)) * self.scale
        
        if mask is not None:
            scores = scores + mask
        
        weights = mx.softmax(scores, axis=-1)
        output = weights @ v
        
        # Reshape and project
        output = output.transpose(0, 2, 1, 3).reshape(B, T, -1)
        output = self.c_proj(output)
        
        # Return new KV cache (before GQA expansion)
        new_k = k[:, :self.n_kv_head, :, :] if self.n_kv_head < self.n_head else k
        new_v = v[:, :self.n_kv_head, :, :] if self.n_kv_head < self.n_head else v
        
        return output, (new_k, new_v)


class MLP(nn.Module):
    """MLP with ReLU² activation (matches nanochat)."""
    
    def __init__(self, config: NanochatConfig):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)
    
    def __call__(self, x: mx.array) -> mx.array:
        x = self.c_fc(x)
        x = mx.maximum(x, 0) ** 2  # ReLU²
        x = self.c_proj(x)
        return x


class Block(nn.Module):
    """Transformer block matching nanochat architecture."""
    
    def __init__(self, config: NanochatConfig, layer_idx: int):
        super().__init__()
        self.attn = Attention(config, layer_idx)
        self.mlp = MLP(config)
    
    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Tuple[mx.array, mx.array]] = None,
    ) -> Tuple[mx.array, Tuple[mx.array, mx.array]]:
        # Pre-norm architecture
        attn_out, new_cache = self.attn(rms_norm(x), mask, cache)
        x = x + attn_out
        x = x + self.mlp(rms_norm(x))
        return x, new_cache


class Nanochat(nn.Module):
    """nanochat GPT model in MLX."""
    
    def __init__(self, config: NanochatConfig):
        super().__init__()
        self.config = config
        
        # Token embedding
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        
        # Transformer blocks
        self.layers = [Block(config, i) for i in range(config.n_layer)]
        
        # Output projection
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
    
    def __call__(
        self,
        x: mx.array,
        cache: Optional[List[Tuple[mx.array, mx.array]]] = None,
    ) -> Tuple[mx.array, List[Tuple[mx.array, mx.array]]]:
        B, T = x.shape
        
        # Create causal mask
        if cache is not None and cache[0] is not None:
            # During generation with cache, no mask needed for single token
            mask = None
        else:
            # Full causal mask for prompt processing
            mask = nn.MultiHeadAttention.create_additive_causal_mask(T)
            mask = mask.astype(mx.float32)
        
        # Token embeddings + norm
        x = self.wte(x)
        x = rms_norm(x)
        
        # Process through transformer blocks
        new_cache = []
        for i, layer in enumerate(self.layers):
            layer_cache = cache[i] if cache is not None else None
            x, new_layer_cache = layer(x, mask, layer_cache)
            new_cache.append(new_layer_cache)
        
        # Final norm
        x = rms_norm(x)
        
        # Logits with softcap
        logits = self.lm_head(x)
        logits = self.config.softcap * mx.tanh(logits / self.config.softcap)
        
        return logits, new_cache
    
    def generate(
        self,
        tokens: List[int],
        max_tokens: int = 100,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
    ):
        """Generate tokens autoregressively."""
        x = mx.array([tokens])
        cache = None
        
        for _ in range(max_tokens):
            logits, cache = self(x, cache)
            logits = logits[:, -1, :]  # Last token logits (B, vocab_size)
            
            # Apply temperature
            if temperature > 0:
                logits = logits / temperature
            
            # Apply top-k sampling (simplified)
            if top_k is not None and top_k > 0 and top_k < logits.shape[-1]:
                # Sort and get the k-th largest value as threshold
                sorted_logits = mx.sort(logits, axis=-1)
                threshold = sorted_logits[:, -top_k]
                # Mask values below threshold
                logits = mx.where(logits < threshold[:, None], float('-inf'), logits)
            
            # Sample or argmax
            if temperature > 0:
                # mx.random.categorical expects logits, not probabilities
                next_token = mx.random.categorical(logits)
            else:
                next_token = mx.argmax(logits, axis=-1)
            
            next_token = next_token.reshape(1, 1)
            x = next_token
            mx.eval(next_token)  # Force evaluation for streaming
            
            yield next_token.item()


def load_model(weights_path: str, config: NanochatConfig) -> Nanochat:
    """Load model weights from safetensors file."""
    model = Nanochat(config)
    weights = mx.load(weights_path)
    model.load_weights(list(weights.items()))
    return model
