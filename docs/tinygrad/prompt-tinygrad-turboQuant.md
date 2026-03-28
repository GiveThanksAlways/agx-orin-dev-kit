# Prompt: Implement TurboQuant-Style KV Cache Quantization in TinyGrad

## Context

I want to implement KV cache quantization for transformer inference in **tinygrad** (Python), inspired by Google's TurboQuant paper (arXiv:2504.19874). The goal is to compress the key-value cache during LLM inference from FP16 down to 3–4 bits per value, with minimal accuracy loss and no retraining.

TurboQuant has two stages:

### Stage 1: PolarQuant (arXiv:2502.02617)
- Take a d-dimensional vector (a row from the K or V cache).
- Apply a random rotation (multiply by a random orthogonal matrix — a Hadamard transform is cheapest).
- Convert from Cartesian to polar coordinates: pair up adjacent elements (x₁,x₂), compute radius r = sqrt(x₁²+x₂²) and angle θ = atan2(x₂,x₁).
- Quantize the angles using a uniform scalar quantizer. Because the random rotation makes the angle distribution nearly uniform on [0, 2π], you don't need per-block scale/zero-point constants — the grid is fixed.
- Recursively pair up the radii and repeat until you have one final radius and a set of quantized angles.
- This eliminates the normalization overhead that plagues standard quantization.

### Stage 2: QJL — Quantized Johnson-Lindenstrauss (arXiv:2406.03482)
- Take the residual error vector (original minus PolarQuant reconstruction).
- Project it with a random Gaussian matrix (or structured random projection for speed).
- Store only the sign bits (+1/−1) of the projected residual — 1 bit each.
- At query time, use a bias-corrected estimator: the final attention dot product is (PolarQuant estimate) + (QJL sign-bit correction term).
- This fixes systematic bias from the first stage with zero memory overhead for scale factors.

## What I Need

Please help me implement this step by step in tinygrad. Here's the structure I'm imagining:

```python
from tinygrad import Tensor, dtypes
import math

class TurboQuantKVCache:
    """
    KV cache that stores keys and values in 3-4 bit quantized form
    using PolarQuant + QJL residual correction.
    """
    def __init__(self, max_seq_len, n_heads, head_dim, n_bits=3, device=None):
        # Store config
        # Pre-generate the random rotation matrix (Hadamard or random orthogonal)
        # Pre-generate the QJL random projection matrix (can use random signs for speed)
        # Allocate quantized storage buffers
        pass

    def _random_rotation_matrix(self, d):
        """Generate a fast random rotation. 
        Prefer: randomized Hadamard transform = D @ H 
        where D = diagonal of random ±1, H = Hadamard matrix.
        This is O(d log d) instead of O(d²)."""
        pass

    def _polar_quantize(self, x: Tensor, n_bits: int) -> tuple:
        """
        PolarQuant encoding:
        1. Rotate x
        2. Pair elements, convert to (r, θ)
        3. Uniformly quantize θ into 2^n_bits levels on [0, 2π]
        4. Recursively pair radii
        Returns: (quantized_angles, final_radius) — enough to reconstruct
        """
        pass

    def _polar_dequantize(self, quantized_angles, final_radius) -> Tensor:
        """Inverse of _polar_quantize: reconstruct approximate vector."""
        pass

    def _qjl_encode(self, residual: Tensor) -> Tensor:
        """
        QJL encoding:
        1. Project: y = R @ residual  (R is random projection matrix)
        2. Store sign(y) as 1-bit tensor
        """
        pass

    def _qjl_correction(self, query: Tensor, sign_bits: Tensor) -> Tensor:
        """
        At attention time, compute the QJL bias correction term
        for the dot product <query, key_residual>.
        """
        pass

    def update(self, keys: Tensor, values: Tensor, start_pos: int):
        """Quantize and store new K/V entries into the cache."""
        pass

    def attention(self, query: Tensor) -> Tensor:
        """
        Compute attention scores using:
          score = PolarQuant_dot(q, k) + QJL_correction(q, residual_bits)
        Then apply softmax and multiply by dequantized values.
        """
        pass
```

## Constraints & Preferences

- **Use only tinygrad ops** — `Tensor`, basic math, no PyTorch/NumPy at runtime (NumPy OK for one-time setup like generating the Hadamard matrix).
- **Start simple**: Get PolarQuant working on a single vector first, verify reconstruction error, then add QJL, then integrate into a KV cache class.
- **Test with real shapes**: Typical LLaMA-style dims are head_dim=128, n_heads=32, seq_len up to 4096.
- **Bit packing**: For storage, pack quantized angles into uint8 or uint16 tensors. tinygrad supports `dtypes.uint8`.
- **Performance is secondary to correctness** for now — I can optimize kernels later.

## Deliverables

1. A working `PolarQuant` encode/decode that I can test standalone:
   ```python
   x = Tensor.randn(128)  # one head_dim vector
   encoded = polar_quantize(x, n_bits=3)
   x_hat = polar_dequantize(encoded)
   error = (x - x_hat).square().mean().item()
   print(f"MSE: {error}")  # should be small
   ```

2. A working `QJL` sign-bit encoder and dot-product corrector.

3. The full `TurboQuantKVCache` class that can drop into a transformer forward pass.

4. A simple test script that:
   - Creates random Q, K, V tensors of realistic shape
   - Compares full-precision attention output vs TurboQuant attention output
   - Prints MSE and max absolute error
   - Prints memory savings (bytes used by quantized vs FP16 cache)

## Key References

- TurboQuant: https://arxiv.org/abs/2504.19874
- PolarQuant: https://arxiv.org/abs/2502.02617  
- QJL: https://arxiv.org/abs/2406.03482
- tinygrad repo: https://github.com/tinygrad/tinygrad
- tinygrad LLaMA example: https://github.com/tinygrad/tinygrad/blob/master/examples/llama.py

Please start with Stage 1 (PolarQuant on a single vector) and verify it works before moving on.