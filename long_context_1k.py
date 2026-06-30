# ~1000 token input document for Gemma 4 E2B long context test
# Using the technical document but trimmed to ~1000 tokens

LONG_1K_PROMPT = """TECHNICAL DOCUMENT: KV Cache Compression in Large Language Models

The transformer architecture relies on self-attention to model relationships between tokens.
During autoregressive generation, each new token must attend to all previous tokens.
Without optimization, this requires recomputing key and value tensors at every step.

The KV cache solves this by storing computed key and value tensors from previous steps:
  Cache at step t: { K_1, K_2, ..., K_t, V_1, V_2, ..., V_t }

Memory consumption grows linearly with sequence length:
  Size = 2 x num_layers x num_heads x head_dim x seq_len x bytes_per_element

For Gemma 4 E2B with 35 layers at 16384 context length:
  Size = 2 x 35 x 8 x 256 x 16384 x 2 = approximately 1.5 GB

This memory pressure becomes the primary bottleneck at long contexts.
Quantization reduces memory by representing values with fewer bits.
Standard 16-bit floats use 16 bits per value.
3-bit quantization uses only 3 bits per key vector element.
2-bit quantization uses only 2 bits per value vector element.

The challenge is that KV vectors contain outliers after RoPE encoding.
Naive quantization maps the full range including outliers, wasting precision.
The Randomized Hadamard Transform (RHT) solves this by spreading energy uniformly:
  RHT(x) = H_n * D * x
where H_n is the Walsh-Hadamard matrix and D is a random diagonal sign matrix.

After RHT, the distribution becomes approximately Gaussian with no outliers.
Uniform quantization then achieves near-optimal precision across all dimensions.
The inverse transform recovers an approximation of the original vector.

TurboQuant applies this pipeline at inference time with no retraining required:
  STORE:    k_compressed = Quantize_3bit(RHT(k))
  RETRIEVE: k_approx = RHT_inverse(Dequantize(k_compressed))

Lloyd-Max quantization further optimizes value vectors by using non-uniform bins
that minimize mean squared error for Gaussian-distributed inputs.
For 2-bit quantization with 4 levels, optimal boundaries are at +/- 0.98 sigma.

Benchmarks on LLaMA-3-8B show:
  - LongBench: 41.2 baseline vs 40.8 TurboQuant (negligible -0.4 point drop)
  - Throughput at 100K context: 3.2x speedup
  - Throughput at 1M context: 8.1x speedup
  - Memory reduction: approximately 6.4x compression of KV cache

The L40 GPU used in this experiment has 864 GB/s memory bandwidth.
At 16384 context, KV cache loading dominates over weight loading.
Compression directly reduces this bandwidth requirement proportionally.

QUESTION: Based on the above document, explain in detail:
1) Why does TurboQuant show larger speedups at longer context lengths?
2) What is the role of the Randomized Hadamard Transform specifically?
3) How does Lloyd-Max quantization differ from uniform quantization for value vectors?
Please answer each question thoroughly with reference to the numbers in the document."""

if __name__ == "__main__":
    approx_tokens = len(LONG_1K_PROMPT) // 4
    print(f"Prompt length: ~{approx_tokens:,} tokens ({len(LONG_1K_PROMPT):,} chars)")
    print("First 100 chars:", LONG_1K_PROMPT[:100])
