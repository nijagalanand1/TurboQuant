# Carefully sized input prompts for clean benchmarking
# Target: ~500 tokens input and ~1000 tokens input

PROMPT_500 = """TECHNICAL DOCUMENT: KV Cache Compression in Large Language Models

The transformer architecture relies on self-attention to model relationships
between tokens in a sequence. During autoregressive generation, each new token
must attend to all previous tokens. Without optimization, this requires
recomputing key and value tensors at every generation step, making inference
prohibitively slow for long sequences.

The KV cache solves this by storing computed key and value tensors:
  Cache at step t: { K_1, K_2, ..., K_t, V_1, V_2, ..., V_t }

At each new step, only the new token needs computation. Previous entries are
read directly from cache. This reduces per-step cost from O(n^2) to O(n).

Memory consumption grows linearly with sequence length:
  Size = 2 x layers x heads x head_dim x seq_len x bytes_per_element

For a 14B parameter model at 16384 context:
  Size = 2 x 40 x 8 x 128 x 16384 x 2 = approximately 2.7 GB

This memory pressure becomes the primary bottleneck at long contexts,
often exceeding the memory used by model weights themselves.

Quantization reduces memory by mapping float values to fewer bits.
Standard bfloat16 uses 16 bits. TurboQuant uses 3-bit keys and 2-bit values,
achieving approximately 6x compression with near-zero quality loss.

The core challenge is outliers. Key vectors after RoPE encoding contain
dimensions with values 10-100x larger than typical values. Naive quantization
wastes most of its precision range on these outliers.

The Randomized Hadamard Transform solves this:
  RHT(x) = H_n * D * x
where H_n is the Walsh-Hadamard matrix and D is a random diagonal sign matrix.
This spreads energy uniformly, eliminating outliers before quantization.

QUESTION: Explain why KV cache memory grows with context length and how
TurboQuant's Randomized Hadamard Transform enables aggressive compression."""

PROMPT_1000 = """TECHNICAL REPORT: Large Language Model Inference Optimization
Comprehensive Analysis of KV Cache Memory Management and Compression

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SECTION 1: TRANSFORMER ATTENTION AND THE KV CACHE PROBLEM
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

The transformer architecture computes attention as:
  Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V

During autoregressive generation, the model produces one token at a time.
At each step t, the model must attend to all previous tokens 1 through t.
Without optimization, this requires recomputing K and V for every previous
token at every generation step, an O(n^2) operation.

The KV cache stores computed key and value tensors from all previous steps:
  Cache at step t: { K_1, K_2, ..., K_t, V_1, V_2, ..., V_t }

At step t+1, only the new token's Q, K, V are computed. The cached K and V
tensors are read directly. This reduces per-step computation from O(n^2)
to O(n), enabling practical long-context inference.

Memory consumption of the KV cache scales linearly with sequence length:
  Size = 2 x num_layers x num_heads x head_dim x seq_len x bytes_per_element

For Qwen3-14B (40 layers, 8 KV heads, 128 head_dim) at 16384 context:
  Size = 2 x 40 x 8 x 128 x 16384 x 2 = 2.68 GB per request

For Gemma 4 E2B (35 layers, 8 KV heads, 256 head_dim) at 16384 context:
  Size = 2 x 35 x 8 x 256 x 16384 x 2 = 4.69 GB per request

At 100K token context these numbers become 16x larger, making KV cache
the dominant memory consumer, exceeding model weights in size.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SECTION 2: MEMORY BANDWIDTH AND INFERENCE THROUGHPUT
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Modern LLM inference is memory-bandwidth bound during the decode phase.
The GPU must load model weights and KV cache from HBM for every token.

NVIDIA L40 memory bandwidth: 864 GB/s

For Qwen3-14B weights at 28GB in bfloat16:
  Time to load weights per token = 28 GB / 864 GB/s = 32.4 ms
  Maximum theoretical throughput = 1 / 0.0324 = 30.9 tokens/second

The observed ~25 tok/s matches this prediction closely. The gap is from
attention compute and other overhead beyond pure memory bandwidth.

At 16384 context length, KV cache loading adds per-token:
  2.68 GB / 864 GB/s = 3.1 ms additional latency per token for Qwen3-14B

With TurboQuant compression at 6x:
  Saved bandwidth = 2.68 * (1 - 1/6) = 2.23 GB per token generation
  Saved time = 2.23 / 864 = 2.6 ms per token
  Expected speedup = (32.4 + 3.1) / (32.4 + 0.5) = 1.08x

At 100K context, KV cache loading becomes 6x larger relative to weights,
making compression proportionally more impactful on throughput.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SECTION 3: TURBOQUANT COMPRESSION PIPELINE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

TurboQuant applies three techniques in sequence:

Step 1 — Randomized Hadamard Transform on keys:
  RHT(x) = H_n * D * x
  H_n = Walsh-Hadamard matrix (recursive construction)
  D = diagonal matrix with random signs d_i in {-1, +1}
  Effect: spreads outlier energy uniformly across all dimensions
  Result: post-RHT distribution is approximately Gaussian

Step 2 — Uniform 3-bit quantization of transformed keys:
  8 quantization levels cover the Gaussian distribution efficiently
  Reconstruction error bounded by (beta-alpha) / 14
  No outlier problem since RHT eliminated the outliers

Step 3 — Lloyd-Max 2-bit quantization of values:
  4 non-uniform levels optimized for Gaussian MSE minimization
  Optimal boundaries at +/- 0.9816 * sigma
  18% lower MSE than uniform quantization at same bit width

Compression achieved: 16 bits -> 2.5 bits average = 6.4x reduction

QUESTION: Based on all sections above, explain:
1) At what context length does TurboQuant begin showing significant
   throughput improvements on an L40 GPU for Qwen3-14B?
2) Why does Gemma 4 E2B show larger speedups than Qwen3-14B at the
   same input length?
3) What is the role of Lloyd-Max quantization for value vectors?"""

if __name__ == "__main__":
    tok_500 = len(PROMPT_500) // 4
    tok_1000 = len(PROMPT_1000) // 4
    print(f"PROMPT_500  : ~{tok_500} tokens ({len(PROMPT_500)} chars)")
    print(f"PROMPT_1000 : ~{tok_1000} tokens ({len(PROMPT_1000)} chars)")


# Base-model friendly versions — ends mid-sentence so model continues naturally
# Use these for base models like Gemma 4 E2B (not instruct tuned)
PROMPT_500_BASE = """TECHNICAL DOCUMENT: KV Cache Compression in Large Language Models

The transformer architecture relies on self-attention to model relationships
between tokens in a sequence. During autoregressive generation, each new token
must attend to all previous tokens. Without optimization, this requires
recomputing key and value tensors at every generation step, making inference
prohibitively slow for long sequences.

The KV cache solves this by storing computed key and value tensors:
  Cache at step t: { K_1, K_2, ..., K_t, V_1, V_2, ..., V_t }

At each new step, only the new token needs computation. Previous entries are
read directly from cache. This reduces per-step cost from O(n^2) to O(n).

Memory consumption grows linearly with sequence length:
  Size = 2 x layers x heads x head_dim x seq_len x bytes_per_element

For a 14B parameter model at 16384 context:
  Size = 2 x 40 x 8 x 128 x 16384 x 2 = approximately 2.7 GB

This memory pressure becomes the primary bottleneck at long contexts.
Quantization reduces memory by mapping float values to fewer bits.
Standard bfloat16 uses 16 bits. TurboQuant uses 3-bit keys and 2-bit values.

The core challenge is outliers in key vectors after RoPE encoding.
Naive quantization wastes precision on these outliers. The Randomized
Hadamard Transform solves this by spreading energy uniformly across all
dimensions before quantization. After applying RHT, the distribution becomes
approximately Gaussian, and uniform quantization achieves near-optimal"""

PROMPT_1000_BASE = """TECHNICAL REPORT: Large Language Model Inference Optimization
Comprehensive Analysis of KV Cache Memory Management and Compression

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SECTION 1: TRANSFORMER ATTENTION AND THE KV CACHE PROBLEM
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

The transformer architecture computes attention as:
  Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V

During autoregressive generation, the model produces one token at a time.
At each step t, the model must attend to all previous tokens 1 through t.
Without optimization, this requires recomputing K and V for every previous
token at every generation step, an O(n^2) operation.

The KV cache stores computed key and value tensors from all previous steps:
  Cache at step t: { K_1, K_2, ..., K_t, V_1, V_2, ..., V_t }

At step t+1, only the new token Q, K, V are computed. The cached K and V
tensors are read directly. This reduces per-step computation from O(n^2)
to O(n), enabling practical long-context inference.

Memory consumption of the KV cache scales linearly with sequence length:
  Size = 2 x num_layers x num_heads x head_dim x seq_len x bytes_per_element

For Qwen3-14B (40 layers, 8 KV heads, 128 head_dim) at 16384 context:
  Size = 2 x 40 x 8 x 128 x 16384 x 2 = 2.68 GB per request

For Gemma 4 E2B (35 layers, 8 KV heads, 256 head_dim) at 16384 context:
  Size = 2 x 35 x 8 x 256 x 16384 x 2 = 4.69 GB per request

At 100K token context these numbers become 16x larger, making KV cache
the dominant memory consumer, exceeding model weights in size.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SECTION 2: MEMORY BANDWIDTH AND INFERENCE THROUGHPUT
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Modern LLM inference is memory-bandwidth bound during the decode phase.
The GPU must load model weights and KV cache from HBM for every token.

NVIDIA L40 memory bandwidth: 864 GB/s

For Qwen3-14B weights at 28GB in bfloat16:
  Time to load weights per token = 28 GB / 864 GB/s = 32.4 ms
  Maximum theoretical throughput = 1 / 0.0324 = 30.9 tokens per second

At 16384 context length, KV cache loading adds per-token overhead:
  2.68 GB / 864 GB/s = 3.1 ms additional latency per token

With TurboQuant compression at 6x reduction:
  Compressed size = 2.68 / 6 = 0.45 GB
  Saved bandwidth = 2.23 GB per token generation step
  Saved time = 2.23 / 864 = 2.6 ms per token

At 100K context, KV cache loading dominates over weight loading entirely,
making compression proportionally more impactful on total throughput.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SECTION 3: TURBOQUANT COMPRESSION PIPELINE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

TurboQuant applies three techniques in sequence for maximum compression.

Step 1 — Randomized Hadamard Transform applied to key vectors:
  RHT(x) = H_n * D * x
  where H_n is the Walsh-Hadamard matrix and D is a diagonal sign matrix
  The transform spreads outlier energy uniformly across all dimensions
  Post-RHT distribution becomes approximately Gaussian with no outliers

Step 2 — Uniform 3-bit quantization of the transformed key vectors:
  8 quantization levels efficiently cover the Gaussian distribution
  Reconstruction error is bounded by (beta - alpha) divided by 14
  Outlier problem is eliminated because RHT redistributed the energy

Step 3 — Lloyd-Max 2-bit quantization applied to value vectors:
  4 non-uniform levels are optimized to minimize mean squared error
  Optimal decision boundaries are placed at plus or minus 0.9816 sigma
  This achieves 18 percent lower MSE compared to uniform quantization

The combined compression reduces average bit width from 16 bits to 2.5 bits,
achieving approximately 6.4x memory reduction. During inference the pipeline"""
