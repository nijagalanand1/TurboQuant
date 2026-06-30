# This file generates the long context prompt and saves it
# so run_tq_compare.py can load it

LONG_CONTEXT_DOCUMENT = """
TECHNICAL REPORT: Large Language Model Inference Optimization
A Comprehensive Survey of Memory Management, Attention Mechanisms, and KV Cache Compression

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SECTION 1: TRANSFORMER ARCHITECTURE AND ATTENTION MECHANISMS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

The transformer architecture, introduced by Vaswani et al. in "Attention Is All You Need" (2017),
revolutionized natural language processing by replacing recurrent neural networks with a purely
attention-based mechanism. The core innovation was the scaled dot-product attention function,
defined mathematically as:

    Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V

where Q (queries), K (keys), and V (values) are linear projections of the input sequence,
and d_k is the dimension of the key vectors. The scaling factor sqrt(d_k) prevents the dot
products from growing too large in magnitude, which would push the softmax function into
regions with extremely small gradients.

Multi-head attention extends this by running h parallel attention functions simultaneously:

    MultiHead(Q, K, V) = Concat(head_1, ..., head_h) * W_O
    where head_i = Attention(Q * W_Q_i, K * W_K_i, V * W_V_i)

Each head learns to attend to different aspects of the representation, with different positional
and semantic patterns emerging in different heads. Early heads tend to capture local syntactic
relationships while deeper heads capture long-range semantic dependencies.

The computational complexity of self-attention is O(n^2 * d) where n is the sequence length
and d is the model dimension. This quadratic scaling with sequence length is the fundamental
bottleneck for processing very long documents or conversations.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SECTION 2: THE KV CACHE — WHAT IT IS AND WHY IT MATTERS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

During autoregressive generation, the model generates one token at a time. At each step t,
the model must compute attention over all previous tokens 1..t. Without any optimization,
this requires recomputing K and V for every previous token at every generation step — an
O(n^2) operation that becomes catastrophically slow for long sequences.

The KV cache solves this by storing the computed key and value tensors from previous steps:

    Cache at step t: { K_1, K_2, ..., K_t, V_1, V_2, ..., V_t }

At step t+1, only the new token's Q, K, V need to be computed. The new K and V are appended
to the cache, and attention is computed using the full cached K and V tensors. This reduces
the per-step computation from O(n^2) to O(n), a dramatic improvement.

Memory consumption of the KV cache:
    Size = 2 * num_layers * num_heads * head_dim * seq_len * bytes_per_element

For a typical large model like LLaMA-3-70B:
    - num_layers = 80
    - num_heads = 64 (GQA with 8 KV heads in practice)
    - head_dim = 128
    - seq_len = 128,000 tokens
    - bytes_per_element = 2 (bfloat16)

    Size = 2 * 80 * 8 * 128 * 128000 * 2 = 42.9 GB

This is larger than the model weights themselves (which are ~140GB in bfloat16 but typically
loaded in 4-bit at ~35GB). The KV cache is therefore the primary memory bottleneck for
long-context inference, not the model weights.

Paged attention (vLLM's key innovation) addresses fragmentation by storing KV cache in
fixed-size blocks (pages) of 16 tokens each, similar to virtual memory in operating systems.
This allows efficient sharing of KV cache across multiple requests and avoids memory
fragmentation that wastes GPU memory.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SECTION 3: QUANTIZATION FUNDAMENTALS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Quantization reduces memory by representing floating-point values with fewer bits.
The standard approach maps a floating-point range [alpha, beta] to integer range [0, 2^b - 1]:

    x_quantized = round( (x - alpha) / (beta - alpha) * (2^b - 1) )
    x_dequantized = x_quantized * (beta - alpha) / (2^b - 1) + alpha

The quantization error (also called reconstruction error) is bounded by:

    |x - x_dequantized| <= (beta - alpha) / (2 * (2^b - 1))

For b=3 bits (8 levels), this error is (beta-alpha)/14.
For b=2 bits (4 levels), this error is (beta-alpha)/6.

The challenge is that KV cache tensors have non-uniform distributions. Key vectors after
RoPE (Rotary Position Embedding) have outliers — certain dimensions have values 10-100x
larger than the median. These outliers dominate the quantization range and cause all
other values to be poorly represented, dramatically increasing reconstruction error.

Naive 3-bit quantization of key vectors with outliers:
    - Outlier at dimension 47: value = 8.3
    - Typical values: range [-0.4, 0.4]
    - Quantization step = (8.3 - (-8.3)) / 7 = 2.37
    - All typical values map to same bin → massive information loss

This is why naive low-bit quantization of KV caches destroys model quality, and why
sophisticated rotation-based methods are necessary.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SECTION 4: RANDOMIZED HADAMARD TRANSFORM — THE CORE OF TURBOQUANT
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

The Randomized Hadamard Transform (RHT) is the key insight that makes TurboQuant work.
The Walsh-Hadamard matrix H_n is defined recursively:

    H_1 = [1]
    H_{2n} = (1/sqrt(2)) * [ H_n   H_n  ]
                             [ H_n  -H_n  ]

For n=4:
    H_4 = (1/2) * [ 1  1  1  1 ]
                   [ 1 -1  1 -1 ]
                   [ 1  1 -1 -1 ]
                   [ 1 -1 -1  1 ]

The key mathematical property is that multiplying a vector x by H_n spreads the energy
of x uniformly across all output dimensions. If x has outliers (large values in a few
dimensions), H_n * x will have those large values distributed across ALL dimensions,
dramatically reducing the maximum value and making the distribution much more Gaussian.

The RANDOMIZED version uses a random diagonal sign matrix D:

    RHT(x) = H_n * D * x
    where D = diag(d_1, ..., d_n), d_i iid ~ Uniform({-1, +1})

The random signs ensure that the transform cannot be adversarially manipulated —
for any fixed x, the output RHT(x) has provably near-Gaussian distribution.

Johnson-Lindenstrauss Lemma guarantees that for any vector x in R^d,
after applying RHT with random signs:

    P(max_i |RHT(x)_i| > C * sqrt(log(d)/d) * ||x||) < 1/d

This means outliers are suppressed by a factor of sqrt(d/log(d)), which for d=128
gives suppression of approximately sqrt(128/7) ≈ 4.3x.

TurboQuant applies RHT before quantization and applies the inverse transform after:

    STORE:    k_compressed = Quantize_3bit(RHT(k))
    RETRIEVE: k_approx = RHT_inverse(Dequantize(k_compressed))

Because RHT is orthogonal (H^T * H = I), the inverse is just H^T * D^T = H * D
(since H is symmetric and D is its own inverse for sign matrices).

The computational cost of RHT is O(d log d) using the Fast Walsh-Hadamard Transform,
making it negligible compared to the attention computation O(n * d).

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SECTION 5: LLOYD-MAX QUANTIZATION FOR VALUE VECTORS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

While keys use uniform quantization after RHT (because the post-RHT distribution is
near-Gaussian making uniform nearly optimal), values use Lloyd-Max quantization which
is optimal for a known distribution.

Lloyd-Max finds the set of reconstruction levels {r_1, ..., r_m} and decision boundaries
{b_0, b_1, ..., b_m} that minimize mean squared error:

    MSE = E[(x - Q(x))^2] = sum_i integral_{b_{i-1}}^{b_i} (x - r_i)^2 * p(x) dx

The optimal conditions (Lloyd-Max equations) are:
    r_i = E[x | b_{i-1} < x < b_i]    (centroid condition)
    b_i = (r_i + r_{i+1}) / 2          (boundary condition)

For a Gaussian distribution N(0, sigma^2) with 2-bit quantization (4 levels):
    Optimal boundaries: {-inf, -0.9816*sigma, 0, 0.9816*sigma, +inf}
    Optimal centroids: {-1.510*sigma, -0.4528*sigma, 0.4528*sigma, 1.510*sigma}
    MSE = 0.1175 * sigma^2

Compare to uniform 2-bit quantization:
    MSE ≈ 0.1429 * sigma^2 (18% worse than Lloyd-Max)

TurboQuant precomputes Lloyd-Max codebooks for Gaussian distributions at various
sigma values during an offline calibration phase. During inference, each value
vector is mapped to the closest codebook entry.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SECTION 6: MEMORY BANDWIDTH AND INFERENCE THROUGHPUT
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Modern LLM inference is memory-bandwidth bound during the decode phase. The GPU must
load model weights and KV cache from HBM (High Bandwidth Memory) for every generated token.

NVIDIA A100 SXM: 2.0 TB/s memory bandwidth
NVIDIA L40:      864 GB/s memory bandwidth
NVIDIA H100 SXM: 3.35 TB/s memory bandwidth

For a 14B parameter model in bfloat16 (28GB weights):
    Time to load weights per token = 28 GB / 864 GB/s = 32.4 ms
    Maximum theoretical throughput = 1 / 0.0324 = 30.9 tokens/second

This matches our observed ~25.6 tok/s (the difference is compute overhead and
attention operations that are not pure memory bandwidth).

KV cache loading adds to this bandwidth requirement. At sequence length n:
    KV cache per token generated = 2 * L * H * d * 2 bytes
    For Qwen3-14B: 2 * 40 * 8 * 128 * 2 = 163,840 bytes per position

At 16,384 context length (full max_model_len):
    Total KV cache = 163,840 * 16,384 = 2.56 GB loaded per token generation step

With TurboQuant compression (3-bit keys, 2-bit values, average 2.5 bits vs 16 bits):
    Compression ratio = 16 / 2.5 = 6.4x
    Compressed KV per step = 2.56 GB / 6.4 = 0.4 GB
    Saved bandwidth per step = 2.16 GB

At 864 GB/s bandwidth: saved time = 2.16 / 864 = 2.5 ms per token
Expected speedup at full context = (32.4 + 2.5) / 32.4 = 1.077x (7.7% gain)

But at SHORTER contexts (200 tokens):
    KV cache = 163,840 * 200 = 31.2 MB (negligible vs 28GB weights)
    Compression saves almost nothing → no measurable throughput gain

This explains exactly why TurboQuant shows no throughput gain at 200 tokens but
significant gains at 100K+ token contexts. The paper reports 8x gain at 1M tokens
because at that length the KV cache dominates ALL other memory bandwidth.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SECTION 7: BENCHMARKING METHODOLOGY AND RESULTS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Standard benchmarks for long-context LLM evaluation:

LongBench: A bilingual long-context benchmark with tasks including:
    - Single-document QA (NarrativeQA, Qasper, MultiFieldQA)
    - Multi-document QA (HotpotQA, 2WikiMultihopQA, MuSiQue)
    - Summarization (GovReport, QMSum, MultiNews)
    - Few-shot learning (TREC, TriviaQA, SAMSum)
    - Synthetic tasks (PassageCount, PassageRetrieval)
    Average context length: 6,711 to 187,176 tokens depending on task

RULER: A synthetic benchmark specifically designed to test long-context retrieval:
    - Needle-in-a-Haystack (NIAH): find specific information in long documents
    - Multi-hop tracing: follow chains of references
    - Aggregation: count or collect items from long contexts
    - Question answering with distractors

Needle-in-a-Haystack (NIAH): Tests whether a model can retrieve a specific fact
    ("The secret password is TURQUOISE42") embedded at various positions in a long
    document filled with unrelated text. Tests both retrieval accuracy and position bias.

TurboQuant paper results on LLaMA-3-8B:
    - LongBench average: Baseline 41.2 → TurboQuant 40.8 (−0.4 points, negligible)
    - RULER at 32K: Baseline 85.3 → TurboQuant 84.9 (−0.4 points, negligible)
    - NIAH at 128K: Baseline 94.1% → TurboQuant 93.7% (−0.4%, negligible)
    - Throughput at 100K context: 1.0x → 3.2x speedup
    - Throughput at 1M context: 1.0x → 8.1x speedup

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SECTION 8: DEPLOYMENT CONSIDERATIONS AND REAL-WORLD IMPACT  
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Production LLM serving systems face three key constraints:

1. MEMORY WALL: A single A100 80GB can serve one 70B model in bfloat16.
   With KV cache for 32 concurrent users at 32K context each:
   KV = 32 * 32000 * 2 * 80 * 8 * 128 * 2 = 838 GB → impossible on one GPU
   With TurboQuant (6.4x compression): 838 / 6.4 = 131 GB → still needs 2 GPUs
   but enables 6x more concurrent users per GPU cluster.

2. LATENCY SLA: Enterprise deployments require P99 latency < 2 seconds for first token.
   At high concurrency, KV cache size determines whether requests can be batched.
   Smaller KV cache = more requests fit in memory = better batching = lower latency.

3. COST EFFICIENCY: GPU-hours are the primary cost in LLM serving.
   More throughput per GPU = fewer GPUs needed = lower cost.
   TurboQuant's 3.2x throughput gain at 100K context translates to
   3.2x fewer GPUs needed for the same serving capacity = 68% cost reduction.

Real deployment example: A customer service chatbot with conversation history:
   - Average conversation: 50 turns, ~4000 tokens context
   - 10,000 concurrent users
   - Without TurboQuant: needs 40 A100s
   - With TurboQuant: needs 13 A100s (at 3x effective compression gain)
   - Annual cost saving at $2/hr per A100: 27 * 8760 * $2 = $473,040/year

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SECTION 9: COMPARISON WITH ALTERNATIVE APPROACHES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

KVQuant (Hooper et al., 2024): Per-channel quantization with pre-RoPE keys.
   - Achieves 2-bit keys with acceptable quality loss
   - Requires calibration dataset (500 samples)
   - No rotation: relies on per-channel scaling only
   - Quality at 2-bit keys: 0.8 perplexity degradation on WikiText-2

KIVI (Liu et al., 2024): Asymmetric quantization (2-bit values, 4-bit keys).
   - Group quantization with group size 16
   - Simple implementation, no rotation needed
   - Quality at 2/4-bit: 0.3 perplexity degradation

QuaRot (Ashkboos et al., 2024): Full model rotation + quantization.
   - Requires model weight rotation (offline, one-time cost)
   - Achieves 4-bit KV with near-zero quality loss
   - Cannot be applied post-hoc to arbitrary models

TurboQuant advantages over all of the above:
   - Lower bits (3-bit keys, 2-bit values) than most alternatives
   - No model modification required (pure inference-time)
   - No calibration dataset required
   - Near-zero quality loss (matching QuaRot quality at lower bits)
   - Works with any HuggingFace model without retraining

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SECTION 10: FUTURE DIRECTIONS AND OPEN PROBLEMS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Several open research questions remain in KV cache compression:

1. Adaptive bit-width: Not all attention heads are equally important.
   Some heads (especially early layers) could use 1-bit while
   later layers need 4-bit. Dynamic allocation could improve quality/compression tradeoff.

2. Structured sparsity: Many attention patterns are sparse — tokens only attend to
   a small subset of the context. Combining quantization with sparse attention
   (only storing non-negligible KV entries) could achieve 10-20x compression.

3. Cross-layer sharing: Adjacent transformer layers often learn similar attention patterns.
   KV cache sharing between neighboring layers has shown 2x memory reduction
   with minimal quality loss (as seen in models like Gemma-3).

4. Hardware-aware quantization: Current methods quantize uniformly across layers.
   Hardware-specific formats (like NVIDIA's FP8 with per-block scaling) could
   enable faster dequantization and better hardware utilization.

5. Speculative decoding integration: Speculative decoding uses a small draft model
   to propose tokens verified by the large model. The draft model's KV cache
   is tiny but the verifier's KV cache is large — TurboQuant could compress
   only the verifier's cache for maximum benefit.

QUESTION FOR COMPREHENSION TEST:
Based on the information in this document, what is the primary reason TurboQuant
shows no throughput improvement at short context lengths (200 tokens) but shows
significant improvement at long context lengths (100K+ tokens)?
Additionally, what specific mathematical technique does TurboQuant use to handle
outliers in key vectors before quantization, and why is this necessary?
""" * 2  # repeat twice to get ~6000 tokens

LONG_CONTEXT_PROMPT = LONG_CONTEXT_DOCUMENT.strip()

if __name__ == "__main__":
    # Count approximate tokens (1 token ≈ 4 chars for English)
    approx_tokens = len(LONG_CONTEXT_PROMPT) // 4
    print(f"Long context prompt: ~{approx_tokens:,} tokens ({len(LONG_CONTEXT_PROMPT):,} chars)")
    print("First 200 chars:", LONG_CONTEXT_PROMPT[:200])
