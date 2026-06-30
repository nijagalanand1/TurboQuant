import os, time, subprocess
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

MODEL = "/media/RTCIN15TBD/AllUsers/nij4kor/miniconda3/cache/huggingface/hub/models--google--gemma-4-E2B/snapshots/63db66a33dc06d58c02b1e887446e103c202602c"
MAX_MODEL_LEN = 16384
GPU_MEM = 0.90

SHORT_PROMPT = "Explain how KV cache compression works in large language model inference."
LONG_PROMPT = "Write a very detailed and comprehensive technical essay of at least 800 words covering: 1) How transformer attention works mathematically, 2) What the KV cache is and why it grows with context length, 3) How quantization reduces memory, 4) The specific math behind TurboQuant's Randomized Hadamard Transform, 5) Real world implications for deploying LLMs at scale. Be extremely detailed and do not stop early."
QUALITY_PROMPT = "Answer precisely: 1) Capital of France? 2) 17*23? 3) Who wrote Romeo and Juliet? 4) Chemical formula for water? 5) Year WWII ended?"

# Load real long context input (~1K tokens for Gemma 4 E2B test)
import sys
sys.path.insert(0, ".")
from long_context_1k import LONG_1K_PROMPT
LONG_PROMPT = LONG_1K_PROMPT

def get_vram():
    r = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used",
        "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return int(r.stdout.strip().split("\n")[0].split(",")[1].strip())

from vllm import LLM, SamplingParams

print("=" * 70)
print("  TurboQuant vs Baseline — Full Output + Context Scaling")
print("  Model:", MODEL)
print("=" * 70)

print("\nLoading model...")
llm = LLM(model=MODEL, dtype="bfloat16", gpu_memory_utilization=GPU_MEM,
    max_model_len=MAX_MODEL_LEN, tensor_parallel_size=1,
    trust_remote_code=True, max_num_seqs=1,
    limit_mm_per_prompt={"image": 0, "video": 0, "audio": 0})
blocks = llm.llm_engine.vllm_config.cache_config.num_gpu_blocks
print(f"  KV blocks: {blocks} | Max tokens: {blocks*16:,} | VRAM: {get_vram()} MB")

def _reset(worker):
    tq_states = getattr(worker.model_runner, "_tq_states", {})
    for s in tq_states.values():
        s.reset()
    return len(tq_states)

engine = llm.llm_engine
core = getattr(engine, "engine_core", engine)
inner = getattr(core, "engine_core", core)
executor = inner.model_executor

bl = {}
tq = {}

# ── BASELINE ───────────────────────────────────────────────────────────
print("\n" + "─" * 70)
print("BASELINE (16-bit KV cache, no compression)")
print("─" * 70)

for label, prompt, max_tok in [
    ("short  (200 tok)", SHORT_PROMPT, 200),
    ("long_ctx (200 tok out)", LONG_PROMPT, 200),
    ("long_ctx (500 tok out)", LONG_PROMPT, 500),
]:
    t0 = time.perf_counter()
    out = llm.generate([prompt], SamplingParams(temperature=0, max_tokens=max_tok))
    t1 = time.perf_counter()
    toks = len(out[0].outputs[0].token_ids)
    tps = round(toks / (t1 - t0), 1)
    bl[label] = {"tps": tps, "toks": toks, "text": out[0].outputs[0].text}
    print(f"  {label} → {tps} tok/s  ({toks} tokens generated)")

q_bl = llm.generate([QUALITY_PROMPT], SamplingParams(temperature=0, max_tokens=200))
bl_quality = q_bl[0].outputs[0].text

print("\n  ── BASELINE FULL OUTPUT (long prompt) ──")
print(bl["long_ctx (500 tok out)"]["text"])
print("  ── END BASELINE OUTPUT ──")

# ── INSTALL TURBOQUANT ─────────────────────────────────────────────────
print("\n" + "─" * 70)
print("Installing TurboQuant hooks (3-bit keys, 2-bit values)...")
def _install(worker):
    from turboquant.vllm_attn_backend import install_turboquant_hooks, MODE_ACTIVE
    return len(install_turboquant_hooks(worker.model_runner, key_bits=3, value_bits=2,
        buffer_size=128, mode=MODE_ACTIVE))
hooks = executor.collective_rpc(_install)
print(f"  Hooks installed: {hooks[0]} / 24 layers ✅")

# ── TURBOQUANT ─────────────────────────────────────────────────────────
print("\n" + "─" * 70)
print("TURBOQUANT (3-bit keys, 2-bit values)")
print("─" * 70)

for label, prompt, max_tok in [
    ("short  (200 tok)", SHORT_PROMPT, 200),
    ("long_ctx (200 tok out)", LONG_PROMPT, 200),
    ("long_ctx (500 tok out)", LONG_PROMPT, 500),
]:
    executor.collective_rpc(_reset)
    t0 = time.perf_counter()
    out = llm.generate([prompt], SamplingParams(temperature=0, max_tokens=max_tok))
    t1 = time.perf_counter()
    toks = len(out[0].outputs[0].token_ids)
    tps = round(toks / (t1 - t0), 1)
    tq[label] = {"tps": tps, "toks": toks, "text": out[0].outputs[0].text}
    print(f"  {label} → {tps} tok/s  ({toks} tokens generated)")

executor.collective_rpc(_reset)
q_tq = llm.generate([QUALITY_PROMPT], SamplingParams(temperature=0, max_tokens=200))
tq_quality = q_tq[0].outputs[0].text

print("\n  ── TURBOQUANT FULL OUTPUT (long prompt) ──")
print(tq["long_ctx (500 tok out)"]["text"])
print("  ── END TURBOQUANT OUTPUT ──")

# ── COMPARISON TABLE ───────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  THROUGHPUT COMPARISON")
print(f"  {'':25s} {'Baseline':>10} {'TurboQuant':>12} {'Speedup':>10}")
print("  " + "─" * 60)
for label in ["short  (200 tok)", "long_ctx (200 tok out)", "long_ctx (500 tok out)"]:
    b = bl[label]["tps"]
    t = tq[label]["tps"]
    ratio = round(t / max(b, 0.1), 2)
    flag = "⬆" if ratio > 1.0 else "⬇"
    print(f"  {label:25s} {b:>8} t/s {t:>10} t/s   {ratio}x {flag}")

print("\n  QUALITY CHECK (5 factual questions)")
print(f"  Baseline : {bl_quality.strip()}")
print(f"  TQ       : {tq_quality.strip()}")

print("\n  VRAM after run:", get_vram(), "MB")
print("=" * 70)
