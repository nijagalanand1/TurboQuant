import os, sys, time, subprocess, argparse
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

# ── MODEL REGISTRY ─────────────────────────────────────────────────────
HF_CACHE = "/media/RTCIN15TBD/AllUsers/nij4kor/miniconda3/cache/huggingface/hub"

MODEL_REGISTRY = {
    "gemma4-e2b": {
        "path": f"{HF_CACHE}/models--google--gemma-4-E2B/snapshots/63db66a33dc06d58c02b1e887446e103c202602c",
        "max_len": 16384,
        "multimodal": True,
        "description": "Google Gemma 4 E2B (2B effective, 35 layers, hybrid)",
    },
    "qwen3-14b": {
        "path": "/media/RTCIN15TBD/AllUsers/ija4kor/hf_cache/hub/models--Qwen--Qwen3-14B",
        "max_len": 16384,
        "multimodal": False,
        "description": "Qwen3-14B (14B, 40 layers, pure dense)",
    },
    # Add Qwen3.5-0.8B here once downloaded:
    # "qwen3.5-0.8b": {
    #     "path": f"{HF_CACHE}/models--Qwen--Qwen3.5-0.8B/snapshots/...",
    #     "max_len": 32768,
    #     "multimodal": False,
    #     "description": "Qwen3.5-0.8B (0.8B, hybrid)",
    # },
}

# ── ARGUMENT PARSING ───────────────────────────────────────────────────
parser = argparse.ArgumentParser(
    description="TurboQuant Benchmark — Baseline vs Compressed KV Cache",
    formatter_class=argparse.RawDescriptionHelpFormatter,
    epilog="""
Available model shortcuts:
  gemma4-e2b    Google Gemma 4 E2B (35 layers, hybrid, multimodal)
  qwen3-14b     Qwen3 14B (40 layers, pure dense)

Examples:
  python run_tq_bench.py --model gemma4-e2b
  python run_tq_bench.py --model qwen3-14b
  python run_tq_bench.py --model gemma4-e2b --max-len 8192
  python run_tq_bench.py --model /full/path/to/model --max-len 16384
  python run_tq_bench.py --model gemma4-e2b --key-bits 4 --value-bits 2
  python run_tq_bench.py --list-models
    """
)

parser.add_argument("--model", type=str, default=None,
    help="Model shortname (e.g. gemma4-e2b) or full path")
parser.add_argument("--max-len", type=int, default=None,
    help="Max model context length (default: from registry or 16384)")
parser.add_argument("--gpu-mem", type=float, default=0.90,
    help="GPU memory utilization fraction (default: 0.90)")
parser.add_argument("--key-bits", type=int, default=3,
    help="TurboQuant key bits (default: 3)")
parser.add_argument("--value-bits", type=int, default=2,
    help="TurboQuant value bits (default: 2)")
parser.add_argument("--list-models", action="store_true",
    help="List available model shortcuts and exit")
parser.add_argument("--short-only", action="store_true",
    help="Only run short context test (faster)")
parser.add_argument("--no-prefix-cache", action="store_true",
    help="Disable prefix caching for clean benchmark (no cache inflation)")

args = parser.parse_args()

# ── LIST MODELS ────────────────────────────────────────────────────────
if args.list_models:
    print("\nAvailable model shortcuts:")
    print(f"  {'Shortname':<20} {'Description'}")
    print("  " + "─" * 60)
    for name, info in MODEL_REGISTRY.items():
        exists = "✅" if os.path.exists(info["path"]) else "❌ NOT FOUND"
        print(f"  {name:<20} {info['description']} {exists}")
    print()
    sys.exit(0)

if args.model is None:
    parser.print_help()
    print("\nERROR: --model is required. Use --list-models to see options.")
    sys.exit(1)

# ── RESOLVE MODEL ──────────────────────────────────────────────────────
if args.model in MODEL_REGISTRY:
    registry_entry = MODEL_REGISTRY[args.model]
    MODEL_PATH = registry_entry["path"]
    MAX_MODEL_LEN = args.max_len or registry_entry["max_len"]
    IS_MULTIMODAL = registry_entry["multimodal"]
    MODEL_LABEL = args.model
else:
    # Full path provided directly
    MODEL_PATH = args.model
    MAX_MODEL_LEN = args.max_len or 16384
    IS_MULTIMODAL = False
    MODEL_LABEL = os.path.basename(MODEL_PATH)

GPU_MEM = args.gpu_mem
KEY_BITS = args.key_bits
VALUE_BITS = args.value_bits

if not os.path.exists(MODEL_PATH):
    print(f"\nERROR: Model path not found: {MODEL_PATH}")
    print("Use --list-models to see available models.")
    sys.exit(1)

# ── PROMPTS ────────────────────────────────────────────────────────────
SHORT_PROMPT = "Explain how KV cache compression works in large language model inference."
QUALITY_PROMPT = "Answer precisely: 1) Capital of France? 2) 17*23? 3) Who wrote Romeo and Juliet? 4) Chemical formula for water? 5) Year WWII ended?"

# Long context input (~716 tokens)
try:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from long_context_1k import LONG_1K_PROMPT
    LONG_PROMPT = LONG_1K_PROMPT
    LONG_LABEL = "~716 tok input"
except ImportError:
    LONG_PROMPT = SHORT_PROMPT * 10  # fallback
    LONG_LABEL = "repeated short"
    print("WARNING: long_context_1k.py not found, using fallback long prompt")

# ── HELPERS ────────────────────────────────────────────────────────────
def get_vram():
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True)
    lines = [l for l in r.stdout.strip().split("\n") if l.strip()]
    return int(lines[0].split(",")[1].strip())

# ── HEADER ─────────────────────────────────────────────────────────────
print("=" * 70)
print(f"  TurboQuant Benchmark")
print(f"  Model     : {MODEL_LABEL}")
print(f"  Path      : {MODEL_PATH[:60]}...")
print(f"  Max len   : {MAX_MODEL_LEN:,} tokens")
print(f"  Key bits  : {KEY_BITS}-bit  |  Value bits: {VALUE_BITS}-bit")
print(f"  GPU mem   : {GPU_MEM*100:.0f}%")
print("=" * 70)

# ── LOAD MODEL ─────────────────────────────────────────────────────────
from vllm import LLM, SamplingParams

print("\n[1/5] Loading model...")
llm_kwargs = dict(
    model=MODEL_PATH,
    dtype="bfloat16",
    gpu_memory_utilization=GPU_MEM,
    max_model_len=MAX_MODEL_LEN,
    tensor_parallel_size=1,
    trust_remote_code=True,
    max_num_seqs=1,
    enable_prefix_caching=not args.no_prefix_cache,
)
if IS_MULTIMODAL:
    llm_kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0, "audio": 0}

llm = LLM(**llm_kwargs)
blocks = llm.llm_engine.vllm_config.cache_config.num_gpu_blocks
print(f"    KV blocks: {blocks:,} | VRAM: {get_vram()} MB")

engine = llm.llm_engine
core = getattr(engine, "engine_core", engine)
inner = getattr(core, "engine_core", core)
executor = inner.model_executor

def _reset(worker):
    tq_states = getattr(worker.model_runner, "_tq_states", {})
    for s in tq_states.values():
        s.reset()
    return len(tq_states)

# ── DEFINE TEST CASES ──────────────────────────────────────────────────
if args.short_only:
    test_cases = [
        ("short (200 tok out)", SHORT_PROMPT, 200),
    ]
else:
    test_cases = [
        ("short (200 tok out)",        SHORT_PROMPT, 200),
        (f"long_ctx ({LONG_LABEL}) 200 out", LONG_PROMPT,  200),
        (f"long_ctx ({LONG_LABEL}) 500 out", LONG_PROMPT,  500),
    ]

# ── BASELINE ───────────────────────────────────────────────────────────
print("\n" + "─" * 70)
print("BASELINE (16-bit KV cache, no compression)")
print("─" * 70)

bl = {}
for label, prompt, max_tok in test_cases:
    t0 = time.perf_counter()
    out = llm.generate([prompt], SamplingParams(temperature=0, max_tokens=max_tok))
    t1 = time.perf_counter()
    toks = len(out[0].outputs[0].token_ids)
    tps = round(toks / (t1 - t0), 1)
    bl[label] = {"tps": tps, "toks": toks, "text": out[0].outputs[0].text}
    print(f"  {label} → {tps} tok/s  ({toks} tokens generated)")

q_bl = llm.generate([QUALITY_PROMPT], SamplingParams(temperature=0, max_tokens=200))
bl_quality = q_bl[0].outputs[0].text
vram_bl = get_vram()

# ── INSTALL TURBOQUANT ─────────────────────────────────────────────────
print("\n" + "─" * 70)
print(f"Installing TurboQuant hooks ({KEY_BITS}-bit keys, {VALUE_BITS}-bit values)...")

def _install(worker):
    from turboquant.vllm_attn_backend import install_turboquant_hooks, MODE_ACTIVE
    return len(install_turboquant_hooks(
        worker.model_runner,
        key_bits=KEY_BITS,
        value_bits=VALUE_BITS,
        buffer_size=128,
        mode=MODE_ACTIVE
    ))

hooks = executor.collective_rpc(_install)
print(f"  Hooks installed: {hooks[0]} layers ✅")

# ── TURBOQUANT ─────────────────────────────────────────────────────────
print("\n" + "─" * 70)
print(f"TURBOQUANT ({KEY_BITS}-bit keys, {VALUE_BITS}-bit values)")
print("─" * 70)

tq = {}
for label, prompt, max_tok in test_cases:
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

def _free(worker):
    from turboquant.vllm_attn_backend import free_kv_cache
    return free_kv_cache(worker.model_runner)
freed = executor.collective_rpc(_free)
freed_bytes = freed[0] if freed else 0
vram_tq = get_vram()

# ── RESULTS TABLE ──────────────────────────────────────────────────────
print("\n" + "=" * 70)
print(f"  RESULTS — {MODEL_LABEL}")
print(f"  {'Test':<40} {'Baseline':>10} {'TurboQuant':>12} {'Speedup':>10}")
print("  " + "─" * 66)
for label in [tc[0] for tc in test_cases]:
    b = bl[label]["tps"]
    t = tq[label]["tps"]
    ratio = round(t / max(b, 0.1), 2)
    flag = "🔥" if ratio >= 1.5 else "⬆" if ratio > 1.05 else "➡"
    print(f"  {label:<40} {b:>8} t/s {t:>10} t/s   {ratio}x {flag}")

print()
print(f"  VRAM baseline     : {vram_bl} MB")
print(f"  VRAM TurboQuant   : {vram_tq} MB")
print(f"  KV cache freed    : {round(freed_bytes/1e6, 1)} MB")
print(f"  Layers compressed : {hooks[0]}")
print(f"  Key / Value bits  : {KEY_BITS}-bit keys, {VALUE_BITS}-bit values")
print()
print(f"  QUALITY CHECK (5 factual questions)")
print(f"  Baseline : {bl_quality.strip()[:150]}")
print(f"  TQ       : {tq_quality.strip()[:150]}")
print()
print(f"  OUTPUT MATCH (short prompt, first 100 chars)")
print(f"  Baseline : {bl[test_cases[0][0]]['text'][:100]}")
print(f"  TQ       : {tq[test_cases[0][0]]['text'][:100]}")
print("=" * 70)
