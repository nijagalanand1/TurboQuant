"""
run_tq_clean_benchmark.py
Clean apples-to-apples TurboQuant benchmark — LONG CONTEXT ONLY.
  - No prefix caching (clean measurement)
  - Energy measurement (watts + joules/token)
  - One input size: ~8265 token document, 200 tok output
  - Two models: gemma4-e2b and qwen3-14b
  - Full log saved automatically

Usage:
  python run_tq_clean_benchmark.py --model gemma4-e2b
  python run_tq_clean_benchmark.py --model qwen3-14b
"""

import os, sys, time, subprocess, threading, argparse, json
from datetime import datetime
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
        "use_base_prompts": True,
    },
    "qwen3-14b": {
        "path": "/media/RTCIN15TBD/AllUsers/ija4kor/hf_cache/hub/models--Qwen--Qwen3-14B",
        "max_len": 16384,
        "multimodal": False,
        "description": "Qwen3-14B (14B, 40 layers, pure dense)",
        "use_base_prompts": False,
    },
}

# ── ARGS ───────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="TurboQuant Long-Context Benchmark")
parser.add_argument("--model", required=True, choices=list(MODEL_REGISTRY.keys()),
    help="Model to benchmark")
parser.add_argument("--key-bits",   type=int,   default=3)
parser.add_argument("--value-bits", type=int,   default=2)
parser.add_argument("--gpu-mem",    type=float, default=0.90)
parser.add_argument("--output-tokens", type=int, default=200,
    help="Number of tokens to generate (default 200)")
args = parser.parse_args()

reg          = MODEL_REGISTRY[args.model]
MODEL_PATH   = reg["path"]
MAX_MODEL_LEN = reg["max_len"]
IS_MULTIMODAL = reg["multimodal"]
KEY_BITS     = args.key_bits
VALUE_BITS   = args.value_bits
OUTPUT_TOKENS = args.output_tokens
RUN_ID       = datetime.now().strftime("%Y%m%d_%H%M%S")
LOG_PATH     = f"logs/longctx_{args.model}_{RUN_ID}.log"
JSON_PATH    = f"logs/longctx_{args.model}_{RUN_ID}.json"

os.makedirs("logs", exist_ok=True)

# ── LOAD LONG CONTEXT PROMPT ───────────────────────────────────────────
sys.path.insert(0, ".")
from long_context_input import LONG_CONTEXT_PROMPT   # ~8265 tokens

APPROX_INPUT_TOKENS = len(LONG_CONTEXT_PROMPT) // 4

# For instruct models, wrap the document in a question frame
# For base models, use the document as-is (it ends with a question naturally)
if reg["use_base_prompts"]:
    PROMPT = LONG_CONTEXT_PROMPT
    print(f"    Using base-model prompt (document completion style)")
else:
    # Wrap for instruct model — the doc already ends with a comprehension question
    PROMPT = LONG_CONTEXT_PROMPT
    print(f"    Using document as instruct prompt (ends with comprehension question)")

TEST_CASES = [
    (
        "longdoc_8k",
        f"~{APPROX_INPUT_TOKENS} tok in → {OUTPUT_TOKENS} tok out",
        PROMPT,
        OUTPUT_TOKENS,
    ),
]

# ── ENERGY MONITOR ─────────────────────────────────────────────────────
class EnergyMonitor:
    """Samples nvidia-smi power draw every 300ms in background thread."""
    def __init__(self):
        self.samples  = []
        self._stop    = False
        self._thread  = None

    def start(self):
        self.samples = []
        self._stop   = False
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop = True
        if self._thread:
            self._thread.join(timeout=2)

    def _sample(self):
        while not self._stop:
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=power.draw",
                 "--format=csv,noheader,nounits", "--id=0"],
                capture_output=True, text=True)
            try:
                w = float(r.stdout.strip().split("\n")[0].strip())
                self.samples.append(w)
            except Exception:
                pass
            time.sleep(0.3)

    def result(self, elapsed_sec):
        if not self.samples:
            return {"avg_watts": 0.0, "joules": 0.0, "samples": 0}
        avg_w  = sum(self.samples) / len(self.samples)
        joules = avg_w * elapsed_sec
        return {
            "avg_watts": round(avg_w,  1),
            "joules":    round(joules, 1),
            "samples":   len(self.samples),
        }

energy_monitor = EnergyMonitor()

# ── HELPERS ────────────────────────────────────────────────────────────
def get_vram():
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used",
         "--format=csv,noheader,nounits", "--id=0"],
        capture_output=True, text=True)
    return int(r.stdout.strip().split("\n")[0].strip())

def run_inference(llm, prompt, max_tokens, label):
    """Run inference with energy monitoring. Returns metrics dict."""
    from vllm import SamplingParams
    energy_monitor.start()
    t0  = time.perf_counter()
    out = llm.generate([prompt], SamplingParams(temperature=0, max_tokens=max_tokens))
    t1  = time.perf_counter()
    energy_monitor.stop()

    elapsed = t1 - t0
    toks    = len(out[0].outputs[0].token_ids)
    tps     = round(toks / elapsed, 2) if elapsed > 0 else 0
    energy  = energy_monitor.result(elapsed)
    j_per_tok = round(energy["joules"] / max(toks, 1), 3)

    return {
        "label":             label,
        "tokens_generated":  toks,
        "elapsed_sec":       round(elapsed, 3),
        "throughput_tps":    tps,
        "avg_watts":         energy["avg_watts"],
        "total_joules":      energy["joules"],
        "joules_per_token":  j_per_tok,
        "output_text":       out[0].outputs[0].text,
        "vram_mb":           get_vram(),
    }

# ── LOGGING SETUP ──────────────────────────────────────────────────────
DIVIDER = "=" * 72
SUBDIV  = "─" * 72
log_lines = []

def log(msg=""):
    print(msg)
    log_lines.append(str(msg))

# ── HEADER ─────────────────────────────────────────────────────────────
header = f"""
{DIVIDER}
  TurboQuant LONG-CONTEXT Benchmark — {args.model.upper()}
  {reg['description']}
  Date        : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
  GPU         : NVIDIA L40 (CUDA_VISIBLE_DEVICES=0)
  Key bits    : {KEY_BITS}-bit keys  |  Value bits: {VALUE_BITS}-bit values
  Prefix cache: DISABLED (clean measurement)
  Input size  : ~{APPROX_INPUT_TOKENS} tokens
  Output size : {OUTPUT_TOKENS} tokens
{DIVIDER}"""
log(header)

# ── LOAD MODEL ─────────────────────────────────────────────────────────
log(f"\n[1/4] Loading model (prefix_caching=DISABLED)...")
from vllm import LLM, SamplingParams

llm_kwargs = dict(
    model                  = MODEL_PATH,
    dtype                  = "bfloat16",
    gpu_memory_utilization = args.gpu_mem,
    max_model_len          = MAX_MODEL_LEN,
    tensor_parallel_size   = 1,
    trust_remote_code      = True,
    max_num_seqs           = 1,
    enable_prefix_caching  = False,
    disable_log_stats      = True,
)
if IS_MULTIMODAL:
    llm_kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0, "audio": 0}
    # TurboQuant hybrid attention has dynamic control flow — incompatible with
    # CUDA graph capture which freezes the mode at compile time.
    # enforce_eager=True disables CUDA graphs so mode switching works correctly.
    llm_kwargs["enforce_eager"] = True

llm    = LLM(**llm_kwargs)
blocks = llm.llm_engine.vllm_config.cache_config.num_gpu_blocks
log(f"    KV blocks : {blocks:,}")
log(f"    VRAM used : {get_vram()} MB")

# ── ENGINE HANDLES ─────────────────────────────────────────────────────
engine   = llm.llm_engine
core     = getattr(engine, "engine_core", engine)
inner    = getattr(core,   "engine_core", core)
executor = inner.model_executor

def _reset(worker):
    for s in getattr(worker.model_runner, "_tq_states", {}).values():
        s.reset()
    return True

# ── BASELINE ───────────────────────────────────────────────────────────
log(f"\n[2/4] BASELINE — 16-bit KV cache, no compression")
log(SUBDIV)

baseline_results = {}
for key, label, prompt, max_tok in TEST_CASES:
    log(f"  Running: {label} ...")
    r = run_inference(llm, prompt, max_tok, label)
    baseline_results[key] = r
    log(f"    Throughput : {r['throughput_tps']} tok/s  ({r['tokens_generated']} tokens in {r['elapsed_sec']}s)")
    log(f"    Energy     : {r['avg_watts']}W avg | {r['total_joules']}J total | {r['joules_per_token']} J/tok")
    log(f"    VRAM       : {r['vram_mb']} MB")
    log()

# ── INSTALL TURBOQUANT ─────────────────────────────────────────────────
log(f"\n[3/4] Installing TurboQuant ({KEY_BITS}-bit keys, {VALUE_BITS}-bit values)...")

def _install(worker):
    from turboquant.vllm_attn_backend import install_turboquant_hooks, MODE_ACTIVE
    return len(install_turboquant_hooks(
        worker.model_runner,
        key_bits   = KEY_BITS,
        value_bits = VALUE_BITS,
        buffer_size = 128,
        mode        = MODE_ACTIVE,
    ))

hooks = executor.collective_rpc(_install)
log(f"    Hooks installed : {hooks[0]} layers ✅")

# Add this diagnostic TEMPORARILY to run_tq_clean_benchmark.py
# right after the _install rpc call, before baseline runs

def _probe_gemma(worker):
    static_ctx = worker.model_runner.compilation_config.static_forward_context
    results = {}
    for name, attn_module in list(static_ctx.items())[:3]:
        impl = getattr(attn_module, "impl", None)
        if impl is None:
            continue
        results[name] = {
            "type": type(impl).__name__,
            "has_forward": hasattr(impl, "forward"),
            "has_do_kv_cache_update": hasattr(impl, "do_kv_cache_update"),
            "has_forward_mqa": hasattr(impl, "forward_mqa"),
            "has_head_size": hasattr(impl, "head_size"),
            "head_size": getattr(impl, "head_size", "N/A"),
            "num_kv_heads": getattr(impl, "num_kv_heads", "N/A"),
        }
    return results

probe = executor.collective_rpc(_probe_gemma)
print("\n  GEMMA IMPL PROBE:")
import json
print(json.dumps(probe[0], indent=4))

# ── TURBOQUANT ─────────────────────────────────────────────────────────
log(f"\n[4/4] TURBOQUANT — {KEY_BITS}-bit keys, {VALUE_BITS}-bit values")
log(SUBDIV)

tq_results = {}
for key, label, prompt, max_tok in TEST_CASES:
    executor.collective_rpc(_reset)
    log(f"  Running: {label} ...")
    r = run_inference(llm, prompt, max_tok, label)
    tq_results[key] = r
    log(f"    Throughput : {r['throughput_tps']} tok/s  ({r['tokens_generated']} tokens in {r['elapsed_sec']}s)")
    log(f"    Energy     : {r['avg_watts']}W avg | {r['total_joules']}J total | {r['joules_per_token']} J/tok")
    log(f"    VRAM       : {r['vram_mb']} MB")
    log()

# ── FREE KV CACHE ──────────────────────────────────────────────────────
def _free(worker):
    from turboquant.vllm_attn_backend import free_kv_cache
    return free_kv_cache(worker.model_runner)

freed    = executor.collective_rpc(_free)
freed_mb = round((freed[0] if freed else 0) / 1e6, 1)

# ── RESULTS TABLE ──────────────────────────────────────────────────────
log()
log(DIVIDER)
log(f"  LONG-CONTEXT BENCHMARK RESULTS — {args.model.upper()}")
log(f"  {reg['description']}")
log(DIVIDER)
log()
log(f"  {'Metric':<28} {'Baseline':>14} {'TurboQuant':>14} {'Delta':>12}")
log(f"  {'':─<70}")

bl = baseline_results["longdoc_8k"]
tq = tq_results["longdoc_8k"]

tps_ratio  = round(tq["throughput_tps"]  / max(bl["throughput_tps"],  0.01), 2)
watt_delta = round(tq["avg_watts"]       - bl["avg_watts"],           1)
jpok_delta = round(tq["joules_per_token"] - bl["joules_per_token"],   3)
time_delta = round(tq["elapsed_sec"]     - bl["elapsed_sec"],         2)

tps_flag = "🔥" if tps_ratio >= 1.3 else "⬆" if tps_ratio > 1.05 else "➡"

rows = [
    ("Throughput (tok/s)",  bl["throughput_tps"],    tq["throughput_tps"],    f"{tps_ratio}x {tps_flag}"),
    ("Elapsed time (s)",    bl["elapsed_sec"],        tq["elapsed_sec"],       f"{time_delta:+.2f}s"),
    ("Avg power (W)",       bl["avg_watts"],          tq["avg_watts"],         f"{watt_delta:+}W"),
    ("Energy (J/token)",    bl["joules_per_token"],   tq["joules_per_token"],  f"{jpok_delta:+.3f}"),
    ("Total energy (J)",    bl["total_joules"],       tq["total_joules"],      ""),
    ("VRAM used (MB)",      bl["vram_mb"],            tq["vram_mb"],           ""),
    ("Tokens generated",    bl["tokens_generated"],   tq["tokens_generated"],  ""),
]

for metric, bv, tv, delta in rows:
    log(f"  {metric:<28} {bv:>14} {tv:>14} {delta:>12}")

log(f"  {'':─<70}")
log()
log(f"  Input tokens (approx) : {APPROX_INPUT_TOKENS:,}")
log(f"  Output tokens         : {OUTPUT_TOKENS}")
log(f"  Layers compressed     : {hooks[0]} layers ({KEY_BITS}-bit keys, {VALUE_BITS}-bit values)")
log(f"  KV cache freed        : {freed_mb} MB")
log()

# ── OUTPUT MATCH ───────────────────────────────────────────────────────
bl_out = bl["output_text"][:120].replace("\n", " ")
tq_out = tq["output_text"][:120].replace("\n", " ")
match  = "✅ MATCH" if bl_out == tq_out else "⚠️  DIFFER (expected for long context)"

log(f"  Output match : {match}")
log(f"    Baseline : {bl_out}")
log(f"    TQ       : {tq_out}")
log()
log(DIVIDER)

# ── BANDWIDTH MATH (printed for report) ────────────────────────────────
log()
log("  BANDWIDTH ANALYSIS")
log(f"  {'':─<70}")

# Model weight bandwidth
if "14b" in args.model or "qwen3" in args.model:
    weight_gb   = 28.0
    num_layers  = 40
    num_kv_heads = 8
    head_dim    = 128
    model_label = "Qwen3-14B"
else:
    weight_gb   = 4.0
    num_layers  = 35
    num_kv_heads = 8
    head_dim    = 256
    model_label = "Gemma 4 E2B"

bw_gbs          = 864.0                          # L40 HBM bandwidth GB/s
weight_time_ms  = round(weight_gb / bw_gbs * 1000, 1)
kv_bytes_per_pos = 2 * num_layers * num_kv_heads * head_dim * 2
kv_total_gb     = round(kv_bytes_per_pos * APPROX_INPUT_TOKENS / 1e9, 3)
kv_time_ms      = round(kv_total_gb / bw_gbs * 1000, 2)
kv_compressed_gb = round(kv_total_gb / 6.4, 3)
kv_saved_ms     = round((kv_total_gb - kv_compressed_gb) / bw_gbs * 1000, 2)
theoretical_speedup = round(
    (weight_time_ms + kv_time_ms) / (weight_time_ms + kv_time_ms - kv_saved_ms), 3
)

log(f"  Model                 : {model_label}")
log(f"  L40 HBM bandwidth     : {bw_gbs} GB/s")
log(f"  Weight load time/tok  : {weight_time_ms} ms  ({weight_gb} GB weights)")
log(f"  KV cache at {APPROX_INPUT_TOKENS:,} tok  : {kv_total_gb} GB uncompressed")
log(f"  KV cache compressed   : {kv_compressed_gb} GB  (6.4x ratio)")
log(f"  KV time saved/tok     : {kv_saved_ms} ms")
log(f"  Theoretical speedup   : {theoretical_speedup}x")
log(f"  Observed speedup      : {tps_ratio}x")
log()
log(DIVIDER)

# ── SAVE FILES ─────────────────────────────────────────────────────────
with open(LOG_PATH, "w") as f:
    f.write("\n".join(log_lines))

json_data = {
    "run_id":           RUN_ID,
    "model":            args.model,
    "description":      reg["description"],
    "key_bits":         KEY_BITS,
    "value_bits":       VALUE_BITS,
    "prefix_caching":   False,
    "approx_input_tokens": APPROX_INPUT_TOKENS,
    "output_tokens":    OUTPUT_TOKENS,
    "hooks_installed":  hooks[0],
    "kv_freed_mb":      freed_mb,
    "theoretical_speedup": theoretical_speedup,
    "observed_speedup": tps_ratio,
    "baseline":         {k: {m: v for m, v in r.items() if m != "output_text"}
                         for k, r in baseline_results.items()},
    "turboquant":       {k: {m: v for m, v in r.items() if m != "output_text"}
                         for k, r in tq_results.items()},
}

with open(JSON_PATH, "w") as f:
    json.dump(json_data, f, indent=2)

log(f"\n  Log saved  → {LOG_PATH}")
log(f"  JSON saved → {JSON_PATH}")
log(DIVIDER)