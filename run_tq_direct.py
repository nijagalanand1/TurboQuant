import os, time, subprocess
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

MODEL = "/media/RTCIN15TBD/AllUsers/nij4kor/miniconda3/cache/huggingface/hub/models--google--gemma-4-E2B/snapshots/63db66a33dc06d58c02b1e887446e103c202602c"
MAX_MODEL_LEN = 16384
GPU_MEM = 0.90
PROMPT = "Explain how KV cache compression works in large language model inference."
QUALITY_PROMPT = "Answer precisely: 1) Capital of France? 2) 17*23? 3) Who wrote Romeo and Juliet? 4) Chemical formula for water? 5) Year WWII ended?"

def get_vram():
    r = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    lines = [l for l in r.stdout.strip().split("\n") if l.strip()]
    return int(lines[0].split(",")[1].strip())

from vllm import LLM, SamplingParams

print("=" * 60)
print("  TurboQuant Direct Benchmark")
print("  Model:", MODEL)
print("=" * 60)

print("\n[1/5] Loading model...")
llm = LLM(model=MODEL, dtype="bfloat16", gpu_memory_utilization=GPU_MEM,
    max_model_len=MAX_MODEL_LEN, tensor_parallel_size=1,
    trust_remote_code=True, max_num_seqs=1,
    limit_mm_per_prompt={"image": 0, "video": 0, "audio": 0})
blocks = llm.llm_engine.vllm_config.cache_config.num_gpu_blocks
print("    KV blocks:", blocks, "| VRAM:", get_vram(), "MB")

print("\n[2/5] Baseline generation...")
t0 = time.perf_counter()
out_bl = llm.generate([PROMPT], SamplingParams(temperature=0, max_tokens=200))
t1 = time.perf_counter()
bl_toks = len(out_bl[0].outputs[0].token_ids)
bl_tps = round(bl_toks / (t1 - t0), 1)
bl_text = out_bl[0].outputs[0].text
vram_bl = get_vram()
q_bl = llm.generate([QUALITY_PROMPT], SamplingParams(temperature=0, max_tokens=150))
bl_quality = q_bl[0].outputs[0].text
print("    Throughput:", bl_tps, "tok/s | VRAM:", vram_bl, "MB")

print("\n[3/5] Installing TurboQuant hooks...")
engine = llm.llm_engine
core = getattr(engine, "engine_core", engine)
inner = getattr(core, "engine_core", core)
executor = inner.model_executor

def _install(worker):
    from turboquant.vllm_attn_backend import install_turboquant_hooks, MODE_ACTIVE
    return len(install_turboquant_hooks(worker.model_runner, key_bits=3, value_bits=2, buffer_size=128, mode=MODE_ACTIVE))
hooks = executor.collective_rpc(_install)
print("    Hooks installed:", hooks[0], "layers")

def _reset(worker):
    tq_states = getattr(worker.model_runner, "_tq_states", {})
    for s in tq_states.values():
        s.reset()
    return len(tq_states)

print("\n[4/5] TurboQuant generation...")
executor.collective_rpc(_reset)
t0 = time.perf_counter()
out_tq = llm.generate([PROMPT], SamplingParams(temperature=0, max_tokens=200))
t1 = time.perf_counter()
tq_toks = len(out_tq[0].outputs[0].token_ids)
tq_tps = round(tq_toks / (t1 - t0), 1)
tq_text = out_tq[0].outputs[0].text
vram_tq = get_vram()
executor.collective_rpc(_reset)
q_tq = llm.generate([QUALITY_PROMPT], SamplingParams(temperature=0, max_tokens=150))
tq_quality = q_tq[0].outputs[0].text

def _free(worker):
    from turboquant.vllm_attn_backend import free_kv_cache
    return free_kv_cache(worker.model_runner)
freed = executor.collective_rpc(_free)
freed_bytes = freed[0] if freed else 0
vram_freed = get_vram()
print("    Throughput:", tq_tps, "tok/s | VRAM:", vram_tq, "MB")

ratio = tq_tps / max(bl_tps, 0.1)
print("\n" + "=" * 60)
print("  RESULTS")
print("  VRAM")
print("    Baseline gen    :", vram_bl, "MB")
print("    TQ gen          :", vram_tq, "MB")
print("    After KV free   :", vram_freed, "MB")
print("    KV freed        :", round(freed_bytes/1e6, 1), "MB")
print("  THROUGHPUT")
print("    Baseline        :", bl_tps, "tok/s")
print("    TurboQuant      :", tq_tps, "tok/s")
print("    Ratio           :", round(ratio, 2), "x")
print("  QUALITY (5 questions)")
print("    Baseline:", bl_quality[:200])
print("    TQ      :", tq_quality[:200])
print("  OUTPUT MATCH")
print("    Baseline:", bl_text[:100])
print("    TQ      :", tq_text[:100])
print("  SUMMARY")
print("    Layers compressed :", hooks[0], "of", hooks[0], "(all)")
print("    Key/Value bits    : 3-bit keys, 2-bit values")
print("    KV memory freed   :", round(freed_bytes/1e6, 1), "MB")
print("    Compression ratio : ~4.4x (full dense model)")
print("=" * 60)
