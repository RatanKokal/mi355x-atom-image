"""Offline workload for rocprofv3: for each concurrency, a prefill-only phase (8k in / 1 out)
and an end-to-end phase (8k in / 1k out). Single process, clean exit.
Phase boundaries are logged with time.monotonic_ns() to map onto rocprof timestamps."""
import os, time, random, json
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"   # one process: avoids rocprofv3 child-wait hang
PROFILE = os.environ.get("PROFILE", "aiter")
if PROFILE == "aiter":
    os.environ.update({
        "VLLM_ROCM_USE_AITER": "1", "VLLM_USE_AITER_UNIFIED_ATTENTION": "1", "VLLM_ROCM_USE_AITER_MHA": "0",
        "VLLM_USE_AITER_TRITON_FUSED_SPLIT_QKV_ROPE": "1", "VLLM_USE_AITER_TRITON_FUSED_ADD_RMSNORM_PAD": "1",
        "TRITON_HIP_PRESHUFFLE_SCALES": "1", "VLLM_USE_AITER_TRITON_GEMM": "1"})
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

MODEL = os.environ.get("MODEL_DIR", "/workspace/models/gpt-oss-120b")
CONCS = [int(x) for x in os.environ.get("CONCURRENCIES", "1 4 8 16 32 64 128 256").split()]
IN_LEN, OUT_LEN = int(os.environ.get("INPUT_LEN", 8192)), int(os.environ.get("OUTPUT_LEN", 1024))
GAP = int(os.environ.get("GAP", "5"))
OUT = os.environ["PHASE_LOG"]

kw = dict(tensor_parallel_size=1)
if PROFILE == "aiter":
    kw.update(block_size=64, enable_prefix_caching=False,
              compilation_config={"compile_sizes": [1,2,4,8,16,24,32,64,128,256,4096,8192], "cudagraph_mode": "FULL"})
llm = LLM(MODEL, **kw)
rnd = random.Random(0)
def prompts(n, length):
    return [TokensPrompt(prompt_token_ids=[rnd.randrange(1000, 50000) for _ in range(length)]) for _ in range(n)]
log = open(OUT, "w")
def phase(name, conc, outlen):
    ps = prompts(conc, IN_LEN)
    sp = SamplingParams(max_tokens=outlen, ignore_eos=True, temperature=0)
    t0 = time.monotonic_ns(); llm.generate(ps, sp, use_tqdm=False); t1 = time.monotonic_ns()
    rec = dict(phase=name, conc=conc, in_len=IN_LEN, out_len=outlen, start_ns=t0, end_ns=t1, secs=(t1-t0)/1e9)
    log.write(json.dumps(rec) + "\n"); log.flush(); print("PHASE", rec, flush=True)

phase("warmup", 4, 16); time.sleep(GAP)
for c in CONCS:
    phase("prefill", c, 1);       time.sleep(GAP)
    phase("e2e", c, OUT_LEN);     time.sleep(GAP)
print("DONE", flush=True)
