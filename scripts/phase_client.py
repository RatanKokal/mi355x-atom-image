"""Online isolated phases against a running OpenAI-compatible server (any arm).
For each concurrency: a prefill-only phase (IN_LEN in / 1 out) and an e2e phase (IN_LEN in / OUT_LEN out).
All N=conc requests of a phase are fired at once and awaited together; start/end are logged with time.monotonic_ns()
(same clock the analyzer maps onto rocprofv3 timestamps). Prompts are random token ids (seeded -> identical for every arm).
Env: BASE_URL, SERVED_NAME, CONCURRENCIES, INPUT_LEN, OUTPUT_LEN, GAP, PHASE_LOG, SEED"""
import asyncio, json, os, random, sys, time, urllib.request
import aiohttp
BASE = os.environ.get("BASE_URL", f"http://localhost:{os.environ.get('PORT', '8000')}")
MODEL = os.environ.get("SERVED_NAME", "gpt-oss-120b")
CONCS = [int(x) for x in os.environ.get("CONCURRENCIES", "1 4 8 16 32 64 128 256").split()]
IN_LEN, OUT_LEN = int(os.environ.get("INPUT_LEN", 8192)), int(os.environ.get("OUTPUT_LEN", 1024))
GAP = float(os.environ.get("GAP", "5"))
OUT = os.environ["PHASE_LOG"]
rnd = random.Random(int(os.environ.get("SEED", "0")))
log = open(OUT, "a")

def prompts(n): return [[rnd.randrange(1000, 50000) for _ in range(IN_LEN)] for _ in range(n)]

async def one(sess, ids, outlen):
    body = dict(model=MODEL, prompt=ids, max_tokens=outlen, temperature=0, ignore_eos=True, stream=False)
    async with sess.post(BASE + "/v1/completions", json=body) as r:
        j = await r.json()
        if r.status != 200: raise RuntimeError(f"HTTP {r.status}: {str(j)[:300]}")
        return j["usage"]["completion_tokens"]

async def phase(sess, name, conc, outlen):
    ps = prompts(conc)
    t0 = time.monotonic_ns()
    got = await asyncio.gather(*[one(sess, p, outlen) for p in ps])
    t1 = time.monotonic_ns()
    if any(g != outlen for g in got): print(f"WARNING {name} c={conc}: completion_tokens {sorted(set(got))} != {outlen}", flush=True)
    rec = dict(phase=name, conc=conc, in_len=IN_LEN, out_len=outlen, start_ns=t0, end_ns=t1, secs=(t1 - t0) / 1e9, mode="server")
    log.write(json.dumps(rec) + "\n"); log.flush(); print("PHASE", rec, flush=True)

async def main():
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), timeout=aiohttp.ClientTimeout(total=None)) as sess:
        await phase(sess, "warmup", 4, 16); await asyncio.sleep(GAP)
        for c in CONCS:
            await phase(sess, "prefill", c, 1);       await asyncio.sleep(GAP)
            await phase(sess, "e2e", c, OUT_LEN);     await asyncio.sleep(GAP)
    print("DONE", flush=True)
asyncio.run(main())
