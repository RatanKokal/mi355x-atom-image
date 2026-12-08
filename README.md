# mi355x-atom-image

Docker image for AMD Instinct MI355X: `rocm/atom-dev:vllm-v0.31.0-nightly_20261207`
(vLLM 0.31 + ATOM plugin) plus HF CLI, AWS CLI v2 and the benchmark/profiling scripts. Profilers are the base image's own
ROCm 7.2.4 ones (`/opt/rocm/bin/rocprofv3`, `rocprof-compute`); the ROCm 10 pip profilers are NOT installed (they break Triton, see Dockerfile).

Image: `ghcr.io/ratankokal/mi355x-atom:vllm0.31.0-atom-20261207-rocm7.2.4`
(Daytona needs an explicit tag, not `latest`).

## Run order (all online, server-driven; same harness for every arm)
Arms: `noatom` (vLLM's own path, plugin disabled), `atom_vllm` (vLLM + ATOM plugin), `atom` (standalone ATOM server).
1. `bench:<arm>`    unprofiled throughput sweep, 8k/1k, concurrency 1..256 (`bench.sh`, `vllm bench serve`).
2. `isolated:<arm>` server under `rocprofv3 --kernel-trace`, `phase_client.py`: prefill-only and e2e phase per concurrency.
3. `fullrun:<arm>`  server under `rocprofv3 --kernel-trace`, the real `bench.sh` sweep at 1 16 64 256 (markers per level).
4. Kernel deep dive on the bottleneck kernels found in 2 and 3 (hardware counters / rocprof-compute) - added after those results exist.

`run_all.sh` runs the stages and, after each, uploads to `$S3_DEST` (`s3_push.sh` verifies byte totals; raw traces are only
deleted after a verified upload). AWS credentials are passed as env vars at run time, never stored in the image.
`analyze_trace.py` streams traces of any size and accepts multi-process trace directories.
Smoke-test items: plugin log line (`atom_vllm`), `vllm bench serve` against `atom`, token-id prompts and `ignore_eos` accepted by
`atom` for `phase_client.py`, rocprofv3 shutdown/flush for each arm, `vllm bench serve --help` default of `--request-rate` (expected `inf`).

## Known environment notes
- `noatom` (plugin disabled) uses vLLM's native AITER unified attention; the Dockerfile adds a re-export alias because this
  image's AITER moved the module. State this caveat when comparing against `noatom`.
- rocprofv3 1.1.0 is injected into the server process (there is no separate `rocprofv3` process). `profile_server.sh` therefore
  SIGINTs the server *and its children* so the engine process flushes its own trace; killing only the main process hangs
  ("rocprofv3 will wait for N children to exit") and loses the trace.
- Plugin-active check for `atom_vllm`: log lines "Register model GptOssForCausalLM to vLLM with ...ATOMMoEForCausalLM" and
  "Construct ATOM model GptOssForCausalLM for vLLM plugin mode".
