# mi355x-atom-image

Docker image for AMD Instinct MI355X: `rocm/atom-dev:vllm-v0.31.0-nightly_20261207`
(vLLM 0.31 + ATOM plugin) plus HF CLI, rocprofv3 tools (`rocm[profiler]==10.0.0`) and the
benchmark/profiling scripts from `mi355x-vllm-image`.

Image: `ghcr.io/ratankokal/mi355x-atom:vllm0.31.0-atom-20261207-rocm10.0`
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
