# mi355x-atom-image

Docker image for AMD Instinct MI355X: `rocm/atom-dev:vllm-v0.31.0-nightly_20261207`
(vLLM 0.31 + ATOM plugin) plus HF CLI, rocprofv3 tools (`rocm[profiler]==10.0.0`) and the
benchmark/profiling scripts from `mi355x-vllm-image`.

Image: `ghcr.io/ratankokal/mi355x-atom:vllm0.31.0-atom-20261207-rocm10.0`
(Daytona needs an explicit tag, not `latest`).
