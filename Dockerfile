FROM rocm/atom-dev:vllm-v0.31.0-nightly_20261207

USER root

ENV DEBIAN_FRONTEND=noninteractive \
    HF_HOME=/workspace/.cache/huggingface \
    HF_HUB_CACHE=/workspace/.cache/huggingface/hub \
    PYTHONUNBUFFERED=1

# Basic utilities
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    wget \
    curl \
    vim \
    htop \
    tmux \
    pciutils \
    python3-venv \
    unzip \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face CLI
RUN python -m pip install --no-cache-dir huggingface_hub

# AWS CLI v2 (results upload; credentials are passed as env vars at run time, never baked in)
RUN curl -fsSL https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip -o /tmp/awscliv2.zip \
    && unzip -q /tmp/awscliv2.zip -d /tmp && /tmp/aws/install \
    && rm -rf /tmp/aws /tmp/awscliv2.zip && aws --version

# pandas is used by analyze_trace.py to stream very large kernel traces (no-op if already present)
RUN python -c "import pandas" 2>/dev/null || python -m pip install --no-cache-dir pandas

# ROCm profiling tools: use the ones that ship with the base image (/opt/rocm/bin: rocprofv3, rocprof-compute, rocprof-sys-*),
# which match its ROCm runtime. Do NOT pip-install `rocm[profiler]` (ROCm 10): it adds a second HIP runtime (rocm_sdk /
# _rocm_sdk_core) that Triton prefers over the one torch loaded from /opt/rocm, so Triton's driver init fails
# ("TheRock provides ..., but a different HIP runtime ... is already loaded") and no vLLM/ATOM server can start.
# It also shadows the matching rocprofv3 with a mismatched one.
ARG INSTALL_ROCM_PROFILERS=0
RUN if [ "$INSTALL_ROCM_PROFILERS" = "1" ]; then \
        echo "INSTALL_ROCM_PROFILERS=1 is unsupported on this base image (ROCm runtime mismatch); use the bundled profilers" >&2; exit 1; \
    fi

# Compatibility alias: the AITER in this image moved unified_attention to aiter.ops.triton.attention.unified_attention,
# but vLLM 0.31's native (plugin-disabled) AITER attention backend still imports aiter.ops.triton.unified_attention.
# Without it the `noatom` control cannot start. Re-export only; no vLLM/AITER code is edited. Skipped if the old path exists.
RUN set -eux; \
    AITER_DIR=$(python -c "import importlib.util as u; print(list(u.find_spec('aiter').submodule_search_locations)[0])"); \
    OLD="$AITER_DIR/ops/triton/unified_attention.py"; NEW="$AITER_DIR/ops/triton/attention/unified_attention.py"; \
    if [ ! -e "$OLD" ] && [ -e "$NEW" ]; then \
        echo 'from aiter.ops.triton.attention.unified_attention import unified_attention  # compat alias for vLLM 0.31' > "$OLD"; \
        echo "created compat alias $OLD"; \
    fi

# Validate the ATOM + vLLM environment.
RUN set -eux; \
    python -m pip check || echo 'pip check reported dependency issues'; \
    python -c "import torch; print('PyTorch:', torch.__version__); print('HIP:', torch.version.hip)"; \
    python -c "import vllm; print('vLLM:', vllm.__version__)"; \
    python -c "import atom; print('ATOM:', atom.__file__)"; \
    hf --version; \
    echo "Checking for a conflicting pip ROCm SDK"; \
    if python -c "import rocm_sdk" 2>/dev/null; then echo "ERROR: pip rocm_sdk present, conflicts with the base ROCm runtime" >&2; exit 1; fi; \
    echo "Checking ROCm profiling tools"; \
    command -v rocprofv3 >/dev/null || { echo "ERROR: rocprofv3 missing" >&2; exit 1; }; \
    case "$(command -v rocprofv3)" in /opt/rocm/*) ;; *) echo "ERROR: rocprofv3 is not the base image's ($(command -v rocprofv3))" >&2; exit 1;; esac; \
    for tool in \
        rocprofv3 \
        rocprof-compute \
        rocprof-sys-instrument \
        rocprof-sys-sample; \
    do \
        if command -v "$tool" >/dev/null 2>&1; then \
            echo "$tool: available"; \
        else \
            echo "$tool: not installed"; \
        fi; \
    done

COPY scripts/ /opt/scripts/
RUN chmod +x /opt/scripts/*.sh

WORKDIR /workspace

# Clear inherited entrypoint to start with a shell.
ENTRYPOINT []
CMD ["/bin/bash"]
