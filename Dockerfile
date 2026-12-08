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

# ROCm profiling tools
# Includes ROCm Compute Profiler and ROCm Systems Profiler.
# Install only after confirming compatibility with the base image's ROCm version.
ARG INSTALL_ROCM_PROFILERS=0

RUN if [ "$INSTALL_ROCM_PROFILERS" = "1" ]; then \
        python -m pip install --no-cache-dir \
            --index-url https://stable.repo.amd.com/rocm/whl-next/ \
            "rocm[profiler]==10.0.0"; \
    fi

# Validate the ATOM + vLLM environment.
RUN set -eux; \
    python -m pip check || echo 'pip check reported dependency issues'; \
    python -c "import torch; print('PyTorch:', torch.__version__); print('HIP:', torch.version.hip)"; \
    python -c "import vllm; print('vLLM:', vllm.__version__)"; \
    python -c "import atom; print('ATOM:', atom.__file__)"; \
    hf --version; \
    echo "Checking ROCm profiling tools"; \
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
