FROM nvidia/cuda:13.2.1-base-ubuntu24.04
ENV DEBIAN_FRONTEND=noninteractive VLLM_TARGET_DEVICE=cuda VLLM_MAIN_CUDA_VERSION=13.2 VLLM_USE_PRECOMPILED=1 SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0+gb10 PATH=/opt/venv/bin:$PATH PIP_DEFAULT_TIMEOUT=180
RUN apt-get update && apt-get install -y --no-install-recommends python3-venv python3-dev build-essential git curl ca-certificates libnuma1 libgomp1 libgl1 libglib2.0-0 libibverbs1 libsndfile1 && python3 -m venv /opt/venv && pip install -U pip
WORKDIR /opt/nano
COPY requirements/ requirements/
RUN --mount=type=cache,target=/root/.cache/pip pip install --extra-index-url https://download.pytorch.org/whl/cu132 -r requirements/build/cuda.txt -r requirements/cuda.txt
COPY . .
ARG WHEEL
RUN --mount=type=cache,target=/root/.cache/pip VLLM_PRECOMPILED_WHEEL_LOCATION="$WHEEL" pip install --no-build-isolation --no-deps -e . && python -c "from importlib.util import find_spec; assert find_spec('vllm._C_stable_libtorch'), 'Missing CUDA extension in ARM64 wheel'"
RUN set -eu; command -v ninja; compiler="$(find /opt/venv -name nvcc -type f -print -quit)"; \
    if [ -n "$compiler" ]; then ln -s "$(dirname "$(dirname "$compiler")")" /opt/nano-cuda; else ln -s /usr/local/cuda /opt/nano-cuda; fi
ENV PATH=/opt/nano-cuda/bin:$PATH
# Pip CUDA 13 uses lib/ while FlashInfer links against lib64/.
ENV LIBRARY_PATH=/opt/nano-link
RUN set -eu; mkdir -p "$LIBRARY_PATH"; \
    runtime="$(find -L /opt/nano-cuda /usr/local/cuda /opt/venv -name 'libcudart.so.13*' -type f -print -quit)"; \
    test -n "$runtime"; echo "CUDA runtime: $runtime"; \
    ln -s "$runtime" "$LIBRARY_PATH/libcudart.so"; \
    echo 'extern "C" int cudaRuntimeGetVersion(int*); int main(){int v;return cudaRuntimeGetVersion(&v);}' | c++ -x c++ - -lcudart -o /tmp/check-cudart; \
    rm /tmp/check-cudart
ENTRYPOINT ["vllm","serve"]
