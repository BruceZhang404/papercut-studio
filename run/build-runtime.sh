#!/usr/bin/env bash
# Rebuild the Linux runtime shipped under run/: the CUDA sd-cli and the Go launcher.
#
# The sd-cli binary must be compiled for the compute capability of the GPUs on
# this machine. A mirror/copy of the directory on a different GPU model needs
# this step (e.g. the bundled binary was built for sm_89 / RTX 4090 only, which
# fails with "no kernel image is available" on sm_86 / RTX 3090).
#
# Usage:  bash run/build-runtime.sh
# Requirements: CUDA toolkit (nvcc), cmake, a C++ compiler, Go 1.22+, git submodules
# for src/stable-diffusion.cpp/thirdparty.
set -euo pipefail

RUN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$RUN_DIR/.." && pwd)"
SD_DIR="$ROOT_DIR/src/stable-diffusion.cpp"
GO="${GO:-$(command -v go || true)}"
[ -n "$GO" ] || GO=/usr/local/go/bin/go

echo "[1/3] Detecting GPU architectures ..."
if command -v nvidia-smi >/dev/null 2>&1; then
  ARCHS="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader \
    | tr -d ' ' | sed 's/\.//' | sort -u | paste -sd';' -)"
else
  ARCHS=""
fi
if [ -z "$ARCHS" ]; then
  echo "No NVIDIA GPU detected; keeping the default CMake CUDA architectures." >&2
  cmake_arch=()
else
  echo "CUDA architectures: $ARCHS"
  cmake_arch=(-DCMAKE_CUDA_ARCHITECTURES="$ARCHS")
fi

echo "[2/3] Building sd-cli (CUDA) ..."
cmake -S "$SD_DIR" -B "$SD_DIR/build" -DCMAKE_BUILD_TYPE=Release -DSD_CUDA=ON "${cmake_arch[@]}"
cmake --build "$SD_DIR/build" --target sd-cli -j "$(nproc)"
mkdir -p "$RUN_DIR/cuda"
install -m 0755 "$SD_DIR/build/bin/sd-cli" "$RUN_DIR/cuda/sd-cli"
# run/cpu is a convenience alias for the sd-cli binary; the launcher passes
# --backend cpu in CPU mode so the GPU is not used.
ln -sfn cuda "$RUN_DIR/cpu"

echo "[3/3] Building the JianChun launcher with $("$GO" version) ..."
(cd "$RUN_DIR" && CGO_ENABLED=0 "$GO" build -o JianChun.new start.go && mv -f JianChun.new JianChun)

echo "Done. Start the app with:  cd run && ./JianChun"
