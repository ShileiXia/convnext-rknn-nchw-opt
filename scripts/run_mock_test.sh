#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CPP_DIR="${REPO_ROOT}/cpp"
BUILD_DIR="${CPP_DIR}/build_mock"

echo "[1/3] Configuring CMake (USE_RKNN_MOCK=ON, Release)..."
cmake -S "${CPP_DIR}" -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DUSE_RKNN_MOCK=ON \
  -DBUILD_TESTS=ON

echo "[2/3] Building targets..."
cmake --build "${BUILD_DIR}" -j"$(nproc 2>/dev/null || echo 4)"

echo "[3/3] Running C++17 unit tests and mock benchmark..."
ctest --test-dir "${BUILD_DIR}" --output-on-failure
"${BUILD_DIR}/rknn_pool_bench" --mode pool --workers 3 --batch-tasks 4 --iterations 24
"${BUILD_DIR}/rknn_pool_bench" --mode single --batch-tasks 4 --iterations 12

echo "All mock verification steps completed successfully."
