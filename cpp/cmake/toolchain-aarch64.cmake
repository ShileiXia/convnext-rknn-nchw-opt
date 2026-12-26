# Standard aarch64 Linux cross-compilation toolchain template.
# Usage:
#   cmake -S cpp -B cpp/build_arm64 \
#     -DCMAKE_TOOLCHAIN_FILE=cpp/cmake/toolchain-aarch64.cmake \
#     -DUSE_RKNN_MOCK=OFF \
#     -DRKNN_SDK_DIR=/path/to/rknn-toolkit2/rknpu2/runtime/Linux/librknn_api

set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)

set(TOOLCHAIN_PREFIX aarch64-linux-gnu)
set(CMAKE_C_COMPILER   ${TOOLCHAIN_PREFIX}-gcc)
set(CMAKE_CXX_COMPILER ${TOOLCHAIN_PREFIX}-g++)

set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
