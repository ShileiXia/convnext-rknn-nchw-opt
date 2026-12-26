cmake_minimum_required(VERSION 3.16)
project(convnext_rknn_worker_pool LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(USE_RKNN_MOCK "Build with lightweight in-memory RKNN Mock API (no board/SDK required)" ON)
option(BUILD_TESTS "Build standalone C++17 unit tests" ON)
set(RKNN_SDK_DIR "" CACHE PATH "Path to official rknn-toolkit2 runtime directory (include/ and lib/)")

find_package(Threads REQUIRED)

add_library(rknn_pool STATIC
    src/rknn_worker_pool.cpp
    src/sys_monitor.cpp
)

target_include_directories(rknn_pool PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(rknn_pool PUBLIC Threads::Threads)

if(USE_RKNN_MOCK)
    target_compile_definitions(rknn_pool PUBLIC USE_RKNN_MOCK=1)
    message(STATUS "RKNN backend: Mock API (host simulation mode)")
else()
    if(NOT RKNN_SDK_DIR)
        message(FATAL_ERROR "USE_RKNN_MOCK=OFF requires -DRKNN_SDK_DIR=/path/to/librknn_api")
    endif()
    find_path(RKNN_INCLUDE_DIR rknn_api.h
        HINTS "${RKNN_SDK_DIR}/include" "${RKNN_SDK_DIR}/aarch64/include"
        NO_CMAKE_FIND_ROOT_PATH
        REQUIRED
    )
    find_library(RKNN_RT_LIB NAMES rknnrt rknn_api
        HINTS "${RKNN_SDK_DIR}/lib" "${RKNN_SDK_DIR}/aarch64" "${RKNN_SDK_DIR}/Linux/librknn_api/aarch64"
        NO_CMAKE_FIND_ROOT_PATH
        REQUIRED
    )
    target_include_directories(rknn_pool PUBLIC "${RKNN_INCLUDE_DIR}")
    target_link_libraries(rknn_pool PUBLIC "${RKNN_RT_LIB}")
    target_compile_definitions(rknn_pool PUBLIC USE_RKNN_MOCK=0)
    message(STATUS "RKNN backend: Real SDK (${RKNN_RT_LIB})")
endif()

if(MSVC)
    target_compile_options(rknn_pool PRIVATE /W4)
else()
    target_compile_options(rknn_pool PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(rknn_pool_bench src/benchmark_main.cpp)
target_link_libraries(rknn_pool_bench PRIVATE rknn_pool)
if(NOT MSVC)
    target_compile_options(rknn_pool_bench PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(BUILD_TESTS)
    enable_testing()
    add_executable(test_worker_pool tests/test_worker_pool.cpp)
    target_link_libraries(test_worker_pool PRIVATE rknn_pool)
    if(NOT MSVC)
        target_compile_options(test_worker_pool PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME WorkerPoolUnitTests COMMAND test_worker_pool)
endif()
