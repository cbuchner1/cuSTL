# SPDX-License-Identifier: MIT
#
# Copyright (C) 2026 Christian Buchner

find_package(Threads REQUIRED)

include(FetchContent)
FetchContent_Declare(
  googlebenchmark
  URL https://github.com/google/benchmark/archive/refs/tags/v1.10.0.zip
  URL_HASH SHA256=9e0724363f7730333b9b75999443e5d15127a7eb7ff7071a1c32fc119da6b08e
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googlebenchmark)

add_executable(custl_benchmark benchmark_containers.cpp benchmark_main.cpp)
target_link_libraries(custl_benchmark PRIVATE
  cu_stl::cu_stl
  benchmark::benchmark
  Threads::Threads)
cu_stl_configure(custl_benchmark ${CU_STL_HEAP_PARAMETERS})

add_executable(custl_launch_benchmark launch_benchmark.cu)
target_link_libraries(custl_launch_benchmark PRIVATE
  cu_stl::cu_stl
  Threads::Threads)
cu_stl_configure(custl_launch_benchmark ${CU_STL_HEAP_PARAMETERS})
