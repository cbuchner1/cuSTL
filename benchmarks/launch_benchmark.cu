// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Compare the raw-shape launch helpers with their prepared-launch path.
// This benchmark is launch-bound and measures host-side launch overhead.

#include <cu_stl/cooperative>

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace
{
  __global__ void launch_benchmark_kernel(int* output, int value)
  {
    if(blockIdx.x == 0 && threadIdx.x == 0)
      output[0] = value;
  }

  template<class Launch>
  cudaError_t time_launches(
      const Launch& launch,
      cudaStream_t stream,
      int iterations,
      double& nanoseconds)
  {
    for(int i = 0; i < 100; ++i)
    {
      const cudaError_t error = launch(i);
      if(error != cudaSuccess)
        return error;
    }
    cudaError_t error = cudaStreamSynchronize(stream);
    if(error != cudaSuccess)
      return error;

    const auto start = std::chrono::steady_clock::now();
    for(int i = 0; i < iterations; ++i)
    {
      error = launch(i);
      if(error != cudaSuccess)
        return error;
    }
    const auto stop = std::chrono::steady_clock::now();
    error = cudaStreamSynchronize(stream);
    if(error != cudaSuccess)
      return error;

    nanoseconds =
        std::chrono::duration<double, std::nano>(stop - start).count() /
        static_cast<double>(iterations);
    return cudaSuccess;
  }

  template<class Scope>
  bool run_scope(const char* name, int iterations, int* output,
                 cudaStream_t stream)
  {
    const dim3 grid(1, 1, 1);
    const dim3 block(32, 1, 1);

    cu_launch::PreparedLaunch prepared;
    cudaError_t error =
        cu_stl::prepare_launch<Scope>(
            launch_benchmark_kernel, grid, block, 0, prepared);
    if(error != cudaSuccess)
    {
      std::fprintf(stderr, "%s prepare failed: %s\n", name,
                   cudaGetErrorString(error));
      return false;
    }

    const auto standardLaunch = [&](int value) {
      return cu_stl::launch_ex<Scope>(
          launch_benchmark_kernel, grid, block, stream, 0, output, value);
    };
    const auto preparedLaunch = [&](int value) {
      return cu_stl::launch_ex<Scope>(
          launch_benchmark_kernel, prepared, stream, output, value);
    };

    std::array<double, 3> standard{};
    std::array<double, 3> preparedNs{};
    for(int round = 0; round < 3; ++round)
    {
      error = time_launches(
          standardLaunch, stream, iterations, standard[round]);
      if(error != cudaSuccess)
      {
        std::fprintf(stderr, "%s standard launch failed: %s\n", name,
                     cudaGetErrorString(error));
        return false;
      }
      error = time_launches(
          preparedLaunch, stream, iterations, preparedNs[round]);
      if(error != cudaSuccess)
      {
        std::fprintf(stderr, "%s prepared launch failed: %s\n", name,
                     cudaGetErrorString(error));
        return false;
      }
    }

    std::sort(standard.begin(), standard.end());
    std::sort(preparedNs.begin(), preparedNs.end());
    const double standardMedian = standard[1];
    const double preparedMedian = preparedNs[1];
    std::printf("custl_launch_%s_standard_ns=%.2f\n", name, standardMedian);
    std::printf("custl_launch_%s_prepared_ns=%.2f\n", name, preparedMedian);
    std::printf("custl_launch_%s_speedup=%.3f\n", name,
                standardMedian / preparedMedian);
    return true;
  }
} // namespace

int main(int argc, char** argv)
{
  const int iterations = argc > 1 ? std::atoi(argv[1]) : 50000;
  if(iterations <= 0)
  {
    std::fprintf(stderr, "iterations must be positive\n");
    return 2;
  }

  int* output = nullptr;
  if(cudaMalloc(&output, sizeof(int)) != cudaSuccess)
    return 3;
  cudaStream_t stream = nullptr;
  if(cudaStreamCreate(&stream) != cudaSuccess)
  {
    cudaFree(output);
    return 4;
  }

  const bool ok =
      run_scope<cu_stl::execution::block_scope>(
          "block", iterations, output, stream) &&
      run_scope<cu_stl::execution::tile_scope<8>>(
          "tile", iterations, output, stream) &&
      run_scope<cu_stl::execution::thread_scope>(
          "thread", iterations, output, stream) &&
      run_scope<cu_stl::execution::coalesced_scope>(
          "coalesced", iterations, output, stream) &&
      run_scope<cu_stl::execution::grid_scope>(
          "grid", iterations, output, stream);

  cudaStreamDestroy(stream);
  cudaFree(output);
  return ok ? 0 : 1;
}
