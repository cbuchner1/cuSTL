// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner
// Batched segmented sieve: one single-thread policy per small segment.

#include <cu_managed/host.hpp>
#include <cu_managed/object.cuh>
#include "sieve_common.hpp"
#include <cu_stl/algorithm>
#include <cu_stl/cooperative>
#include <cu_stl/execution>
#include <cu_stl/numeric>
#include <cu_stl/vector>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdio>

constexpr int segment_size = 128;
constexpr int segment_count = 1024;
constexpr int total = segment_size * segment_count;

__global__ void sieve_segments(cu_stl::vector<int>* segments,
                               const int* primes, int prime_count,
                               cu_stl::vector<int>* counts)
{
  const int segment = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if(segment >= segment_count)
    return;
  cu_stl::execution::device_single_thread policy;
  auto first = segments->begin() + segment * segment_size;
  auto last = first + segment_size;
  cu_stl::iota(policy, first, last, 2 + segment * segment_size);
  auto end = cu_stl::remove_if(
      policy, first, last, is_composite{primes, prime_count});
  (*counts)[segment] = static_cast<int>(end - first);
}

int main()
{
  if(!cu_managed::host::available())
  {
    std::printf("cuSTL example requires a CUDA device with managed memory\n");
    return 0;
  }
  cu_managed::host::initHeap();
  bool ok = true;
  {
    auto segments = cu_managed::make_host_unique<cu_stl::vector<int>>();
    auto counts = cu_managed::make_host_unique<cu_stl::vector<int>>();
    auto base = cu_managed::make_host_unique<cu_stl::vector<int>>();
    segments->resize(total);
    counts->resize(segment_count);
    make_base_primes(*base, total + 1);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    cudaError_t error = cu_stl::launch<cu_stl::execution::block_scope>(
        sieve_segments, dim3(4), dim3(256), segments.get(), base->data(),
        static_cast<int>(base->size()), counts.get());
    cudaEventRecord(stop);
    if(error == cudaSuccess)
      error = cudaEventSynchronize(stop);
    float milliseconds = 0.0f;
    cudaEventElapsedTime(&milliseconds, start, stop);
    if(error == cudaSuccess)
    {
      const int total_primes = cu_stl::reduce(counts->begin(), counts->end(), 0);
      std::printf("primes up to %d: %d; first:", total + 1, total_primes);
      for(int index = 0; index < 5; ++index)
        std::printf(" %d", (*segments)[index]);
      std::printf(" in %.3f ms\n", milliseconds);
    }
    else
      std::fprintf(stderr, "launch failed: %s\n", cudaGetErrorString(error));
    ok = error == cudaSuccess;
  }
  cu_managed::host::destroyHeap();
  return ok ? 0 : 1;
}
