// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner
// Batched segmented sieve: one cooperative grid for one large segment.

#include <cu_managed/host.hpp>
#include <cu_managed/object.cuh>
#include <cooperative_groups.h>
#include "sieve_common.hpp"
#include <cu_stl/algorithm>
#include <cu_stl/cooperative>
#include <cu_stl/execution>
#include <cu_stl/numeric>
#include <cu_stl/vector>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdio>
namespace cg = cooperative_groups;
constexpr int segment_size = 131072;
constexpr int scratch_words = segment_size + 512;
__global__ void sieve_segments(cu_stl::vector<int>* segments,
                               const int* primes, int prime_count,
                               cu_stl::vector<int>* counts, int* scratch)
{
  auto grid = cg::this_grid();
  auto policy = cu_stl::execution::device_scratch(
      grid, scratch, scratch_words * sizeof(int));
  auto first = segments->begin();
  auto last = first + segment_size;
  cu_stl::iota(policy, first, last, 2);
  auto end = cu_stl::remove_if(
      policy, first, last, is_composite{primes, prime_count});
  (*counts)[0] = static_cast<int>(end - first);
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
    auto scratch = cu_managed::make_host_unique<cu_stl::vector<int>>();
    auto base = cu_managed::make_host_unique<cu_stl::vector<int>>();
    segments->resize(segment_size);
    counts->resize(1);
    scratch->resize(scratch_words);
    make_base_primes(*base, segment_size + 1);
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    cudaError_t error = cu_stl::launch<cu_stl::execution::grid_scope>(
        sieve_segments, dim3(2), dim3(64), segments.get(), base->data(),
        static_cast<int>(base->size()), counts.get(), scratch->data());
    cudaEventRecord(stop);
    if(error == cudaSuccess)
      error = cudaEventSynchronize(stop);
    float milliseconds = 0.0f;
    cudaEventElapsedTime(&milliseconds, start, stop);
    if(error == cudaSuccess)
    {
      std::printf("1 grid, segment %d: %d primes; first:", segment_size,
                  (*counts)[0]);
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
