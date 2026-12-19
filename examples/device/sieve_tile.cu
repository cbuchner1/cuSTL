// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner
// Batched segmented sieve: one 8-lane tile per segment, four segments per block.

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
constexpr int tile_size = 8;
constexpr int segment_size = 1024;
constexpr int segments_per_block = 4;
constexpr int segment_count = 128;
constexpr int total = segment_size * segment_count;
constexpr int scratch_words = segment_size + 512;
constexpr int block_count = segment_count / segments_per_block;
__global__ void sieve_segments(cu_stl::vector<int>* segments,
                               const int* primes, int prime_count,
                               cu_stl::vector<int>* counts, int* scratch)
{
  auto block = cg::this_thread_block();
  auto tile = cg::tiled_partition<tile_size>(block);
  const int segment_in_block =
      static_cast<int>(block.thread_rank()) / tile_size;
  const int segment = static_cast<int>(blockIdx.x) * segments_per_block +
                      segment_in_block;
  if(segment >= segment_count)
    return;
  auto policy = cu_stl::execution::device_scratch(
      tile, scratch + segment * scratch_words, scratch_words * sizeof(int));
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
    auto scratch = cu_managed::make_host_unique<cu_stl::vector<int>>();
    auto base = cu_managed::make_host_unique<cu_stl::vector<int>>();
    segments->resize(total);
    counts->resize(segment_count);
    scratch->resize(segment_count * scratch_words);
    make_base_primes(*base, total + 1);
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    cudaError_t error = cu_stl::launch<cu_stl::execution::block_scope>(
        sieve_segments, dim3(block_count), dim3(32), segments.get(),
        base->data(), static_cast<int>(base->size()), counts.get(),
        scratch->data());
    cudaEventRecord(stop);
    if(error == cudaSuccess)
      error = cudaEventSynchronize(stop);
    float milliseconds = 0.0f;
    cudaEventElapsedTime(&milliseconds, start, stop);
    if(error == cudaSuccess)
    {
      const int total_primes = cu_stl::reduce(counts->begin(), counts->end(), 0);
      std::printf("%d segments of %d: %d primes; first:", segment_count,
                  segment_size, total_primes);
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
