// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner
// Batched gradebook: one 8-lane tile per cohort, four cohorts per block.
#include <cu_managed/host.hpp>
#include <cu_managed/object.cuh>
#include <cooperative_groups.h>
#include <cu_stl/algorithm>
#include <cu_stl/cooperative>
#include <cu_stl/execution>
#include <cu_stl/numeric>
#include <cu_stl/vector>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdio>
namespace cg = cooperative_groups;
struct stats
{
  int total;
  int best;
  int lowest;
  int passed;
};
constexpr int tile_size = 8;
constexpr int cohort_size = 128;
constexpr int cohorts_per_block = 4;
constexpr int cohort_count = 512;
constexpr int block_count = cohort_count / cohorts_per_block;
__global__ void score_cohorts(cu_stl::vector<int>* scores,
                              cu_stl::vector<int>* sorted,
                              cu_stl::vector<stats>* results, int* scratch)
{
  auto block = cg::this_thread_block();
  auto tile = cg::tiled_partition<tile_size>(block);
  const int tile_in_block = static_cast<int>(block.thread_rank()) / tile_size;
  const int cohort = static_cast<int>(blockIdx.x) * cohorts_per_block +
                     tile_in_block;
  if(cohort >= cohort_count)
    return;
  auto policy = cu_stl::execution::device_scratch(
      tile, scratch + cohort * cohort_size, cohort_size * sizeof(int));
  auto first = scores->begin() + cohort * cohort_size;
  auto last = first + cohort_size;
  auto sorted_first = sorted->begin() + cohort * cohort_size;
  cu_stl::copy(policy, first, last, sorted_first);
  cu_stl::sort(policy, sorted_first, sorted_first + cohort_size);
  const int total = cu_stl::reduce(policy, first, last, 0);
  const int best = *cu_stl::max_element(policy, first, last);
  const int lowest = *cu_stl::min_element(policy, first, last);
  const int passed = static_cast<int>(cu_stl::count_if(
      policy, first, last, [](int score) { return score >= 60; }));
  (*results)[cohort] = stats{total, best, lowest, passed};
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
    auto scores = cu_managed::make_host_unique<cu_stl::vector<int>>();
    auto sorted = cu_managed::make_host_unique<cu_stl::vector<int>>();
    auto scratch = cu_managed::make_host_unique<cu_stl::vector<int>>();
    auto results = cu_managed::make_host_unique<cu_stl::vector<stats>>();
    scores->resize(static_cast<std::size_t>(cohort_count) * cohort_size);
    sorted->resize(scores->size());
    scratch->resize(scores->size());
    results->resize(cohort_count);
    for(std::size_t index = 0; index < scores->size(); ++index)
      (*scores)[index] = static_cast<int>((index * 37 + 11) % 101);
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    cudaError_t error = cu_stl::launch<cu_stl::execution::block_scope>(
        score_cohorts, dim3(block_count), dim3(32), scores.get(), sorted.get(),
        results.get(), scratch->data());
    cudaEventRecord(stop);
    if(error == cudaSuccess)
      error = cudaEventSynchronize(stop);
    float milliseconds = 0.0f;
    cudaEventElapsedTime(&milliseconds, start, stop);
    const stats& first = (*results)[0];
    if(error == cudaSuccess)
      std::printf("%d cohorts of %d (%d tiles/block): first average=%.2f "
                  "best=%d lowest=%d passed=%d in %.3f ms\n",
                  cohort_count, cohort_size, cohorts_per_block,
                  static_cast<double>(first.total) / cohort_size,
                  first.best, first.lowest, first.passed, milliseconds);
    else
      std::fprintf(stderr, "launch failed: %s\n", cudaGetErrorString(error));
    ok = error == cudaSuccess;
  }
  cu_managed::host::destroyHeap();
  return ok ? 0 : 1;
}
