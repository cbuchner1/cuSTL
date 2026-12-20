// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner
// Group-policy filtering of exam scores: drop absences, split pass/fail and
// create a reversed copy. All outputs and scratch storage are preallocated.
#include <cu_managed/host.hpp>
#include <cu_managed/object.cuh>
#include <cooperative_groups.h>
#include <cu_stl/algorithm>
#include <cu_stl/cooperative>
#include <cu_stl/execution>
#include <cu_stl/vector>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdio>
namespace cg = cooperative_groups;
struct is_passing
{
  __device__ bool operator()(int score) const { return score >= 60; }
};
__global__ void process_scores(
    cu_stl::vector<int>* scores, int count, cu_stl::vector<int>* present,
    cu_stl::vector<int>* passing, cu_stl::vector<int>* failing,
    cu_stl::vector<int>* reversed, int* results, void* scratch,
    std::size_t scratch_bytes)
{
  auto block = cg::this_thread_block();
  auto policy = cu_stl::execution::device_scratch(block, scratch, scratch_bytes);
  auto present_end = cu_stl::remove_copy(
      policy, scores->begin(), scores->begin() + count, present->begin(), -1);
  auto split = cu_stl::partition_copy(
      policy, present->begin(), present_end, passing->begin(), failing->begin(),
      is_passing{});
  auto reversed_end = cu_stl::reverse_copy(
      policy, present->begin(), present_end, reversed->begin());
  if(block.thread_rank() == 0U)
  {
    results[0] = static_cast<int>(present_end - present->begin());
    results[1] = static_cast<int>(split.first - passing->begin());
    results[2] = static_cast<int>(split.second - failing->begin());
    results[3] = static_cast<int>(reversed_end - reversed->begin());
  }
}
int main()
{
  if(!cu_managed::host::available())
  {
    std::printf("cuSTL example requires a CUDA device with managed memory\n");
    return 0;
  }
  cu_managed::host::initHeap(); bool ok = true;
  {
    auto scores = cu_managed::make_host_unique<cu_stl::vector<int>>();
    auto present = cu_managed::make_host_unique<cu_stl::vector<int>>();
    auto passing = cu_managed::make_host_unique<cu_stl::vector<int>>();
    auto failing = cu_managed::make_host_unique<cu_stl::vector<int>>();
    auto reversed = cu_managed::make_host_unique<cu_stl::vector<int>>();
    auto results = cu_managed::make_host_unique<cu_stl::vector<int>>();
    auto scratch = cu_managed::make_host_unique<cu_stl::vector<unsigned char>>();
    constexpr int count = 8;
    const int input[count] = {72, -1, 58, 90, 66, -1, 35, 100};
    scores->resize(count);
    present->resize(count);
    passing->resize(count);
    failing->resize(count);
    reversed->resize(count);
    results->resize(4);
    scratch->resize(4096);
    for(int index = 0; index < count; ++index)
      (*scores)[index] = input[index];
    cudaError_t error = cu_stl::launch<cu_stl::execution::block_scope>(
        process_scores, dim3(1), dim3(32), scores.get(), count, present.get(),
        passing.get(), failing.get(), reversed.get(), results->data(),
        scratch->data(), scratch->size());
    if(error == cudaSuccess)
      error = cudaDeviceSynchronize();
    if(error != cudaSuccess)
    {
      std::fprintf(stderr, "kernel failed: %s\n", cudaGetErrorString(error));
      ok = false;
    }
    else
    {
      auto print_values = [](const char* label,
                             const cu_stl::vector<int>& values, int length) {
        std::printf("%s (%d):", label, length);
        for(int index = 0; index < length; ++index)
          std::printf(" %d", values[index]);
        std::printf("\n");
      };
      print_values("present", *present, (*results)[0]);
      print_values("passing", *passing, (*results)[1]);
      print_values("failing", *failing, (*results)[2]);
      print_values("reversed", *reversed, (*results)[3]);
    }
  }
  cu_managed::host::destroyHeap();
  return ok ? 0 : 1;
}
