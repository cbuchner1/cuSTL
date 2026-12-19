// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Minimal cuSTL example: a managed vector created and resized on the host,
// then initialized and modified by a block-scope device kernel.

#include <cu_managed/host.hpp>
#include <cu_managed/object.cuh>

#include <cooperative_groups.h>
#include <cu_stl/algorithm>
#include <cu_stl/cooperative>
#include <cu_stl/execution>
#include <cu_stl/numeric>
#include <cu_stl/vector>

#include <cuda_runtime.h>

#include <cstdio>

namespace cg = cooperative_groups;

struct increment
{
  __device__ void operator()(int& value) const
  {
    ++value;
  }
};

__global__ void initialize_and_increment(cu_stl::vector<int>* values)
{
  auto block = cg::this_thread_block();
  auto policy = cu_stl::execution::device(block);
  cu_stl::iota(policy, values->begin(), values->end(), 0);
  cu_stl::for_each(policy, values->begin(), values->end(), increment{});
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
    // The container object itself must be device-accessible when a kernel
    // receives a pointer to it. make_host_unique constructs it in the managed
    // heap and owns it; the device may use get() but does not own it.
    auto values = cu_managed::make_host_unique<cu_stl::vector<int>>();
    values->resize(8);

    // One block of eight threads is the natural scope for eight elements.
    cudaError_t error = cu_stl::launch<cu_stl::execution::block_scope>(
        initialize_and_increment, dim3(1), dim3(8), values.get());
    if(error == cudaSuccess)
      error = cudaDeviceSynchronize();
    if(error != cudaSuccess)
    {
      std::fprintf(stderr, "kernel failed: %s\n", cudaGetErrorString(error));
      ok = false;
    }
    else
    {
      std::printf("values:");
      for(int value : *values)
        std::printf(" %d", value);
      std::printf("\n");
    }
  }
  cu_managed::host::destroyHeap();
  return ok ? 0 : 1;
}
