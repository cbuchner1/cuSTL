// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Pinned-stack variant of the vector example. The vector object itself is an
// automatic local on the cu_managed_main pinned stack, so the kernel accesses
// its metadata and lock through zero-copy mapped host memory. The element
// buffer remains managed heap storage. The vector is created and resized on
// the host, then initialized and modified by a block-scope device kernel.
//
// Caveat: zero-copy access is significantly slower than managed or device
// memory. Keep zero-copy objects small and avoid using them in hot loops.

#define CU_MANAGED_MAIN
#include <cu_managed/main.cuh>

#include <cu_managed/host.hpp>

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

int cu_managed_main(int, char**)
{
  if(!cu_managed::host::available())
  {
    std::printf("cuSTL example requires a CUDA device with managed memory\n");
    return 0;
  }

  cu_managed::host::initHeap();
  bool ok = true;
  {
    // Automatic local on the pinned-stack worker. Under UVA its address is a
    // valid device address.
    cu_stl::vector<int> values;
    values.resize(8);

    // One block of eight threads is the natural scope for eight elements.
    cudaError_t error = cu_stl::launch<cu_stl::execution::block_scope>(
        initialize_and_increment, dim3(1), dim3(8), &values);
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
      for(int value : values)
        std::printf(" %d", value);
      std::printf("\n");
    }
  }
  cu_managed::host::destroyHeap();
  return ok ? 0 : 1;
}
