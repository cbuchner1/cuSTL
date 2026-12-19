// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Pinned-stack variant of the vector example. The vector object is an
// automatic local on the cu_managed_main pinned stack, but the kernel receives
// only the host-acquired pointers into its managed element buffer. Device-side
// vector member calls acquire a system-scoped lock, and device atomics to
// mapped host memory are not supported on all devices. The vector is created
// and resized on the host, then its elements are initialized and modified by a
// block-scope device kernel.
//
// Caveat: zero-copy host-stack access is significantly slower than managed or
// device memory. Keep pinned-stack objects small and avoid hot loops.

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

#include <cstddef>
#include <cstdio>

namespace cg = cooperative_groups;

struct increment
{
  __device__ void operator()(int& value) const
  {
    ++value;
  }
};

__global__ void initialize_and_increment(int* first, int* last)
{
  auto block = cg::this_thread_block();
  auto policy = cu_stl::execution::device(block);
  cu_stl::iota(policy, first, last, 0);
  cu_stl::for_each(policy, first, last, increment{});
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
    // Automatic local on the pinned-stack worker. Its metadata and lock are
    // not touched by the kernel; only the managed element buffer is.
    cu_stl::vector<int> values;
    values.resize(8);
    int* first = values.data();
    int* last = first + values.size();

    cudaError_t error = cu_stl::launch<cu_stl::execution::block_scope>(
        initialize_and_increment, dim3(1), dim3(8), first, last);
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
