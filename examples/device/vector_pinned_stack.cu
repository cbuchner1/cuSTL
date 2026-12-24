// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Pinned-stack variant of the vector example. This target opts out of
// system-scope container locking and uses device-scope atomics
// (CU_STL_DEVICE_SCOPE_LOCKS=1), so the kernel can call device-callable vector
// methods directly on the automatic local that lives on the cu_managed_main
// pinned stack. The host creates and resizes the vector before the kernel and
// reads it only after device synchronization.
//
// Caveat: device-scope locks are coherent only within one device. They are not
// safe for concurrent host/device access or multi-device access. Zero-copy
// host-stack access is also significantly slower than managed or device
// memory. Keep pinned-stack objects small and avoid hot loops.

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
    // The vector object itself is on the pinned-stack worker. Device-scope
    // locks let the kernel use its methods without touching system-scope
    // atomics.
    cu_stl::vector<int> values;
    values.resize(8);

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
