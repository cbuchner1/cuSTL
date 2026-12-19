// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Minimal cuSTL example: a managed vector initialized with cu_stl::iota on the
// host and modified by a CUDA kernel through the same container object.

#include <cu_managed/host.hpp>
#include <cu_managed/object.cuh>

#include <cu_stl/algorithm>
#include <cu_stl/vector>

#include <cuda_runtime.h>

#include <cstdio>

__global__ void add_one(cu_stl::vector<int>* values)
{
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if(static_cast<std::size_t>(index) < values->size())
    (*values)[static_cast<std::size_t>(index)] += 1;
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
    cu_stl::iota(values->begin(), values->end(), 0);

    add_one<<<1, 8>>>(values.get());
    if(cudaDeviceSynchronize() != cudaSuccess)
    {
      std::fprintf(stderr, "kernel failed: %s\n",
                   cudaGetErrorString(cudaGetLastError()));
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
