// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Pinned-stack variant of the vector example. The vector object itself is an
// automatic local on the cu_managed_main pinned stack, so the kernel accesses
// its metadata and lock through zero-copy mapped host memory. The element
// buffer remains managed heap storage.
//
// Caveat: zero-copy access is significantly slower than managed or device
// memory. Keep zero-copy objects small and avoid using them in hot loops.

#define CU_MANAGED_MAIN
#include <cu_managed/main.cuh>

#include <cu_managed/host.hpp>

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
    cu_stl::iota(values.begin(), values.end(), 0);

    add_one<<<1, 8>>>(&values);
    cudaError_t error = cudaGetLastError();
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
