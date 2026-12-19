// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner
// Concurrency example: 1024 CUDA threads across four blocks call push_back
// concurrently on one host-allocated vector. The host then sorts and verifies
// the complete range.
#include <cu_managed/host.hpp>
#include <cu_managed/object.cuh>
#include <cu_stl/algorithm>
#include <cu_stl/cooperative>
#include <cu_stl/execution>
#include <cu_stl/vector>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdio>
constexpr int block_count = 4;
constexpr int block_size = 256;
constexpr int thread_count = block_count * block_size;
__global__ void push_thread_index(cu_stl::vector<int>* values)
{
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  values->push_back(index);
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
    auto values = cu_managed::make_host_unique<cu_stl::vector<int>>();
    values->reserve(static_cast<std::size_t>(thread_count));
    cudaError_t error = cu_stl::launch<cu_stl::execution::block_scope>(
        push_thread_index, dim3(block_count), dim3(block_size), values.get());
    if(error == cudaSuccess)
      error = cudaDeviceSynchronize();
    if(error != cudaSuccess)
    {
      std::fprintf(stderr, "kernel failed: %s\n", cudaGetErrorString(error));
      ok = false;
    }
    else
    {
      cu_stl::sort(values->begin(), values->end());
      if(values->size() != static_cast<std::size_t>(thread_count))
      {
        std::fprintf(stderr, "expected %d values, got %zu\n", thread_count,
                     values->size());
        ok = false;
      }
      else
      {
        for(int expected = 0; expected < thread_count; ++expected)
        {
          if((*values)[static_cast<std::size_t>(expected)] != expected)
          {
            std::fprintf(stderr, "gap or duplicate at index %d (value %d)\n",
                         expected,
                         (*values)[static_cast<std::size_t>(expected)]);
            ok = false;
            break;
          }
        }
      }
      if(ok)
        std::printf("%d blocks x %d threads pushed; sorted range is 0..%d "
                    "with no gaps or duplicates\n",
                    block_count, block_size, thread_count - 1);
    }
  }
  cu_managed::host::destroyHeap();
  return ok ? 0 : 1;
}
