// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Verifies that device code from separate translation units is linked into the
// final executable. The kernel launches in this TU; the cuSTL device helper it
// calls is defined in device_link_a.cu.

#include <cu_managed/host.hpp>

#include <cu_stl/vector>

#include <gtest/gtest.h>

#include <cuda_runtime.h>

#include <cstdio>

extern __device__ int custl_device_vector_size(cu_stl::vector<int>* values);

__global__ void query_size(cu_stl::vector<int>* values, int* output)
{
  *output = custl_device_vector_size(values);
}

TEST(DeviceLink, CrossTranslationUnitDeviceFunction)
{
  if(!cu_managed::host::heapInitialized())
    GTEST_SKIP();

  int* output = nullptr;
  ASSERT_EQ(cudaMallocManaged(&output, sizeof(int)), cudaSuccess);
  *output = 0;

  // The container is device-visible because it is allocated with Object::new.
  cu_stl::vector<int>* values = new cu_stl::vector<int>();
  values->push_back(10);
  values->push_back(20);
  values->push_back(30);

  query_size<<<1, 1>>>(values, output);
  const cudaError_t error = cudaDeviceSynchronize();
  if(error != cudaSuccess)
    std::fprintf(stderr, "device-link kernel failed: %s\n",
                 cudaGetErrorString(error));
  ASSERT_EQ(error, cudaSuccess);
  EXPECT_EQ(*output, 3);

  delete values;
  cudaFree(output);
}
