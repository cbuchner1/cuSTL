// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Targeted container tests for the pre-Volta warp-serialized lock regions.
// The same source is built with system-scope and device-scope container locks.
// Host/device concurrent access is only valid with the default system-scope
// locks and is compiled out of the device-scope variant.

#include <cu_managed/host.hpp>

#include <cu_stl/bitset>
#include <cu_stl/priority_queue>
#include <cu_stl/queue>
#include <cu_stl/stack>
#include <cu_stl/string>
#include <cu_stl/vector>

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdio>
#include <thread>

namespace
{
  bool managed_heap_available()
  {
    if(!cu_managed::host::heapInitialized())
    {
      std::fprintf(stderr, "skipping: no managed heap is active\n");
      return false;
    }
    return true;
  }

  bool synchronize(const char* what)
  {
    const cudaError_t error = cudaDeviceSynchronize();
    if(error != cudaSuccess)
    {
      std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(error));
      return false;
    }
    return true;
  }

  __device__ __noinline__ void divergent_push_a(cu_stl::vector<int>* values,
                                                int value)
  {
    values->push_back(value);
  }

  __device__ __noinline__ void divergent_push_b(cu_stl::vector<int>* values,
                                                int value)
  {
    values->push_back(value);
  }

  __global__ void divergent_push_kernel(cu_stl::vector<int>* values, int count)
  {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if(index >= count)
      return;
    if((index & 1) != 0)
      divergent_push_a(values, index);
    else
      divergent_push_b(values, index);
  }

  __global__ void early_return_kernel(cu_stl::vector<int>* values,
                                      cu_stl::string* text,
                                      unsigned int expected_size,
                                      unsigned int* errors,
                                      unsigned int count)
  {
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    if(index >= count)
      return;
    for(int repeat = 0; repeat < 4; ++repeat)
    {
      if(values->size() != expected_size)
        atomicAdd(errors, 1u);
      if(values->capacity() < expected_size)
        atomicAdd(errors, 1u);
      if(values->empty())
        atomicAdd(errors, 1u);
      values->resize(expected_size);
      values->shrink_to_fit();
      if(text->size() != expected_size)
        atomicAdd(errors, 1u);
      if(text->capacity() < expected_size)
        atomicAdd(errors, 1u);
      if(text->empty())
        atomicAdd(errors, 1u);
      text->resize(expected_size);
      text->shrink_to_fit();
    }
  }

  __global__ void swap_kernel(cu_stl::vector<int>* first,
                              cu_stl::vector<int>* second,
                              unsigned int count)
  {
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    if(index >= count)
      return;
    first->swap(*second);
  }

  __global__ void distinct_containers_kernel(int* results, unsigned int count)
  {
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    if(index >= count)
      return;
    cu_stl::vector<int> values;
    values.push_back(static_cast<int>(index));
    values.push_back(static_cast<int>(index) + 1);
    values.push_back(7);
    results[index] =
        static_cast<int>(values.size()) * 10000 + values[0] + values[1] +
        values[2];
  }

  __global__ void proxy_kernel(cu_stl::vector<bool>* flags,
                               cu_stl::bitset<256>* bits, unsigned int count)
  {
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    if(index >= count)
      return;
    (*flags)[index] = true;
    (*bits)[index] = true;
  }

  __global__ void adaptor_push_kernel(cu_stl::stack<int>* stack_values,
                                      cu_stl::queue<int>* queue_values,
                                      cu_stl::priority_queue<int>* priority_values,
                                      unsigned int count)
  {
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    if(index >= count)
      return;
    stack_values->push(static_cast<int>(index));
    queue_values->push(static_cast<int>(index));
    priority_values->push(static_cast<int>(index));
  }

  __global__ void adaptor_pop_kernel(cu_stl::stack<int>* stack_values,
                                     cu_stl::queue<int>* queue_values,
                                     cu_stl::priority_queue<int>* priority_values,
                                     unsigned int count)
  {
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    if(index >= count)
      return;
    stack_values->pop();
    queue_values->pop();
    priority_values->pop();
  }

  __global__ void heap_push_kernel(cu_stl::vector<int>* values,
                                   unsigned int count)
  {
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    if(index >= count)
      return;
    for(unsigned int repeat = 0; repeat < 4; ++repeat)
      values->push_back(static_cast<int>(index * 4 + repeat));
  }

#if !CU_STL_DEVICE_SCOPE_LOCKS
  __global__ void host_device_push_kernel(cu_stl::vector<int>* values,
                                          int offset, int count)
  {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if(index >= count)
      return;
    values->push_back(offset + index);
  }
#endif
} // namespace

TEST(PascalLocking, WarpDivergentCallSites)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  constexpr int thread_count = 128;
  cu_stl::vector<int>* values = new cu_stl::vector<int>();
  values->reserve(thread_count);
  divergent_push_kernel<<<1, thread_count>>>(values, thread_count);
  ASSERT_TRUE(synchronize("divergent container call sites"));
  ASSERT_EQ(values->size(), static_cast<std::size_t>(thread_count));
  bool seen[thread_count] = {};
  for(const int value : *values)
  {
    ASSERT_GE(value, 0);
    ASSERT_LT(value, thread_count);
    seen[value] = true;
  }
  for(int value = 0; value < thread_count; ++value)
    EXPECT_TRUE(seen[value]);
  delete values;
}

TEST(PascalLocking, WarpEarlyReturnMethods)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  constexpr unsigned int thread_count = 128;
  constexpr unsigned int expected_size = 96;
  cu_stl::vector<int>* values = new cu_stl::vector<int>();
  values->reserve(expected_size * 2);
  values->resize(expected_size, 7);
  cu_stl::string* text = new cu_stl::string();
  text->reserve(expected_size * 2);
  text->resize(expected_size, 'x');

  unsigned int* errors = nullptr;
  ASSERT_EQ(cudaSuccess,
            cudaMallocManaged(reinterpret_cast<void**>(&errors),
                              sizeof(unsigned int)));
  *errors = 0;
  early_return_kernel<<<1, thread_count>>>(
      values, text, expected_size, errors, thread_count);
  ASSERT_TRUE(synchronize("early-return container methods"));
  EXPECT_EQ(*errors, 0u);
  EXPECT_EQ(values->size(), expected_size);
  EXPECT_GE(values->capacity(), expected_size);
  for(unsigned int index = 0; index < expected_size; ++index)
    EXPECT_EQ((*values)[index], 7);
  EXPECT_EQ(text->size(), expected_size);
  EXPECT_GE(text->capacity(), expected_size);
  for(unsigned int index = 0; index < expected_size; ++index)
    EXPECT_EQ((*text)[index], 'x');

  cudaFree(errors);
  delete values;
  delete text;
}

TEST(PascalLocking, WarpDualLock)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  cu_stl::vector<int>* first = new cu_stl::vector<int>();
  cu_stl::vector<int>* second = new cu_stl::vector<int>();
  for(int value = 1; value <= 3; ++value)
    first->push_back(value);
  for(int value = 4; value <= 7; ++value)
    second->push_back(value);

  const unsigned int block_sizes[] = {32u, 128u};
  for(const unsigned int block_size : block_sizes)
  {
    swap_kernel<<<1, block_size>>>(first, second, block_size);
    ASSERT_TRUE(synchronize("dual-lock swap"));
    ASSERT_EQ(first->size(), 3u);
    ASSERT_EQ(second->size(), 4u);
    for(int value = 1; value <= 3; ++value)
      EXPECT_EQ((*first)[static_cast<std::size_t>(value - 1)], value);
    for(int value = 4; value <= 7; ++value)
      EXPECT_EQ((*second)[static_cast<std::size_t>(value - 4)], value);
  }

  delete first;
  delete second;
}

TEST(PascalLocking, WarpDistinctContainers)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  constexpr unsigned int thread_count = 128;
  int* results = nullptr;
  ASSERT_EQ(cudaSuccess,
            cudaMallocManaged(reinterpret_cast<void**>(&results),
                              thread_count * sizeof(int)));
  const unsigned int block_sizes[] = {32u, 128u};
  for(const unsigned int block_size : block_sizes)
  {
    distinct_containers_kernel<<<1, block_size>>>(results, block_size);
    ASSERT_TRUE(synchronize("per-lane containers"));
    for(unsigned int index = 0; index < block_size; ++index)
    {
      const int expected =
          static_cast<int>(index) * 2 + 30000 + 8;
      ASSERT_EQ(results[index], expected) << "lane=" << index;
    }
  }
  cudaFree(results);
}

TEST(PascalLocking, WarpProxiesAndAdapters)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  constexpr unsigned int thread_count = 128;
  cu_stl::vector<bool>* flags =
      new cu_stl::vector<bool>(thread_count, false);
  cu_stl::bitset<256>* bits = new cu_stl::bitset<256>();
  proxy_kernel<<<1, thread_count>>>(flags, bits, thread_count);
  ASSERT_TRUE(synchronize("proxy element assignment"));
  for(unsigned int index = 0; index < thread_count; ++index)
    EXPECT_TRUE((*flags)[index]);
  EXPECT_EQ(bits->count(), static_cast<std::size_t>(thread_count));

  cu_stl::stack<int>* stack_values = new cu_stl::stack<int>();
  cu_stl::queue<int>* queue_values = new cu_stl::queue<int>();
  cu_stl::priority_queue<int>* priority_values =
      new cu_stl::priority_queue<int>();
  adaptor_push_kernel<<<1, thread_count>>>(
      stack_values, queue_values, priority_values, thread_count);
  ASSERT_TRUE(synchronize("adaptor pushes"));
  EXPECT_EQ(stack_values->size(), static_cast<std::size_t>(thread_count));
  EXPECT_EQ(queue_values->size(), static_cast<std::size_t>(thread_count));
  EXPECT_EQ(priority_values->size(), static_cast<std::size_t>(thread_count));
  EXPECT_EQ(priority_values->top(), static_cast<int>(thread_count - 1));

  adaptor_pop_kernel<<<1, thread_count>>>(
      stack_values, queue_values, priority_values, thread_count);
  ASSERT_TRUE(synchronize("adaptor pops"));
  EXPECT_TRUE(stack_values->empty());
  EXPECT_TRUE(queue_values->empty());
  EXPECT_TRUE(priority_values->empty());

  delete flags;
  delete bits;
  delete stack_values;
  delete queue_values;
  delete priority_values;
}

#if !CU_STL_DEVICE_SCOPE_LOCKS
TEST(PascalLocking, HostDeviceMixed)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  constexpr int device_count = 128;
  constexpr int host_count = 128;
  constexpr int total = device_count + host_count;

  cu_stl::vector<int>* values = new cu_stl::vector<int>();
  values->reserve(total);
  std::thread host_thread([values]() {
    for(int index = 0; index < host_count; ++index)
      values->push_back(device_count + index);
  });
  host_device_push_kernel<<<1, device_count>>>(values, 0, device_count);
  const cudaError_t error = cudaDeviceSynchronize();
  host_thread.join();
  ASSERT_EQ(error, cudaSuccess);

  EXPECT_EQ(values->size(), static_cast<std::size_t>(total));
  bool seen[total] = {};
  for(const int value : *values)
  {
    ASSERT_GE(value, 0);
    ASSERT_LT(value, total);
    seen[value] = true;
  }
  for(int value = 0; value < total; ++value)
    EXPECT_TRUE(seen[value]);
  delete values;
}
#endif

TEST(PascalLocking, HeapInteraction)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  constexpr unsigned int block_count = 4;
  constexpr unsigned int block_size = 128;
  constexpr unsigned int thread_count = block_count * block_size;
  constexpr unsigned int values_per_thread = 4;
  constexpr unsigned int total_values = thread_count * values_per_thread;

  cu_stl::vector<int>* values = new cu_stl::vector<int>();
  heap_push_kernel<<<block_count, block_size>>>(values, thread_count);
  ASSERT_TRUE(synchronize("container heap allocations"));
  ASSERT_EQ(values->size(), static_cast<std::size_t>(total_values));
  bool seen[total_values] = {};
  for(const int value : *values)
  {
    ASSERT_GE(value, 0);
    ASSERT_LT(value, static_cast<int>(total_values));
    seen[value] = true;
  }
  for(unsigned int value = 0; value < total_values; ++value)
    EXPECT_TRUE(seen[value]);
  delete values;
}
