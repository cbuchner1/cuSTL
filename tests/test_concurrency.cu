// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_managed/host.hpp>

#include <cu_stl/array>
#include <cu_stl/bitset>
#include <cu_stl/deque>
#include <cu_stl/forward_list>
#include <cu_stl/list>
#include <cu_stl/map>
#include <cu_stl/multimap>
#include <cu_stl/multiset>
#include <cu_stl/priority_queue>
#include <cu_stl/queue>
#include <cu_stl/set>
#include <cu_stl/stack>
#include <cu_stl/string>
#include <cu_stl/unordered_map>
#include <cu_stl/unordered_multimap>
#include <cu_stl/unordered_multiset>
#include <cu_stl/unordered_set>
#include <cu_stl/vector>

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdio>
#include <thread>

namespace
{
  template<class Function>
  void run_host_threads(int count, Function function)
  {
    std::thread workers[4];
    for(int index = 0; index < count; ++index)
      workers[index] = std::thread([&function, index]() { function(index); });
    for(int index = 0; index < count; ++index)
      workers[index].join();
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

  bool managed_heap_available()
  {
    if(!cu_managed::host::heapInitialized())
    {
      std::fprintf(stderr, "skipping: no managed heap is active\n");
      return false;
    }
    return true;
  }

  __global__ void device_sequential_kernel(
      cu_stl::vector<int>* vector_values,
      cu_stl::vector<bool>* vector_bool_values,
      cu_stl::list<int>* list_values,
      cu_stl::forward_list<int>* forward_values,
      cu_stl::deque<int>* deque_values,
      cu_stl::string* string_values,
      cu_stl::array<int, 4>* array_values,
      cu_stl::bitset<512>* bitset_values,
      int count)
  {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if(index >= count)
      return;
    vector_values->push_back(index);
    vector_bool_values->push_back(true);
    list_values->push_back(index);
    forward_values->push_front(index);
    deque_values->push_back(index);
    string_values->push_back('x');
    array_values->fill(index + 1);
    bitset_values->set(index);
  }

  __global__ void device_associative_kernel(
      cu_stl::map<int, int>* map_values,
      cu_stl::multimap<int, int>* multimap_values,
      cu_stl::set<int>* set_values,
      cu_stl::multiset<int>* multiset_values,
      cu_stl::unordered_map<int, int>* unordered_map_values,
      cu_stl::unordered_multimap<int, int>* unordered_multimap_values,
      cu_stl::unordered_set<int>* unordered_set_values,
      cu_stl::unordered_multiset<int>* unordered_multiset_values,
      int count)
  {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if(index >= count)
      return;
    map_values->emplace(index, index);
    multimap_values->emplace(index, index);
    set_values->insert(index);
    multiset_values->insert(index);
    unordered_map_values->emplace(index, index);
    unordered_multimap_values->emplace(index, index);
    unordered_set_values->insert(index);
    unordered_multiset_values->insert(index);
  }

  __global__ void device_adaptor_push_kernel(
      cu_stl::stack<int>* stack_values,
      cu_stl::queue<int>* queue_values,
      cu_stl::priority_queue<int>* priority_values,
      int count)
  {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if(index >= count)
      return;
    stack_values->push(index);
    queue_values->push(index);
    priority_values->push(index);
  }

  __global__ void device_adaptor_pop_kernel(
      cu_stl::stack<int>* stack_values,
      cu_stl::queue<int>* queue_values,
      cu_stl::priority_queue<int>* priority_values,
      int count)
  {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if(index >= count)
      return;
    stack_values->pop();
    queue_values->pop();
    priority_values->pop();
  }

  __global__ void device_proxy_kernel(cu_stl::vector<bool>* flags,
                                      cu_stl::bitset<256>* bits, int count)
  {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if(index >= count)
      return;
    (*flags)[index] = true;
    (*bits)[index] = true;
  }

  __global__ void insert_unordered_map_kernel(
      cu_stl::unordered_map<int, int>* values, int offset, int count)
  {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if(index >= count)
      return;
    values->emplace(offset + index, index);
  }
} // namespace

TEST(Concurrency, HostSequential)
{
  constexpr int thread_count = 4;
  constexpr int per_thread = 100;
  constexpr int total = thread_count * per_thread;

  cu_stl::vector<int> vector_values;
  cu_stl::vector<bool> bool_values;
  cu_stl::list<int> list_values;
  cu_stl::forward_list<int> forward_values;
  cu_stl::deque<int> deque_values;
  cu_stl::string string_values;
  cu_stl::array<int, 4> array_values{};
  cu_stl::bitset<512> bitset_values;

  run_host_threads(thread_count, [&](int thread) {
    for(int index = 0; index < per_thread; ++index)
    {
      const int value = thread * per_thread + index;
      vector_values.push_back(value);
      bool_values.push_back(true);
      list_values.push_back(value);
      forward_values.push_front(value);
      deque_values.push_back(value);
      string_values.push_back('x');
      array_values.fill(thread + 1);
      bitset_values.set(value);
    }
  });

  EXPECT_EQ(vector_values.size(), static_cast<std::size_t>(total));
  long long sum = 0;
  for(int value : vector_values)
    sum += value;
  EXPECT_EQ(sum, static_cast<long long>(total - 1) * total / 2);
  EXPECT_EQ(bool_values.size(), static_cast<std::size_t>(total));
  for(std::size_t index = 0; index < bool_values.size(); ++index)
    EXPECT_TRUE(bool_values[index]);
  EXPECT_EQ(list_values.size(), static_cast<std::size_t>(total));
  EXPECT_EQ(forward_values.size(), static_cast<std::size_t>(total));
  EXPECT_EQ(deque_values.size(), static_cast<std::size_t>(total));
  EXPECT_EQ(string_values.size(), static_cast<std::size_t>(total));
  for(char character : string_values)
    EXPECT_EQ(character, 'x');
  for(int index = 1; index < 4; ++index)
    EXPECT_EQ(array_values[index], array_values[0]);
  EXPECT_GE(array_values[0], 1);
  EXPECT_LE(array_values[0], thread_count);
  EXPECT_EQ(bitset_values.count(), static_cast<std::size_t>(total));
}

TEST(Concurrency, HostAssociative)
{
  constexpr int thread_count = 4;
  constexpr int per_thread = 64;
  constexpr int total = thread_count * per_thread;

  cu_stl::map<int, int> map_values;
  cu_stl::multimap<int, int> multimap_values;
  cu_stl::set<int> set_values;
  cu_stl::multiset<int> multiset_values;
  cu_stl::unordered_map<int, int> unordered_map_values;
  cu_stl::unordered_multimap<int, int> unordered_multimap_values;
  cu_stl::unordered_set<int> unordered_set_values;
  cu_stl::unordered_multiset<int> unordered_multiset_values;

  run_host_threads(thread_count, [&](int thread) {
    for(int index = 0; index < per_thread; ++index)
    {
      const int key = thread * per_thread + index;
      map_values.emplace(key, key);
      multimap_values.emplace(key, key);
      set_values.insert(key);
      multiset_values.insert(key);
      unordered_map_values.emplace(key, key);
      unordered_multimap_values.emplace(key, key);
      unordered_set_values.insert(key);
      unordered_multiset_values.insert(key);
    }
  });

  EXPECT_EQ(map_values.size(), static_cast<std::size_t>(total));
  EXPECT_EQ(multimap_values.size(), static_cast<std::size_t>(total));
  EXPECT_EQ(set_values.size(), static_cast<std::size_t>(total));
  EXPECT_EQ(multiset_values.size(), static_cast<std::size_t>(total));
  EXPECT_EQ(unordered_map_values.size(), static_cast<std::size_t>(total));
  EXPECT_EQ(unordered_multimap_values.size(), static_cast<std::size_t>(total));
  EXPECT_EQ(unordered_set_values.size(), static_cast<std::size_t>(total));
  EXPECT_EQ(unordered_multiset_values.size(), static_cast<std::size_t>(total));

  for(int key = 0; key < total; ++key)
  {
    EXPECT_TRUE(map_values.contains(key));
    EXPECT_TRUE(set_values.contains(key));
    EXPECT_TRUE(unordered_map_values.contains(key));
    EXPECT_TRUE(unordered_set_values.contains(key));
    EXPECT_EQ(map_values.at(key), key);
    EXPECT_EQ(unordered_map_values.at(key), key);
    EXPECT_EQ(multimap_values.count(key), 1u);
    EXPECT_EQ(multiset_values.count(key), 1u);
    EXPECT_EQ(unordered_multimap_values.count(key), 1u);
    EXPECT_EQ(unordered_multiset_values.count(key), 1u);
  }
}

TEST(Concurrency, HostAdaptors)
{
  constexpr int thread_count = 4;
  constexpr int per_thread = 64;
  constexpr int total = thread_count * per_thread;

  cu_stl::stack<int> stack_values;
  cu_stl::queue<int> queue_values;
  cu_stl::priority_queue<int> priority_values;

  run_host_threads(thread_count, [&](int thread) {
    for(int index = 0; index < per_thread; ++index)
    {
      const int value = thread * per_thread + index;
      stack_values.push(value);
      queue_values.push(value);
      priority_values.push(value);
    }
  });

  EXPECT_EQ(stack_values.size(), static_cast<std::size_t>(total));
  EXPECT_EQ(queue_values.size(), static_cast<std::size_t>(total));
  EXPECT_EQ(priority_values.size(), static_cast<std::size_t>(total));
  EXPECT_EQ(priority_values.top(), total - 1);

  run_host_threads(thread_count, [&](int) {
    for(int index = 0; index < per_thread; ++index)
    {
      stack_values.pop();
      queue_values.pop();
      priority_values.pop();
    }
  });

  EXPECT_TRUE(stack_values.empty());
  EXPECT_TRUE(queue_values.empty());
  EXPECT_TRUE(priority_values.empty());
}

TEST(Concurrency, HostProxies)
{
  constexpr int thread_count = 4;
  constexpr int per_thread = 64;
  constexpr int total = thread_count * per_thread;

  cu_stl::vector<bool> flags(total, false);
  cu_stl::bitset<256> bits;

  run_host_threads(thread_count, [&](int thread) {
    for(int index = 0; index < per_thread; ++index)
    {
      const int bit = thread * per_thread + index;
      flags[bit] = true;
      bits[bit] = true;
    }
  });

  for(int index = 0; index < total; ++index)
  {
    EXPECT_TRUE(flags[index]);
    EXPECT_TRUE(bits.test(index));
  }
  EXPECT_EQ(bits.count(), static_cast<std::size_t>(total));
}

TEST(Concurrency, DeviceSequential)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  constexpr int thread_count = 128;

  cu_stl::vector<int>* vector_values = new cu_stl::vector<int>();
  cu_stl::vector<bool>* vector_bool_values = new cu_stl::vector<bool>();
  cu_stl::list<int>* list_values = new cu_stl::list<int>();
  cu_stl::forward_list<int>* forward_values = new cu_stl::forward_list<int>();
  cu_stl::deque<int>* deque_values = new cu_stl::deque<int>();
  cu_stl::string* string_values = new cu_stl::string();
  cu_stl::array<int, 4>* array_values = new cu_stl::array<int, 4>();
  cu_stl::bitset<512>* bitset_values = new cu_stl::bitset<512>();

  device_sequential_kernel<<<1, thread_count>>>(
      vector_values, vector_bool_values, list_values, forward_values,
      deque_values, string_values, array_values, bitset_values, thread_count);
  ASSERT_TRUE(synchronize("concurrent sequential containers"));

  EXPECT_EQ(vector_values->size(), static_cast<std::size_t>(thread_count));
  long long sum = 0;
  for(int value : *vector_values)
    sum += value;
  EXPECT_EQ(sum,
            static_cast<long long>(thread_count - 1) * thread_count / 2);
  EXPECT_EQ(vector_bool_values->size(),
            static_cast<std::size_t>(thread_count));
  for(std::size_t index = 0; index < vector_bool_values->size(); ++index)
    EXPECT_TRUE((*vector_bool_values)[index]);
  EXPECT_EQ(list_values->size(), static_cast<std::size_t>(thread_count));
  EXPECT_EQ(forward_values->size(), static_cast<std::size_t>(thread_count));
  EXPECT_EQ(deque_values->size(), static_cast<std::size_t>(thread_count));
  EXPECT_EQ(string_values->size(), static_cast<std::size_t>(thread_count));
  for(char character : *string_values)
    EXPECT_EQ(character, 'x');
  for(int index = 1; index < 4; ++index)
    EXPECT_EQ((*array_values)[index], (*array_values)[0]);
  EXPECT_GE((*array_values)[0], 1);
  EXPECT_LE((*array_values)[0], thread_count);
  EXPECT_EQ(bitset_values->count(), static_cast<std::size_t>(thread_count));

  delete vector_values;
  delete vector_bool_values;
  delete list_values;
  delete forward_values;
  delete deque_values;
  delete string_values;
  delete array_values;
  delete bitset_values;
}

TEST(Concurrency, DeviceProxies)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  constexpr int thread_count = 128;
  cu_stl::vector<bool>* flags = new cu_stl::vector<bool>(thread_count, false);
  cu_stl::bitset<256>* bits = new cu_stl::bitset<256>();

  device_proxy_kernel<<<1, thread_count>>>(flags, bits, thread_count);
  ASSERT_TRUE(synchronize("concurrent proxy containers"));

  for(int index = 0; index < thread_count; ++index)
    EXPECT_TRUE((*flags)[index]);
  EXPECT_EQ(bits->count(), static_cast<std::size_t>(thread_count));

  delete flags;
  delete bits;
}

TEST(Concurrency, DeviceAssociative)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  constexpr int thread_count = 128;

  cu_stl::map<int, int>* map_values = new cu_stl::map<int, int>();
  cu_stl::multimap<int, int>* multimap_values =
      new cu_stl::multimap<int, int>();
  cu_stl::set<int>* set_values = new cu_stl::set<int>();
  cu_stl::multiset<int>* multiset_values = new cu_stl::multiset<int>();
  cu_stl::unordered_map<int, int>* unordered_map_values =
      new cu_stl::unordered_map<int, int>();
  cu_stl::unordered_multimap<int, int>* unordered_multimap_values =
      new cu_stl::unordered_multimap<int, int>();
  cu_stl::unordered_set<int>* unordered_set_values =
      new cu_stl::unordered_set<int>();
  cu_stl::unordered_multiset<int>* unordered_multiset_values =
      new cu_stl::unordered_multiset<int>();

  device_associative_kernel<<<1, thread_count>>>(
      map_values, multimap_values, set_values, multiset_values,
      unordered_map_values, unordered_multimap_values, unordered_set_values,
      unordered_multiset_values, thread_count);
  ASSERT_TRUE(synchronize("concurrent associative containers"));

  EXPECT_EQ(map_values->size(), static_cast<std::size_t>(thread_count));
  EXPECT_EQ(multimap_values->size(), static_cast<std::size_t>(thread_count));
  EXPECT_EQ(set_values->size(), static_cast<std::size_t>(thread_count));
  EXPECT_EQ(multiset_values->size(), static_cast<std::size_t>(thread_count));
  EXPECT_EQ(unordered_map_values->size(),
            static_cast<std::size_t>(thread_count));
  EXPECT_EQ(unordered_multimap_values->size(),
            static_cast<std::size_t>(thread_count));
  EXPECT_EQ(unordered_set_values->size(),
            static_cast<std::size_t>(thread_count));
  EXPECT_EQ(unordered_multiset_values->size(),
            static_cast<std::size_t>(thread_count));

  for(int key = 0; key < thread_count; ++key)
  {
    EXPECT_TRUE(map_values->contains(key));
    EXPECT_TRUE(set_values->contains(key));
    EXPECT_TRUE(unordered_map_values->contains(key));
    EXPECT_TRUE(unordered_set_values->contains(key));
    EXPECT_EQ(multimap_values->count(key), 1u);
    EXPECT_EQ(multiset_values->count(key), 1u);
    EXPECT_EQ(unordered_multimap_values->count(key), 1u);
    EXPECT_EQ(unordered_multiset_values->count(key), 1u);
  }

  delete map_values;
  delete multimap_values;
  delete set_values;
  delete multiset_values;
  delete unordered_map_values;
  delete unordered_multimap_values;
  delete unordered_set_values;
  delete unordered_multiset_values;
}

TEST(Concurrency, DeviceAdaptors)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  constexpr int thread_count = 128;

  cu_stl::stack<int>* stack_values = new cu_stl::stack<int>();
  cu_stl::queue<int>* queue_values = new cu_stl::queue<int>();
  cu_stl::priority_queue<int>* priority_values =
      new cu_stl::priority_queue<int>();

  device_adaptor_push_kernel<<<1, thread_count>>>(
      stack_values, queue_values, priority_values, thread_count);
  ASSERT_TRUE(synchronize("concurrent adaptor pushes"));
  EXPECT_EQ(stack_values->size(), static_cast<std::size_t>(thread_count));
  EXPECT_EQ(queue_values->size(), static_cast<std::size_t>(thread_count));
  EXPECT_EQ(priority_values->size(), static_cast<std::size_t>(thread_count));
  EXPECT_EQ(priority_values->top(), thread_count - 1);

  device_adaptor_pop_kernel<<<1, thread_count>>>(
      stack_values, queue_values, priority_values, thread_count);
  ASSERT_TRUE(synchronize("concurrent adaptor pops"));
  EXPECT_TRUE(stack_values->empty());
  EXPECT_TRUE(queue_values->empty());
  EXPECT_TRUE(priority_values->empty());

  delete stack_values;
  delete queue_values;
  delete priority_values;
}

TEST(Concurrency, HostDeviceUnorderedMap)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  constexpr int device_count = 128;
  constexpr int host_count = 128;

  cu_stl::unordered_map<int, int>* values =
      new cu_stl::unordered_map<int, int>();
  insert_unordered_map_kernel<<<1, device_count>>>(values, 0, device_count);
  for(int index = 0; index < host_count; ++index)
    values->emplace(device_count + index, index);
  ASSERT_TRUE(synchronize("host/device unordered map concurrency"));

  EXPECT_EQ(values->size(),
            static_cast<std::size_t>(device_count + host_count));
  for(int key = 0; key < device_count + host_count; ++key)
    EXPECT_TRUE(values->contains(key));
  delete values;
}
