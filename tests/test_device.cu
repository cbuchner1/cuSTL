// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Device-side tests for cuSTL. These compile on every build and run only when
// the shared test environment has initialized a managed heap.

#include <cu_managed/host.hpp>

#include <cu_stl/array>
#include <cu_stl/deque>
#include <cu_stl/list>
#include <cu_stl/map>
#include <cu_stl/priority_queue>
#include <cu_stl/queue>
#include <cu_stl/set>
#include <cu_stl/stack>
#include <cu_stl/string>
#include <cu_stl/vector>

#include <gtest/gtest.h>

#include <cuda_runtime.h>

#include <cstdio>
#include <utility>

namespace
{
  __global__ void push_vector(cu_stl::vector<int>* values, int offset, int count)
  {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if(index < count)
      values->push_back(offset + index);
  }

  __global__ void push_vector_range(cu_stl::vector<int>* values, int offset,
                                    int count)
  {
    const int thread = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    for(int i = 0; i < count; ++i)
      values->push_back(offset + thread * count + i);
  }

  __global__ void push_list(cu_stl::list<int>* values, int offset, int count)
  {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if(index < count)
      values->push_back(offset + index);
  }

  __global__ void insert_map(cu_stl::map<int, int>* values, int offset, int count)
  {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if(index < count)
      values->emplace(offset + index, offset + index);
  }

  __global__ void insert_set(cu_stl::set<int>* values, int offset, int count)
  {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if(index < count)
      values->insert(offset + index);
  }

  __global__ void local_container_operations(int* output)
  {
    cu_stl::vector<int> vector_values;
    vector_values.emplace_back(1);
    vector_values.emplace_back(2);
    vector_values.insert(vector_values.begin(), 0);
    vector_values.erase(vector_values.begin() + 1);
    vector_values.reserve(32);
    vector_values.resize(4, 9);
    vector_values.pop_back();
    const int vector_reverse = *vector_values.rbegin();
    vector_values.clear();
    output[0] = static_cast<int>(vector_values.size());
    output[9] = vector_reverse;

    cu_stl::list<int> list_values;
    list_values.push_back(1);
    list_values.emplace_front(0);
    list_values.emplace_back(2);
    list_values.insert(list_values.begin(), -1);
    list_values.erase(list_values.begin());
    list_values.pop_back();
    output[1] = static_cast<int>(list_values.size());
    output[4] = *list_values.rbegin();

    cu_stl::map<int, int> map_values;
    map_values.emplace(1, 10);
    map_values[2] = 20;
    map_values.insert(std::pair<const int, int>(3, 30));
    map_values.erase(1);
    auto found = map_values.find(2);
    if(found != map_values.end())
      found->second = 21;
    output[2] = static_cast<int>(map_values.size());
    auto lower = map_values.lower_bound(2);
    auto upper = map_values.upper_bound(2);
    auto range = map_values.equal_range(2);
    output[5] = lower == map_values.end() ? -1 : lower->first;
    output[6] = upper == map_values.end() ? -1 : upper->first;
    output[7] = range.first == range.second ? -1 : range.first->first;

    cu_stl::set<int> set_values;
    set_values.insert(1);
    set_values.emplace(2);
    set_values.insert(2);
    set_values.erase(1);
    output[3] = static_cast<int>(set_values.size());
    output[8] = *set_values.rbegin();
  }

  __global__ void local_new_container_operations(int* output)
  {
    cu_stl::array<int, 4> array_values{1, 2, 3, 4};
    array_values.fill(5);
    array_values[1] = 7;
    output[0] = array_values[0] + array_values[1] + array_values[2] +
                array_values[3];

    cu_stl::deque<int> deque_values;
    deque_values.push_back(1);
    deque_values.push_back(2);
    deque_values.push_front(0);
    deque_values.emplace_back(3);
    deque_values.erase(deque_values.begin() + 1);
    output[1] = deque_values.front();
    output[2] = static_cast<int>(deque_values.size());
    output[3] = deque_values[1];

    cu_stl::string text("abc");
    text += "def";
    text.insert(3, "X");
    text.erase(1, 1);
    output[4] = static_cast<int>(text.size());
    output[5] = static_cast<int>(text.find("Xde"));
    output[6] = text == "acXdef" ? 1 : 0;

    cu_stl::stack<int> stack_values;
    stack_values.push(1);
    stack_values.push(2);
    cu_stl::queue<int> queue_values;
    queue_values.push(1);
    queue_values.push(2);
    queue_values.pop();
    cu_stl::priority_queue<int> heap_values;
    heap_values.push(3);
    heap_values.push(1);
    heap_values.push(2);
    output[7] = stack_values.top() * 100 + queue_values.front() * 10 +
                heap_values.top();
  }

  __global__ void push_deque(cu_stl::deque<int>* values, int count)
  {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if(index < count)
      values->push_back(index);
  }

  __global__ void push_priority_queue(cu_stl::priority_queue<int>* values,
                                      int count)
  {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if(index < count)
      values->push(index);
  }

  __global__ void append_string(cu_stl::string* values, int count)
  {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if(index < count)
      values->push_back(static_cast<char>('a' + index % 26));
  }

  __global__ void create_vector(cu_stl::vector<int>** output)
  {
    cu_stl::vector<int>* values = new cu_stl::vector<int>();
    for(int i = 0; i < 5; ++i)
      values->push_back(i);
    *output = values;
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
} // namespace

TEST(DeviceContainers, ConcurrentWrites)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  constexpr int thread_count = 256;

  // A container handed to the device must itself live in memory reachable from
  // the device. Allocating it with new uses cu_managed::Object::operator new.
  cu_stl::vector<int>* vector_values = new cu_stl::vector<int>();
  cu_stl::list<int>* list_values = new cu_stl::list<int>();
  cu_stl::map<int, int>* map_values = new cu_stl::map<int, int>();
  cu_stl::set<int>* set_values = new cu_stl::set<int>();

  push_vector<<<1, thread_count>>>(vector_values, 0, thread_count);
  push_list<<<1, thread_count>>>(list_values, 0, thread_count);
  insert_map<<<1, thread_count>>>(map_values, 0, thread_count);
  insert_set<<<1, thread_count>>>(set_values, 0, thread_count);

  ASSERT_TRUE(synchronize("container kernels"));

  EXPECT_EQ(vector_values->size(), static_cast<std::size_t>(thread_count));
  EXPECT_EQ(list_values->size(), static_cast<std::size_t>(thread_count));
  EXPECT_EQ(map_values->size(), static_cast<std::size_t>(thread_count));
  EXPECT_EQ(set_values->size(), static_cast<std::size_t>(thread_count));

  long long sum = 0;
  for(int value : *vector_values)
    sum += value;
  EXPECT_EQ(sum,
            static_cast<long long>(thread_count - 1) * thread_count / 2);

  for(int i = 0; i < thread_count; ++i)
  {
    EXPECT_TRUE(map_values->contains(i));
    EXPECT_TRUE(set_values->contains(i));
  }

  delete vector_values;
  delete list_values;
  delete map_values;
  delete set_values;
}

TEST(DeviceContainers, HostDeviceConcurrentVector)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  constexpr int device_threads = 64;
  constexpr int per_thread = 200;
  constexpr int device_count = device_threads * per_thread;
  constexpr int host_count = device_count;
  cu_stl::vector<int>* shared = new cu_stl::vector<int>();

  push_vector_range<<<1, device_threads>>>(shared, 0, per_thread);
  for(int i = 0; i < host_count; ++i)
    shared->push_back(device_count + i);

  // A copy is a consistent snapshot: the copy constructor takes the same
  // system-scope lock as the writer, so this is a concurrent host read while
  // the kernel may still be writing.
  bool snapshot_valid = true;
  for(int round = 0; round < 4 && snapshot_valid; ++round)
  {
    cu_stl::vector<int> snapshot(*shared);
    for(int value : snapshot)
    {
      if(value < 0 || value >= device_count + host_count)
      {
        snapshot_valid = false;
        break;
      }
    }
  }
  ASSERT_TRUE(synchronize("host/device vector concurrency"));
  EXPECT_TRUE(snapshot_valid);

  EXPECT_EQ(shared->size(),
            static_cast<std::size_t>(device_count + host_count));
  long long total = 0;
  for(int value : *shared)
    total += value;
  const long long expected =
      static_cast<long long>(device_count + host_count - 1) *
      static_cast<long long>(device_count + host_count) / 2;
  EXPECT_EQ(total, expected);
  delete shared;
}

TEST(DeviceContainers, LocalContainerOperations)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  int* output = nullptr;
  ASSERT_EQ(cudaMallocManaged(&output, 10 * sizeof(int)), cudaSuccess);
  for(int i = 0; i < 10; ++i)
    output[i] = -1;

  local_container_operations<<<1, 1>>>(output);
  ASSERT_TRUE(synchronize("local container operations"));

  EXPECT_EQ(output[0], 0);
  EXPECT_EQ(output[1], 2);
  EXPECT_EQ(output[2], 2);
  EXPECT_EQ(output[3], 1);
  EXPECT_EQ(output[4], 1);
  EXPECT_EQ(output[5], 2);
  EXPECT_EQ(output[6], 3);
  EXPECT_EQ(output[7], 2);
  EXPECT_EQ(output[8], 2);
  EXPECT_EQ(output[9], 9);
  EXPECT_EQ(cudaFree(output), cudaSuccess);
}

TEST(DeviceContainers, DeviceCreatedVector)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  cu_stl::vector<int>** slot = static_cast<cu_stl::vector<int>**>(
      cu_managed::host::allocate(sizeof(cu_stl::vector<int>*)));
  *slot = nullptr;

  create_vector<<<1, 1>>>(slot);
  ASSERT_TRUE(synchronize("device-created vector"));

  cu_stl::vector<int>* device_vector = *slot;
  ASSERT_NE(device_vector, nullptr);
  EXPECT_EQ(device_vector->size(), 5u);
  for(int i = 0; i < 5; ++i)
    EXPECT_EQ((*device_vector)[i], i);
  delete device_vector;
  cu_managed::host::deallocate(slot);
}

TEST(DeviceContainers, LocalNewContainerOperations)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  int* output = nullptr;
  ASSERT_EQ(cudaMallocManaged(&output, 8 * sizeof(int)), cudaSuccess);
  for(int i = 0; i < 8; ++i)
    output[i] = -1;

  local_new_container_operations<<<1, 1>>>(output);
  ASSERT_TRUE(synchronize("new local container operations"));

  EXPECT_EQ(output[0], 22);
  EXPECT_EQ(output[1], 0);
  EXPECT_EQ(output[2], 3);
  EXPECT_EQ(output[3], 2);
  EXPECT_EQ(output[4], 6);
  EXPECT_EQ(output[5], 2);
  EXPECT_EQ(output[6], 1);
  EXPECT_EQ(output[7], 223);
  EXPECT_EQ(cudaFree(output), cudaSuccess);
}

TEST(DeviceContainers, ConcurrentNewContainers)
{
  if(!managed_heap_available())
    GTEST_SKIP();

  constexpr int thread_count = 128;
  cu_stl::deque<int>* deque_values = new cu_stl::deque<int>();
  cu_stl::priority_queue<int>* heap_values =
      new cu_stl::priority_queue<int>();
  cu_stl::string* text = new cu_stl::string();

  push_deque<<<1, thread_count>>>(deque_values, thread_count);
  push_priority_queue<<<1, thread_count>>>(heap_values, thread_count);
  append_string<<<1, thread_count>>>(text, thread_count);
  ASSERT_TRUE(synchronize("new container kernels"));

  EXPECT_EQ(deque_values->size(), static_cast<std::size_t>(thread_count));
  long long sum = 0;
  for(int value : *deque_values)
    sum += value;
  EXPECT_EQ(sum,
            static_cast<long long>(thread_count - 1) * thread_count / 2);
  EXPECT_EQ(heap_values->size(), static_cast<std::size_t>(thread_count));
  EXPECT_EQ(heap_values->top(), thread_count - 1);
  EXPECT_EQ(text->size(), static_cast<std::size_t>(thread_count));
  for(char character : *text)
    EXPECT_GE(character, 'a');
  for(char character : *text)
    EXPECT_LE(character, 'z');

  delete deque_values;
  delete heap_values;
  delete text;
}
