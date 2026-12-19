// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Opt-in concurrency stress tier. These tests are intentionally heavier than
// the default unit suite; build with CU_STL_BUILD_STRESS_TESTS=ON.

#include <cu_managed/host.hpp>

#include <cu_stl/algorithm>
#include <cu_stl/map>
#include <cu_stl/multimap>
#include <cu_stl/multiset>
#include <cu_stl/set>
#include <cu_stl/unordered_map>
#include <cu_stl/unordered_multimap>
#include <cu_stl/unordered_multiset>
#include <cu_stl/unordered_set>
#include <cu_stl/vector>

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <thread>

namespace
{
  int stress_repetitions()
  {
    const char* setting = std::getenv("CU_STL_STRESS_REPETITIONS");
    if(setting == nullptr)
      return 3;
    const int parsed = std::atoi(setting);
    return parsed > 0 ? parsed : 3;
  }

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

  struct constant_hash
  {
    __host__ __device__ std::size_t operator()(int) const noexcept
    {
      return 0;
    }
  };

  __global__ void push_thread_index(cu_stl::vector<int>* values)
  {
    values->push_back(static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x));
  }

  __global__ void insert_ordered_range(
      cu_stl::map<int, int>* map_values,
      cu_stl::multimap<int, int>* multimap_values,
      cu_stl::set<int>* set_values,
      cu_stl::multiset<int>* multiset_values,
      int offset,
      int count)
  {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if(index >= count)
      return;
    const int key = offset + index;
    map_values->emplace(key, key);
    multimap_values->emplace(key, key);
    set_values->insert(key);
    multiset_values->insert(key);
  }

  TEST(Stress, MultiBlockVectorPushBack)
  {
    if(!managed_heap_available())
      GTEST_SKIP();

    constexpr int block_count = 4;
    constexpr int block_size = 256;
    constexpr int total = block_count * block_size;

    for(int round = 0; round < stress_repetitions(); ++round)
    {
      cu_stl::vector<int>* values = new cu_stl::vector<int>();
      values->reserve(static_cast<std::size_t>(total));
      push_thread_index<<<block_count, block_size>>>(values);
      const bool synced = synchronize("stress vector push_back");
      if(synced)
      {
        cu_stl::sort(values->begin(), values->end());
        ASSERT_EQ(values->size(), static_cast<std::size_t>(total));
        for(int index = 0; index < total; ++index)
          ASSERT_EQ((*values)[static_cast<std::size_t>(index)], index);
      }
      delete values;
      ASSERT_TRUE(synced);
    }
  }

  TEST(Stress, DuplicateKeyContention)
  {
    constexpr int thread_count = 4;
    constexpr int per_thread = 128;
    constexpr int total = thread_count * per_thread;

    for(int round = 0; round < stress_repetitions(); ++round)
    {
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
          const int value = thread * per_thread + index;
          map_values.emplace(0, value);
          multimap_values.emplace(0, value);
          set_values.insert(0);
          multiset_values.insert(0);
          unordered_map_values.emplace(0, value);
          unordered_multimap_values.emplace(0, value);
          unordered_set_values.insert(0);
          unordered_multiset_values.insert(0);
        }
      });

      EXPECT_EQ(map_values.size(), 1u);
      EXPECT_EQ(set_values.size(), 1u);
      EXPECT_EQ(unordered_map_values.size(), 1u);
      EXPECT_EQ(unordered_set_values.size(), 1u);
      EXPECT_EQ(multimap_values.count(0), static_cast<std::size_t>(total));
      EXPECT_EQ(multiset_values.count(0), static_cast<std::size_t>(total));
      EXPECT_EQ(unordered_multimap_values.count(0),
                static_cast<std::size_t>(total));
      EXPECT_EQ(unordered_multiset_values.count(0),
                static_cast<std::size_t>(total));
      EXPECT_GE(map_values.at(0), 0);
      EXPECT_LT(map_values.at(0), total);
      EXPECT_GE(unordered_map_values.at(0), 0);
      EXPECT_LT(unordered_map_values.at(0), total);
    }
  }

  TEST(Stress, HashCollisionPressure)
  {
    using map_type = cu_stl::unordered_map<int, int, constant_hash>;
    using set_type = cu_stl::unordered_set<int, constant_hash>;
    constexpr int thread_count = 4;
    constexpr int per_thread = 128;
    constexpr int total = thread_count * per_thread;

    for(int round = 0; round < stress_repetitions(); ++round)
    {
      map_type map_values;
      set_type set_values;
      run_host_threads(thread_count, [&](int thread) {
        for(int index = 0; index < per_thread; ++index)
        {
          const int key = thread * per_thread + index;
          map_values.emplace(key, key);
          set_values.insert(key);
        }
      });

      EXPECT_EQ(map_values.size(), static_cast<std::size_t>(total));
      EXPECT_EQ(set_values.size(), static_cast<std::size_t>(total));
      for(int key = 0; key < total; ++key)
      {
        EXPECT_TRUE(map_values.contains(key));
        EXPECT_TRUE(set_values.contains(key));
        EXPECT_EQ(map_values.at(key), key);
      }
    }
  }

  TEST(Stress, MixedUnorderedMap)
  {
    constexpr int thread_count = 4;
    constexpr int per_thread = 128;
    constexpr int total = thread_count * per_thread;

    for(int round = 0; round < stress_repetitions(); ++round)
    {
      cu_stl::unordered_map<int, int> values;
      std::atomic<bool> done{false};
      std::atomic<bool> valid{true};
      std::thread writers[thread_count];

      for(int thread = 0; thread < thread_count; ++thread)
      {
        writers[thread] = std::thread([&values, thread]() {
          for(int index = 0; index < per_thread; ++index)
          {
            const int key = thread * per_thread + index;
            values.emplace(key, key);
            if((index % 3) == 0)
            {
              values.erase(key);
              values.emplace(key, key);
            }
            values.find(key);
          }
        });
      }

      std::thread reader([&values, &done, &valid]() {
        while(!done.load())
        {
          cu_stl::unordered_map<int, int> snapshot(values);
          for(const auto& entry : snapshot)
          {
            if(entry.first != entry.second)
            {
              valid.store(false);
              break;
            }
          }
          std::this_thread::yield();
        }
      });

      for(int index = 0; index < 8; ++index)
      {
        values.reserve(static_cast<std::size_t>(total * 2));
        values.rehash(static_cast<std::size_t>(64 + index * 64));
        std::this_thread::yield();
      }

      for(int thread = 0; thread < thread_count; ++thread)
        writers[thread].join();
      done.store(true);
      reader.join();

      EXPECT_TRUE(valid.load());
      EXPECT_EQ(values.size(), static_cast<std::size_t>(total));
      for(int key = 0; key < total; ++key)
      {
        EXPECT_TRUE(values.contains(key));
        EXPECT_EQ(values.at(key), key);
      }
    }
  }

  TEST(Stress, HostDeviceOrderedContainers)
  {
    if(!managed_heap_available())
      GTEST_SKIP();

    // The treap uses recursive split/merge. A larger tree can exceed the
    // default device stack, especially with Clang; give this stress case room.
    const cudaError_t stack_error =
        cudaDeviceSetLimit(cudaLimitStackSize, 16384);
    ASSERT_EQ(stack_error, cudaSuccess);

    constexpr int block_count = 4;
    constexpr int block_size = 64;
    constexpr int device_count = block_count * block_size;
    constexpr int host_count = device_count;
    constexpr int total = device_count + host_count;

    for(int round = 0; round < stress_repetitions(); ++round)
    {
      cu_stl::map<int, int>* map_values = new cu_stl::map<int, int>();
      cu_stl::multimap<int, int>* multimap_values =
          new cu_stl::multimap<int, int>();
      cu_stl::set<int>* set_values = new cu_stl::set<int>();
      cu_stl::multiset<int>* multiset_values = new cu_stl::multiset<int>();

      insert_ordered_range<<<block_count, block_size>>>(
          map_values, multimap_values, set_values, multiset_values, 0,
          device_count);
      for(int index = 0; index < host_count; ++index)
      {
        const int key = device_count + index;
        map_values->emplace(key, key);
        multimap_values->emplace(key, key);
        set_values->insert(key);
        multiset_values->insert(key);
      }
      ASSERT_TRUE(synchronize("stress ordered host/device"));

      EXPECT_EQ(map_values->size(), static_cast<std::size_t>(total));
      EXPECT_EQ(multimap_values->size(), static_cast<std::size_t>(total));
      EXPECT_EQ(set_values->size(), static_cast<std::size_t>(total));
      EXPECT_EQ(multiset_values->size(), static_cast<std::size_t>(total));
      for(int key = 0; key < total; ++key)
      {
        EXPECT_TRUE(map_values->contains(key));
        EXPECT_TRUE(set_values->contains(key));
        EXPECT_EQ(multimap_values->count(key), 1u);
        EXPECT_EQ(multiset_values->count(key), 1u);
      }

      delete map_values;
      delete multimap_values;
      delete set_values;
      delete multiset_values;
    }
  }
} // namespace
