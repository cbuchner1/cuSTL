// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_stl/unordered_map>
#include <cu_stl/unordered_multimap>
#include <cu_stl/unordered_multiset>
#include <cu_stl/unordered_set>

#include <cu_managed/host.hpp>

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstddef>
#include <utility>

namespace
{
  struct identity_hash
  {
    __host__ __device__ std::size_t operator()(int value) const noexcept
    {
      return static_cast<std::size_t>(value);
    }
  };

  __global__ void unordered_kernel(int* output)
  {
    cu_stl::unordered_map<int, int> map;
    map.emplace(1, 10);
    map[2] = 20;
    map[1] = 11;
    map.reserve(16);
    map.rehash(32);
    output[0] = static_cast<int>(map.size());
    output[1] = map.at(1);
    output[2] = map.count(2);
    output[3] = static_cast<int>(map.bucket_count());

    cu_stl::unordered_set<int> set;
    set.insert(7);
    set.insert(7);
    set.insert(8);
    output[4] = static_cast<int>(set.size());
    output[5] = set.contains(8) ? 1 : 0;

    cu_stl::unordered_multiset<int> multi_set;
    multi_set.insert(3);
    multi_set.insert(3);
    multi_set.insert(4);
    output[6] = static_cast<int>(multi_set.count(3));
    multi_set.erase(3);
    output[7] = static_cast<int>(multi_set.size());

    cu_stl::unordered_multimap<int, int> multi_map;
    multi_map.emplace(5, 50);
    multi_map.emplace(5, 51);
    multi_map.emplace(6, 60);
    output[8] = static_cast<int>(multi_map.count(5));
    int map_sum = 0;
    auto map_range = multi_map.equal_range(5);
    for(; map_range.first != map_range.second; ++map_range.first)
      map_sum += map_range.first->second;
    output[9] = map_sum;
    multi_map.erase(5);
    output[10] = static_cast<int>(multi_map.size());

    cu_stl::unordered_map<int, int, identity_hash> bucket_map(8);
    bucket_map.emplace(1, 10);
    bucket_map.emplace(9, 90);
    bucket_map.emplace(2, 20);
    output[11] = static_cast<int>(bucket_map.bucket_count());
    output[12] = static_cast<int>(bucket_map.bucket(1));
    output[13] = static_cast<int>(bucket_map.bucket_size(1));
    int local_sum = 0;
    for(auto iterator = bucket_map.begin(1);
        iterator != bucket_map.end(1); ++iterator)
      local_sum += iterator->first + iterator->second;
    output[14] = local_sum;
    const auto& const_bucket_map = bucket_map;
    int const_local_count = 0;
    for(auto iterator = const_bucket_map.cbegin(1);
        iterator != const_bucket_map.cend(1); ++iterator)
      ++const_local_count;
    output[15] = const_local_count;

    cu_stl::unordered_map<int, int> unique_map;
    unique_map.emplace(2, 20);
    cu_stl::unordered_multimap<int, int, identity_hash> multi_source;
    multi_source.emplace(1, 10);
    multi_source.emplace(1, 11);
    multi_source.emplace(2, 20);
    multi_source.emplace(3, 30);
    unique_map.merge(multi_source);
    output[16] = static_cast<int>(unique_map.size());
    output[17] = static_cast<int>(multi_source.size());
    output[18] = static_cast<int>(unique_map.count(1));
    output[19] = static_cast<int>(multi_source.count(1));

    cu_stl::unordered_multimap<int, int> multi_destination;
    multi_destination.emplace(1, 100);
    cu_stl::unordered_map<int, int, identity_hash> unique_source;
    unique_source.emplace(1, 10);
    unique_source.emplace(2, 20);
    multi_destination.merge(unique_source);
    output[20] = static_cast<int>(multi_destination.size());
    output[21] = static_cast<int>(unique_source.size());

    cu_stl::unordered_set<int, identity_hash> set_destination;
    set_destination.insert(2);
    cu_stl::unordered_multiset<int, identity_hash> set_source;
    set_source.insert(1);
    set_source.insert(1);
    set_source.insert(2);
    set_source.insert(3);
    set_destination.merge(set_source);
    output[22] = static_cast<int>(set_destination.size());
    output[23] = static_cast<int>(set_source.size());

    cu_stl::unordered_multiset<int> multi_set_destination;
    multi_set_destination.insert(1);
    cu_stl::unordered_set<int, identity_hash> unique_set_source;
    unique_set_source.insert(1);
    unique_set_source.insert(2);
    multi_set_destination.merge(unique_set_source);
    output[24] = static_cast<int>(multi_set_destination.size());
    output[25] = static_cast<int>(unique_set_source.size());

    cu_stl::unordered_map<int, int, identity_hash> node_source;
    node_source.emplace(5, 50);
    auto node_handle = node_source.extract(5);
    cu_stl::unordered_map<int, int> node_destination;
    auto node_inserted =
        node_destination.insert(cu_stl::move(node_handle));
    output[26] = node_inserted.inserted ? 1 : 0;
    output[27] = node_destination.at(5);
  }
}

TEST(Unordered, Map)
{
  cu_stl::unordered_map<int, int> values;
  EXPECT_TRUE(values.empty());
  EXPECT_EQ(values.bucket_count(), 8u);

  EXPECT_TRUE(values.insert(cu_stl::make_pair(1, 10)).second);
  EXPECT_FALSE(values.insert(cu_stl::make_pair(1, 11)).second);
  values[2] = 20;
  values[2] = 21;
  values.emplace(3, 30);

  EXPECT_EQ(values.size(), 3u);
  EXPECT_EQ(values.at(1), 10);
  EXPECT_EQ(values.at(2), 21);
  EXPECT_EQ(values.count(3), 1u);
  EXPECT_TRUE(values.contains(3));
  EXPECT_EQ(values.find(4), values.end());

  int sum = 0;
  for(auto it = values.begin(); it != values.end(); ++it)
    sum += it->second;
  EXPECT_EQ(sum, 61);

  values.reserve(64);
  EXPECT_GE(values.bucket_count(), 64u);
  EXPECT_LE(values.load_factor(), values.max_load_factor());

  cu_stl::unordered_map<int, int> copy(values);
  EXPECT_EQ(copy.size(), 3u);
  cu_stl::unordered_map<int, int> assigned;
  assigned = values;
  EXPECT_EQ(assigned.size(), 3u);
  assigned.swap(values);
  EXPECT_EQ(values.size(), 3u);

  EXPECT_EQ(values.erase(2), 1u);
  EXPECT_FALSE(values.contains(2));
  auto it = values.find(1);
  ASSERT_NE(it, values.end());
  values.erase(it);
  EXPECT_EQ(values.size(), 1u);
  values.clear();
  EXPECT_TRUE(values.empty());
}

TEST(Unordered, Set)
{
  cu_stl::unordered_set<int> values;
  EXPECT_TRUE(values.insert(1).second);
  EXPECT_FALSE(values.insert(1).second);
  values.emplace(2);
  values.insert(3);

  EXPECT_EQ(values.size(), 3u);
  EXPECT_EQ(values.count(1), 1u);
  EXPECT_FALSE(values.contains(9));
  EXPECT_NE(values.find(2), values.end());

  auto copy = values;
  copy.erase(2);
  EXPECT_EQ(copy.size(), 2u);
  copy.clear();
  EXPECT_TRUE(copy.empty());

  for(int value : values)
    EXPECT_GE(value, 1);
}

TEST(Unordered, MultimapAndMultiset)
{
  cu_stl::unordered_multimap<int, int> map;
  map.emplace(1, 10);
  map.emplace(1, 11);
  map.emplace(2, 20);
  map.emplace(1, 12);

  EXPECT_EQ(map.size(), 4u);
  EXPECT_EQ(map.count(1), 3u);
  auto range = map.equal_range(1);
  int sum = 0;
  for(; range.first != range.second; ++range.first)
    sum += range.first->second;
  EXPECT_EQ(sum, 33);

  EXPECT_EQ(map.erase(1), 3u);
  EXPECT_EQ(map.size(), 1u);

  cu_stl::unordered_multiset<int> set;
  set.insert(4);
  set.insert(4);
  set.insert(4);
  set.insert(5);
  EXPECT_EQ(set.count(4), 3u);
  auto set_range = set.equal_range(4);
  int count = 0;
  for(; set_range.first != set_range.second; ++set_range.first)
    ++count;
  EXPECT_EQ(count, 3);
  set.erase(set.find(4));
  EXPECT_EQ(set.count(4), 2u);
}

TEST(Unordered, LocalBucketIteration)
{
  cu_stl::unordered_map<int, int, identity_hash> values(8);
  values.emplace(1, 10);
  values.emplace(9, 90);
  values.emplace(2, 20);

  EXPECT_EQ(values.bucket_count(), 8u);
  EXPECT_EQ(values.bucket(1), 1u);
  EXPECT_EQ(values.bucket_size(1), 2u);
  EXPECT_EQ(values.bucket_size(0), 0u);

  int local_sum = 0;
  int local_count = 0;
  for(auto iterator = values.begin(1); iterator != values.end(1); ++iterator)
  {
    local_sum += iterator->first + iterator->second;
    ++local_count;
  }
  EXPECT_EQ(local_count, 2);
  EXPECT_EQ(local_sum, 110);

  int const_count = 0;
  const auto& const_values = values;
  for(auto iterator = const_values.begin(1);
      iterator != const_values.end(1); ++iterator)
    ++const_count;
  EXPECT_EQ(const_count, 2);

  int cbegin_count = 0;
  for(auto iterator = values.cbegin(1); iterator != values.cend(1); ++iterator)
    ++cbegin_count;
  EXPECT_EQ(cbegin_count, 2);

  cu_stl::unordered_set<int, identity_hash> set(8);
  set.insert(1);
  set.insert(9);
  set.insert(2);
  EXPECT_EQ(set.bucket(1), 1u);
  EXPECT_EQ(set.bucket_size(1), 2u);
  int set_sum = 0;
  for(auto iterator = set.begin(1); iterator != set.end(1); ++iterator)
    set_sum += *iterator;
  EXPECT_EQ(set_sum, 10);
}

TEST(Unordered, CrossTypeMerge)
{
  cu_stl::unordered_map<int, int> unique_map;
  unique_map.emplace(2, 20);
  cu_stl::unordered_multimap<int, int, identity_hash> multi_source;
  multi_source.emplace(1, 10);
  multi_source.emplace(1, 11);
  multi_source.emplace(2, 20);
  multi_source.emplace(3, 30);
  unique_map.merge(multi_source);
  EXPECT_EQ(unique_map.size(), 3u);
  EXPECT_EQ(multi_source.size(), 2u);
  EXPECT_EQ(unique_map.count(1), 1u);
  EXPECT_EQ(unique_map.count(2), 1u);
  EXPECT_EQ(unique_map.count(3), 1u);
  EXPECT_EQ(multi_source.count(1), 1u);
  EXPECT_EQ(multi_source.count(2), 1u);

  cu_stl::unordered_multimap<int, int> multi_destination;
  multi_destination.emplace(1, 100);
  cu_stl::unordered_map<int, int, identity_hash> unique_source;
  unique_source.emplace(1, 10);
  unique_source.emplace(2, 20);
  multi_destination.merge(unique_source);
  EXPECT_EQ(multi_destination.size(), 3u);
  EXPECT_EQ(unique_source.size(), 0u);

  cu_stl::unordered_set<int, identity_hash> set_destination;
  set_destination.insert(2);
  cu_stl::unordered_multiset<int, identity_hash> set_source;
  set_source.insert(1);
  set_source.insert(1);
  set_source.insert(2);
  set_source.insert(3);
  set_destination.merge(set_source);
  EXPECT_EQ(set_destination.size(), 3u);
  EXPECT_EQ(set_source.size(), 2u);
  EXPECT_EQ(set_source.count(1), 1u);
  EXPECT_EQ(set_source.count(2), 1u);

  cu_stl::unordered_multiset<int> multi_set_destination;
  multi_set_destination.insert(1);
  cu_stl::unordered_set<int, identity_hash> unique_set_source;
  unique_set_source.insert(1);
  unique_set_source.insert(2);
  multi_set_destination.merge(unique_set_source);
  EXPECT_EQ(multi_set_destination.size(), 3u);
  EXPECT_EQ(unique_set_source.size(), 0u);

  cu_stl::unordered_map<int, int, identity_hash> node_source;
  node_source.emplace(5, 50);
  auto node_handle = node_source.extract(5);
  cu_stl::unordered_map<int, int> node_destination;
  auto inserted = node_destination.insert(cu_stl::move(node_handle));
  EXPECT_TRUE(inserted.inserted);
  EXPECT_EQ(node_destination.at(5), 50);
}

TEST(Unordered, InitializerLists)
{
  cu_stl::unordered_map<int, int> values{
      cu_stl::make_pair(1, 10), cu_stl::make_pair(2, 20)};
  EXPECT_EQ(values.size(), 2u);

  cu_stl::unordered_set<int> set{3, 4, 5};
  EXPECT_EQ(set.size(), 3u);

  cu_stl::unordered_multimap<int, int> multi{
      cu_stl::make_pair(1, 10), cu_stl::make_pair(1, 11)};
  EXPECT_EQ(multi.count(1), 2u);

  cu_stl::unordered_multiset<int> multi_set{6, 6, 7};
  EXPECT_EQ(multi_set.count(6), 2u);
}

TEST(Unordered, Device)
{
  if(!cu_managed::host::heapInitialized())
    GTEST_SKIP() << "no managed heap is active";
  int* output = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&output),
                              28 * sizeof(int)),
            cudaSuccess);
  for(int index = 0; index < 28; ++index)
    output[index] = -1;

  unordered_kernel<<<1, 1>>>(output);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(output[0], 2);
  EXPECT_EQ(output[1], 11);
  EXPECT_EQ(output[2], 1);
  EXPECT_GE(output[3], 32);
  EXPECT_EQ(output[4], 2);
  EXPECT_EQ(output[5], 1);
  EXPECT_EQ(output[6], 2);
  EXPECT_EQ(output[7], 1);
  EXPECT_EQ(output[8], 2);
  EXPECT_EQ(output[9], 101);
  EXPECT_EQ(output[10], 1);
  EXPECT_EQ(output[11], 8);
  EXPECT_EQ(output[12], 1);
  EXPECT_EQ(output[13], 2);
  EXPECT_EQ(output[14], 110);
  EXPECT_EQ(output[15], 2);
  EXPECT_EQ(output[16], 3);
  EXPECT_EQ(output[17], 2);
  EXPECT_EQ(output[18], 1);
  EXPECT_EQ(output[19], 1);
  EXPECT_EQ(output[20], 3);
  EXPECT_EQ(output[21], 0);
  EXPECT_EQ(output[22], 3);
  EXPECT_EQ(output[23], 2);
  EXPECT_EQ(output[24], 3);
  EXPECT_EQ(output[25], 0);
  EXPECT_EQ(output[26], 1);
  EXPECT_EQ(output[27], 50);
  cudaFree(output);
}
