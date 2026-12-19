// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_stl/functional>
#include <cu_stl/multimap>
#include <cu_stl/multiset>
#include <cu_stl/utility>

#include <cu_managed/host.hpp>

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <utility>

namespace
{
  __global__ void ordered_multi_kernel(int* output)
  {
    cu_stl::multimap<int, int> map;
    map.emplace(1, 10);
    map.emplace(1, 20);
    map.emplace(2, 30);

    output[0] = static_cast<int>(map.size());
    output[1] = static_cast<int>(map.count(1));
    output[2] = static_cast<int>(map.count(3));

    int sum = 0;
    auto range = map.equal_range(1);
    for(; range.first != range.second; ++range.first)
      sum += range.first->second;
    output[3] = sum;

    cu_stl::multiset<int> set;
    set.insert(4);
    set.insert(4);
    set.insert(5);
    set.erase(4);
    output[4] = static_cast<int>(set.size());
    output[5] = *set.begin();
  }
}

TEST(OrderedMulti, Multimap)
{
  cu_stl::multimap<int, int> values;
  values.emplace(2, 20);
  values.insert(cu_stl::make_pair(1, 10));
  values.insert(std::pair<const int, int>(1, 11));
  values.insert(cu_stl::pair<const int, int>(2, 21));

  EXPECT_EQ(values.size(), 4u);
  EXPECT_EQ(values.count(1), 2u);
  EXPECT_EQ(values.count(9), 0u);
  EXPECT_TRUE(values.contains(2));
  EXPECT_EQ(values.find(1)->first, 1);
  EXPECT_EQ(values.lower_bound(1)->first, 1);
  EXPECT_EQ(values.upper_bound(1)->first, 2);

  auto range = values.equal_range(2);
  int sum = 0;
  for(; range.first != range.second; ++range.first)
    sum += range.first->second;
  EXPECT_EQ(sum, 41);

  cu_stl::multimap<int, int> copy(values);
  EXPECT_EQ(copy.size(), values.size());
  copy.swap(values);
  EXPECT_EQ(values.size(), 4u);

  cu_stl::multimap<int, int> assigned;
  assigned = values;
  EXPECT_EQ(assigned.size(), 4u);

  auto first = assigned.find(1);
  assigned.erase(first);
  EXPECT_EQ(assigned.count(1), 1u);
  EXPECT_EQ(assigned.erase(2), 2u);
  EXPECT_FALSE(assigned.contains(2));

  auto start = assigned.begin();
  auto finish = assigned.end();
  assigned.erase(start, finish);
  EXPECT_TRUE(assigned.empty());
}

TEST(OrderedMulti, Multiset)
{
  cu_stl::multiset<int> values;
  values.insert(1);
  values.insert(1);
  values.insert(2);
  values.emplace(2);
  values.insert(3);

  EXPECT_EQ(values.size(), 5u);
  EXPECT_EQ(values.count(1), 2u);
  EXPECT_EQ(values.count(2), 2u);
  EXPECT_EQ(values.find(2), values.lower_bound(2));

  auto range = values.equal_range(2);
  int sum = 0;
  for(; range.first != range.second; ++range.first)
    sum += *range.first;
  EXPECT_EQ(sum, 4);

  cu_stl::multiset<int> copy(values);
  EXPECT_EQ(copy.size(), 5u);
  copy.erase(copy.find(1));
  EXPECT_EQ(copy.count(1), 1u);
  EXPECT_EQ(copy.erase(2), 2u);
  EXPECT_EQ(copy.size(), 2u);

  cu_stl::multiset<int> assigned;
  assigned = values;
  EXPECT_EQ(assigned.size(), 5u);
  assigned.clear();
  EXPECT_TRUE(assigned.empty());
}

TEST(OrderedMulti, Device)
{
  if(!cu_managed::host::heapInitialized())
    GTEST_SKIP() << "no managed heap is active";
  int* output = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&output),
                              6 * sizeof(int)),
            cudaSuccess);

  ordered_multi_kernel<<<1, 1>>>(output);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(output[0], 3);
  EXPECT_EQ(output[1], 2);
  EXPECT_EQ(output[2], 0);
  EXPECT_EQ(output[3], 30);
  EXPECT_EQ(output[4], 1);
  EXPECT_EQ(output[5], 5);
  cudaFree(output);
}
