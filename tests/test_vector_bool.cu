// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_stl/vector>

#include <cu_managed/host.hpp>

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <stdexcept>

namespace
{
  __global__ void vector_bool_kernel(int* output)
  {
    cu_stl::vector<bool> values;
    values.push_back(true);
    values.push_back(false);
    values.emplace_back(true);
    values.insert(values.begin() + 1, false);
    values[0] = false;
    values[2].flip();

    output[0] = static_cast<int>(values.size());
    output[1] = values[0] ? 1 : 0;
    output[2] = values[2] ? 1 : 0;
    output[3] = values[3] ? 1 : 0;

    values.erase(values.begin() + 1);
    output[4] = static_cast<int>(values.size());
    values.resize(6, true);
    output[5] = static_cast<int>(values.size());
    output[6] = values[5] ? 1 : 0;
    values.pop_back();
    values.clear();
    output[7] = static_cast<int>(values.size());
    output[8] = static_cast<int>(values.capacity());
  }
}

TEST(VectorBool, Host)
{
  cu_stl::vector<bool> values;
  EXPECT_TRUE(values.empty());
  EXPECT_EQ(values.size(), 0u);

  values.push_back(true);
  values.push_back(false);
  values.emplace_back(true);
  EXPECT_EQ(values.size(), 3u);
  EXPECT_TRUE(values[0]);
  EXPECT_FALSE(values[1]);
  EXPECT_TRUE(values.front());
  EXPECT_TRUE(values.back());
  EXPECT_TRUE(values.at(0));
  EXPECT_THROW(values.at(3), std::out_of_range);

  values[1] = true;
  EXPECT_TRUE(values[1]);
  bool value = values[2];
  EXPECT_TRUE(value);
  values[2].flip();
  EXPECT_FALSE(values[2]);
  values[2] = true;
  EXPECT_TRUE(values[2]);

  values.insert(values.begin() + 1, false);
  EXPECT_EQ(values.size(), 4u);
  EXPECT_FALSE(values[1]);
  auto inserted = values.insert(values.end(), true);
  EXPECT_EQ(inserted, values.end() - 1);
  EXPECT_TRUE(values[4]);

  values.erase(values.begin() + 1);
  EXPECT_EQ(values.size(), 4u);
  EXPECT_TRUE(values[1]);
  values.erase(values.begin(), values.begin() + 2);
  EXPECT_EQ(values.size(), 2u);
  EXPECT_TRUE(values[0]);
  EXPECT_TRUE(values[1]);

  values.reserve(32);
  EXPECT_GE(values.capacity(), 32u);
  values.resize(5, true);
  EXPECT_EQ(values.size(), 5u);
  EXPECT_TRUE(values[4]);
  values.resize(3);
  EXPECT_EQ(values.size(), 3u);
  values.shrink_to_fit();
  EXPECT_EQ(values.capacity(), values.size());

  cu_stl::vector<bool> copy(values);
  EXPECT_EQ(copy.size(), 3u);
  cu_stl::vector<bool> assigned;
  assigned = values;
  EXPECT_EQ(assigned.size(), 3u);
  assigned.swap(values);
  EXPECT_EQ(values.size(), 3u);

  cu_stl::vector<bool> initial{true, false, true, false};
  EXPECT_EQ(initial.size(), 4u);
  int count = 0;
  for(bool bit : initial)
  {
    EXPECT_EQ(bit, (count % 2) == 0);
    ++count;
  }
  EXPECT_EQ(count, 4);

  values.clear();
  EXPECT_TRUE(values.empty());
}

TEST(VectorBool, Device)
{
  if(!cu_managed::host::heapInitialized())
    GTEST_SKIP() << "no managed heap is active";
  int* output = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&output),
                              9 * sizeof(int)),
            cudaSuccess);

  vector_bool_kernel<<<1, 1>>>(output);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(output[0], 4);
  EXPECT_EQ(output[1], 0);
  EXPECT_EQ(output[2], 1);
  EXPECT_EQ(output[3], 1);
  EXPECT_EQ(output[4], 3);
  EXPECT_EQ(output[5], 6);
  EXPECT_EQ(output[6], 1);
  EXPECT_EQ(output[7], 0);
  EXPECT_GE(output[8], 6);
  cudaFree(output);
}
