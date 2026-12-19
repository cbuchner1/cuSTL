// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_stl/forward_list>

#include <cu_managed/host.hpp>

#include <cuda_runtime.h>
#include <gtest/gtest.h>

namespace
{
  __global__ void forward_list_kernel(int* output)
  {
    cu_stl::forward_list<int> values;
    values.push_front(2);
    values.push_front(1);
    values.push_front(0);
    values.pop_front();
    values.insert_after(values.begin(), 7);
    values.remove(7);

    int sum = 0;
    for(auto it = values.begin(); it != values.end(); ++it)
      sum += *it;
    output[0] = static_cast<int>(values.size());
    output[1] = sum;
    output[2] = values.front();
  }
}

TEST(ForwardList, HostOperations)
{
  cu_stl::forward_list<int> values;
  EXPECT_TRUE(values.empty());

  values.push_front(1);
  values.push_front(2);
  values.emplace_front(3);
  EXPECT_EQ(values.size(), 3u);
  EXPECT_EQ(values.front(), 3);

  auto before = values.before_begin();
  values.insert_after(before, 4);
  values.insert_after(values.begin(), 2, 5);
  EXPECT_EQ(values.size(), 6u);
  EXPECT_EQ(values.front(), 4);

  values.erase_after(values.begin());
  values.pop_front();
  EXPECT_EQ(values.front(), 5);

  values.resize(8, 9);
  EXPECT_EQ(values.size(), 8u);
  values.resize(3);
  EXPECT_EQ(values.size(), 3u);

  values.remove(5);
  values.remove_if([](int value) { return value == 9; });
  EXPECT_EQ(values.size(), 2u);
  EXPECT_EQ(values.front(), 3);

  cu_stl::forward_list<int> copy(values);
  EXPECT_EQ(copy.size(), 2u);
  cu_stl::forward_list<int> moved(cu_stl::detail::move(copy));
  EXPECT_TRUE(copy.empty());
  EXPECT_EQ(moved.front(), 3);
  moved.clear();
  EXPECT_TRUE(moved.empty());
}

TEST(ForwardList, Device)
{
  if(!cu_managed::host::heapInitialized())
    GTEST_SKIP() << "no managed heap is active";
  int* output = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&output),
                              3 * sizeof(int)),
            cudaSuccess);

  forward_list_kernel<<<1, 1>>>(output);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(output[0], 2);
  EXPECT_EQ(output[1], 3);
  EXPECT_EQ(output[2], 1);
  cudaFree(output);
}
