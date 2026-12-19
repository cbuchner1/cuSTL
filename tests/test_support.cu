// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_stl/functional>
#include <cu_stl/initializer_list>
#include <cu_stl/iterator>
#include <cu_stl/tuple>
#include <cu_stl/type_traits>
#include <cu_stl/utility>

#include <cu_managed/host.hpp>

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstddef>
#include <type_traits>

namespace
{
  __global__ void support_kernel(int* output)
  {
    cu_stl::pair<int, int> pair_value(2, 3);
    cu_stl::tuple<int, int, int> tuple_value(4, 5, 6);

    output[0] = pair_value.first + cu_stl::get<1>(tuple_value);
    output[1] = cu_stl::get<2>(tuple_value);
    output[2] = cu_stl::hash<int>()(7) == cu_stl::hash<int>()(7) ? 1 : 0;
    output[3] = cu_stl::greater<int>()(9, 4) ? 1 : 0;

    int values[3] = {11, 12, 13};
    auto first = cu_stl::make_move_iterator(values);
    output[4] = *first;
    output[5] = static_cast<int>(cu_stl::distance(first, first + 3));
  }
}

TEST(Support, PairAndTuple)
{
  auto value = cu_stl::make_pair(1, 2.5);
  EXPECT_EQ(value.first, 1);
  EXPECT_EQ(value.second, 2.5);

  cu_stl::pair<int, int> assigned;
  assigned = value;
  EXPECT_EQ(assigned.first, 1);
  EXPECT_EQ(assigned.second, 2);

  cu_stl::tuple<int, const char*, int> item(3, "text", 9);
  EXPECT_EQ(cu_stl::get<0>(item), 3);
  EXPECT_STREQ(cu_stl::get<1>(item), "text");
  EXPECT_EQ(cu_stl::get<2>(item), 9);
  static_assert(cu_stl::tuple_size<decltype(item)>::value == 3, "");
  static_assert(
      cu_stl::is_same<
          cu_stl::tuple_element<1, decltype(item)>::type,
          const char*>::value,
      "");
  EXPECT_EQ(cu_stl::get<0>(cu_stl::make_tuple(7, 8)), 7);
}

TEST(Support, UtilityAndIterator)
{
  static_assert(
      cu_stl::is_same<decltype(cu_stl::declval<int&>()), int&>::value, "");
  EXPECT_TRUE((cu_stl::is_same<cu_stl::iterator_traits<int*>::value_type,
                               int>::value));
  EXPECT_TRUE((cu_stl::is_convertible<int, long>::value));

  int values[4] = {1, 2, 3, 4};
  EXPECT_EQ(cu_stl::begin(values), values);
  EXPECT_EQ(cu_stl::end(values), values + 4);
  EXPECT_EQ(cu_stl::distance(cu_stl::begin(values), cu_stl::end(values)), 4);

  auto first = cu_stl::make_move_iterator(values);
  EXPECT_EQ(*first, 1);
  EXPECT_EQ(first[2], 3);

  cu_stl::swap(values[0], values[3]);
  EXPECT_EQ(values[0], 4);
  EXPECT_EQ(values[3], 1);

  cu_stl::less<int> less;
  cu_stl::equal_to<int> equal;
  EXPECT_TRUE(less(1, 2));
  EXPECT_TRUE(equal(3, 3));
}

TEST(Support, HashAndInitializerList)
{
  cu_stl::hash<int> hasher;
  EXPECT_EQ(hasher(42), hasher(42));
  EXPECT_EQ(cu_stl::hash<long long>()(42), cu_stl::hash<long long>()(42));
  EXPECT_EQ(cu_stl::not_equal_to<int>()(1, 2), true);

  cu_stl::initializer_list<int> values = {1, 2, 3};
  EXPECT_EQ(values.size(), 3u);
  EXPECT_EQ(*(values.begin() + 1), 2);
}

TEST(Support, Device)
{
  if(!cu_managed::host::heapInitialized())
    GTEST_SKIP() << "no managed heap is active";
  int* output = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&output),
                              6 * sizeof(int)),
            cudaSuccess);

  support_kernel<<<1, 1>>>(output);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(output[0], 7);
  EXPECT_EQ(output[1], 6);
  EXPECT_EQ(output[2], 1);
  EXPECT_EQ(output[3], 1);
  EXPECT_EQ(output[4], 11);
  EXPECT_EQ(output[5], 3);
  cudaFree(output);
}
