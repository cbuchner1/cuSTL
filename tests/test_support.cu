// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_stl/algorithm>
#include <cu_stl/array>
#include <cu_stl/bitset>
#include <cu_stl/deque>
#include <cu_stl/forward_list>
#include <cu_stl/functional>
#include <cu_stl/initializer_list>
#include <cu_stl/iterator>
#include <cu_stl/tuple>
#include <cu_stl/type_traits>
#include <cu_stl/utility>
#include <cu_stl/vector>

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

    auto array_values = cu_stl::to_array(values);
    output[6] = cu_stl::get<1>(array_values);

    int exchanged_value = 3;
    const int old_value = cu_stl::exchange(exchanged_value, 7);
    const int& const_value = cu_stl::as_const(exchanged_value);
    output[7] = old_value + const_value;

    auto applied_tuple = cu_stl::make_tuple(5, 6);
    output[8] = cu_stl::apply(cu_stl::plus<int>(), applied_tuple);

    auto concatenated = cu_stl::tuple_cat(
        cu_stl::make_tuple(1), cu_stl::make_tuple(2, 3));
    output[9] = cu_stl::get<2>(concatenated);

    cu_stl::plus<int> callable;
    auto wrapped = cu_stl::ref(callable);
    output[10] = wrapped(1, 2);

    cu_stl::bitset<4> bits;
    bits[1] = true;
    output[11] = cu_stl::hash<cu_stl::bitset<4>>()(bits) ==
                         cu_stl::hash<cu_stl::bitset<4>>()(bits)
                     ? 1
                     : 0;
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

  auto bound_pair = cu_stl::make_pair(17, 18);
  auto& [pair_first, pair_second] = bound_pair;
  EXPECT_EQ(pair_first, 17);
  EXPECT_EQ(pair_second, 18);

  auto bound_tuple = cu_stl::make_tuple(19, 20, 21);
  auto& [tuple_first, tuple_second, tuple_third] = bound_tuple;
  EXPECT_EQ(tuple_first, 19);
  EXPECT_EQ(tuple_second, 20);
  EXPECT_EQ(tuple_third, 21);
  static_assert(
      std::tuple_size<decltype(bound_tuple)>::value == 3,
      "");
  static_assert(
      std::is_same<
          std::tuple_element<1, decltype(bound_tuple)>::type,
          int>::value,
      "");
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

  EXPECT_EQ(cu_stl::size(values), 4u);
  EXPECT_FALSE(cu_stl::empty(values));
  EXPECT_EQ(cu_stl::data(values), values);

  int ordered_values[4] = {1, 2, 3, 4};
  cu_stl::vector<int> output;
  cu_stl::copy(ordered_values, ordered_values + 4,
               cu_stl::back_inserter(output));
  ASSERT_EQ(output.size(), 4u);
  EXPECT_EQ(output[0], 1);
  EXPECT_EQ(output[3], 4);

  cu_stl::deque<int> front_output;
  cu_stl::copy(ordered_values, ordered_values + 2,
               cu_stl::front_inserter(front_output));
  ASSERT_EQ(front_output.size(), 2u);
  EXPECT_EQ(front_output[0], 2);
  EXPECT_EQ(front_output[1], 1);

  cu_stl::forward_list<int> forward_values{1, 2, 3};
  auto forward_iterator = forward_values.begin();
  cu_stl::advance(forward_iterator, 2);
  ASSERT_NE(forward_iterator, forward_values.end());
  EXPECT_EQ(*forward_iterator, 3);

  cu_stl::vector<int> inserted{9, 10};
  auto inserter = cu_stl::inserter(inserted, inserted.begin());
  *inserter = 8;
  *inserter = 11;
  ASSERT_EQ(inserted.size(), 4u);
  EXPECT_EQ(inserted[0], 8);
  EXPECT_EQ(inserted[1], 11);
  EXPECT_EQ(inserted[2], 9);
  EXPECT_EQ(inserted[3], 10);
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

TEST(Support, TupleAndFunctionalConveniences)
{
  auto sum = cu_stl::apply(
      [](int a, int b) { return a + b; }, cu_stl::make_tuple(3, 4));
  EXPECT_EQ(sum, 7);

  auto pair_value =
      cu_stl::make_from_tuple<cu_stl::pair<int, int>>(
          cu_stl::make_tuple(8, 9));
  EXPECT_EQ(pair_value.first, 8);
  EXPECT_EQ(pair_value.second, 9);

  auto concatenated = cu_stl::tuple_cat(
      cu_stl::make_tuple(1, 2), cu_stl::make_tuple(3),
      cu_stl::make_tuple(4, 5));
  static_assert(cu_stl::tuple_size<decltype(concatenated)>::value == 5, "");
  EXPECT_EQ(cu_stl::get<0>(concatenated), 1);
  EXPECT_EQ(cu_stl::get<4>(concatenated), 5);

  auto left = cu_stl::make_tuple(6, 7);
  auto right = cu_stl::make_tuple(8);
  auto lvalue_concatenated = cu_stl::tuple_cat(left, right);
  static_assert(
      cu_stl::tuple_size<decltype(lvalue_concatenated)>::value == 3, "");
  EXPECT_EQ(cu_stl::get<0>(lvalue_concatenated), 6);
  EXPECT_EQ(cu_stl::get<2>(lvalue_concatenated), 8);

  auto empty_concatenated = cu_stl::tuple_cat();
  static_assert(
      cu_stl::tuple_size<decltype(empty_concatenated)>::value == 0, "");

  int target = 7;
  auto wrapped = cu_stl::ref(target);
  wrapped.get() = 8;
  EXPECT_EQ(target, 8);
  const int constant = 9;
  EXPECT_EQ(cu_stl::cref(constant).get(), 9);

  EXPECT_EQ(cu_stl::plus<int>()(2, 3), 5);
  EXPECT_EQ(cu_stl::minus<int>()(7, 2), 5);
  EXPECT_EQ(cu_stl::multiplies<int>()(3, 4), 12);
  EXPECT_EQ(cu_stl::divides<int>()(8, 2), 4);
  EXPECT_EQ(cu_stl::modulus<int>()(9, 4), 1);
  EXPECT_EQ(cu_stl::negate<int>()(-5), 5);
  EXPECT_EQ(cu_stl::bit_and<int>()(6, 3), 2);
  EXPECT_EQ(cu_stl::bit_or<int>()(6, 3), 7);
  EXPECT_EQ(cu_stl::bit_xor<int>()(6, 3), 5);
  EXPECT_EQ(cu_stl::bit_not<int>()(0), ~0);
  EXPECT_TRUE(cu_stl::logical_and<bool>()(true, true));
  EXPECT_TRUE(cu_stl::logical_or<bool>()(false, true));
  EXPECT_TRUE(cu_stl::logical_not<bool>()(false));

  int exchanged = 1;
  int old = cu_stl::exchange(exchanged, 2);
  EXPECT_EQ(old, 1);
  EXPECT_EQ(exchanged, 2);
  const int& as_const_value = cu_stl::as_const(exchanged);
  EXPECT_EQ(as_const_value, 2);

  static_assert(
      cu_stl::is_same<decltype(cu_stl::in_place),
                      const cu_stl::in_place_t>::value,
      "");
  static_assert(
      cu_stl::is_same<decltype(cu_stl::in_place_type<int>),
                      const cu_stl::in_place_type_t<int>>::value,
      "");
  static_assert(
      cu_stl::is_same<decltype(cu_stl::in_place_index<0>),
                      const cu_stl::in_place_index_t<0>>::value,
      "");
  static_assert(
      cu_stl::is_same<decltype(cu_stl::piecewise_construct),
                      const cu_stl::piecewise_construct_t>::value,
      "");
}

TEST(Support, BitContainerHash)
{
  cu_stl::bitset<8> bits;
  bits.set(2);
  bits.set(5);
  EXPECT_EQ(cu_stl::hash<cu_stl::bitset<8>>()(bits),
            cu_stl::hash<cu_stl::bitset<8>>()(bits));

  cu_stl::vector<bool> flags{true, false, true, false};
  EXPECT_EQ(cu_stl::hash<cu_stl::vector<bool>>()(flags),
            cu_stl::hash<cu_stl::vector<bool>>()(flags));
}

TEST(Support, Device)
{
  if(!cu_managed::host::heapInitialized())
    GTEST_SKIP() << "no managed heap is active";
  int* output = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&output),
                              12 * sizeof(int)),
            cudaSuccess);

  support_kernel<<<1, 1>>>(output);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(output[0], 7);
  EXPECT_EQ(output[1], 6);
  EXPECT_EQ(output[2], 1);
  EXPECT_EQ(output[3], 1);
  EXPECT_EQ(output[4], 11);
  EXPECT_EQ(output[5], 3);
  EXPECT_EQ(output[6], 12);
  EXPECT_EQ(output[7], 10);
  EXPECT_EQ(output[8], 11);
  EXPECT_EQ(output[9], 3);
  EXPECT_EQ(output[10], 3);
  EXPECT_EQ(output[11], 1);
  cudaFree(output);
}
