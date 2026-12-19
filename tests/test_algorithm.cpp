// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_stl/algorithm>
#include <cu_stl/numeric>
#include <cu_stl/array>
#include <cu_stl/vector>

#include <gtest/gtest.h>

#include <string>

namespace
{
  struct PairLessFirst
  {
    bool operator()(const cu_stl::pair<int, int>& lhs,
                    const cu_stl::pair<int, int>& rhs) const
    {
      return lhs.first < rhs.first;
    }
  };

  struct Sum
  {
    int value = 0;

    void operator()(int input)
    {
      value += input;
    }
  };
}

TEST(Algorithm, Sorting)
{
  cu_stl::vector<int> values{5, 1, 4, 2, 3, 2};
  cu_stl::sort(values.begin(), values.end());
  EXPECT_EQ(values[0], 1);
  EXPECT_EQ(values[1], 2);
  EXPECT_EQ(values[2], 2);
  EXPECT_EQ(values[3], 3);
  EXPECT_EQ(values[4], 4);
  EXPECT_EQ(values[5], 5);

  cu_stl::sort(values.begin(), values.end(), cu_stl::greater<int>());
  EXPECT_EQ(values[0], 5);
  EXPECT_EQ(values[5], 1);

  cu_stl::vector<cu_stl::pair<int, int>> stable;
  stable.push_back(cu_stl::make_pair(2, 20));
  stable.push_back(cu_stl::make_pair(1, 10));
  stable.push_back(cu_stl::make_pair(2, 21));
  stable.push_back(cu_stl::make_pair(1, 11));
  cu_stl::stable_sort(stable.begin(), stable.end(), PairLessFirst());
  EXPECT_EQ(stable[0].second, 10);
  EXPECT_EQ(stable[1].second, 11);
  EXPECT_EQ(stable[2].second, 20);
  EXPECT_EQ(stable[3].second, 21);

  cu_stl::vector<int> partial{6, 5, 4, 3, 2, 1};
  cu_stl::partial_sort(partial.begin(), partial.begin() + 3, partial.end());
  EXPECT_EQ(partial[0], 1);
  EXPECT_EQ(partial[1], 2);
  EXPECT_EQ(partial[2], 3);

  cu_stl::vector<int> large;
  for(int index = 0; index < 100; ++index)
    large.push_back((index * 37) % 101);
  cu_stl::sort(large.begin(), large.end());
  for(cu_stl::vector<int>::size_type index = 1; index < large.size(); ++index)
    EXPECT_LE(large[index - 1], large[index]);

  cu_stl::vector<bool> bits{true, false, true, false};
  cu_stl::sort(bits.begin(), bits.end());
  EXPECT_FALSE(bits[0]);
  EXPECT_FALSE(bits[1]);
  EXPECT_TRUE(bits[2]);
  EXPECT_TRUE(bits[3]);
}

TEST(Algorithm, Searching)
{
  cu_stl::vector<int> values{1, 2, 2, 3, 4, 5};
  EXPECT_EQ(cu_stl::find(values.begin(), values.end(), 4) - values.begin(), 4);
  EXPECT_EQ(cu_stl::find(values.begin(), values.end(), 9), values.end());
  EXPECT_EQ(cu_stl::find_if(values.begin(), values.end(),
                            [](int value) { return value > 3; }) -
                values.begin(),
            4);
  EXPECT_EQ(cu_stl::find_if_not(values.begin(), values.end(),
                                [](int value) { return value < 3; }) -
                values.begin(),
            3);

  EXPECT_TRUE(cu_stl::binary_search(values.begin(), values.end(), 3));
  EXPECT_FALSE(cu_stl::binary_search(values.begin(), values.end(), 9));
  EXPECT_EQ(cu_stl::lower_bound(values.begin(), values.end(), 2) -
                values.begin(),
            1);
  EXPECT_EQ(cu_stl::upper_bound(values.begin(), values.end(), 2) -
                values.begin(),
            3);
  auto range = cu_stl::equal_range(values.begin(), values.end(), 2);
  EXPECT_EQ(range.first - values.begin(), 1);
  EXPECT_EQ(range.second - values.begin(), 3);

  int data[] = {2, 4, 6, 8};
  EXPECT_EQ(cu_stl::lower_bound(data, data + 4, 6) - data, 2);
  EXPECT_TRUE(cu_stl::binary_search(data, data + 4, 8));
}

TEST(Algorithm, CopyingAndFilling)
{
  cu_stl::vector<int> values{1, 2, 3, 4, 5};
  cu_stl::vector<int> copied(values.size());
  cu_stl::copy(values.begin(), values.end(), copied.begin());
  EXPECT_EQ(copied[0], 1);
  EXPECT_EQ(copied[4], 5);

  cu_stl::vector<int> copied_more(3);
  cu_stl::copy_n(values.begin(), 3, copied_more.begin());
  EXPECT_EQ(copied_more[0], 1);
  EXPECT_EQ(copied_more[2], 3);

  cu_stl::vector<int> filtered(3);
  auto filtered_end = cu_stl::copy_if(values.begin(), values.end(),
                                      filtered.begin(),
                                      [](int value) { return value > 2; });
  EXPECT_EQ(filtered_end - filtered.begin(), 3);

  cu_stl::vector<int> transformed(values.size());
  cu_stl::transform(values.begin(), values.end(), transformed.begin(),
                    [](int value) { return value * 2; });
  EXPECT_EQ(transformed[0], 2);
  EXPECT_EQ(transformed[4], 10);

  int left[] = {1, 2, 3};
  int right[] = {10, 20, 30};
  int sums[3] = {};
  cu_stl::transform(left, left + 3, right, sums,
                    [](int lhs, int rhs) { return lhs + rhs; });
  EXPECT_EQ(sums[0], 11);
  EXPECT_EQ(sums[2], 33);

  cu_stl::vector<int> sequence(5);
  cu_stl::iota(sequence.begin(), sequence.end(), 10);
  EXPECT_EQ(sequence[0], 10);
  EXPECT_EQ(sequence[1], 11);
  EXPECT_EQ(sequence[4], 14);

  cu_stl::vector<int> generated(4);
  int next = 20;
  cu_stl::generate(generated.begin(), generated.end(),
                   [&next]() { return next++; });
  EXPECT_EQ(generated[0], 20);
  EXPECT_EQ(generated[1], 21);
  EXPECT_EQ(generated[3], 23);

  int generated_n[3] = {};
  auto generated_n_end = cu_stl::generate_n(
      generated_n, 3, [&next]() { return next++; });
  EXPECT_EQ(generated_n_end, generated_n + 3);
  EXPECT_EQ(generated_n[0], 24);
  EXPECT_EQ(generated_n[2], 26);

  cu_stl::fill(transformed.begin(), transformed.end(), 7);
  for(int value : transformed)
    EXPECT_EQ(value, 7);
  cu_stl::fill_n(transformed.begin(), 2, 9);
  EXPECT_EQ(transformed[0], 9);
  EXPECT_EQ(transformed[1], 9);
  EXPECT_EQ(transformed[2], 7);
}

TEST(Algorithm, RemovingReplacingAndReversing)
{
  cu_stl::vector<int> values{1, 2, 3, 2, 4, 2};
  auto removed_end = cu_stl::remove(values.begin(), values.end(), 2);
  EXPECT_EQ(removed_end - values.begin(), 3);
  values.erase(removed_end, values.end());

  auto removed_if_end = cu_stl::remove_if(
      values.begin(), values.end(), [](int value) { return value == 3; });
  EXPECT_EQ(removed_if_end - values.begin(), 2);
  values.erase(removed_if_end, values.end());
  EXPECT_EQ(values[0], 1);
  EXPECT_EQ(values[1], 4);

  cu_stl::replace(values.begin(), values.end(), 1, 10);
  EXPECT_EQ(values[0], 10);
  cu_stl::replace_if(values.begin(), values.end(),
                     [](int value) { return value == 4; }, 40);
  EXPECT_EQ(values[1], 40);

  cu_stl::reverse(values.begin(), values.end());
  EXPECT_EQ(values[0], 40);
  EXPECT_EQ(values[1], 10);

  cu_stl::vector<bool> bits{true, false, true, false};
  cu_stl::reverse(bits.begin(), bits.end());
  EXPECT_FALSE(bits[0]);
  EXPECT_TRUE(bits[1]);
}

TEST(Algorithm, NumericExtensions)
{
  const int values[] = {1, 2, 3, 4};
  EXPECT_EQ(cu_stl::inner_product(values, values + 4, values, 0), 30);

  int products[] = {1, 2, 3, 4};
  EXPECT_EQ(cu_stl::inner_product(
                values, values + 4, products, 0,
                [](int total, int value) { return total + value; },
                [](int lhs, int rhs) { return lhs * rhs; }),
            30);

  int sums[4] = {};
  cu_stl::partial_sum(values, values + 4, sums);
  EXPECT_EQ(sums[0], 1);
  EXPECT_EQ(sums[1], 3);
  EXPECT_EQ(sums[2], 6);
  EXPECT_EQ(sums[3], 10);

  int differences[4] = {};
  cu_stl::adjacent_difference(values, values + 4, differences);
  EXPECT_EQ(differences[0], 1);
  EXPECT_EQ(differences[1], 1);
  EXPECT_EQ(differences[2], 1);
  EXPECT_EQ(differences[3], 1);

  int weighted_sums[4] = {};
  cu_stl::partial_sum(
      values, values + 4, weighted_sums,
      [](int total, int value) { return total + value * 2; });
  EXPECT_EQ(weighted_sums[0], 1);
  EXPECT_EQ(weighted_sums[1], 5);
  EXPECT_EQ(weighted_sums[2], 11);
  EXPECT_EQ(weighted_sums[3], 19);

  int summed_differences[4] = {};
  cu_stl::adjacent_difference(
      values, values + 4, summed_differences,
      [](int current, int previous) { return current + previous; });
  EXPECT_EQ(summed_differences[0], 1);
  EXPECT_EQ(summed_differences[1], 3);
  EXPECT_EQ(summed_differences[2], 5);
  EXPECT_EQ(summed_differences[3], 7);

  int in_place[4] = {1, 2, 3, 4};
  cu_stl::partial_sum(in_place, in_place + 4, in_place);
  EXPECT_EQ(in_place[3], 10);
  int in_place_differences[4] = {1, 2, 3, 4};
  cu_stl::adjacent_difference(
      in_place_differences, in_place_differences + 4,
      in_place_differences);
  EXPECT_EQ(in_place_differences[0], 1);
  EXPECT_EQ(in_place_differences[1], 1);
  EXPECT_EQ(in_place_differences[2], 1);
  EXPECT_EQ(in_place_differences[3], 1);

  EXPECT_EQ(cu_stl::gcd(12, 18), 6);
  EXPECT_EQ(cu_stl::gcd(0, 0), 0);
  EXPECT_EQ(cu_stl::gcd(-12, 18), 6);
  EXPECT_EQ(cu_stl::lcm(4, 6), 12);
  EXPECT_EQ(cu_stl::lcm(0, 6), 0);
  EXPECT_EQ(cu_stl::lcm(-4, 6), 12);

  EXPECT_EQ(cu_stl::midpoint(2, 3), 2);
  EXPECT_EQ(cu_stl::midpoint(-2, 3), 0);
  EXPECT_EQ(cu_stl::midpoint(-3, 2), 0);
  EXPECT_EQ(cu_stl::midpoint(-2, -3), -2);
  EXPECT_NEAR(cu_stl::midpoint(1.0, 2.0), 1.5, 1e-12);
  int array[4] = {0, 0, 0, 0};
  EXPECT_EQ(cu_stl::midpoint(&array[0], &array[4]), &array[2]);
}

TEST(Algorithm, ReductionsAndPredicates)
{
  cu_stl::vector<int> values{1, 2, 3, 4, 5};
  EXPECT_EQ(cu_stl::accumulate(values.begin(), values.end(), 0), 15);
  EXPECT_EQ(cu_stl::reduce(values.begin(), values.end()), 15);
  EXPECT_EQ(cu_stl::reduce(values.begin(), values.end(), 10), 25);
  EXPECT_EQ(cu_stl::reduce(
                values.begin(), values.end(), 1,
                [](int lhs, int rhs) { return lhs * rhs; }),
            120);
  EXPECT_EQ(cu_stl::accumulate(values.begin(), values.end(), 1,
                               [](int lhs, int rhs) { return lhs * rhs; }),
            120);

  EXPECT_EQ(cu_stl::min(3, 7), 3);
  EXPECT_EQ(cu_stl::max(3, 7), 7);

  EXPECT_EQ(*cu_stl::min_element(values.begin(), values.end()), 1);
  EXPECT_EQ(*cu_stl::max_element(values.begin(), values.end()), 5);
  auto minmax = cu_stl::minmax_element(values.begin(), values.end());
  EXPECT_EQ(*minmax.first, 1);
  EXPECT_EQ(*minmax.second, 5);

  Sum sum;
  Sum result = cu_stl::for_each(values.begin(), values.end(), sum);
  EXPECT_EQ(result.value, 15);

  EXPECT_EQ(cu_stl::count(values.begin(), values.end(), 2), 1);
  EXPECT_EQ(cu_stl::count_if(values.begin(), values.end(),
                             [](int value) { return value > 2; }),
            3);

  EXPECT_TRUE(cu_stl::all_of(values.begin(), values.end(),
                             [](int value) { return value > 0; }));
  EXPECT_FALSE(cu_stl::all_of(values.begin(), values.end(),
                              [](int value) { return value > 1; }));
  EXPECT_TRUE(cu_stl::any_of(values.begin(), values.end(),
                             [](int value) { return value == 5; }));
  EXPECT_FALSE(cu_stl::any_of(values.begin(), values.end(),
                              [](int value) { return value == 9; }));
  EXPECT_TRUE(cu_stl::none_of(values.begin(), values.end(),
                              [](int value) { return value < 0; }));
  EXPECT_FALSE(cu_stl::none_of(values.begin(), values.end(),
                               [](int value) { return value == 3; }));

  int other[] = {1, 2, 3, 4, 5};
  EXPECT_TRUE(cu_stl::equal(values.begin(), values.end(), other));
  EXPECT_TRUE(cu_stl::equal(values.begin(), values.end(), other,
                            [](int lhs, int rhs) { return lhs == rhs; }));
  int unequal[] = {1, 2, 9, 4, 5};
  EXPECT_FALSE(cu_stl::equal(values.begin(), values.end(), unequal));

  int duplicate_values[] = {2, 1, 2, 3, 3};
  auto duplicate_minmax = cu_stl::minmax_element(duplicate_values,
                                                 duplicate_values + 5);
  EXPECT_EQ(*duplicate_minmax.first, 1);
  EXPECT_EQ(*duplicate_minmax.second, 3);
  EXPECT_EQ(duplicate_minmax.second - duplicate_values, 4);
  auto different = cu_stl::mismatch(values.begin(), values.end(), other);
  EXPECT_EQ(different.first, values.end());
  EXPECT_EQ(different.second, other + 5);

  int changed[] = {1, 2, 9, 4, 5};
  auto found_difference = cu_stl::mismatch(values.begin(), values.end(), changed);
  EXPECT_EQ(*found_difference.first, 3);
  EXPECT_EQ(*found_difference.second, 9);
}

TEST(Algorithm, Scans)
{
  const int input[] = {1, 2, 3, 4, 5};
  int output[6] = {0, 0, 0, 0, 0, 0};

  auto inclusive_end =
      cu_stl::inclusive_scan(input, input + 5, output);
  EXPECT_EQ(inclusive_end, output + 5);
  const int expected_inclusive[] = {1, 3, 6, 10, 15};
  for(int index = 0; index < 5; ++index)
    EXPECT_EQ(output[index], expected_inclusive[index]);

  cu_stl::inclusive_scan(
      input, input + 5, output, [](int lhs, int rhs) { return lhs + rhs; },
      10);
  const int expected_inclusive_init[] = {11, 13, 16, 20, 25};
  for(int index = 0; index < 5; ++index)
    EXPECT_EQ(output[index], expected_inclusive_init[index]);

  cu_stl::inclusive_scan(
      input, input + 5, output, [](int lhs, int rhs) { return lhs - rhs; });
  const int expected_inclusive_subtract[] = {1, -1, -4, -8, -13};
  for(int index = 0; index < 5; ++index)
    EXPECT_EQ(output[index], expected_inclusive_subtract[index]);

  cu_stl::inclusive_scan(
      input, input + 5, output, [](int lhs, int rhs) { return lhs - rhs; },
      10);
  const int expected_inclusive_subtract_init[] = {9, 7, 4, 0, -5};
  for(int index = 0; index < 5; ++index)
    EXPECT_EQ(output[index], expected_inclusive_subtract_init[index]);

  auto exclusive_end = cu_stl::exclusive_scan(input, input + 5, output, 10);
  EXPECT_EQ(exclusive_end, output + 5);
  const int expected_exclusive_init[] = {10, 11, 13, 16, 20};
  for(int index = 0; index < 5; ++index)
    EXPECT_EQ(output[index], expected_exclusive_init[index]);

  cu_stl::exclusive_scan(
      input, input + 5, output, 10,
      [](int lhs, int rhs) { return lhs - rhs; });
  const int expected_exclusive_subtract[] = {10, 9, 7, 4, 0};
  for(int index = 0; index < 5; ++index)
    EXPECT_EQ(output[index], expected_exclusive_subtract[index]);

  int unchanged = 42;
  EXPECT_EQ(cu_stl::inclusive_scan(input, input, &unchanged), &unchanged);
  EXPECT_EQ(unchanged, 42);
  EXPECT_EQ(cu_stl::exclusive_scan(input, input, &unchanged, 10), &unchanged);
  EXPECT_EQ(unchanged, 42);
}
