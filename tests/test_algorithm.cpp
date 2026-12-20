// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_stl/algorithm>
#include <cu_stl/numeric>
#include <cu_stl/array>
#include <cu_stl/vector>

#include <gtest/gtest.h>
#include <random>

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


TEST(Algorithm, SimpleMissingAlgorithms)
{
  EXPECT_EQ(cu_stl::clamp(5, 1, 3), 3);
  EXPECT_EQ(cu_stl::clamp(2, 1, 3), 2);
  EXPECT_EQ(cu_stl::clamp(0, 1, 3), 1);
  int minmax_left = 7;
  int minmax_right = 3;
  auto minmax = cu_stl::minmax(minmax_left, minmax_right);
  EXPECT_EQ(minmax.first, 3);
  EXPECT_EQ(minmax.second, 7);

  int source[] = {1, 2, 3};
  int copied[3] = {0, 0, 0};
  auto copy_end = cu_stl::copy_backward(source, source + 3, copied + 3);
  EXPECT_EQ(copy_end, copied);
  EXPECT_EQ(copied[0], 1);
  EXPECT_EQ(copied[1], 2);
  EXPECT_EQ(copied[2], 3);

  int total = 0;
  auto for_end = cu_stl::for_each_n(
      source, 2, [&total](int value) { total += value; });
  EXPECT_EQ(total, 3);
  EXPECT_EQ(for_end, source + 2);

  EXPECT_TRUE(cu_stl::is_sorted(source, source + 3));
  int unsorted[] = {1, 3, 2};
  EXPECT_FALSE(cu_stl::is_sorted(unsorted, unsorted + 3));
  EXPECT_EQ(cu_stl::is_sorted_until(unsorted, unsorted + 3), unsorted + 2);

  int partitioned[] = {1, 3, 5, 7};
  auto partition =
      cu_stl::partition_point(partitioned, partitioned + 4,
                              [](int value) { return value < 6; });
  EXPECT_EQ(partition, partitioned + 3);

  int adjacent[] = {1, 2, 2, 3};
  EXPECT_EQ(cu_stl::adjacent_find(adjacent, adjacent + 4), adjacent + 1);

  int other[] = {7, 3, 9};
  EXPECT_EQ(cu_stl::find_first_of(source, source + 3, other, other + 3),
            source + 2);

  int search_source[] = {1, 2, 3, 2, 3, 4};
  int pattern[] = {2, 3};
  EXPECT_EQ(cu_stl::search(search_source, search_source + 6, pattern,
                           pattern + 2),
            search_source + 1);
  EXPECT_EQ(cu_stl::find_end(search_source, search_source + 6, pattern,
                             pattern + 2),
            search_source + 3);
  EXPECT_EQ(cu_stl::search(search_source, search_source + 6, pattern, pattern),
            search_source);
  EXPECT_EQ(cu_stl::find_end(search_source, search_source + 6, pattern,
                             pattern),
            search_source + 6);

  int repeated[] = {1, 2, 2, 2, 3};
  EXPECT_EQ(cu_stl::search_n(repeated, repeated + 5, 2, 2), repeated + 1);
  EXPECT_EQ(cu_stl::search_n(repeated, repeated + 5, 0, 2), repeated);
}


TEST(Algorithm, MissingSecondAlgorithms)
{
  int values[] = {1, 1, 2, 2, 2, 3};
  auto unique_end = cu_stl::unique(values, values + 6);
  EXPECT_EQ(unique_end, values + 3);
  EXPECT_EQ(values[0], 1);
  EXPECT_EQ(values[1], 2);
  EXPECT_EQ(values[2], 3);

  int uniques[3] = {0, 0, 0};
  auto unique_copy_end =
      cu_stl::unique_copy(values, unique_end, uniques);
  EXPECT_EQ(unique_copy_end, uniques + 3);
  EXPECT_EQ(uniques[0], 1);
  EXPECT_EQ(uniques[1], 2);
  EXPECT_EQ(uniques[2], 3);

  int partition_values[] = {1, 2, 3, 4, 5};
  auto partition_end = cu_stl::partition(
      partition_values, partition_values + 5,
      [](int value) { return (value % 2) == 0; });
  EXPECT_EQ(partition_end - partition_values, 2);
  for(int index = 0; index < 2; ++index)
    EXPECT_EQ(partition_values[index] % 2, 0);
  for(int index = 2; index < 5; ++index)
    EXPECT_EQ(partition_values[index] % 2, 1);

  int stable_values[] = {1, 2, 3, 4, 5};
  auto stable_end = cu_stl::stable_partition(
      stable_values, stable_values + 5,
      [](int value) { return (value % 2) == 0; });
  EXPECT_EQ(stable_end - stable_values, 2);
  const int expected_stable[] = {2, 4, 1, 3, 5};
  for(int index = 0; index < 5; ++index)
    EXPECT_EQ(stable_values[index], expected_stable[index]);

  int rotated[] = {1, 2, 3, 4, 5};
  auto rotate_end = cu_stl::rotate(rotated, rotated + 2, rotated + 5);
  EXPECT_EQ(rotate_end, rotated + 3);
  const int expected_rotated[] = {3, 4, 5, 1, 2};
  for(int index = 0; index < 5; ++index)
    EXPECT_EQ(rotated[index], expected_rotated[index]);

  int rotated_copy[5] = {0, 0, 0, 0, 0};
  auto rotate_copy_end =
      cu_stl::rotate_copy(rotated, rotated + 2, rotated + 5, rotated_copy);
  EXPECT_EQ(rotate_copy_end, rotated_copy + 5);
  const int expected_rotated_copy[] = {5, 1, 2, 3, 4};
  for(int index = 0; index < 5; ++index)
    EXPECT_EQ(rotated_copy[index], expected_rotated_copy[index]);

  int nth_values[] = {5, 1, 4, 2, 3};
  cu_stl::nth_element(
      nth_values, nth_values + 2, nth_values + 5);
  EXPECT_EQ(nth_values[2], 3);
  for(int index = 0; index < 2; ++index)
    EXPECT_LE(nth_values[index], nth_values[2]);
  for(int index = 3; index < 5; ++index)
    EXPECT_GE(nth_values[index], nth_values[2]);

  int nth_duplicates[] = {3, 1, 2, 3, 1, 2, 3};
  cu_stl::nth_element(
      nth_duplicates, nth_duplicates + 3, nth_duplicates + 7);
  EXPECT_EQ(nth_duplicates[3], 2);
  for(int index = 0; index < 3; ++index)
    EXPECT_LE(nth_duplicates[index], nth_duplicates[3]);
  for(int index = 4; index < 7; ++index)
    EXPECT_GE(nth_duplicates[index], nth_duplicates[3]);

  int nth_first[] = {4, 2, 3, 1};
  cu_stl::nth_element(nth_first, nth_first, nth_first + 4);
  EXPECT_EQ(nth_first[0], 1);
  for(int index = 1; index < 4; ++index)
    EXPECT_GE(nth_first[index], nth_first[0]);

  int nth_last[] = {3, 1, 2};
  cu_stl::nth_element(nth_last, nth_last + 3, nth_last + 3);
  EXPECT_EQ(nth_last[0], 3);
  EXPECT_EQ(nth_last[1], 1);
  EXPECT_EQ(nth_last[2], 2);
}


TEST(Algorithm, MissingMergeSetAndPermutationAlgorithms)
{
  int first[] = {1, 3, 5};
  int second[] = {2, 4, 6};
  int merged[6] = {0, 0, 0, 0, 0, 0};
  auto merge_end =
      cu_stl::merge(first, first + 3, second, second + 3, merged);
  EXPECT_EQ(merge_end, merged + 6);
  const int expected_merged[] = {1, 2, 3, 4, 5, 6};
  for(int index = 0; index < 6; ++index)
    EXPECT_EQ(merged[index], expected_merged[index]);

  int inplace[] = {1, 3, 5, 2, 4, 6};
  cu_stl::inplace_merge(inplace, inplace + 3, inplace + 6);
  for(int index = 0; index < 6; ++index)
    EXPECT_EQ(inplace[index], expected_merged[index]);

  int set_a[] = {1, 2, 3};
  int set_b[] = {2, 3, 4};
  EXPECT_TRUE(cu_stl::includes(set_a, set_a + 3, set_b, set_b + 2));
  EXPECT_FALSE(cu_stl::includes(set_a, set_a + 3, set_b, set_b + 3));

  int union_result[4] = {0, 0, 0, 0};
  auto union_end = cu_stl::set_union(set_a, set_a + 3, set_b, set_b + 3,
                                      union_result);
  EXPECT_EQ(union_end, union_result + 4);
  const int expected_union[] = {1, 2, 3, 4};
  for(int index = 0; index < 4; ++index)
    EXPECT_EQ(union_result[index], expected_union[index]);

  int intersection_result[2] = {0, 0};
  auto intersection_end = cu_stl::set_intersection(
      set_a, set_a + 3, set_b, set_b + 3, intersection_result);
  EXPECT_EQ(intersection_end, intersection_result + 2);
  EXPECT_EQ(intersection_result[0], 2);
  EXPECT_EQ(intersection_result[1], 3);

  int difference_result[1] = {0};
  auto difference_end = cu_stl::set_difference(
      set_a, set_a + 3, set_b, set_b + 3, difference_result);
  EXPECT_EQ(difference_end, difference_result + 1);
  EXPECT_EQ(difference_result[0], 1);

  int symmetric_result[2] = {0, 0};
  auto symmetric_end = cu_stl::set_symmetric_difference(
      set_a, set_a + 3, set_b, set_b + 3, symmetric_result);
  EXPECT_EQ(symmetric_end, symmetric_result + 2);
  EXPECT_EQ(symmetric_result[0], 1);
  EXPECT_EQ(symmetric_result[1], 4);

  int permutation[] = {1, 2, 3};
  EXPECT_TRUE(cu_stl::next_permutation(permutation, permutation + 3));
  EXPECT_EQ(permutation[0], 1);
  EXPECT_EQ(permutation[1], 3);
  EXPECT_EQ(permutation[2], 2);
  EXPECT_TRUE(cu_stl::prev_permutation(permutation, permutation + 3));
  EXPECT_EQ(permutation[0], 1);
  EXPECT_EQ(permutation[1], 2);
  EXPECT_EQ(permutation[2], 3);
  EXPECT_FALSE(cu_stl::prev_permutation(permutation, permutation + 3));
  EXPECT_EQ(permutation[0], 3);
  EXPECT_EQ(permutation[1], 2);
  EXPECT_EQ(permutation[2], 1);

  int shuffled[] = {1, 2, 3, 4, 5};
  std::mt19937 generator(1234);
  cu_stl::shuffle(shuffled, shuffled + 5, generator);
  cu_stl::sort(shuffled, shuffled + 5);
  const int expected_shuffled[] = {1, 2, 3, 4, 5};
  for(int index = 0; index < 5; ++index)
    EXPECT_EQ(shuffled[index], expected_shuffled[index]);
}


TEST(Algorithm, MissingClassicAlgorithms)
{
  int shifted_left[] = {1, 2, 3, 4, 5};
  auto left_end = cu_stl::shift_left(shifted_left, shifted_left + 5, 2);
  EXPECT_EQ(left_end, shifted_left + 3);
  EXPECT_EQ(shifted_left[0], 3);
  EXPECT_EQ(shifted_left[1], 4);
  EXPECT_EQ(shifted_left[2], 5);

  int shifted_right[] = {1, 2, 3, 4, 5};
  auto right_begin = cu_stl::shift_right(shifted_right, shifted_right + 5, 2);
  EXPECT_EQ(right_begin, shifted_right + 2);
  EXPECT_EQ(shifted_right[2], 1);
  EXPECT_EQ(shifted_right[3], 2);
  EXPECT_EQ(shifted_right[4], 3);

  int permutation_a[] = {1, 2, 3, 4};
  int permutation_b[] = {4, 2, 1, 3};
  int permutation_c[] = {1, 2, 3, 3};
  EXPECT_TRUE(cu_stl::is_permutation(permutation_a, permutation_a + 4,
                                     permutation_b, permutation_b + 4));
  EXPECT_FALSE(cu_stl::is_permutation(permutation_a, permutation_a + 4,
                                      permutation_c, permutation_c + 4));
  EXPECT_TRUE(cu_stl::is_permutation(permutation_a, permutation_a + 4,
                                     permutation_b));
  EXPECT_FALSE(cu_stl::is_permutation(permutation_a, permutation_a + 4,
                                      permutation_c));

  int lex_a[] = {1, 2, 3};
  int lex_b[] = {1, 2, 4};
  EXPECT_TRUE(cu_stl::lexicographical_compare(lex_a, lex_a + 3, lex_b,
                                               lex_b + 3));
  EXPECT_FALSE(cu_stl::lexicographical_compare(lex_b, lex_b + 3, lex_a,
                                                lex_a + 3));
  EXPECT_TRUE(cu_stl::lexicographical_compare(lex_a, lex_a + 2, lex_b,
                                               lex_b + 3));

  int partition_input[] = {1, 2, 3, 4, 5};
  int partition_true[3] = {0, 0, 0};
  int partition_false[3] = {0, 0, 0};
  auto partition_result = cu_stl::partition_copy(
      partition_input, partition_input + 5, partition_true, partition_false,
      [](int value) { return value % 2 == 0; });
  EXPECT_EQ(partition_result.first, partition_true + 2);
  EXPECT_EQ(partition_result.second, partition_false + 3);
  EXPECT_EQ(partition_true[0], 2);
  EXPECT_EQ(partition_true[1], 4);
  EXPECT_EQ(partition_false[0], 1);
  EXPECT_EQ(partition_false[2], 5);

  int partitioned[] = {2, 4, 1, 3};
  int not_partitioned[] = {2, 1, 4};
  EXPECT_TRUE(cu_stl::is_partitioned(
      partitioned, partitioned + 4, [](int value) { return value % 2 == 0; }));
  EXPECT_FALSE(cu_stl::is_partitioned(
      not_partitioned, not_partitioned + 3,
      [](int value) { return value % 2 == 0; }));

  int swap_a[] = {1, 2, 3};
  int swap_b[] = {4, 5, 6};
  auto swap_end = cu_stl::swap_ranges(swap_a, swap_a + 3, swap_b);
  EXPECT_EQ(swap_end, swap_b + 3);
  EXPECT_EQ(swap_a[0], 4);
  EXPECT_EQ(swap_a[2], 6);
  EXPECT_EQ(swap_b[0], 1);
  EXPECT_EQ(swap_b[2], 3);

  int population[] = {1, 2, 3, 4, 5};
  int sample_values[3] = {0, 0, 0};
  std::mt19937 generator(1234);
  auto sample_end =
      cu_stl::sample(population, population + 5, sample_values, 3, generator);
  EXPECT_EQ(sample_end, sample_values + 3);
  for(int value : sample_values)
  {
    EXPECT_GE(value, 1);
    EXPECT_LE(value, 5);
  }
  cu_stl::sort(sample_values, sample_values + 3);
  EXPECT_LT(sample_values[0], sample_values[1]);
  EXPECT_LT(sample_values[1], sample_values[2]);

  int remove_source[] = {1, 2, 1, 3};
  int remove_result[4] = {0, 0, 0, 0};
  auto remove_end = cu_stl::remove_copy(
      remove_source, remove_source + 4, remove_result, 1);
  EXPECT_EQ(remove_end, remove_result + 2);
  EXPECT_EQ(remove_result[0], 2);
  EXPECT_EQ(remove_result[1], 3);

  int remove_if_result[4] = {0, 0, 0, 0};
  auto remove_if_end = cu_stl::remove_copy_if(
      remove_source, remove_source + 4, remove_if_result,
      [](int value) { return value == 1; });
  EXPECT_EQ(remove_if_end, remove_if_result + 2);
  EXPECT_EQ(remove_if_result[0], 2);
  EXPECT_EQ(remove_if_result[1], 3);

  int replace_result[4] = {0, 0, 0, 0};
  auto replace_end = cu_stl::replace_copy(
      remove_source, remove_source + 4, replace_result, 1, 9);
  EXPECT_EQ(replace_end, replace_result + 4);
  EXPECT_EQ(replace_result[0], 9);
  EXPECT_EQ(replace_result[1], 2);
  EXPECT_EQ(replace_result[2], 9);
  EXPECT_EQ(replace_result[3], 3);

  int replace_if_result[4] = {0, 0, 0, 0};
  auto replace_if_end = cu_stl::replace_copy_if(
      remove_source, remove_source + 4, replace_if_result,
      [](int value) { return value == 1; }, 9);
  EXPECT_EQ(replace_if_end, replace_if_result + 4);
  EXPECT_EQ(replace_if_result[0], 9);
  EXPECT_EQ(replace_if_result[2], 9);

  int reverse_result[4] = {0, 0, 0, 0};
  auto reverse_end =
      cu_stl::reverse_copy(remove_source, remove_source + 4, reverse_result);
  EXPECT_EQ(reverse_end, reverse_result + 4);
  EXPECT_EQ(reverse_result[0], 3);
  EXPECT_EQ(reverse_result[1], 1);
  EXPECT_EQ(reverse_result[2], 2);
  EXPECT_EQ(reverse_result[3], 1);
}


TEST(Algorithm, TransformNumericOperations)
{
  int values[] = {1, 2, 3};
  int second[] = {4, 5, 6};
  EXPECT_EQ(cu_stl::transform_reduce(
                values, values + 3, 10,
                [](int total, int value) { return total + value; },
                [](int value) { return value * 2; }),
            22);
  EXPECT_EQ(cu_stl::transform_reduce(
                values, values + 3, second, 0,
                [](int total, int value) { return total + value; },
                [](int lhs, int rhs) { return lhs * rhs; }),
            32);
  EXPECT_EQ(cu_stl::transform_reduce(values, values + 3, second, 0), 32);

  int inclusive[3] = {};
  cu_stl::transform_inclusive_scan(
      values, values + 3, inclusive,
      [](int total, int value) { return total + value; },
      [](int value) { return value * 2; });
  EXPECT_EQ(inclusive[0], 2);
  EXPECT_EQ(inclusive[1], 6);
  EXPECT_EQ(inclusive[2], 12);

  int inclusive_init[3] = {};
  cu_stl::transform_inclusive_scan(
      values, values + 3, inclusive_init,
      [](int total, int value) { return total + value; },
      [](int value) { return value * 2; }, 10);
  EXPECT_EQ(inclusive_init[0], 12);
  EXPECT_EQ(inclusive_init[1], 16);
  EXPECT_EQ(inclusive_init[2], 22);

  int exclusive[3] = {};
  cu_stl::transform_exclusive_scan(
      values, values + 3, exclusive, 10,
      [](int total, int value) { return total + value; },
      [](int value) { return value * 2; });
  EXPECT_EQ(exclusive[0], 10);
  EXPECT_EQ(exclusive[1], 12);
  EXPECT_EQ(exclusive[2], 16);
}
