// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Filter, take, drop and reverse readings without materializing intermediate
// sequences. The static_asserts show how the range concept layer describes both
// containers and views.

#include "example_heap.hpp"

#include <cu_stl/ranges>
#include <cu_stl/vector>

#include <cstdio>

int main()
{
  ExampleHeap heap;
  cu_stl::vector<int> readings{12, 45, 7, 30, 18, 26, 9, 33, 21};

  static_assert(cu_stl::ranges::range<decltype(readings)>);
  static_assert(cu_stl::ranges::sized_range<decltype(readings)>);
  static_assert(cu_stl::ranges::random_access_range<decltype(readings)>);
  static_assert(cu_stl::ranges::contiguous_range<decltype(readings)>);
  static_assert(cu_stl::ranges::common_range<decltype(readings)>);
  static_assert(!cu_stl::ranges::view<decltype(readings)>);

  auto mild = cu_stl::ranges::views::filter(
      readings, [](int value) { return value >= 20; });
  static_assert(cu_stl::ranges::view<decltype(mild)>);
  static_assert(cu_stl::ranges::forward_range<decltype(mild)>);
  static_assert(!cu_stl::ranges::sized_range<decltype(mild)>);

  auto first_two = cu_stl::ranges::views::take(mild, 2);
  auto skipped = cu_stl::ranges::views::drop(mild, 1);
  auto reversed_tail = cu_stl::ranges::views::reverse(
      cu_stl::ranges::views::drop(readings, 2));

  int mild_total = 0;
  int mild_count = 0;
  std::printf("readings:");
  for(int value : readings)
    std::printf(" %d", value);
  std::printf("\nmild:");
  for(int value : mild)
  {
    std::printf(" %d", value);
    mild_total += value;
    ++mild_count;
  }
  std::printf(" (count=%d total=%d)\nfirst two:", mild_count, mild_total);
  for(int value : first_two)
    std::printf(" %d", value);
  std::printf("\nafter first:");
  for(int value : skipped)
    std::printf(" %d", value);
  std::printf("\nreversed tail:");
  for(int value : reversed_tail)
    std::printf(" %d", value);
  std::printf("\n");
  return 0;
}
