// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Compute basic statistics for a small fixed grade table.

#include "example_heap.hpp"

#include <cu_stl/algorithm>
#include <cu_stl/numeric>
#include <cu_stl/array>
#include <cu_stl/vector>

#include <cstdio>

int main()
{
  ExampleHeap heap;
  cu_stl::array<int, 6> scores{72, 91, 65, 88, 100, 54};
  cu_stl::vector<int> sorted(scores.size());
  cu_stl::copy(scores.begin(), scores.end(), sorted.begin());

  cu_stl::sort(sorted.begin(), sorted.end());
  const int total = cu_stl::accumulate(scores.begin(), scores.end(), 0);
  const int best = *cu_stl::max_element(scores.begin(), scores.end());
  const int lowest = *cu_stl::min_element(scores.begin(), scores.end());
  const int passed = static_cast<int>(cu_stl::count_if(
      scores.begin(), scores.end(), [](int score) { return score >= 60; }));

  std::printf("scores:");
  cu_stl::for_each(scores.begin(), scores.end(),
                   [](int score) { std::printf(" %d", score); });
  std::printf("\n");
  std::printf("sorted:");
  for(int score : sorted)
    std::printf(" %d", score);
  std::printf("\naverage=%.2f best=%d lowest=%d passed=%d/%d\n",
              static_cast<double>(total) / scores.size(), best, lowest,
              passed, static_cast<int>(scores.size()));
  return 0;
}
