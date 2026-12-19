// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Track attendance with a fixed-size bitset.

#include "example_heap.hpp"

#include <cu_stl/array>
#include <cu_stl/bitset>

#include <cstdio>

int main()
{
  ExampleHeap heap;
  cu_stl::array<const char*, 6> names{"Ada", "Ben", "Cy", "Di", "Eli", "Fay"};
  cu_stl::bitset<6> present;

  present.set(0);
  present[2] = true;
  present.flip(5);
  present.reset(1);

  std::printf("present=%d all=%d any=%d\n",
              static_cast<int>(present.count()),
              present.all() ? 1 : 0, present.any() ? 1 : 0);
  for(int index = 0; index < 6; ++index)
    if(!present.test(index))
      std::printf("absent: %s\n", names[index]);
  return 0;
}
