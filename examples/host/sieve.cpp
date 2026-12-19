// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Sieve of Eratosthenes using the bit-packed vector<bool> specialization.

#include "example_heap.hpp"

#include <cu_stl/algorithm>
#include <cu_stl/numeric>
#include <cu_stl/vector>

#include <cstdio>

int main()
{
  ExampleHeap heap;
  const int limit = 50;
  cu_stl::vector<bool> composite(limit + 1, false);
  composite[0] = true;
  composite[1] = true;

  for(int prime = 2; prime * prime <= limit; ++prime)
  {
    if(composite[prime])
      continue;
    for(int multiple = prime * prime; multiple <= limit; multiple += prime)
      composite[multiple] = true;
  }

  cu_stl::vector<int> primes(limit - 1);
  cu_stl::iota(primes.begin(), primes.end(), 2);
  auto primes_end = cu_stl::remove_if(
      primes.begin(), primes.end(),
      [&composite](int value) { return composite[value]; });
  primes.resize(primes_end - primes.begin());

  std::printf("primes up to %d (%d):", limit,
              static_cast<int>(primes.size()));
  for(int prime : primes)
    std::printf(" %d", prime);
  std::printf("\n");
  return 0;
}
