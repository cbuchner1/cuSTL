// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#pragma once

#include <cu_stl/vector>

struct is_composite
{
  const int* primes;
  int count;

  __device__ bool operator()(int value) const
  {
    for(int index = 0; index < count; ++index)
    {
      const int prime = primes[index];
      if(prime * prime > value)
        break;
      if(value % prime == 0)
        return true;
    }
    return value < 2;
  }
};

inline void make_base_primes(cu_stl::vector<int>& primes, int limit)
{
  primes.clear();
  for(int value = 2; value * value <= limit; ++value)
  {
    bool is_prime = true;
    for(int divisor = 2; divisor * divisor <= value; ++divisor)
    {
      if(value % divisor == 0)
      {
        is_prime = false;
        break;
      }
    }
    if(is_prime)
      primes.push_back(value);
  }
}
