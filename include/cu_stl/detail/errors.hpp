// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#pragma once

#include "config.hpp"

#include <stdexcept>

namespace cu_stl
{
  namespace detail
  {
    [[noreturn]] __host__ __device__ inline void fail_out_of_range(
        const char* message)
    {
#if defined(__CUDA_ARCH__)
      (void)message;
      __trap();
#else
      throw std::out_of_range(message);
#endif
    }

    [[noreturn]] __host__ __device__ inline void fail_length_error(
        const char* message)
    {
#if defined(__CUDA_ARCH__)
      (void)message;
      __trap();
#else
      throw std::length_error(message);
#endif
    }

    [[noreturn]] __host__ __device__ inline void fail_insufficient_scratch(
        const char* message)
    {
#if defined(__CUDA_ARCH__)
      (void)message;
      __trap();
#else
      throw std::runtime_error(message);
#endif
    }
  } // namespace detail
} // namespace cu_stl
