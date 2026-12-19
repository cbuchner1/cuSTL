// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#pragma once

// cuSTL uses CUDAManagedHeap's host/device system-scope lock types. The only
// local layer is the optional compile-out switch: with synchronization
// disabled, the guard types become no-ops and do not touch the mutex.

#include "config.hpp"

#include <cu_managed/sync.cuh>

namespace cu_stl
{
  namespace detail
  {
    using cu_managed::system_mutex;

#if CU_STL_ENABLE_SYNCHRONIZATION
    using cu_managed::dual_system_lock;
    using cu_managed::system_lock_guard;
#else
    class system_lock_guard
    {
    public:
      __host__ __device__ explicit system_lock_guard(system_mutex&) noexcept {}
      system_lock_guard(const system_lock_guard&) = delete;
      system_lock_guard& operator=(const system_lock_guard&) = delete;
      __host__ __device__ ~system_lock_guard() {}
    };

    class dual_system_lock
    {
    public:
      __host__ __device__ explicit dual_system_lock(system_mutex&,
                                                    system_mutex&) noexcept
      {
      }
      dual_system_lock(const dual_system_lock&) = delete;
      dual_system_lock& operator=(const dual_system_lock&) = delete;
      __host__ __device__ ~dual_system_lock() {}
    };
#endif
  } // namespace detail
} // namespace cu_stl
