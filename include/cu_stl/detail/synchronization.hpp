// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#pragma once

// Per-container lock selection. The default uses cuManaged's
// system-scope lock, which is coherent across host threads, CUDA threads, and
// devices. Defining CU_STL_DEVICE_SCOPE_LOCKS to 1 selects a cuSTL-local
// device-scope lock instead. That is an opt-out from system-scope atomics for
// device-only contention; host/device and multi-device concurrent access are
// not coherent in that mode.
//
// Container critical sections are wrapped in the pre-Volta warp-serialized
// lock region from pascal_warp_serialization.hpp. On sm_70+ and on the host the
// wrapper is the ordinary lock-guard scope; only sm_60/sm_61 emit the lane
// loop that avoids same-warp lock deadlock.

#include "config.hpp"

#if CU_STL_DEVICE_SCOPE_LOCKS
#include <atomic>
#include <cstdint>
#if !defined(__CUDA_ARCH__)
#include <thread>
#endif
#if defined(__CUDACC__)
#include <cuda/atomic>
#include <cuda_runtime.h>
#endif
#else
#include <cu_managed/sync.cuh>
#endif

#include "pascal_warp_serialization.hpp"

namespace cu_stl
{
  namespace detail
  {
#if CU_STL_DEVICE_SCOPE_LOCKS
    class mutex
    {
    public:
      __host__ __device__ mutex() noexcept {}
      mutex(const mutex&) = delete;
      mutex& operator=(const mutex&) = delete;

      __host__ __device__ void lock() noexcept
      {
#if defined(__CUDA_ARCH__)
        cuda::atomic_ref<unsigned int, cuda::thread_scope_device> word(state_);
        for(;;)
        {
          if(word.exchange(1u, cuda::memory_order_acquire) == 0u)
            return;
          while(word.load(cuda::memory_order_relaxed) != 0u)
            backoff();
        }
#else
        std::atomic_ref<unsigned int> word(state_);
        for(;;)
        {
          if(word.exchange(1u, std::memory_order_acquire) == 0u)
            return;
          while(word.load(std::memory_order_relaxed) != 0u)
            backoff();
        }
#endif
      }

      __host__ __device__ bool try_lock() noexcept
      {
#if defined(__CUDA_ARCH__)
        cuda::atomic_ref<unsigned int, cuda::thread_scope_device> word(state_);
        return word.exchange(1u, cuda::memory_order_acquire) == 0u;
#else
        std::atomic_ref<unsigned int> word(state_);
        return word.exchange(1u, std::memory_order_acquire) == 0u;
#endif
      }

      __host__ __device__ void unlock() noexcept
      {
#if defined(__CUDA_ARCH__)
        cuda::atomic_ref<unsigned int, cuda::thread_scope_device> word(state_);
        word.store(0u, cuda::memory_order_release);
#else
        std::atomic_ref<unsigned int> word(state_);
        word.store(0u, std::memory_order_release);
#endif
      }

    private:
      __host__ __device__ static void backoff() noexcept
      {
#if defined(__CUDA_ARCH__)
#if __CUDA_ARCH__ >= 700
        __nanosleep(64);
#else
        // sm_60/sm_61 have no hardware sleep. Spin on clock64() for a bounded
        // interval instead of hammering the contended atomic word.
        const unsigned long long start = clock64();
        while(clock64() - start < 128ull) {}
#endif
#else
        std::this_thread::yield();
#endif
      }

      unsigned int state_ = 0;
    };

    class dual_lock
    {
    public:
      __host__ __device__ explicit dual_lock(mutex& lhs, mutex& rhs) noexcept
          : first_(nullptr), second_(nullptr)
      {
        if(&lhs == &rhs)
        {
          lhs.lock();
          first_ = &lhs;
          return;
        }
        if(reinterpret_cast<std::uintptr_t>(&lhs) <
           reinterpret_cast<std::uintptr_t>(&rhs))
        {
          first_ = &lhs;
          second_ = &rhs;
        }
        else
        {
          first_ = &rhs;
          second_ = &lhs;
        }
        first_->lock();
        second_->lock();
      }

      dual_lock(const dual_lock&) = delete;
      dual_lock& operator=(const dual_lock&) = delete;

      __host__ __device__ ~dual_lock()
      {
        if(second_ != nullptr)
          second_->unlock();
        if(first_ != nullptr)
          first_->unlock();
      }

    private:
      mutex* first_;
      mutex* second_;
    };

    class lock_guard
    {
    public:
      __host__ __device__ explicit lock_guard(mutex& value) noexcept
          : mutex_(&value)
      {
        mutex_->lock();
      }

      lock_guard(const lock_guard&) = delete;
      lock_guard& operator=(const lock_guard&) = delete;

      __host__ __device__ ~lock_guard()
      {
        mutex_->unlock();
      }

    private:
      mutex* mutex_;
    };
#else
    using mutex = cu_managed::system_mutex;
    using dual_lock = cu_managed::dual_system_lock;
    using lock_guard = cu_managed::system_lock_guard;
#endif
  } // namespace detail
} // namespace cu_stl
