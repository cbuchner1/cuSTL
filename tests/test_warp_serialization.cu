// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Low-level tests for the pre-Volta warp-serialized lock region. The same
// source is built with system-scope and device-scope container locks.

#include <cu_managed/host.hpp>
#include <cu_stl/detail/synchronization.hpp>

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdio>
#include <cstring>
#include <new>

namespace
{
  constexpr unsigned int max_threads = 1024;

  struct warp_test_state
  {
    cu_stl::detail::mutex mutex;
    cu_stl::detail::mutex nested_mutex;
    unsigned int entered = 0;
    unsigned int nested_entered = 0;
    unsigned int fell_through = 0;
    unsigned int early_returned = 0;
    unsigned int divergent_a = 0;
    unsigned int divergent_b = 0;
  };

  bool managed_heap_available()
  {
    if(!cu_managed::host::heapInitialized())
    {
      std::fprintf(stderr, "skipping: no managed heap is active\n");
      return false;
    }
    return true;
  }

  __device__ void hold_lock(warp_test_state* state, unsigned int* hit)
  {
    CU_STL_DETAIL_PASCAL_WARP_LOCKED(
        cu_stl::detail::lock_guard guard(state->mutex))
    {
      atomicAdd(&state->entered, 1u);
      if(hit != nullptr)
        *hit += 1u;
    }
  }

  __global__ void all_lanes_kernel(warp_test_state* state,
                                   unsigned int* hits, unsigned int count)
  {
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    if(index >= count)
      return;
    hold_lock(state, hits + index);
  }

  __device__ unsigned int locked_return(warp_test_state* state,
                                        unsigned int index)
  {
    CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN(
        (unsigned int), cu_stl::detail::lock_guard guard(state->mutex), {
          atomicAdd(&state->entered, 1u);
          return index + 1u;
        });
  }

  __global__ void all_lanes_return_kernel(warp_test_state* state,
                                          unsigned int* results,
                                          unsigned int count)
  {
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    if(index >= count)
      return;
    results[index] = locked_return(state, index);
  }

  __device__ unsigned int mixed_return(warp_test_state* state,
                                       unsigned int index)
  {
    CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN(
        (unsigned int), cu_stl::detail::lock_guard guard(state->mutex), {
          atomicAdd(&state->entered, 1u);
          if((index & 3u) == 0u)
          {
            atomicAdd(&state->early_returned, 1u);
            return index;
          }
          atomicAdd(&state->fell_through, 1u);
          return 0xFFFFFFFFu;
        });
  }

  __global__ void mixed_return_kernel(warp_test_state* state,
                                      unsigned int* results,
                                      unsigned int count)
  {
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    if(index >= count)
      return;
    results[index] = mixed_return(state, index);
  }

  __device__ unsigned int ignored_return(warp_test_state* state)
  {
    CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN(
        (unsigned int), cu_stl::detail::lock_guard guard(state->mutex), {
          atomicAdd(&state->entered, 1u);
          return 1u;
        });
  }

  __global__ void ignored_return_kernel(warp_test_state* state)
  {
    ignored_return(state);
  }

  __device__ void void_early_return(warp_test_state* state)
  {
    CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN(
        (void), cu_stl::detail::lock_guard guard(state->mutex), {
          atomicAdd(&state->entered, 1u);
          return;
        });
  }

  __global__ void void_early_return_kernel(warp_test_state* state)
  {
    void_early_return(state);
  }

  __global__ void nested_kernel(warp_test_state* state, unsigned int* hits,
                                unsigned int count)
  {
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    if(index >= count)
      return;
    CU_STL_DETAIL_PASCAL_WARP_LOCKED(
        cu_stl::detail::lock_guard outer(state->mutex))
    {
      atomicAdd(&state->entered, 1u);
      CU_STL_DETAIL_PASCAL_WARP_LOCKED(
          cu_stl::detail::lock_guard inner(state->nested_mutex))
      {
        atomicAdd(&state->nested_entered, 1u);
        hits[index] += 1u;
      }
      atomicAdd(&state->fell_through, 1u);
    }
  }

  __device__ __noinline__ void divergent_a(warp_test_state* state,
                                           unsigned int* hit)
  {
    CU_STL_DETAIL_PASCAL_WARP_LOCKED(
        cu_stl::detail::lock_guard guard(state->mutex))
    {
      atomicAdd(&state->entered, 1u);
      atomicAdd(&state->divergent_a, 1u);
      *hit += 1u;
    }
  }

  __device__ __noinline__ void divergent_b(warp_test_state* state,
                                           unsigned int* hit)
  {
    CU_STL_DETAIL_PASCAL_WARP_LOCKED(
        cu_stl::detail::lock_guard guard(state->mutex))
    {
      atomicAdd(&state->entered, 1u);
      atomicAdd(&state->divergent_b, 1u);
      *hit += 1u;
    }
  }

  __global__ void divergent_kernel(warp_test_state* state, unsigned int* hits,
                                   unsigned int count)
  {
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    if(index >= count)
      return;
    if((index & 1u) != 0u)
      divergent_a(state, hits + index);
    else
      divergent_b(state, hits + index);
  }

  __global__ void partial_kernel(warp_test_state* state, unsigned int* hits,
                                 unsigned int active_count)
  {
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    if(index >= active_count)
      return;
    hold_lock(state, hits + index);
  }

  class WarpSerializationTest : public ::testing::Test
  {
  protected:
    void SetUp() override
    {
      if(!managed_heap_available())
        GTEST_SKIP();
      ASSERT_EQ(cudaSuccess,
                cudaMallocManaged(reinterpret_cast<void**>(&state_),
                                  sizeof(warp_test_state)));
      state_ = new(state_) warp_test_state();
      ASSERT_EQ(cudaSuccess,
                cudaMallocManaged(reinterpret_cast<void**>(&hits_),
                                  max_threads * sizeof(unsigned int)));
      std::memset(hits_, 0, max_threads * sizeof(unsigned int));
    }

    void TearDown() override
    {
      if(state_ != nullptr)
      {
        state_->~warp_test_state();
        cudaFree(state_);
        state_ = nullptr;
      }
      if(hits_ != nullptr)
      {
        cudaFree(hits_);
        hits_ = nullptr;
      }
    }

    void reset()
    {
      state_->entered = 0;
      state_->nested_entered = 0;
      state_->fell_through = 0;
      state_->early_returned = 0;
      state_->divergent_a = 0;
      state_->divergent_b = 0;
      std::memset(hits_, 0, max_threads * sizeof(unsigned int));
    }

    warp_test_state* state_ = nullptr;
    unsigned int* hits_ = nullptr;
  };

  TEST_F(WarpSerializationTest, AllLanesExecuteOnce)
  {
    const unsigned int block_sizes[] = {32u, 128u, 256u};
    for(const unsigned int block_size : block_sizes)
    {
      for(int launch = 0; launch < 4; ++launch)
      {
        reset();
        all_lanes_kernel<<<1, block_size>>>(state_, hits_, block_size);
        ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
        EXPECT_EQ(state_->entered, block_size);
        for(unsigned int lane = 0; lane < block_size; ++lane)
          ASSERT_EQ(hits_[lane], 1u)
              << "block=" << block_size << " lane=" << lane;
      }
    }
  }

  TEST_F(WarpSerializationTest, AllLanesReturn)
  {
    const unsigned int block_sizes[] = {32u, 128u, 256u};
    for(const unsigned int block_size : block_sizes)
    {
      for(int launch = 0; launch < 4; ++launch)
      {
        reset();
        all_lanes_return_kernel<<<1, block_size>>>(state_, hits_, block_size);
        ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
        EXPECT_EQ(state_->entered, block_size);
        for(unsigned int lane = 0; lane < block_size; ++lane)
          ASSERT_EQ(hits_[lane], lane + 1u)
              << "block=" << block_size << " lane=" << lane;
      }
    }
  }

  TEST_F(WarpSerializationTest, MixedEarlyReturn)
  {
    constexpr unsigned int thread_count = 128;
    for(int launch = 0; launch < 4; ++launch)
    {
      reset();
      mixed_return_kernel<<<1, thread_count>>>(state_, hits_, thread_count);
      ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
      EXPECT_EQ(state_->entered, thread_count);
      EXPECT_EQ(state_->early_returned, thread_count / 4);
      EXPECT_EQ(state_->fell_through, thread_count - thread_count / 4);
      for(unsigned int lane = 0; lane < thread_count; ++lane)
      {
        const unsigned int expected =
            (lane & 3u) == 0u ? lane : 0xFFFFFFFFu;
        ASSERT_EQ(hits_[lane], expected) << "lane=" << lane;
      }
    }
  }

  TEST_F(WarpSerializationTest, UnusedReturn)
  {
    constexpr unsigned int thread_count = 128;
    for(int launch = 0; launch < 4; ++launch)
    {
      reset();
      ignored_return_kernel<<<1, thread_count>>>(state_);
      ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
      EXPECT_EQ(state_->entered, thread_count);
    }
  }

  TEST_F(WarpSerializationTest, VoidEarlyReturn)
  {
    constexpr unsigned int thread_count = 128;
    for(int launch = 0; launch < 4; ++launch)
    {
      reset();
      void_early_return_kernel<<<1, thread_count>>>(state_);
      ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
      EXPECT_EQ(state_->entered, thread_count);
    }
  }

  TEST_F(WarpSerializationTest, NestedRegions)
  {
    constexpr unsigned int thread_count = 128;
    for(int launch = 0; launch < 4; ++launch)
    {
      reset();
      nested_kernel<<<1, thread_count>>>(state_, hits_, thread_count);
      ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
      EXPECT_EQ(state_->entered, thread_count);
      EXPECT_EQ(state_->nested_entered, thread_count);
      EXPECT_EQ(state_->fell_through, thread_count);
      for(unsigned int lane = 0; lane < thread_count; ++lane)
        ASSERT_EQ(hits_[lane], 1u) << "lane=" << lane;
    }
  }

  TEST_F(WarpSerializationTest, DivergentCallSites)
  {
    constexpr unsigned int thread_count = 128;
    for(int launch = 0; launch < 4; ++launch)
    {
      reset();
      divergent_kernel<<<1, thread_count>>>(state_, hits_, thread_count);
      ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
      EXPECT_EQ(state_->entered, thread_count);
      EXPECT_EQ(state_->divergent_a, thread_count / 2);
      EXPECT_EQ(state_->divergent_b, thread_count / 2);
      for(unsigned int lane = 0; lane < thread_count; ++lane)
        ASSERT_EQ(hits_[lane], 1u) << "lane=" << lane;
    }
  }

  TEST_F(WarpSerializationTest, MultipleWarpsContend)
  {
    constexpr unsigned int block_count = 4;
    constexpr unsigned int block_size = 256;
    constexpr unsigned int thread_count = block_count * block_size;
    for(int launch = 0; launch < 4; ++launch)
    {
      reset();
      all_lanes_kernel<<<block_count, block_size>>>(
          state_, hits_, thread_count);
      ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
      EXPECT_EQ(state_->entered, thread_count);
      for(unsigned int lane = 0; lane < thread_count; ++lane)
        ASSERT_EQ(hits_[lane], 1u) << "lane=" << lane;
    }
  }

  TEST_F(WarpSerializationTest, PartialWarpAndEmptyMask)
  {
    struct launch_case
    {
      unsigned int block_size;
      unsigned int active_count;
    };
    const launch_case cases[] = {
        {32u, 17u},
        {40u, 35u},
        {40u, 32u},
    };
    for(const launch_case& test_case : cases)
    {
      for(int launch = 0; launch < 4; ++launch)
      {
        reset();
        partial_kernel<<<1, test_case.block_size>>>(
            state_, hits_, test_case.active_count);
        ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
        EXPECT_EQ(state_->entered, test_case.active_count);
        for(unsigned int lane = 0; lane < test_case.block_size; ++lane)
        {
          const unsigned int expected =
              lane < test_case.active_count ? 1u : 0u;
          ASSERT_EQ(hits_[lane], expected)
              << "block=" << test_case.block_size
              << " active=" << test_case.active_count << " lane=" << lane;
        }
      }
    }
  }
} // namespace
