// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#pragma once

// Internal cooperative-launch mechanics. Public callers select the scope
// through cu_stl::launch<Scope>() / launch_ex<Scope>() in <cu_stl/cooperative>.

#include "config.hpp"

#include <cu_stl/execution>
#include <cu_stl/tuple>
#include <cu_stl/type_traits>
#include <cu_stl/utility>

#include <cuda_runtime.h>

#include <cstddef>
#include <utility>

namespace cu_stl
{
  namespace detail
  {
    template<class Kernel>
    __host__ cudaError_t cooperative_max_blocks_checked_impl(
        Kernel kernel, dim3 block, std::size_t dynamic_shared,
        int& maximum_blocks)
    {
      maximum_blocks = 0;
      int device = 0;
      cudaError_t error = cudaGetDevice(&device);
      if(error != cudaSuccess)
        return error;

      int supported = 0;
      error = cudaDeviceGetAttribute(&supported, cudaDevAttrCooperativeLaunch,
                                     device);
      if(error != cudaSuccess)
        return error;
      if(supported == 0)
        return cudaErrorNotSupported;

      const int block_size =
          static_cast<int>(block.x * block.y * block.z);
      if(block_size <= 0)
        return cudaErrorInvalidConfiguration;
      int blocks_per_sm = 0;
      error = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &blocks_per_sm, kernel, block_size, dynamic_shared);
      if(error != cudaSuccess)
        return error;

      int multiprocessor_count = 0;
      error = cudaDeviceGetAttribute(&multiprocessor_count,
                                     cudaDevAttrMultiProcessorCount,
                                     device);
      if(error != cudaSuccess)
        return error;

      maximum_blocks = blocks_per_sm * multiprocessor_count;
      return cudaSuccess;
    }

    template<class Kernel>
    __host__ int cooperative_max_blocks_impl(
        Kernel kernel, dim3 block, std::size_t dynamic_shared)
    {
      int maximum_blocks = 0;
      if(cooperative_max_blocks_checked_impl(
             kernel, block, dynamic_shared, maximum_blocks) != cudaSuccess)
        return 0;
      return maximum_blocks;
    }

    template<class Kernel, class Arguments, std::size_t... I>
    __host__ cudaError_t launch_cooperative_impl(
        Kernel kernel,
        dim3 grid,
        dim3 block,
        cudaStream_t stream,
        std::size_t dynamic_shared,
        Arguments& arguments,
        std::index_sequence<I...>)
    {
      if constexpr(sizeof...(I) == 0)
      {
        return ::cudaLaunchCooperativeKernel(
            reinterpret_cast<const void*>(kernel), grid, block, nullptr,
            dynamic_shared, stream);
      }
      else
      {
        void* kernel_arguments[] = {
            static_cast<void*>(&cu_stl::get<I>(arguments))...};
        return ::cudaLaunchCooperativeKernel(
            reinterpret_cast<const void*>(kernel), grid, block,
            kernel_arguments, dynamic_shared, stream);
      }
    }

    template<class Kernel, class Arguments, std::size_t... I>
    __host__ cudaError_t launch_kernel_impl(
        Kernel kernel,
        dim3 grid,
        dim3 block,
        cudaStream_t stream,
        std::size_t dynamic_shared,
        Arguments& arguments,
        std::index_sequence<I...>)
    {
      if constexpr(sizeof...(I) == 0)
      {
        return ::cudaLaunchKernel(
            reinterpret_cast<const void*>(kernel), grid, block, nullptr,
            dynamic_shared, stream);
      }
      else
      {
        void* kernel_arguments[] = {
            static_cast<void*>(&cu_stl::get<I>(arguments))...};
        return ::cudaLaunchKernel(
            reinterpret_cast<const void*>(kernel), grid, block,
            kernel_arguments, dynamic_shared, stream);
      }
    }

    template<class Scope>
    struct is_launch_scope : false_type
    {
    };

    template<>
    struct is_launch_scope<execution::block_scope> : true_type
    {
    };

    template<>
    struct is_launch_scope<execution::coalesced_scope> : true_type
    {
    };

    template<unsigned int Size>
    struct is_launch_scope<execution::tile_scope<Size>> : true_type
    {
    };

    template<>
    struct is_launch_scope<execution::grid_scope> : true_type
    {
    };

    template<>
    struct is_launch_scope<execution::thread_scope> : true_type
    {
    };

    template<class Kernel, class... Args>
    __host__ cudaError_t launch_cooperative_ex(
        Kernel kernel,
        dim3 grid,
        dim3 block,
        cudaStream_t stream,
        std::size_t dynamic_shared,
        Args&&... args)
    {
      if(grid.x == 0 || grid.y == 0 || grid.z == 0 ||
         block.x == 0 || block.y == 0 || block.z == 0)
        return cudaErrorInvalidConfiguration;

      int maximum_blocks = 0;
      cudaError_t error = cooperative_max_blocks_checked_impl(
          kernel, block, dynamic_shared, maximum_blocks);
      if(error != cudaSuccess)
        return error;

      const std::size_t grid_blocks = static_cast<std::size_t>(grid.x) *
                                      static_cast<std::size_t>(grid.y) *
                                      static_cast<std::size_t>(grid.z);
      if(maximum_blocks <= 0 ||
         grid_blocks > static_cast<std::size_t>(maximum_blocks))
        return cudaErrorInvalidConfiguration;

      auto arguments =
          cu_stl::make_tuple(cu_stl::forward<Args>(args)...);
      return launch_cooperative_impl(
          kernel, grid, block, stream, dynamic_shared, arguments,
          std::make_index_sequence<sizeof...(Args)>{});
    }
  } // namespace detail
} // namespace cu_stl
