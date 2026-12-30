// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#pragma once

// Internal launch mechanics. Public callers select the scope through
// cu_stl::launch<Scope>() / launch_ex<Scope>() in <cu_stl/cooperative>.
//
// The launch itself is delegated to the neutral cuLaunch launcher. This header
// only translates cuSTL's scope tags and raw launch shape into a cuLaunch plan.

#include "config.hpp"

#include <cu_stl/execution>
#include <cu_stl/tuple>
#include <cu_stl/type_traits>
#include <cu_stl/utility>

#include <cu_launch/device_properties.hpp>
#include <cu_launch/launch_plan.hpp>
#include <cu_launch/launch_request.hpp>
#include <cu_launch/launcher.hpp>

#include <cuda_runtime.h>

#include <cstddef>
#include <limits>
#include <utility>

namespace cu_stl
{
  namespace detail
  {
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

    // coalesced_scope is a cooperative-group execution policy, not a neutral
    // team-size scope. Its existing launch helper is ordinary; the plan uses
    // the neutral Unspecified scope rather than pretending it is Block.
    constexpr cu_launch::ScopeKind launch_scope_kind(
        execution::block_scope) noexcept
    {
      return cu_launch::ScopeKind::Block;
    }

    constexpr cu_launch::ScopeKind launch_scope_kind(
        execution::coalesced_scope) noexcept
    {
      return cu_launch::ScopeKind::Unspecified;
    }

    template<unsigned int Size>
    constexpr cu_launch::ScopeKind launch_scope_kind(
        execution::tile_scope<Size>) noexcept
    {
      return cu_launch::ScopeKind::Tile;
    }

    constexpr cu_launch::ScopeKind launch_scope_kind(
        execution::grid_scope) noexcept
    {
      return cu_launch::ScopeKind::Grid;
    }

    constexpr cu_launch::ScopeKind launch_scope_kind(
        execution::thread_scope) noexcept
    {
      return cu_launch::ScopeKind::Thread;
    }

    template<class Scope>
    constexpr unsigned int launch_scope_tile_size(Scope) noexcept
    {
      return 1;
    }

    template<unsigned int Size>
    constexpr unsigned int launch_scope_tile_size(
        execution::tile_scope<Size>) noexcept
    {
      return Size;
    }

    template<class Scope>
    __host__ cudaError_t make_launch_plan_with_shape(
        dim3 grid,
        dim3 block,
        std::size_t dynamic_shared,
        cu_launch::LaunchPlan& out)
    {
      static_assert(is_launch_scope<Scope>::value,
                    "unknown cuSTL launch scope");
      cu_launch::LaunchRequest request;
      request.scope = launch_scope_kind(Scope{});
      request.tileSize = launch_scope_tile_size(Scope{});
      request.grid = cu_launch::Dim3{grid.x, grid.y, grid.z};
      request.block = cu_launch::Dim3{block.x, block.y, block.z};
      request.dynamicSharedBytes = dynamic_shared;

      cu_launch::LaunchPlan plan;
      const cudaError_t error =
          cu_launch::make_launch_plan_from_shape(request, plan);
      if(error != cudaSuccess)
        return error;
      out = plan;
      return cudaSuccess;
    }

    template<class Scope, class Kernel, class... Args>
    __host__ cudaError_t launch_with_shape(
        Kernel kernel,
        dim3 grid,
        dim3 block,
        cudaStream_t stream,
        std::size_t dynamic_shared,
        Args&&... args)
    {
      cu_launch::LaunchPlan plan;
      const cudaError_t error = make_launch_plan_with_shape<Scope>(
          grid, block, dynamic_shared, plan);
      if(error != cudaSuccess)
        return error;
      return cu_launch::launch_with_plan(
          kernel, plan, stream, cu_stl::forward<Args>(args)...);
    }

    template<class Scope>
    __host__ inline bool launch_shape_matches(
        const cu_launch::LaunchPlan& plan) noexcept
    {
      return plan.scope == launch_scope_kind(Scope{}) &&
             plan.tileSize == launch_scope_tile_size(Scope{});
    }

    template<class Kernel>
    __host__ int cooperative_max_blocks_impl(
        Kernel kernel, dim3 block, std::size_t dynamic_shared)
    {
      cu_launch::DeviceProperties device;
      if(cu_launch::query_current_device_properties(device) != cudaSuccess)
        return 0;
      if(!device.supportsCooperativeLaunch)
        return 0;

      cu_launch::OccupancyInfo occupancy;
      const unsigned int block_threads =
          block.x * block.y * block.z;
      if(cu_launch::query_occupancy(
             kernel, block_threads, dynamic_shared, device, occupancy) !=
         cudaSuccess)
        return 0;
      if(occupancy.maxActiveGridBlocks >
         static_cast<unsigned long long>(std::numeric_limits<int>::max()))
        return std::numeric_limits<int>::max();
      return static_cast<int>(occupancy.maxActiveGridBlocks);
    }
  } // namespace detail
} // namespace cu_stl
