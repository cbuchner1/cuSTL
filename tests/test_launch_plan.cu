// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_stl/cooperative>

#include <cu_launch/launch_plan.hpp>

#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

namespace
{
  namespace cg = cooperative_groups;

  __global__ void stage_kernel(int* output, int value)
  {
    if(blockIdx.x == 0 && threadIdx.x == 0)
      output[0] = value;
  }

  __global__ void thread_scope_kernel(int* output)
  {
    if(blockIdx.x == 0 && threadIdx.x == 0)
      output[0] = 91;
  }

  __global__ void cooperative_kernel(int* output)
  {
    if(threadIdx.x == 0)
      output[blockIdx.x] = static_cast<int>(blockIdx.x);
    cg::this_grid().sync();
  }

  class LaunchPlanTest : public ::testing::Test
  {
  protected:
    void SetUp() override
    {
      int count = 0;
      if(::cudaGetDeviceCount(&count) != cudaSuccess || count == 0)
        GTEST_SKIP() << "no CUDA device available";
      ASSERT_EQ(cudaSuccess, cu_launch::query_current_device_properties(device));
    }

    cu_launch::ScratchPlan no_scratch(cu_launch::ScopeKind scope,
                                      unsigned int blockThreads) const
    {
      cu_launch::ScratchRequest request;
      request.mode = cu_launch::ScratchMode::Disabled;
      const auto mapping =
          cu_launch::make_scope_mapping(scope, blockThreads);
      return cu_launch::plan_scratch(request, mapping, device);
    }

    cu_launch::LaunchPlan make_plan(cu_launch::ScopeKind scope,
                                    cu_launch::Dim3 grid,
                                    cu_launch::Dim3 block) const
    {
      const auto scratch = no_scratch(scope, block.x * block.y * block.z);
      return cu_launch::make_launch_plan(
          device, scope, 1, grid, block, scratch);
    }

    cu_launch::DeviceProperties device;
  };

  TEST_F(LaunchPlanTest, PlanAwareBlockLaunch)
  {
    int* output = nullptr;
    ASSERT_EQ(cudaSuccess, ::cudaMalloc(&output, sizeof(int)));
    const auto plan = make_plan(
        cu_launch::ScopeKind::Block, {1, 1, 1}, {32, 1, 1});

    EXPECT_EQ(cudaSuccess,
              cu_stl::launch_with_plan<cu_stl::execution::block_scope>(
                  stage_kernel, plan, static_cast<cudaStream_t>(0),
                  output, 17));
    ASSERT_EQ(cudaSuccess, ::cudaDeviceSynchronize());

    int value = 0;
    ASSERT_EQ(cudaSuccess,
              ::cudaMemcpy(&value, output, sizeof(int),
                           cudaMemcpyDeviceToHost));
    EXPECT_EQ(value, 17);
    ASSERT_EQ(cudaSuccess, ::cudaFree(output));
  }

  TEST_F(LaunchPlanTest, ThreadScopeOrdinaryAndPlanAware)
  {
    int* output = nullptr;
    ASSERT_EQ(cudaSuccess, ::cudaMalloc(&output, sizeof(int)));
    ASSERT_EQ(cudaSuccess,
              cu_stl::launch<cu_stl::execution::thread_scope>(
                  thread_scope_kernel, dim3(1, 1, 1), dim3(1, 1, 1), output));
    ASSERT_EQ(cudaSuccess, ::cudaDeviceSynchronize());

    const auto plan = make_plan(
        cu_launch::ScopeKind::Thread, {1, 1, 1}, {32, 1, 1});
    EXPECT_EQ(cudaSuccess,
              cu_stl::launch_with_plan<cu_stl::execution::thread_scope>(
                  thread_scope_kernel, plan, static_cast<cudaStream_t>(0),
                  output));
    ASSERT_EQ(cudaSuccess, ::cudaDeviceSynchronize());

    int value = 0;
    ASSERT_EQ(cudaSuccess,
              ::cudaMemcpy(&value, output, sizeof(int),
                           cudaMemcpyDeviceToHost));
    EXPECT_EQ(value, 91);
    ASSERT_EQ(cudaSuccess, ::cudaFree(output));
  }

  TEST_F(LaunchPlanTest, PlanAwareCooperativeGridLaunch)
  {
    if(!device.supportsCooperativeLaunch)
      GTEST_SKIP() << "device does not support cooperative launch";

    int* output = nullptr;
    ASSERT_EQ(cudaSuccess, ::cudaMalloc(&output, 2 * sizeof(int)));
    const auto plan = make_plan(
        cu_launch::ScopeKind::Grid, {2, 1, 1}, {64, 1, 1});

    EXPECT_EQ(cudaSuccess,
              cu_stl::launch_with_plan<cu_stl::execution::grid_scope>(
                  cooperative_kernel, plan, static_cast<cudaStream_t>(0),
                  output));
    ASSERT_EQ(cudaSuccess, ::cudaDeviceSynchronize());

    int values[2] = {-1, -1};
    ASSERT_EQ(cudaSuccess,
              ::cudaMemcpy(values, output, 2 * sizeof(int),
                           cudaMemcpyDeviceToHost));
    EXPECT_EQ(values[0], 0);
    EXPECT_EQ(values[1], 1);
    ASSERT_EQ(cudaSuccess, ::cudaFree(output));
  }

  TEST_F(LaunchPlanTest, ScopeMismatchRejected)
  {
    const auto plan = make_plan(
        cu_launch::ScopeKind::Block, {1, 1, 1}, {32, 1, 1});
    EXPECT_EQ(cudaErrorInvalidConfiguration,
              cu_stl::launch_with_plan<cu_stl::execution::thread_scope>(
                  thread_scope_kernel, plan, static_cast<cudaStream_t>(0),
                  static_cast<int*>(nullptr)));
  }

  TEST_F(LaunchPlanTest, PreparedShapeLaunchHelpers)
  {
    int* output = nullptr;
    ASSERT_EQ(cudaSuccess, ::cudaMalloc(&output, sizeof(int)));

    cu_launch::PreparedLaunch prepared;
    ASSERT_EQ(cudaSuccess,
              (cu_stl::prepare_launch<cu_stl::execution::block_scope>(
                  stage_kernel, dim3(1, 1, 1), dim3(32, 1, 1), prepared)));
    ASSERT_TRUE(prepared.valid);

    EXPECT_EQ(cudaSuccess,
              (cu_stl::launch_ex<cu_stl::execution::block_scope>(
                  stage_kernel, prepared, static_cast<cudaStream_t>(0),
                  output, 23)));
    ASSERT_EQ(cudaSuccess, ::cudaDeviceSynchronize());
    int value = 0;
    ASSERT_EQ(cudaSuccess,
              ::cudaMemcpy(&value, output, sizeof(int),
                           cudaMemcpyDeviceToHost));
    EXPECT_EQ(value, 23);

    for(int i = 0; i < 64; ++i)
    {
      EXPECT_EQ(cudaSuccess,
                (cu_stl::launch<cu_stl::execution::block_scope>(
                    stage_kernel, prepared, output, i)));
    }
    ASSERT_EQ(cudaSuccess, ::cudaDeviceSynchronize());
    ASSERT_EQ(cudaSuccess,
              ::cudaMemcpy(&value, output, sizeof(int),
                           cudaMemcpyDeviceToHost));
    EXPECT_EQ(value, 63);

    EXPECT_EQ(cudaErrorInvalidConfiguration,
              (cu_stl::launch_ex<cu_stl::execution::thread_scope>(
                  stage_kernel, prepared, static_cast<cudaStream_t>(0),
                  output, 24)));

    cu_launch::PreparedLaunch invalid;
    EXPECT_EQ(cudaErrorInvalidConfiguration,
              (cu_stl::prepare_launch<cu_stl::execution::block_scope>(
                  stage_kernel, dim3(0, 1, 1), dim3(32, 1, 1), invalid)));
    EXPECT_FALSE(invalid.valid);
    ASSERT_EQ(cudaSuccess, ::cudaFree(output));
  }

  TEST_F(LaunchPlanTest, PreparedShapeOtherScopes)
  {
    int* output = nullptr;
    ASSERT_EQ(cudaSuccess, ::cudaMalloc(&output, 2 * sizeof(int)));

    cu_launch::PreparedLaunch threadPrepared;
    ASSERT_EQ(cudaSuccess,
              (cu_stl::prepare_launch<cu_stl::execution::thread_scope>(
                  thread_scope_kernel, dim3(1, 1, 1), dim3(32, 1, 1),
                  threadPrepared)));
    EXPECT_EQ(cudaSuccess,
              (cu_stl::launch_ex<cu_stl::execution::thread_scope>(
                  thread_scope_kernel, threadPrepared,
                  static_cast<cudaStream_t>(0), output)));
    ASSERT_EQ(cudaSuccess, ::cudaDeviceSynchronize());

    cu_launch::PreparedLaunch tilePrepared;
    ASSERT_EQ(cudaSuccess,
              (cu_stl::prepare_launch<cu_stl::execution::tile_scope<8>>(
                  stage_kernel, dim3(1, 1, 1), dim3(32, 1, 1),
                  tilePrepared)));
    EXPECT_EQ(cudaSuccess,
              (cu_stl::launch_ex<cu_stl::execution::tile_scope<8>>(
                  stage_kernel, tilePrepared, static_cast<cudaStream_t>(0),
                  output, 31)));
    ASSERT_EQ(cudaSuccess, ::cudaDeviceSynchronize());

    cu_launch::PreparedLaunch coalescedPrepared;
    ASSERT_EQ(cudaSuccess,
              (cu_stl::prepare_launch<cu_stl::execution::coalesced_scope>(
                  stage_kernel, dim3(1, 1, 1), dim3(32, 1, 1),
                  coalescedPrepared)));
    EXPECT_EQ(cudaSuccess,
              (cu_stl::launch_ex<cu_stl::execution::coalesced_scope>(
                  stage_kernel, coalescedPrepared,
                  static_cast<cudaStream_t>(0), output, 32)));
    ASSERT_EQ(cudaSuccess, ::cudaDeviceSynchronize());

    int value = 0;
    ASSERT_EQ(cudaSuccess,
              ::cudaMemcpy(&value, output, sizeof(int),
                           cudaMemcpyDeviceToHost));
    EXPECT_EQ(value, 32);

    if(device.supportsCooperativeLaunch)
    {
      cu_launch::PreparedLaunch gridPrepared;
      ASSERT_EQ(cudaSuccess,
                (cu_stl::prepare_launch<cu_stl::execution::grid_scope>(
                    cooperative_kernel, dim3(2, 1, 1), dim3(64, 1, 1),
                    gridPrepared)));
      EXPECT_EQ(cudaSuccess,
                (cu_stl::launch_ex<cu_stl::execution::grid_scope>(
                    cooperative_kernel, gridPrepared,
                    static_cast<cudaStream_t>(0), output)));
      ASSERT_EQ(cudaSuccess, ::cudaDeviceSynchronize());
      int values[2] = {-1, -1};
      ASSERT_EQ(cudaSuccess,
                ::cudaMemcpy(values, output, 2 * sizeof(int),
                             cudaMemcpyDeviceToHost));
      EXPECT_EQ(values[0], 0);
      EXPECT_EQ(values[1], 1);
    }
    ASSERT_EQ(cudaSuccess, ::cudaFree(output));
  }

  TEST_F(LaunchPlanTest, PreparedPlanAwareLaunch)
  {
    int* output = nullptr;
    ASSERT_EQ(cudaSuccess, ::cudaMalloc(&output, sizeof(int)));
    const auto plan = make_plan(
        cu_launch::ScopeKind::Block, {1, 1, 1}, {32, 1, 1});

    cu_launch::PreparedLaunch prepared;
    ASSERT_EQ(cudaSuccess,
              (cu_stl::prepare_launch<cu_stl::execution::block_scope>(
                  stage_kernel, plan, prepared)));
    ASSERT_TRUE(prepared.valid);

    EXPECT_EQ(cudaSuccess,
              (cu_stl::launch_with_plan<cu_stl::execution::block_scope>(
                  stage_kernel, prepared, static_cast<cudaStream_t>(0),
                  output, 77)));
    ASSERT_EQ(cudaSuccess, ::cudaDeviceSynchronize());
    int value = 0;
    ASSERT_EQ(cudaSuccess,
              ::cudaMemcpy(&value, output, sizeof(int),
                           cudaMemcpyDeviceToHost));
    EXPECT_EQ(value, 77);

    EXPECT_EQ(cudaErrorInvalidConfiguration,
              (cu_stl::launch_with_plan<cu_stl::execution::thread_scope>(
                  stage_kernel, prepared, static_cast<cudaStream_t>(0),
                  output, 78)));
    ASSERT_EQ(cudaSuccess, ::cudaFree(output));
  }
} // namespace
