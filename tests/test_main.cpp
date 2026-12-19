// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Shared GoogleTest entry point. It initializes the global managed heap when a
// CUDA device with managed memory is available and otherwise leaves cuSTL on
// host fallback storage. Device-only tests skip themselves in that case.

#include <cu_managed/host.hpp>

#include <gtest/gtest.h>

#include <cstdio>
#include <exception>

namespace
{
  class ManagedHeapEnvironment : public ::testing::Environment
  {
  public:
    void SetUp() override
    {
      if(!cu_managed::host::available())
        return;
      try
      {
        cu_managed::host::initHeap(64U * 1024U * 1024U);
        managed_ = true;
      }
      catch(const std::exception& error)
      {
        std::fprintf(stderr, "managed heap initialization failed: %s\n",
                     error.what());
        ADD_FAILURE() << "could not initialize the managed heap";
      }
    }

    void TearDown() override
    {
      if(!managed_)
        return;
      try
      {
        cu_managed::host::destroyHeap();
      }
      catch(const std::exception& error)
      {
        std::fprintf(stderr, "managed heap destruction failed: %s\n",
                     error.what());
        ADD_FAILURE() << "could not destroy the managed heap";
      }
      managed_ = false;
    }

  private:
    bool managed_ = false;
  };
} // namespace

int main(int argc, char** argv)
{
  ::testing::InitGoogleTest(&argc, argv);
  ::testing::AddGlobalTestEnvironment(new ManagedHeapEnvironment());
  return RUN_ALL_TESTS();
}
