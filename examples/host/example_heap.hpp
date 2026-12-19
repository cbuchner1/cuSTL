// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#pragma once

#include <cu_managed/host.hpp>

#include <cstddef>

// Small host-side helper for examples: use the managed heap when a device is
// available, otherwise let cuSTL run on CUDAManagedHeap's malloc fallback.
class ExampleHeap
{
public:
  explicit ExampleHeap(std::size_t bytes = 8U * 1024U * 1024U)
  {
    if(cu_managed::host::available())
    {
      cu_managed::host::initHeap(bytes);
      active_ = true;
    }
  }

  ~ExampleHeap()
  {
    if(active_)
      cu_managed::host::destroyHeap();
  }

  ExampleHeap(const ExampleHeap&) = delete;
  ExampleHeap& operator=(const ExampleHeap&) = delete;

private:
  bool active_ = false;
};
