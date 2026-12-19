// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_managed/host.hpp>

#include <benchmark/benchmark.h>

#include <cstdio>
#include <exception>

int main(int argc, char** argv)
{
  benchmark::Initialize(&argc, argv);

  bool managed = false;
  if(cu_managed::host::available())
  {
    try
    {
      cu_managed::host::initHeap(64U * 1024U * 1024U);
      managed = true;
    }
    catch(const std::exception& error)
    {
      std::fprintf(stderr, "managed heap initialization failed: %s\n",
                   error.what());
    }
  }

  benchmark::RunSpecifiedBenchmarks();
  benchmark::Shutdown();

  if(managed)
  {
    try
    {
      cu_managed::host::destroyHeap();
    }
    catch(const std::exception& error)
    {
      std::fprintf(stderr, "managed heap destruction failed: %s\n",
                   error.what());
    }
  }
  return 0;
}
