// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_stl/list>
#include <cu_stl/map>
#include <cu_stl/set>
#include <cu_stl/vector>

#include <benchmark/benchmark.h>

namespace
{
  constexpr int element_count = 1024;

  void benchmark_vector_push_back(benchmark::State& state)
  {
    for(auto iteration : state)
    {
      (void)iteration;
      cu_stl::vector<int> values;
      values.reserve(static_cast<std::size_t>(element_count));
      for(int i = 0; i < element_count; ++i)
        values.push_back(i);
      benchmark::DoNotOptimize(values.size());
    }
    state.SetItemsProcessed(state.iterations() * element_count);
  }

  void benchmark_list_push_back(benchmark::State& state)
  {
    for(auto iteration : state)
    {
      (void)iteration;
      cu_stl::list<int> values;
      for(int i = 0; i < element_count; ++i)
        values.push_back(i);
      benchmark::DoNotOptimize(values.size());
    }
    state.SetItemsProcessed(state.iterations() * element_count);
  }

  void benchmark_map_insert(benchmark::State& state)
  {
    for(auto iteration : state)
    {
      (void)iteration;
      cu_stl::map<int, int> values;
      for(int i = 0; i < element_count; ++i)
        values.emplace(i, i * 2);
      benchmark::DoNotOptimize(values.size());
    }
    state.SetItemsProcessed(state.iterations() * element_count);
  }

  void benchmark_set_insert(benchmark::State& state)
  {
    for(auto iteration : state)
    {
      (void)iteration;
      cu_stl::set<int> values;
      for(int i = 0; i < element_count; ++i)
        values.insert(i);
      benchmark::DoNotOptimize(values.size());
    }
    state.SetItemsProcessed(state.iterations() * element_count);
  }
} // namespace

BENCHMARK(benchmark_vector_push_back);
BENCHMARK(benchmark_list_push_back);
BENCHMARK(benchmark_map_insert);
BENCHMARK(benchmark_set_insert);
