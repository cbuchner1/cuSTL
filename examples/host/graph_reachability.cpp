// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// BFS reachability over a small directed graph.

#include "example_heap.hpp"

#include <cu_stl/queue>
#include <cu_stl/unordered_map>
#include <cu_stl/unordered_set>
#include <cu_stl/vector>

#include <cstdio>

int main()
{
  ExampleHeap heap;
  cu_stl::unordered_map<int, cu_stl::vector<int>> graph;
  graph[0].push_back(1);
  graph[0].push_back(2);
  graph[1].push_back(3);
  graph[2].push_back(3);
  graph[3].push_back(4);
  graph[4].push_back(0);

  cu_stl::unordered_set<int> visited;
  cu_stl::queue<int> frontier;
  visited.insert(0);
  frontier.push(0);
  while(!frontier.empty())
  {
    const int node = frontier.front();
    frontier.pop();
    const auto edges = graph.find(node);
    if(edges == graph.end())
      continue;
    for(int next : edges->second)
    {
      if(!visited.contains(next))
      {
        visited.insert(next);
        frontier.push(next);
      }
    }
  }

  std::printf("reachable from 0 (%d):", static_cast<int>(visited.size()));
  for(int node : visited)
    std::printf(" %d", node);
  std::printf("\n");
  return 0;
}
