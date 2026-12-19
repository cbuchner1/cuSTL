// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Build, edit and reverse a simple playlist.

#include "example_heap.hpp"

#include <cu_stl/algorithm>
#include <cu_stl/list>
#include <cu_stl/string>

#include <cstdio>

int main()
{
  ExampleHeap heap;
  cu_stl::list<cu_stl::string> playlist;
  playlist.push_back(cu_stl::string("Morning Run"));
  playlist.push_back(cu_stl::string("Night Drive"));
  playlist.insert(playlist.begin(), cu_stl::string("Intro"));
  playlist.push_back(cu_stl::string("Outro"));

  playlist.erase(playlist.begin()); // remove "Intro"
  auto it = playlist.begin();
  playlist.erase(it); // remove "Morning Run"

  cu_stl::reverse(playlist.begin(), playlist.end());
  std::printf("playlist (%d tracks):", static_cast<int>(playlist.size()));
  for(const cu_stl::string& track : playlist)
    std::printf(" [%s]", track.c_str());
  std::printf("\nfirst=%s last=%s\n", playlist.front().c_str(),
              playlist.back().c_str());
  return 0;
}
