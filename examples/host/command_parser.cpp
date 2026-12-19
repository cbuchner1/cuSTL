// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Parse a command line and count repeated flags.

#include "example_heap.hpp"

#include <cu_stl/string>
#include <cu_stl/string_view>
#include <cu_stl/unordered_multiset>

#include <cstddef>
#include <cstdio>

int main()
{
  ExampleHeap heap;
  const cu_stl::string_view command =
      "--verbose --output out.txt --verbose";
  cu_stl::unordered_multiset<cu_stl::string> flags;
  cu_stl::string output;

  std::size_t start = 0;
  while(start < command.size())
  {
    while(start < command.size() && command[start] == ' ')
      ++start;
    std::size_t end = start;
    while(end < command.size() && command[end] != ' ')
      ++end;
    if(end > start)
    {
      const cu_stl::string_view token = command.substr(start, end - start);
      if(token.size() >= 2 && token[0] == '-' && token[1] == '-')
        flags.insert(cu_stl::string(token.data(), token.size()));
      else
        output = cu_stl::string(token.data(), token.size());
    }
    start = end;
  }

  std::printf("verbose_count=%d flag_count=%d output=%s\n",
              static_cast<int>(flags.count(cu_stl::string("--verbose"))),
              static_cast<int>(flags.size()), output.c_str());
  return 0;
}
