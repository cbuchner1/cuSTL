// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Keep a title catalogue and a deduplicated author index.

#include "example_heap.hpp"

#include <cu_stl/map>
#include <cu_stl/set>
#include <cu_stl/string>

#include <cstdio>

int main()
{
  ExampleHeap heap;
  cu_stl::map<cu_stl::string, cu_stl::string> catalog;
  cu_stl::set<cu_stl::string> authors;

  catalog.emplace(cu_stl::string("Dune"), cu_stl::string("Frank Herbert"));
  catalog.emplace(cu_stl::string("1984"), cu_stl::string("George Orwell"));
  catalog.emplace(cu_stl::string("Animal Farm"),
                   cu_stl::string("George Orwell"));
  authors.insert(cu_stl::string("Frank Herbert"));
  authors.insert(cu_stl::string("George Orwell"));

  const auto found = catalog.find(cu_stl::string("1984"));
  if(found != catalog.end())
    std::printf("found: %s by %s\n", found->first.c_str(),
                found->second.c_str());

  catalog.erase(cu_stl::string("Dune"));
  std::printf("catalog (%d):", static_cast<int>(catalog.size()));
  for(const auto& entry : catalog)
    std::printf(" [%s]", entry.first.c_str());
  std::printf("\nauthors (%d):", static_cast<int>(authors.size()));
  for(const cu_stl::string& author : authors)
    std::printf(" %s;", author.c_str());
  std::printf("\n");
  return 0;
}
