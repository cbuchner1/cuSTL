// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Maintain a singly-linked restock list.

#include "example_heap.hpp"

#include <cu_stl/algorithm>
#include <cu_stl/forward_list>
#include <cu_stl/string>

#include <cstdio>

int main()
{
  ExampleHeap heap;
  cu_stl::forward_list<cu_stl::string> stock;
  stock.push_front(cu_stl::string("bolts"));
  stock.push_front(cu_stl::string("nuts"));
  stock.insert_after(stock.begin(), cu_stl::string("washers"));
  stock.insert_after(stock.before_begin(), cu_stl::string("screws"));
  stock.remove(cu_stl::string("bolts"));

  const cu_stl::string wanted("washers");
  const bool found = cu_stl::find(stock.begin(), stock.end(), wanted) !=
                     stock.end();
  stock.erase_after(stock.before_begin()); // remove "screws"

  std::printf("restock (%d):", static_cast<int>(stock.size()));
  for(const cu_stl::string& item : stock)
    std::printf(" [%s]", item.c_str());
  std::printf("\nwashers_present=%d\n", found ? 1 : 0);
  return 0;
}
