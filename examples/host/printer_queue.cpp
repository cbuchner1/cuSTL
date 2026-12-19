// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Add urgent jobs to the front and normal jobs to the back of a deque.

#include "example_heap.hpp"

#include <cu_stl/deque>
#include <cu_stl/string>

#include <cstdio>

int main()
{
  ExampleHeap heap;
  cu_stl::deque<cu_stl::string> jobs;
  jobs.push_back(cu_stl::string("report.pdf"));
  jobs.push_back(cu_stl::string("photo.png"));
  jobs.emplace_front("URGENT: invoice.txt");
  jobs.emplace_back("slides.pptx");

  std::printf("queued %d jobs\n", static_cast<int>(jobs.size()));
  while(!jobs.empty())
  {
    std::printf("print: %s\n", jobs.front().c_str());
    jobs.pop_front();
  }
  return 0;
}
