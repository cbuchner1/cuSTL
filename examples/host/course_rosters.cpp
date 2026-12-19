// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Track students by course while preserving duplicate memberships.

#include "example_heap.hpp"

#include <cu_stl/algorithm>
#include <cu_stl/multimap>
#include <cu_stl/multiset>
#include <cu_stl/string>

#include <cstdio>

int main()
{
  ExampleHeap heap;
  cu_stl::multimap<cu_stl::string, cu_stl::string> rosters;
  cu_stl::multiset<cu_stl::string> students;

  struct Assignment { const char* course; const char* name; };
  const Assignment assignments[] = {
      {"CS101", "Ada"}, {"CS101", "Ben"}, {"CS101", "Ada"},
      {"MATH20", "Cy"}, {"MATH20", "Di"}};
  cu_stl::for_each(assignments, assignments + 5,
                   [&](const Assignment& assignment) {
                     rosters.emplace(cu_stl::string(assignment.course),
                                     cu_stl::string(assignment.name));
                     students.insert(cu_stl::string(assignment.name));
                   });

  auto range = rosters.equal_range(cu_stl::string("CS101"));
  std::printf("CS101:");
  for(; range.first != range.second; ++range.first)
    std::printf(" %s", range.first->second.c_str());
  std::printf("\nAda memberships=%d total=%d\n",
              static_cast<int>(students.count(cu_stl::string("Ada"))),
              static_cast<int>(students.size()));
  return 0;
}
