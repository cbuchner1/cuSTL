// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Schedule tasks by priority with priority_queue.

#include "example_heap.hpp"

#include <cu_stl/priority_queue>

#include <cstdio>

struct Task
{
  int priority;
  const char* name;
};

bool operator<(const Task& lhs, const Task& rhs)
{
  return lhs.priority < rhs.priority;
}

int main()
{
  ExampleHeap heap;
  cu_stl::priority_queue<Task> tasks;
  tasks.push(Task{1, "answer email"});
  tasks.push(Task{5, "fix production bug"});
  tasks.push(Task{3, "write report"});
  tasks.push(Task{4, "review patch"});

  std::printf("schedule:\n");
  while(!tasks.empty())
  {
    const Task task = tasks.top();
    tasks.pop();
    std::printf("  %d: %s\n", task.priority, task.name);
  }
  return 0;
}
