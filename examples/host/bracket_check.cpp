// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Check matching brackets with a stack.

#include "example_heap.hpp"

#include <cu_stl/stack>
#include <cu_stl/string_view>

#include <cstdio>

int main()
{
  ExampleHeap heap;
  const cu_stl::string_view expression = "{[()()]}";
  cu_stl::stack<char> open;
  bool balanced = true;

  for(char character : expression)
  {
    if(character == '(' || character == '[' || character == '{')
    {
      open.push(character);
    }
    else
    {
      if(open.empty())
      {
        balanced = false;
        break;
      }
      const char expected = character == ')' ? '('
                          : character == ']' ? '['
                                             : '{';
      if(open.top() != expected)
        balanced = false;
      open.pop();
      if(!balanced)
        break;
    }
  }
  if(!open.empty())
    balanced = false;

  std::printf("%s is %s\n", expression.data(),
              balanced ? "balanced" : "not balanced");
  return 0;
}
