// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Build a tiny word-to-line index and a deduplicated vocabulary.

#include "example_heap.hpp"

#include <cu_stl/string>
#include <cu_stl/string_view>
#include <cu_stl/unordered_multimap>
#include <cu_stl/unordered_set>

#include <cstddef>
#include <cstdio>

int main()
{
  ExampleHeap heap;
  const char* lines[] = {"the quick brown fox", "the lazy dog",
                         "quick fox"};
  cu_stl::unordered_multimap<cu_stl::string, int> occurrences;
  cu_stl::unordered_set<cu_stl::string> vocabulary;

  for(int line = 0; line < 3; ++line)
  {
    cu_stl::string_view text(lines[line]);
    std::size_t start = 0;
    while(start < text.size())
    {
      while(start < text.size() && text[start] == ' ')
        ++start;
      std::size_t end = start;
      while(end < text.size() && text[end] != ' ')
        ++end;
      if(end > start)
      {
        cu_stl::string word(text.data() + start, end - start);
        occurrences.emplace(word, line + 1);
        vocabulary.insert(word);
      }
      start = end;
    }
  }

  auto range = occurrences.equal_range(cu_stl::string("fox"));
  std::printf("fox appears on lines:");
  for(; range.first != range.second; ++range.first)
    std::printf(" %d", range.first->second);
  std::printf("\nvocabulary=%d occurrences=%d\n",
              static_cast<int>(vocabulary.size()),
              static_cast<int>(occurrences.size()));
  return 0;
}
