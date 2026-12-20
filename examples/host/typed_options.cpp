// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Parse key=value options into a variant. Integer values use from_chars and
// are round-tripped through to_chars; non-integers stay as strings.

#include "example_heap.hpp"

#include <cu_stl/charconv>
#include <cu_stl/string>
#include <cu_stl/string_view>
#include <cu_stl/variant>
#include <cu_stl/vector>

#include <cstddef>
#include <cstdio>

struct option
{
  cu_stl::string name;
  cu_stl::variant<int, cu_stl::string> value;
};

struct print_option
{
  const cu_stl::string& name;

  void operator()(int value) const
  {
    std::printf("%s=%d", name.c_str(), value);
  }

  void operator()(const cu_stl::string& value) const
  {
    std::printf("%s=%s", name.c_str(), value.c_str());
  }
};

int main()
{
  ExampleHeap heap;
  const cu_stl::string_view input = "threads=4 mode=fast retries=3 scale=4x";
  cu_stl::vector<option> options;
  options.reserve(4);

  std::size_t start = 0;
  while(start < input.size())
  {
    while(start < input.size() && input[start] == ' ')
      ++start;
    std::size_t end = start;
    while(end < input.size() && input[end] != ' ')
      ++end;
    if(end > start)
    {
      const cu_stl::string_view token = input.substr(start, end - start);
      const std::size_t equals = token.find('=');
      if(equals != cu_stl::string_view::npos)
      {
        const cu_stl::string_view name = token.substr(0, equals);
        const cu_stl::string_view raw = token.substr(equals + 1);
        int parsed = 0;
        const cu_stl::from_chars_result result =
            cu_stl::from_chars(raw.data(), raw.data() + raw.size(), parsed);
        if(result.ec == cu_stl::errc{} &&
           result.ptr == raw.data() + raw.size())
          options.push_back(option{
              cu_stl::string(name.data(), name.size()), parsed});
        else
          options.push_back(option{
              cu_stl::string(name.data(), name.size()),
              cu_stl::string(raw.data(), raw.size())});
      }
    }
    start = end;
  }

  std::printf("parsed:");
  for(const option& item : options)
  {
    std::printf(" ");
    cu_stl::visit(print_option{item.name}, item.value);
  }
  std::printf("\ninteger round-trip (hex):");
  for(const option& item : options)
  {
    if(!cu_stl::holds_alternative<int>(item.value))
      continue;
    char buffer[32];
    const auto result = cu_stl::to_chars(
        buffer, buffer + 32, cu_stl::get<int>(item.value), 16);
    if(result.ec == cu_stl::errc{})
      std::printf(" %s=0x%.*s", item.name.c_str(),
                  static_cast<int>(result.ptr - buffer), buffer);
  }
  std::printf("\n");
  return 0;
}
