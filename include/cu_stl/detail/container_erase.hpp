// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#pragma once

#include "config.hpp"

namespace cu_stl
{
  namespace detail
  {
    template<class Container, class Value>
    __host__ __device__ typename Container::size_type erase_value(
        Container& container, const Value& value)
    {
      const auto old_size = container.size();
      auto first = container.begin();
      auto last = container.end();
      auto result = first;
      for(auto current = first; current != last; ++current)
      {
        if(!(*current == value))
        {
          if(result != current)
            *result = *current;
          ++result;
        }
      }
      container.erase(result, container.end());
      return old_size - container.size();
    }

    template<class Container, class Predicate>
    __host__ __device__ typename Container::size_type erase_if_value(
        Container& container, Predicate predicate)
    {
      const auto old_size = container.size();
      auto first = container.begin();
      auto last = container.end();
      auto result = first;
      for(auto current = first; current != last; ++current)
      {
        if(!predicate(*current))
        {
          if(result != current)
            *result = *current;
          ++result;
        }
      }
      container.erase(result, container.end());
      return old_size - container.size();
    }
  } // namespace detail
} // namespace cu_stl
