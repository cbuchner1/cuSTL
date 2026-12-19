// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#pragma once

// Shared host/device comparison support for cuSTL containers. Container
// headers opt in through the traits below; this keeps the comparison surface
// consistent without adding non-standard member functions.

#include "config.hpp"
#include <cu_stl/type_traits>

#include <cstddef>
#include <type_traits>

namespace cu_stl
{
  namespace detail
  {
    template<class Container>
    struct is_ordered_container : std::false_type
    {
    };

    template<class Container>
    struct is_unordered_container : std::false_type
    {
    };

    template<class Container>
    __host__ __device__ bool container_equal(const Container& lhs,
                                             const Container& rhs)
    {
      if(lhs.size() != rhs.size())
        return false;
      auto left = lhs.begin();
      auto right = rhs.begin();
      const auto left_end = lhs.end();
      const auto right_end = rhs.end();
      for(; left != left_end && right != right_end; ++left, ++right)
      {
        if(!(*left == *right))
          return false;
      }
      return left == left_end && right == right_end;
    }

    template<class Container>
    __host__ __device__ bool container_less(const Container& lhs,
                                            const Container& rhs)
    {
      auto left = lhs.begin();
      auto right = rhs.begin();
      const auto left_end = lhs.end();
      const auto right_end = rhs.end();
      for(; left != left_end && right != right_end; ++left, ++right)
      {
        if(*left < *right)
          return true;
        if(*right < *left)
          return false;
      }
      return left == left_end && right != right_end;
    }

    template<class Container>
    __host__ __device__ bool unordered_container_equal(
        const Container& lhs, const Container& rhs)
    {
      if(lhs.size() != rhs.size())
        return false;
      for(auto left = lhs.begin(); left != lhs.end(); ++left)
      {
        std::size_t left_count = 0;
        std::size_t right_count = 0;
        for(auto scan = lhs.begin(); scan != lhs.end(); ++scan)
        {
          if(*scan == *left)
            ++left_count;
        }
        for(auto scan = rhs.begin(); scan != rhs.end(); ++scan)
        {
          if(*scan == *left)
            ++right_count;
        }
        if(left_count != right_count)
          return false;
      }
      return true;
    }
  } // namespace detail

  template<class Container,
           enable_if_t<detail::is_ordered_container<Container>::value, int> = 0>
  __host__ __device__ bool operator==(const Container& lhs,
                                      const Container& rhs)
  {
    return detail::container_equal(lhs, rhs);
  }

  template<class Container,
           enable_if_t<detail::is_unordered_container<Container>::value, int> = 0>
  __host__ __device__ bool operator==(const Container& lhs,
                                      const Container& rhs)
  {
    return detail::unordered_container_equal(lhs, rhs);
  }

  template<class Container,
           enable_if_t<detail::is_ordered_container<Container>::value ||
                           detail::is_unordered_container<Container>::value,
                       int> = 0>
  __host__ __device__ bool operator!=(const Container& lhs,
                                      const Container& rhs)
  {
    return !(lhs == rhs);
  }

  template<class Container,
           enable_if_t<detail::is_ordered_container<Container>::value, int> = 0>
  __host__ __device__ bool operator<(const Container& lhs,
                                     const Container& rhs)
  {
    return detail::container_less(lhs, rhs);
  }

  template<class Container,
           enable_if_t<detail::is_ordered_container<Container>::value, int> = 0>
  __host__ __device__ bool operator<=(const Container& lhs,
                                      const Container& rhs)
  {
    return !(rhs < lhs);
  }

  template<class Container,
           enable_if_t<detail::is_ordered_container<Container>::value, int> = 0>
  __host__ __device__ bool operator>(const Container& lhs,
                                     const Container& rhs)
  {
    return rhs < lhs;
  }

  template<class Container,
           enable_if_t<detail::is_ordered_container<Container>::value, int> = 0>
  __host__ __device__ bool operator>=(const Container& lhs,
                                      const Container& rhs)
  {
    return !(lhs < rhs);
  }
} // namespace cu_stl
