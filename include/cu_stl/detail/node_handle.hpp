// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#pragma once

#include "config.hpp"

#include <type_traits>
#include <utility>

namespace cu_stl
{
  template<class Key, class T, class Compare> class map;
  template<class Key, class T, class Compare> class multimap;
  template<class Key, class Compare> class set;
  template<class Key, class Compare> class multiset;
  template<class Key, class T, class Hash, class KeyEqual>
  class unordered_map;
  template<class Key, class T, class Hash, class KeyEqual>
  class unordered_multimap;
  template<class Key, class Hash, class KeyEqual> class unordered_set;
  template<class Key, class Hash, class KeyEqual> class unordered_multiset;

  namespace detail
  {
    template<class Node>
    class node_handle_base
    {
    public:
      __host__ __device__ node_handle_base() noexcept = default;

      __host__ __device__ node_handle_base(node_handle_base&& other) noexcept
          : node_(other.node_)
      {
        other.node_ = nullptr;
      }

      __host__ __device__ node_handle_base& operator=(node_handle_base&& other) noexcept
      {
        if(this != &other)
        {
          reset();
          node_ = other.node_;
          other.node_ = nullptr;
        }
        return *this;
      }

      node_handle_base(const node_handle_base&) = delete;
      node_handle_base& operator=(const node_handle_base&) = delete;

      __host__ __device__ ~node_handle_base()
      {
        reset();
      }

      __host__ __device__ explicit operator bool() const noexcept
      {
        return node_ != nullptr;
      }

      __host__ __device__ bool empty() const noexcept
      {
        return node_ == nullptr;
      }

      __host__ __device__ void reset() noexcept
      {
        if(node_ != nullptr)
        {
          delete node_;
          node_ = nullptr;
        }
      }

    protected:
      __host__ __device__ explicit node_handle_base(Node* node) noexcept : node_(node) {}

      Node* node_ = nullptr;

      __host__ __device__ Node* release() noexcept
      {
        Node* result = node_;
        node_ = nullptr;
        return result;
      }

      template<class, class, class> friend class ::cu_stl::map;
      template<class, class, class> friend class ::cu_stl::multimap;
      template<class, class> friend class ::cu_stl::set;
      template<class, class> friend class ::cu_stl::multiset;
      template<class, class, class, class>
      friend class ::cu_stl::unordered_map;
      template<class, class, class, class>
      friend class ::cu_stl::unordered_multimap;
      template<class, class, class> friend class ::cu_stl::unordered_set;
      template<class, class, class> friend class ::cu_stl::unordered_multiset;
    };

    template<class Node>
    class node_handle : public node_handle_base<Node>
    {
      using base = node_handle_base<Node>;

    public:
      using value_type = typename std::remove_reference<
          decltype(std::declval<Node&>().value)>::type;

      __host__ __device__ node_handle() noexcept = default;
      __host__ __device__ node_handle(node_handle&&) noexcept = default;
      __host__ __device__ node_handle& operator=(node_handle&&) noexcept = default;
      node_handle(const node_handle&) = delete;
      node_handle& operator=(const node_handle&) = delete;

      __host__ __device__ value_type& value() const noexcept
      {
        return this->node_->value;
      }

    private:
      __host__ __device__ explicit node_handle(Node* node) noexcept : base(node) {}

      template<class, class, class> friend class ::cu_stl::map;
      template<class, class, class> friend class ::cu_stl::multimap;
      template<class, class> friend class ::cu_stl::set;
      template<class, class> friend class ::cu_stl::multiset;
      template<class, class, class, class>
      friend class ::cu_stl::unordered_map;
      template<class, class, class, class>
      friend class ::cu_stl::unordered_multimap;
      template<class, class, class> friend class ::cu_stl::unordered_set;
      template<class, class, class> friend class ::cu_stl::unordered_multiset;
    };

    template<class Node, class Key, class T>
    class map_node_handle : public node_handle_base<Node>
    {
      using base = node_handle_base<Node>;

    public:
      using value_type = typename std::remove_reference<
          decltype(std::declval<Node&>().value)>::type;

      __host__ __device__ map_node_handle() noexcept = default;
      __host__ __device__ map_node_handle(map_node_handle&&) noexcept = default;
      __host__ __device__ map_node_handle& operator=(map_node_handle&&) noexcept = default;
      map_node_handle(const map_node_handle&) = delete;
      map_node_handle& operator=(const map_node_handle&) = delete;

      value_type& value() const noexcept
      {
        return this->node_->value;
      }

      __host__ __device__ Key& key() const noexcept
      {
        return const_cast<Key&>(this->node_->value.first);
      }

      __host__ __device__ T& mapped() const noexcept
      {
        return this->node_->value.second;
      }

    private:
      __host__ __device__ explicit map_node_handle(Node* node) noexcept : base(node) {}

      template<class, class, class> friend class ::cu_stl::map;
      template<class, class, class> friend class ::cu_stl::multimap;
      template<class, class, class, class>
      friend class ::cu_stl::unordered_map;
      template<class, class, class, class>
      friend class ::cu_stl::unordered_multimap;
    };

    template<class Iterator, class NodeHandle>
    struct insert_return_type
    {
      Iterator position;
      bool inserted;
      NodeHandle node;
    };
  } // namespace detail
} // namespace cu_stl
