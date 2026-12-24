// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#pragma once

#include "config.hpp"
#include "utility.hpp"

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <type_traits>
#include <utility>

namespace cu_stl
{
  namespace detail
  {
    template<class Value>
    struct treap_node : cu_managed::HostFallbackObject
    {
      template<class... Args>
      __host__ __device__ explicit treap_node(Args&&... args)
          : value(cu_stl::detail::forward<Args>(args)...)
      {
      }

      treap_node(const treap_node&) = delete;
      treap_node& operator=(const treap_node&) = delete;

      Value value;
      treap_node* left = nullptr;
      treap_node* right = nullptr;
      treap_node* parent = nullptr;
      std::uint64_t priority = 0;
    };

    template<class Value>
    __host__ __device__ treap_node<Value>* treap_minimum(
        treap_node<Value>* node) noexcept
    {
      if(node != nullptr)
        while(node->left != nullptr)
          node = node->left;
      return node;
    }

    template<class Value>
    __host__ __device__ const treap_node<Value>* treap_minimum(
        const treap_node<Value>* node) noexcept
    {
      if(node != nullptr)
        while(node->left != nullptr)
          node = node->left;
      return node;
    }

    template<class Value>
    __host__ __device__ treap_node<Value>* treap_maximum(
        treap_node<Value>* node) noexcept
    {
      if(node != nullptr)
        while(node->right != nullptr)
          node = node->right;
      return node;
    }

    template<class Value>
    __host__ __device__ const treap_node<Value>* treap_maximum(
        const treap_node<Value>* node) noexcept
    {
      if(node != nullptr)
        while(node->right != nullptr)
          node = node->right;
      return node;
    }

    // Extract the lookup key from a tree value. A set stores the key itself
    // (as const, so iterators cannot mutate it), while a map stores
    // std::pair<const Key, T>.
    template<class Value, class Key>
    struct treap_key;

    template<class Key>
    struct treap_key<const Key, Key>
    {
      static __host__ __device__ const Key& get(const Key& value) noexcept
      {
        return value;
      }
    };

    template<class Key>
    struct treap_key<Key, Key>
    {
      static __host__ __device__ const Key& get(const Key& value) noexcept
      {
        return value;
      }
    };

    template<class Key, class Mapped>
    struct treap_key<std::pair<const Key, Mapped>, Key>
    {
      static __host__ __device__ const Key& get(
          const std::pair<const Key, Mapped>& value) noexcept
      {
        return value.first;
      }
    };

    template<class Key, class Mapped>
    struct treap_key<cu_stl::pair<const Key, Mapped>, Key>
    {
      static __host__ __device__ const Key& get(
          const cu_stl::pair<const Key, Mapped>& value) noexcept
      {
        return value.first;
      }
    };

    // Randomized search tree. Insertion and deletion use split/merge, so a
    // node is moved structurally and never has its value assigned. That matters
    // for std::pair<const Key, T> and for the const keys of cu_stl::set.
    //
    // Expected lookup/insert/erase cost is O(log n). The tree itself has no
    // lock: its owning associative container holds one container mutex.
    template<class Value, class Key, class Compare>
    class treap
    {
    public:
      using value_type = Value;
      using key_type = Key;
      using size_type = std::size_t;
      using difference_type = std::ptrdiff_t;
      using node = treap_node<Value>;
      using key_compare = Compare;

    private:
      node* root_ = nullptr;
      size_type size_ = 0;
      Compare compare_;
      std::uint64_t random_state_;

    public:
      template<bool IsConst>
      class basic_iterator
      {
      public:
        using node_type = typename std::conditional<IsConst, const node, node>::type;
        using value_type = Value;
        using pointer = typename std::conditional<IsConst, const Value*, Value*>::type;
        using reference = typename std::conditional<IsConst, const Value&, Value&>::type;
        using difference_type = std::ptrdiff_t;
        using iterator_category = std::bidirectional_iterator_tag;

        __host__ __device__ basic_iterator() noexcept {}

        template<bool OtherConst,
                 typename Enable = typename std::enable_if<
                     IsConst && !OtherConst>::type>
        __host__ __device__ basic_iterator(const basic_iterator<OtherConst>& other) noexcept
            : node_(other.node_), owner_(other.owner_)
        {
        }

        __host__ __device__ reference operator*() const noexcept
        {
          return node_->value;
        }

        __host__ __device__ pointer operator->() const noexcept
        {
          return &node_->value;
        }

        __host__ __device__ basic_iterator& operator++() noexcept
        {
          if(node_->right != nullptr)
          {
            node_ = treap_minimum(node_->right);
          }
          else
          {
            node_type* parent = node_->parent;
            while(parent != nullptr && node_ == parent->right)
            {
              node_ = parent;
              parent = parent->parent;
            }
            node_ = parent;
          }
          return *this;
        }

        __host__ __device__ basic_iterator operator++(int) noexcept
        {
          basic_iterator copy(*this);
          ++(*this);
          return copy;
        }

        __host__ __device__ basic_iterator& operator--() noexcept
        {
          if(node_ == nullptr)
          {
            node_ = treap_maximum(owner_->root_);
          }
          else if(node_->left != nullptr)
          {
            node_ = treap_maximum(node_->left);
          }
          else
          {
            node_type* parent = node_->parent;
            while(parent != nullptr && node_ == parent->left)
            {
              node_ = parent;
              parent = parent->parent;
            }
            node_ = parent;
          }
          return *this;
        }

        __host__ __device__ basic_iterator operator--(int) noexcept
        {
          basic_iterator copy(*this);
          --(*this);
          return copy;
        }

        template<bool OtherConst>
        __host__ __device__ bool operator==(const basic_iterator<OtherConst>& other) const noexcept
        {
          return node_ == other.node_ && owner_ == other.owner_;
        }

        template<bool OtherConst>
        __host__ __device__ bool operator!=(const basic_iterator<OtherConst>& other) const noexcept
        {
          return !(*this == other);
        }

        __host__ __device__ node_type* base() const noexcept
        {
          return node_;
        }

      private:
        __host__ __device__ basic_iterator(node_type* node, const treap* owner) noexcept
            : node_(node), owner_(owner)
        {
        }

        template<bool>
        friend class basic_iterator;
        friend class treap;

        node_type* node_ = nullptr;
        const treap* owner_ = nullptr;
      };

      using iterator = basic_iterator<false>;
      using const_iterator = basic_iterator<true>;

      __host__ __device__ treap()
          : compare_(), random_state_(initial_random_state(this))
      {
      }

      __host__ __device__ explicit treap(const Compare& compare)
          : compare_(compare), random_state_(initial_random_state(this))
      {
      }

      __host__ __device__ treap(const treap& other)
          : root_(clone_subtree(other.root_)),
            size_(other.size_),
            compare_(other.compare_),
            random_state_(other.random_state_)
      {
        if(root_ != nullptr)
          root_->parent = nullptr;
      }

      __host__ __device__ treap(treap&& other) noexcept(
          std::is_nothrow_move_constructible<Compare>::value)
          : root_(other.root_),
            size_(other.size_),
            compare_(cu_stl::detail::move(other.compare_)),
            random_state_(other.random_state_)
      {
        other.root_ = nullptr;
        other.size_ = 0;
      }

      __host__ __device__ treap& operator=(const treap& other)
      {
        if(this != &other)
        {
          treap copy(other);
          swap(copy);
        }
        return *this;
      }

      __host__ __device__ treap& operator=(treap&& other) noexcept(
          std::is_nothrow_move_assignable<Compare>::value)
      {
        if(this != &other)
        {
          clear();
          root_ = other.root_;
          size_ = other.size_;
          compare_ = cu_stl::detail::move(other.compare_);
          random_state_ = other.random_state_;
          other.root_ = nullptr;
          other.size_ = 0;
        }
        return *this;
      }

      __host__ __device__ ~treap()
      {
        clear();
      }

      __host__ __device__ iterator begin() noexcept
      {
        return iterator(treap_minimum(root_), this);
      }

      __host__ __device__ const_iterator begin() const noexcept
      {
        return const_iterator(treap_minimum(root_), this);
      }

      __host__ __device__ const_iterator cbegin() const noexcept
      {
        return begin();
      }

      __host__ __device__ iterator end() noexcept
      {
        return iterator(nullptr, this);
      }

      __host__ __device__ const_iterator end() const noexcept
      {
        return const_iterator(nullptr, this);
      }

      __host__ __device__ const_iterator cend() const noexcept
      {
        return end();
      }

      __host__ __device__ iterator make_iterator(node* value) noexcept
      {
        return iterator(value, this);
      }

      __host__ __device__ const_iterator make_const_iterator(
          const node* value) const noexcept
      {
        return const_iterator(value, this);
      }

      __host__ __device__ size_type size() const noexcept
      {
        return size_;
      }

      __host__ __device__ bool empty() const noexcept
      {
        return size_ == 0;
      }

      __host__ __device__ void clear() noexcept
      {
        destroy_subtree(root_);
        root_ = nullptr;
        size_ = 0;
      }

      __host__ __device__ void swap(treap& other) noexcept(
          std::is_nothrow_swappable<Compare>::value)
      {
        cu_stl::detail::swap(root_, other.root_);
        cu_stl::detail::swap(size_, other.size_);
        cu_stl::detail::swap(compare_, other.compare_);
        cu_stl::detail::swap(random_state_, other.random_state_);
      }

      __host__ __device__ node* find_node(const Key& key) const noexcept
      {
        node* current = root_;
        while(current != nullptr)
        {
          if(compare_(key, key_of(current->value)))
            current = current->left;
          else if(compare_(key_of(current->value), key))
            current = current->right;
          else
            return current;
        }
        return nullptr;
      }

      __host__ __device__ node* lower_bound_node(const Key& key) const noexcept
      {
        node* current = root_;
        node* result = nullptr;
        while(current != nullptr)
        {
          if(!compare_(key_of(current->value), key))
          {
            result = current;
            current = current->left;
          }
          else
          {
            current = current->right;
          }
        }
        return result;
      }

      __host__ __device__ node* upper_bound_node(const Key& key) const noexcept
      {
        node* current = root_;
        node* result = nullptr;
        while(current != nullptr)
        {
          if(compare_(key, key_of(current->value)))
          {
            result = current;
            current = current->left;
          }
          else
          {
            current = current->right;
          }
        }
        return result;
      }

      __host__ __device__ iterator erase(const_iterator first, const_iterator last) noexcept
      {
        while(first != last)
          first = erase(first);
        return iterator(const_cast<node*>(first.base()), this);
      }

      // Insert a node whose key is known to be absent.
      __host__ __device__ void insert_node(node* value) noexcept
      {
        value->priority = next_priority();
        insert_node_impl(value);
      }

      // Insert a node unless its key is already present. Returns the existing
      // node on a duplicate and leaves ownership of `value` with the caller.
      __host__ __device__ node* insert_unique(node* value) noexcept
      {
        if(node* existing = find_node(key_of(value->value)))
          return existing;
        insert_node(value);
        return nullptr;
      }

      __host__ __device__ node* extract_node(node* value) noexcept
      {
        if(value == nullptr)
          return nullptr;
        node* merged = merge(value->left, value->right);
        node* parent = value->parent;
        if(merged != nullptr)
          merged->parent = parent;
        if(parent == nullptr)
          root_ = merged;
        else if(parent->left == value)
          parent->left = merged;
        else
          parent->right = merged;
        if(root_ != nullptr)
          root_->parent = nullptr;
        value->left = nullptr;
        value->right = nullptr;
        value->parent = nullptr;
        --size_;
        return value;
      }

      __host__ __device__ void erase_node(node* value) noexcept
      {
        delete extract_node(value);
      }

      __host__ __device__ iterator erase(const_iterator position) noexcept
      {
        const_iterator next = position;
        ++next;
        node* target = const_cast<node*>(position.base());
        erase_node(target);
        return iterator(const_cast<node*>(next.base()), this);
      }

      __host__ __device__ const Compare& key_comp() const noexcept
      {
        return compare_;
      }

    private:
      __host__ __device__ static std::uint64_t initial_random_state(
          const treap* self) noexcept
      {
        // Mix the address so independent containers do not all share the same
        // priority sequence. This is a balancing heuristic, not a security
        // primitive.
        return 0x9e3779b97f4a7c15ULL ^
               static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(self));
      }

      __host__ __device__ std::uint64_t next_priority() noexcept
      {
        // SplitMix64: compact, branch-free, and identical on host and device.
        random_state_ += 0x9e3779b97f4a7c15ULL;
        std::uint64_t value = random_state_;
        value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
        value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
        return value ^ (value >> 31);
      }

      __host__ __device__ static const Key& key_of(const Value& value) noexcept
      {
        return treap_key<Value, Key>::get(value);
      }

      __host__ __device__ void insert_node_impl(node* value) noexcept
      {
        node* left = nullptr;
        node* right = nullptr;
        split(root_, key_of(value->value), left, right);
        value->left = nullptr;
        value->right = nullptr;
        value->parent = nullptr;
        root_ = merge(merge(left, value), right);
        if(root_ != nullptr)
          root_->parent = nullptr;
        ++size_;
      }

      __host__ __device__ void split(node* tree, const Key& key,
                                     node*& left, node*& right) noexcept
      {
        if(tree == nullptr)
        {
          left = nullptr;
          right = nullptr;
          return;
        }

        if(compare_(key_of(tree->value), key))
        {
          node* middle = nullptr;
          split(tree->right, key, middle, right);
          tree->right = middle;
          if(middle != nullptr)
            middle->parent = tree;
          tree->parent = nullptr;
          left = tree;
          if(right != nullptr)
            right->parent = nullptr;
        }
        else
        {
          node* middle = nullptr;
          split(tree->left, key, left, middle);
          tree->left = middle;
          if(middle != nullptr)
            middle->parent = tree;
          tree->parent = nullptr;
          right = tree;
          if(left != nullptr)
            left->parent = nullptr;
        }
      }

      __host__ __device__ node* merge(node* left, node* right) noexcept
      {
        if(left == nullptr)
        {
          if(right != nullptr)
            right->parent = nullptr;
          return right;
        }
        if(right == nullptr)
        {
          left->parent = nullptr;
          return left;
        }

        if(left->priority > right->priority)
        {
          node* merged = merge(left->right, right);
          left->right = merged;
          if(merged != nullptr)
            merged->parent = left;
          left->parent = nullptr;
          return left;
        }

        node* merged = merge(left, right->left);
        right->left = merged;
        if(merged != nullptr)
          merged->parent = right;
        right->parent = nullptr;
        return right;
      }

      __host__ __device__ node* clone_subtree(const node* source)
      {
        if(source == nullptr)
          return nullptr;

        node* copy = new node(source->value);
        copy->priority = source->priority;
#if defined(__CUDA_ARCH__)
        copy->left = clone_subtree(source->left);
        copy->right = clone_subtree(source->right);
#else
        try
        {
          copy->left = clone_subtree(source->left);
          copy->right = clone_subtree(source->right);
        }
        catch(...)
        {
          destroy_subtree(copy->left);
          destroy_subtree(copy->right);
          delete copy;
          throw;
        }
#endif
        if(copy->left != nullptr)
          copy->left->parent = copy;
        if(copy->right != nullptr)
          copy->right->parent = copy;
        return copy;
      }

      __host__ __device__ static void destroy_subtree(node* tree) noexcept
      {
        if(tree == nullptr)
          return;
        destroy_subtree(tree->left);
        destroy_subtree(tree->right);
        delete tree;
      }
    };
  } // namespace detail
} // namespace cu_stl
