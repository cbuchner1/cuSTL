// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#pragma once

#include "config.hpp"
#include "synchronization.hpp"
#include "utility.hpp"
#include <cu_stl/iterator>

#include <cu_managed/memory>

#include <cstddef>
#include <utility>

namespace cu_stl
{
  namespace detail
  {
    template<class Value, class Key>
    struct unordered_key;

    template<class Key>
    struct unordered_key<const Key, Key>
    {
      static __host__ __device__ const Key& get(const Key& value) noexcept
      {
        return value;
      }
    };

    template<class Key>
    struct unordered_key<Key, Key>
    {
      static __host__ __device__ const Key& get(const Key& value) noexcept
      {
        return value;
      }
    };

    template<class Key, class Mapped>
    struct unordered_key<cu_stl::pair<const Key, Mapped>, Key>
    {
      static __host__ __device__ const Key& get(
          const cu_stl::pair<const Key, Mapped>& value) noexcept
      {
        return value.first;
      }
    };

    template<class Key, class Mapped>
    struct unordered_key<std::pair<const Key, Mapped>, Key>
    {
      static __host__ __device__ const Key& get(
          const std::pair<const Key, Mapped>& value) noexcept
      {
        return value.first;
      }
    };

    template<class Value>
    struct unordered_node : cu_managed::HostFallbackObject
    {
      template<class... Args>
      __host__ __device__ explicit unordered_node(Args&&... args)
          : cu_managed::HostFallbackObject(),
            value(cu_stl::detail::forward<Args>(args)...)
      {
      }

      Value value;
      unordered_node* next = nullptr;
    };

    template<class Value, class Key, class Hash, class KeyEqual, bool Multi>
    class unordered_table : public cu_managed::HostFallbackObject
    {
    private:
      using node = unordered_node<Value>;
      using node_pointer = node*;
      using const_node_pointer = const node*;

    public:
      using value_type = Value;
      using key_type = Key;
      using size_type = std::size_t;
      using difference_type = std::ptrdiff_t;
      using hasher = Hash;
      using key_equal = KeyEqual;
      using reference = Value&;
      using const_reference = const Value&;
      using pointer = Value*;
      using const_pointer = const Value*;

      template<bool IsConst>
      class basic_iterator
      {
      public:
        using iterator_category = cu_stl::forward_iterator_tag;
        using value_type = Value;
        using difference_type = std::ptrdiff_t;
        using pointer =
            typename conditional<IsConst, const Value*, Value*>::type;
        using reference =
            typename conditional<IsConst, const Value&, Value&>::type;

        __host__ __device__ basic_iterator() noexcept {}

        template<bool OtherConst,
                 enable_if_t<IsConst && !OtherConst, int> = 0>
        __host__ __device__ basic_iterator(
            const basic_iterator<OtherConst>& other) noexcept
            : node_(other.node_), owner_(other.owner_), bucket_(other.bucket_)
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
          if(node_ == nullptr || owner_ == nullptr)
            return *this;

          if(node_->next != nullptr)
          {
            node_ = node_->next;
            return *this;
          }

          size_type next_bucket = bucket_ + 1;
          while(next_bucket < owner_->bucket_count_ &&
                (owner_->buckets_ == nullptr ||
                 owner_->buckets_[next_bucket] == nullptr))
            ++next_bucket;

          if(next_bucket < owner_->bucket_count_)
          {
            node_ = owner_->buckets_[next_bucket];
            bucket_ = next_bucket;
          }
          else
          {
            node_ = nullptr;
            bucket_ = owner_->bucket_count_;
          }
          return *this;
        }

        __host__ __device__ basic_iterator operator++(int) noexcept
        {
          basic_iterator copy(*this);
          ++(*this);
          return copy;
        }

        template<bool OtherConst>
        __host__ __device__ bool operator==(
            const basic_iterator<OtherConst>& other) const noexcept
        {
          return node_ == other.node_ && owner_ == other.owner_;
        }

        template<bool OtherConst>
        __host__ __device__ bool operator!=(
            const basic_iterator<OtherConst>& other) const noexcept
        {
          return !(*this == other);
        }

      private:
        using node_pointer_type =
            typename conditional<IsConst, const node*, node*>::type;

        template<bool>
        friend class basic_iterator;
        friend class unordered_table;

        __host__ __device__ basic_iterator(node_pointer_type node,
                                           const unordered_table* owner,
                                           size_type bucket) noexcept
            : node_(node), owner_(owner), bucket_(bucket)
        {
        }

        node_pointer_type node_ = nullptr;
        const unordered_table* owner_ = nullptr;
        size_type bucket_ = 0;
      };

      template<bool IsConst>
      class basic_local_iterator
      {
      public:
        using iterator_category = cu_stl::forward_iterator_tag;
        using value_type = Value;
        using difference_type = std::ptrdiff_t;
        using pointer =
            typename conditional<IsConst, const Value*, Value*>::type;
        using reference =
            typename conditional<IsConst, const Value&, Value&>::type;

        __host__ __device__ basic_local_iterator() noexcept {}

        template<bool OtherConst,
                 enable_if_t<IsConst && !OtherConst, int> = 0>
        __host__ __device__ basic_local_iterator(
            const basic_local_iterator<OtherConst>& other) noexcept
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

        __host__ __device__ basic_local_iterator& operator++() noexcept
        {
          if(node_ != nullptr)
            node_ = node_->next;
          return *this;
        }

        __host__ __device__ basic_local_iterator operator++(int) noexcept
        {
          basic_local_iterator copy(*this);
          ++(*this);
          return copy;
        }

        template<bool OtherConst>
        __host__ __device__ bool operator==(
            const basic_local_iterator<OtherConst>& other) const noexcept
        {
          return node_ == other.node_ && owner_ == other.owner_;
        }

        template<bool OtherConst>
        __host__ __device__ bool operator!=(
            const basic_local_iterator<OtherConst>& other) const noexcept
        {
          return !(*this == other);
        }

      private:
        using node_pointer_type =
            typename conditional<IsConst, const node*, node*>::type;

        template<bool>
        friend class basic_local_iterator;
        friend class unordered_table;

        __host__ __device__ basic_local_iterator(
            node_pointer_type node, const unordered_table* owner) noexcept
            : node_(node), owner_(owner)
        {
        }

        node_pointer_type node_ = nullptr;
        const unordered_table* owner_ = nullptr;
      };

      using iterator = basic_iterator<false>;
      using const_iterator = basic_iterator<true>;
      using local_iterator = basic_local_iterator<false>;
      using const_local_iterator = basic_local_iterator<true>;

    private:
      static_assert(cu_managed::is_heap_aligned_v<node>,
                    "cuSTL unordered node alignment exceeds the managed heap "
                    "alignment configured by cu_managed");

    public:
      __host__ __device__ unordered_table()
          : cu_managed::HostFallbackObject(),
            buckets_(nullptr),
            bucket_count_(8),
            size_(0),
            max_load_factor_(1.0f),
            hash_(),
            equal_()
      {
      }

      __host__ __device__ explicit unordered_table(
          size_type count, const Hash& hash = Hash(),
          const KeyEqual& equal = KeyEqual())
          : cu_managed::HostFallbackObject(),
            buckets_(nullptr),
            bucket_count_(count == 0 ? 1 : count),
            size_(0),
            max_load_factor_(1.0f),
            hash_(hash),
            equal_(equal)
      {
      }

      __host__ __device__ unordered_table(const Hash& hash,
                                          const KeyEqual& equal)
          : cu_managed::HostFallbackObject(),
            buckets_(nullptr),
            bucket_count_(8),
            size_(0),
            max_load_factor_(1.0f),
            hash_(hash),
            equal_(equal)
      {
      }

      __host__ __device__ unordered_table(const unordered_table& other)
          : cu_managed::HostFallbackObject(),
            buckets_(nullptr),
            bucket_count_(8),
            size_(0),
            max_load_factor_(1.0f),
            hash_(),
            equal_()
      {
        CU_STL_DETAIL_PASCAL_WARP_LOCKED(
            detail::lock_guard guard(other.mutex_)) {
          copy_from_unlocked(other);
        }
      }

      __host__ __device__ unordered_table(unordered_table&& other)
          : cu_managed::HostFallbackObject(),
            buckets_(nullptr),
            bucket_count_(8),
            size_(0),
            max_load_factor_(1.0f),
            hash_(),
            equal_()
      {
        CU_STL_DETAIL_PASCAL_WARP_LOCKED(
            detail::lock_guard guard(other.mutex_)) {
          bucket_storage_ = detail::move(other.bucket_storage_);
          buckets_ = other.buckets_;
          bucket_count_ = other.bucket_count_;
          size_ = other.size_;
          max_load_factor_ = other.max_load_factor_;
          hash_ = detail::move(other.hash_);
          equal_ = detail::move(other.equal_);
          other.buckets_ = nullptr;
          other.bucket_count_ = 8;
          other.size_ = 0;
          other.max_load_factor_ = 1.0f;
        }
      }

      __host__ __device__ ~unordered_table()
      {
        clear_nodes_unlocked();
        deallocate_buckets_unlocked();
      }

      __host__ __device__ unordered_table& operator=(
          const unordered_table& other)
      {
        if(this != &other)
        {
          CU_STL_DETAIL_PASCAL_WARP_LOCKED(
              detail::dual_lock guard(mutex_, other.mutex_)) {
            unordered_table replacement;
            replacement.copy_from_unlocked(other);
            swap_unlocked(replacement);
          }
        }
        return *this;
      }

      __host__ __device__ unordered_table& operator=(
          unordered_table&& other)
      {
        if(this != &other)
        {
          CU_STL_DETAIL_PASCAL_WARP_LOCKED(
              detail::dual_lock guard(mutex_, other.mutex_)) {
            clear_nodes_unlocked();
            deallocate_buckets_unlocked();
            bucket_storage_ = detail::move(other.bucket_storage_);
            buckets_ = other.buckets_;
            bucket_count_ = other.bucket_count_;
            size_ = other.size_;
            max_load_factor_ = other.max_load_factor_;
            hash_ = detail::move(other.hash_);
            equal_ = detail::move(other.equal_);
            other.buckets_ = nullptr;
            other.bucket_count_ = 8;
            other.size_ = 0;
            other.max_load_factor_ = 1.0f;
          }
        }
        return *this;
      }

      __host__ __device__ void swap(unordered_table& other) noexcept
      {
        if(this != &other)
        {
          CU_STL_DETAIL_PASCAL_WARP_LOCKED(
              detail::dual_lock guard(mutex_, other.mutex_)) {
            swap_unlocked(other);
          }
        }
      }

      __host__ __device__ size_type size() const noexcept
      {
        CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((size_type), detail::lock_guard guard(mutex_), {
          return size_;
        });
      }

      __host__ __device__ bool empty() const noexcept
      {
        CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((bool), detail::lock_guard guard(mutex_), {
          return size_ == 0;
        });
      }

      __host__ __device__ iterator begin() noexcept
      {
        CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((iterator), detail::lock_guard guard(mutex_), {
          if(buckets_ == nullptr)
            return end_unlocked();
          for(size_type index = 0; index < bucket_count_; ++index)
            if(buckets_[index] != nullptr)
              return iterator(buckets_[index], this, index);
          return end_unlocked();
        });
      }

      __host__ __device__ const_iterator begin() const noexcept
      {
        CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((const_iterator), detail::lock_guard guard(mutex_), {
          if(buckets_ == nullptr)
            return end_unlocked();
          for(size_type index = 0; index < bucket_count_; ++index)
            if(buckets_[index] != nullptr)
              return const_iterator(buckets_[index], this, index);
          return end_unlocked();
        });
      }

      __host__ __device__ const_iterator cbegin() const noexcept
      {
        return begin();
      }

      __host__ __device__ iterator end() noexcept
      {
        CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((iterator), detail::lock_guard guard(mutex_), {
          return end_unlocked();
        });
      }

      __host__ __device__ const_iterator end() const noexcept
      {
        CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((const_iterator), detail::lock_guard guard(mutex_), {
          return end_unlocked();
        });
      }

      __host__ __device__ const_iterator cend() const noexcept
      {
        return end();
      }

      __host__ __device__ local_iterator begin(size_type bucket_index) noexcept
      {
        CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((local_iterator), detail::lock_guard guard(mutex_), {
          return local_begin_unlocked(bucket_index);
        });
      }

      __host__ __device__ const_local_iterator begin(
          size_type bucket_index) const noexcept
      {
        CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((const_local_iterator), detail::lock_guard guard(mutex_), {
          return local_begin_unlocked(bucket_index);
        });
      }

      __host__ __device__ local_iterator end(size_type bucket_index) noexcept
      {
        (void)bucket_index;
        CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((local_iterator), detail::lock_guard guard(mutex_), {
          return local_iterator(nullptr, this);
        });
      }

      __host__ __device__ const_local_iterator end(
          size_type bucket_index) const noexcept
      {
        (void)bucket_index;
        CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((const_local_iterator), detail::lock_guard guard(mutex_), {
          return const_local_iterator(nullptr, this);
        });
      }

      __host__ __device__ const_local_iterator cbegin(
          size_type bucket_index) const noexcept
      {
        CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((const_local_iterator), detail::lock_guard guard(mutex_), {
          return local_begin_unlocked(bucket_index);
        });
      }

      __host__ __device__ const_local_iterator cend(
          size_type bucket_index) const noexcept
      {
        (void)bucket_index;
        CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((const_local_iterator), detail::lock_guard guard(mutex_), {
          return const_local_iterator(nullptr, this);
        });
      }

      __host__ __device__ void clear() noexcept
      {
        CU_STL_DETAIL_PASCAL_WARP_LOCKED(detail::lock_guard guard(mutex_)) {
          clear_nodes_unlocked();
        }
      }

      __host__ __device__ size_type max_size() const noexcept
      {
        return static_cast<size_type>(-1) / sizeof(value_type);
      }

      __host__ __device__ float max_load_factor() const noexcept
      {
        CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((float), detail::lock_guard guard(mutex_), {
          return max_load_factor_;
        });
      }

      __host__ __device__ void max_load_factor(float factor) noexcept
      {
        CU_STL_DETAIL_PASCAL_WARP_LOCKED(detail::lock_guard guard(mutex_)) {
          if(factor > 0.0f)
            max_load_factor_ = factor;
        }
      }

      __host__ __device__ float load_factor() const noexcept
      {
        CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((float), detail::lock_guard guard(mutex_), {
          if(bucket_count_ == 0)
            return 0.0f;
          return static_cast<float>(size_) /
                 static_cast<float>(bucket_count_);
        });
      }

      __host__ __device__ size_type bucket_count() const noexcept
      {
        CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((size_type), detail::lock_guard guard(mutex_), {
          return bucket_count_;
        });
      }

      __host__ __device__ size_type bucket(const key_type& key) const
      {
        CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((size_type), detail::lock_guard guard(mutex_), {
          if(bucket_count_ == 0)
            return 0;
          return hash_(key) % bucket_count_;
        });
      }

      __host__ __device__ size_type bucket_size(
          size_type bucket_index) const
      {
        CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((size_type), detail::lock_guard guard(mutex_), {
          if(buckets_ == nullptr || bucket_index >= bucket_count_)
            return 0;
          size_type count = 0;
          for(node* current = buckets_[bucket_index]; current != nullptr;
              current = current->next)
            ++count;
          return count;
        });
      }

      __host__ __device__ size_type max_bucket_count() const noexcept
      {
        return max_size();
      }

      __host__ __device__ void rehash(size_type count)
      {
        CU_STL_DETAIL_PASCAL_WARP_LOCKED(detail::lock_guard guard(mutex_)) {
          rehash_unlocked(count);
        }
      }

      __host__ __device__ void reserve(size_type count)
      {
        CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((void), detail::lock_guard guard(mutex_), {
          if(count == 0)
            return;
          const float load =
              max_load_factor_ > 0.0f ? max_load_factor_ : 1.0f;
          const size_type target =
              static_cast<size_type>(static_cast<float>(count) / load) + 1;
          rehash_unlocked(target);
        });
      }

      __host__ __device__ hasher hash_function() const
      {
        CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((hasher), detail::lock_guard guard(mutex_), {
          return hash_;
        });
      }

      __host__ __device__ key_equal key_eq() const
      {
        CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((key_equal), detail::lock_guard guard(mutex_), {
          return equal_;
        });
      }

      __host__ __device__ iterator find(const key_type& key)
      {
        CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((iterator), detail::lock_guard guard(mutex_), {
          return find_unlocked(key);
        });
      }

      __host__ __device__ const_iterator find(
          const key_type& key) const
      {
        CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((const_iterator), detail::lock_guard guard(mutex_), {
          return find_const_unlocked(key);
        });
      }

      __host__ __device__ size_type count(const key_type& key) const
      {
        CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((size_type), detail::lock_guard guard(mutex_), {
          if(buckets_ == nullptr)
            return 0;
          const size_type bucket = hash_(key) % bucket_count_;
          size_type result = 0;
          for(node* current = buckets_[bucket]; current != nullptr;
              current = current->next)
          {
            if(equal_(key_of(current->value), key))
              ++result;
          }
          return result;
        });
      }

      __host__ __device__ bool contains(const key_type& key) const
      {
        return count(key) != 0;
      }

      __host__ __device__ cu_stl::pair<iterator, iterator> equal_range(
          const key_type& key)
      {
        CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((cu_stl::pair<iterator, iterator>), detail::lock_guard guard(mutex_), {
          iterator first = find_unlocked(key);
          if(first == end_unlocked())
            return cu_stl::pair<iterator, iterator>(first, first);
          iterator last = first;
          while(last != end_unlocked() &&
                equal_(key_of(last.node_->value), key))
            ++last;
          return cu_stl::pair<iterator, iterator>(first, last);
        });
      }

      __host__ __device__ cu_stl::pair<const_iterator, const_iterator>
      equal_range(const key_type& key) const
      {
        CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((cu_stl::pair<const_iterator, const_iterator>), detail::lock_guard guard(mutex_), {
          const_iterator first = find_const_unlocked(key);
          if(first == end_unlocked())
            return cu_stl::pair<const_iterator, const_iterator>(first, first);
          const_iterator last = first;
          while(last != end_unlocked() &&
                equal_(key_of(last.node_->value), key))
            ++last;
          return cu_stl::pair<const_iterator, const_iterator>(first, last);
        });
      }

      __host__ __device__ iterator erase(iterator position)
      {
        CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((iterator), detail::lock_guard guard(mutex_), {
          return erase_iterator_unlocked(position);
        });
      }

      __host__ __device__ iterator erase(const_iterator position)
      {
        CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((iterator), detail::lock_guard guard(mutex_), {
          return erase_iterator_unlocked(position);
        });
      }

      __host__ __device__ iterator erase(iterator first, iterator last)
      {
        CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((iterator), detail::lock_guard guard(mutex_), {
          while(first != last)
            first = erase_iterator_unlocked(first);
          return first;
        });
      }

      __host__ __device__ iterator erase(const_iterator first,
                                         const_iterator last)
      {
        CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((iterator), detail::lock_guard guard(mutex_), {
          iterator current = iterator(
              const_cast<node*>(first.node_), this, first.bucket_);
          while(current != last)
            current = erase_iterator_unlocked(current);
          return current;
        });
      }

      __host__ __device__ size_type erase(const key_type& key)
      {
        CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((size_type), detail::lock_guard guard(mutex_), {
          if(buckets_ == nullptr)
            return 0;
          const size_type bucket = hash_(key) % bucket_count_;
          node** link = &buckets_[bucket];
          size_type removed = 0;
          while(*link != nullptr)
          {
            node* current = *link;
            if(equal_(key_of(current->value), key))
            {
              *link = current->next;
              delete current;
              --size_;
              ++removed;
            }
            else
            {
              link = &current->next;
            }
          }
          return removed;
        });
      }

    protected:
      using node_type = node;

      __host__ __device__ iterator find_unlocked(const key_type& key)
      {
        size_type bucket = 0;
        node* found = find_node_in_bucket_unlocked(key, bucket);
        if(found == nullptr)
          return end_unlocked();
        return iterator(found, this, bucket);
      }

      __host__ __device__ const_iterator find_const_unlocked(
          const key_type& key) const
      {
        if(buckets_ == nullptr)
          return end_unlocked();
        const size_type bucket = hash_(key) % bucket_count_;
        for(node* current = buckets_[bucket]; current != nullptr;
            current = current->next)
        {
          if(equal_(key_of(current->value), key))
            return const_iterator(current, this, bucket);
        }
        return end_unlocked();
      }

      __host__ __device__ iterator end_unlocked() noexcept
      {
        return iterator(nullptr, this, bucket_count_);
      }

      __host__ __device__ const_iterator end_unlocked() const noexcept
      {
        return const_iterator(nullptr, this, bucket_count_);
      }

      __host__ __device__ local_iterator local_begin_unlocked(
          size_type bucket_index) noexcept
      {
        if(buckets_ == nullptr || bucket_index >= bucket_count_)
          return local_iterator(nullptr, this);
        return local_iterator(buckets_[bucket_index], this);
      }

      __host__ __device__ const_local_iterator local_begin_unlocked(
          size_type bucket_index) const noexcept
      {
        if(buckets_ == nullptr || bucket_index >= bucket_count_)
          return const_local_iterator(nullptr, this);
        return const_local_iterator(buckets_[bucket_index], this);
      }

      __host__ __device__ cu_stl::pair<iterator, bool> insert_unique(
          const value_type& value)
      {
        CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((cu_stl::pair<iterator, bool>), detail::lock_guard guard(mutex_), {
          return insert_unique_unlocked(value);
        });
      }

      __host__ __device__ cu_stl::pair<iterator, bool> insert_unique(
          value_type&& value)
      {
        CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((cu_stl::pair<iterator, bool>), detail::lock_guard guard(mutex_), {
          return insert_unique_unlocked(detail::move(value));
        });
      }

      template<class... Args>
      __host__ __device__ cu_stl::pair<iterator, bool> emplace_unique(
          Args&&... args)
      {
        CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((cu_stl::pair<iterator, bool>), detail::lock_guard guard(mutex_), {
          return emplace_unique_unlocked(detail::forward<Args>(args)...);
        });
      }

      __host__ __device__ iterator insert_multi(const value_type& value)
      {
        CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((iterator), detail::lock_guard guard(mutex_), {
          return insert_multi_unlocked(value);
        });
      }

      __host__ __device__ iterator insert_multi(value_type&& value)
      {
        CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((iterator), detail::lock_guard guard(mutex_), {
          return insert_multi_unlocked(detail::move(value));
        });
      }

      template<class... Args>
      __host__ __device__ iterator emplace_multi(Args&&... args)
      {
        CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((iterator), detail::lock_guard guard(mutex_), {
          return emplace_multi_unlocked(detail::forward<Args>(args)...);
        });
      }

      template<class... Args>
      __host__ __device__ cu_stl::pair<iterator, bool>
      emplace_unique_unlocked(Args&&... args)
      {
        ensure_buckets_unlocked();
        maybe_grow_unlocked();

        node* inserted = new node(detail::forward<Args>(args)...);
        const key_type& key = key_of(inserted->value);
        size_type bucket = 0;
        node* existing = find_node_in_bucket_unlocked(key, bucket);
        if(existing != nullptr)
        {
          delete inserted;
          return cu_stl::pair<iterator, bool>(
              iterator(existing, this, bucket), false);
        }

        insert_at_bucket_head_unlocked(inserted, bucket);
        ++size_;
        return cu_stl::pair<iterator, bool>(
            iterator(inserted, this, bucket), true);
      }

      template<class... Args>
      __host__ __device__ iterator emplace_multi_unlocked(Args&&... args)
      {
        ensure_buckets_unlocked();
        maybe_grow_unlocked();

        node* inserted = new node(detail::forward<Args>(args)...);
        const key_type& key = key_of(inserted->value);
        const size_type bucket = hash_(key) % bucket_count_;
        insert_multi_node_unlocked(inserted, bucket, key);
        ++size_;
        return iterator(inserted, this, bucket);
      }

      __host__ __device__ node* extract_node_unlocked(
          const_iterator position)
      {
        if(position.node_ == nullptr)
          return nullptr;
        node* target = const_cast<node*>(position.node_);
        unlink_node_unlocked(position.bucket_, target);
        target->next = nullptr;
        --size_;
        return target;
      }

      __host__ __device__ node* extract_node_unlocked(const key_type& key)
      {
        if(buckets_ == nullptr)
          return nullptr;
        const size_type bucket = hash_(key) % bucket_count_;
        node** link = &buckets_[bucket];
        while(*link != nullptr)
        {
          node* current = *link;
          if(equal_(key_of(current->value), key))
          {
            *link = current->next;
            current->next = nullptr;
            --size_;
            return current;
          }
          link = &current->next;
        }
        return nullptr;
      }

      __host__ __device__ cu_stl::pair<iterator, bool>
      insert_unique_node_unlocked(node* inserted)
      {
        ensure_buckets_unlocked();
        maybe_grow_unlocked();
        const key_type& key = key_of(inserted->value);
        size_type bucket = 0;
        node* existing = find_node_in_bucket_unlocked(key, bucket);
        if(existing != nullptr)
          return cu_stl::pair<iterator, bool>(
              iterator(existing, this, bucket), false);
        insert_at_bucket_head_unlocked(inserted, bucket);
        ++size_;
        return cu_stl::pair<iterator, bool>(
            iterator(inserted, this, bucket), true);
      }

      __host__ __device__ iterator insert_multi_node_unlocked(node* inserted)
      {
        ensure_buckets_unlocked();
        maybe_grow_unlocked();
        const key_type& key = key_of(inserted->value);
        const size_type bucket = hash_(key) % bucket_count_;
        insert_multi_node_unlocked(inserted, bucket, key);
        ++size_;
        return iterator(inserted, this, bucket);
      }

      mutable detail::mutex mutex_;

    private:
      using bucket_storage_type = cu_managed::managed_raw_array<
          node*, cu_managed::allocation_fallback::host_malloc>;

      __host__ __device__ static const key_type& key_of(
          const value_type& value) noexcept
      {
        return unordered_key<value_type, key_type>::get(value);
      }

      __host__ __device__ static bucket_storage_type
      allocate_bucket_array_unlocked(size_type count)
      {
        bucket_storage_type result(count);
        node** data = result.data();
        for(size_type index = 0; index < count; ++index)
          data[index] = nullptr;
        return result;
      }

      __host__ __device__ void ensure_buckets_unlocked()
      {
        if(buckets_ != nullptr)
          return;
        if(bucket_count_ == 0)
          bucket_count_ = 1;
        bucket_storage_ = allocate_bucket_array_unlocked(bucket_count_);
        buckets_ = bucket_storage_.data();
      }

      __host__ __device__ void clear_nodes_unlocked() noexcept
      {
        if(buckets_ != nullptr)
        {
          for(size_type index = 0; index < bucket_count_; ++index)
          {
            node* current = buckets_[index];
            while(current != nullptr)
            {
              node* next = current->next;
              delete current;
              current = next;
            }
            buckets_[index] = nullptr;
          }
        }
        size_ = 0;
      }

      __host__ __device__ void deallocate_buckets_unlocked() noexcept
      {
        bucket_storage_.reset();
        buckets_ = nullptr;
      }

      __host__ __device__ void rehash_unlocked(size_type count)
      {
        if(count == 0)
          count = 1;

        if(buckets_ == nullptr)
        {
          if(count <= bucket_count_)
            return;
          bucket_storage_ = allocate_bucket_array_unlocked(count);
          buckets_ = bucket_storage_.data();
          bucket_count_ = count;
          return;
        }

        if(count == bucket_count_)
          return;

        bucket_storage_type new_storage =
            allocate_bucket_array_unlocked(count);
        node** new_buckets = new_storage.data();
        for(size_type index = 0; index < bucket_count_; ++index)
        {
          node* current = buckets_[index];
          while(current != nullptr)
          {
            node* next = current->next;
            const size_type new_bucket =
                hash_(key_of(current->value)) % count;
            current->next = new_buckets[new_bucket];
            new_buckets[new_bucket] = current;
            current = next;
          }
        }

        bucket_storage_ = detail::move(new_storage);
        buckets_ = new_buckets;
        bucket_count_ = count;
      }

      __host__ __device__ void maybe_grow_unlocked()
      {
        if(max_load_factor_ <= 0.0f)
          return;
        if(static_cast<float>(size_ + 1) <=
           max_load_factor_ * static_cast<float>(bucket_count_))
          return;
        size_type next = bucket_count_ < 8 ? 8 : bucket_count_ * 2;
        if(next <= bucket_count_)
          next = bucket_count_ + 1;
        rehash_unlocked(next);
      }

      __host__ __device__ node* find_node_in_bucket_unlocked(
          const key_type& key, size_type& bucket) const
      {
        if(buckets_ == nullptr)
          return nullptr;
        bucket = hash_(key) % bucket_count_;
        for(node* current = buckets_[bucket]; current != nullptr;
            current = current->next)
        {
          if(equal_(key_of(current->value), key))
            return current;
        }
        return nullptr;
      }

      __host__ __device__ void insert_at_bucket_head_unlocked(
          node* inserted, size_type bucket)
      {
        inserted->next = buckets_[bucket];
        buckets_[bucket] = inserted;
      }

      __host__ __device__ void insert_multi_node_unlocked(
          node* inserted, size_type bucket, const key_type& key)
      {
        node* current = buckets_[bucket];
        while(current != nullptr)
        {
          if(equal_(key_of(current->value), key))
          {
            inserted->next = current->next;
            current->next = inserted;
            return;
          }
          current = current->next;
        }
        inserted->next = buckets_[bucket];
        buckets_[bucket] = inserted;
      }

      template<class U>
      __host__ __device__ cu_stl::pair<iterator, bool>
      insert_unique_unlocked(U&& value)
      {
        ensure_buckets_unlocked();
        maybe_grow_unlocked();
        const key_type& key = key_of(value);
        size_type bucket = 0;
        node* existing = find_node_in_bucket_unlocked(key, bucket);
        if(existing != nullptr)
          return cu_stl::pair<iterator, bool>(
              iterator(existing, this, bucket), false);

        node* inserted = new node(detail::forward<U>(value));
        insert_at_bucket_head_unlocked(inserted, bucket);
        ++size_;
        return cu_stl::pair<iterator, bool>(
            iterator(inserted, this, bucket), true);
      }

      template<class U>
      __host__ __device__ iterator insert_multi_unlocked(U&& value)
      {
        ensure_buckets_unlocked();
        maybe_grow_unlocked();
        node* inserted = new node(detail::forward<U>(value));
        const size_type bucket = hash_(key_of(inserted->value)) % bucket_count_;
        insert_multi_node_unlocked(inserted, bucket, key_of(inserted->value));
        ++size_;
        return iterator(inserted, this, bucket);
      }

      __host__ __device__ void unlink_node_unlocked(size_type bucket,
                                                    node* target)
      {
        node** link = &buckets_[bucket];
        while(*link != nullptr)
        {
          if(*link == target)
          {
            *link = target->next;
            return;
          }
          link = &(*link)->next;
        }
      }

      __host__ __device__ iterator erase_iterator_unlocked(
          const_iterator position)
      {
        iterator next(
            const_cast<node*>(position.node_), this, position.bucket_);
        ++next;
        node* target = const_cast<node*>(position.node_);
        unlink_node_unlocked(position.bucket_, target);
        delete target;
        --size_;
        return next;
      }

      __host__ __device__ void copy_from_unlocked(
          const unordered_table& other)
      {
        clear_nodes_unlocked();
        deallocate_buckets_unlocked();

        bucket_count_ = other.bucket_count_;
        size_ = 0;
        max_load_factor_ = other.max_load_factor_;
        hash_ = other.hash_;
        equal_ = other.equal_;

        if(other.buckets_ == nullptr)
          return;

#if !defined(__CUDA_ARCH__)
        try
        {
#endif
          bucket_storage_ = allocate_bucket_array_unlocked(bucket_count_);
          buckets_ = bucket_storage_.data();
          for(size_type index = 0; index < bucket_count_; ++index)
          {
            for(node* current = other.buckets_[index]; current != nullptr;
                current = current->next)
            {
              node* copied = new node(current->value);
              copied->next = buckets_[index];
              buckets_[index] = copied;
              ++size_;
            }
          }
#if !defined(__CUDA_ARCH__)
        }
        catch(...)
        {
          clear_nodes_unlocked();
          deallocate_buckets_unlocked();
          throw;
        }
#endif
      }

      __host__ __device__ void swap_unlocked(unordered_table& other) noexcept
      {
        bucket_storage_.swap(other.bucket_storage_);
        detail::swap(buckets_, other.buckets_);
        detail::swap(bucket_count_, other.bucket_count_);
        detail::swap(size_, other.size_);
        detail::swap(max_load_factor_, other.max_load_factor_);
        detail::swap(hash_, other.hash_);
        detail::swap(equal_, other.equal_);
      }

      bucket_storage_type bucket_storage_;
      node** buckets_;
      size_type bucket_count_;
      size_type size_;
      float max_load_factor_;
      Hash hash_;
      KeyEqual equal_;
    };
  } // namespace detail
} // namespace cu_stl
