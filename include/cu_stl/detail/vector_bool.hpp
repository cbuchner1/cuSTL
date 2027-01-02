// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#pragma once

#include "config.hpp"
#include "errors.hpp"
#include "synchronization.hpp"
#include "utility.hpp"
#include <cu_managed/memory>
#include <cu_stl/functional>
#include <cu_stl/iterator>

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <cu_stl/initializer_list>

namespace cu_stl
{
  /**
   * Bit-packed specialization of vector<T>. Bits are stored in 64-bit words in
   * a managed raw array, and reference/iterator proxies read and write through
   * the container's system lock.
   */
  template<>
  class vector<bool> : public cu_managed::HostFallbackObject
  {
  public:
    using value_type = bool;
    using size_type = std::size_t;
    using difference_type = std::ptrdiff_t;
    using const_reference = bool;
    using pointer = bool*;
    using const_pointer = const bool*;

  private:
    using word_type = std::uint64_t;
    using storage_type = cu_managed::managed_raw_array<
        word_type, cu_managed::allocation_fallback::host_malloc>;

    static constexpr size_type word_bits = 64;

  public:
    template<bool IsConst>
    class basic_iterator;

    class reference
    {
    public:
      __host__ __device__ reference() noexcept {}

      __host__ __device__ reference& operator=(bool value)
      {
        owner_->set_reference(index_, value);
        return *this;
      }

      __host__ __device__ reference& operator=(const reference& other)
      {
        return *this = static_cast<bool>(other);
      }

      __host__ __device__ operator bool() const
      {
        return owner_->get_reference(index_);
      }

      __host__ __device__ bool operator~() const
      {
        return !static_cast<bool>(*this);
      }

      __host__ __device__ reference& flip()
      {
        owner_->flip_reference(index_);
        return *this;
      }

    private:
      template<bool>
      friend class basic_iterator;
      friend class vector;

      __host__ __device__ reference(vector* owner, size_type index) noexcept
          : owner_(owner), index_(index)
      {
      }

      vector* owner_ = nullptr;
      size_type index_ = 0;
    };

    template<bool IsConst>
    class basic_iterator
    {
    public:
      using owner_type =
          typename conditional<IsConst, const vector*, vector*>::type;
      using value_type = bool;
      using difference_type = std::ptrdiff_t;
      using pointer = void;
      using reference = typename conditional<
          IsConst, bool, typename cu_stl::vector<bool>::reference>::type;
      using iterator_category = cu_stl::random_access_iterator_tag;
      using iterator_concept = cu_stl::random_access_iterator_tag;

      __host__ __device__ basic_iterator() noexcept {}

      template<bool OtherConst,
               enable_if_t<IsConst && !OtherConst, int> = 0>
      __host__ __device__ basic_iterator(
          const basic_iterator<OtherConst>& other) noexcept
          : owner_(other.owner_), index_(other.index_)
      {
      }

      __host__ __device__ reference operator*() const
      {
        if constexpr(IsConst)
          return owner_->get_reference(index_);
        else
          return reference(owner_, index_);
      }

      __host__ __device__ reference operator[](difference_type offset) const
      {
        return *(*this + offset);
      }

      __host__ __device__ basic_iterator& operator++() noexcept
      {
        ++index_;
        return *this;
      }

      __host__ __device__ basic_iterator operator++(int) noexcept
      {
        basic_iterator copy(*this);
        ++index_;
        return copy;
      }

      __host__ __device__ basic_iterator& operator--() noexcept
      {
        --index_;
        return *this;
      }

      __host__ __device__ basic_iterator operator--(int) noexcept
      {
        basic_iterator copy(*this);
        --index_;
        return copy;
      }

      __host__ __device__ basic_iterator& operator+=(
          difference_type offset) noexcept
      {
        index_ = static_cast<size_type>(
            static_cast<difference_type>(index_) + offset);
        return *this;
      }

      __host__ __device__ basic_iterator& operator-=(
          difference_type offset) noexcept
      {
        return *this += -offset;
      }

      __host__ __device__ friend basic_iterator operator+(
          basic_iterator iterator, difference_type offset) noexcept
      {
        iterator += offset;
        return iterator;
      }

      __host__ __device__ friend basic_iterator operator+(
          difference_type offset, basic_iterator iterator) noexcept
      {
        iterator += offset;
        return iterator;
      }

      __host__ __device__ friend basic_iterator operator-(
          basic_iterator iterator, difference_type offset) noexcept
      {
        return iterator + -offset;
      }

      __host__ __device__ difference_type operator-(
          const basic_iterator& other) const noexcept
      {
        return static_cast<difference_type>(index_) -
               static_cast<difference_type>(other.index_);
      }

      template<bool OtherConst>
      __host__ __device__ bool operator==(
          const basic_iterator<OtherConst>& other) const noexcept
      {
        return owner_ == other.owner_ && index_ == other.index_;
      }

      template<bool OtherConst>
      __host__ __device__ bool operator!=(
          const basic_iterator<OtherConst>& other) const noexcept
      {
        return !(*this == other);
      }

      template<bool OtherConst>
      __host__ __device__ bool operator<(
          const basic_iterator<OtherConst>& other) const noexcept
      {
        return index_ < other.index_;
      }

      template<bool OtherConst>
      __host__ __device__ bool operator>(
          const basic_iterator<OtherConst>& other) const noexcept
      {
        return other < *this;
      }

      template<bool OtherConst>
      __host__ __device__ bool operator<=(
          const basic_iterator<OtherConst>& other) const noexcept
      {
        return !(other < *this);
      }

      template<bool OtherConst>
      __host__ __device__ bool operator>=(
          const basic_iterator<OtherConst>& other) const noexcept
      {
        return !(*this < other);
      }

    private:
      friend class vector;
      template<bool>
      friend class basic_iterator;

      __host__ __device__ basic_iterator(owner_type owner,
                                         size_type index) noexcept
          : owner_(owner), index_(index)
      {
      }

      owner_type owner_ = nullptr;
      size_type index_ = 0;
    };

    using iterator = basic_iterator<false>;
    using const_iterator = basic_iterator<true>;
    using reverse_iterator = cu_stl::reverse_iterator<iterator>;
    using const_reverse_iterator = cu_stl::reverse_iterator<const_iterator>;

    __host__ __device__ vector() noexcept {}

    __host__ __device__ explicit vector(size_type count)
    {
      allocate_initial(count, false);
    }

    __host__ __device__ vector(size_type count, bool value)
    {
      allocate_initial(count, value);
    }

    __host__ vector(cu_stl::initializer_list<bool> values)
    {
      auto new_storage = allocate_storage(values.size());
      word_type* new_words = new_storage.data();
      size_type index = 0;
      for(bool value : values)
        write_bit(new_words, index++, value);
      storage_ = detail::move(new_storage);
      size_ = values.size();
      capacity_ = values.size();
    }

    template<class InputIt,
             typename std::enable_if<!std::is_integral<InputIt>::value,
                                     int>::type = 0>
    __host__ __device__ vector(InputIt first, InputIt last)
    {
#if defined(__CUDA_ARCH__)
      for(; first != last; ++first)
        push_back_unlocked(static_cast<bool>(*first));
#else
      try
      {
        for(; first != last; ++first)
          push_back_unlocked(static_cast<bool>(*first));
      }
      catch(...)
      {
        release_storage();
        throw;
      }
#endif
    }

    __host__ __device__ vector(const vector& other)
    {
      CU_STL_DETAIL_PASCAL_WARP_LOCKED(detail::lock_guard guard(other.mutex_)) {
        copy_from_unlocked(other);
      }
    }

    __host__ __device__ vector(vector&& other) noexcept
    {
      CU_STL_DETAIL_PASCAL_WARP_LOCKED(detail::lock_guard guard(other.mutex_)) {
        storage_ = detail::move(other.storage_);
        size_ = other.size_;
        capacity_ = other.capacity_;
        other.size_ = 0;
        other.capacity_ = 0;
      }
    }

    __host__ __device__ ~vector() {}

    __host__ __device__ vector& operator=(const vector& other)
    {
      if(this != &other)
      {
        CU_STL_DETAIL_PASCAL_WARP_LOCKED(
            detail::dual_lock guard(mutex_, other.mutex_)) {
          vector replacement;
          replacement.copy_from_unlocked(other);
          swap_storage(replacement);
        }
      }
      return *this;
    }

    __host__ __device__ vector& operator=(vector&& other) noexcept
    {
      if(this != &other)
      {
        CU_STL_DETAIL_PASCAL_WARP_LOCKED(
            detail::dual_lock guard(mutex_, other.mutex_)) {
          storage_ = detail::move(other.storage_);
          size_ = other.size_;
          capacity_ = other.capacity_;
          other.size_ = 0;
          other.capacity_ = 0;
        }
      }
      return *this;
    }

    __host__ vector& operator=(cu_stl::initializer_list<bool> values)
    {
      CU_STL_DETAIL_HOST_LOCKED(detail::lock_guard guard(mutex_)) {
        vector replacement(values);
        swap_storage(replacement);
        return *this;
      }
    }

    template<class InputIt,
             typename std::enable_if<!std::is_integral<InputIt>::value,
                                     int>::type = 0>
    __host__ __device__ void assign(InputIt first, InputIt last)
    {
      vector replacement(first, last);
      CU_STL_DETAIL_PASCAL_WARP_LOCKED(detail::lock_guard guard(mutex_)) {
        swap_storage(replacement);
      }
    }

    __host__ __device__ void assign(size_type count, bool value)
    {
      vector replacement(count, value);
      CU_STL_DETAIL_PASCAL_WARP_LOCKED(detail::lock_guard guard(mutex_)) {
        swap_storage(replacement);
      }
    }

    __host__ void assign(cu_stl::initializer_list<bool> values)
    {
      vector replacement(values);
      CU_STL_DETAIL_HOST_LOCKED(detail::lock_guard guard(mutex_)) {
        swap_storage(replacement);
      }
    }

    __host__ __device__ void swap(vector& other) noexcept
    {
      if(this != &other)
      {
        CU_STL_DETAIL_PASCAL_WARP_LOCKED(
            detail::dual_lock guard(mutex_, other.mutex_)) {
          swap_storage(other);
        }
      }
    }

    __host__ __device__ size_type size() const noexcept
    {
      CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((size_type), detail::lock_guard guard(mutex_), {
        return size_;
      });
    }

    __host__ __device__ size_type capacity() const noexcept
    {
      CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((size_type), detail::lock_guard guard(mutex_), {
        return capacity_;
      });
    }

    __host__ __device__ bool empty() const noexcept
    {
      CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((bool), detail::lock_guard guard(mutex_), {
        return size_ == 0;
      });
    }

    __host__ __device__ size_type max_size() const noexcept
    {
      return static_cast<size_type>(-1);
    }

    __host__ __device__ void reserve(size_type count)
    {
      CU_STL_DETAIL_PASCAL_WARP_LOCKED(detail::lock_guard guard(mutex_)) {
        reserve_impl(count);
      }
    }

    __host__ __device__ void shrink_to_fit()
    {
      CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((void), detail::lock_guard guard(mutex_), {
        if(capacity_ == size_)
          return;
        if(size_ == 0)
        {
          storage_.reset();
          capacity_ = 0;
          return;
        }

        auto new_storage = allocate_storage(size_);
        word_type* new_words = new_storage.data();
        for(size_type index = 0; index < size_; ++index)
          if(bit_unlocked(index))
            write_bit(new_words, index, true);
        storage_ = detail::move(new_storage);
        capacity_ = size_;
      });
    }

    __host__ __device__ void resize(size_type count)
    {
      resize(count, false);
    }

    __host__ __device__ void resize(size_type count, bool value)
    {
      CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((void), detail::lock_guard guard(mutex_), {
        if(count < size_)
        {
          clear_bits_unlocked(count, size_);
          size_ = count;
          return;
        }
        if(count == size_)
          return;

        if(count > capacity_)
          reserve_impl(growth_capacity(count));
        if(value)
        {
          for(size_type index = size_; index < count; ++index)
            set_bit_unlocked(index, true);
        }
        else
        {
          clear_bits_unlocked(size_, count);
        }
        size_ = count;
      });
    }

    __host__ __device__ void clear() noexcept
    {
      CU_STL_DETAIL_PASCAL_WARP_LOCKED(detail::lock_guard guard(mutex_)) {
        clear_bits_unlocked(0, size_);
        size_ = 0;
      }
    }

    __host__ __device__ iterator begin() noexcept
    {
      CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((iterator), detail::lock_guard guard(mutex_), {
        return iterator(this, 0);
      });
    }

    __host__ __device__ const_iterator begin() const noexcept
    {
      CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((const_iterator), detail::lock_guard guard(mutex_), {
        return const_iterator(this, 0);
      });
    }

    __host__ __device__ const_iterator cbegin() const noexcept
    {
      return begin();
    }

    __host__ __device__ iterator end() noexcept
    {
      CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((iterator), detail::lock_guard guard(mutex_), {
        return iterator(this, size_);
      });
    }

    __host__ __device__ const_iterator end() const noexcept
    {
      CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((const_iterator), detail::lock_guard guard(mutex_), {
        return const_iterator(this, size_);
      });
    }

    __host__ __device__ const_iterator cend() const noexcept
    {
      return end();
    }

    __host__ __device__ reverse_iterator rbegin() noexcept
    {
      CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((reverse_iterator), detail::lock_guard guard(mutex_), {
        return reverse_iterator(iterator(this, size_));
      });
    }

    __host__ __device__ const_reverse_iterator rbegin() const noexcept
    {
      CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((const_reverse_iterator), detail::lock_guard guard(mutex_), {
        return const_reverse_iterator(const_iterator(this, size_));
      });
    }

    __host__ __device__ const_reverse_iterator crbegin() const noexcept
    {
      return rbegin();
    }

    __host__ __device__ reverse_iterator rend() noexcept
    {
      CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((reverse_iterator), detail::lock_guard guard(mutex_), {
        return reverse_iterator(iterator(this, 0));
      });
    }

    __host__ __device__ const_reverse_iterator rend() const noexcept
    {
      CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((const_reverse_iterator), detail::lock_guard guard(mutex_), {
        return const_reverse_iterator(const_iterator(this, 0));
      });
    }

    __host__ __device__ const_reverse_iterator crend() const noexcept
    {
      return rend();
    }

    __host__ __device__ reference operator[](size_type index) noexcept
    {
      CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((reference), detail::lock_guard guard(mutex_), {
        return reference(this, index);
      });
    }

    __host__ __device__ bool operator[](size_type index) const noexcept
    {
      CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((bool), detail::lock_guard guard(mutex_), {
        return bit_unlocked(index);
      });
    }

    __host__ __device__ reference at(size_type index)
    {
      CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((reference), detail::lock_guard guard(mutex_), {
        if(index >= size_)
          detail::fail_out_of_range("cu_stl::vector<bool>::at: index out of range");
        return reference(this, index);
      });
    }

    __host__ __device__ bool at(size_type index) const
    {
      CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((bool), detail::lock_guard guard(mutex_), {
        if(index >= size_)
          detail::fail_out_of_range("cu_stl::vector<bool>::at: index out of range");
        return bit_unlocked(index);
      });
    }

    __host__ __device__ reference front() noexcept
    {
      CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((reference), detail::lock_guard guard(mutex_), {
        return reference(this, 0);
      });
    }

    __host__ __device__ bool front() const noexcept
    {
      CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((bool), detail::lock_guard guard(mutex_), {
        return bit_unlocked(0);
      });
    }

    __host__ __device__ reference back() noexcept
    {
      CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((reference), detail::lock_guard guard(mutex_), {
        return reference(this, size_ - 1);
      });
    }

    __host__ __device__ bool back() const noexcept
    {
      CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((bool), detail::lock_guard guard(mutex_), {
        return bit_unlocked(size_ - 1);
      });
    }

    __host__ __device__ void push_back(bool value)
    {
      CU_STL_DETAIL_PASCAL_WARP_LOCKED(detail::lock_guard guard(mutex_)) {
        push_back_unlocked(value);
      }
    }

    template<class... Args>
    __host__ __device__ reference emplace_back(Args&&... args)
    {
      // Evaluate before locking: an argument may be another reference proxy
      // into this vector, which would recursively acquire the same lock.
      const bool value = bool(detail::forward<Args>(args)...);
      CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((reference), detail::lock_guard guard(mutex_), {
        push_back_unlocked(value);
        return reference(this, size_ - 1);
      });
    }

    __host__ __device__ void pop_back() noexcept
    {
      CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((void), detail::lock_guard guard(mutex_), {
        if(size_ == 0)
          return;
        --size_;
        set_bit_unlocked(size_, false);
      });
    }

    __host__ __device__ iterator insert(const_iterator position, bool value)
    {
      CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((iterator), detail::lock_guard guard(mutex_), {
        return insert_unlocked(index_of_unlocked(position), value);
      });
    }

    template<class InputIt,
             typename std::enable_if<!std::is_integral<InputIt>::value,
                                     int>::type = 0>
    __host__ __device__ iterator insert(const_iterator position,
                                        InputIt first, InputIt last)
    {
      vector values(first, last);
      CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((iterator), detail::lock_guard guard(mutex_), {
        return insert_range_unlocked(position, values);
      });
    }

    __host__ __device__ iterator insert(const_iterator position,
                                        size_type count, bool value)
    {
      vector values(count, value);
      CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((iterator), detail::lock_guard guard(mutex_), {
        return insert_range_unlocked(position, values);
      });
    }

    __host__ iterator insert(const_iterator position,
                             cu_stl::initializer_list<bool> values)
    {
      vector replacement(values);
      CU_STL_DETAIL_HOST_LOCKED(detail::lock_guard guard(mutex_)) {
        return insert_range_unlocked(position, replacement);
      }
    }

    template<class... Args>
    __host__ __device__ iterator emplace(const_iterator position, Args&&... args)
    {
      // See emplace_back: evaluate before locking to avoid recursive locking
      // when an argument is a reference proxy into the same vector.
      const bool value = bool(detail::forward<Args>(args)...);
      CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((iterator), detail::lock_guard guard(mutex_), {
        return insert_unlocked(index_of_unlocked(position), value);
      });
    }

    __host__ __device__ iterator erase(const_iterator position)
    {
      CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((iterator), detail::lock_guard guard(mutex_), {
        const size_type index = index_of_unlocked(position);
        if(index == size_)
          detail::fail_out_of_range(
              "cu_stl::vector<bool>::erase: invalid iterator");
        return erase_range_unlocked(index, index + 1);
      });
    }

    __host__ __device__ iterator erase(const_iterator first,
                                       const_iterator last)
    {
      CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((iterator), detail::lock_guard guard(mutex_), {
        const size_type begin_index = index_of_unlocked(first);
        const size_type end_index = index_of_unlocked(last);
        if(end_index < begin_index)
          detail::fail_out_of_range(
              "cu_stl::vector<bool>::erase: invalid range");
        return erase_range_unlocked(begin_index, end_index);
      });
    }

  private:
    __host__ __device__ void allocate_initial(size_type count, bool value)
    {
      check_capacity(count);
      auto new_storage = allocate_storage(count);
      if(value)
      {
        for(size_type index = 0; index < count; ++index)
          write_bit(new_storage.data(), index, true);
      }
      storage_ = detail::move(new_storage);
      size_ = count;
      capacity_ = count;
    }

    __host__ __device__ static storage_type allocate_storage(size_type bits)
    {
      if(bits == 0)
        return storage_type();
      const size_type words = (bits + word_bits - 1) / word_bits;
      storage_type result(words);
      word_type* data = result.data();
      for(size_type index = 0; index < words; ++index)
        data[index] = 0;
      return result;
    }

    __host__ __device__ static void write_bit(word_type* words,
                                              size_type index, bool value) noexcept
    {
      const word_type mask = word_type(1) << (index % word_bits);
      if(value)
        words[index / word_bits] |= mask;
      else
        words[index / word_bits] &= ~mask;
    }

    __host__ __device__ word_type* words_unlocked() noexcept
    {
      return storage_.data();
    }

    __host__ __device__ const word_type* words_unlocked() const noexcept
    {
      return storage_.data();
    }

    __host__ __device__ bool bit_unlocked(size_type index) const noexcept
    {
      return (words_unlocked()[index / word_bits] &
              (word_type(1) << (index % word_bits))) != 0;
    }

    __host__ __device__ void set_bit_unlocked(size_type index, bool value) noexcept
    {
      write_bit(words_unlocked(), index, value);
    }

    __host__ __device__ void clear_bits_unlocked(size_type first,
                                                 size_type last) noexcept
    {
      for(size_type index = first; index < last; ++index)
        set_bit_unlocked(index, false);
    }

    __host__ __device__ void release_storage() noexcept
    {
      storage_.reset();
      size_ = 0;
      capacity_ = 0;
    }

    __host__ __device__ void swap_storage(vector& other) noexcept
    {
      storage_.swap(other.storage_);
      detail::swap(size_, other.size_);
      detail::swap(capacity_, other.capacity_);
    }

    __host__ __device__ void copy_from_unlocked(const vector& other)
    {
      const size_type count = other.size_;
      auto new_storage = allocate_storage(count);
      word_type* new_words = new_storage.data();
      for(size_type index = 0; index < count; ++index)
        if(other.bit_unlocked(index))
          write_bit(new_words, index, true);
      storage_ = detail::move(new_storage);
      size_ = count;
      capacity_ = count;
    }

    __host__ __device__ size_type maximum_capacity() const noexcept
    {
      return static_cast<size_type>(-1);
    }

    __host__ __device__ void check_capacity(size_type count) const
    {
      if(count > maximum_capacity())
        detail::fail_length_error(
            "cu_stl::vector<bool> capacity exceeds max_size");
    }

    __host__ __device__ size_type growth_capacity(size_type required) const
    {
      check_capacity(required);
      size_type result = capacity_ == 0 ? 1 : capacity_;
      while(result < required)
      {
        if(result > maximum_capacity() / 2)
        {
          result = required;
          break;
        }
        result *= 2;
      }
      if(result < required)
        result = required;
      return result;
    }

    __host__ __device__ void reserve_impl(size_type count)
    {
      if(count <= capacity_)
        return;
      check_capacity(count);
      auto new_storage = allocate_storage(count);
      word_type* new_words = new_storage.data();
      for(size_type index = 0; index < size_; ++index)
        if(bit_unlocked(index))
          write_bit(new_words, index, true);
      storage_ = detail::move(new_storage);
      capacity_ = count;
    }

    __host__ __device__ size_type index_of_unlocked(
        const_iterator position) const
    {
      if(position.owner_ != this || position.index_ > size_)
        detail::fail_out_of_range(
            "cu_stl::vector<bool>: iterator does not belong to this vector");
      return position.index_;
    }

    __host__ __device__ void push_back_unlocked(bool value)
    {
      if(size_ == maximum_capacity())
        detail::fail_length_error(
            "cu_stl::vector<bool> size exceeds max_size");
      if(size_ == capacity_)
        reserve_impl(growth_capacity(size_ + 1));
      set_bit_unlocked(size_, value);
      ++size_;
    }

    __host__ __device__ iterator insert_range_unlocked(
        const_iterator position, const vector& values)
    {
      const size_type result_index = index_of_unlocked(position);
      size_type index = result_index;
      for(size_type source = 0; source < values.size_; ++source)
      {
        insert_unlocked(index, values.bit_unlocked(source));
        ++index;
      }
      return iterator(this, result_index);
    }

    __host__ __device__ iterator insert_unlocked(size_type index, bool value)
    {
      if(index > size_)
        detail::fail_out_of_range(
            "cu_stl::vector<bool>::insert: iterator out of range");
      if(size_ == maximum_capacity())
        detail::fail_length_error(
            "cu_stl::vector<bool> size exceeds max_size");
      if(size_ == capacity_)
        reserve_impl(growth_capacity(size_ + 1));
      for(size_type current = size_; current > index; --current)
        set_bit_unlocked(current, bit_unlocked(current - 1));
      set_bit_unlocked(index, value);
      ++size_;
      return iterator(this, index);
    }

    __host__ __device__ iterator erase_range_unlocked(size_type first,
                                                      size_type last)
    {
      if(first == last)
        return iterator(this, first);
      if(first > last || last > size_)
        detail::fail_out_of_range(
            "cu_stl::vector<bool>::erase: invalid range");
      const size_type removed = last - first;
      for(size_type index = last; index < size_; ++index)
        set_bit_unlocked(index - removed, bit_unlocked(index));
      clear_bits_unlocked(size_ - removed, size_);
      size_ -= removed;
      return iterator(this, first);
    }

    __host__ __device__ bool get_reference(size_type index) const
    {
      CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN((bool), detail::lock_guard guard(mutex_), {
        if(index >= size_)
          detail::fail_out_of_range(
              "cu_stl::vector<bool>::reference: index out of range");
        return bit_unlocked(index);
      });
    }

    __host__ __device__ void set_reference(size_type index, bool value)
    {
      CU_STL_DETAIL_PASCAL_WARP_LOCKED(detail::lock_guard guard(mutex_)) {
        if(index >= size_)
          detail::fail_out_of_range(
              "cu_stl::vector<bool>::reference: index out of range");
        set_bit_unlocked(index, value);
      }
    }

    __host__ __device__ void flip_reference(size_type index)
    {
      CU_STL_DETAIL_PASCAL_WARP_LOCKED(detail::lock_guard guard(mutex_)) {
        if(index >= size_)
          detail::fail_out_of_range(
              "cu_stl::vector<bool>::reference: index out of range");
        set_bit_unlocked(index, !bit_unlocked(index));
      }
    }

    mutable detail::mutex mutex_;
    storage_type storage_;
    size_type size_ = 0;
    size_type capacity_ = 0;
  };

  template<>
  struct hash<vector<bool>>
  {
    __host__ __device__ std::size_t operator()(
        const vector<bool>& value) const noexcept
    {
      std::uint64_t result = 14695981039346656037ULL;
      for(std::size_t index = 0; index < value.size(); ++index)
      {
        result ^= value[index] ? 1ULL : 0ULL;
        result *= 1099511628211ULL;
      }
      return static_cast<std::size_t>(detail::hash_mix(result));
    }
  };

  /// \cond
  // Swapping two vector<bool> proxies must exchange bit values rather than
  // copy the proxy's element binding. This specialization makes the generic
  // cu_stl::swap correct for vector<bool>.
  template<>
  __host__ __device__ inline void swap<cu_stl::vector<bool>::reference>(
      cu_stl::vector<bool>::reference& lhs,
      cu_stl::vector<bool>::reference& rhs) noexcept(
      is_nothrow_move_constructible<cu_stl::vector<bool>::reference>::value &&
      is_nothrow_move_assignable<cu_stl::vector<bool>::reference>::value)
  {
    const bool temporary = static_cast<bool>(lhs);
    lhs = static_cast<bool>(rhs);
    rhs = temporary;
  }
  /// \endcond
} // namespace cu_stl
