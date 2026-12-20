// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#pragma once

// Internal device-algorithm dispatch, partitioning, and reduction helpers.
// Public algorithms in <cu_stl/algorithm> are thin policy-first facades over
// these implementation details.

#include "config.hpp"
#include "errors.hpp"

#include <cu_stl/execution>
#include <cu_stl/functional>
#include <cu_stl/iterator>
#include <cu_stl/type_traits>
#include <cu_stl/utility>

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cooperative_groups/scan.h>
#include <cuda_runtime.h>
#endif

namespace cu_stl
{
  namespace detail
  {
    template<class Policy>
    struct is_device_policy : false_type
    {
    };

    template<>
    struct is_device_policy<execution::device_single_thread> : true_type
    {
    };

    template<class Group>
    struct is_device_policy<execution::device_scope<Group>> : true_type
    {
    };

    template<class Group>
    struct is_device_policy<execution::device_scratch_scope<Group>> : true_type
    {
    };

    template<class Policy>
    struct is_scratch_policy : false_type
    {
    };

    template<class Group>
    struct is_scratch_policy<execution::device_scratch_scope<Group>> : true_type
    {
    };

    template<class Policy>
    struct is_compaction_policy : false_type
    {
    };

    template<>
    struct is_compaction_policy<execution::device_single_thread> : true_type
    {
    };

    template<class Group>
    struct is_compaction_policy<execution::device_scratch_scope<Group>>
        : true_type
    {
    };

    template<class Policy>
    struct is_sort_policy : is_compaction_policy<Policy>
    {
    };

    template<class Iterator>
    struct is_forward_iterator
        : is_base_of<forward_iterator_tag,
                     typename iterator_traits<Iterator>::iterator_category>
    {
    };

    template<class Iterator>
    struct is_bidirectional_iterator
        : is_base_of<bidirectional_iterator_tag,
                     typename iterator_traits<Iterator>::iterator_category>
    {
    };

    template<class Iterator>
    struct is_random_access_iterator
        : is_base_of<random_access_iterator_tag,
                     typename iterator_traits<Iterator>::iterator_category>
    {
    };

    template<class Group>
    struct device_group_supports_reduce : true_type
    {
    };

#if defined(__CUDACC__)
    template<>
    struct device_group_supports_reduce<cooperative_groups::grid_group>
        : false_type
    {
    };
#endif

    template<class Group>
    struct is_thread_block_group : false_type
    {
    };

#if defined(__CUDACC__)
    template<>
    struct is_thread_block_group<cooperative_groups::thread_block>
        : true_type
    {
    };

    template<class Value, class Operation>
    __device__ Value device_block_reduce(
        cooperative_groups::thread_block block, Value value,
        Operation operation)
    {
      static_assert(is_trivially_copyable<Value>::value,
                    "cu_stl block reduction requires a trivially copyable "
                    "value type");
      __shared__ Value warp_partials[32];
      auto warp = cooperative_groups::coalesced_threads();
      const unsigned int warp_index =
          block.thread_rank() / 32U;
      const unsigned int warp_count = (block.size() + 31U) / 32U;
      const Value warp_value =
          cooperative_groups::reduce(warp, value, operation);
      if(warp.thread_rank() == 0U)
        warp_partials[warp_index] = warp_value;
      block.sync();
      Value result = warp_partials[0];
      for(unsigned int index = 1; index < warp_count; ++index)
        result = operation(result, warp_partials[index]);
      return result;
    }
#endif

    __device__ inline std::size_t device_policy_size(
        const execution::device_single_thread&) noexcept
    {
      return 1;
    }

    template<class Group>
    __device__ inline std::size_t device_policy_size(
        const execution::device_scope<Group>& policy) noexcept
    {
      return static_cast<std::size_t>(policy.group.size());
    }

    template<class Group>
    __device__ inline std::size_t device_policy_size(
        const execution::device_scratch_scope<Group>& policy) noexcept
    {
      return static_cast<std::size_t>(policy.group.size());
    }

    __device__ inline std::size_t device_policy_rank(
        const execution::device_single_thread&) noexcept
    {
      return 0;
    }

    template<class Group>
    __device__ inline std::size_t device_policy_rank(
        const execution::device_scope<Group>& policy) noexcept
    {
      return static_cast<std::size_t>(policy.group.thread_rank());
    }

    template<class Group>
    __device__ inline std::size_t device_policy_rank(
        const execution::device_scratch_scope<Group>& policy) noexcept
    {
      return static_cast<std::size_t>(policy.group.thread_rank());
    }

    __device__ inline void device_policy_sync(
        const execution::device_single_thread&) noexcept
    {
    }

    template<class Group>
    __device__ inline void device_policy_sync(
        const execution::device_scope<Group>& policy)
    {
      if(policy.group.size() > 1U)
        policy.group.sync();
    }

    template<class Group>
    __device__ inline void device_policy_sync(
        const execution::device_scratch_scope<Group>& policy)
    {
      if(policy.group.size() > 1U)
        policy.group.sync();
    }

    struct device_min_size
    {
      __device__ std::size_t operator()(std::size_t lhs,
                                       std::size_t rhs) const noexcept
      {
        return lhs < rhs ? lhs : rhs;
      }
    };

#if defined(__CUDACC__)
    template<class Group>
    __device__ unsigned long long* device_scratch_word(
        const execution::device_scratch_scope<Group>& policy)
    {
      if(policy.scratch == nullptr ||
         policy.scratch_size < sizeof(unsigned long long))
        fail_insufficient_scratch(
            "cu_stl: grid scratch buffer is too small");
      return static_cast<unsigned long long*>(policy.scratch);
    }

    template<class Group, class Value>
    __device__ Value device_reduce_scratch(
        const execution::device_scratch_scope<Group>& policy, Value value,
        cu_stl::plus<Value>)
    {
      static_assert(is_same<Group, cooperative_groups::grid_group>::value,
                    "the scratch policy is intended for grid-scope groups");
      if(policy.group.size() == 1U)
        return value;
      unsigned long long* scratch = device_scratch_word(policy);
      if(policy.group.thread_rank() == 0U)
        *scratch = 0ULL;
      policy.group.sync();
      atomicAdd(scratch, static_cast<unsigned long long>(value));
      policy.group.sync();
      return static_cast<Value>(*scratch);
    }

    template<class Group>
    __device__ bool device_reduce_scratch(
        const execution::device_scratch_scope<Group>& policy, bool value,
        cu_stl::logical_and<bool>)
    {
      static_assert(is_same<Group, cooperative_groups::grid_group>::value,
                    "the scratch policy is intended for grid-scope groups");
      if(policy.group.size() == 1U)
        return value;
      unsigned long long* scratch = device_scratch_word(policy);
      if(policy.group.thread_rank() == 0U)
        *scratch = 0ULL;
      policy.group.sync();
      if(!value)
        atomicAdd(scratch, 1ULL);
      policy.group.sync();
      return *scratch == 0ULL;
    }

    template<class Group>
    __device__ bool device_reduce_scratch(
        const execution::device_scratch_scope<Group>& policy, bool value,
        cu_stl::logical_or<bool>)
    {
      static_assert(is_same<Group, cooperative_groups::grid_group>::value,
                    "the scratch policy is intended for grid-scope groups");
      if(policy.group.size() == 1U)
        return value;
      unsigned long long* scratch = device_scratch_word(policy);
      if(policy.group.thread_rank() == 0U)
        *scratch = 0ULL;
      policy.group.sync();
      if(value)
        atomicAdd(scratch, 1ULL);
      policy.group.sync();
      return *scratch != 0ULL;
    }

    template<class Group, class Value>
    __device__ Value device_reduce_scratch(
        const execution::device_scratch_scope<Group>& policy, Value value,
        device_min_size)
    {
      static_assert(is_same<Group, cooperative_groups::grid_group>::value,
                    "the scratch policy is intended for grid-scope groups");
      if(policy.group.size() == 1U)
        return value;
      unsigned long long* scratch = device_scratch_word(policy);
      if(policy.group.thread_rank() == 0U)
        *scratch = ~0ULL;
      policy.group.sync();
      atomicMin(scratch, static_cast<unsigned long long>(value));
      policy.group.sync();
      return static_cast<Value>(*scratch);
    }
#endif

    template<class Group>
    __device__ std::size_t* device_scratch_sizes(
        const execution::device_scratch_scope<Group>& policy,
        std::size_t count)
    {
      if(policy.scratch == nullptr ||
         policy.scratch_size < count * sizeof(std::size_t) ||
         reinterpret_cast<std::uintptr_t>(policy.scratch) %
                 alignof(std::size_t) != 0)
        fail_insufficient_scratch(
            "cu_stl: compaction scratch buffer is too small or misaligned");
      return static_cast<std::size_t*>(policy.scratch);
    }

    template<class T, class Group>
    __device__ T* device_scratch_staging(
        const execution::device_scratch_scope<Group>& policy,
        std::size_t group_size, std::size_t count)
    {
      const std::size_t counts_bytes =
          (group_size + 1) * sizeof(std::size_t);
      const std::size_t alignment = alignof(T);
      const std::size_t offset =
          (counts_bytes + alignment - 1) / alignment * alignment;
      const std::size_t required = offset + count * sizeof(T);
      const std::uintptr_t address =
          reinterpret_cast<std::uintptr_t>(policy.scratch);
      if(policy.scratch == nullptr || policy.scratch_size < required ||
         address % alignof(std::size_t) != 0 || address % alignment != 0)
        fail_insufficient_scratch(
            "cu_stl: compaction staging buffer is too small or misaligned");
      return reinterpret_cast<T*>(
          static_cast<unsigned char*>(policy.scratch) + offset);
    }

    template<class Group>
    __device__ cu_stl::pair<std::size_t, std::size_t>
    device_exclusive_prefix(
        const execution::device_scratch_scope<Group>& policy,
        std::size_t group_size, std::size_t local_count)
    {
      std::size_t* counts = device_scratch_sizes(policy, group_size + 1);
      const std::size_t rank =
          static_cast<std::size_t>(policy.group.thread_rank());
      counts[rank] = local_count;
      if(group_size > 1U)
        policy.group.sync();
      if(rank == 0U)
      {
        std::size_t total = 0;
        for(std::size_t index = 0; index < group_size; ++index)
        {
          const std::size_t value = counts[index];
          counts[index] = total;
          total += value;
        }
        counts[group_size] = total;
      }
      if(group_size > 1U)
        policy.group.sync();
      return cu_stl::make_pair(counts[rank], counts[group_size]);
    }

#if defined(__CUDACC__)
    template<unsigned int Size, class ParentT>
    __device__ cu_stl::pair<std::size_t, std::size_t>
    device_exclusive_prefix(
        const execution::device_scratch_scope<
            cooperative_groups::thread_block_tile<Size, ParentT>>& policy,
        std::size_t group_size, std::size_t local_count)
    {
      if(group_size <= 1U)
        return cu_stl::make_pair(std::size_t(0), local_count);
      const auto prefix = cooperative_groups::exclusive_scan(
          policy.group, local_count);
      const auto total = cooperative_groups::reduce(
          policy.group, local_count, cu_stl::plus<std::size_t>());
      return cu_stl::make_pair(
          static_cast<std::size_t>(prefix),
          static_cast<std::size_t>(total));
    }

    template<class Group>
    __device__ cu_stl::pair<std::size_t, std::size_t>
    device_exclusive_prefix(
        const execution::device_scratch_scope<
            cooperative_groups::coalesced_group>& policy,
        std::size_t group_size, std::size_t local_count)
    {
      if(group_size <= 1U)
        return cu_stl::make_pair(std::size_t(0), local_count);
      const auto prefix = cooperative_groups::exclusive_scan(
          policy.group, local_count);
      const auto total = cooperative_groups::reduce(
          policy.group, local_count, cu_stl::plus<std::size_t>());
      return cu_stl::make_pair(
          static_cast<std::size_t>(prefix),
          static_cast<std::size_t>(total));
    }
#endif

    template<class T>
    struct device_equal_to_value
    {
      T value;

      template<class U>
      __device__ bool operator()(const U& element) const
      {
        return element == value;
      }
    };

    template<class Policy, class Value, class Operation>
    __device__ Value device_reduce(const Policy& policy, Value value,
                                   Operation operation)
    {
      using policy_type = remove_cvref_t<Policy>;
      if constexpr(is_same<policy_type,
                           execution::device_single_thread>::value)
      {
        return value;
      }
      else if constexpr(is_scratch_policy<policy_type>::value)
      {
#if defined(__CUDACC__)
        if(policy.group.size() == 1U)
          return value;
        using group_type = typename policy_type::group_type;
        if constexpr(is_same<group_type,
                             cooperative_groups::grid_group>::value)
          return device_reduce_scratch(policy, value, operation);
        else if constexpr(is_thread_block_group<group_type>::value)
          return device_block_reduce(policy.group, value, operation);
        else
        {
          static_assert(
              device_group_supports_reduce<group_type>::value,
              "this cooperative group does not support reduction");
          return cooperative_groups::reduce(policy.group, value, operation);
        }
#else
        return value;
#endif
      }
      else
      {
#if defined(__CUDACC__)
        if(policy.group.size() == 1U)
          return value;
        using group_type = typename policy_type::group_type;
        if constexpr(is_thread_block_group<group_type>::value)
        {
          return device_block_reduce(policy.group, value, operation);
        }
        else
        {
          static_assert(
              device_group_supports_reduce<group_type>::value,
              "grid-scope reductions require a scratch-storage design and are "
              "not supported yet");
          return cooperative_groups::reduce(policy.group, value, operation);
        }
#else
        return value;
#endif
      }
    }

    template<class Iterator>
    __device__ std::size_t device_iterator_distance(
        Iterator first, Iterator last)
    {
      return static_cast<std::size_t>(cu_stl::distance(first, last));
    }

    template<class Iterator>
    __device__ std::size_t device_iterator_offset(
        Iterator first, Iterator current)
    {
      return static_cast<std::size_t>(cu_stl::distance(first, current));
    }

    template<class Iterator>
    __device__ Iterator device_iterator_advance(
        Iterator iterator, std::size_t count)
    {
      using difference_type =
          typename iterator_traits<Iterator>::difference_type;
      if constexpr(is_random_access_iterator<Iterator>::value)
        return iterator + static_cast<difference_type>(count);
      else
      {
        for(std::size_t index = 0; index < count; ++index)
          ++iterator;
        return iterator;
      }
    }

    template<class Iterator>
    __device__ Iterator device_iterator_retreat(
        Iterator iterator, std::size_t count)
    {
      static_assert(is_bidirectional_iterator<Iterator>::value,
                    "device retreat requires bidirectional iterators");
      using difference_type =
          typename iterator_traits<Iterator>::difference_type;
      if constexpr(is_random_access_iterator<Iterator>::value)
        return iterator - static_cast<difference_type>(count);
      else
      {
        for(std::size_t index = 0; index < count; ++index)
          --iterator;
        return iterator;
      }
    }

    template<class Policy, class Iterator>
    __device__ cu_stl::pair<Iterator, Iterator> device_partition_range(
        const Policy& policy, Iterator first, Iterator last)
    {
      static_assert(
          is_forward_iterator<Iterator>::value,
          "device algorithms require forward or stronger iterators");
      const std::size_t count = device_iterator_distance(first, last);
      const std::size_t group_size = device_policy_size(policy);
      if(group_size == 0)
        return cu_stl::make_pair(first, first);
      const std::size_t chunk =
          (count + group_size - 1) / group_size;
      const std::size_t rank = device_policy_rank(policy);
      std::size_t begin = rank * chunk;
      if(begin > count)
        begin = count;
      std::size_t end = begin + chunk;
      if(end > count)
        end = count;
      Iterator slice_begin = device_iterator_advance(first, begin);
      Iterator slice_end =
          device_iterator_advance(slice_begin, end - begin);
      return cu_stl::make_pair(slice_begin, slice_end);
    }

    template<class T, class Group>
    __device__ T* device_scratch_values(
        const execution::device_scratch_scope<Group>& policy,
        std::size_t count,
        const char* message =
            "cu_stl: scratch buffer is too small or misaligned")
    {
      if(policy.scratch == nullptr ||
         policy.scratch_size < count * sizeof(T) ||
         reinterpret_cast<std::uintptr_t>(policy.scratch) % alignof(T) != 0)
        fail_insufficient_scratch(message);
      return static_cast<T*>(policy.scratch);
    }

    template<class SourceIt, class DestIt, class Compare>
    __device__ void device_merge_pass(
        std::size_t group_size, std::size_t rank, SourceIt source,
        DestIt destination, std::size_t count, std::size_t run,
        Compare compare)
    {
      using source_difference =
          typename iterator_traits<SourceIt>::difference_type;
      using destination_difference =
          typename iterator_traits<DestIt>::difference_type;
      const std::size_t stride = run * 2;
      const std::size_t task_count = (count + stride - 1) / stride;
      for(std::size_t task = rank; task < task_count; task += group_size)
      {
        const std::size_t start = task * stride;
        const std::size_t middle = start + run < count ? start + run : count;
        const std::size_t end = start + stride < count ? start + stride : count;
        std::size_t left = start;
        std::size_t right = middle;
        std::size_t output = start;
        while(left < middle && right < end)
        {
          if(compare(
                 source[static_cast<source_difference>(right)],
                 source[static_cast<source_difference>(left)]))
          {
            destination[static_cast<destination_difference>(output)] =
                source[static_cast<source_difference>(right)];
            ++right;
          }
          else
          {
            destination[static_cast<destination_difference>(output)] =
                source[static_cast<source_difference>(left)];
            ++left;
          }
          ++output;
        }
        while(left < middle)
        {
          destination[static_cast<destination_difference>(output)] =
              source[static_cast<source_difference>(left)];
          ++left;
          ++output;
        }
        while(right < end)
        {
          destination[static_cast<destination_difference>(output)] =
              source[static_cast<source_difference>(right)];
          ++right;
          ++output;
        }
      }
    }

    template<class Policy, class RandomIt, class Compare>
    __device__ void device_sort_impl(const Policy& policy, RandomIt first,
                                     RandomIt last, Compare compare)
    {
      using policy_type = remove_cvref_t<Policy>;
      using value_type = typename iterator_traits<RandomIt>::value_type;
      const std::size_t count = static_cast<std::size_t>(last - first);
      if(count < 2U)
        return;

      if constexpr(is_same<policy_type,
                           execution::device_single_thread>::value)
      {
        for(auto iterator = first + 1; iterator != last; ++iterator)
        {
          value_type value = *iterator;
          auto hole = iterator;
          while(hole != first && compare(value, *(hole - 1)))
          {
            *hole = *(hole - 1);
            --hole;
          }
          *hole = value;
        }
      }
      else
      {
        value_type* scratch = device_scratch_values<value_type>(
            policy, count,
            "cu_stl: sort scratch buffer is too small or misaligned");
        const std::size_t group_size = device_policy_size(policy);
        const std::size_t rank =
            static_cast<std::size_t>(policy.group.thread_rank());
        bool source_is_scratch = false;
        for(std::size_t run = 1; run < count; run *= 2)
        {
          if(source_is_scratch)
            device_merge_pass(group_size, rank, scratch, first, count, run,
                              compare);
          else
            device_merge_pass(group_size, rank, first, scratch, count, run,
                              compare);
          policy.group.sync();
          source_is_scratch = !source_is_scratch;
        }
        if(source_is_scratch)
        {
          auto copy_range =
              device_partition_range(policy, scratch, scratch + count);
          auto destination = first + (copy_range.first - scratch);
          for(auto iterator = copy_range.first;
              iterator != copy_range.second; ++iterator, ++destination)
            *destination = *iterator;
          policy.group.sync();
        }
      }
    }

    template<class Group, class T, class Operation>
    __device__ T device_grid_reduce_scratch(
        const execution::device_scratch_scope<Group>& policy, T value,
        Operation operation)
    {
      static_assert(is_trivially_copyable<T>::value,
                    "cu_stl grid reduction requires a trivially copyable "
                    "value type");
      if(policy.group.size() == 1U)
        return value;
      T* scratch = device_scratch_values<T>(
          policy, policy.group.size(),
          "cu_stl: grid reduction scratch buffer is too small or misaligned");
      const std::size_t rank =
          static_cast<std::size_t>(policy.group.thread_rank());
      scratch[rank] = value;
      policy.group.sync();
      if(rank == 0U)
      {
        T result = scratch[0];
        for(std::size_t index = 1; index < policy.group.size(); ++index)
          result = operation(result, scratch[index]);
        scratch[0] = result;
      }
      policy.group.sync();
      return scratch[0];
    }

    template<class Policy, class T, class Operation>
    __device__ T device_reduce_generic(const Policy& policy, T value,
                                       Operation operation)
    {
      using policy_type = remove_cvref_t<Policy>;
      if constexpr(is_same<policy_type,
                           execution::device_single_thread>::value)
      {
        return value;
      }
      else
      {
        if(policy.group.size() == 1U)
          return value;
        using group_type = typename policy_type::group_type;
#if defined(__CUDACC__)
        if constexpr(is_same<group_type,
                             cooperative_groups::grid_group>::value)
        {
          if constexpr(is_scratch_policy<policy_type>::value)
            return device_grid_reduce_scratch(policy, value, operation);
          else
          {
            static_assert(
                device_group_supports_reduce<group_type>::value,
                "grid-scope reductions require a device_scratch policy");
            return value;
          }
        }
        else if constexpr(is_thread_block_group<group_type>::value)
          return device_block_reduce(policy.group, value, operation);
        else
        {
          static_assert(
              device_group_supports_reduce<group_type>::value,
              "this cooperative group does not support reduction");
          return cooperative_groups::reduce(policy.group, value, operation);
        }
#else
        return value;
#endif
      }
    }

    template<class Iterator>
    __device__ decltype(auto) device_iterator_at(
        Iterator iterator, std::size_t index)
    {
      return *device_iterator_advance(iterator, index);
    }

    template<class Iterator, class Compare>
    __device__ std::size_t device_choose_min(
        Iterator first, Compare compare, std::size_t lhs, std::size_t rhs,
        std::size_t missing)
    {
      if(lhs == missing)
        return rhs;
      if(rhs == missing)
        return lhs;
      if(compare(device_iterator_at(first, rhs),
                 device_iterator_at(first, lhs)))
        return rhs;
      if(compare(device_iterator_at(first, lhs),
                 device_iterator_at(first, rhs)))
        return lhs;
      return lhs < rhs ? lhs : rhs;
    }

    template<class Iterator, class Compare>
    __device__ std::size_t device_choose_max(
        Iterator first, Compare compare, std::size_t lhs, std::size_t rhs,
        std::size_t missing)
    {
      if(lhs == missing)
        return rhs;
      if(rhs == missing)
        return lhs;
      if(compare(device_iterator_at(first, lhs),
                 device_iterator_at(first, rhs)))
        return rhs;
      if(compare(device_iterator_at(first, rhs),
                 device_iterator_at(first, lhs)))
        return lhs;
      return lhs < rhs ? lhs : rhs;
    }

    template<class Iterator, class Compare>
    struct device_min_index_op
    {
      Iterator first;
      Compare compare;
      std::size_t missing;

      __device__ std::size_t operator()(std::size_t lhs,
                                        std::size_t rhs) const
      {
        return device_choose_min(first, compare, lhs, rhs, missing);
      }
    };

    template<class Iterator, class Compare>
    struct device_max_index_op
    {
      Iterator first;
      Compare compare;
      std::size_t missing;

      __device__ std::size_t operator()(std::size_t lhs,
                                        std::size_t rhs) const
      {
        return device_choose_max(first, compare, lhs, rhs, missing);
      }
    };

    struct device_minmax_index
    {
      std::size_t minimum;
      std::size_t maximum;
    };

    template<class Iterator, class Compare>
    struct device_minmax_index_op
    {
      Iterator first;
      Compare compare;
      std::size_t missing;

      __device__ device_minmax_index operator()(
          device_minmax_index lhs, device_minmax_index rhs) const
      {
        return device_minmax_index{
            device_choose_min(first, compare, lhs.minimum, rhs.minimum,
                              missing),
            device_choose_max(first, compare, lhs.maximum, rhs.maximum,
                              missing)};
      }
    };

    template<class T>
    struct device_optional_value
    {
      bool has_value;
      T value;
    };

    template<class T, class Operation>
    struct device_optional_combine
    {
      Operation operation;

      __device__ device_optional_value<T> operator()(
          device_optional_value<T> lhs,
          device_optional_value<T> rhs) const
      {
        if(!lhs.has_value)
          return rhs;
        if(!rhs.has_value)
          return lhs;
        return device_optional_value<T>{true,
                                        operation(lhs.value, rhs.value)};
      }
    };

    struct device_multiply_product
    {
      template<class T, class U>
      __device__ auto operator()(const T& lhs, const U& rhs) const
          -> decltype(lhs * rhs)
      {
        return lhs * rhs;
      }
    };

    template<class Policy, class ForwardIt, class T, class Operation>
    __device__ T device_reduce_values(
        const Policy& policy, ForwardIt first, ForwardIt last, T initial,
        Operation operation)
    {
      static_assert(is_forward_iterator<ForwardIt>::value,
                    "device reduce requires forward iterators");
      device_policy_sync(policy);
      auto range = device_partition_range(policy, first, last);
      device_optional_value<T> local{false, initial};
      if(device_policy_rank(policy) == 0U)
        local = device_optional_value<T>{true, initial};
      for(auto iterator = range.first; iterator != range.second; ++iterator)
      {
        T item = *iterator;
        if(!local.has_value)
        {
          local.has_value = true;
          local.value = item;
        }
        else
          local.value = operation(local.value, item);
      }
      const auto result = device_reduce_generic(
          policy, local, device_optional_combine<T, Operation>{operation});
      device_policy_sync(policy);
      return result.has_value ? result.value : initial;
    }

    template<class Policy, class RandomIt1, class RandomIt2, class T,
             class Product, class Combine>
    __device__ T device_inner_product(
        const Policy& policy, RandomIt1 first1, RandomIt1 last1,
        RandomIt2 first2, T initial, Product product, Combine combine)
    {
      static_assert(
          is_forward_iterator<RandomIt1>::value &&
              is_forward_iterator<RandomIt2>::value,
          "device inner_product requires forward iterators");
      device_policy_sync(policy);
      auto range = device_partition_range(policy, first1, last1);
      const std::size_t offset = device_iterator_offset(first1, range.first);
      auto second_iterator = device_iterator_advance(first2, offset);
      const std::size_t rank = device_policy_rank(policy);
      device_optional_value<T> local{false, initial};
      if(rank == 0U)
        local = device_optional_value<T>{true, initial};
      for(auto iterator = range.first; iterator != range.second;
          ++iterator, ++second_iterator)
      {
        T item = product(*iterator, *second_iterator);
        if(!local.has_value)
        {
          local.has_value = true;
          local.value = item;
        }
        else
          local.value = combine(local.value, item);
      }
      const auto result = device_reduce_generic(
          policy, local, device_optional_combine<T, Combine>{combine});
      device_policy_sync(policy);
      return result.has_value ? result.value : initial;
    }
    template<class Policy, class ForwardIt, class T, class UnaryOperation,
             class BinaryOperation>
    __device__ T device_transform_reduce_values(
        const Policy& policy, ForwardIt first, ForwardIt last, T initial,
        UnaryOperation transform, BinaryOperation operation)
    {
      static_assert(is_forward_iterator<ForwardIt>::value,
                    "device transform_reduce requires forward iterators");
      device_policy_sync(policy);
      auto range = device_partition_range(policy, first, last);
      device_optional_value<T> local{false, initial};
      if(device_policy_rank(policy) == 0U)
        local = device_optional_value<T>{true, initial};
      for(auto iterator = range.first; iterator != range.second; ++iterator)
      {
        T item = transform(*iterator);
        if(!local.has_value)
        {
          local.has_value = true;
          local.value = item;
        }
        else
          local.value = operation(local.value, item);
      }
      const auto result = device_reduce_generic(
          policy, local, device_optional_combine<T, BinaryOperation>{operation});
      device_policy_sync(policy);
      return result.has_value ? result.value : initial;
    }

    template<class Policy, class ForwardIt1, class ForwardIt2, class T,
             class BinaryOperation, class BinaryTransform>
    __device__ T device_transform_reduce_binary(
        const Policy& policy, ForwardIt1 first1, ForwardIt1 last1,
        ForwardIt2 first2, T initial, BinaryTransform transform,
        BinaryOperation operation)
    {
      static_assert(
          is_forward_iterator<ForwardIt1>::value &&
              is_forward_iterator<ForwardIt2>::value,
          "device transform_reduce requires forward iterators");
      device_policy_sync(policy);
      auto range = device_partition_range(policy, first1, last1);
      const std::size_t offset = device_iterator_offset(first1, range.first);
      auto second_iterator = device_iterator_advance(first2, offset);
      device_optional_value<T> local{false, initial};
      if(device_policy_rank(policy) == 0U)
        local = device_optional_value<T>{true, initial};
      for(auto iterator = range.first; iterator != range.second;
          ++iterator, ++second_iterator)
      {
        T item = transform(*iterator, *second_iterator);
        if(!local.has_value)
        {
          local.has_value = true;
          local.value = item;
        }
        else
          local.value = operation(local.value, item);
      }
      const auto result = device_reduce_generic(
          policy, local, device_optional_combine<T, BinaryOperation>{operation});
      device_policy_sync(policy);
      return result.has_value ? result.value : initial;
    }

#if defined(__CUDACC__)
    template<class T>
    struct device_block_scan_result
    {
      device_optional_value<T> exclusive;
      device_optional_value<T> total;
    };

    template<class T, class Operation>
    __device__ device_block_scan_result<T> device_block_exclusive_scan(
        cooperative_groups::thread_block block,
        device_optional_value<T> value, Operation operation)
    {
      static_assert(
          is_trivially_copyable<device_optional_value<T>>::value,
          "cu_stl scan requires a trivially copyable value type");
      static_assert(
          is_default_constructible<T>::value,
          "cu_stl scan requires a default-constructible value type for "
          "group scopes");
      device_optional_combine<T, Operation> combine{operation};
      if(block.size() <= 32U)
      {
        auto group = cooperative_groups::coalesced_threads();
        const auto exclusive =
            cooperative_groups::exclusive_scan(group, value, combine);
        const auto total =
            cooperative_groups::reduce(group, value, combine);
        return device_block_scan_result<T>{exclusive, total};
      }
      __shared__ device_optional_value<T> warp_aux[33];
      auto warp = cooperative_groups::coalesced_threads();
      const unsigned int warp_index = block.thread_rank() / 32U;
      const unsigned int warp_count = (block.size() + 31U) / 32U;
      const auto warp_prefix =
          cooperative_groups::exclusive_scan(warp, value, combine);
      const auto warp_total =
          cooperative_groups::reduce(warp, value, combine);
      if(warp.thread_rank() == 0U)
        warp_aux[warp_index] = warp_total;
      block.sync();
      if(block.thread_rank() < 32U)
      {
        auto first_warp = cooperative_groups::coalesced_threads();
        device_optional_value<T> loaded{false, T{}};
        if(first_warp.thread_rank() < warp_count)
          loaded = warp_aux[first_warp.thread_rank()];
        const auto warp_offsets =
            cooperative_groups::exclusive_scan(first_warp, loaded, combine);
        const auto total =
            cooperative_groups::reduce(first_warp, loaded, combine);
        warp_aux[first_warp.thread_rank()] = warp_offsets;
        if(first_warp.thread_rank() == 0U)
          warp_aux[32] = total;
      }
      block.sync();
      return device_block_scan_result<T>{
          combine(warp_aux[warp_index], warp_prefix), warp_aux[32]};
    }

    template<class T, class Group, class Operation>
    __device__ device_optional_value<T> device_grid_exclusive_scan(
        const execution::device_scratch_scope<Group>& policy,
        device_optional_value<T> value, Operation operation)
    {
      static_assert(is_same<Group, cooperative_groups::grid_group>::value,
                    "the scratch policy is intended for grid-scope groups");
      static_assert(
          is_trivially_copyable<device_optional_value<T>>::value,
          "cu_stl scan requires a trivially copyable value type");
      static_assert(
          is_default_constructible<T>::value,
          "cu_stl scan requires a default-constructible value type for "
          "group scopes");
      auto grid = policy.group;
      auto block = cooperative_groups::this_thread_block();
      const auto block_scan =
          device_block_exclusive_scan(block, value, operation);
      const std::size_t block_count =
          static_cast<std::size_t>(gridDim.x) *
          static_cast<std::size_t>(gridDim.y) *
          static_cast<std::size_t>(gridDim.z);
      const std::size_t block_index =
          static_cast<std::size_t>(blockIdx.x) +
          static_cast<std::size_t>(gridDim.x) *
              (static_cast<std::size_t>(blockIdx.y) +
               static_cast<std::size_t>(gridDim.y) *
                   static_cast<std::size_t>(blockIdx.z));
      device_optional_value<T>* prefixes =
          device_scratch_values<device_optional_value<T>>(
              policy, block_count,
              "cu_stl: scan scratch buffer is too small or misaligned");
      if(block.thread_rank() == 0U)
        prefixes[block_index] = block_scan.total;
      grid.sync();
      if(grid.thread_rank() == 0U)
      {
        device_optional_value<T> running{false, T{}};
        device_optional_combine<T, Operation> combine{operation};
        for(std::size_t index = 0; index < block_count; ++index)
        {
          const auto current = prefixes[index];
          prefixes[index] = running;
          running = combine(running, current);
        }
      }
      grid.sync();
      device_optional_combine<T, Operation> combine{operation};
      return combine(prefixes[block_index], block_scan.exclusive);
    }
#endif

    template<class Policy, class T, class Operation>
    __device__ device_optional_value<T> device_group_exclusive_scan(
        const Policy& policy, device_optional_value<T> value,
        Operation operation)
    {
#if defined(__CUDACC__)
      using policy_type = remove_cvref_t<Policy>;
      using group_type = typename policy_type::group_type;
      if constexpr(is_same<group_type,
                           cooperative_groups::grid_group>::value)
      {
        if constexpr(is_scratch_policy<policy_type>::value)
          return device_grid_exclusive_scan(policy, value, operation);
        else
        {
          static_assert(
              is_scratch_policy<policy_type>::value,
              "grid-scope scans require a device_scratch policy");
          return value;
        }
      }
      else if constexpr(is_thread_block_group<group_type>::value)
      {
        const auto block_scan =
            device_block_exclusive_scan(policy.group, value, operation);
        return block_scan.exclusive;
      }
      else
        return cooperative_groups::exclusive_scan(
            policy.group, value, device_optional_combine<T, Operation>{
                                     operation});
#else
      (void)policy;
      (void)operation;
      return value;
#endif
    }

    template<class T, class ForwardIt, class Operation>
    __device__ device_optional_value<T> device_scan_local_total(
        ForwardIt first, ForwardIt last, Operation operation)
    {
      device_optional_value<T> local{false, T{}};
      for(; first != last; ++first)
      {
        T item = *first;
        if(!local.has_value)
        {
          local.has_value = true;
          local.value = item;
        }
        else
          local.value = operation(local.value, item);
      }
      return local;
    }

    template<class T, class ForwardIt, class Operation, class Transform>
    __device__ device_optional_value<T> device_transform_scan_local_total(
        ForwardIt first, ForwardIt last, Operation operation, Transform transform)
    {
      device_optional_value<T> local{false, T{}};
      for(; first != last; ++first)
      {
        T item = transform(*first);
        if(!local.has_value)
        {
          local.has_value = true;
          local.value = item;
        }
        else
          local.value = operation(local.value, item);
      }
      return local;
    }

    template<class Policy, class ForwardIt, class OutputIt, class Operation>
    __device__ OutputIt device_inclusive_scan_no_init(
        const Policy& policy, ForwardIt first, ForwardIt last,
        OutputIt result, Operation operation)
    {
      using policy_type = remove_cvref_t<Policy>;
      using value_type = typename iterator_traits<ForwardIt>::value_type;
      static_assert(is_forward_iterator<ForwardIt>::value,
                    "device inclusive_scan requires forward iterators");
      static_assert(
          is_forward_iterator<OutputIt>::value,
          "device inclusive_scan requires a forward output iterator");
      if constexpr(is_same<policy_type,
                           execution::device_single_thread>::value)
      {
        if(first == last)
          return result;
        value_type running = *first;
        *result = running;
        ++result;
        for(++first; first != last; ++first)
        {
          running = operation(running, *first);
          *result = running;
          ++result;
        }
        return result;
      }
      else
      {
        static_assert(
            is_trivially_copyable<device_optional_value<value_type>>::value,
            "cu_stl scan requires a trivially copyable value type");
        static_assert(
            is_default_constructible<value_type>::value,
            "cu_stl scan requires a default-constructible value type for "
            "group scopes");
        device_policy_sync(policy);
        auto range = device_partition_range(policy, first, last);
        const auto local =
            device_scan_local_total<value_type>(range.first, range.second,
                                                operation);
        const auto prefix =
            device_group_exclusive_scan(policy, local, operation);
        device_optional_value<value_type> running = prefix;
        auto output = device_iterator_advance(
            result, device_iterator_offset(first, range.first));
        for(auto iterator = range.first; iterator != range.second;
            ++iterator)
        {
          if(running.has_value)
            running.value = operation(running.value, *iterator);
          else
          {
            running.has_value = true;
            running.value = *iterator;
          }
          *output = running.value;
          ++output;
        }
        device_policy_sync(policy);
        return device_iterator_advance(
            result, device_iterator_distance(first, last));
      }
    }

    template<bool Exclusive, class Policy, class ForwardIt, class OutputIt,
             class T, class Operation>
    __device__ OutputIt device_scan_with_init(
        const Policy& policy, ForwardIt first, ForwardIt last,
        OutputIt result, T initial, Operation operation)
    {
      using policy_type = remove_cvref_t<Policy>;
      static_assert(is_forward_iterator<ForwardIt>::value,
                    "device scan requires forward iterators");
      static_assert(
          is_forward_iterator<OutputIt>::value,
          "device scan requires a forward output iterator");
      if constexpr(is_same<policy_type,
                           execution::device_single_thread>::value)
      {
        T running = initial;
        for(; first != last; ++first)
        {
          if constexpr(Exclusive)
          {
            *result = running;
            ++result;
            running = operation(running, *first);
          }
          else
          {
            running = operation(running, *first);
            *result = running;
            ++result;
          }
        }
        return result;
      }
      else
      {
        static_assert(
            is_trivially_copyable<device_optional_value<T>>::value,
            "cu_stl scan requires a trivially copyable value type");
        static_assert(
            is_default_constructible<T>::value,
            "cu_stl scan requires a default-constructible value type for "
            "group scopes");
        device_policy_sync(policy);
        auto range = device_partition_range(policy, first, last);
        const auto local =
            device_scan_local_total<T>(range.first, range.second, operation);
        const auto prefix =
            device_group_exclusive_scan(policy, local, operation);
        T running = initial;
        if(prefix.has_value)
          running = operation(initial, prefix.value);
        auto output = device_iterator_advance(
            result, device_iterator_offset(first, range.first));
        for(auto iterator = range.first; iterator != range.second;
            ++iterator)
        {
          if constexpr(Exclusive)
          {
            *output = running;
            ++output;
            running = operation(running, *iterator);
          }
          else
          {
            running = operation(running, *iterator);
            *output = running;
            ++output;
          }
        }
        device_policy_sync(policy);
        return device_iterator_advance(
            result, device_iterator_distance(first, last));
      }
    }

    template<class Policy, class ForwardIt, class OutputIt, class Operation,
             class Transform>
    __device__ OutputIt device_transform_inclusive_scan_no_init(
        const Policy& policy, ForwardIt first, ForwardIt last, OutputIt result,
        Operation operation, Transform transform)
    {
      using policy_type = remove_cvref_t<Policy>;
      using value_type = remove_cvref_t<decltype(transform(*first))>;
      static_assert(is_forward_iterator<ForwardIt>::value,
                    "device transform_inclusive_scan requires forward "
                    "iterators");
      static_assert(
          is_forward_iterator<OutputIt>::value,
          "device transform_inclusive_scan requires a forward output iterator");
      if constexpr(is_same<policy_type,
                           execution::device_single_thread>::value)
      {
        if(first == last)
          return result;
        value_type running = transform(*first);
        *result = running;
        ++result;
        for(++first; first != last; ++first)
        {
          running = operation(running, transform(*first));
          *result = running;
          ++result;
        }
        return result;
      }
      else
      {
        static_assert(
            is_trivially_copyable<device_optional_value<value_type>>::value,
            "cu_stl transform scan requires a trivially copyable value type");
        static_assert(
            is_default_constructible<value_type>::value,
            "cu_stl transform scan requires a default-constructible value "
            "type for group scopes");
        device_policy_sync(policy);
        auto range = device_partition_range(policy, first, last);
        const auto local = device_transform_scan_local_total<value_type>(
            range.first, range.second, operation, transform);
        const auto prefix =
            device_group_exclusive_scan(policy, local, operation);
        device_optional_value<value_type> running = prefix;
        auto output = device_iterator_advance(
            result, device_iterator_offset(first, range.first));
        for(auto iterator = range.first; iterator != range.second;
            ++iterator)
        {
          const value_type item = transform(*iterator);
          if(running.has_value)
            running.value = operation(running.value, item);
          else
          {
            running.has_value = true;
            running.value = item;
          }
          *output = running.value;
          ++output;
        }
        device_policy_sync(policy);
        return device_iterator_advance(
            result, device_iterator_distance(first, last));
      }
    }

    template<bool Exclusive, class Policy, class ForwardIt, class OutputIt,
             class T, class Operation, class Transform>
    __device__ OutputIt device_transform_scan_with_init(
        const Policy& policy, ForwardIt first, ForwardIt last, OutputIt result,
        T initial, Operation operation, Transform transform)
    {
      using policy_type = remove_cvref_t<Policy>;
      static_assert(is_forward_iterator<ForwardIt>::value,
                    "device transform scan requires forward iterators");
      static_assert(
          is_forward_iterator<OutputIt>::value,
          "device transform scan requires a forward output iterator");
      if constexpr(is_same<policy_type,
                           execution::device_single_thread>::value)
      {
        T running = initial;
        for(; first != last; ++first)
        {
          const T item = transform(*first);
          if constexpr(Exclusive)
          {
            *result = running;
            ++result;
            running = operation(running, item);
          }
          else
          {
            running = operation(running, item);
            *result = running;
            ++result;
          }
        }
        return result;
      }
      else
      {
        static_assert(
            is_trivially_copyable<device_optional_value<T>>::value,
            "cu_stl transform scan requires a trivially copyable value type");
        static_assert(
            is_default_constructible<T>::value,
            "cu_stl transform scan requires a default-constructible value "
            "type for group scopes");
        device_policy_sync(policy);
        auto range = device_partition_range(policy, first, last);
        const auto local = device_transform_scan_local_total<T>(
            range.first, range.second, operation, transform);
        const auto prefix =
            device_group_exclusive_scan(policy, local, operation);
        T running = initial;
        if(prefix.has_value)
          running = operation(initial, prefix.value);
        auto output = device_iterator_advance(
            result, device_iterator_offset(first, range.first));
        for(auto iterator = range.first; iterator != range.second;
            ++iterator)
        {
          const T item = transform(*iterator);
          if constexpr(Exclusive)
          {
            *output = running;
            ++output;
            running = operation(running, item);
          }
          else
          {
            running = operation(running, item);
            *output = running;
            ++output;
          }
        }
        device_policy_sync(policy);
        return device_iterator_advance(
            result, device_iterator_distance(first, last));
      }
    }

  } // namespace detail

} // namespace cu_stl
