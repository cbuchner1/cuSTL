// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_stl/algorithm>
#include <cu_stl/cooperative>
#include <cu_stl/execution>
#include <cu_stl/forward_list>
#include <cu_stl/list>
#include <cu_stl/numeric>

#include <cooperative_groups.h>

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstddef>
#include <vector>

namespace cg = cooperative_groups;

namespace
{
  struct increment
  {
    __device__ void operator()(int& value) const
    {
      ++value;
    }
  };

  struct counting_increment
  {
    int calls = 0;

    __device__ void operator()(int& value)
    {
      ++value;
      ++calls;
    }
  };

  struct times_two
  {
    __device__ int operator()(int value) const
    {
      return value * 2;
    }
  };

  struct add
  {
    __device__ int operator()(int lhs, int rhs) const
    {
      return lhs + rhs;
    }
  };

  struct multiply_op
  {
    __device__ int operator()(int lhs, int rhs) const
    {
      return lhs * rhs;
    }
  };

  struct subtract_op
  {
    __device__ int operator()(int lhs, int rhs) const
    {
      return lhs - rhs;
    }
  };

  struct constant_generator
  {
    __device__ int operator()() const
    {
      return 7;
    }
  };

  struct is_even
  {
    __device__ bool operator()(int value) const
    {
      return (value % 2) == 0;
    }
  };

  struct is_one
  {
    __device__ bool operator()(int value) const
    {
      return value == 1;
    }
  };

  struct is_positive
  {
    __device__ bool operator()(int value) const
    {
      return value > 0;
    }
  };

  struct is_negative
  {
    __device__ bool operator()(int value) const
    {
      return value < 0;
    }
  };

  struct less_than_six
  {
    __device__ bool operator()(int value) const
    {
      return value < 6;
    }
  };

  struct add_to_total
  {
    int* total;

    __device__ void operator()(int value) const
    {
      *total += value;
    }
  };

  struct device_rng
  {
    using result_type = unsigned int;

    unsigned int state = 12345U;

    __device__ result_type operator()()
    {
      state = state * 1664525U + 1013904223U;
      return state;
    }

    __device__ static constexpr result_type min()
    {
      return 0U;
    }

    __device__ static constexpr result_type max()
    {
      return 0xffffffffU;
    }
  };

  struct stable_item
  {
    int key;
    int original;
  };

  struct stable_item_less
  {
    __device__ bool operator()(const stable_item& lhs,
                               const stable_item& rhs) const
    {
      return lhs.key < rhs.key;
    }
  };

  struct forward_int_iterator
  {
    using iterator_category = cu_stl::forward_iterator_tag;
    using value_type = int;
    using difference_type = std::ptrdiff_t;
    using pointer = int*;
    using reference = int&;

    int* current = nullptr;

    __host__ __device__ forward_int_iterator() = default;
    __host__ __device__ explicit forward_int_iterator(int* pointer) noexcept
        : current(pointer)
    {
    }

    __host__ __device__ reference operator*() const { return *current; }
    __host__ __device__ pointer operator->() const { return current; }

    __host__ __device__ forward_int_iterator& operator++()
    {
      ++current;
      return *this;
    }

    __host__ __device__ forward_int_iterator operator++(int)
    {
      forward_int_iterator copy = *this;
      ++current;
      return copy;
    }

    __host__ __device__ bool operator==(
        const forward_int_iterator& other) const
    {
      return current == other.current;
    }

    __host__ __device__ bool operator!=(
        const forward_int_iterator& other) const
    {
      return current != other.current;
    }
  };

  struct bidirectional_int_iterator
  {
    using iterator_category = cu_stl::bidirectional_iterator_tag;
    using value_type = int;
    using difference_type = std::ptrdiff_t;
    using pointer = int*;
    using reference = int&;

    int* current = nullptr;

    __host__ __device__ bidirectional_int_iterator() = default;
    __host__ __device__ explicit bidirectional_int_iterator(int* pointer) noexcept
        : current(pointer)
    {
    }

    __host__ __device__ reference operator*() const { return *current; }
    __host__ __device__ pointer operator->() const { return current; }

    __host__ __device__ bidirectional_int_iterator& operator++()
    {
      ++current;
      return *this;
    }

    __host__ __device__ bidirectional_int_iterator operator++(int)
    {
      bidirectional_int_iterator copy = *this;
      ++current;
      return copy;
    }

    __host__ __device__ bidirectional_int_iterator& operator--()
    {
      --current;
      return *this;
    }

    __host__ __device__ bidirectional_int_iterator operator--(int)
    {
      bidirectional_int_iterator copy = *this;
      --current;
      return copy;
    }

    __host__ __device__ bool operator==(
        const bidirectional_int_iterator& other) const
    {
      return current == other.current;
    }

    __host__ __device__ bool operator!=(
        const bidirectional_int_iterator& other) const
    {
      return current != other.current;
    }
  };

  __global__ void single_thread_kernel(int* input, int* second, int* output,
                                       int count)
  {
    cu_stl::execution::device_single_thread policy{};
    cu_stl::fill(policy, output, output + count, 0);
    cu_stl::for_each(policy, input, input + count, increment{});
    cu_stl::transform(policy, input, input + count, output, times_two{});
    cu_stl::copy_n(policy, input, 2, output + count - 2);
    cu_stl::fill_n(policy, input + 1, 2, 99);
    cu_stl::generate_n(policy, input + 2, 2, constant_generator{});
    cu_stl::generate(policy, input + 4, input + 5, constant_generator{});
    cu_stl::copy(policy, input, input + 2, second);
    cu_stl::transform(policy, input, input + 2, second, output, add{});
  }

  __global__ void block_kernel(int* input, int* output, int count)
  {
    auto block = cg::this_thread_block();
    auto policy = cu_stl::execution::device(block);
    cu_stl::for_each(policy, input, input + count, increment{});
    cu_stl::fill(policy, output, output + count, 0);
    cu_stl::transform(policy, input, input + count, output, times_two{});
  }

  __global__ void dynamic_shared_kernel(int* output)
  {
    extern __shared__ int shared_values[];
    if(threadIdx.x == 0)
      shared_values[0] = 1234;
    __syncthreads();
    if(threadIdx.x == 0)
      output[0] = shared_values[0];
  }

  __global__ void tile_kernel(int* input, int count)
  {
    auto block = cg::this_thread_block();
    auto tile = cg::tiled_partition<32>(block);
    if(block.thread_rank() < 32)
    {
      auto policy = cu_stl::execution::device(tile);
      cu_stl::for_each(policy, input, input + count, increment{});
    }
  }

  __global__ void grid_kernel(int* input, int count)
  {
    auto grid = cg::this_grid();
    auto policy = cu_stl::execution::device(grid);
    cu_stl::for_each(policy, input, input + count, increment{});
  }

  __global__ void coalesced_kernel(int* input, int count)
  {
    auto group = cg::coalesced_threads();
    auto policy = cu_stl::execution::device(group);
    cu_stl::for_each(policy, input, input + count, increment{});
  }

  __global__ void block_reduction_kernel(int* input, int count, int* results)
  {
    auto block = cg::this_thread_block();
    auto policy = cu_stl::execution::device(block);
    const int rank = static_cast<int>(block.thread_rank());
    int* row = results + rank * 8;
    row[0] = static_cast<int>(
        cu_stl::count(policy, input, input + count, 3));
    row[1] = static_cast<int>(
        cu_stl::count_if(policy, input, input + count, is_even{}));
    row[2] = cu_stl::all_of(policy, input, input + count, is_positive{}) ? 1 : 0;
    row[3] = cu_stl::any_of(policy, input, input + count, is_even{}) ? 1 : 0;
    row[4] = cu_stl::none_of(policy, input, input + count, is_negative{}) ? 1 : 0;
    row[5] = static_cast<int>(
        cu_stl::find(policy, input, input + count, 3) - input);
    row[6] = static_cast<int>(
        cu_stl::find_if(policy, input, input + count, is_even{}) - input);
    row[7] = static_cast<int>(
        cu_stl::find_if_not(policy, input, input + count, is_even{}) - input);
  }

  __global__ void single_thread_reduction_kernel(int* input, int count,
                                                 int* results)
  {
    cu_stl::execution::device_single_thread policy{};
    results[0] = static_cast<int>(
        cu_stl::count(policy, input, input + count, 3));
    results[1] = static_cast<int>(
        cu_stl::count_if(policy, input, input + count, is_even{}));
    results[2] = cu_stl::all_of(policy, input, input + count, is_positive{}) ? 1 : 0;
    results[3] = cu_stl::any_of(policy, input, input + count, is_even{}) ? 1 : 0;
    results[4] = cu_stl::none_of(policy, input, input + count, is_negative{}) ? 1 : 0;
    results[5] = static_cast<int>(
        cu_stl::find(policy, input, input + count, 3) - input);
    results[6] = static_cast<int>(
        cu_stl::find_if(policy, input, input + count, is_even{}) - input);
  }

  __global__ void grid_reduction_kernel(int* input, int count,
                                        unsigned long long* scratch,
                                        int* results)
  {
    auto grid = cg::this_grid();
    auto policy = cu_stl::execution::device_scratch(
            grid, scratch, sizeof(unsigned long long));
    const int rank = static_cast<int>(grid.thread_rank());
    int* row = results + rank * 8;
    row[0] = static_cast<int>(
        cu_stl::count(policy, input, input + count, 3));
    row[1] = static_cast<int>(
        cu_stl::count_if(policy, input, input + count, is_even{}));
    row[2] = cu_stl::all_of(policy, input, input + count, is_positive{}) ? 1 : 0;
    row[3] = cu_stl::any_of(policy, input, input + count, is_even{}) ? 1 : 0;
    row[4] = cu_stl::none_of(policy, input, input + count, is_negative{}) ? 1 : 0;
    row[5] = static_cast<int>(
        cu_stl::find(policy, input, input + count, 3) - input);
    row[6] = static_cast<int>(
        cu_stl::find_if(policy, input, input + count, is_even{}) - input);
    row[7] = static_cast<int>(
        cu_stl::find_if_not(policy, input, input + count, is_even{}) - input);
  }

  __global__ void coalesced_reduction_kernel(int* input, int count,
                                             int* results)
  {
    auto group = cg::coalesced_threads();
    auto policy = cu_stl::execution::device(group);
    const int rank = static_cast<int>(group.thread_rank());
    int* row = results + rank * 3;
    row[0] = static_cast<int>(
        cu_stl::count(policy, input, input + count, 3));
    row[1] = cu_stl::any_of(policy, input, input + count, is_even{}) ? 1 : 0;
    row[2] = static_cast<int>(
        cu_stl::find_if(policy, input, input + count, is_even{}) - input);
  }

  template<unsigned Size>
  __global__ void tile_size_kernel(int* input, int* output, int count,
                                   int* result)
  {
    auto block = cg::this_thread_block();
    auto tile = cg::tiled_partition<Size>(block);
    if(block.thread_rank() < Size)
    {
      auto policy = cu_stl::execution::device(tile);
      cu_stl::fill(policy, output, output + count, 0);
      cu_stl::for_each(policy, input, input + count, increment{});
      const int local = static_cast<int>(
          cu_stl::count(policy, input, input + count, 2));
      if(block.thread_rank() == 0)
        result[0] = local;
    }
  }

  template<class Policy>
  __device__ void write_scan_results(const Policy& policy, int* input,
                                     int* output, int count)
  {
    cu_stl::inclusive_scan(policy, input, input + count, output);
    cu_stl::inclusive_scan(
        policy, input, input + count, output + count, add{}, 10);
    cu_stl::inclusive_scan(
        policy, input, input + count, output + 2 * count, multiply_op{});
    cu_stl::inclusive_scan(
        policy, input, input + count, output + 3 * count, multiply_op{}, 10);
    cu_stl::exclusive_scan(
        policy, input, input + count, output + 4 * count, 10);
    cu_stl::exclusive_scan(
        policy, input, input + count, output + 5 * count, 10, multiply_op{});
  }

  template<class Policy>
  __device__ void write_transform_numeric_results(const Policy& policy,
                                                  int* input, int count,
                                                  int* output)
  {
    output[0] = cu_stl::transform_reduce(
        policy, input, input + count, 10, add{}, times_two{});
    output[1] = cu_stl::transform_reduce(
        policy, input, input + count, input, 0, add{}, multiply_op{});
    output[2] = cu_stl::transform_reduce(
        policy, input, input + count, input, 0);
    cu_stl::transform_inclusive_scan(
        policy, input, input + count, output + 3, add{}, times_two{});
    cu_stl::transform_inclusive_scan(
        policy, input, input + count, output + 3 + count, add{}, times_two{},
        10);
    cu_stl::transform_exclusive_scan(
        policy, input, input + count, output + 3 + 2 * count, 10, add{},
        times_two{});
  }

  __global__ void transform_numeric_single_thread_kernel(
      int* input, int* output, int count)
  {
    cu_stl::execution::device_single_thread policy{};
    write_transform_numeric_results(policy, input, count, output);
  }

  __global__ void transform_numeric_block_kernel(int* input, int* output,
                                                 int count)
  {
    auto block = cg::this_thread_block();
    auto policy = cu_stl::execution::device(block);
    write_transform_numeric_results(policy, input, count, output);
  }

  __global__ void scan_single_thread_kernel(int* input, int* output,
                                            int count)
  {
    cu_stl::execution::device_single_thread policy{};
    write_scan_results(policy, input, output, count);
  }

  __global__ void scan_block_kernel(int* input, int* output, int count)
  {
    auto block = cg::this_thread_block();
    auto policy = cu_stl::execution::device(block);
    write_scan_results(policy, input, output, count);
  }

  template<unsigned Size>
  __global__ void scan_tile_kernel(int* input, int* output, int count)
  {
    auto block = cg::this_thread_block();
    auto tile = cg::tiled_partition<Size>(block);
    if(block.thread_rank() < Size)
    {
      auto policy = cu_stl::execution::device(tile);
      write_scan_results(policy, input, output, count);
    }
  }

  __global__ void scan_coalesced_kernel(int* input, int* output, int count)
  {
    auto group = cg::coalesced_threads();
    auto policy = cu_stl::execution::device(group);
    write_scan_results(policy, input, output, count);
  }

  __global__ void scan_grid_kernel(int* input, int* output, int count,
                                   unsigned long long* scratch)
  {
    auto grid = cg::this_grid();
    auto policy = cu_stl::execution::device_scratch(grid, scratch, 4096);
    write_scan_results(policy, input, output, count);
  }

  __global__ void partial_sum_device_kernel(int* input, int* output,
                                            int* inplace, int count)
  {
    cu_stl::execution::device_single_thread policy{};
    cu_stl::partial_sum(policy, input, input + count, output);
    cu_stl::partial_sum(
        policy, input, input + count, output + count, subtract_op{});
    for(int index = 0; index < count; ++index)
      inplace[index] = input[index];
    cu_stl::partial_sum(policy, inplace, inplace + count, inplace);
  }

  __global__ void serial_numeric_device_kernel(int* input, int* output,
                                                int* inplace, int count,
                                                int* results)
  {
    cu_stl::execution::device_single_thread policy{};
    results[0] = cu_stl::accumulate(policy, input, input + count, 0);
    results[1] = cu_stl::accumulate(
        policy, input, input + count, 1, multiply_op{});
    cu_stl::adjacent_difference(policy, input, input + count, output);
    cu_stl::adjacent_difference(
        policy, input, input + count, output + count, multiply_op{});
    for(int index = 0; index < count; ++index)
      inplace[index] = input[index];
    cu_stl::adjacent_difference(
        policy, inplace, inplace + count, inplace);
  }

  struct single_thread_maker
  {
    __device__ static bool participates()
    {
      return true;
    }

    __device__ static int rank()
    {
      return 0;
    }

    __device__ static cu_stl::execution::device_single_thread make(
        unsigned long long*)
    {
      return cu_stl::execution::device_single_thread{};
    }

    __device__ static cu_stl::execution::device_single_thread make_scratch(
        void*, std::size_t)
    {
      return cu_stl::execution::device_single_thread{};
    }
  };

  struct block_maker
  {
    __device__ static bool participates()
    {
      return true;
    }

    __device__ static int rank()
    {
      return static_cast<int>(cg::this_thread_block().thread_rank());
    }

    __device__ static auto make(unsigned long long*)
    {
      auto block = cg::this_thread_block();
      return cu_stl::execution::device(block);
    }

    __device__ static auto make_scratch(void* scratch, std::size_t bytes)
    {
      auto block = cg::this_thread_block();
      return cu_stl::execution::device_scratch(block, scratch, bytes);
    }
  };

  template<unsigned int Size>
  struct tile_maker
  {
    __device__ static bool participates()
    {
      return cg::this_thread_block().thread_rank() < Size;
    }

    __device__ static int rank()
    {
      auto block = cg::this_thread_block();
      auto tile = cg::tiled_partition<Size>(block);
      return static_cast<int>(tile.thread_rank());
    }

    __device__ static auto make(unsigned long long*)
    {
      auto block = cg::this_thread_block();
      auto tile = cg::tiled_partition<Size>(block);
      return cu_stl::execution::device(tile);
    }

    __device__ static auto make_scratch(void* scratch, std::size_t bytes)
    {
      auto block = cg::this_thread_block();
      auto tile = cg::tiled_partition<Size>(block);
      return cu_stl::execution::device_scratch(tile, scratch, bytes);
    }
  };

  struct coalesced_maker
  {
    __device__ static bool participates()
    {
      return true;
    }

    __device__ static int rank()
    {
      return static_cast<int>(cg::coalesced_threads().thread_rank());
    }

    __device__ static auto make(unsigned long long*)
    {
      auto group = cg::coalesced_threads();
      return cu_stl::execution::device(group);
    }

    __device__ static auto make_scratch(void* scratch, std::size_t bytes)
    {
      auto group = cg::coalesced_threads();
      return cu_stl::execution::device_scratch(group, scratch, bytes);
    }
  };

  struct grid_maker
  {
    __device__ static bool participates()
    {
      return true;
    }

    __device__ static int rank()
    {
      return static_cast<int>(cg::this_grid().thread_rank());
    }

    __device__ static auto make(unsigned long long* scratch)
    {
      auto grid = cg::this_grid();
      return cu_stl::execution::device_scratch(
            grid, scratch, 4096);
    }

    __device__ static auto make_scratch(void* scratch, std::size_t bytes)
    {
      auto grid = cg::this_grid();
      return cu_stl::execution::device_scratch(grid, scratch, bytes);
    }
  };

  template<class Policy>
  __device__ void exercise_all_algorithms(
      const Policy& policy, int rank, int* input, int* second, int* output,
      int* values, int* sequence, int* results)
  {
    cu_stl::fill(policy, output, output + 8, 0);
    auto input_range =
        cu_stl::detail::device_partition_range(policy, input, input + 8);
    const auto for_each_result = cu_stl::for_each(
        policy, input, input + 8, counting_increment{});
    const auto transform_end =
        cu_stl::transform(policy, input, input + 8, output, times_two{});
    const auto copy_n_end =
        cu_stl::copy_n(policy, input, 2, output + 6);
    const auto fill_n_end = cu_stl::fill_n(policy, input + 1, 2, 99);
    const auto generate_n_end =
        cu_stl::generate_n(policy, input + 2, 2, constant_generator{});
    cu_stl::generate(policy, input + 4, input + 5, constant_generator{});
    const auto copy_end = cu_stl::copy(policy, input, input + 2, second);
    const auto binary_transform_end =
        cu_stl::transform(policy, input, input + 2, second, output, add{});

    int* row = results + rank * 45;
    row[0] = static_cast<int>(
        cu_stl::count(policy, values, values + 5, 3));
    row[1] = static_cast<int>(
        cu_stl::count_if(policy, values, values + 5, is_even{}));
    row[2] = cu_stl::all_of(policy, values, values + 5, is_positive{}) ? 1 : 0;
    row[3] = cu_stl::any_of(policy, values, values + 5, is_even{}) ? 1 : 0;
    row[4] = cu_stl::none_of(policy, values, values + 5, is_negative{}) ? 1 : 0;
    row[5] = static_cast<int>(
        cu_stl::find(policy, values, values + 5, 3) - values);
    row[6] = static_cast<int>(
        cu_stl::find_if(policy, values, values + 5, is_even{}) - values);
    row[7] = static_cast<int>(
        cu_stl::find_if_not(policy, values, values + 5, is_even{}) - values);
    row[8] = transform_end == output + 8 ? 1 : 0;
    row[9] = copy_n_end == output + 8 ? 1 : 0;
    row[10] = copy_end == second + 2 ? 1 : 0;
    row[11] = binary_transform_end == output + 2 ? 1 : 0;
    row[12] = cu_stl::min(3, 7) == 3 ? 1 : 0;
    row[13] = cu_stl::max(3, 7) == 7 ? 1 : 0;
    row[14] = cu_stl::gcd(12, 18) == 6 ? 1 : 0;
    row[15] = cu_stl::lcm(4, 6) == 12 ? 1 : 0;
    row[16] = cu_stl::midpoint(2, 3) == 2 ? 1 : 0;
    row[17] = cu_stl::equal(policy, input, input + 8, input) ? 1 : 0;
    row[18] = cu_stl::equal(policy, input, input + 8, second) ? 1 : 0;
    const auto self_mismatch =
        cu_stl::mismatch(policy, input, input + 8, input);
    row[19] = self_mismatch.first == input + 8 &&
                      self_mismatch.second == input + 8
                  ? 1
                  : 0;
    const auto second_mismatch =
        cu_stl::mismatch(policy, input, input + 8, second);
    row[20] = second_mismatch.first == input + 2 ? 1 : 0;
    row[21] = second_mismatch.second == second + 2 ? 1 : 0;
    row[22] = cu_stl::equal(policy, input, input + 8, second,
                            cu_stl::equal_to<int>())
                  ? 1
                  : 0;
    row[23] = cu_stl::mismatch(policy, input, input + 8, second,
                               cu_stl::equal_to<int>())
                          .first == input + 2
                  ? 1
                  : 0;
    row[24] = cu_stl::lower_bound(policy, values, values + 5, 3) ==
                      values + 2
                  ? 1
                  : 0;
    row[25] = cu_stl::upper_bound(policy, values, values + 5, 3) ==
                      values + 3
                  ? 1
                  : 0;
    row[26] = cu_stl::binary_search(policy, values, values + 5, 3) ? 1 : 0;
    const auto equal_bounds =
        cu_stl::equal_range(policy, values, values + 5, 3);
    row[27] = equal_bounds.first == values + 2 ? 1 : 0;
    row[28] = equal_bounds.second == values + 3 ? 1 : 0;
    row[29] = cu_stl::lower_bound(policy, values, values + 5, 0) == values
                  ? 1
                  : 0;
    row[30] = cu_stl::upper_bound(policy, values, values + 5, 6) ==
                      values + 5
                  ? 1
                  : 0;
    row[31] = cu_stl::binary_search(policy, values, values + 5, 99) ? 1 : 0;
    row[32] = cu_stl::lower_bound(policy, values, values + 5, 3,
                                   cu_stl::less<int>()) == values + 2
                  ? 1
                  : 0;
    row[33] = cu_stl::min_element(policy, values, values + 5) == values
                  ? 1
                  : 0;
    row[34] = cu_stl::max_element(policy, values, values + 5) == values + 4
                  ? 1
                  : 0;
    const auto minmax = cu_stl::minmax_element(policy, values, values + 5);
    row[35] = minmax.first == values ? 1 : 0;
    row[36] = minmax.second == values + 4 ? 1 : 0;
    row[37] = cu_stl::inner_product(
                  policy, values, values + 5, values, 10) == 65
                  ? 1
                  : 0;
    row[38] = cu_stl::inner_product(
                  policy, values, values + 5, values, 10, cu_stl::plus<int>(),
                  cu_stl::multiplies<int>()) == 65
                  ? 1
                  : 0;
    row[39] = fill_n_end == input + 3 ? 1 : 0;
    row[40] = generate_n_end == input + 4 ? 1 : 0;
    row[41] = for_each_result.calls ==
                      static_cast<int>(input_range.second - input_range.first)
                  ? 1
                  : 0;
    row[42] = cu_stl::reduce(policy, values, values + 5, 10) == 25 ? 1 : 0;
    row[43] = cu_stl::reduce(policy, values, values + 5, 1,
                             cu_stl::multiplies<int>()) == 120
                  ? 1
                  : 0;
    row[44] = cu_stl::reduce(policy, values, values + 5) == 15 ? 1 : 0;

    cu_stl::replace(policy, values, values + 5, 3, 31);
    cu_stl::replace_if(policy, values, values + 5, is_even{}, 0);
    cu_stl::reverse(policy, values, values + 5);
    cu_stl::iota(policy, sequence, sequence + 8, 10);
  }

  template<class Maker>
  __global__ void exercise_kernel(int* input, int* second, int* output,
                                  int* values, int* sequence, int* results,
                                  unsigned long long* scratch)
  {
    if(!Maker::participates())
      return;
    auto policy = Maker::make(scratch);
    exercise_all_algorithms(policy, Maker::rank(), input, second, output,
                            values, sequence, results);
  }

  template<class Policy>
  __device__ void exercise_compaction(
      const Policy& policy, int rank, int* copy_input, int* copy_output,
      int* remove_if_input, int* remove_input, int* results)
  {
    const auto copy_end = cu_stl::copy_if(
        policy, copy_input, copy_input + 6, copy_output, is_even{});
    const auto remove_if_end = cu_stl::remove_if(
        policy, remove_if_input, remove_if_input + 6, is_even{});
    const auto remove_end = cu_stl::remove(
        policy, remove_input, remove_input + 5, 2);

    int* row = results + rank * 7;
    row[0] = copy_end == copy_output + 3 ? 1 : 0;
    row[1] = remove_if_end == remove_if_input + 3 ? 1 : 0;
    row[2] = remove_end == remove_input + 3 ? 1 : 0;
    row[3] = cu_stl::count_if(
                 policy, copy_input, copy_input + 6, is_even{}) == 3
                 ? 1
                 : 0;
    row[4] = cu_stl::find(policy, copy_input, copy_input + 6, 4) ==
                     copy_input + 3
                 ? 1
                 : 0;
    row[5] = cu_stl::reduce(policy, copy_input, copy_input + 6, 0) == 21
                 ? 1
                 : 0;
    row[6] = cu_stl::min_element(policy, copy_input, copy_input + 6) ==
                     copy_input
                 ? 1
                 : 0;
  }

  template<class Maker>
  __global__ void compaction_kernel(
      int* copy_input, int* copy_output, int* remove_if_input,
      int* remove_input, int* results, void* scratch,
      std::size_t scratch_bytes)
  {
    if(!Maker::participates())
      return;
    auto policy = Maker::make_scratch(scratch, scratch_bytes);
    exercise_compaction(policy, Maker::rank(), copy_input, copy_output,
                        remove_if_input, remove_input, results);
  }

  template<class Maker>
  __global__ void sort_kernel(int* sort_values, stable_item* stable_values,
                              int* partial_values, void* scratch,
                              std::size_t scratch_bytes)
  {
    if(!Maker::participates())
      return;
    auto policy = Maker::make_scratch(scratch, scratch_bytes);
    cu_stl::sort(policy, sort_values, sort_values + 8);
    cu_stl::stable_sort(policy, stable_values, stable_values + 8,
                        stable_item_less{});
    cu_stl::partial_sort(policy, partial_values, partial_values + 3,
                         partial_values + 5);
  }

  __global__ void element_query_edge_kernel(int* ties, int* results)
  {
    auto block = cg::this_thread_block();
    auto policy = cu_stl::execution::device(block);
    const auto minimum = cu_stl::min_element(policy, ties, ties + 5);
    const auto maximum = cu_stl::max_element(policy, ties, ties + 5);
    const auto minmax = cu_stl::minmax_element(policy, ties, ties + 5);
    const auto empty_min = cu_stl::min_element(policy, ties, ties);
    const auto empty_max = cu_stl::max_element(policy, ties, ties);
    const auto empty_minmax =
        cu_stl::minmax_element(policy, ties, ties);
    const int empty_product =
        cu_stl::inner_product(policy, ties, ties, ties, 10);
    results[0] = minimum == ties + 1 ? 1 : 0;
    results[1] = maximum == ties ? 1 : 0;
    results[2] = minmax.first == ties + 1 ? 1 : 0;
    results[3] = minmax.second == ties ? 1 : 0;
    results[4] = empty_min == ties ? 1 : 0;
    results[5] = empty_max == ties ? 1 : 0;
    results[6] = empty_minmax.first == ties &&
                         empty_minmax.second == ties
                     ? 1
                     : 0;
    results[7] = empty_product == 10 ? 1 : 0;
    results[8] = cu_stl::reduce(policy, ties, ties, 10) == 10 ? 1 : 0;
  }

  __global__ void forward_iterator_kernel(
      int* mutate, int* copy_output, int* ordered, int* other,
      int* compact_input, int* compact_output, int* sequence,
      int* binary_output, int* mutating, int* results, void* scratch,
      std::size_t scratch_bytes)
  {
    auto block = cg::this_thread_block();
    auto policy = cu_stl::execution::device(block);
    auto scratch_policy =
        cu_stl::execution::device_scratch(block, scratch, scratch_bytes);
    using It = forward_int_iterator;

    auto mutate_first = It(mutate);
    auto mutate_last = cu_stl::detail::device_iterator_advance(mutate_first, 8);
    const auto for_each_result = cu_stl::for_each(
        policy, mutate_first, mutate_last, counting_increment{});
    auto mutate_slice = cu_stl::detail::device_partition_range(
        policy, mutate_first, mutate_last);
    const auto expected_calls = static_cast<int>(
        cu_stl::detail::device_iterator_distance(mutate_slice.first,
                                                 mutate_slice.second));
    results[0] = for_each_result.calls == expected_calls ? 1 : 0;

    auto copy_first = It(copy_output);
    auto copy_last = cu_stl::detail::device_iterator_advance(copy_first, 8);
    const auto transform_end = cu_stl::transform(
        policy, mutate_first, mutate_last, copy_first, times_two{});
    results[1] = transform_end == copy_last ? 1 : 0;

    const auto copy_end = cu_stl::copy(
        policy, mutate_first,
        cu_stl::detail::device_iterator_advance(mutate_first, 2),
        cu_stl::detail::device_iterator_advance(copy_first, 6));
    results[2] = copy_end == copy_last ? 1 : 0;

    const auto copy_n_end = cu_stl::copy_n(
        policy, mutate_first, 2,
        cu_stl::detail::device_iterator_advance(copy_first, 4));
    results[3] = copy_n_end ==
                         cu_stl::detail::device_iterator_advance(copy_first, 6)
                     ? 1
                     : 0;

    const auto fill_n_end = cu_stl::fill_n(
        policy, cu_stl::detail::device_iterator_advance(copy_first, 2), 2, 99);
    results[4] = fill_n_end ==
                         cu_stl::detail::device_iterator_advance(copy_first, 4)
                     ? 1
                     : 0;

    const auto generate_n_end = cu_stl::generate_n(
        policy, copy_first, 2, constant_generator{});
    results[5] = generate_n_end ==
                         cu_stl::detail::device_iterator_advance(copy_first, 2)
                     ? 1
                     : 0;

    cu_stl::generate(
        policy, cu_stl::detail::device_iterator_advance(copy_first, 4),
        cu_stl::detail::device_iterator_advance(copy_first, 5),
        constant_generator{});

    auto ordered_first = It(ordered);
    auto ordered_last =
        cu_stl::detail::device_iterator_advance(ordered_first, 5);
    auto binary_first = It(binary_output);
    const auto binary_end = cu_stl::transform(
        policy, ordered_first,
        cu_stl::detail::device_iterator_advance(ordered_first, 3),
        ordered_first, binary_first, add{});
    results[6] = binary_end ==
                         cu_stl::detail::device_iterator_advance(binary_first, 3)
                     ? 1
                     : 0;

    auto mutating_first = It(mutating);
    auto mutating_last =
        cu_stl::detail::device_iterator_advance(mutating_first, 4);
    cu_stl::replace(policy, mutating_first, mutating_last, 5, 9);
    cu_stl::replace_if(policy, mutating_first, mutating_last, is_even{}, 0);
    cu_stl::fill(
        policy, cu_stl::detail::device_iterator_advance(mutating_first, 2),
        cu_stl::detail::device_iterator_advance(mutating_first, 3), 7);
    cu_stl::generate(
        policy, cu_stl::detail::device_iterator_advance(mutating_first, 3),
        cu_stl::detail::device_iterator_advance(mutating_first, 4),
        constant_generator{});

    results[7] = cu_stl::count(
                     policy, ordered_first, ordered_last, 3) == 1
                     ? 1
                     : 0;
    results[8] = cu_stl::count_if(
                     policy, ordered_first, ordered_last, is_even{}) == 2
                     ? 1
                     : 0;
    results[9] = cu_stl::all_of(
                     policy, ordered_first, ordered_last, is_positive{})
                     ? 1
                     : 0;
    results[10] = cu_stl::any_of(
                      policy, ordered_first, ordered_last, is_even{})
                      ? 1
                      : 0;
    results[11] = cu_stl::none_of(
                      policy, ordered_first, ordered_last, is_negative{})
                      ? 1
                      : 0;

    const auto find_end = cu_stl::find(
        policy, ordered_first, ordered_last, 4);
    results[12] = find_end ==
                          cu_stl::detail::device_iterator_advance(ordered_first,
                                                                  3)
                      ? 1
                      : 0;
    const auto find_if_end = cu_stl::find_if(
        policy, ordered_first, ordered_last, is_even{});
    results[13] = find_if_end ==
                          cu_stl::detail::device_iterator_advance(ordered_first,
                                                                  1)
                      ? 1
                      : 0;
    const auto find_if_not_end = cu_stl::find_if_not(
        policy, ordered_first, ordered_last, is_even{});
    results[14] = find_if_not_end == ordered_first ? 1 : 0;

    const auto lower = cu_stl::lower_bound(
        policy, ordered_first, ordered_last, 3);
    results[15] = lower ==
                          cu_stl::detail::device_iterator_advance(ordered_first,
                                                                  2)
                      ? 1
                      : 0;

    const auto minimum = cu_stl::min_element(
        policy, ordered_first, ordered_last);
    results[16] = minimum == ordered_first ? 1 : 0;
    const auto maximum = cu_stl::max_element(
        policy, ordered_first, ordered_last);
    results[17] = maximum ==
                          cu_stl::detail::device_iterator_advance(ordered_first,
                                                                  4)
                      ? 1
                      : 0;
    const auto minmax = cu_stl::minmax_element(
        policy, ordered_first, ordered_last);
    results[18] = minmax.first == ordered_first ? 1 : 0;
    results[19] = minmax.second ==
                          cu_stl::detail::device_iterator_advance(ordered_first,
                                                                  4)
                      ? 1
                      : 0;

    results[20] = cu_stl::equal(
                      policy, ordered_first, ordered_last, ordered_first)
                      ? 1
                      : 0;
    auto other_first = It(other);
    const auto other_mismatch =
        cu_stl::mismatch(policy, ordered_first, ordered_last, other_first);
    results[21] = other_mismatch.first ==
                          cu_stl::detail::device_iterator_advance(ordered_first,
                                                                  2)
                      ? 1
                      : 0;
    results[22] = other_mismatch.second ==
                          cu_stl::detail::device_iterator_advance(other_first, 2)
                      ? 1
                      : 0;
    results[23] = cu_stl::equal(policy, ordered_first, ordered_last,
                                other_first, cu_stl::equal_to<int>())
                      ? 0
                      : 1;
    const auto other_predicate_mismatch = cu_stl::mismatch(
        policy, ordered_first, ordered_last, other_first,
        cu_stl::equal_to<int>());
    results[24] = other_predicate_mismatch.first ==
                          cu_stl::detail::device_iterator_advance(ordered_first,
                                                                  2)
                      ? 1
                      : 0;

    results[25] = cu_stl::inner_product(
                      policy, ordered_first, ordered_last, ordered_first, 10) ==
                          65
                      ? 1
                      : 0;
    results[26] = cu_stl::inner_product(
                      policy, ordered_first, ordered_last, ordered_first, 10,
                      cu_stl::plus<int>(), cu_stl::multiplies<int>()) == 65
                      ? 1
                      : 0;

    auto sequence_first = It(sequence);
    cu_stl::iota(
        policy, sequence_first,
        cu_stl::detail::device_iterator_advance(sequence_first, 8), 10);

    auto compact_input_first = It(compact_input);
    auto compact_input_last =
        cu_stl::detail::device_iterator_advance(compact_input_first, 6);
    auto compact_output_first = It(compact_output);
    const auto copy_if_end = cu_stl::copy_if(
        scratch_policy, compact_input_first, compact_input_last,
        compact_output_first, is_even{});
    results[27] = copy_if_end ==
                          cu_stl::detail::device_iterator_advance(
                              compact_output_first, 3)
                      ? 1
                      : 0;
    const auto remove_if_end = cu_stl::remove_if(
        scratch_policy, compact_input_first, compact_input_last, is_even{});
    results[28] = remove_if_end ==
                          cu_stl::detail::device_iterator_advance(
                              compact_input_first, 3)
                      ? 1
                      : 0;
    const auto remove_end = cu_stl::remove(
        scratch_policy, compact_input_first, remove_if_end, 3);
    results[29] = remove_end ==
                          cu_stl::detail::device_iterator_advance(
                              compact_input_first, 2)
                      ? 1
                      : 0;
    results[30] = cu_stl::reduce(policy, ordered_first, ordered_last, 10) == 25
                      ? 1
                      : 0;
  }

  __global__ void bidirectional_reverse_kernel(int* values, int* results)
  {
    auto block = cg::this_thread_block();
    auto policy = cu_stl::execution::device(block);
    using It = bidirectional_int_iterator;
    auto first = It(values);
    auto last = cu_stl::detail::device_iterator_advance(first, 7);
    cu_stl::reverse(policy, first, last);
    results[0] = 1;
  }

  __global__ void container_iterator_kernel(
      cu_stl::forward_list<int>* forward_values,
      cu_stl::list<int>* list_values, int* results)
  {
    auto block = cg::this_thread_block();
    auto policy = cu_stl::execution::device(block);
    results[0] = cu_stl::count(
                     policy, forward_values->begin(), forward_values->end(),
                     2) == 1
                     ? 1
                     : 0;
    results[1] = *cu_stl::min_element(
                     policy, forward_values->begin(), forward_values->end()) == 1
                     ? 1
                     : 0;
    results[2] = cu_stl::find(
                     policy, forward_values->begin(), forward_values->end(),
                     3) != forward_values->end()
                     ? 1
                     : 0;
    cu_stl::reverse(policy, list_values->begin(), list_values->end());
    results[3] = 1;
  }

  __global__ void serial_simple_algorithms_kernel(int* source, int* results)
  {
    cu_stl::execution::device_single_thread policy{};
    results[0] = cu_stl::clamp(5, 1, 3);
    int minmax_left = 7;
    int minmax_right = 3;
    auto bounds = cu_stl::minmax(minmax_left, minmax_right);
    results[1] = bounds.first;
    results[2] = bounds.second;

    int copied[3] = {0, 0, 0};
    cu_stl::copy_backward(policy, source, source + 3, copied + 3);
    results[3] = copied[0];
    results[4] = copied[1];
    results[5] = copied[2];

    int total = 0;
    auto for_end = cu_stl::for_each_n(
        policy, source, 2, add_to_total{&total});
    results[6] = total;
    results[7] = static_cast<int>(for_end - source);
    results[8] = cu_stl::is_sorted(policy, source, source + 3) ? 1 : 0;

    int unsorted[3] = {1, 3, 2};
    auto sorted_until =
        cu_stl::is_sorted_until(policy, unsorted, unsorted + 3);
    results[9] = static_cast<int>(sorted_until - unsorted);

    int partitioned[4] = {1, 3, 5, 7};
    auto partition = cu_stl::partition_point(
        policy, partitioned, partitioned + 4, less_than_six{});
    results[10] = static_cast<int>(partition - partitioned);

    int adjacent[4] = {1, 2, 2, 3};
    auto adjacent_position =
        cu_stl::adjacent_find(policy, adjacent, adjacent + 4);
    results[11] = static_cast<int>(adjacent_position - adjacent);

    int other[3] = {7, 3, 9};
    auto first_of = cu_stl::find_first_of(
        policy, source, source + 3, other, other + 3);
    results[12] = static_cast<int>(first_of - source);

    int search_source[6] = {1, 2, 3, 2, 3, 4};
    int pattern[2] = {2, 3};
    auto search_position = cu_stl::search(
        policy, search_source, search_source + 6, pattern, pattern + 2);
    results[13] = static_cast<int>(search_position - search_source);
    auto end_position = cu_stl::find_end(
        policy, search_source, search_source + 6, pattern, pattern + 2);
    results[14] = static_cast<int>(end_position - search_source);

    int repeated[5] = {1, 2, 2, 2, 3};
    auto repeated_position =
        cu_stl::search_n(policy, repeated, repeated + 5, 2, 2);
    results[15] = static_cast<int>(repeated_position - repeated);
    auto zero_position =
        cu_stl::search_n(policy, repeated, repeated + 5, 0, 2);
    results[16] = static_cast<int>(zero_position - repeated);
    auto empty_search = cu_stl::search(
        policy, search_source, search_source + 6, pattern, pattern);
    results[17] = static_cast<int>(empty_search - search_source);
    auto empty_find_end = cu_stl::find_end(
        policy, search_source, search_source + 6, pattern, pattern);
    results[18] = static_cast<int>(empty_find_end - search_source);
  }

  __global__ void serial_second_algorithms_kernel(int* results)
  {
    cu_stl::execution::device_single_thread policy{};

    int values[6] = {1, 1, 2, 2, 2, 3};
    auto unique_end = cu_stl::unique(policy, values, values + 6);
    results[0] = static_cast<int>(unique_end - values);
    results[1] = values[0];
    results[2] = values[1];
    results[3] = values[2];

    int uniques[3] = {0, 0, 0};
    auto unique_copy_end =
        cu_stl::unique_copy(policy, values, unique_end, uniques);
    results[4] = static_cast<int>(unique_copy_end - uniques);
    results[5] = uniques[0];
    results[6] = uniques[1];
    results[7] = uniques[2];

    int partition_values[5] = {1, 2, 3, 4, 5};
    auto partition_end = cu_stl::partition(
        policy, partition_values, partition_values + 5, is_even{});
    results[8] = static_cast<int>(partition_end - partition_values);
    results[9] = partition_values[0];
    results[10] = partition_values[1];

    int stable_values[5] = {1, 2, 3, 4, 5};
    auto stable_end = cu_stl::stable_partition(
        policy, stable_values, stable_values + 5, is_even{});
    results[11] = static_cast<int>(stable_end - stable_values);
    results[12] = stable_values[0];
    results[13] = stable_values[1];
    results[14] = stable_values[2];
    results[15] = stable_values[3];
    results[16] = stable_values[4];

    int rotated[5] = {1, 2, 3, 4, 5};
    auto rotate_end = cu_stl::rotate(policy, rotated, rotated + 2, rotated + 5);
    results[17] = static_cast<int>(rotate_end - rotated);
    results[18] = rotated[0];
    results[19] = rotated[1];
    results[20] = rotated[2];
    results[21] = rotated[3];
    results[22] = rotated[4];

    int rotated_copy[5] = {0, 0, 0, 0, 0};
    auto rotate_copy_end =
        cu_stl::rotate_copy(policy, rotated, rotated + 2, rotated + 5,
                            rotated_copy);
    results[23] = static_cast<int>(rotate_copy_end - rotated_copy);
    results[24] = rotated_copy[0];
    results[25] = rotated_copy[1];
    results[26] = rotated_copy[2];
    results[27] = rotated_copy[3];
    results[28] = rotated_copy[4];

    int nth_values[5] = {5, 1, 4, 2, 3};
    cu_stl::nth_element(policy, nth_values, nth_values + 2, nth_values + 5);
    results[29] = nth_values[2];
    bool nth_partitioned = true;
    for(int index = 0; index < 2; ++index)
      if(nth_values[2] < nth_values[index])
        nth_partitioned = false;
    for(int index = 3; index < 5; ++index)
      if(nth_values[index] < nth_values[2])
        nth_partitioned = false;
    results[30] = nth_partitioned ? 1 : 0;
  }

  __global__ void serial_merge_set_permutation_kernel(int* results)
  {
    cu_stl::execution::device_single_thread policy{};

    int first[3] = {1, 3, 5};
    int second[3] = {2, 4, 6};
    int merged[6] = {0, 0, 0, 0, 0, 0};
    auto merge_end =
        cu_stl::merge(policy, first, first + 3, second, second + 3, merged);
    results[0] = static_cast<int>(merge_end - merged);
    results[1] = merged[0];
    results[2] = merged[1];
    results[3] = merged[2];
    results[4] = merged[3];
    results[5] = merged[4];
    results[6] = merged[5];

    int inplace[6] = {1, 3, 5, 2, 4, 6};
    cu_stl::inplace_merge(policy, inplace, inplace + 3, inplace + 6);
    results[7] = inplace[0];
    results[8] = inplace[1];
    results[9] = inplace[2];
    results[10] = inplace[3];
    results[11] = inplace[4];
    results[12] = inplace[5];

    int set_a[3] = {1, 2, 3};
    int set_b[3] = {2, 3, 4};
    results[13] = cu_stl::includes(
                      policy, set_a, set_a + 3, set_b, set_b + 2)
                      ? 1
                      : 0;
    results[14] = cu_stl::includes(
                      policy, set_a, set_a + 3, set_b, set_b + 3)
                      ? 1
                      : 0;

    int union_result[4] = {0, 0, 0, 0};
    auto union_end = cu_stl::set_union(
        policy, set_a, set_a + 3, set_b, set_b + 3, union_result);
    results[15] = static_cast<int>(union_end - union_result);
    results[16] = union_result[0];
    results[17] = union_result[3];

    int intersection_result[2] = {0, 0};
    auto intersection_end = cu_stl::set_intersection(
        policy, set_a, set_a + 3, set_b, set_b + 3, intersection_result);
    results[18] = static_cast<int>(intersection_end - intersection_result);
    results[19] = intersection_result[0];
    results[20] = intersection_result[1];

    int difference_result[1] = {0};
    auto difference_end = cu_stl::set_difference(
        policy, set_a, set_a + 3, set_b, set_b + 3, difference_result);
    results[21] = static_cast<int>(difference_end - difference_result);
    results[22] = difference_result[0];

    int symmetric_result[2] = {0, 0};
    auto symmetric_end = cu_stl::set_symmetric_difference(
        policy, set_a, set_a + 3, set_b, set_b + 3, symmetric_result);
    results[23] = static_cast<int>(symmetric_end - symmetric_result);
    results[24] = symmetric_result[0];
    results[25] = symmetric_result[1];

    int permutation[3] = {1, 2, 3};
    results[26] = cu_stl::next_permutation(
                      policy, permutation, permutation + 3)
                      ? 1
                      : 0;
    results[27] = permutation[0];
    results[28] = permutation[1];
    results[29] = permutation[2];
    results[30] = cu_stl::prev_permutation(
                      policy, permutation, permutation + 3)
                      ? 1
                      : 0;
    results[31] = permutation[0];
    results[32] = permutation[1];
    results[33] = permutation[2];
    results[34] = cu_stl::prev_permutation(
                      policy, permutation, permutation + 3)
                      ? 1
                      : 0;
    results[35] = permutation[0];
    results[36] = permutation[1];
    results[37] = permutation[2];

    int shuffled[5] = {1, 2, 3, 4, 5};
    device_rng generator{};
    cu_stl::shuffle(policy, shuffled, shuffled + 5, generator);
    cu_stl::sort(policy, shuffled, shuffled + 5);
    results[38] = shuffled[0];
    results[39] = shuffled[1];
    results[40] = shuffled[2];
    results[41] = shuffled[3];
    results[42] = shuffled[4];
  }

  __global__ void group_classic_algorithms_kernel(
      int* partitioned, int* not_partitioned, int* swap_a, int* swap_b,
      int* replace_source, int* replace_output, int* replace_if_output,
      int* reverse_output, int* results)
  {
    auto block = cg::this_thread_block();
    auto policy = cu_stl::execution::device(block);

    const bool partitioned_result =
        cu_stl::is_partitioned(policy, partitioned, partitioned + 6, is_even{});
    const bool not_partitioned_result = cu_stl::is_partitioned(
        policy, not_partitioned, not_partitioned + 6, is_even{});

    cu_stl::swap_ranges(policy, swap_a, swap_a + 4, swap_b);

    const auto replace_end = cu_stl::replace_copy(
        policy, replace_source, replace_source + 4, replace_output, 2, 9);
    const auto replace_if_end = cu_stl::replace_copy_if(
        policy, replace_source, replace_source + 4, replace_if_output, is_even{},
        7);
    const auto reverse_end = cu_stl::reverse_copy(
        policy, replace_source, replace_source + 4, reverse_output);

    if(block.thread_rank() == 0U)
    {
      results[0] = partitioned_result ? 1 : 0;
      results[1] = not_partitioned_result ? 1 : 0;
      results[2] = swap_a[0];
      results[3] = swap_a[3];
      results[4] = swap_b[0];
      results[5] = swap_b[3];
      results[6] = static_cast<int>(replace_end - replace_output);
      results[7] = replace_output[0];
      results[8] = replace_output[1];
      results[9] = replace_output[3];
      results[10] = static_cast<int>(replace_if_end - replace_if_output);
      results[11] = replace_if_output[0];
      results[12] = replace_if_output[1];
      results[13] = replace_if_output[3];
      results[14] = static_cast<int>(reverse_end - reverse_output);
      results[15] = reverse_output[0];
      results[16] = reverse_output[3];
    }
  }

  __global__ void group_compaction_classic_kernel(
      int* remove_input, int* copy_input, int* remove_copy_output,
      int* remove_copy_if_output, int* partition_true_output,
      int* partition_false_output, int* results, void* scratch,
      std::size_t scratch_bytes)
  {
    auto block = cg::this_thread_block();
    auto policy =
        cu_stl::execution::device_scratch(block, scratch, scratch_bytes);
    const auto remove_copy_end = cu_stl::remove_copy(
        policy, remove_input, remove_input + 5, remove_copy_output, 2);
    const auto remove_copy_if_end = cu_stl::remove_copy_if(
        policy, copy_input, copy_input + 6, remove_copy_if_output, is_even{});
    const auto partition_end = cu_stl::partition_copy(
        policy, copy_input, copy_input + 6, partition_true_output,
        partition_false_output, is_even{});
    if(block.thread_rank() == 0U)
    {
      results[0] = remove_copy_end == remove_copy_output + 3 ? 1 : 0;
      results[1] = remove_copy_if_end == remove_copy_if_output + 3 ? 1 : 0;
      results[2] = partition_end.first == partition_true_output + 3 ? 1 : 0;
      results[3] = partition_end.second == partition_false_output + 3 ? 1 : 0;
    }
  }

  __global__ void serial_classic_algorithms_kernel(int* results)
  {
    cu_stl::execution::device_single_thread policy{};

    int shifted_left[5] = {1, 2, 3, 4, 5};
    auto left_end = cu_stl::shift_left(policy, shifted_left, shifted_left + 5, 2);
    results[0] = static_cast<int>(left_end - shifted_left);
    results[1] = shifted_left[0];
    results[2] = shifted_left[1];
    results[3] = shifted_left[2];

    int shifted_right[5] = {1, 2, 3, 4, 5};
    auto right_begin =
        cu_stl::shift_right(policy, shifted_right, shifted_right + 5, 2);
    results[4] = static_cast<int>(right_begin - shifted_right);
    results[5] = shifted_right[2];
    results[6] = shifted_right[3];
    results[7] = shifted_right[4];

    int permutation_a[4] = {1, 2, 3, 4};
    int permutation_b[4] = {4, 2, 1, 3};
    int permutation_c[4] = {1, 2, 3, 3};
    results[8] = cu_stl::is_permutation(
                      policy, permutation_a, permutation_a + 4, permutation_b,
                      permutation_b + 4)
                      ? 1
                      : 0;
    results[9] = cu_stl::is_permutation(
                      policy, permutation_a, permutation_a + 4, permutation_c,
                      permutation_c + 4)
                      ? 1
                      : 0;
    results[10] = cu_stl::is_permutation(
                       policy, permutation_a, permutation_a + 4, permutation_b)
                       ? 1
                       : 0;

    int lex_a[3] = {1, 2, 3};
    int lex_b[3] = {1, 2, 4};
    results[11] = cu_stl::lexicographical_compare(
                       policy, lex_a, lex_a + 3, lex_b, lex_b + 3)
                       ? 1
                       : 0;
    results[12] = cu_stl::lexicographical_compare(
                       policy, lex_b, lex_b + 3, lex_a, lex_a + 3)
                       ? 1
                       : 0;

    int partition_input[5] = {1, 2, 3, 4, 5};
    int partition_true[3] = {0, 0, 0};
    int partition_false[3] = {0, 0, 0};
    auto partition_result = cu_stl::partition_copy(
        policy, partition_input, partition_input + 5, partition_true,
        partition_false, is_even{});
    results[13] = static_cast<int>(partition_result.first - partition_true);
    results[14] = static_cast<int>(partition_result.second - partition_false);
    results[15] = partition_true[0];
    results[16] = partition_false[0];

    int partitioned[4] = {2, 4, 1, 3};
    int not_partitioned[3] = {2, 1, 4};
    results[17] = cu_stl::is_partitioned(
                       policy, partitioned, partitioned + 4, is_even{})
                       ? 1
                       : 0;
    results[18] = cu_stl::is_partitioned(
                       policy, not_partitioned, not_partitioned + 3, is_even{})
                       ? 1
                       : 0;

    int swap_a[3] = {1, 2, 3};
    int swap_b[3] = {4, 5, 6};
    cu_stl::swap_ranges(policy, swap_a, swap_a + 3, swap_b);
    results[19] = swap_a[0];
    results[20] = swap_b[0];

    int population[3] = {1, 2, 3};
    int sample_values[3] = {0, 0, 0};
    device_rng generator{};
    auto sample_end = cu_stl::sample(policy, population, population + 3,
                                     sample_values, 3, generator);
    results[21] = static_cast<int>(sample_end - sample_values);
    results[22] = sample_values[0];
    results[23] = sample_values[2];

    int remove_source[4] = {1, 2, 1, 3};
    int remove_result[4] = {0, 0, 0, 0};
    auto remove_end =
        cu_stl::remove_copy(policy, remove_source, remove_source + 4,
                            remove_result, 1);
    results[24] = static_cast<int>(remove_end - remove_result);
    results[25] = remove_result[0];
    results[26] = remove_result[1];

    int remove_if_result[4] = {0, 0, 0, 0};
    auto remove_if_end = cu_stl::remove_copy_if(
        policy, remove_source, remove_source + 4, remove_if_result,
        is_one{});
    results[27] = static_cast<int>(remove_if_end - remove_if_result);
    results[28] = remove_if_result[0];

    int replace_result[4] = {0, 0, 0, 0};
    auto replace_end = cu_stl::replace_copy(
        policy, remove_source, remove_source + 4, replace_result, 1, 9);
    results[29] = static_cast<int>(replace_end - replace_result);
    results[30] = replace_result[0];

    int replace_if_result[4] = {0, 0, 0, 0};
    auto replace_if_end = cu_stl::replace_copy_if(
        policy, remove_source, remove_source + 4, replace_if_result, is_even{},
        8);
    results[31] = static_cast<int>(replace_if_end - replace_if_result);
    results[32] = replace_if_result[1];

    int reverse_result[4] = {0, 0, 0, 0};
    auto reverse_end = cu_stl::reverse_copy(
        policy, remove_source, remove_source + 4, reverse_result);
    results[33] = static_cast<int>(reverse_end - reverse_result);
    results[34] = reverse_result[0];
    results[35] = reverse_result[3];
  }

  bool cooperative_launch_supported()
  {
    int device = 0;
    if(cudaGetDevice(&device) != cudaSuccess)
      return false;
    int supported = 0;
    return cudaDeviceGetAttribute(&supported, cudaDevAttrCooperativeLaunch,
                                  device) == cudaSuccess &&
           supported != 0;
  }
}

TEST(DeviceAlgorithms, SingleThreadElementWise)
{
  int device_count = 0;
  if(cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0)
    GTEST_SKIP() << "no CUDA device";

  int* input = nullptr;
  int* second = nullptr;
  int* output = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&input),
                              8 * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&second),
                              8 * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&output),
                              8 * sizeof(int)),
            cudaSuccess);
  for(int index = 0; index < 8; ++index)
  {
    input[index] = index;
    second[index] = (index + 1) * 10;
    output[index] = -1;
  }

  single_thread_kernel<<<1, 1>>>(input, second, output, 8);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  const int expected_input[8] = {1, 99, 7, 7, 7, 6, 7, 8};
  const int expected_output[8] = {2, 198, 6, 8, 10, 12, 1, 2};
  for(int index = 0; index < 8; ++index)
  {
    EXPECT_EQ(input[index], expected_input[index]);
    EXPECT_EQ(output[index], expected_output[index]);
  }
  EXPECT_EQ(second[0], 1);
  EXPECT_EQ(second[1], 99);

  cudaFree(input);
  cudaFree(second);
  cudaFree(output);
}

TEST(DeviceAlgorithms, BlockPolicyAndEmptySlices)
{
  int device_count = 0;
  if(cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0)
    GTEST_SKIP() << "no CUDA device";

  int* input = nullptr;
  int* output = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&input),
                              5 * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&output),
                              5 * sizeof(int)),
            cudaSuccess);
  for(int index = 0; index < 5; ++index)
  {
    input[index] = index;
    output[index] = -1;
  }

  ASSERT_EQ(cu_stl::launch_ex<cu_stl::execution::block_scope>(
                block_kernel, dim3(1), dim3(64), 0, 0, input, output, 5),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  for(int index = 0; index < 5; ++index)
  {
    EXPECT_EQ(input[index], index + 1);
    EXPECT_EQ(output[index], (index + 1) * 2);
  }

  cudaFree(input);
  cudaFree(output);
}

TEST(DeviceAlgorithms, TilePolicy)
{
  int device_count = 0;
  if(cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0)
    GTEST_SKIP() << "no CUDA device";

  int* input = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&input),
                              5 * sizeof(int)),
            cudaSuccess);
  for(int index = 0; index < 5; ++index)
    input[index] = index;

  ASSERT_EQ(cu_stl::launch<cu_stl::execution::tile_scope<32>>(
                tile_kernel, dim3(1), dim3(64), input, 5),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  for(int index = 0; index < 5; ++index)
    EXPECT_EQ(input[index], index + 1);

  cudaFree(input);
}

TEST(DeviceAlgorithms, CoalescedPolicy)
{
  int device_count = 0;
  if(cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0)
    GTEST_SKIP() << "no CUDA device";

  int* input = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&input),
                              5 * sizeof(int)),
            cudaSuccess);
  for(int index = 0; index < 5; ++index)
    input[index] = index;

  ASSERT_EQ(cu_stl::launch<cu_stl::execution::coalesced_scope>(
                coalesced_kernel, dim3(1), dim3(32), input, 5),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  for(int index = 0; index < 5; ++index)
    EXPECT_EQ(input[index], index + 1);

  cudaFree(input);
}

TEST(DeviceAlgorithms, BlockReductionsAndReturnValues)
{
  int device_count = 0;
  if(cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0)
    GTEST_SKIP() << "no CUDA device";

  constexpr int count = 5;
  constexpr int threads = 64;
  int* input = nullptr;
  int* results = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&input),
                              count * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&results),
                              threads * 8 * sizeof(int)),
            cudaSuccess);
  for(int index = 0; index < count; ++index)
    input[index] = index + 1;

  block_reduction_kernel<<<1, threads>>>(input, count, results);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  const int expected[8] = {1, 2, 1, 1, 1, 2, 1, 0};
  for(int thread = 0; thread < threads; ++thread)
  {
    for(int item = 0; item < 8; ++item)
      EXPECT_EQ(results[thread * 8 + item], expected[item]);
  }

  cudaFree(input);
  cudaFree(results);
}

TEST(DeviceAlgorithms, SingleThreadReductions)
{
  int device_count = 0;
  if(cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0)
    GTEST_SKIP() << "no CUDA device";

  constexpr int count = 5;
  int* input = nullptr;
  int* results = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&input),
                              count * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&results),
                              7 * sizeof(int)),
            cudaSuccess);
  for(int index = 0; index < count; ++index)
    input[index] = index + 1;

  single_thread_reduction_kernel<<<1, 1>>>(input, count, results);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  const int expected[7] = {1, 2, 1, 1, 1, 2, 1};
  for(int item = 0; item < 7; ++item)
    EXPECT_EQ(results[item], expected[item]);

  cudaFree(input);
  cudaFree(results);
}

TEST(DeviceAlgorithms, CoalescedReductions)
{
  int device_count = 0;
  if(cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0)
    GTEST_SKIP() << "no CUDA device";

  constexpr int count = 5;
  constexpr int threads = 32;
  int* input = nullptr;
  int* results = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&input),
                              count * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&results),
                              threads * 3 * sizeof(int)),
            cudaSuccess);
  for(int index = 0; index < count; ++index)
    input[index] = index + 1;

  coalesced_reduction_kernel<<<1, threads>>>(input, count, results);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  const int expected[3] = {1, 1, 1};
  for(int thread = 0; thread < threads; ++thread)
  {
    for(int item = 0; item < 3; ++item)
      EXPECT_EQ(results[thread * 3 + item], expected[item]);
  }

  cudaFree(input);
  cudaFree(results);
}

template<unsigned Size>
void verify_tile_size()
{
  constexpr int count = 5;
  int* input = nullptr;
  int* output = nullptr;
  int* result = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&input),
                              count * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&output),
                              count * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&result),
                              sizeof(int)),
            cudaSuccess);
  for(int index = 0; index < count; ++index)
  {
    input[index] = index + 1;
    output[index] = -1;
  }
  result[0] = -1;

  tile_size_kernel<Size><<<1, 64>>>(input, output, count, result);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  for(int index = 0; index < count; ++index)
  {
    EXPECT_EQ(input[index], index + 2);
    EXPECT_EQ(output[index], 0);
  }
  EXPECT_EQ(result[0], 1);

  cudaFree(input);
  cudaFree(output);
  cudaFree(result);
}

TEST(DeviceAlgorithms, SmallerPowerOfTwoTileGroups)
{
  int device_count = 0;
  if(cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0)
    GTEST_SKIP() << "no CUDA device";

  verify_tile_size<1>();
  verify_tile_size<2>();
  verify_tile_size<4>();
  verify_tile_size<8>();
  verify_tile_size<16>();
  verify_tile_size<32>();
}

TEST(DeviceAlgorithms, GridReductionsAndSearches)
{
  int device_count = 0;
  if(cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0)
    GTEST_SKIP() << "no CUDA device";
  if(!cooperative_launch_supported())
    GTEST_SKIP() << "cooperative launch is not supported";

  constexpr int count = 5;
  constexpr int blocks = 2;
  constexpr int threads = 64;
  int* input = nullptr;
  int* results = nullptr;
  unsigned long long* scratch = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&input),
                              count * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&results),
                              blocks * threads * 8 * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&scratch),
                              sizeof(unsigned long long)),
            cudaSuccess);
  for(int index = 0; index < count; ++index)
    input[index] = index + 1;

  ASSERT_EQ(cu_stl::launch<cu_stl::execution::grid_scope>(
                grid_reduction_kernel, dim3(blocks), dim3(threads), input,
                count, scratch, results),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  const int expected[8] = {1, 2, 1, 1, 1, 2, 1, 0};
  for(int thread = 0; thread < blocks * threads; ++thread)
  {
    for(int item = 0; item < 8; ++item)
      EXPECT_EQ(results[thread * 8 + item], expected[item]);
  }

  cudaFree(input);
  cudaFree(results);
  cudaFree(scratch);
}

TEST(DeviceAlgorithms, LaunchPlanOptionalDynamicSharedBytes)
{
  int device_count = 0;
  if(cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0)
    GTEST_SKIP() << "no CUDA device";

  int* output = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&output), sizeof(int)),
            cudaSuccess);
  output[0] = 0;

  struct PlanWithShared
  {
    dim3 grid;
    dim3 block;
    std::size_t dynamicSharedBytes;
  };
  PlanWithShared with_shared{dim3(1), dim3(32), sizeof(int)};
  ASSERT_EQ(cu_stl::launch<cu_stl::execution::block_scope>(
                dynamic_shared_kernel, with_shared, output),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(output[0], 1234);

  struct PlanWithoutShared
  {
    dim3 grid;
    dim3 block;
  };
  int* input = nullptr;
  int* values = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&input),
                              4 * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&values),
                              4 * sizeof(int)),
            cudaSuccess);
  for(int index = 0; index < 4; ++index)
    input[index] = index;
  PlanWithoutShared without_shared{dim3(1), dim3(32)};
  ASSERT_EQ(cu_stl::launch<cu_stl::execution::block_scope>(
                block_kernel, without_shared, input, values, 4),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  for(int index = 0; index < 4; ++index)
    EXPECT_EQ(values[index], (index + 1) * 2);

  cudaFree(values);
  cudaFree(input);
  cudaFree(output);
}

TEST(DeviceAlgorithms, LaunchHelperErrorChecking)
{
  int device_count = 0;
  if(cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0)
    GTEST_SKIP() << "no CUDA device";

  int* dummy = nullptr;
  EXPECT_EQ(cu_stl::launch<cu_stl::execution::block_scope>(
                block_kernel, dim3(0), dim3(64), dummy, dummy, 0),
            cudaErrorInvalidConfiguration);
  EXPECT_EQ(cu_stl::launch<cu_stl::execution::block_scope>(
                block_kernel, dim3(1), dim3(0), dummy, dummy, 0),
            cudaErrorInvalidConfiguration);
  EXPECT_EQ(cu_stl::launch<cu_stl::execution::coalesced_scope>(
                coalesced_kernel, dim3(0), dim3(32), dummy, 0),
            cudaErrorInvalidConfiguration);
  EXPECT_EQ(cu_stl::launch<cu_stl::execution::grid_scope>(
                grid_kernel, dim3(0), dim3(64), dummy, 0),
            cudaErrorInvalidConfiguration);
  EXPECT_EQ(cu_stl::launch<cu_stl::execution::grid_scope>(
                grid_kernel, dim3(1), dim3(0), dummy, 0),
            cudaErrorInvalidConfiguration);
  EXPECT_EQ(cu_stl::launch_ex<cu_stl::execution::grid_scope>(
                grid_kernel, dim3(0), dim3(64), 0, 0, dummy, 0),
            cudaErrorInvalidConfiguration);
  EXPECT_EQ(cu_stl::cooperative_max_blocks(grid_kernel, dim3(0)), 0);
}

TEST(DeviceAlgorithms, GridPolicyAndCooperativeLaunch)
{
  int device_count = 0;
  if(cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0)
    GTEST_SKIP() << "no CUDA device";
  if(!cooperative_launch_supported())
    GTEST_SKIP() << "cooperative launch is not supported";

  constexpr int count = 100;
  int* input = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&input),
                              count * sizeof(int)),
            cudaSuccess);
  for(int index = 0; index < count; ++index)
    input[index] = index;

  const int maximum_blocks =
      cu_stl::cooperative_max_blocks(grid_kernel, dim3(64));
  ASSERT_GT(maximum_blocks, 0);

  ASSERT_EQ(cu_stl::launch<cu_stl::execution::grid_scope>(
                grid_kernel, dim3(2), dim3(64), input, count),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  for(int index = 0; index < count; ++index)
    EXPECT_EQ(input[index], index + 1);

  ASSERT_EQ(cu_stl::launch_ex<cu_stl::execution::grid_scope>(
                grid_kernel, dim3(1), dim3(64), 0, 0, input, count),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  for(int index = 0; index < count; ++index)
    EXPECT_EQ(input[index], index + 2);

  const cudaError_t oversized =
      cu_stl::launch<cu_stl::execution::grid_scope>(
          grid_kernel, dim3(maximum_blocks + 1), dim3(64), input, count);
  EXPECT_EQ(oversized, cudaErrorInvalidConfiguration);
  cudaGetLastError();

  cudaFree(input);
}


namespace
{
  template<class Launch>
  void run_exercise(int result_rows, Launch launch)
  {
    int* input = nullptr;
    int* second = nullptr;
    int* output = nullptr;
    int* values = nullptr;
    int* sequence = nullptr;
    int* results = nullptr;
    unsigned long long* scratch = nullptr;
    ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&input),
                                8 * sizeof(int)),
              cudaSuccess);
    ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&second),
                                8 * sizeof(int)),
              cudaSuccess);
    ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&output),
                                8 * sizeof(int)),
              cudaSuccess);
    ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&values),
                                5 * sizeof(int)),
              cudaSuccess);
    ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&sequence),
                                8 * sizeof(int)),
              cudaSuccess);
    ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&results),
                                result_rows * 45 * sizeof(int)),
              cudaSuccess);
    ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&scratch),
                                4096),
              cudaSuccess);
    for(int index = 0; index < 8; ++index)
    {
      input[index] = index;
      second[index] = (index + 1) * 10;
      output[index] = -1;
    }
    for(int index = 0; index < 5; ++index)
      values[index] = index + 1;
    for(int index = 0; index < 8; ++index)
      sequence[index] = -1;
    for(int index = 0; index < result_rows * 45; ++index)
      results[index] = -1;
    scratch[0] = 0;

    const cudaError_t launch_error =
        launch(input, second, output, values, sequence, results, scratch);
    ASSERT_EQ(launch_error, cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const int expected_input[8] = {1, 99, 7, 7, 7, 6, 7, 8};
    const int expected_output[8] = {2, 198, 6, 8, 10, 12, 1, 2};
    const int expected_results[45] = {
        1, 2, 1, 1, 1, 2, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    for(int index = 0; index < 8; ++index)
    {
      EXPECT_EQ(input[index], expected_input[index]);
      EXPECT_EQ(output[index], expected_output[index]);
    }
    EXPECT_EQ(second[0], 1);
    EXPECT_EQ(second[1], 99);
    const int expected_values[5] = {5, 0, 31, 0, 1};
    for(int index = 0; index < 5; ++index)
      EXPECT_EQ(values[index], expected_values[index]);
    for(int index = 0; index < 8; ++index)
      EXPECT_EQ(sequence[index], index + 10);
    for(int row = 0; row < result_rows; ++row)
    {
      for(int item = 0; item < 45; ++item)
        EXPECT_EQ(results[row * 45 + item], expected_results[item]);
    }

    cudaFree(input);
    cudaFree(second);
    cudaFree(output);
    cudaFree(values);
    cudaFree(sequence);
    cudaFree(results);
    cudaFree(scratch);
  }

  bool has_cuda_device()
  {
    int device_count = 0;
    return cudaGetDeviceCount(&device_count) == cudaSuccess &&
           device_count > 0;
  }

  void verify_scan_output(const int* input, const int* output, int count)
  {
    std::vector<int> expected(static_cast<std::size_t>(6 * count));
    int inclusive_sum = 0;
    int inclusive_product = 1;
    for(int index = 0; index < count; ++index)
    {
      inclusive_sum += input[index];
      inclusive_product *= input[index];
      expected[index] = inclusive_sum;
      expected[count + index] = 10 + inclusive_sum;
      expected[2 * count + index] = inclusive_product;
      expected[3 * count + index] = 10 * inclusive_product;
    }
    int exclusive_sum = 0;
    int exclusive_product = 1;
    for(int index = 0; index < count; ++index)
    {
      expected[4 * count + index] = 10 + exclusive_sum;
      expected[5 * count + index] = 10 * exclusive_product;
      exclusive_sum += input[index];
      exclusive_product *= input[index];
    }
    for(int item = 0; item < 6 * count; ++item)
      EXPECT_EQ(output[item], expected[item]) << "output index " << item;
  }

  template<class Launch>
  void run_scan_test(int count, Launch launch)
  {
    int* input = nullptr;
    int* output = nullptr;
    unsigned long long* scratch = nullptr;
    ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&input),
                                count * sizeof(int)),
              cudaSuccess);
    ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&output),
                                6 * count * sizeof(int)),
              cudaSuccess);
    ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&scratch), 4096),
              cudaSuccess);
    for(int index = 0; index < count; ++index)
      input[index] = index + 1;
    for(int index = 0; index < 6 * count; ++index)
      output[index] = -1;

    ASSERT_EQ(launch(input, output, scratch), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    verify_scan_output(input, output, count);

    cudaFree(input);
    cudaFree(output);
    cudaFree(scratch);
  }
}

TEST(DeviceAlgorithms, FullMatrixSingleThread)
{
  if(!has_cuda_device())
    GTEST_SKIP() << "no CUDA device";
  run_exercise(1, [](int* input, int* second, int* output, int* values,
                     int* sequence, int* results,
                     unsigned long long* scratch) {
    return cu_stl::launch<cu_stl::execution::block_scope>(
        exercise_kernel<single_thread_maker>, dim3(1), dim3(1), input, second,
        output, values, sequence, results, scratch);
  });
}

TEST(DeviceAlgorithms, FullMatrixBlock)
{
  if(!has_cuda_device())
    GTEST_SKIP() << "no CUDA device";
  run_exercise(64, [](int* input, int* second, int* output, int* values,
                      int* sequence, int* results,
                      unsigned long long* scratch) {
    return cu_stl::launch<cu_stl::execution::block_scope>(
        exercise_kernel<block_maker>, dim3(1), dim3(64), input, second,
        output, values, sequence, results, scratch);
  });
}

template<unsigned int Size>
void run_tile_matrix()
{
  run_exercise(static_cast<int>(Size),
               [](int* input, int* second, int* output, int* values,
                  int* sequence, int* results,
                  unsigned long long* scratch) {
    return cu_stl::launch<cu_stl::execution::tile_scope<Size>>(
        exercise_kernel<tile_maker<Size>>, dim3(1), dim3(64), input, second,
        output, values, sequence, results, scratch);
  });
}

TEST(DeviceAlgorithms, FullMatrixTileSizes)
{
  if(!has_cuda_device())
    GTEST_SKIP() << "no CUDA device";
  run_tile_matrix<1>();
  run_tile_matrix<2>();
  run_tile_matrix<4>();
  run_tile_matrix<8>();
  run_tile_matrix<16>();
  run_tile_matrix<32>();
}

TEST(DeviceAlgorithms, FullMatrixCoalesced)
{
  if(!has_cuda_device())
    GTEST_SKIP() << "no CUDA device";
  run_exercise(32, [](int* input, int* second, int* output, int* values,
                      int* sequence, int* results,
                      unsigned long long* scratch) {
    return cu_stl::launch<cu_stl::execution::coalesced_scope>(
        exercise_kernel<coalesced_maker>, dim3(1), dim3(32), input, second,
        output, values, sequence, results, scratch);
  });
}

TEST(DeviceAlgorithms, FullMatrixGrid)
{
  if(!has_cuda_device())
    GTEST_SKIP() << "no CUDA device";
  if(!cooperative_launch_supported())
    GTEST_SKIP() << "cooperative launch is not supported";
  run_exercise(128, [](int* input, int* second, int* output, int* values,
                       int* sequence, int* results,
                       unsigned long long* scratch) {
    return cu_stl::launch<cu_stl::execution::grid_scope>(
        exercise_kernel<grid_maker>, dim3(2), dim3(64), input, second, output,
        values, sequence, results, scratch);
  });
}


namespace
{
  template<class Launch>
  void run_compaction(int result_rows, Launch launch)
  {
    constexpr std::size_t scratch_bytes = 4096;
    int* copy_input = nullptr;
    int* copy_output = nullptr;
    int* remove_if_input = nullptr;
    int* remove_input = nullptr;
    int* results = nullptr;
    void* scratch = nullptr;
    ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&copy_input),
                                6 * sizeof(int)),
              cudaSuccess);
    ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&copy_output),
                                6 * sizeof(int)),
              cudaSuccess);
    ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&remove_if_input),
                                6 * sizeof(int)),
              cudaSuccess);
    ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&remove_input),
                                5 * sizeof(int)),
              cudaSuccess);
    ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&results),
                                result_rows * 7 * sizeof(int)),
              cudaSuccess);
    ASSERT_EQ(cudaMallocManaged(&scratch, scratch_bytes), cudaSuccess);
    for(int index = 0; index < 6; ++index)
    {
      copy_input[index] = index + 1;
      copy_output[index] = -1;
      remove_if_input[index] = index + 1;
    }
    const int remove_values[5] = {1, 2, 3, 2, 4};
    for(int index = 0; index < 5; ++index)
      remove_input[index] = remove_values[index];
    for(int index = 0; index < result_rows * 7; ++index)
      results[index] = -1;

    const cudaError_t launch_error =
        launch(copy_input, copy_output, remove_if_input, remove_input,
               results, scratch, scratch_bytes);
    ASSERT_EQ(launch_error, cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const int expected_copy[3] = {2, 4, 6};
    const int expected_remove_if[3] = {1, 3, 5};
    const int expected_remove[3] = {1, 3, 4};
    for(int index = 0; index < 3; ++index)
    {
      EXPECT_EQ(copy_output[index], expected_copy[index]);
      EXPECT_EQ(remove_if_input[index], expected_remove_if[index]);
      EXPECT_EQ(remove_input[index], expected_remove[index]);
    }
    for(int row = 0; row < result_rows; ++row)
    {
      for(int item = 0; item < 7; ++item)
        EXPECT_EQ(results[row * 7 + item], 1);
    }

    cudaFree(copy_input);
    cudaFree(copy_output);
    cudaFree(remove_if_input);
    cudaFree(remove_input);
    cudaFree(results);
    cudaFree(scratch);
  }
}

TEST(DeviceAlgorithms, CompactionMatrixSingleThread)
{
  if(!has_cuda_device())
    GTEST_SKIP() << "no CUDA device";
  run_compaction(1, [](int* copy_input, int* copy_output, int* remove_if_input,
                       int* remove_input, int* results, void* scratch,
                       std::size_t scratch_bytes) {
    return cu_stl::launch<cu_stl::execution::block_scope>(
        compaction_kernel<single_thread_maker>, dim3(1), dim3(1), copy_input,
        copy_output, remove_if_input, remove_input, results, scratch,
        scratch_bytes);
  });
}

TEST(DeviceAlgorithms, CompactionMatrixBlock)
{
  if(!has_cuda_device())
    GTEST_SKIP() << "no CUDA device";
  run_compaction(64, [](int* copy_input, int* copy_output, int* remove_if_input,
                        int* remove_input, int* results, void* scratch,
                        std::size_t scratch_bytes) {
    return cu_stl::launch<cu_stl::execution::block_scope>(
        compaction_kernel<block_maker>, dim3(1), dim3(64), copy_input,
        copy_output, remove_if_input, remove_input, results, scratch,
        scratch_bytes);
  });
}

template<unsigned int Size>
void run_tile_compaction_matrix()
{
  run_compaction(static_cast<int>(Size),
                 [](int* copy_input, int* copy_output, int* remove_if_input,
                    int* remove_input, int* results, void* scratch,
                    std::size_t scratch_bytes) {
    return cu_stl::launch<cu_stl::execution::tile_scope<Size>>(
        compaction_kernel<tile_maker<Size>>, dim3(1), dim3(64), copy_input,
        copy_output, remove_if_input, remove_input, results, scratch,
        scratch_bytes);
  });
}

TEST(DeviceAlgorithms, CompactionMatrixTileSizes)
{
  if(!has_cuda_device())
    GTEST_SKIP() << "no CUDA device";
  run_tile_compaction_matrix<1>();
  run_tile_compaction_matrix<2>();
  run_tile_compaction_matrix<4>();
  run_tile_compaction_matrix<8>();
  run_tile_compaction_matrix<16>();
  run_tile_compaction_matrix<32>();
}

TEST(DeviceAlgorithms, CompactionMatrixCoalesced)
{
  if(!has_cuda_device())
    GTEST_SKIP() << "no CUDA device";
  run_compaction(32, [](int* copy_input, int* copy_output, int* remove_if_input,
                        int* remove_input, int* results, void* scratch,
                        std::size_t scratch_bytes) {
    return cu_stl::launch<cu_stl::execution::coalesced_scope>(
        compaction_kernel<coalesced_maker>, dim3(1), dim3(32), copy_input,
        copy_output, remove_if_input, remove_input, results, scratch,
        scratch_bytes);
  });
}

TEST(DeviceAlgorithms, CompactionMatrixGrid)
{
  if(!has_cuda_device())
    GTEST_SKIP() << "no CUDA device";
  if(!cooperative_launch_supported())
    GTEST_SKIP() << "cooperative launch is not supported";
  run_compaction(128, [](int* copy_input, int* copy_output, int* remove_if_input,
                         int* remove_input, int* results, void* scratch,
                         std::size_t scratch_bytes) {
    return cu_stl::launch<cu_stl::execution::grid_scope>(
        compaction_kernel<grid_maker>, dim3(2), dim3(64), copy_input,
        copy_output, remove_if_input, remove_input, results, scratch,
        scratch_bytes);
  });
}


namespace
{
  template<class Launch>
  void run_sort(int, Launch launch)
  {
    constexpr std::size_t scratch_bytes = 4096;
    int* sort_values = nullptr;
    stable_item* stable_values = nullptr;
    int* partial_values = nullptr;
    void* scratch = nullptr;
    ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&sort_values),
                                8 * sizeof(int)),
              cudaSuccess);
    ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&stable_values),
                                8 * sizeof(stable_item)),
              cudaSuccess);
    ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&partial_values),
                                5 * sizeof(int)),
              cudaSuccess);
    ASSERT_EQ(cudaMallocManaged(&scratch, scratch_bytes), cudaSuccess);
    const int sort_input[8] = {5, 1, 4, 2, 3, 2, 5, 1};
    for(int index = 0; index < 8; ++index)
      sort_values[index] = sort_input[index];
    const stable_item stable_input[8] = {
        {2, 0}, {1, 1}, {2, 2}, {1, 3}, {3, 4}, {2, 5}, {1, 6}, {3, 7}};
    for(int index = 0; index < 8; ++index)
      stable_values[index] = stable_input[index];
    const int partial_input[5] = {5, 1, 4, 2, 3};
    for(int index = 0; index < 5; ++index)
      partial_values[index] = partial_input[index];

    const cudaError_t launch_error =
        launch(sort_values, stable_values, partial_values, scratch,
               scratch_bytes);
    ASSERT_EQ(launch_error, cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const int expected_sort[8] = {1, 1, 2, 2, 3, 4, 5, 5};
    for(int index = 0; index < 8; ++index)
      EXPECT_EQ(sort_values[index], expected_sort[index]);
    const int expected_keys[8] = {1, 1, 1, 2, 2, 2, 3, 3};
    const int expected_originals[8] = {1, 3, 6, 0, 2, 5, 4, 7};
    for(int index = 0; index < 8; ++index)
    {
      EXPECT_EQ(stable_values[index].key, expected_keys[index]);
      EXPECT_EQ(stable_values[index].original, expected_originals[index]);
    }
    const int expected_partial[3] = {1, 2, 3};
    for(int index = 0; index < 3; ++index)
      EXPECT_EQ(partial_values[index], expected_partial[index]);

    cudaFree(sort_values);
    cudaFree(stable_values);
    cudaFree(partial_values);
    cudaFree(scratch);
  }
}

TEST(DeviceAlgorithms, SortMatrixSingleThread)
{
  if(!has_cuda_device())
    GTEST_SKIP() << "no CUDA device";
  run_sort(1, [](int* sort_values, stable_item* stable_values,
                 int* partial_values, void* scratch,
                 std::size_t scratch_bytes) {
    return cu_stl::launch<cu_stl::execution::block_scope>(
        sort_kernel<single_thread_maker>, dim3(1), dim3(1), sort_values,
        stable_values, partial_values, scratch, scratch_bytes);
  });
}

TEST(DeviceAlgorithms, SortMatrixBlock)
{
  if(!has_cuda_device())
    GTEST_SKIP() << "no CUDA device";
  run_sort(64, [](int* sort_values, stable_item* stable_values,
                  int* partial_values, void* scratch,
                  std::size_t scratch_bytes) {
    return cu_stl::launch<cu_stl::execution::block_scope>(
        sort_kernel<block_maker>, dim3(1), dim3(64), sort_values,
        stable_values, partial_values, scratch, scratch_bytes);
  });
}

template<unsigned int Size>
void run_tile_sort_matrix()
{
  run_sort(static_cast<int>(Size),
           [](int* sort_values, stable_item* stable_values,
              int* partial_values, void* scratch, std::size_t scratch_bytes) {
    return cu_stl::launch<cu_stl::execution::tile_scope<Size>>(
        sort_kernel<tile_maker<Size>>, dim3(1), dim3(64), sort_values,
        stable_values, partial_values, scratch, scratch_bytes);
  });
}

TEST(DeviceAlgorithms, SortMatrixTileSizes)
{
  if(!has_cuda_device())
    GTEST_SKIP() << "no CUDA device";
  run_tile_sort_matrix<1>();
  run_tile_sort_matrix<2>();
  run_tile_sort_matrix<4>();
  run_tile_sort_matrix<8>();
  run_tile_sort_matrix<16>();
  run_tile_sort_matrix<32>();
}

TEST(DeviceAlgorithms, SortMatrixCoalesced)
{
  if(!has_cuda_device())
    GTEST_SKIP() << "no CUDA device";
  run_sort(32, [](int* sort_values, stable_item* stable_values,
                  int* partial_values, void* scratch,
                  std::size_t scratch_bytes) {
    return cu_stl::launch<cu_stl::execution::coalesced_scope>(
        sort_kernel<coalesced_maker>, dim3(1), dim3(32), sort_values,
        stable_values, partial_values, scratch, scratch_bytes);
  });
}

TEST(DeviceAlgorithms, SortMatrixGrid)
{
  if(!has_cuda_device())
    GTEST_SKIP() << "no CUDA device";
  if(!cooperative_launch_supported())
    GTEST_SKIP() << "cooperative launch is not supported";
  run_sort(128, [](int* sort_values, stable_item* stable_values,
                   int* partial_values, void* scratch,
                   std::size_t scratch_bytes) {
    return cu_stl::launch<cu_stl::execution::grid_scope>(
        sort_kernel<grid_maker>, dim3(2), dim3(64), sort_values,
        stable_values, partial_values, scratch, scratch_bytes);
  });
}


TEST(DeviceAlgorithms, ElementQueryEdgeCases)
{
  if(!has_cuda_device())
    GTEST_SKIP() << "no CUDA device";
  int* ties = nullptr;
  int* results = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&ties),
                              5 * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&results),
                              9 * sizeof(int)),
            cudaSuccess);
  const int tie_values[5] = {2, 1, 1, 2, 1};
  for(int index = 0; index < 5; ++index)
    ties[index] = tie_values[index];
  for(int index = 0; index < 9; ++index)
    results[index] = -1;

  ASSERT_EQ(cu_stl::launch<cu_stl::execution::block_scope>(
                element_query_edge_kernel, dim3(1), dim3(32), ties, results),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  for(int index = 0; index < 9; ++index)
    EXPECT_EQ(results[index], 1);

  cudaFree(ties);
  cudaFree(results);
}


TEST(DeviceAlgorithms, ForwardIteratorCoverage)
{
  if(!has_cuda_device())
    GTEST_SKIP() << "no CUDA device";
  constexpr std::size_t scratch_bytes = 4096;
  int* mutate = nullptr;
  int* copy_output = nullptr;
  int* ordered = nullptr;
  int* other = nullptr;
  int* compact_input = nullptr;
  int* compact_output = nullptr;
  int* sequence = nullptr;
  int* binary_output = nullptr;
  int* mutating = nullptr;
  int* results = nullptr;
  void* scratch = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&mutate),
                              8 * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&copy_output),
                              8 * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&ordered),
                              5 * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&other),
                              5 * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&compact_input),
                              6 * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&compact_output),
                              6 * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&sequence),
                              8 * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&binary_output),
                              3 * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&mutating),
                              4 * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&results),
                              31 * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(&scratch, scratch_bytes), cudaSuccess);

  for(int index = 0; index < 8; ++index)
  {
    mutate[index] = index;
    copy_output[index] = -1;
    sequence[index] = -1;
  }
  for(int index = 0; index < 5; ++index)
  {
    ordered[index] = index + 1;
    other[index] = index == 2 ? 9 : index + 1;
  }
  for(int index = 0; index < 6; ++index)
  {
    compact_input[index] = index + 1;
    compact_output[index] = -1;
  }
  for(int index = 0; index < 3; ++index)
    binary_output[index] = -1;
  const int mutating_input[4] = {5, 4, 5, 3};
  for(int index = 0; index < 4; ++index)
    mutating[index] = mutating_input[index];
  for(int index = 0; index < 31; ++index)
    results[index] = -1;

  ASSERT_EQ(cu_stl::launch<cu_stl::execution::block_scope>(
                forward_iterator_kernel, dim3(1), dim3(32), mutate,
                copy_output, ordered, other, compact_input, compact_output,
                sequence, binary_output, mutating, results, scratch,
                scratch_bytes),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  const int expected_mutate[8] = {1, 2, 3, 4, 5, 6, 7, 8};
  for(int index = 0; index < 8; ++index)
    EXPECT_EQ(mutate[index], expected_mutate[index]);
  const int expected_copy[8] = {7, 7, 99, 99, 7, 2, 1, 2};
  for(int index = 0; index < 8; ++index)
    EXPECT_EQ(copy_output[index], expected_copy[index]);
  const int expected_binary[3] = {2, 4, 6};
  for(int index = 0; index < 3; ++index)
    EXPECT_EQ(binary_output[index], expected_binary[index]);
  const int expected_mutating[4] = {9, 0, 7, 7};
  for(int index = 0; index < 4; ++index)
    EXPECT_EQ(mutating[index], expected_mutating[index]);
  for(int index = 0; index < 8; ++index)
    EXPECT_EQ(sequence[index], index + 10);
  const int expected_compact_output[3] = {2, 4, 6};
  for(int index = 0; index < 3; ++index)
    EXPECT_EQ(compact_output[index], expected_compact_output[index]);
  const int expected_compact_input[2] = {1, 5};
  for(int index = 0; index < 2; ++index)
    EXPECT_EQ(compact_input[index], expected_compact_input[index]);
  for(int index = 0; index < 31; ++index)
    EXPECT_EQ(results[index], 1) << "check index " << index;

  cudaFree(mutate);
  cudaFree(copy_output);
  cudaFree(ordered);
  cudaFree(other);
  cudaFree(compact_input);
  cudaFree(compact_output);
  cudaFree(sequence);
  cudaFree(binary_output);
  cudaFree(mutating);
  cudaFree(results);
  cudaFree(scratch);
}


TEST(DeviceAlgorithms, BidirectionalReverseCoverage)
{
  if(!has_cuda_device())
    GTEST_SKIP() << "no CUDA device";
  int* values = nullptr;
  int* results = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&values),
                              7 * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&results),
                              sizeof(int)),
            cudaSuccess);
  for(int index = 0; index < 7; ++index)
    values[index] = index + 1;
  results[0] = -1;

  ASSERT_EQ(cu_stl::launch<cu_stl::execution::block_scope>(
                bidirectional_reverse_kernel, dim3(1), dim3(32), values,
                results),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  for(int index = 0; index < 7; ++index)
    EXPECT_EQ(values[index], 7 - index);
  EXPECT_EQ(results[0], 1);

  cudaFree(values);
  cudaFree(results);
}

TEST(DeviceAlgorithms, DeviceContainerIterators)
{
  if(!has_cuda_device())
    GTEST_SKIP() << "no CUDA device";
  auto* forward_values = new cu_stl::forward_list<int>();
  auto* list_values = new cu_stl::list<int>();
  forward_values->push_front(3);
  forward_values->push_front(2);
  forward_values->push_front(1);
  for(int value = 1; value <= 4; ++value)
    list_values->push_back(value);

  int* results = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&results),
                              4 * sizeof(int)),
            cudaSuccess);
  for(int index = 0; index < 4; ++index)
    results[index] = -1;

  ASSERT_EQ(cu_stl::launch<cu_stl::execution::block_scope>(
                container_iterator_kernel, dim3(1), dim3(32), forward_values,
                list_values, results),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  for(int index = 0; index < 4; ++index)
    EXPECT_EQ(results[index], 1) << "check index " << index;

  int expected_value = 4;
  for(int value : *list_values)
    EXPECT_EQ(value, expected_value--);
  int expected_forward = 1;
  for(int value : *forward_values)
    EXPECT_EQ(value, expected_forward++);

  delete forward_values;
  delete list_values;
  cudaFree(results);
}


TEST(DeviceAlgorithms, NumericScanSingleThread)
{
  if(!has_cuda_device())
    GTEST_SKIP() << "no CUDA device";
  constexpr int count = 9;
  run_scan_test(count,
                [count](int* input, int* output, unsigned long long*) {
                  scan_single_thread_kernel<<<1, 1>>>(input, output, count);
                  return cudaGetLastError();
                });
}

TEST(DeviceAlgorithms, NumericScanBlockScopes)
{
  if(!has_cuda_device())
    GTEST_SKIP() << "no CUDA device";
  constexpr int count = 9;
  for(int block_size : {1, 4, 32, 40, 64})
  {
    SCOPED_TRACE(block_size);
    run_scan_test(count,
                  [block_size, count](int* input, int* output,
                                      unsigned long long*) {
                    scan_block_kernel<<<1, block_size>>>(input, output,
                                                         count);
                    return cudaGetLastError();
                  });
  }
}

TEST(DeviceAlgorithms, NumericScanTileScopes)
{
  if(!has_cuda_device())
    GTEST_SKIP() << "no CUDA device";
  constexpr int count = 9;
  run_scan_test(count, [count](int* input, int* output,
                               unsigned long long*) {
    scan_tile_kernel<1><<<1, 64>>>(input, output, count);
    return cudaGetLastError();
  });
  run_scan_test(count, [count](int* input, int* output,
                               unsigned long long*) {
    scan_tile_kernel<2><<<1, 64>>>(input, output, count);
    return cudaGetLastError();
  });
  run_scan_test(count, [count](int* input, int* output,
                               unsigned long long*) {
    scan_tile_kernel<4><<<1, 64>>>(input, output, count);
    return cudaGetLastError();
  });
  run_scan_test(count, [count](int* input, int* output,
                               unsigned long long*) {
    scan_tile_kernel<8><<<1, 64>>>(input, output, count);
    return cudaGetLastError();
  });
  run_scan_test(count, [count](int* input, int* output,
                               unsigned long long*) {
    scan_tile_kernel<16><<<1, 64>>>(input, output, count);
    return cudaGetLastError();
  });
  run_scan_test(count, [count](int* input, int* output,
                               unsigned long long*) {
    scan_tile_kernel<32><<<1, 64>>>(input, output, count);
    return cudaGetLastError();
  });
}

TEST(DeviceAlgorithms, NumericScanCoalescedScopes)
{
  if(!has_cuda_device())
    GTEST_SKIP() << "no CUDA device";
  constexpr int count = 9;
  for(int block_size : {16, 32})
  {
    SCOPED_TRACE(block_size);
    run_scan_test(count,
                  [block_size, count](int* input, int* output,
                                      unsigned long long*) {
                    scan_coalesced_kernel<<<1, block_size>>>(input, output,
                                                             count);
                    return cudaGetLastError();
                  });
  }
}

TEST(DeviceAlgorithms, NumericScanGridScopes)
{
  if(!has_cuda_device())
    GTEST_SKIP() << "no CUDA device";
  if(!cooperative_launch_supported())
    GTEST_SKIP() << "cooperative launch is not supported";
  constexpr int count = 9;
  for(int block_size : {40, 64})
  {
    SCOPED_TRACE(block_size);
    run_scan_test(count,
                  [block_size, count](int* input, int* output,
                                      unsigned long long* scratch) {
                    return cu_stl::launch<cu_stl::execution::grid_scope>(
                        scan_grid_kernel, dim3(2), dim3(block_size), input,
                        output, count, scratch);
                  });
  }
}

TEST(DeviceAlgorithms, NumericScanSerialPartialSum)
{
  if(!has_cuda_device())
    GTEST_SKIP() << "no CUDA device";
  constexpr int count = 9;
  int* input = nullptr;
  int* output = nullptr;
  int* inplace = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&input),
                              count * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&output),
                              2 * count * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&inplace),
                              count * sizeof(int)),
            cudaSuccess);
  for(int index = 0; index < count; ++index)
    input[index] = index + 1;
  for(int index = 0; index < 2 * count; ++index)
    output[index] = -1;

  partial_sum_device_kernel<<<1, 1>>>(input, output, inplace, count);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  const int expected[9] = {1, 3, 6, 10, 15, 21, 28, 36, 45};
  const int expected_subtract[9] = {1, -1, -4, -8, -13, -19, -26, -34, -43};
  for(int index = 0; index < count; ++index)
  {
    EXPECT_EQ(output[index], expected[index]);
    EXPECT_EQ(output[count + index], expected_subtract[index]);
    EXPECT_EQ(inplace[index], expected[index]);
  }

  cudaFree(input);
  cudaFree(output);
  cudaFree(inplace);
}


TEST(DeviceAlgorithms, NumericSerialDeviceOperations)
{
  if(!has_cuda_device())
    GTEST_SKIP() << "no CUDA device";
  constexpr int count = 9;
  int* input = nullptr;
  int* output = nullptr;
  int* inplace = nullptr;
  int* results = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&input),
                              count * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&output),
                              2 * count * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&inplace),
                              count * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&results),
                              2 * sizeof(int)),
            cudaSuccess);
  for(int index = 0; index < count; ++index)
    input[index] = index + 1;

  serial_numeric_device_kernel<<<1, 1>>>(
      input, output, inplace, count, results);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  EXPECT_EQ(results[0], 45);
  EXPECT_EQ(results[1], 362880);
  EXPECT_EQ(output[0], 1);
  for(int index = 1; index < count; ++index)
  {
    EXPECT_EQ(output[index], 1);
    EXPECT_EQ(output[count + index], (index + 1) * index);
    EXPECT_EQ(inplace[index], 1);
  }
  EXPECT_EQ(inplace[0], 1);

  cudaFree(input);
  cudaFree(output);
  cudaFree(inplace);
  cudaFree(results);
}


TEST(DeviceAlgorithms, SerialSimpleAlgorithms)
{
  if(!has_cuda_device())
    GTEST_SKIP() << "no CUDA device";
  int* source = nullptr;
  int* results = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&source),
                              3 * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&results),
                              19 * sizeof(int)),
            cudaSuccess);
  source[0] = 1;
  source[1] = 2;
  source[2] = 3;

  serial_simple_algorithms_kernel<<<1, 1>>>(source, results);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  const int expected[19] = {3, 3, 7, 1, 2, 3, 3, 2, 1, 2, 3, 1, 2,
                            1, 3, 1, 0, 0, 6};
  for(int index = 0; index < 19; ++index)
    EXPECT_EQ(results[index], expected[index]) << "result index " << index;

  cudaFree(source);
  cudaFree(results);
}


TEST(DeviceAlgorithms, SerialSecondAlgorithms)
{
  if(!has_cuda_device())
    GTEST_SKIP() << "no CUDA device";
  int* results = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&results),
                              31 * sizeof(int)),
            cudaSuccess);

  serial_second_algorithms_kernel<<<1, 1>>>(results);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  const int expected[31] = {3, 1, 2, 3, 3, 1, 2, 3, 2, 2, 4, 2, 2, 4, 1, 3, 5,
                            3, 3, 4, 5, 1, 2, 5, 5, 1, 2, 3, 4, 3, 1};
  for(int index = 0; index < 31; ++index)
    EXPECT_EQ(results[index], expected[index]) << "result index " << index;

  cudaFree(results);
}


TEST(DeviceAlgorithms, SerialMergeSetPermutationAlgorithms)
{
  if(!has_cuda_device())
    GTEST_SKIP() << "no CUDA device";
  int* results = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&results),
                              43 * sizeof(int)),
            cudaSuccess);

  serial_merge_set_permutation_kernel<<<1, 1>>>(results);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  const int expected[43] = {6, 1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6, 1, 0,
                            4, 1, 4, 2, 2, 3, 1, 1, 2, 1, 4, 1, 1, 3, 2,
                            1, 1, 2, 3, 0, 3, 2, 1, 1, 2, 3, 4, 5};
  for(int index = 0; index < 43; ++index)
    EXPECT_EQ(results[index], expected[index]) << "result index " << index;

  cudaFree(results);
}


TEST(DeviceAlgorithms, SerialClassicAlgorithms)
{
  if(!has_cuda_device())
    GTEST_SKIP() << "no CUDA device";
  int* results = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&results),
                              36 * sizeof(int)),
            cudaSuccess);

  serial_classic_algorithms_kernel<<<1, 1>>>(results);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  const int expected[36] = {3, 3, 4, 5, 2, 1, 2, 3, 1, 0, 1, 1, 0,
                            2, 3, 2, 1, 1, 0, 4, 1, 3, 1, 3, 2, 2, 3,
                            2, 2, 4, 9, 4, 8, 4, 3, 1};
  for(int index = 0; index < 36; ++index)
    EXPECT_EQ(results[index], expected[index]) << "result index " << index;

  cudaFree(results);
}


TEST(DeviceAlgorithms, GroupClassicAlgorithms)
{
  if(!has_cuda_device())
    GTEST_SKIP() << "no CUDA device";
  constexpr int count = 17;
  int* partitioned = nullptr;
  int* not_partitioned = nullptr;
  int* swap_a = nullptr;
  int* swap_b = nullptr;
  int* replace_source = nullptr;
  int* replace_output = nullptr;
  int* replace_if_output = nullptr;
  int* reverse_output = nullptr;
  int* results = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&partitioned),
                              6 * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&not_partitioned),
                              6 * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&swap_a),
                              4 * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&swap_b),
                              4 * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&replace_source),
                              4 * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&replace_output),
                              4 * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&replace_if_output),
                              4 * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&reverse_output),
                              4 * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&results),
                              count * sizeof(int)),
            cudaSuccess);
  const int expected[count] = {1, 0, 5, 8, 1, 4, 4, 1, 9, 4,
                               4, 1, 7, 7, 4, 4, 1};
  for(int block_size : {1, 4, 32, 40})
  {
    SCOPED_TRACE(block_size);
    const int partitioned_values[6] = {2, 4, 6, 1, 3, 5};
    const int not_partitioned_values[6] = {2, 1, 4, 3, 6, 5};
    const int swap_a_values[4] = {1, 2, 3, 4};
    const int swap_b_values[4] = {5, 6, 7, 8};
    const int replace_source_values[4] = {1, 2, 3, 4};
    for(int index = 0; index < 6; ++index)
    {
      partitioned[index] = partitioned_values[index];
      not_partitioned[index] = not_partitioned_values[index];
    }
    for(int index = 0; index < 4; ++index)
    {
      swap_a[index] = swap_a_values[index];
      swap_b[index] = swap_b_values[index];
      replace_source[index] = replace_source_values[index];
      replace_output[index] = 0;
      replace_if_output[index] = 0;
      reverse_output[index] = 0;
    }
    for(int index = 0; index < count; ++index)
      results[index] = -1;
    group_classic_algorithms_kernel<<<1, block_size>>>(
        partitioned, not_partitioned, swap_a, swap_b, replace_source,
        replace_output, replace_if_output, reverse_output, results);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    for(int index = 0; index < count; ++index)
      EXPECT_EQ(results[index], expected[index])
          << "result index " << index;
  }
  cudaFree(partitioned);
  cudaFree(not_partitioned);
  cudaFree(swap_a);
  cudaFree(swap_b);
  cudaFree(replace_source);
  cudaFree(replace_output);
  cudaFree(replace_if_output);
  cudaFree(reverse_output);
  cudaFree(results);
}

TEST(DeviceAlgorithms, GroupCompactionClassicAlgorithms)
{
  if(!has_cuda_device())
    GTEST_SKIP() << "no CUDA device";
  constexpr int result_count = 4;
  int* remove_input = nullptr;
  int* copy_input = nullptr;
  int* remove_copy_output = nullptr;
  int* remove_copy_if_output = nullptr;
  int* partition_true_output = nullptr;
  int* partition_false_output = nullptr;
  int* results = nullptr;
  void* scratch = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&remove_input),
                              5 * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&copy_input),
                              6 * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&remove_copy_output),
                              6 * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&remove_copy_if_output),
                              6 * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&partition_true_output),
                              6 * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&partition_false_output),
                              6 * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&results),
                              result_count * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(&scratch, 4096), cudaSuccess);
  const int remove_values[5] = {1, 2, 3, 2, 4};
  for(int index = 0; index < 5; ++index)
    remove_input[index] = remove_values[index];
  for(int index = 0; index < 6; ++index)
  {
    copy_input[index] = index + 1;
    remove_copy_output[index] = -1;
    remove_copy_if_output[index] = -1;
    partition_true_output[index] = -1;
    partition_false_output[index] = -1;
  }

  for(int block_size : {1, 4, 32, 40})
  {
    SCOPED_TRACE(block_size);
    for(int index = 0; index < result_count; ++index)
      results[index] = -1;
    group_compaction_classic_kernel<<<1, block_size>>>(
        remove_input, copy_input, remove_copy_output, remove_copy_if_output,
        partition_true_output, partition_false_output, results, scratch, 4096);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    for(int index = 0; index < result_count; ++index)
      EXPECT_EQ(results[index], 1) << "result index " << index;
    const int expected_remove_copy[3] = {1, 3, 4};
    const int expected_remove_copy_if[3] = {1, 3, 5};
    const int expected_partition_true[3] = {2, 4, 6};
    const int expected_partition_false[3] = {1, 3, 5};
    for(int index = 0; index < 3; ++index)
    {
      EXPECT_EQ(remove_copy_output[index], expected_remove_copy[index]);
      EXPECT_EQ(remove_copy_if_output[index], expected_remove_copy_if[index]);
      EXPECT_EQ(partition_true_output[index], expected_partition_true[index]);
      EXPECT_EQ(partition_false_output[index],
                expected_partition_false[index]);
    }
  }

  cudaFree(remove_input);
  cudaFree(copy_input);
  cudaFree(remove_copy_output);
  cudaFree(remove_copy_if_output);
  cudaFree(partition_true_output);
  cudaFree(partition_false_output);
  cudaFree(results);
  cudaFree(scratch);
}

TEST(DeviceAlgorithms, TransformNumericOperations)
{
  if(!has_cuda_device())
    GTEST_SKIP() << "no CUDA device";
  constexpr int count = 9;
  int* input = nullptr;
  int* output = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&input),
                              count * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&output),
                              (3 + 3 * count) * sizeof(int)),
            cudaSuccess);
  for(int index = 0; index < count; ++index)
    input[index] = index + 1;

  int expected_inclusive[count] = {};
  int expected_inclusive_init[count] = {};
  int expected_exclusive[count] = {};
  int inclusive = 0;
  int inclusive_init = 10;
  int exclusive = 10;
  for(int index = 0; index < count; ++index)
  {
    inclusive += (index + 1) * 2;
    expected_inclusive[index] = inclusive;
    inclusive_init += (index + 1) * 2;
    expected_inclusive_init[index] = inclusive_init;
    expected_exclusive[index] = exclusive;
    exclusive += (index + 1) * 2;
  }

  auto verify = [&](const char* label) {
    EXPECT_EQ(output[0], 100) << label;
    EXPECT_EQ(output[1], 285) << label;
    EXPECT_EQ(output[2], 285) << label;
    for(int index = 0; index < count; ++index)
    {
      EXPECT_EQ(output[3 + index], expected_inclusive[index])
          << label << " inclusive index " << index;
      EXPECT_EQ(output[3 + count + index], expected_inclusive_init[index])
          << label << " inclusive init index " << index;
      EXPECT_EQ(output[3 + 2 * count + index], expected_exclusive[index])
          << label << " exclusive index " << index;
    }
  };

  transform_numeric_single_thread_kernel<<<1, 1>>>(input, output, count);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  verify("single-thread");

  for(int block_size : {1, 4, 32})
  {
    SCOPED_TRACE(block_size);
    for(int index = 0; index < 3 + 3 * count; ++index)
      output[index] = -1;
    transform_numeric_block_kernel<<<1, block_size>>>(input, output, count);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    verify("block");
  }

  cudaFree(input);
  cudaFree(output);
}
