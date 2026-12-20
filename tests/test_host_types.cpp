// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Host-only coverage for element lifetime, move/copy policies, exception
// cleanup, and comparator handling. These cases use host-only test types; the
// container implementation itself is the same code exercised on the device.

#include <cu_stl/array>
#include <cu_stl/charconv>
#include <cu_stl/variant>
#include <cu_stl/deque>
#include <cu_stl/functional>
#include <cu_stl/iterator>
#include <cu_stl/list>
#include <cu_stl/map>
#include <cu_stl/optional>
#include <cu_stl/priority_queue>
#include <cu_stl/queue>
#include <cu_stl/ranges>
#include <cu_stl/set>
#include <cu_stl/string>
#include <cu_stl/span>
#include <cu_stl/stack>
#include <cu_stl/vector>

#include <gtest/gtest.h>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

namespace
{
  struct tracked
  {
    static int live;

    tracked() : value(0) { ++live; }
    explicit tracked(int input) : value(input) { ++live; }
    tracked(const tracked& other) : value(other.value) { ++live; }
    tracked(tracked&& other) noexcept : value(other.value)
    {
      other.value = -1;
      ++live;
    }
    tracked& operator=(const tracked&) = default;
    tracked& operator=(tracked&& other) noexcept
    {
      value = other.value;
      other.value = -1;
      return *this;
    }
    ~tracked() { --live; }

    int value;
  };

  int tracked::live = 0;

  struct invoke_target
  {
    int value;

    int add(int input) const
    {
      return value + input;
    }
  };

  struct tracked_less
  {
    bool operator()(const tracked& lhs, const tracked& rhs) const
    {
      return lhs.value < rhs.value;
    }
  };

  struct greater_int
  {
    bool operator()(int lhs, int rhs) const
    {
      return lhs > rhs;
    }
  };

  struct throwing_value
  {
    static int live;
    static int copies_left;

    explicit throwing_value(int input = 0) : value(input) { ++live; }
    throwing_value(const throwing_value& other) : value(other.value)
    {
      if(copies_left == 0)
        throw std::runtime_error("copy budget exhausted");
      --copies_left;
      ++live;
    }
    throwing_value(throwing_value&& other) noexcept(false)
        : value(other.value)
    {
      if(copies_left == 0)
        throw std::runtime_error("move budget exhausted");
      --copies_left;
      other.value = -1;
      ++live;
    }
    ~throwing_value() { --live; }

    int value;
  };

  int throwing_value::live = 0;
  int throwing_value::copies_left = 0;

  struct move_only
  {
    explicit move_only(int input) : value(input) {}
    move_only(const move_only&) = delete;
    move_only(move_only&& other) noexcept : value(other.value)
    {
      other.value = -1;
    }
    move_only& operator=(const move_only&) = delete;
    move_only& operator=(move_only&& other) noexcept
    {
      value = other.value;
      other.value = -1;
      return *this;
    }

    int value;
  };

  struct copy_only
  {
    explicit copy_only(int input) : value(input) {}
    copy_only(const copy_only&) = default;
    copy_only(copy_only&&) = delete;
    copy_only& operator=(const copy_only&) = default;
    copy_only& operator=(copy_only&&) = delete;

    int value;
  };
} // namespace

TEST(HostTypes, VectorTrackedLifecycle)
{
  tracked::live = 0;
  {
    cu_stl::vector<tracked> values;
    values.emplace_back(1);
    values.push_back(tracked(2));
    values.emplace_back(3);
    values.reserve(16);
    values.insert(values.begin() + 1, tracked(9));
    values.emplace(values.begin() + 2, 8);
    values.erase(values.begin());
    values.pop_back();

    cu_stl::vector<tracked> copy(values);
    cu_stl::vector<tracked> assigned;
    assigned = copy;
    cu_stl::vector<tracked> moved(std::move(assigned));
    cu_stl::vector<tracked> move_assigned;
    move_assigned = std::move(moved);

    ASSERT_EQ(values.size(), 3u);
    EXPECT_EQ(values[0].value, 9);
    EXPECT_EQ(values[1].value, 8);
    EXPECT_EQ(values[2].value, 2);
    EXPECT_EQ(tracked::live, 9);
    values.clear();
    EXPECT_EQ(values.size(), 0u);
  }
  EXPECT_EQ(tracked::live, 0);
}

TEST(HostTypes, ListTrackedLifecycle)
{
  tracked::live = 0;
  {
    cu_stl::list<tracked> values;
    values.emplace_back(1);
    values.push_back(tracked(2));
    values.emplace_front(0);
    values.push_front(tracked(-1));
    values.emplace_back(3);

    auto position = values.begin();
    ++position;
    values.insert(position, tracked(100));
    auto erase_position = values.begin();
    ++erase_position;
    values.erase(erase_position);
    values.pop_front();
    values.pop_back();

    cu_stl::list<tracked> copy(values);
    cu_stl::list<tracked> assigned;
    assigned = copy;
    cu_stl::list<tracked> moved(std::move(assigned));
    cu_stl::list<tracked> move_assigned;
    move_assigned = std::move(moved);

    EXPECT_EQ(values.size(), 3u);
    copy.clear();
  }
  EXPECT_EQ(tracked::live, 0);
}

TEST(HostTypes, MapTrackedLifecycle)
{
  tracked::live = 0;
  {
    cu_stl::map<int, tracked> values;
    values.emplace(1, tracked(10));
    values.emplace(2, tracked(20));
    values[3] = tracked(30);
    EXPECT_EQ(values.at(1).value, 10);
    EXPECT_EQ(values.at(2).value, 20);

    cu_stl::map<int, tracked> copy(values);
    cu_stl::map<int, tracked> assigned;
    assigned = copy;
    cu_stl::map<int, tracked> moved(std::move(assigned));
    cu_stl::map<int, tracked> move_assigned;
    move_assigned = std::move(moved);
    values.erase(1);
    copy.clear();
  }
  EXPECT_EQ(tracked::live, 0);
}

TEST(HostTypes, SetTrackedLifecycle)
{
  tracked::live = 0;
  {
    cu_stl::set<tracked, tracked_less> values;
    values.insert(tracked(3));
    values.emplace(1);
    values.emplace(2);
    values.erase(tracked(2));

    cu_stl::set<tracked, tracked_less> copy(values);
    cu_stl::set<tracked, tracked_less> assigned;
    assigned = copy;
    cu_stl::set<tracked, tracked_less> moved(std::move(assigned));
    cu_stl::set<tracked, tracked_less> move_assigned;
    move_assigned = std::move(moved);
    copy.clear();
  }
  EXPECT_EQ(tracked::live, 0);
}

TEST(HostTypes, ArrayTrackedLifecycle)
{
  tracked::live = 0;
  {
    cu_stl::array<tracked, 3> values{tracked(1), tracked(2), tracked(3)};
    EXPECT_EQ(tracked::live, 3);

    cu_stl::array<tracked, 3> copy(values);
    EXPECT_EQ(tracked::live, 6);
    copy.fill(tracked(9));
    EXPECT_EQ(tracked::live, 6);

    cu_stl::array<tracked, 3> assigned;
    EXPECT_EQ(tracked::live, 9);
    assigned = copy;
    EXPECT_EQ(tracked::live, 9);

    cu_stl::array<tracked, 3> moved(std::move(assigned));
    EXPECT_EQ(tracked::live, 12);
    values.swap(copy);
    EXPECT_EQ(tracked::live, 12);
    EXPECT_EQ(values[0].value, 9);
    EXPECT_EQ(copy[0].value, 1);
  }
  EXPECT_EQ(tracked::live, 0);
}

TEST(HostTypes, DequeTrackedLifecycle)
{
  tracked::live = 0;
  {
    cu_stl::deque<tracked> values;
    values.emplace_back(1);
    values.emplace_front(0);
    values.emplace_back(2);
    EXPECT_EQ(tracked::live, 3);

    values.insert(values.begin() + 1, tracked(9));
    EXPECT_EQ(tracked::live, 4);
    values.erase(values.begin());
    EXPECT_EQ(tracked::live, 3);
    values.push_front(tracked(-1));
    EXPECT_EQ(tracked::live, 4);
    values.pop_back();
    EXPECT_EQ(tracked::live, 3);

    cu_stl::deque<tracked> copy(values);
    EXPECT_EQ(tracked::live, 6);
    cu_stl::deque<tracked> assigned;
    assigned = copy;
    EXPECT_EQ(tracked::live, 9);
    cu_stl::deque<tracked> moved(std::move(assigned));
    EXPECT_EQ(tracked::live, 9);
    cu_stl::deque<tracked> move_assigned;
    move_assigned = std::move(moved);
    EXPECT_EQ(tracked::live, 9);

    values.clear();
    EXPECT_EQ(tracked::live, 6);
    copy.clear();
    EXPECT_EQ(tracked::live, 3);
  }
  EXPECT_EQ(tracked::live, 0);
}

TEST(HostTypes, AdaptorTrackedLifecycle)
{
  tracked::live = 0;
  {
    cu_stl::stack<tracked> stack_values;
    stack_values.emplace(1);
    stack_values.push(tracked(2));
    stack_values.pop();
    EXPECT_EQ(tracked::live, 1);

    cu_stl::queue<tracked> queue_values;
    queue_values.emplace(3);
    queue_values.push(tracked(4));
    queue_values.pop();
    EXPECT_EQ(tracked::live, 2);

    cu_stl::stack<tracked> stack_copy(stack_values);
    cu_stl::queue<tracked> queue_copy(queue_values);
    EXPECT_EQ(tracked::live, 4);

    cu_stl::priority_queue<tracked, cu_stl::vector<tracked>, tracked_less>
        heap_values;
    heap_values.emplace(5);
    heap_values.push(tracked(6));
    EXPECT_EQ(tracked::live, 6);
    cu_stl::priority_queue<tracked, cu_stl::vector<tracked>, tracked_less>
        heap_copy(heap_values);
    EXPECT_EQ(tracked::live, 8);
    heap_copy.pop();
    stack_copy.pop();
    queue_copy.pop();
  }
  EXPECT_EQ(tracked::live, 0);
}

TEST(HostTypes, VectorMoveOnly)
{
  cu_stl::vector<move_only> values;
  values.push_back(move_only(1));
  values.emplace_back(2);
  values.reserve(8);
  values.insert(values.begin() + 1, move_only(3));
  ASSERT_EQ(values.size(), 3u);
  EXPECT_EQ(values[0].value, 1);
  EXPECT_EQ(values[1].value, 3);
  EXPECT_EQ(values[2].value, 2);

  values.erase(values.begin());
  EXPECT_EQ(values.size(), 2u);
  values.pop_back();
  ASSERT_EQ(values.size(), 1u);
  EXPECT_EQ(values[0].value, 3);
}

TEST(HostTypes, VectorCopyOnly)
{
  cu_stl::vector<copy_only> values;
  copy_only one(1);
  copy_only two(2);
  values.push_back(one);
  values.push_back(two);
  values.reserve(8);
  values.insert(values.begin(), one);
  ASSERT_EQ(values.size(), 3u);
  EXPECT_EQ(values[0].value, 1);
  EXPECT_EQ(values[1].value, 1);
  EXPECT_EQ(values[2].value, 2);

  values.erase(values.begin());
  values.emplace_back(3);
  ASSERT_EQ(values.size(), 3u);
  EXPECT_EQ(values[0].value, 1);
  EXPECT_EQ(values[1].value, 2);
  EXPECT_EQ(values[2].value, 3);
}

TEST(HostTypes, VectorExceptionSafety)
{
  throwing_value::live = 0;
  throwing_value::copies_left = 1000;
  {
    cu_stl::vector<throwing_value> values;
    values.emplace_back(1);
    values.emplace_back(2);
    values.emplace_back(3);
    const std::size_t capacity = values.capacity();

    throwing_value::copies_left = 1;
    EXPECT_THROW(values.reserve(capacity + 4), std::runtime_error);
    EXPECT_EQ(values.size(), 3u);
    EXPECT_EQ(values.capacity(), capacity);
    EXPECT_EQ(values[0].value, 1);
    EXPECT_EQ(values[1].value, 2);
    EXPECT_EQ(values[2].value, 3);
    EXPECT_EQ(throwing_value::live, 3);

    throwing_value::copies_left = 0;
    EXPECT_THROW(cu_stl::vector<throwing_value> copy(values),
                 std::runtime_error);
    EXPECT_EQ(throwing_value::live, 3);

    throwing_value::copies_left = 1000;
    values.reserve(capacity + 4);
    EXPECT_EQ(values.size(), 3u);
    EXPECT_EQ(throwing_value::live, 3);
  }
  EXPECT_EQ(throwing_value::live, 0);
}

TEST(HostTypes, MapExceptionSafety)
{
  throwing_value::live = 0;
  throwing_value::copies_left = 1000;
  {
    cu_stl::map<int, throwing_value> values;
    values.emplace(1, throwing_value(10));
    values.emplace(2, throwing_value(20));
    values.emplace(3, throwing_value(30));
    EXPECT_EQ(throwing_value::live, 3);

    throwing_value::copies_left = 0;
    using throwing_map = cu_stl::map<int, throwing_value>;
    EXPECT_THROW(throwing_map copy(values), std::runtime_error);
    EXPECT_EQ(throwing_value::live, 3);
    EXPECT_EQ(values.size(), 3u);
    EXPECT_EQ(values.at(1).value, 10);

    throwing_value::copies_left = 1000;
    cu_stl::map<int, throwing_value> copy(values);
    EXPECT_EQ(copy.size(), 3u);
    EXPECT_EQ(throwing_value::live, 6);
  }
  EXPECT_EQ(throwing_value::live, 0);
}

TEST(HostTypes, CustomComparators)
{
  cu_stl::map<int, int, greater_int> map_values;
  map_values[1] = 10;
  map_values[3] = 30;
  map_values[2] = 20;

  const int map_expected[] = {3, 2, 1};
  std::size_t index = 0;
  for(const auto& entry : map_values)
  {
    ASSERT_LT(index, 3u);
    EXPECT_EQ(entry.first, map_expected[index]);
    ++index;
  }
  EXPECT_EQ(index, 3u);

  cu_stl::set<int, greater_int> set_values;
  set_values.insert(1);
  set_values.insert(3);
  set_values.insert(2);

  index = 0;
  for(int value : set_values)
  {
    ASSERT_LT(index, 3u);
    EXPECT_EQ(value, map_expected[index]);
    ++index;
  }
  EXPECT_EQ(index, 3u);
}


TEST(HostTypes, OptionalLifecycle)
{
  const int live_before = tracked::live;
  {
    cu_stl::optional<tracked> empty;
    EXPECT_FALSE(empty.has_value());
    empty.emplace(5);
    EXPECT_TRUE(empty.has_value());
    EXPECT_EQ(empty->value, 5);
    EXPECT_EQ(tracked::live, live_before + 1);

    cu_stl::optional<tracked> copy = empty;
    EXPECT_TRUE(copy.has_value());
    EXPECT_EQ(copy->value, 5);
    EXPECT_EQ(tracked::live, live_before + 2);

    copy.reset();
    EXPECT_FALSE(copy.has_value());
    EXPECT_EQ(tracked::live, live_before + 1);
    copy = empty;
    EXPECT_TRUE(copy.has_value());
    EXPECT_EQ(tracked::live, live_before + 2);
    copy = cu_stl::nullopt;
    EXPECT_FALSE(copy.has_value());
    EXPECT_EQ(tracked::live, live_before + 1);
    empty = cu_stl::nullopt;
    EXPECT_EQ(tracked::live, live_before);
  }
  EXPECT_EQ(tracked::live, live_before);

  cu_stl::optional<int> empty_value;
  EXPECT_THROW(empty_value.value(), std::out_of_range);

  cu_stl::optional<int> value = cu_stl::make_optional(7);
  EXPECT_TRUE(value.has_value());
  EXPECT_EQ(*value, 7);
  EXPECT_EQ(value.value_or(9), 7);
  value.reset();
  EXPECT_FALSE(value.has_value());
  EXPECT_EQ(value.value_or(9), 9);
  EXPECT_TRUE(value == cu_stl::nullopt);
}


TEST(HostTypes, SpanView)
{
  int data[4] = {1, 2, 3, 4};
  cu_stl::span<int> view(data);
  EXPECT_EQ(view.size(), 4U);
  EXPECT_EQ(view.front(), 1);
  EXPECT_EQ(view.back(), 4);
  EXPECT_EQ(view[2], 3);
  EXPECT_FALSE(view.empty());

  cu_stl::span<int, 4> fixed(data);
  EXPECT_EQ(fixed.size(), 4U);
  EXPECT_EQ(fixed.data(), data);

  auto first = view.first(2);
  EXPECT_EQ(first.size(), 2U);
  EXPECT_EQ(first.back(), 2);
  auto last = view.last(2);
  EXPECT_EQ(last.size(), 2U);
  EXPECT_EQ(last.front(), 3);
  auto middle = view.subspan(1, 2);
  EXPECT_EQ(middle.size(), 2U);
  EXPECT_EQ(middle[0], 2);
  EXPECT_EQ(middle[1], 3);

  cu_stl::array<int, 3> values{5, 6, 7};
  cu_stl::span<int> from_array(values);
  EXPECT_EQ(from_array.size(), 3U);
  EXPECT_EQ(from_array[1], 6);

  const int const_data[] = {8, 9};
  cu_stl::span<const int> const_view(const_data);
  EXPECT_EQ(const_view.size(), 2U);
  EXPECT_EQ(const_view[0], 8);
}


TEST(HostTypes, InvokeFunctionAndNotFn)
{
  auto lambda = [](int value) { return value * 2; };
  EXPECT_EQ(cu_stl::invoke(lambda, 5), 10);
  EXPECT_EQ(cu_stl::invoke_r<long>(lambda, 5), 10L);

  invoke_target target{3};
  int (invoke_target::*method)(int) const = &invoke_target::add;
  EXPECT_EQ(cu_stl::invoke(method, target, 4), 7);
  int invoke_target::*member = &invoke_target::value;
  EXPECT_EQ(cu_stl::invoke(member, target), 3);
  cu_stl::invoke(member, cu_stl::ref(target)) = 8;
  EXPECT_EQ(target.value, 8);

  EXPECT_EQ(cu_stl::identity<int>{}(9), 9);

  auto negated = cu_stl::not_fn([](int value) { return value > 0; });
  EXPECT_TRUE(negated(-1));
  EXPECT_FALSE(negated(1));
}


TEST(HostTypes, RangesAndViews)
{
  int values[4] = {1, 2, 3, 4};
  auto all = cu_stl::ranges::views::all(values);
  EXPECT_EQ(cu_stl::ranges::size(all), 4U);
  EXPECT_FALSE(cu_stl::ranges::empty(all));
  EXPECT_EQ(cu_stl::ranges::distance(all.begin(), all.end()), 4);

  int total = 0;
  for(const int value : all)
    total += value;
  EXPECT_EQ(total, 10);

  int transformed_total = 0;
  auto transformed = cu_stl::ranges::views::transform(
      all, [](int value) { return value * 2; });
  for(const int value : transformed)
    transformed_total += value;
  EXPECT_EQ(transformed_total, 20);

  static_assert(cu_stl::ranges::range<int[4]>);
  static_assert(cu_stl::ranges::sized_range<int[4]>);
  static_assert(cu_stl::ranges::common_range<int[4]>);
  static_assert(cu_stl::ranges::input_range<int[4]>);
  static_assert(cu_stl::ranges::forward_range<int[4]>);
  static_assert(cu_stl::ranges::bidirectional_range<int[4]>);
  static_assert(cu_stl::ranges::random_access_range<int[4]>);
  static_assert(cu_stl::ranges::contiguous_range<int[4]>);
  static_assert(!cu_stl::ranges::view<int[4]>);
  static_assert(cu_stl::ranges::borrowed_range<int(&)[4]>);
  static_assert(cu_stl::ranges::viewable_range<int(&)[4]>);
  static_assert(cu_stl::ranges::view<decltype(all)>);
  static_assert(cu_stl::ranges::sized_range<decltype(all)>);
  static_assert(cu_stl::ranges::common_range<decltype(all)>);
  static_assert(cu_stl::ranges::contiguous_range<decltype(all)>);
  static_assert(cu_stl::ranges::borrowed_range<decltype(all)>);
  static_assert(cu_stl::ranges::viewable_range<decltype(all)>);
  static_assert(cu_stl::ranges::view<decltype(transformed)>);
  static_assert(cu_stl::ranges::common_range<decltype(transformed)>);
  static_assert(!cu_stl::ranges::sized_range<decltype(transformed)>);
  static_assert(cu_stl::is_same<
                cu_stl::ranges::range_value_t<decltype(all)>, int>::value);
  static_assert(cu_stl::is_same<
                cu_stl::ranges::range_reference_t<decltype(all)>, int&>::value);
  static_assert(cu_stl::is_same<
                cu_stl::ranges::range_difference_t<decltype(all)>,
                std::ptrdiff_t>::value);
  static_assert(cu_stl::is_same<
                cu_stl::ranges::range_size_t<decltype(all)>,
                std::size_t>::value);
  static_assert(!cu_stl::ranges::view<cu_stl::vector<int>>);
  static_assert(cu_stl::ranges::input_range<cu_stl::vector<int>>);
  static_assert(cu_stl::ranges::random_access_range<cu_stl::vector<int>>);
  static_assert(cu_stl::ranges::contiguous_range<cu_stl::vector<int>>);
  static_assert(cu_stl::ranges::common_range<cu_stl::vector<int>>);
  static_assert(cu_stl::ranges::output_range<cu_stl::vector<int>, int>);
  static_assert(cu_stl::ranges::sentinel_for<int*, int*>);
  static_assert(cu_stl::ranges::sized_sentinel_for<int*, int*>);
  static_assert(cu_stl::ranges::input_or_output_iterator<int*>);
  static_assert(cu_stl::ranges::view<decltype(
                cu_stl::ranges::views::iota(1, 5))>);
  static_assert(cu_stl::ranges::borrowed_range<decltype(
                cu_stl::ranges::views::iota(1, 5))>);

  int iota_total = 0;
  for(const int value : cu_stl::ranges::views::iota(1, 5))
    iota_total += value;
  EXPECT_EQ(iota_total, 10);

  int transformed_range_total = 0;
  for(const int value : cu_stl::ranges::views::transform(
          values, [](int value) { return value * 2; }))
    transformed_range_total += value;
  EXPECT_EQ(transformed_range_total, 20);

  auto is_even = [](int value) { return value % 2 == 0; };
  int filtered_total = 0;
  for(const int value : cu_stl::ranges::views::filter(values, is_even))
    filtered_total += value;
  EXPECT_EQ(filtered_total, 6);

  int filtered_view_total = 0;
  for(const int value :
      cu_stl::ranges::views::filter(all, is_even))
    filtered_view_total += value;
  EXPECT_EQ(filtered_view_total, 6);

  int taken_total = 0;
  for(const int value : cu_stl::ranges::views::take(values, 2))
    taken_total += value;
  EXPECT_EQ(taken_total, 3);

  int dropped_total = 0;
  for(const int value : cu_stl::ranges::views::drop(values, 1))
    dropped_total += value;
  EXPECT_EQ(dropped_total, 9);

  auto reversed = cu_stl::ranges::views::reverse(values);
  int reversed_total = 0;
  for(const int value : reversed)
    reversed_total += value;
  EXPECT_EQ(reversed_total, 10);
  EXPECT_EQ(*reversed.begin(), 4);

  int chained_total = 0;
  for(const int value : cu_stl::ranges::views::take(
          cu_stl::ranges::views::filter(values, is_even), 1))
    chained_total += value;
  EXPECT_EQ(chained_total, 2);

  int reverse_drop_total = 0;
  for(const int value : cu_stl::ranges::views::reverse(
          cu_stl::ranges::views::drop(values, 1)))
    reverse_drop_total += value;
  EXPECT_EQ(reverse_drop_total, 9);

  auto negative_take = cu_stl::ranges::views::take(values, -1);
  EXPECT_EQ(cu_stl::ranges::distance(
                negative_take.begin(), negative_take.end()), 0);

  int negative_drop_total = 0;
  for(const int value : cu_stl::ranges::views::drop(values, -1))
    negative_drop_total += value;
  EXPECT_EQ(negative_drop_total, 10);

  int all_taken_total = 0;
  for(const int value : cu_stl::ranges::views::take(values, 10))
    all_taken_total += value;
  EXPECT_EQ(all_taken_total, 10);

  const int const_values[4] = {1, 2, 3, 4};
  int const_filtered_total = 0;
  for(const int value :
      cu_stl::ranges::views::filter(const_values, is_even))
    const_filtered_total += value;
  EXPECT_EQ(const_filtered_total, 6);
}


TEST(HostTypes, Variant)
{
  cu_stl::variant<int, double, cu_stl::monostate> value;
  EXPECT_EQ(value.index(), 0U);
  EXPECT_TRUE(cu_stl::holds_alternative<int>(value));
  EXPECT_EQ(cu_stl::get<int>(value), 0);
  value = 7;
  EXPECT_EQ(cu_stl::get<int>(value), 7);
  value = 2.5;
  EXPECT_EQ(value.index(), 1U);
  EXPECT_TRUE(cu_stl::holds_alternative<double>(value));
  EXPECT_EQ(cu_stl::get<double>(value), 2.5);
  EXPECT_EQ(cu_stl::get_if<int>(&value), nullptr);
  ASSERT_NE(cu_stl::get_if<double>(&value), nullptr);
  EXPECT_EQ(*cu_stl::get_if<double>(&value), 2.5);

  cu_stl::variant<int, double> other(cu_stl::in_place_index<1>, 3.5);
  EXPECT_EQ(other.index(), 1U);
  EXPECT_EQ(cu_stl::get<1>(other), 3.5);
  other.emplace<0>(9);
  EXPECT_EQ(cu_stl::get<0>(other), 9);
  other.emplace<double>(4.5);
  EXPECT_EQ(cu_stl::get<double>(other), 4.5);

  cu_stl::variant<int, double> copy(other);
  EXPECT_EQ(copy.index(), 1U);
  EXPECT_EQ(cu_stl::get<double>(copy), 4.5);
  cu_stl::variant<int, double> assigned;
  assigned = copy;
  EXPECT_EQ(cu_stl::get<double>(assigned), 4.5);
  cu_stl::variant<int, double> moved(cu_stl::move(assigned));
  EXPECT_EQ(cu_stl::get<double>(moved), 4.5);

  cu_stl::variant<int, double> swapped;
  swapped.emplace<int>(10);
  moved.swap(swapped);
  EXPECT_EQ(cu_stl::get<int>(moved), 10);
  EXPECT_EQ(cu_stl::get<double>(swapped), 4.5);

  int visited = cu_stl::visit(
      [](const auto& alternative) {
        using alternative_type =
            cu_stl::remove_cvref_t<decltype(alternative)>;
        if constexpr(cu_stl::is_same<alternative_type, int>::value)
          return alternative;
        else
          return static_cast<int>(alternative * 10);
      },
      moved);
  EXPECT_EQ(visited, 10);
  const auto& const_swapped = swapped;
  int const_visited = cu_stl::visit(
      [](const auto& alternative) { return static_cast<int>(alternative); },
      const_swapped);
  EXPECT_EQ(const_visited, 4);

  static_assert(cu_stl::variant_size_v<decltype(value)> == 3);
  static_assert(cu_stl::is_same<
                cu_stl::variant_alternative_t<1, decltype(value)>,
                double>::value);

  cu_stl::variant<cu_stl::monostate, int> monostate_first;
  EXPECT_TRUE(cu_stl::holds_alternative<cu_stl::monostate>(monostate_first));
  monostate_first = 42;
  EXPECT_EQ(cu_stl::get<int>(monostate_first), 42);

  cu_stl::variant<int, cu_stl::string> text_value(
      cu_stl::in_place_type<cu_stl::string>, "hello");
  EXPECT_EQ(cu_stl::get<cu_stl::string>(text_value),
            cu_stl::string("hello"));
  text_value = 5;
  EXPECT_TRUE(cu_stl::holds_alternative<int>(text_value));
  text_value.emplace<cu_stl::string>("world");
  EXPECT_EQ(cu_stl::get<cu_stl::string>(text_value),
            cu_stl::string("world"));
  cu_stl::variant<int, cu_stl::string> text_copy(text_value);
  EXPECT_EQ(cu_stl::get<cu_stl::string>(text_copy),
            cu_stl::string("world"));
}

TEST(HostTypes, IntegerCharconv)
{
  char buffer[40] = {};
  auto to_result = cu_stl::to_chars(buffer, buffer + 40, 12345);
  EXPECT_EQ(to_result.ec, cu_stl::errc{});
  EXPECT_EQ(std::string(buffer, to_result.ptr), "12345");

  to_result = cu_stl::to_chars(buffer, buffer + 40, -255, 16);
  EXPECT_EQ(to_result.ec, cu_stl::errc{});
  EXPECT_EQ(std::string(buffer, to_result.ptr), "-ff");

  to_result = cu_stl::to_chars(buffer, buffer + 40, 255u, 2);
  EXPECT_EQ(to_result.ec, cu_stl::errc{});
  EXPECT_EQ(std::string(buffer, to_result.ptr), "11111111");

  to_result = cu_stl::to_chars(buffer, buffer + 40, 35, 36);
  EXPECT_EQ(to_result.ec, cu_stl::errc{});
  EXPECT_EQ(std::string(buffer, to_result.ptr), "z");

  to_result = cu_stl::to_chars(buffer, buffer + 2, 12345);
  EXPECT_EQ(to_result.ec, cu_stl::errc::value_too_large);
  EXPECT_EQ(to_result.ptr, buffer + 2);

  int value = 0;
  const char* input = "12345x";
  auto from_result = cu_stl::from_chars(input, input + 6, value);
  EXPECT_EQ(from_result.ec, cu_stl::errc{});
  EXPECT_EQ(from_result.ptr, input + 5);
  EXPECT_EQ(value, 12345);

  value = 0;
  from_result = cu_stl::from_chars(input, input + 6, value, 16);
  EXPECT_EQ(from_result.ec, cu_stl::errc{});
  EXPECT_EQ(value, 0x12345);
  EXPECT_EQ(from_result.ptr, input + 5);

  value = 0;
  const char* hex = "-ff";
  from_result = cu_stl::from_chars(hex, hex + 3, value, 16);
  EXPECT_EQ(from_result.ec, cu_stl::errc{});
  EXPECT_EQ(value, -255);

  value = 0;
  const char* minimum = "-2147483648";
  from_result = cu_stl::from_chars(minimum, minimum + 11, value);
  EXPECT_EQ(from_result.ec, cu_stl::errc{});
  EXPECT_EQ(value, -2147483647 - 1);

  value = 7;
  const char* overflow = "999999999999999999999";
  from_result = cu_stl::from_chars(overflow, overflow + 21, value);
  EXPECT_EQ(from_result.ec, cu_stl::errc::result_out_of_range);
  EXPECT_EQ(from_result.ptr, overflow + 21);
  EXPECT_EQ(value, 7);

  value = 7;
  const char* invalid = "abc";
  from_result = cu_stl::from_chars(invalid, invalid + 3, value);
  EXPECT_EQ(from_result.ec, cu_stl::errc::invalid_argument);
  EXPECT_EQ(from_result.ptr, invalid);
  EXPECT_EQ(value, 7);

  value = 7;
  const char* plus = "+12";
  from_result = cu_stl::from_chars(plus, plus + 3, value);
  EXPECT_EQ(from_result.ec, cu_stl::errc::invalid_argument);
  EXPECT_EQ(value, 7);
}


TEST(HostTypes, IteratorTraits)
{
  static_assert(
      cu_stl::is_same<cu_stl::iter_reference_t<int*>, int&>::value,
      "cu_stl::iter_reference_t");
  static_assert(cu_stl::is_same<std::iter_value_t<int*>, int>::value,
                "std::iter_value_t");
  static_assert(cu_stl::is_same<std::iter_difference_t<int*>,
                                std::ptrdiff_t>::value,
                "std::iter_difference_t");
  static_assert(
      cu_stl::is_same<std::iter_rvalue_reference_t<int*>, int&&>::value,
      "std::iter_rvalue_reference_t");

  int values[1] = {1};
  cu_stl::iter_reference_t<int*> reference = values[0];
  reference = 2;
  EXPECT_EQ(values[0], 2);
}
