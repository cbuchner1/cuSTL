// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Header-structure checks. This file includes only standard-compatible cuSTL
// headers so a missing paired declaration is caught at compile time.

#include <cu_stl/algorithm>
#include <cu_stl/charconv>
#include <cu_stl/variant>
#include <cu_stl/map>
#include <cu_stl/numeric>
#include <cu_stl/optional>
#include <cu_stl/queue>
#include <cu_stl/ranges>
#include <cu_stl/set>
#include <cu_stl/span>
#include <cu_stl/unordered_map>
#include <cu_stl/unordered_set>

#include <gtest/gtest.h>

TEST(HeaderStructure, StandardHeadersExposeComponents)
{
  static_assert(sizeof(cu_stl::map<int, int>) > 0);
  static_assert(sizeof(cu_stl::multimap<int, int>) > 0);
  static_assert(sizeof(cu_stl::set<int>) > 0);
  static_assert(sizeof(cu_stl::multiset<int>) > 0);
  static_assert(sizeof(cu_stl::unordered_map<int, int>) > 0);
  static_assert(sizeof(cu_stl::unordered_multimap<int, int>) > 0);
  static_assert(sizeof(cu_stl::unordered_set<int>) > 0);
  static_assert(sizeof(cu_stl::unordered_multiset<int>) > 0);
  static_assert(sizeof(cu_stl::queue<int>) > 0);
  static_assert(sizeof(cu_stl::priority_queue<int>) > 0);
  static_assert(sizeof(cu_stl::optional<int>) > 0);
  static_assert(sizeof(cu_stl::to_chars_result) > 0);
  static_assert(sizeof(cu_stl::from_chars_result) > 0);
  static_assert(sizeof(cu_stl::variant<int, double>) > 0);
  static_assert(sizeof(cu_stl::span<int>) > 0);
  static_assert(cu_stl::dynamic_extent > 0);

  int values[4] = {0, 0, 0, 0};
  cu_stl::iota(values, values + 4, 1);
  EXPECT_EQ(cu_stl::accumulate(values, values + 4, 0), 10);
  EXPECT_EQ(cu_stl::min(4, 9), 4);
  EXPECT_EQ(cu_stl::max(4, 9), 9);
}
