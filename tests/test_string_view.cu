// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_stl/string>
#include <cu_stl/string_view>
#include <cu_stl/unordered_map>

#include <cu_managed/host.hpp>

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <stdexcept>

static_assert(cu_stl::is_trivially_copyable<cu_stl::string_view>::value,
              "cu_stl::string_view should remain trivially copyable");

namespace
{
  __global__ void string_view_kernel(int* output)
  {
    const char text[] = "device view";
    cu_stl::string_view view(text, 6);
    output[0] = static_cast<int>(view.size());
    output[1] = view[0] == 'd' ? 1 : 0;
    output[2] = view.find("view") == cu_stl::string_view::npos ? 0 : 1;
    output[3] = view == "device" ? 1 : 0;
    output[4] = static_cast<int>(view.substr(1, 3).size());
    cu_stl::string_view copy(view);
    output[5] = copy == "device" ? 1 : 0;
  }
}

TEST(StringView, Host)
{
  cu_stl::string owner("hello world");
  cu_stl::string_view view(owner);
  EXPECT_EQ(view.size(), 11u);
  EXPECT_EQ(view.length(), 11u);
  EXPECT_FALSE(view.empty());
  EXPECT_EQ(view.data(), owner.data());
  EXPECT_EQ(view.front(), 'h');
  EXPECT_EQ(view.back(), 'd');
  EXPECT_EQ(view[6], 'w');
  EXPECT_THROW(view.at(11), std::out_of_range);
  EXPECT_EQ(view.substr(6), cu_stl::string_view("world"));
  EXPECT_EQ(view.substr(6, 3), cu_stl::string_view("wor"));
  EXPECT_THROW(view.substr(12), std::out_of_range);

  EXPECT_EQ(view.find("world"), 6u);
  EXPECT_EQ(view.find('o'), 4u);
  EXPECT_EQ(view.rfind("o"), 7u);
  EXPECT_TRUE(view.starts_with("hello"));
  EXPECT_FALSE(view.starts_with("world"));
  EXPECT_TRUE(view.ends_with("world"));
  EXPECT_FALSE(view.ends_with("hello"));

  cu_stl::string_view prefix = view;
  prefix.remove_prefix(6);
  EXPECT_EQ(prefix, cu_stl::string_view("world"));
  prefix.remove_suffix(2);
  EXPECT_EQ(prefix, cu_stl::string_view("wor"));
  prefix.swap(view);
  EXPECT_EQ(prefix, cu_stl::string_view("hello world"));
  EXPECT_EQ(view, cu_stl::string_view("wor"));

  int count = 0;
  for(char character : cu_stl::string_view("abc"))
  {
    EXPECT_EQ(character, "abc"[count]);
    ++count;
  }
  EXPECT_EQ(count, 3);

  cu_stl::unordered_map<cu_stl::string, int> map;
  map[cu_stl::string("key")] = 7;
  EXPECT_EQ(map.at(cu_stl::string("key")), 7);
  EXPECT_EQ(cu_stl::hash<cu_stl::string>()(cu_stl::string("hash me")),
            cu_stl::hash<cu_stl::string_view>()(cu_stl::string_view("hash me")));

  cu_stl::unordered_map<cu_stl::string_view, int> view_map;
  cu_stl::string key("stable");
  view_map[cu_stl::string_view(key)] = 9;
  EXPECT_EQ(view_map.at(cu_stl::string_view(key)), 9);
}

TEST(StringView, Device)
{
  if(!cu_managed::host::heapInitialized())
    GTEST_SKIP() << "no managed heap is active";
  int* output = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&output),
                              6 * sizeof(int)),
            cudaSuccess);

  string_view_kernel<<<1, 1>>>(output);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(output[0], 6);
  EXPECT_EQ(output[1], 1);
  EXPECT_EQ(output[2], 0);
  EXPECT_EQ(output[3], 1);
  EXPECT_EQ(output[4], 3);
  EXPECT_EQ(output[5], 1);
  cudaFree(output);
}
