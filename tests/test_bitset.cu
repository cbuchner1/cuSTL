// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_stl/bitset>

#include <cu_managed/host.hpp>

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <stdexcept>

namespace
{
  __global__ void bitset_kernel(int* output)
  {
    cu_stl::bitset<70> bits;
    bits.set(1);
    bits.set(65);
    output[0] = static_cast<int>(bits.count());
    output[1] = bits.test(1) ? 1 : 0;
    output[2] = bits.test(2) ? 1 : 0;

    bits.flip();
    output[3] = static_cast<int>(bits.count());
    bits >>= 1;
    output[4] = bits.test(0) ? 1 : 0;
    output[5] = bits.test(64) ? 1 : 0;

    cu_stl::bitset<8> small(0x5A);
    small <<= 1;
    output[6] = small.test(2) ? 1 : 0;
    output[7] = small[0] ? 1 : 0;
    small[0] = true;
    output[8] = small[0] ? 1 : 0;
  }
}

TEST(Bitset, Host)
{
  cu_stl::bitset<70> bits;
  EXPECT_EQ(bits.size(), 70u);
  EXPECT_TRUE(bits.none());
  EXPECT_FALSE(bits.any());
  EXPECT_EQ(bits.count(), 0u);

  bits.set(1);
  bits.set(65);
  bits.set(3, true);
  EXPECT_EQ(bits.count(), 3u);
  EXPECT_TRUE(bits.test(65));
  EXPECT_TRUE(bits[3]);
  EXPECT_TRUE(bits.any());
  EXPECT_FALSE(bits.all());

  bits.flip(1);
  EXPECT_FALSE(bits[1]);
  bits.flip();
  EXPECT_EQ(bits.count(), 68u);
  bits >>= 1;
  EXPECT_TRUE(bits[0]);
  EXPECT_FALSE(bits[69]);

  cu_stl::bitset<16> shifted(0x00F0);
  shifted <<= 4;
  EXPECT_EQ(shifted.count(), 4u);
  EXPECT_TRUE(shifted[8]);
  EXPECT_FALSE(shifted[7]);

  cu_stl::bitset<16> mask(0x0F0F);
  cu_stl::bitset<16> a = shifted & mask;
  cu_stl::bitset<16> b = shifted | mask;
  cu_stl::bitset<16> c = shifted ^ mask;
  EXPECT_EQ(a.count(), 4u);
  EXPECT_EQ(b.count(), 8u);
  EXPECT_EQ(c.count(), 4u);
  EXPECT_EQ(~mask, cu_stl::bitset<16>(0xF0F0));

  cu_stl::bitset<16> copy(mask);
  EXPECT_EQ(copy, mask);
  EXPECT_NE(copy, shifted);
  copy.swap(shifted);
  EXPECT_EQ(copy, cu_stl::bitset<16>(0x0F00));
  EXPECT_EQ(shifted, mask);

  bits.reset();
  EXPECT_TRUE(bits.none());
  bits.set();
  EXPECT_TRUE(bits.all());
  bits.reset(0);
  EXPECT_FALSE(bits[0]);

  EXPECT_THROW(bits.test(70), std::out_of_range);
  EXPECT_THROW(bits.set(100), std::out_of_range);
  EXPECT_THROW(bits.reset(100), std::out_of_range);
  EXPECT_THROW(bits.flip(100), std::out_of_range);

  cu_stl::bitset<0> empty;
  EXPECT_EQ(empty.size(), 0u);
  EXPECT_TRUE(empty.none());
  EXPECT_EQ(empty.count(), 0u);
}

TEST(Bitset, Device)
{
  if(!cu_managed::host::heapInitialized())
    GTEST_SKIP() << "no managed heap is active";
  int* output = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&output),
                              9 * sizeof(int)),
            cudaSuccess);

  bitset_kernel<<<1, 1>>>(output);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(output[0], 2);
  EXPECT_EQ(output[1], 1);
  EXPECT_EQ(output[2], 0);
  EXPECT_EQ(output[3], 68);
  EXPECT_EQ(output[4], 0);
  EXPECT_EQ(output[5], 0);
  EXPECT_EQ(output[6], 1);
  EXPECT_EQ(output[7], 0);
  EXPECT_EQ(output[8], 1);
  cudaFree(output);
}
