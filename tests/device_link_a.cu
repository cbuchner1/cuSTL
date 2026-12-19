// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Device-link helper translation unit. This function is compiled only in this
// translation unit; the kernel in device_link_b.cu resolves it through the CUDA
// device link enabled by cu_stl_configure().

#include <cu_stl/vector>

__device__ int custl_device_vector_size(cu_stl::vector<int>* values)
{
  return static_cast<int>(values->size());
}
