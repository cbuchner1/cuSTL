// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#pragma once

// Shared configuration for cuSTL.
//
// <cu_managed/object.cuh> is included first because it provides the host/device
// annotation macros for plain C++ translation units as well as pulling in the
// managed-heap allocation interface for CUDA translation units.

#include <cu_managed/object.cuh>
#include <cu_managed/alignment.hpp>

// cuSTL containers serialize public operations with a system-scope lock by
// default, making a container safe for concurrent host threads and CUDA
// threads at operation granularity. Defining this to 1 replaces the
// per-container system-scope lock with a device-scope lock. That is an opt-out
// for device-only contention: it is faster where supported, but it is not
// coherent with host threads or other devices. The setting must be the same in
// every translation unit of a program and should be fixed with a target-wide
// compile definition.
#ifndef CU_STL_DEVICE_SCOPE_LOCKS
#define CU_STL_DEVICE_SCOPE_LOCKS 0
#endif

// Containers are intentionally non-virtual. A CUDA object's vtable is not
// portable between host and device, so this is a deliberate design constraint
// rather than an oversight.

#define CU_STL_VERSION_MAJOR 0
#define CU_STL_VERSION_MINOR 5
#define CU_STL_VERSION_PATCH 0
