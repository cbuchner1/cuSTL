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
// default. That lock makes a container safe for concurrent host threads and
// CUDA threads at operation granularity. Defining this to 0 removes the lock
// for phase-separated or externally synchronized use. The setting must be the
// same in every translation unit of a program and should be fixed with a
// target-wide compile definition.
#ifndef CU_STL_ENABLE_SYNCHRONIZATION
#define CU_STL_ENABLE_SYNCHRONIZATION 1
#endif

// Containers are intentionally non-virtual. A CUDA object's vtable is not
// portable between host and device, so this is a deliberate design constraint
// rather than an oversight.

#define CU_STL_VERSION_MAJOR 0
#define CU_STL_VERSION_MINOR 1
#define CU_STL_VERSION_PATCH 0
