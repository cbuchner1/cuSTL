// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#pragma once

// Pre-Volta (sm_60/sm_61) same-warp serialization for locked critical sections.
//
// Containers take a per-container lock in every public operation. On Volta and
// newer, independent thread scheduling lets a lane waiting for a lock suspend
// while the holder runs. On sm_60/sm_61, lanes of one warp share a program
// counter: a lane that spins in lock() while another lane of the same warp
// holds the lock prevents the holder from running and releasing it.
//
// CU_STL_DETAIL_PASCAL_WARP_LOCKED wraps the complete guard lifetime, the lock
// acquisition, the critical section, and the release in a warp-uniform lane
// loop. Only one lane of the warp enters the guarded block at a time; the
// existing per-container lock remains in place for inter-warp, host, and
// multi-device exclusion. CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN does the same
// for a guarded block that returns from the enclosing function.
//
// On sm_70+ and during the host compilation pass the macro expands to the
// original lock-guard if scope, so there is no warp loop and no added
// synchronization. The helper and macros are internal implementation details.
//
// A returning critical section needs one extra step. ptxas and LLVM can rewrite
// a lane loop that contains a return into a branch-out form that hangs on
// sm_60/sm_61; this was observed with Clang 23 for member functions that return
// values. Such sites use the return wrapper, which on pre-Volta runs the guarded
// block in a lambda and returns through a single exit after the lane loop. The
// lambda is explicitly typed with the enclosing function's return type:
// decltype(auto) would deduce a value for "return member;" and silently lose a
// reference. The lane predicate is also an opaque noinline device call on
// pre-Volta so that ptxas cannot restructure the loop itself. Both details
// exist only in the pre-Volta device pass; sm_70+ and host code do not see them.
//
// Container methods marked only __host__ use CU_STL_DETAIL_HOST_LOCKED instead.
// They are never device-executed, and the host wrapper must not reference
// device intrinsics even if a compiler parses the method during its device
// pass.

// The return wrapper takes the enclosing function's return type in
// parentheses so that a type containing commas is one macro argument.
#define CU_STL_DETAIL_PASCAL_UNPAREN(...) __VA_ARGS__

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
#include <new>
#include <type_traits>

namespace cu_stl
{
  namespace detail
  {
    __device__ __forceinline__ unsigned lanemask_lt() noexcept
    {
      unsigned value;
      asm("mov.u32 %0, %%lanemask_lt;" : "=r"(value));
      return value;
    }

    // Keep the lane-selection predicate opaque to ptxas. See the header note.
    __device__ __noinline__ inline bool warp_lane_is_active(
        unsigned iteration, unsigned local) noexcept
    {
      return iteration == local;
    }
  } // namespace detail
} // namespace cu_stl

#  define CU_STL_DETAIL_PASCAL_WARP_SERIALIZED                                    \
    for (unsigned __cu_stl_mask = __ballot_sync(__activemask(), 1u),           \
                  __cu_stl_lanes = __popc(__cu_stl_mask),                      \
                  __cu_stl_local =                                             \
                      __popc(cu_stl::detail::lanemask_lt() & __cu_stl_mask),   \
                  __cu_stl_iteration = 0;                                      \
         __cu_stl_iteration < __cu_stl_lanes;                                 \
         ++__cu_stl_iteration)                                                \
      if (cu_stl::detail::warp_lane_is_active(__cu_stl_iteration,              \
                                              __cu_stl_local))

namespace cu_stl
{
  namespace detail
  {
    // Run a returning critical section with a single-exit lane loop. Lanes
    // whose critical section returns a value (including void) return through
    // this helper instead of returning from inside the lane loop. ptxas can
    // restructure a return inside the loop into a branch-out form that hangs
    // on sm_60/sm_61.
    template<class Result, class Body>
    __device__ __forceinline__ Result warp_serialized_return(Body&& body)
    {
      if constexpr(std::is_void_v<Result>)
      {
        CU_STL_DETAIL_PASCAL_WARP_SERIALIZED
          body();
        return;
      }
      else if constexpr(std::is_lvalue_reference_v<Result>)
      {
        using value_type = std::remove_reference_t<Result>;
        value_type* result = nullptr;
        CU_STL_DETAIL_PASCAL_WARP_SERIALIZED
          result = __builtin_addressof(static_cast<value_type&>(body()));
        return static_cast<Result>(*result);
      }
      else
      {
        static_assert(!std::is_rvalue_reference_v<Result>,
                      "cuSTL warp serialization does not support returning an "
                      "rvalue reference from a container operation");
        alignas(Result) unsigned char storage[sizeof(Result)];
        CU_STL_DETAIL_PASCAL_WARP_SERIALIZED
        {
          ::new(static_cast<void*>(storage)) Result(body());
        }
        Result* result = reinterpret_cast<Result*>(storage);
        Result value = static_cast<Result&&>(*result);
        result->~Result();
        return value;
      }
    }
  } // namespace detail
} // namespace cu_stl

#  define CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN(result_type, guard, ...)        \
    return cu_stl::detail::warp_serialized_return<                               \
        CU_STL_DETAIL_PASCAL_UNPAREN result_type>(                               \
        [&]() -> CU_STL_DETAIL_PASCAL_UNPAREN result_type {                      \
          guard;                                                                 \
          __VA_ARGS__                                                            \
        })
#else
#  define CU_STL_DETAIL_PASCAL_WARP_SERIALIZED
#  define CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN(result_type, guard, ...)        \
    if (guard; true) __VA_ARGS__
#endif

// Wrap a lock-guard declaration and a critical section that returns from the
// enclosing function. The first argument is the function's return type wrapped
// in parentheses, so a type containing commas stays one macro argument; the
// second is the guard declaration; the rest is the braced critical section.
// The critical section must be the last statement of the enclosing function.
// On pre-Volta the block runs inside a lambda so the lane loop retains a single
// exit; on sm_70+ and the host the return type is discarded and the macro is the
// same guard-if as CU_STL_DETAIL_PASCAL_WARP_LOCKED. Example:
//   CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN(
//       (bool), detail::lock_guard guard(mutex_), { return size_ == 0; });
//
// Wrap a lock-guard declaration and its critical section. The argument is the
// guard declaration without a trailing semicolon, for example:
//   CU_STL_DETAIL_PASCAL_WARP_LOCKED(detail::lock_guard guard(mutex_)) { ... }
//   CU_STL_DETAIL_PASCAL_WARP_LOCKED(
//       detail::dual_lock guard(mutex_, other.mutex_)) { ... }
// The braced block must enclose the original guard scope. Do not use break,
// continue, or goto that target the macro's loop, and do not place warp- or
// block-collective operations inside the guarded block. Device-capable blocks
// must not contain a return; use the return wrapper for those.
#define CU_STL_DETAIL_PASCAL_WARP_LOCKED(...)                                     \
  CU_STL_DETAIL_PASCAL_WARP_SERIALIZED                                            \
    if (__VA_ARGS__; true)

// Lock-guard scope for __host__-only container methods.
#define CU_STL_DETAIL_HOST_LOCKED(...)                                            \
  if (__VA_ARGS__; true)
