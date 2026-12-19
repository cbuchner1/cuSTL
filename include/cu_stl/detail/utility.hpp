// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#pragma once

// Internal spelling of the public utility helpers. Kept as aliases so older
// container code can keep using detail::forward/detail::move, while the public
// support lives in <cu_stl/utility>.

#include <cu_stl/utility>

namespace cu_stl
{
  namespace detail
  {
    using cu_stl::forward;
    using cu_stl::max;
    using cu_stl::min;
    using cu_stl::move;
    using cu_stl::swap;
  } // namespace detail
} // namespace cu_stl
