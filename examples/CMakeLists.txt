# SPDX-License-Identifier: MIT
#
# Copyright (C) 2026 Christian Buchner

# Aggregate targets let CPack/CI/developers build one category at a time.
# The executable targets remain in the normal ALL set, as before.
add_custom_target(cu_stl_examples_host)
add_custom_target(cu_stl_examples_device)
add_custom_target(cu_stl_examples)
add_dependencies(cu_stl_examples cu_stl_examples_host cu_stl_examples_device)

# An optional fourth argument sets the target's CU_STL_DEVICE_SCOPE_LOCKS
# property before cu_stl_configure() selects the container-lock atomic scope.
function(cu_stl_add_example category target source)
  add_executable(${target} ${source})
  target_link_libraries(${target} PRIVATE cu_stl::cu_stl)
  if(ARGC GREATER 3)
    cu_stl_set_device_scope_locks(${target} ${ARGV3})
  endif()
  cu_stl_configure(${target} ${CU_STL_HEAP_PARAMETERS})
  add_dependencies(cu_stl_examples_${category} ${target})
endfunction()

cu_stl_add_example(host custl_gradebook_example host/gradebook.cpp)
cu_stl_add_example(host custl_playlist_example host/playlist.cpp)
cu_stl_add_example(host custl_warehouse_example host/warehouse.cpp)
cu_stl_add_example(host custl_printer_queue_example host/printer_queue.cpp)
cu_stl_add_example(host custl_library_catalog_example host/library_catalog.cpp)
cu_stl_add_example(host custl_course_rosters_example host/course_rosters.cpp)
cu_stl_add_example(host custl_inverted_index_example host/inverted_index.cpp)
cu_stl_add_example(host custl_graph_reachability_example host/graph_reachability.cpp)
cu_stl_add_example(host custl_sieve_example host/sieve.cpp)
cu_stl_add_example(host custl_attendance_example host/attendance.cpp)
cu_stl_add_example(host custl_command_parser_example host/command_parser.cpp)
cu_stl_add_example(host custl_bracket_check_example host/bracket_check.cpp)
cu_stl_add_example(host custl_priority_tasks_example host/priority_tasks.cpp)
cu_stl_add_example(host custl_ranges_report_example host/ranges_report.cpp)
cu_stl_add_example(host custl_typed_options_example host/typed_options.cpp)

cu_stl_add_example(device custl_vector_example device/vector.cu)
cu_stl_add_example(device custl_vector_pinned_stack_example device/vector_pinned_stack.cu ON)
cu_stl_add_example(device custl_gradebook_thread_example device/gradebook_thread.cu)
cu_stl_add_example(device custl_gradebook_tile_example device/gradebook_tile.cu)
cu_stl_add_example(device custl_gradebook_block_example device/gradebook_block.cu)
cu_stl_add_example(device custl_gradebook_grid_example device/gradebook_grid.cu)
cu_stl_add_example(device custl_sieve_thread_example device/sieve_thread.cu)
cu_stl_add_example(device custl_sieve_tile_example device/sieve_tile.cu)
cu_stl_add_example(device custl_sieve_block_example device/sieve_block.cu)
cu_stl_add_example(device custl_sieve_grid_example device/sieve_grid.cu)
cu_stl_add_example(device custl_motif_search_example device/motif_search.cu)
cu_stl_add_example(device custl_concurrent_push_back_example device/concurrent_push_back.cu)
cu_stl_add_example(device custl_score_filters_example device/score_filters.cu)
