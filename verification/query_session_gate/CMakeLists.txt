# Acceptance gate for the bounded, resumable query session (cpp/usearch/query_session.hpp).
# Built only when the top-level project configures -DUSEARCH_BUILD_QUERY_SESSION_GATE=ON.
#
# The gate exercises the host RAM dense path only, so it links the C ABI punned objects and the
# RAM variant table directly instead of `usearch::cpp` -> `usearch::static`, which bundles every
# residency variant (including the NVMe unit, whose monoversioned instantiation needs a newer
# compiler than the image's GCC 13/14 for this baseline snapshot). The session header itself is
# part of the C++ SDK and is compiled with the gate translation unit.
add_executable(query_session_gate
    query_session_gate.cpp
    nvme_table_stub.cpp
)

target_include_directories(
    query_session_gate PRIVATE
    "${PROJECT_SOURCE_DIR}/cpp"
    "${PROJECT_SOURCE_DIR}/c"
)
target_compile_features(query_session_gate PRIVATE cxx_std_23)

target_link_libraries(
    query_session_gate PRIVATE
    usearch_punned
    usearch_dense_ram_variants
    forkunion_static
    yyjson
    Threads::Threads
    ${CMAKE_DL_LIBS}
)

# The gate interposes glibc malloc to meter the session's window-scoped live heap; exporting the
# executable's symbols makes the interposition cover the C++ runtime shared objects too.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_link_options(query_session_gate PRIVATE -Wl,--export-dynamic)
endif()

# When the build uses a relocated user-local GCC (no root install), let the produced binary find
# its matching libstdc++/libgcc without requiring LD_LIBRARY_PATH at every invocation.
get_filename_component(_gate_cxx_bin_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
get_filename_component(_gate_prefix "${_gate_cxx_bin_dir}/.." ABSOLUTE)
if(EXISTS "${_gate_prefix}/lib/x86_64-linux-gnu/libstdc++.so.6")
    target_link_options(
        query_session_gate PRIVATE
        "-Wl,-rpath,${_gate_prefix}/lib/x86_64-linux-gnu"
    )
endif()

set_target_properties(query_session_gate PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
