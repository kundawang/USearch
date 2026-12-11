#!/usr/bin/env bash
# One-command acceptance run for the bounded, resumable query session.
#
# Configures and builds the USearch C++ library with a C++23 compiler (the user-local GCC 14
# prefix provisioned under $HOME/work/gcc14 when the system g++ is GCC 13, whose __cplusplus
# only advertises 202102L), builds the query_session_gate target, and runs all four gates with
# the fixed workload: 100k base vectors, 50k D=256 f32 query rows against a bf16-stored
# angular RAM index, k=10, page=1024 (49 pages). The strict page-vs-full equivalence uses a
# pinned wide expansion (GATE_EF, default 256) for the small G1 world; G1-full and the G2
# timing keep the engine-derived default breadth.
#
# Environment overrides:
#   GATE_CMAKE      path to cmake (default: cmake on PATH, then ~/.local/bin/cmake)
#   GATE_CXX        C++ compiler (default: the relocated GCC 14 if present)
#   GATE_CC         C compiler (default: system gcc; the relocated GCC 14 C driver lacks cc1)
#   GATE_BUILD_DIR  CMake build directory (default: $HOME/work/uid10-build/cmake-multi)
#   GATE_WORKDIR    token/dump/checkpoint directory (default: /tmp/query_session_gate)
#   GATE_EF         equivalence expansion factor (default 256)
#   GATE_BIG_N GATE_Q GATE_D GATE_K GATE_PAGE ... workload sizes passed to the gate
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# This script lives at <repo>/verification/query_session_gate/, two levels below the root.
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

BUILD_DIR="${GATE_BUILD_DIR:-${HOME}/work/uid10-build/cmake-multi}"
WORKDIR="${GATE_WORKDIR:-/tmp/query_session_gate}"
CMAKE_BIN="${GATE_CMAKE:-}"
if [[ -z "${CMAKE_BIN}" ]]; then
    if command -v cmake >/dev/null 2>&1; then CMAKE_BIN="cmake";
    elif [[ -x "${HOME}/.local/bin/cmake" ]]; then CMAKE_BIN="${HOME}/.local/bin/cmake";
    else echo "cmake >= 4.3 is required (pip install --user cmake)" >&2; exit 3; fi
fi

GCC14_PREFIX="${GATE_GCC14_PREFIX:-${HOME}/work/gcc14}"
if [[ -z "${GATE_CXX:-}" && -x "${GCC14_PREFIX}/usr/bin/x86_64-linux-gnu-g++-14" ]]; then
    export GATE_CXX="${GCC14_PREFIX}/usr/bin/x86_64-linux-gnu-g++-14"
    export GATE_CC="${GATE_CC:-/usr/bin/gcc}"
    export LD_LIBRARY_PATH="${GCC14_PREFIX}/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi
export GATE_EF="${GATE_EF:-256}"

mkdir -p "${BUILD_DIR}" "${WORKDIR}"

CMAKE_ARGS=(
    -S "${REPO_ROOT}" -B "${BUILD_DIR}" -G Ninja
    -DCMAKE_BUILD_TYPE=Release
    -DUSEARCH_BUILD_LIBRARIES=ON
    -DUSEARCH_BUILD_TEST=OFF
    -DUSEARCH_BUILD_BENCH=OFF
    -DUSEARCH_BUILD_TOOLS=OFF
    -DUSEARCH_BUILD_PYTHON=OFF
    -DUSEARCH_BUILD_QUERY_SESSION_GATE=ON
)
[[ -n "${GATE_CC:-}" ]] && CMAKE_ARGS+=("-DCMAKE_C_COMPILER=${GATE_CC}")
[[ -n "${GATE_CXX:-}" ]] && CMAKE_ARGS+=("-DCMAKE_CXX_COMPILER=${GATE_CXX}")
YYJSON_SRC="${HOME}/work/uid10-build/cmake/_deps/yyjson-src"
[[ -d "${YYJSON_SRC}" ]] && CMAKE_ARGS+=("-DFETCHCONTENT_SOURCE_DIR_YYJSON=${YYJSON_SRC}")

if [[ ! -f "${BUILD_DIR}/CMakeCache.txt" ]]; then
    "${CMAKE_BIN}" "${CMAKE_ARGS[@]}"
fi
# Compile parallelism cap: a Release C++23 TU here (the gate includes the USearch dense
# headers) peaks at ~1.3-1.5 GiB; on the 15 GiB WSL host an uncapped -j$(nproc) (16) can
# trigger the OOM killer under sibling jobs. GATE_BUILD_JOBS overrides; hosts with >=20 GiB
# keep the full core count. The warm default build tree is already built, so this only matters
# for a fresh (re)configure.
BUILD_JOBS="${GATE_BUILD_JOBS:-$(nproc)}"
mem_kb="$(awk '/MemTotal/ { print $2 }' /proc/meminfo 2>/dev/null || echo 0)"
if [[ -z "${GATE_BUILD_JOBS:-}" && "${mem_kb}" -gt 0 && "${mem_kb}" -lt 20971520 ]]; then
    if (( BUILD_JOBS > 6 )); then
        BUILD_JOBS=6
    fi
fi
"${CMAKE_BIN}" --build "${BUILD_DIR}" --target query_session_gate -j"${BUILD_JOBS}"

GATE_ENV=(env)
[[ -n "${LD_LIBRARY_PATH:-}" ]] && GATE_ENV+=( "LD_LIBRARY_PATH=${LD_LIBRARY_PATH}" )
GATE_ENV+=( "GATE_EF=${GATE_EF}" )
"${GATE_ENV[@]}" "${BUILD_DIR}/query_session_gate" --workdir "${WORKDIR}" "$@"

