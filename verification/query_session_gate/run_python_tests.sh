#!/usr/bin/env bash
# One-command Python acceptance for the bounded, resumable query session.
#
# Runs test/query_session.py (6 tests: page-vs-full exactness at pinned and derived
# breadth, cancel + token resume + file round trip, token tampering, and the
# describe/count/save/load compatibility entries) against the compiled `usearch`
# extension in python/usearch/.
#
# On the fixed WSL host the extension is built with the relocated user-local GCC 14
# prefix ($HOME/work/gcc14); its runtime library directory is prepended to
# LD_LIBRARY_PATH. The compiled .so is gitignored, so when python/usearch/ has no
# extension this script reuses the warm CMake Python build at
# $HOME/work/uid10-build/cmake-py (or builds the usearch_python target there).
#
# Environment overrides:
#   GATE_PYTHON       Python interpreter (default: python3)
#   GATE_PY_BUILD_DIR CMake build tree with the Python extension (default: $HOME/work/uid10-build/cmake-py)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# This script lives at <repo>/verification/query_session_gate/, two levels below the root.
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

PYTHON_BIN="${GATE_PYTHON:-python3}"
PY_BUILD_DIR="${GATE_PY_BUILD_DIR:-${HOME}/work/uid10-build/cmake-py}"
GCC14_PREFIX="${GATE_GCC14_PREFIX:-${HOME}/work/gcc14}"
PY_PKG_DIR="${REPO_ROOT}/python/usearch"

if [[ -d "${GCC14_PREFIX}/usr/lib/x86_64-linux-gnu" ]]; then
    export LD_LIBRARY_PATH="${GCC14_PREFIX}/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

shopt -s nullglob
installed_so=( "${PY_PKG_DIR}"/lib.cpython-*.so )
if [[ ${#installed_so[@]} -eq 0 ]]; then
    build_so=( "${PY_BUILD_DIR}"/lib.cpython-*.so )
    if [[ ${#build_so[@]} -gt 0 ]]; then
        echo "[run_python_tests] reusing ${build_so[0]}"
        mkdir -p "${PY_PKG_DIR}"
        cp -a "${build_so[0]}" "${PY_PKG_DIR}/"
    elif [[ -f "${PY_BUILD_DIR}/CMakeCache.txt" ]]; then
        CMAKE_BIN="$(command -v cmake || echo "${HOME}/.local/bin/cmake")"
        echo "[run_python_tests] building usearch_python in ${PY_BUILD_DIR} (-j6 to bound cc1plus memory)"
        "${CMAKE_BIN}" --build "${PY_BUILD_DIR}" --target usearch_python -j6
        build_so=( "${PY_BUILD_DIR}"/lib.cpython-*.so )
        [[ ${#build_so[@]} -gt 0 ]] || { echo "extension build produced no .so" >&2; exit 3; }
        mkdir -p "${PY_PKG_DIR}"
        cp -a "${build_so[0]}" "${PY_PKG_DIR}/"
    else
        cat >&2 <<EOF
No compiled usearch Python extension found in ${PY_PKG_DIR} or ${PY_BUILD_DIR}.
Build the Python package first, e.g.:
  cmake -S ${REPO_ROOT} -B ${HOME}/work/uid10-build/cmake-py -G Ninja \\
    -DCMAKE_BUILD_TYPE=Release -DUSEARCH_BUILD_PYTHON=ON \\
    -DCMAKE_CXX_COMPILER=${GCC14_PREFIX}/usr/bin/x86_64-linux-gnu-g++-14 \\
    -DCMAKE_C_COMPILER=/usr/bin/gcc
  cmake --build ${HOME}/work/uid10-build/cmake-py --target usearch_python -j6
  cp ${HOME}/work/uid10-build/cmake-py/lib.cpython-*.so ${PY_PKG_DIR}/
EOF
        exit 3
    fi
fi

# Run from the repo root: `python -m pytest` puts cwd on sys.path (the repo's
# test/conftest.py imports the vendored `numkong` namespace package from there),
# while PYTHONPATH=python selects the built `usearch` package under python/.
cd "${REPO_ROOT}"
PYTHONPATH="${REPO_ROOT}/python${PYTHONPATH:+:${PYTHONPATH}}" \
    "${PYTHON_BIN}" -m pytest test/query_session.py -q -p no:asyncio -o addopts="" -W ignore "$@"
