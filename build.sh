#!/usr/bin/env bash
# Modified from the original Bathysphere (2026-12), see CHANGES.md.
# Builds the GPU simulator (Linux). Needs CUDA Toolkit 12.x, CMake 3.24+, a C++17 compiler. A few minutes.
set -e
cd "$(dirname "$0")"
cmake -S sim -B build -DCMAKE_BUILD_TYPE=Release "$@"
cmake --build build -j
echo "built: $(pwd)/bathysphere/lib"
