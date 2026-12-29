#!/usr/bin/env bash
# Builds the CPU version of the simulator (Linux, no CUDA needed, about a minute): bathysphere/lib/libbathysphere_cpu.so
set -e
cd "$(dirname "$0")"
mkdir -p bathysphere/lib
${CXX:-g++} -std=gnu++17 -O2 -fPIC -shared -fopenmp -ffp-contract=off -DBSIM_V3_MODE sim/host/cpu_sim.cpp sim/host/arena_host.cpp -o bathysphere/lib/libbathysphere_cpu.so
echo "built: $(pwd)/bathysphere/lib/libbathysphere_cpu.so"
