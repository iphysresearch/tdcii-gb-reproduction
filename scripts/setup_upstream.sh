#!/usr/bin/env bash
set -euo pipefail

: "${CONDA_PREFIX:?Activate the tdcii-upstream conda environment first.}"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

export CPATH="$CONDA_PREFIX/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$CONDA_PREFIX/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LDFLAGS="${LDFLAGS:+$LDFLAGS }-Wl,-rpath,$CONDA_PREFIX/lib"
if [[ -n ${CXX:-} ]]; then
    export NVCC_PREPEND_FLAGS="-ccbin=$CXX${NVCC_PREPEND_FLAGS:+ $NVCC_PREPEND_FLAGS}"
fi

build_dir=$(mktemp -d)
trap 'rm -rf -- "$build_dir"' EXIT
cp -R -- third_party/GBGPU_numorbit "$build_dir/"
python -m pip install --use-pep517 --no-build-isolation --no-deps "$build_dir/GBGPU_numorbit"
"${CXX:-c++}" -O3 -std=c++17 -shared -fPIC src/tdcii_gb/running_median.cpp \
    -o "$build_dir/librunning_median.so"
install -m 755 "$build_dir/librunning_median.so" "$CONDA_PREFIX/lib/librunning_median.so"
