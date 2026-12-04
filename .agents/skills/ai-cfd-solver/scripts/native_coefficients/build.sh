#!/bin/sh
set -eu
dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
libtorch=${1:?usage: build.sh LIBTORCH_ROOT OUTPUT_BINARY}
out=${2:?provide output binary path}
mkdir -p "$(dirname -- "$out")"
case "$(uname -s)" in
    Darwin) compiler=clang++; set -- ;;
    Linux) compiler=g++; set -- -Wl,--no-as-needed -ltorch_cuda -lc10_cuda ;;
    *) printf '%s\n' "Unsupported compiler platform" >&2; exit 1 ;;
esac
exec nice -n 12 "${CXX:-$compiler}" -std=c++20 -O2 -Wno-deprecated-declarations \
    -I"$libtorch/include" -I"$libtorch/include/torch/csrc/api/include" \
    "$dir/train.cpp" -L"$libtorch/lib" -Wl,-rpath,"$libtorch/lib" \
    -ltorch -ltorch_cpu -lc10 "$@" -o "$out"
