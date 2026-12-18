#!/usr/bin/env bash
set -euo pipefail
ROOT=/home/ubuntu/spiral-esp-audit
SOURCE=$ROOT/author-filtered
EXPECTED=3a14fbb441cf06d7af50e03a6d9eb424915b7aff
FFTW=/home/ubuntu/miniconda3/pkgs/fftw-3.3.11-nompi_h3b011a4_100
CM=$ROOT/tools/cmake/data/bin/cmake
test "$(git -C "$SOURCE" rev-parse HEAD)" = "$EXPECTED"
export CUDA_VISIBLE_DEVICES=''
"$CM" -S "$SOURCE" -B "$ROOT/build-cpu" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$ROOT/install-cpu" \
    -DGMX_GPU=OFF -DGMX_MPI=OFF -DGMX_OPENMP=ON -DGMX_SIMD=AVX2_256 \
    -DSPIRAL_SKIP_AUXILIARY_DIRS=ON \
    -DBUILD_TESTING=OFF -DGMX_BUILD_UNITTESTS=OFF -DGMX_BUILD_MANUAL=OFF -DGMX_USE_RDTSCP=ON \
    -DGMX_FFT_LIBRARY=fftw3 -DFFTWF_INCLUDE_DIR="$FFTW/include" \
    -DFFTWF_LIBRARY="$FFTW/lib/libfftw3f.so" \
    -DREGRESSIONTEST_DOWNLOAD=OFF
nice -n 10 "$CM" --build "$ROOT/build-cpu" --target gmx -j 4
"$ROOT/build-cpu/bin/gmx" --version
