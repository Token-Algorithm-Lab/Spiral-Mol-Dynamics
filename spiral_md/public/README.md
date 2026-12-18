# Spiral-MD

Spiral-MD is an experimental CUDA acceleration branch for molecular dynamics, derived from [GROMACS-ESP](https://github.com/lu1and10/Ewald-Splitting-with-Prolates) and GROMACS. It is **not** an independent MD engine or an official GROMACS release. GROMACS still supplies topology handling, integration, constraints, and the surrounding simulation workflow.

The research question is practical: can a different electrostatic split and GPU execution schedule increase *end-to-end* MD throughput without relaxing an explicit force, energy, and virial error gate? The source here explores PSWF-based Ewald splitting, matched short-range forces, a GPU-resident reciprocal path, GPU pair-list work, and deferred device-status readback.

## What has been measured

An internal five-system campaign on one V100 PCIe 16 GB GPU compared a GROMACS 2026.3 Spiral port with official GROMACS 2026.3. Each arm used independently selected settings that passed the same static electrostatics error screen. In two 10,000-step ABBA timing runs per arm, the geometric-mean Spiral/stock throughput ratio was **1.669x**. A clean rebuild from the 2026.3 source overlay then passed all 15 static screens and repeated the five-system ABBA with **1.685x** geometric-mean throughput (range **1.481x to 2.308x**). These are measured results for those systems and settings, not universal speedups. The [benchmark record](BENCHMARKS.md) gives the numbers and limitations.

**Release boundary:** `tools/build_2026p3.py` reconstructs the five-system 2026.3 source path from the pinned official tarball and the complete 19-file release overlay. The clean rebuild on V100-4 passed a 100-step GPU smoke, 15 static screens, and the five-system paired throughput campaign. The older `tools/build.py` remains for the 2026.0-derived branch and must not be used to reproduce the 2026.3 result. A new machine or modified build still needs its own numerical and performance validation.

## Get started

On Linux, obtain the official GROMACS 2026.3 source tarball with SHA-256 `1094b7bbc6a3960223827114626657110b40096cdf9598a727935fc84ebf8aa0`. The tested rebuild used GCC, CUDA 12.3, CMake 3.31.6 (minimum 3.28), single-precision FFTW 3.3.11, AVX2, and V100 (`sm_70`). CUDA, cuFFT, FFTW, and GROMACS sources/binaries are **not** bundled here.

```sh
python3 tools/verify_release.py
python3 tools/build_2026p3.py --upstream-tar /path/to/gromacs-2026.3.tar.gz \
  --output /path/to/new-build --cuda-root /usr/local/cuda-12.3 \
  --cmake /path/to/cmake-3.31/bin/cmake \
  --fftw-include /path/to/fftw/include \
  --fftw-library /path/to/fftw/lib/libfftw3f.so
```

`--prepare-only` verifies the tarball and assembles the exact 2026.3 source overlay without compiling. The build script checks this package's hashes and writes only to a new output directory. It does not modify the upstream archive. The source is an experimental integration, not a stable plugin ABI. Passing a build or smoke test is not evidence of physical correctness for a new system. For the older GROMACS-ESP branch, use `tools/build.py` with its pinned upstream checkout instead.

For a **100-step native GPU smoke**, leave `SPIRAL_GPU_BENCHMARK_STEPS` unset. Setting it to `200` caused an initialization-time segmentation fault on both the historical and clean-package binaries; the same 100-step input passed without it. Longer benchmark runs use their separately validated settings. This short-run edge case remains an open runtime bug, not a numerical-validation pass.

## Source map

- `source/gromacs_overlay/`, `patches/`: the pinned 2026.0-derived build path.
- `source/plugins/`: CUDA reciprocal and pair-list source.
- `source/gromacs2026p3_release/`: complete 19-file difference from the pinned official 2026.3 tarball.
- `source/gromacs2026p3_release_plugin/`: eight CUDA plugin source/header files for that build.
- `source/gromacs2026p3_overlay/`: an older partial 2026.3 archive; not used by `build_2026p3.py`.
- `evidence/throughput/`: public, path-redacted summaries of the original and rebuilt five-system benchmarks, plus 50,000-step survival checks on the original binary.
- `evidence/build/release-package-rebuild-20261011.json`: package-extraction, full-build, and 100-step native GPU smoke receipt.
- `BENCHMARKS.md`: protocol, results, and claim boundaries.
- `NOTICE.md`: licensing, attribution, and provenance.

The next engineering milestone is public redistribution of the frozen benchmark inputs and validation driver, then independent rebuilds on additional hosts. Contributions that improve build reproducibility, correctness tests, or GPU portability are welcome as clearly scoped patches.

This is research software. It is not validated for arbitrary targets, hardware, long-time ensemble equivalence, clinical decisions, or commercial production.

License: LGPL-2.1-or-later for the GROMACS-derived modifications and original Spiral-MD source contributions in this package. See `COPYING` and `NOTICE.md` for attribution and dependency boundaries.
