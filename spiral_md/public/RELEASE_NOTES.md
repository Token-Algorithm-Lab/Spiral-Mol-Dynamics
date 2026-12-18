# Spiral-MD v0.1.0-rc1 (research preview)

This preview opens the pinned source overlays, CUDA plugins, legacy reconstruction script, license notice, and selected redacted benchmark summaries. It is intended for inspection and collaboration, not production deployment.

**Established:** a five-system, single-V100, equal-error configuration comparison of a GROMACS 2026.3 Spiral port against official GROMACS 2026.3 measured a 1.668918x geometric-mean end-to-end throughput ratio. A clean rebuild from the pinned official 2026.3 tarball and the 19-file release overlay passed a 100-step GPU smoke, all 15 static screens, and a repeat five-system ABBA campaign at 1.685494x geometric mean. Five 50,000-step runs on the original binary completed with deferred-status checks closed. See `BENCHMARKS.md` for the exact scope.

**Still open:** the public package has a tested 2026.3 source-to-binary recipe, but the frozen TPRs, independent coordinate frames, converged reference outputs, and benchmark runner are not yet redistributed. A third party cannot replay the full numerical/performance campaign using only this source package. Broad hardware and long-time ensemble certification are not claimed.

The older `source/gromacs2026p3_overlay/` remains an incomplete historical archive. In particular, its `ewald/CMakeLists.txt` is not a valid Ewald build recipe; use the complete `source/gromacs2026p3_release/` through `tools/build_2026p3.py` instead.

**Known short-run issue:** explicitly setting `SPIRAL_GPU_BENCHMARK_STEPS=200` for a 100-step native GPU smoke causes a segmentation fault on both historical and clean-package binaries. Leave the variable unset for this smoke; the 100-step package-built run then completes with 99/99 deferred checks. This does not invalidate the separately configured 10,000-step paired benchmarks, but it remains a runtime defect to fix before a stable release.

No binaries, trajectories, TPRs, private server endpoints, or third-party libraries are distributed.
