# Spiral-MD: accuracy-first GROMACS-ESP research asset

This directory is a self-contained **source and handoff package** for the
Spiral-MD generalization branch, updated on 2026-10-11. The current performance
authority is a five-target GROMACS 2026.3/V100 campaign, while the short-range analytical
electrostatic force now comes from the derivative of the same polynomial used
for energy. It can be copied into its own repository without the surrounding
experiment history. It is **not** a standalone MD engine: it derives from the
pinned GROMACS-ESP fork and uses that fork's GROMACS integration, topology
handling and integrator.

- [`MANUAL_ZH.md`](MANUAL_ZH.md): architecture, build, run, benchmark and validation.
- [`PROVENANCE_ZH.md`](PROVENANCE_ZH.md): exact upstream, source and binary identities.
- [`RESEARCH_ROADMAP_ZH.md`](RESEARCH_ROADMAP_ZH.md): recent primary research and staged optimization targets.
- `source/gromacs_overlay/`: PME, nonbonded and GPU pair-list sources, including the conservative short-range force.
- `source/gromacs2026p3_release/`: complete 19-file overlay for the pinned official GROMACS 2026.3 tarball.
- `source/gromacs2026p3_release_plugin/`: eight source/header files for the 2026.3 CUDA plugin.
- `source/gromacs2026p3_overlay/`: older partial archive; not the 2026.3 build authority.
- `source/plugins/`: the ESP CUDA and GPU pair-list plugin sources used in that run.
- `patches/`: changes still needed outside the overlay.
- `tools/build.py`: guarded, isolated build from a pinned upstream checkout.
- `tools/build_2026p3.py`: clean 2026.3 source-to-binary build from the official tarball and complete overlay.
- `tools/check_release.py` and `manifest.json`: file integrity check.
- `evidence/`: selected raw accuracy, throughput and build receipts, without large trajectories.

Quick integrity check from this directory:

```sh
python3 tools/check_release.py
```

The release does not bundle GROMACS binaries, FcRn TPRs, private server
credentials, trajectories or third-party runtime libraries. Full experiment
history remains in the parent repository; selected receipts are bundled here.
A clean GROMACS 2026.3 V100 build passed 15 charged-minus-zeroq static error
screens across five targets and a per-target stock/Spiral ABBA campaign. The
original five-target geometric-mean throughput ratio is `1.66892x`; the minimum is
`1.46937x` on 1OF6. These are equal-error, single-V100 PCIe results, not
same-TPR or cross-hardware claims. The compact authority is
`evidence/throughput/gmx2026p3-five-target-deferred-summary.json`.
The clean 2026.3 rebuild passed the same 15-frame engineering gate and a second
five-target ABBA campaign at `1.68549x` geometric mean. One 9NWY frame exceeds
the stricter nominal virial-density threshold (`0.005179` versus `0.005`), so
the nominal pass count is 14/15. See
`evidence/throughput/release-rebuild-summary.json`. The public source archive
does not yet include the frozen TPRs, reference frames, or benchmark runner;
therefore it supports source rebuilding but not full third-party replay.
All five targets also passed a 50,000-step deferred-readback longevity gate,
closing `247,500` deferred status checks in total; see
`evidence/throughput/gmx2026p3-five-target-long50k-summary.json`.
The conservative short-range force passed a hash-closed double-precision
analytical-Ewald force/energy gradient gate on 1UOU, reducing the selected
component residual from `2.17e-3` to `2.54e-6 kJ mol^-1 nm^-1` without changing
energy. This is a component-level correctness result, not yet a multi-target
production certificate. Follow the manual's validation gates on every build.

The same energy-derived force is connected to both CUDA nonbonded branches.
Two independent V100-4 1UOU GPU repeats match the validated CPU conservative
force at worst `5.75e-6` relative L2 over nonwater atoms. Old/new energy ranges
overlap for every exported term; no shift is distinguishable from GPU reduction
noise. The former FcRn-only short-range guard is replaced by the explicit
`SPIRAL_GPU_SHORT_RANGE_GENERAL=1` opt-in. Full PME and long dynamics remain
guarded and require separate multi-target validation.
