# General GPU Final Pairlist

This directory contains the CUDA implementation used by the Spiral-MD
general GPU final-pairlist candidate evaluated on V100-8 on 2026-10-15.

## Design

The candidate moves final NBNxM list construction to the GPU:

1. Enumerate cluster candidates from packed GROMACS grid bounds.
2. Apply the full 3x3 periodic box when translating neighbor cells.
3. Sort and trim candidates using the final bounding-box and atom cutoffs.
4. Pack SCI, J-cluster, interaction-mask, and exclusion data.
5. Copy only SCI metadata to the host and hand packed lists to GROMACS by
   device-to-device copies.

The integrated runtime uses a full box matrix. The standalone compatibility
and fixture entry points in `spiral_pairlist_candidate.cu` and
`spiral_pairlist_device.cu` retain their original cubic-box command-line
interface and are not the production integration path.

Unsupported rank, FEP, grid, or capacity configurations return control to the
native GROMACS list builder. The validated integration is single rank and
single GPU. Five non-cubic orthorhombic systems were tested; triclinic boxes
are represented by the implementation but have not yet passed a dedicated
validation gate.

## Files

- `spiral_pairlist_candidate.cu`: cell-bound construction, periodic shifts,
  and candidate enumeration.
- `spiral_pairlist_device.cu`: final filtering, sorting, packing, and
  exclusions.
- `spiral_pairlist_runtime.cu`: persistent buffers and GROMACS handoff.
- `spiral_pairlist_runtime.h`: C ABI used by the GROMACS integration patch.
- `../../patches/spiral_md_gpu_pairlist_general_20261015.patch`: patch against
  the current mature Spiral-MD GROMACS 2026.3 source, not vanilla GROMACS.

## Qualified Result

- Correctness: 15/15 five-target frames pass the engineering gate; 14/15 pass
  the nominal gate.
- Identity: all 30 charged/zero-charge arms bind to one core and one pairlist
  plugin, with 30 active markers and zero fallbacks.
- Performance: five 50,000-step same-core ABBA comparisons are all positive.
  The geometric-mean improvement is 1.1313x (+13.13%), with individual
  improvements from +11.20% to +14.39%.
- Runtime contract: GROMACS tuned all 20 formal arms from the encoded
  `nstlist=20` to an outer-list interval of 100 steps. A separate five-target
  screen with TPRs explicitly encoded as `nstlist=100` remained positive on
  5/5 targets, with a +13.92% geometric-mean improvement.

Each target used one isolated V100. This is a five-target single-GPU result,
not a single-system multi-GPU result.

The detailed report and raw receipts
(`SPIRAL_MD_V1008_GENERAL_GPU_PAIRLIST_20261015_ZH.md`,
`evidence/v1008-general-gpu-pairlist-20261015/`) are internal experiment
records and are not shipped with this public repository; contact the
maintainers for access.

## Dynamic-Width Sort Follow-up

The fixed 512-slot bitonic network was subsequently replaced by a network whose
width is the next power of two covering each source's actual candidate count.
The 512-entry capacity and final ascending order are unchanged.

- `spiral_pairlist_device_dynamic_sort.cu`: promoted algorithm candidate.
- `spiral_pairlist_runtime_profile.cu`: opt-in stage profiler; not used in the
  clean release build.
- `../../patches/spiral_md_gpu_pairlist_dynamic_sort_20261015.patch`: minimal
  patch against the promoted general-pairlist source.

On 1OF6 and 9NWY, the list-shape stage fell by 83.60% and 85.39%, while total
pairlist prepare time fell by 41.47% and 42.21%. The clean candidate retained
the five-target error gate (15/15 engineering, 14/15 nominal). A five-target
old/new 50,000-step ABBA measured a +2.67% geometric-mean increment with 5/5
positive targets. A separate current-build full-list on/off ABBA measured a
+12.48% total geometric-mean gain. The latter remains the conservative public
number; the results are not compounded into a +16% claim.

The detailed report and raw receipts
(`SPIRAL_MD_V1008_DYNAMIC_PAIRLIST_SORT_20261015_ZH.md`,
`evidence/v1008-dynamic-sort-20261015/`) are internal experiment records and
are not shipped with this public repository; contact the maintainers for
access.
