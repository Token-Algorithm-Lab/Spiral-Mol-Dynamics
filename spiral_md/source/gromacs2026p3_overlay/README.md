# GROMACS 2026.3 native ESP overlay

This directory freezes the GROMACS 2026.3 Ewald translation units used by the
2026-10-07 V100 five-target campaign. It is a version-specific source overlay,
not a stable plugin ABI. The ESP resident solver and matched short-range source
remain under `source/plugins/esp/` and `source/gromacs_overlay/nbnxm/`.

The promoted scheduling change is in `ewald/native_resident_hooks.h`. With
`SPIRAL_GPU_DEFER_READBACK=1`, force-only steps enqueue device-status readback
into an eight-slot pinned-memory ring and publish the PME force-ready event
without a host-wide stream synchronization. Energy/virial steps, first and
last receipts, ring exhaustion, and destruction still perform checked waits.
The switch is fail-closed and leaves the blocking path unchanged when absent.

Verified production identities:

- `gmx`: `a9175d259054638610b1376e606b361379b4c39d2fdd8491a3552fed35fcf6ad`
- `libgromacs.so.11`: `cfe96b91009500bbb9141dda5498ec1bf665550f9f78bb2dfb4eefd6f4a39e66`
- `libspiralesp-status-codes-v2.so`: `fa27b212b9543ce0d0b9f8863b6c58c3dfc69d4cbc1e04050471dffe23cc80e7`

See `evidence/throughput/gmx2026p3-five-target-deferred-summary.json` for the
hash-closed performance authority and the parent repository migration document
for the full build and validation history.
