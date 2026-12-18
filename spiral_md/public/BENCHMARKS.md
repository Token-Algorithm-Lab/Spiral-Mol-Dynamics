# Benchmark evidence and limits

## Five-system V100 comparison

The benchmarked Spiral binary was a GROMACS 2026.3 port with PSWF/ESP P6 and deferred device-status readback. The comparator was official GROMACS 2026.3 with a qualified P4 PME setup. Both arms passed the same charged-minus-zero-charge static force, electrostatic-energy, and virial screen on three frames per system before timing. They were **not the same TPR**, and this is a comparison of qualifying configurations, not an isolated kernel speedup.

One V100 PCIe 16 GB GPU, one CPU core, one rank, 2 fs timestep, GPU nonbonded/PME/update and CPU bonded were used. Each arm ran twice in stock-Spiral-Spiral-stock (ABBA) order for 10,000 steps. The table reports the median `mdrun` throughput in ns/day; 1,000 initial steps were excluded from timing.

| System | Atoms | Stock | Spiral | Spiral / stock |
| --- | ---: | ---: | ---: | ---: |
| 1S3V | 33,420 | 126.081 | 189.411 | 1.502x |
| 3PTB | 31,578 | 128.449 | 203.352 | 1.583x |
| 1OF6 | 57,275 | 81.133 | 119.214 | 1.469x |
| 1HSG | 35,945 | 109.423 | 177.321 | 1.621x |
| 9NWY | 129,347 | 24.014 | 54.900 | 2.286x |

Geometric-mean speed ratio: **1.668918x** (66.9% higher throughput). The narrowest system ratio was **1.469365x**. Per-arm repeat ranges in the record are below 0.5%, but two timing samples per arm do not establish a broad statistical confidence interval.

The Spiral settings used P6 PSWF/ESP. Stock used P4, `ewald-rtol=1e-6`, and 0.04 nm Fourier spacing for four systems (0.033 nm for 9NWY). The qualification screen tests error under those configurations; it does not prove stock was globally tuned for every possible alternative configuration.

The machine-readable, path-redacted [performance summary](evidence/throughput/gmx2026p3-five-target-deferred-summary.json) contains each system's raw figures, binary hashes, and hashes of the full internal receipts. The full receipts and inputs are not included in this public source preview. The [50,000-step summary](evidence/throughput/gmx2026p3-five-target-long50k-summary.json) records five-system survival and closure of deferred status checks; it does **not** authorize a new throughput estimate or long-time ensemble equivalence.

## Clean 2026.3 rebuild on V100-4

The official GROMACS 2026.3 tarball (SHA-256 `1094b7bbc6a3960223827114626657110b40096cdf9598a727935fc84ebf8aa0`), this package's complete 19-file overlay, and eight plugin source/header files were rebuilt in a new directory. The resulting binary passed a 100-step GPU smoke, then the same 15 static frames and five-system ABBA protocol. The executable SHA-256 matched the historical benchmark executable; the shared-library hashes differ because the fresh build links a plugin at a different absolute location.

| System | Stock ns/day | Rebuilt Spiral ns/day | Spiral / stock |
| --- | ---: | ---: | ---: |
| 1S3V | 126.103 | 191.636 | 1.520x |
| 3PTB | 128.558 | 205.755 | 1.600x |
| 1OF6 | 81.208 | 120.286 | 1.481x |
| 1HSG | 109.548 | 179.244 | 1.636x |
| 9NWY | 24.011 | 55.409 | 2.308x |

The rebuilt-run geometric-mean ratio is **1.685494x**. All 15 static frames passed the previously accepted engineering gate. **Only 14/15 passed the stricter nominal virial-density threshold:** 9NWY seed 3 measured `0.005179 kJ mol^-1 nm^-3` against `0.005` nominal. This exception must remain visible and is not a claim of exact force/virial equivalence. Each Spiral timing arm closed 9,900/9,900 deferred checks. The [clean-rebuild summary](evidence/throughput/release-rebuild-summary.json) includes per-frame errors, per-arm repeat ranges, and hashes of internal receipts.

The distributed ZIP was separately extracted and used to run `tools/build_2026p3.py` on V100-4. Its executable SHA-256 matched the historical benchmark executable, and a 3PTB P6 native GPU 100-step smoke finished with 99/99 deferred checks. See the [package-build receipt](evidence/build/release-package-rebuild-20261011.json). The same smoke segfaulted if `SPIRAL_GPU_BENCHMARK_STEPS=200` was explicitly set; this was reproduced with both old and newly built binaries and is an open short-run runtime issue.

## Interpretation

- The measured advantage combines algorithm, parameter choice, and GPU scheduling. It cannot be attributed wholly to ESP, the smaller grid, or deferred readback without separate ablation.
- `tools/build_2026p3.py` reconstructs the benchmarked 2026.3 port; the legacy `tools/build.py` targets a different 2026.0-derived branch. The source-to-binary and internal five-system gates are closed, but the frozen TPRs, coordinate frames, converged references, and benchmark runner are not yet in this public package. An external user cannot replay the full campaign from the ZIP alone.
- Force/energy/virial screens are engineering gates on static configurations. They do not prove trajectory identity, equilibrium observables, or suitability for every protein, membrane system, box geometry, force field, or GPU generation.
- No H100, RTX 3090, multi-GPU, or FcRn pocket-science result is included in this public performance claim.

For a new binary or target, first lock topology, coordinates, box, physics, and atom order; compare charged-minus-zero-charge total electrostatic force, energy, and virial against a converged reference; then run short dynamics, long survival, and same-device paired throughput. Reject performance claims from a candidate that fails the numerical gate.
