# openmm-fastgb-cpu

Compiled AVX-512 implicit-solvent plugin for OpenMM 8.x (CPU and Reference platforms, Linux x86-64).

`fastgb` replaces an OpenMM System's Generalized Born force (`GBSAOBCForce`, or the `CustomGBForce` created by `implicit/obc2.xml`, `implicit/gbn2.xml`, or `GB99dms.xml`), its `NonbondedForce`, and its harmonic bond/angle/periodic-torsion forces with compiled forces, and replaces `LangevinMiddleIntegrator` with a fused multi-step integrator. The Hamiltonian is unchanged: every parameter is read from the System.

OBC2 (`GBSAOBCForce` / `implicit/obc2.xml`) is the primary optimized target. GBneck2 (`implicit/gbn2.xml`) and `GB99dms` (including salt `kappa >= 0`) are supported and already run ~45–90x faster than stock OpenMM `CustomGBForce` on CPU, but optimization of their neck and salt paths is not yet complete.

## Requirements

- Linux x86-64
- OpenMM 8.x (with C++ headers, e.g. conda-forge `openmm`)
- GCC >= 11 or Clang >= 12 (for `-march=x86-64-v4`)
- AVX-512 (`F`, `BW`, `DQ`, `VL`) at run time for `impl="fast"` and the fused integrator (checked via CPUID; `impl="reference"` and `impl="scalar"` run without AVX-512)

## Install

```bash
pip install git+https://github.com/pujaltes/openmm-fastgb-cpu.git
```

Or from a local checkout:

```bash
pip install --no-build-isolation -e .
```

`CMakeLists.txt` locates OpenMM automatically from `OPENMM_DIR`, `CONDA_PREFIX`, `CONDA_ENV`, or the active Python environment. Set `OPENMM_DIR=/path/to/openmm` if OpenMM lives elsewhere. On cluster nodes where `/usr/bin/g++` is older than GCC 11, load a newer GCC module or install `gxx_linux-64` and pass `CXX`.

Standalone C++ build (including the `kbench` microbenchmark):

```bash
cmake -S . -B build -G Ninja -DFASTGB_BUILD_TOOLS=ON
cmake --build build
```

## Usage

```python
import fastgb
from openmm import Platform
from openmm.app import Simulation

system, integrator = fastgb.accelerate(system, integrator, check_positions=positions)
sim = Simulation(topology, system, integrator, Platform.getPlatformByName("CPU"), {"Threads": "1"})
```

Pass `{"Threads": "1"}` to OpenMM's CPU platform so OpenMM does not spawn its own node-wide thread pool alongside `fastgb`.

- `fastgb.accelerate(system, integrator, check_positions=None, check_box=None)`: returns converted copies `(system, integrator)` with GB + `NonbondedForce` + bonded forces fused and `LangevinMiddleIntegrator` replaced by `FastLangevinMiddleIntegrator` (Python still sees a `LangevinMiddleIntegrator`; `step(n)` executes `n` steps in one C++ call). CPU checkpoints are interchangeable with stock OpenMM CPU checkpoints in both directions.
- `fastgb.convert(system, impl="fast", nonbonded="auto", bonded=True, check_positions=None, check_box=None, check_tol=None)`: converts the System alone (works with any integrator).
  - `nonbonded`: `"auto"` (default) fuses `NonbondedForce` (reaction-field Coulomb, LJ, exceptions, dispersion correction) when method, cutoff, and force group match and no switching function or parameter offsets are used, else warns and leaves it; `True` raises `FastGBError`; `False` leaves it unfused.
  - `bonded`: `True` (default) folds `HarmonicBondForce`, `HarmonicAngleForce`, and `PeriodicTorsionForce` (same group, non-periodic) into one double-precision `FastBondedForce`. It subclasses `HarmonicAngleForce` so stock CCMA still sees equilibrium angles for constrained bonds. `updateParametersInContext` is not supported on `FastBondedForce`.
  - `impl`: `"fast"` (AVX-512, default), `"reference"` (double-precision oracle twin), `"scalar"` (portable float, GBneck2/GB99dms only).
  - Converted Systems and integrators round-trip through `XmlSerializer` (`import fastgb` first before deserializing).
- `fastgb.GroupEnergies(system)`: evaluates per-force-group energies of the original (unfused) System on stock CPU (`Threads=1`) for output frames when all fused terms share one group.

### Threading and environment variables

- `FASTGB_THREADS=N`: worker count, read once at `Context` creation (unset = `1`, the single-thread path). Use **1 thread** up to ~64 residues and for throughput-bound ensembles (1 replica per core); use **8 threads** on one socket (`-c 8 -m block:block`) above ~64 residues when wall time matters. Results are bitwise reproducible for a given `N` (summation order and RNG stream depend on `N`). Do not `fork()` after creating a threaded `Context`.
- `FASTGB_PIN=0|1`: thread-to-CPU pinning (enabled automatically when the process affinity mask has exactly `N` CPUs; forces off/on otherwise).
- `FASTGB_CPU=spr|icx`: overrides runtime CPUID microarchitecture dispatch (Sapphire Rapids avoids `vrcp14ps %zmm` to preserve turbo frequency and uses `vgatherdpd`; Ice Lake `0x6A`/`0x6C` uses `vrcp14ps` and transposed loads).
- `FASTGB_LIB`: explicit path to `libFastGB.so`.
- `FASTGB_PROFILE=1`: prints per-pass cycle breakdowns on `Context` teardown.

## Performance

![Speedup vs stock OpenMM CPU](docs/speedup.png)

OBC2 periodic MD (`GBSAOBCForce`, 4 fs `LangevinMiddleIntegrator`, HMR 4 amu, `HBonds`, `CMMotionRemover`), `fastgb.accelerate` vs stock OpenMM 8.5.0 CPU on Sapphire Rapids (Intel Xeon Platinum 8480+).

| System | Atoms | Cutoff (nm) | Stock 1t (us/step) | FastGB 1t (us/step) | Speedup 1t | Stock 8t (us/step) | FastGB 8t (us/step) | Speedup 8t |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Peptide-ligand (small) | 42 | 1.6 | 90 | 10.1 | 8.9x | — | — | — |
| Peptide-ligand (median) | 121 | 1.6 | 409 | 37.9 | 10.8x | — | — | — |
| Peptide-ligand (large) | 204 | 1.6 | 957 | 84.2 | 11.4x | — | — | — |
| pep16 | 270 | 2.0 | 1,681 | 111 | 15.1x | — | — | — |
| pep32 | 483 | 2.0 | 5,035 | 293 | 17.2x | — | — | — |
| pep64 | 1,018 | 2.0 | 20,052 | 1,025 | 19.6x | 3,378* | 198 | 17.1x* |
| pep96 | 1,541 | 2.0 | 37,086 | 1,913 | 19.4x | — | — | — |
| pep128 | 2,051 | 2.0 | 60,983 | 2,934 | 20.8x | 7,756* | 501 | 15.5x* |
| pep256 | 4,090 | 2.0 | 177,535 | 7,814 | 22.7x | 20,995* | 1,169 | 18.0x* |
| pep512 | 8,298 | 1.6 | 439,308 | 15,986 | 27.5x | 61,487 | 2,291 | 26.8x |

*\*8-thread stock rows for pep64/128/256 are at 1.6 nm cutoff (conservative vs 2.0 nm fast rows); latest SPR/ICX pass adds a further 1.11–1.23x on top of the 2.0 nm rows above (1.13x on pep64 1t, 1.11x on pep128 1t, 1.23x on pep128 7t). On Ice Lake (Xeon 8368Q/8362), 1-core OBC2 speedup is 15.5–22x. GBneck2 (`gbn2.xml`) and `GB99dms` run 42–93x faster than stock OpenMM CPU `CustomGBForce` on 1 core (optimization of neck/salt paths is ongoing).*

To benchmark on your own machine or regenerate `docs/speedup.png`:

```bash
python tools/bench_speedup.py --run     # live stock CPU vs fastgb timing
python tools/bench_speedup.py --plot    # regenerate docs/speedup.png
```

## Supported models

- **Accepted**: `GBSAOBCForce` (OpenMM Reference semantics), `implicit/obc2.xml`, `implicit/gbn2.xml`, `GB99dms.xml` (`kappa >= 0`, `SA` on/off); `NoCutoff`, `CutoffNonPeriodic`, `CutoffPeriodic` with rectangular boxes (`L >= 2 * cutoff`); arbitrary ligand radii.
- **Rejected (`FastGBError`)**: `obc1.xml`, `gbn.xml` (`igb=7`), edited `CustomGBForce` expressions, global parameters or parameter derivatives, other computation types, multiple GB forces, zero dielectrics, triclinic boxes, `impl="scalar"` with OBC2.

## Numerical design and constraints

- Pair geometry and pair loops run in float32; Born radii, per-atom terms, and force/energy accumulations run in float64.
- Close and engulfed pairs use the exact closed form in float64; far-field `Ivdw` and OBC far-block terms use minimax polynomials certified to `<= 1e-7`.
- Cutoff and neck-step decisions within `1e-5` of the threshold are re-evaluated in float64 without FMA contraction (`ExactGeometry`), matching OpenMM Reference tie-breaks bit-for-bit.
- Energies are computed in a dedicated float64 pass only when requested (skipped on MD steps). Relative force error vs Reference is typically `2e-7` to `6e-7` (tighter than stock OpenMM CPU).
- `FastLangevinMiddleIntegrator` solves HBond-type ("star") constraint clusters to `< 1e-12` relative bond error (stock CCMA defaults to `1e-5`); non-star constraint topologies fall back to OpenMM's own constraint solver. Update order, HMR noise scaling, and `CMMotionRemover` cadence match stock `LangevinMiddleIntegrator`.

## Tests

```bash
pytest -m "not slow"              # full OpenMM-parity, seam FD, edge, MT, SPR/ICX, and binary-guard suite
pytest                            # includes slow 1e8-draw RNG and 3200-atom NB tests
FASTGB_REQUIRE_AVX512=1 pytest    # fail instead of skipping if AVX-512 is unavailable
```

## License

MIT — see [LICENSE](LICENSE).
