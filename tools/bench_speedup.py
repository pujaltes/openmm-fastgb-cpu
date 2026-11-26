#!/usr/bin/env python3
"""Benchmark stock OpenMM CPU vs fastgb and plot speedup figures.

Usage:
    python tools/bench_speedup.py --plot                # regenerate docs/speedup.png from reference SPR data
    python tools/bench_speedup.py --run                 # run live paired OBC2 timing on fixture peptides
    python tools/bench_speedup.py --run --plot out.png  # run live timing and plot the measured results
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# Verified Sapphire Rapids (Xeon Platinum 8480+) OBC2 periodic MD (GBSAOBCForce, 4 fs, HMR 4 amu, HBonds)
# vs stock OpenMM 8.5.0 CPU. Each entry: (label, atoms, rc_nm, stock_us, fast_us).
SPR_OBC2_1T = [
    ("42 at.", 42, 1.6, 90.0, 10.1),
    ("pep4", 70, 1.6, 179.0, 19.4),
    ("121 at.", 121, 1.6, 409.0, 37.9),
    ("204 at.", 204, 1.6, 957.0, 84.2),
    ("pep16", 270, 2.0, 1681.0, 111.0),
    ("pep32", 483, 2.0, 5035.0, 293.0),
    ("pep64", 1018, 2.0, 20052.0, 1025.0),
    ("pep96", 1541, 2.0, 37086.0, 1913.0),
    ("pep128", 2051, 2.0, 60983.0, 2934.0),
    ("pep256", 4090, 2.0, 177535.0, 7814.0),
    ("pep512", 8298, 1.6, 439308.0, 15986.0),
]

SPR_OBC2_8T = [
    ("pep16", 270, 1.6, 784.0, 55.8),
    ("pep32", 483, 1.6, 1305.0, 94.5),
    ("pep64", 1018, 1.6, 3378.0, 222.0),
    ("pep128", 2051, 1.6, 7756.0, 468.0),
    ("pep256", 4090, 1.6, 20995.0, 1056.0),
    ("pep512", 8298, 1.6, 61487.0, 2291.0),
]

# GBneck2 / GB99dms (compact nonperiodic, 1 core, SPR, optimization of neck/salt paths ongoing).
SPR_GBN2_1T = [
    ("pep16", 270, 1.6, 15300.0, 368.0),
    ("pep64", 1018, 1.6, 135000.0, 2390.0),
    ("pep128", 2051, 1.6, 331000.0, 6030.0),
]

SPR_GB99DMS_1T = [
    ("pep16", 270, 2.0, 17460.0, 406.0),
    ("pep32", 483, 2.0, 50250.0, 908.0),
    ("pep64", 1018, 2.0, 207700.0, 2327.0),
    ("pep128", 2051, 2.0, 580300.0, 7373.0),
]


def _make_obc2_system(pdb_path: Path, cutoff_nm: float = 1.6):
    import openmm
    from openmm import Vec3, unit
    from openmm.app import CutoffPeriodic, ForceField, HBonds, PDBFile
    from openmm.app.internal.customgbforces import GBSAOBC2Force

    pdb = PDBFile(str(pdb_path))
    xyz = pdb.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    span = float(np.ptp(xyz, axis=0).max())
    L = max(span + cutoff_nm + 0.5, 2.0 * cutoff_nm * 1.005)
    box = [Vec3(L, 0, 0), Vec3(0, L, 0), Vec3(0, 0, L)] * unit.nanometer
    pdb.topology.setPeriodicBoxVectors(box)
    ff = ForceField("amber/protein.ff14SBonlysc.xml", "implicit/obc2.xml")
    system = ff.createSystem(
        pdb.topology,
        nonbondedMethod=CutoffPeriodic,
        nonbondedCutoff=cutoff_nm * unit.nanometer,
        constraints=HBonds,
        hydrogenMass=4.0 * unit.amu,
    )
    # Match production GBSAOBCForce representation.
    idx, cgb = next((i, f) for i, f in enumerate(system.getForces()) if isinstance(f, openmm.CustomGBForce))
    nb = next(f for f in system.getForces() if isinstance(f, openmm.NonbondedForce))
    gb = openmm.GBSAOBCForce()
    gb.setSolventDielectric(78.5)
    gb.setSoluteDielectric(1.0)
    gb.setNonbondedMethod(openmm.GBSAOBCForce.CutoffPeriodic)
    gb.setCutoffDistance(cgb.getCutoffDistance())
    for i, (radius, scale) in enumerate(GBSAOBC2Force.getStandardParameters(pdb.topology)):
        gb.addParticle(nb.getParticleParameters(i)[0], radius, scale)
    system.removeForce(idx)
    system.addForce(gb)
    return pdb, system, cutoff_nm


def _time_steps(system, positions, integrator, warmup: int, steps: int) -> float:
    import openmm
    from openmm import Platform, unit

    ctx = openmm.Context(system, integrator, Platform.getPlatformByName("CPU"), {"Threads": "1"})
    ctx.setPositions(positions)
    ctx.setVelocitiesToTemperature(300.0 * unit.kelvin, 7)
    integrator.step(warmup)
    t0 = time.perf_counter()
    integrator.step(steps)
    dt = time.perf_counter() - t0
    del ctx
    return 1e6 * dt / steps


def run_live(seconds: float = 2.0) -> list[tuple[str, int, float, float, float]]:
    import openmm
    from openmm import unit
    import fastgb

    fixtures = sorted((ROOT / "tests" / "fixtures").glob("*.pdb"), key=lambda p: p.stat().st_size)
    rows = []
    print("| System | Atoms | Cutoff (nm) | Stock 1t (us/step) | FastGB 1t (us/step) | Speedup |")
    print("|---|---:|---:|---:|---:|---:|")
    for path in fixtures:
        pdb, system, rc = _make_obc2_system(path)
        n = system.getNumParticles()
        stock_int = openmm.LangevinMiddleIntegrator(300 * unit.kelvin, 0.3 / unit.picosecond, 4 * unit.femtosecond)
        fast_sys, fast_int = fastgb.accelerate(system, stock_int)
        # Calibrate step counts to spend ~seconds per arm.
        probe = _time_steps(system, pdb.positions, openmm.LangevinMiddleIntegrator(300, 0.3, 0.004), 2, 5)
        n_stock = max(20, min(5000, int(seconds * 1e6 / max(probe, 1.0))))
        stock_us = _time_steps(system, pdb.positions, stock_int, 10, n_stock)
        probe_f = _time_steps(fast_sys, pdb.positions, fastgb.accelerate(system, openmm.LangevinMiddleIntegrator(300, 0.3, 0.004))[1], 5, 20)
        n_fast = max(50, min(20000, int(seconds * 1e6 / max(probe_f, 1.0))))
        fast_us = _time_steps(fast_sys, pdb.positions, fast_int, 20, n_fast)
        sp = stock_us / fast_us
        rows.append((path.stem, n, rc, stock_us, fast_us))
        print(f"| {path.stem} | {n} | {rc:.1f} | {stock_us:,.1f} | {fast_us:,.1f} | {sp:.1f}x |")
    return rows


def plot_speedup(out_path: Path, live_rows=None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "axes.edgecolor": "#333333",
        "axes.labelcolor": "#222222",
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "xtick.top": False,
        "ytick.right": False,
        "axes.grid": False,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.7), dpi=200)
    c_stock1, c_fast1 = "#777777", "#1f5aa6"
    c_stock8, c_fast8 = "#b0b0b0", "#1b7f5a"
    c_gbn2, c_dms = "#c76d00", "#a62626"

    obc1 = live_rows if live_rows else SPR_OBC2_1T
    atoms1 = np.array([r[1] for r in obc1], dtype=float)
    stock1 = np.array([r[3] for r in obc1], dtype=float)
    fast1 = np.array([r[4] for r in obc1], dtype=float)

    ax1.loglog(atoms1, stock1, "o--", color=c_stock1, lw=1.3, ms=3.8, label="OpenMM CPU (1t)")
    ax1.loglog(atoms1, fast1, "o-", color=c_fast1, lw=1.7, ms=4.2, label="fastgb (1t)")
    if not live_rows:
        atoms8 = np.array([r[1] for r in SPR_OBC2_8T], dtype=float)
        stock8 = np.array([r[3] for r in SPR_OBC2_8T], dtype=float)
        fast8 = np.array([r[4] for r in SPR_OBC2_8T], dtype=float)
        ax1.loglog(atoms8, stock8, "s--", color=c_stock8, lw=1.2, ms=3.6, label="OpenMM CPU (8t)")
        ax1.loglog(atoms8, fast8, "s-", color=c_fast8, lw=1.7, ms=4.0, label="fastgb (8t)")

    ax1.set_xlabel("Atoms")
    ax1.set_ylabel("Step time (µs, 4 fs)")
    ax1.set_title("OBC2 periodic MD" + (" (live)" if live_rows else " (Xeon 8480+)"), fontsize=10, pad=8)
    ax1.legend(frameon=False, fontsize=8.2, loc="upper left", handlelength=2.0)

    ax2.semilogx(atoms1, stock1 / fast1, "o-", color=c_fast1, lw=1.7, ms=4.2, label="OBC2 1t")
    if not live_rows:
        ax2.semilogx(atoms8, stock8 / fast8, "s-", color=c_fast8, lw=1.7, ms=4.0, label="OBC2 8t")
        a_gbn2 = np.array([r[1] for r in SPR_GBN2_1T], dtype=float)
        s_gbn2 = np.array([r[3] / r[4] for r in SPR_GBN2_1T], dtype=float)
        a_dms = np.array([r[1] for r in SPR_GB99DMS_1T], dtype=float)
        s_dms = np.array([r[3] / r[4] for r in SPR_GB99DMS_1T], dtype=float)
        ax2.semilogx(a_gbn2, s_gbn2, "^:", color=c_gbn2, lw=1.3, ms=4.4, label="GBneck2 1t (opt. WIP)")
        ax2.semilogx(a_dms, s_dms, "D:", color=c_dms, lw=1.3, ms=3.8, label="GB99dms 1t (opt. WIP)")
        ax2.set_ylim(0, 100)
    else:
        ax2.set_ylim(bottom=0)

    ax2.set_xlabel("Atoms")
    ax2.set_ylabel("Speedup vs OpenMM CPU (×)")
    ax2.set_title("Speedup", fontsize=10, pad=8)
    ax2.legend(frameon=False, fontsize=8.2, loc="upper left", handlelength=2.0)

    for ax in (ax1, ax2):
        ax.tick_params(which="both", top=False, right=False, direction="out", width=0.8)

    fig.tight_layout(w_pad=2.2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", action="store_true", help="run live paired benchmark on tests/fixtures/*.pdb")
    ap.add_argument("--seconds", type=float, default=2.0, help="target seconds per live benchmark arm")
    ap.add_argument("--plot", nargs="?", const=str(ROOT / "docs" / "speedup.png"), help="write speedup plot PNG")
    ap.add_argument("--json", type=Path, help="save live benchmark rows to JSON")
    args = ap.parse_args()
    if not args.run and not args.plot:
        ap.error("specify --run and/or --plot")
    live = run_live(args.seconds) if args.run else None
    if args.json and live is not None:
        args.json.write_text(json.dumps(live, indent=2))
    if args.plot:
        plot_speedup(Path(args.plot), live_rows=live)


if __name__ == "__main__":
    main()
