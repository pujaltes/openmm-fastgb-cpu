"""Cross-variant (FASTGB_CPU=spr vs icx) and multithreaded engine (FASTGB_THREADS=1..8) tests:
- subprocess SPR vs ICX parity across GB (OBC2/GBn2/GB99dms), fused NB, bonded, and star-constraint MD
- FASTGB_THREADS=1,2,3,4,8: < 1e-12 vs 1t, bitwise determinism across Contexts, post-sleep, 1-CPU oversubscription
- more threads than clusters, FASTGB_THREADS read at Context creation, invalid values."""
import os
import subprocess
import sys
import time

import numpy as np
import openmm
import pytest
from openmm import unit

from conftest import ROOT, require_avx512
from helpers import (
    context,
    default_box,
    evaluate,
    fastgb,
    load_pdb,
    make_peptide_system,
    make_synthetic_gb,
    metrics,
)

# Subprocess snippet to evaluate forces/energies + 20-step zero-friction MD under a forced FASTGB_CPU variant.
_VARIANT_SCRIPT = r"""
import os, sys, numpy as np, openmm
from openmm import unit
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, sys.argv[2])
import fastgb
from helpers import context, default_box, evaluate, load_pdb, make_peptide_system

model, out_path = sys.argv[3], sys.argv[4]
_, xyz = load_pdb("pep16")
rc = 1.6 if model != "gb99dms" else 2.0
box = default_box(xyz, rc)
kappa = 0.7 if model in ("gbn2", "gb99dms") else 0.0
orig = make_peptide_system("pep16", model, "periodic", cutoff=rc, kappa=kappa, box=box)
integ = openmm.LangevinMiddleIntegrator(300 * unit.kelvin, 0.0 / unit.picosecond, 2 * unit.femtosecond)
integ.setConstraintTolerance(1e-12)
fsys, finteg = fastgb.accelerate(orig, integ)
E, F = evaluate(context(fsys, "CPU"), xyz, box)

ctx = openmm.Context(fsys, finteg, openmm.Platform.getPlatformByName("CPU"), {"Threads": "1"})
ctx.setPositions(xyz * unit.nanometer)
ctx.setVelocitiesToTemperature(300 * unit.kelvin, 11)
finteg.step(20)
st = ctx.getState(getPositions=True, getEnergy=True)
x_md = st.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
e_md = st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
np.savez(out_path, E=E, F=F, x_md=x_md, e_md=e_md)
"""


@pytest.mark.parametrize("model", ["gbsaobc", "gbn2", "gb99dms"])
def test_spr_vs_icx_cross_variant(model, tmp_path):
    """Process-cached FASTGB_CPU=spr vs icx must agree with Reference and with each other on forces & MD."""
    require_avx512()
    _, xyz = load_pdb("pep16")
    rc = 1.6 if model != "gb99dms" else 2.0
    box = default_box(xyz, rc)
    kappa = 0.7 if model in ("gbn2", "gb99dms") else 0.0
    orig = make_peptide_system("pep16", model, "periodic", cutoff=rc, kappa=kappa, box=box)
    E_ref, F_ref = evaluate(context(orig, "Reference"), xyz, box)

    res = {}
    for cpu in ("spr", "icx"):
        out = tmp_path / f"{model}_{cpu}.npz"
        env = dict(os.environ, FASTGB_CPU=cpu, FASTGB_THREADS="1")
        subprocess.run(
            [sys.executable, "-c", _VARIANT_SCRIPT, str(ROOT / "python"), str(ROOT / "tests"), model, str(out)],
            check=True,
            env=env,
        )
        res[cpu] = dict(np.load(out))
        m = metrics(E_ref, F_ref, float(res[cpu]["E"]), res[cpu]["F"])
        assert m["eps_F"] <= 2e-6 and m["dE_rel"] <= 1e-6, (model, cpu, m)

    m_ab = metrics(float(res["spr"]["E"]), res["spr"]["F"], float(res["icx"]["E"]), res["icx"]["F"])
    assert m_ab["eps_F"] <= 2e-6 and m_ab["dE_rel"] <= 1e-8, (model, m_ab)
    assert np.abs(res["spr"]["x_md"] - res["icx"]["x_md"]).max() <= 1e-6


def _force_ctx(system, t, monkeypatch):
    monkeypatch.setenv("FASTGB_THREADS", str(t))
    return context(system, "CPU")


@pytest.mark.parametrize("model", ["gbsaobc", "gb99dms"])
@pytest.mark.parametrize("method", ["periodic", "nonperiodic", "nocutoff"])
@pytest.mark.parametrize("t", [1, 2, 3, 4, 8])
def test_mt_matches_reference_and_1thread(model, method, t, monkeypatch):
    """At 1, 2, 3, 4, 8 threads: matches Reference (<= 2e-6) and matches 1 thread within summation rounding (< 1e-12)."""
    require_avx512()
    _, xyz = load_pdb("pep64")
    rc = 1.6 if model == "gbsaobc" else 2.0
    box = default_box(xyz, rc) if method == "periodic" else None
    orig = make_peptide_system("pep64", model, method, cutoff=rc, kappa=0.7 if model == "gb99dms" else 0.0, box=box)
    E_ref, F_ref = evaluate(context(orig, "Reference"), xyz, box)
    conv = fastgb.convert(orig, impl="fast", nonbonded=True, bonded=True)
    E1, F1 = evaluate(_force_ctx(conv, 1, monkeypatch), xyz, box)
    Et, Ft = evaluate(_force_ctx(conv, t, monkeypatch), xyz, box)
    m = metrics(E_ref, F_ref, Et, Ft)
    assert m["eps_F"] <= 2e-6 and m["dE_rel"] <= 1e-6, m
    rms = float(np.sqrt((F1**2).sum(1).mean()))
    assert np.abs(Ft - F1).max() <= 1e-12 * rms and abs(Et - E1) <= 1e-12 * abs(E1)


@pytest.mark.parametrize("t", [2, 8])
def test_mt_deterministic_and_post_sleep(t, monkeypatch):
    """Bitwise identical forces/energy across two Contexts and after workers sleep on futex (50 ms idle gap)."""
    require_avx512()
    _, xyz = load_pdb("pep64")
    box = default_box(xyz, 2.0)
    conv = fastgb.convert(make_peptide_system("pep64", "gbsaobc", "periodic", cutoff=2.0, box=box))
    a, b = _force_ctx(conv, t, monkeypatch), _force_ctx(conv, t, monkeypatch)
    Ea, Fa = evaluate(a, xyz, box)
    Eb, Fb = evaluate(b, xyz, box)
    time.sleep(0.05)
    Ec, Fc = evaluate(a, xyz, box)
    assert Ea == Eb == Ec and np.array_equal(Fa, Fb) and np.array_equal(Fa, Fc)


def test_threads_read_at_context_creation(monkeypatch):
    require_avx512()
    _, xyz = load_pdb("pep64")
    box = default_box(xyz, 2.0)
    conv = fastgb.convert(make_peptide_system("pep64", "gbsaobc", "periodic", cutoff=2.0, box=box))
    E8, F8 = evaluate(_force_ctx(conv, 8, monkeypatch), xyz, box)
    ctx = _force_ctx(conv, 8, monkeypatch)
    monkeypatch.setenv("FASTGB_THREADS", "2")
    E, F = evaluate(ctx, xyz, box)
    assert E == E8 and np.array_equal(F, F8)


def _constraint_error(system, x):
    return max(
        abs(np.linalg.norm(x[i] - x[j]) / d.value_in_unit(unit.nanometer) - 1.0)
        for i, j, d in (system.getConstraintParameters(k) for k in range(system.getNumConstraints()))
    )


@pytest.mark.parametrize("t", [1, 2, 8])
@pytest.mark.parametrize("nonstar", [False, True], ids=["star", "nonstar_ccma"])
def test_mt_deterministic_md(t, nonstar, monkeypatch):
    """Fused MD is bitwise reproducible at fixed FASTGB_THREADS and satisfies star (<1e-10) & CCMA (<1e-5) constraints."""
    require_avx512()
    _, xyz = load_pdb("pep64")
    box = default_box(xyz, 1.6)
    system = make_peptide_system("pep64", "gbsaobc", "periodic", cutoff=1.6, box=box)
    if nonstar:
        centers = {system.getConstraintParameters(k)[0] for k in range(system.getNumConstraints())}
        i, j = next(
            (a, b)
            for b in range(len(xyz))
            for a in range(b)
            if 0.1 < np.linalg.norm(xyz[a] - xyz[b]) < 0.2 and {a, b} <= centers
        )
        system.addConstraint(i, j, float(np.linalg.norm(xyz[i] - xyz[j])))

    def run_md():
        monkeypatch.setenv("FASTGB_THREADS", str(t))
        integ = openmm.LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond, 2 * unit.femtosecond)
        integ.setRandomNumberSeed(3)
        s, finteg = fastgb.accelerate(system, integ)
        ctx = openmm.Context(s, finteg, openmm.Platform.getPlatformByName("CPU"), {"Threads": "1"})
        ctx.setPositions(xyz * unit.nanometer)
        ctx.setVelocitiesToTemperature(300 * unit.kelvin, 5)
        finteg.step(10)
        return ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)

    x1, x2 = run_md(), run_md()
    assert np.array_equal(x1, x2)
    assert _constraint_error(system, x1) < (1e-5 if nonstar else 1e-10)


@pytest.mark.parametrize("atoms", [3, 40])
def test_more_threads_than_clusters(atoms, monkeypatch):
    require_avx512()
    rng = np.random.default_rng(atoms)
    ps = [(float(rng.uniform(-0.5, 0.5)), float(rng.uniform(0.12, 0.2)), 0.8) for _ in range(atoms)]
    s = fastgb.convert(make_synthetic_gb("gbsaobc", ps, method=1, cutoff=1.0, nonbonded=True), nonbonded=True)
    one, eight = _force_ctx(s, 1, monkeypatch), _force_ctx(s, 8, monkeypatch)
    for _ in range(4):
        xyz = rng.uniform(0, 0.9, (atoms, 3))
        (E1, F1), (E8, F8) = evaluate(one, xyz), evaluate(eight, xyz)
        assert abs(E8 - E1) <= 1e-12 * abs(E1) and np.abs(F8 - F1).max() <= 1e-12 * np.abs(F1).max()


_PINNED_SCRIPT = r"""
import os, sys, numpy as np
os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, sys.argv[2])
import fastgb
from helpers import context, default_box, evaluate, load_pdb, make_peptide_system

_, xyz = load_pdb("pep64")
box = default_box(xyz, 2.0)
conv = fastgb.convert(make_peptide_system("pep64", "gbsaobc", "periodic", cutoff=2.0, box=box))
ctx = context(conv, "CPU")
rng = np.random.default_rng(9)
out = []
for _ in range(4):
    E, F = evaluate(ctx, xyz + rng.normal(0, 0.01, xyz.shape), box)
    out.append(np.append(F.ravel(), E))
np.save(sys.argv[3], np.concatenate(out))
"""


def test_pinned_to_one_cpu_oversubscribed(tmp_path, monkeypatch):
    """8 threads pinned to 1 CPU (oversubscribed, no spinning) finish promptly with identical bits."""
    require_avx512()
    _, xyz = load_pdb("pep64")
    box = default_box(xyz, 2.0)
    conv = fastgb.convert(make_peptide_system("pep64", "gbsaobc", "periodic", cutoff=2.0, box=box))
    ctx = _force_ctx(conv, 8, monkeypatch)
    rng = np.random.default_rng(9)
    ref = np.concatenate([np.append(F.ravel(), E) for E, F in (evaluate(ctx, xyz + rng.normal(0, 0.01, xyz.shape), box) for _ in range(4))])

    out = tmp_path / "pinned.npy"
    t0 = time.time()
    subprocess.run(
        [sys.executable, "-c", _PINNED_SCRIPT, str(ROOT / "python"), str(ROOT / "tests"), str(out)],
        check=True,
        env=dict(os.environ, FASTGB_THREADS="8"),
    )
    assert time.time() - t0 < 60
    assert np.array_equal(np.load(out), ref)


@pytest.mark.parametrize("value", ["0", "-1", "x", "2.5", "2000"])
def test_invalid_threads(value, monkeypatch):
    require_avx512()
    s = fastgb.convert(make_synthetic_gb("gbsaobc", [(0.4, 0.15, 0.8), (-0.3, 0.2, 0.9)]))
    with pytest.raises(openmm.OpenMMException, match="FASTGB_THREADS"):
        evaluate(_force_ctx(s, value, monkeypatch), np.array([[0, 0, 0], [0.3, 0, 0]]))
