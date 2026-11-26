"""Ports of OpenMM's TestHarmonicBondForce.h, TestHarmonicAngleForce.h, and TestPeriodicTorsionForce.h on FastBondedForce
(scalar fallback and AVX-512 1-thread / 3-thread paths), plus collinear/overshoot angles and finite differences."""
import numpy as np
import openmm
import pytest

from conftest import HAS_AVX512, require_avx512
from helpers import assert_tol, assert_vec, context, evaluate, fastgb, finite_diff_4pt

ANGLES = [0.0, 0.3, 0.9, 1.3, 1.6, 2.0, 2.6, 2.9, np.pi]
OVERSHOOT = [(0.3, 0.7), (0.3, -0.7)]  # rounded cos == +-(1 + 2^-52)


def _bonded_pair(forces, xyz, scalar=False, threads=None, monkeypatch=None):
    if not scalar:
        require_avx512()
    if monkeypatch is not None:
        if scalar:
            monkeypatch.setenv("FASTGB_BONDED_SCALAR", "1")
        else:
            monkeypatch.delenv("FASTGB_BONDED_SCALAR", raising=False)
        if threads:
            monkeypatch.setenv("FASTGB_THREADS", str(threads))
        else:
            monkeypatch.delenv("FASTGB_THREADS", raising=False)
    s, gb = openmm.System(), openmm.GBSAOBCForce()
    for _ in xyz:
        s.addParticle(12.0)
        gb.addParticle(0.0, 0.15, 1.0)
    gb.setForceGroup(0)
    s.addForce(gb)
    for f in forces:
        f.setForceGroup(1)
        s.addForce(f)
    fast = fastgb.convert(s, impl="reference", nonbonded=False, bonded=True)
    assert [f.getName() for f in fast.getForces() if f.getForceGroup() == 1] == ["FastBondedForce"]
    return s, fast


def _eval_group1(system, xyz):
    return evaluate(context(system, "Reference"), xyz, groups=1 << 1)


@pytest.mark.parametrize("scalar", [True, False], ids=["scalar", "avx512"])
def test_harmonic_bonds_analytic(scalar, monkeypatch):
    """TestHarmonicBondForce: analytic energy/forces, k=0, zero-length bond (no NaN), shared atoms."""
    bonds = openmm.HarmonicBondForce()
    bonds.addBond(0, 1, 1.5, 0.8)
    bonds.addBond(1, 2, 1.2, 0.7)
    bonds.addBond(2, 3, 1.0, 0.0)   # k == 0
    bonds.addBond(4, 5, 0.15, 3e5)  # r == 0
    xyz = np.array([[0, 2, 0], [0, 0, 0], [1, 0, 0], [2.5, 0, 0], [3.0, 1.0, 0.0], [3.0, 1.0, 0.0]], float)
    s, fast = _bonded_pair([bonds], xyz, scalar=scalar, monkeypatch=monkeypatch)
    E, F = _eval_group1(fast, xyz)
    E0, F0 = _eval_group1(s, xyz)
    assert np.isfinite(E) and np.all(np.isfinite(F))
    assert_tol(0.5 * 0.8 * 0.5**2 + 0.5 * 0.7 * (-0.2) ** 2 + 0.5 * 3e5 * 0.15**2, E, 1e-12)
    assert_vec([0.0, -0.8 * 0.5, 0.0], F[0], 1e-12)
    assert_vec([-0.7 * 0.2, 0.8 * 0.5, 0.0], F[1], 1e-12)
    assert_vec([0.7 * 0.2, 0.0, 0.0], F[2], 1e-12)
    assert_vec([0.0, 0.0, 0.0], F[3], 1e-12)
    assert_vec([0.0, 0.0, 0.0], F[4], 1e-12)
    assert abs(E - E0) <= 1e-14 * max(abs(E0), 1.0)
    assert np.abs(F - F0).max() <= 1e-14 * max(np.abs(F0).max(), 1.0)


@pytest.mark.parametrize("scalar", [True, False], ids=["scalar", "avx512"])
def test_harmonic_angles_analytic_and_overshoot(scalar, monkeypatch):
    """TestHarmonicAngleForce: analytic 90 deg angle + full [0, pi] sweep + cos = +-(1+2^-52) overshoot + k=0."""
    angles = openmm.HarmonicAngleForce()
    angles.addAngle(0, 1, 2, np.pi / 3.0, 1.1)
    angles.addAngle(1, 2, 3, np.pi / 2.0, 1.2)
    angles.addAngle(0, 2, 3, 1.0, 0.0)
    xyz = np.array([[0, 1, 0], [0, 0, 0], [1, 0, 0], [2, 1, 0]], float)
    s, fast = _bonded_pair([angles], xyz, scalar=scalar, monkeypatch=monkeypatch)
    E, F = _eval_group1(fast, xyz)
    E0, F0 = _eval_group1(s, xyz)
    assert abs(E - E0) <= 1e-14 * max(abs(E0), 1.0)
    assert np.abs(F - F0).max() <= 1e-14 * max(np.abs(F0).max(), 1.0)

    # Full range + collinear overshoot
    angles2, pts = openmm.HarmonicAngleForce(), []
    offsets = [([0.5, 0, 0], 0.25 * np.array([np.cos(t), np.sin(t) if 0 < t < np.pi else 0, 0])) for t in ANGLES]
    for i, (a, c) in enumerate(offsets + [([a, 0, 0], [c, 0, 0]) for a, c in OVERSHOOT]):
        b = np.array([i, 0.0, 0.0])
        pts += [b + a, b, b + c]
        angles2.addAngle(3 * i, 3 * i + 1, 3 * i + 2, 2.2, 400.0)
    xyz2 = np.array(pts)
    d0, d1 = xyz2[1::3] - xyz2[::3], xyz2[1::3] - xyz2[2::3]
    cos = (d0 * d1).sum(1) / np.sqrt((d0 * d0).sum(1) * (d1 * d1).sum(1))
    assert list(cos[-2:]) == [1 + 2**-52, -1 - 2**-52]
    s2, fast2 = _bonded_pair([angles2], xyz2, scalar=scalar, monkeypatch=monkeypatch)
    (E0, F0), (E1, F1) = _eval_group1(s2, xyz2), _eval_group1(fast2, xyz2)
    assert abs(E1 - E0) <= 1e-14 * abs(E0)
    assert np.abs(F1 - F0).max() <= 1e-14 * np.abs(F0).max()


@pytest.mark.parametrize("scalar", [True, False], ids=["scalar", "avx512"])
def test_periodic_torsions_analytic_and_high_periodicity(scalar, monkeypatch):
    """TestPeriodicTorsionForce: analytic torsion (n=1..6, n=12, phases, planar, k=0, multi-term quartets)."""
    tors = openmm.PeriodicTorsionForce()
    tors.addTorsion(0, 1, 2, 3, 2, np.pi / 3.0, 1.1)
    xyz = np.array([[0, 1, 0], [0, 0, 0], [1, 0, 0], [1, 1, 1]], float)
    s, fast = _bonded_pair([tors], xyz, scalar=scalar, monkeypatch=monkeypatch)
    E, F = _eval_group1(fast, xyz)
    E0, F0 = _eval_group1(s, xyz)
    phi = np.pi / 4.0
    assert_tol(1.1 * (1.0 + np.cos(2 * phi - np.pi / 3.0)), E, 1e-12)
    assert abs(E - E0) <= 1e-14 * max(abs(E0), 1.0)
    assert np.abs(F - F0).max() <= 1e-14 * max(np.abs(F0).max(), 1.0)

    # Higher periodicity (n=12), multi-term quartets, planar (0, pi), and k=0
    rng = np.random.default_rng(17)
    xyz2 = rng.uniform(0, 1.5, (24, 3))
    xyz2[:4] = [[0, 1, 0], [0, 0, 0], [1, 0, 0], [1, 1, 0]]    # phi = 0
    xyz2[4:8] = [[0, 1, 0], [0, 0, 0], [1, 0, 0], [1, -1, 0]]  # phi = pi
    tors2 = openmm.PeriodicTorsionForce()
    tors2.addTorsion(0, 1, 2, 3, 3, 0.5, 4.0)
    tors2.addTorsion(4, 5, 6, 7, 2, 1.2, 3.0)
    tors2.addTorsion(8, 9, 10, 11, 12, 0.7, 2.5)
    tors2.addTorsion(8, 9, 10, 11, 1, 0.0, 0.0)
    for q in range(30):
        quartet = rng.choice(np.arange(8, 24), 4, replace=False)
        for t in range(1 + q % 4):
            tors2.addTorsion(*quartet, 1 + (q + t) % 6, float(rng.uniform(0, 2 * np.pi)), float(rng.uniform(0.5, 8.0)))
    s2, fast2 = _bonded_pair([tors2], xyz2, scalar=scalar, monkeypatch=monkeypatch)
    (E0, F0), (E1, F1) = _eval_group1(s2, xyz2), _eval_group1(fast2, xyz2)
    assert abs(E1 - E0) <= 1e-13 * max(abs(E0), 1.0)
    assert np.abs(F1 - F0).max() <= 1e-13 * max(np.abs(F0).max(), 1.0)


def test_torsion_periodicity_bounds():
    for bad_n in (0, 33):
        tors = openmm.PeriodicTorsionForce()
        tors.addTorsion(0, 1, 2, 3, bad_n, 0.0, 1.0)
        xyz = np.array([[0, 1, 0], [0, 0, 0], [1, 0, 0], [1, 1, 1]], float)
        s, gb = openmm.System(), openmm.GBSAOBCForce()
        for _ in xyz:
            s.addParticle(12.0)
            gb.addParticle(0.0, 0.15, 1.0)
        s.addForce(gb)
        s.addForce(tors)
        conv = fastgb.convert(s, impl="reference", nonbonded=False, bonded=True)
        with pytest.raises(openmm.OpenMMException, match="periodicity"):
            context(conv, "Reference")


@pytest.mark.parametrize("threads", [None, "3"])
def test_combined_bonded_multithreaded_and_fd(threads, monkeypatch):
    """Combined bonds + angles + torsions at 1 and 3 threads: exact vs Reference AND -dE/dx == F."""
    if not HAS_AVX512:
        require_avx512()
    rng = np.random.default_rng(3)
    xyz = rng.uniform(0, 1.2, (28, 3))
    bonds, angles, torsions = openmm.HarmonicBondForce(), openmm.HarmonicAngleForce(), openmm.PeriodicTorsionForce()
    for i in range(27):
        bonds.addBond(i, i + 1, 0.14 + 0.005 * (i % 5), 2.5e5)
    for i in range(26):
        angles.addAngle(i, i + 1, i + 2, 1.9, 420.0)
    for q in range(50):
        quartet = rng.choice(28, 4, replace=False)
        for t in range(1 + q % 3):
            torsions.addTorsion(*quartet, 1 + (q + t) % 6, float(rng.uniform(0, 2 * np.pi)), float(rng.uniform(1, 10)))
    s, fast = _bonded_pair([bonds, angles, torsions], xyz, scalar=False, threads=threads, monkeypatch=monkeypatch)
    (E0, F0), (E1, F1) = _eval_group1(s, xyz), _eval_group1(fast, xyz)
    assert abs(E1 - E0) <= 1e-13 * abs(E0)
    assert np.abs(F1 - F0).max() <= 1e-13 * np.abs(F0).max()

    ctx = context(fast, "Reference")
    atoms = list(range(10))
    fd = finite_diff_4pt(ctx, xyz, atoms, groups=1 << 1, h=1e-5)
    rel = np.sqrt(((fd - F1[atoms]) ** 2).sum() / (F1[atoms] ** 2).sum())
    assert rel < 1e-9, rel
