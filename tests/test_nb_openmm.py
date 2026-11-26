"""Port of OpenMM's TestNonbondedForce.h onto fastgb's fused NonbondedForce (plus krf==0 and q_GB!=q_NB)."""
import numpy as np
import openmm
import pytest

from conftest import require_avx512
from helpers import ONE_4PI_EPS0, assert_tol, assert_vec, context, evaluate, fastgb, metrics

TOL = 1e-5
NB = openmm.NonbondedForce
pytestmark = pytest.mark.parametrize("impl", ["reference", "fast"])


def nb_system(params, method=NB.NoCutoff, cutoff=1.0, box=None, rf=None, exceptions=(), bonds=None):
    s, nb = openmm.System(), NB()
    for p in params:
        s.addParticle(1.0)
        nb.addParticle(*p)
    nb.setNonbondedMethod(method)
    if cutoff:
        nb.setCutoffDistance(cutoff)
    if rf is not None:
        nb.setReactionFieldDielectric(rf)
    if bonds:
        nb.createExceptionsFromBonds(bonds, 0.0, 0.0)
    for e in exceptions:
        nb.addException(*e)
    if box is not None:
        s.setDefaultPeriodicBoxVectors(*(box * openmm.Vec3(*row) for row in np.eye(3)))
    s.addForce(nb)
    return s, nb


def fused(system, impl, gb_charges=None):
    if impl == "fast":
        require_avx512()
    s = openmm.XmlSerializer.clone(system)
    nb = next(f for f in s.getForces() if isinstance(f, NB))
    gb = openmm.GBSAOBCForce()
    gb.setSurfaceAreaEnergy(0.0)
    for i in range(s.getNumParticles()):
        q = 0.0 if gb_charges is None else gb_charges[i]
        gb.addParticle(q, 0.15, 1.0)
    gb.setNonbondedMethod(nb.getNonbondedMethod())
    gb.setCutoffDistance(nb.getCutoffDistance())
    s.addForce(gb)
    return context(fastgb.convert(s, impl=impl, nonbonded=True), "CPU")


def exception_index(nb, a, b):
    return next(k for k in range(nb.getNumExceptions()) if set(nb.getExceptionParameters(k)[:2]) == {a, b})


def test_coulomb(impl):
    s, _ = nb_system([(0.5, 1, 0), (-1.5, 1, 0)])
    E, F = evaluate(fused(s, impl), np.array([[0, 0, 0], [2, 0, 0.0]]))
    force = ONE_4PI_EPS0 * -0.75 / 4.0
    assert_vec([-force, 0, 0], F[0], TOL)
    assert_vec([force, 0, 0], F[1], TOL)
    assert_tol(ONE_4PI_EPS0 * -0.75 / 2.0, E, TOL)


def test_lj(impl):
    s, _ = nb_system([(0, 1.2, 1), (0, 1.4, 2)])
    E, F = evaluate(fused(s, impl), np.array([[0, 0, 0], [2, 0, 0.0]]))
    x, eps = 1.3 / 2.0, np.sqrt(2.0)
    force = 4.0 * eps * (12 * x**12 - 6 * x**6) / 2.0
    assert_vec([-force, 0, 0], F[0], TOL)
    assert_vec([force, 0, 0], F[1], TOL)
    assert_tol(4.0 * eps * (x**12 - x**6), E, TOL)


def chain_14(impl, method, cutoff, rf, xyz_of, q):
    for i in range(1, 5):
        xyz = xyz_of(i)
        r = np.linalg.norm(xyz[i] - xyz[0])
        for kind in ("lj", "coulomb"):
            params = [(0, 1.5, 0)] * 5
            if kind == "lj":
                params[0] = params[i] = (0, 1.5, 1)
            else:
                params[0] = params[i] = (q, 1.5, 0)
            s, nb = nb_system(params, method, cutoff, rf=rf, bonds=[(0, 1), (1, 2), (2, 3), (3, 4)])
            f14, s14 = exception_index(nb, 0, 3), exception_index(nb, 1, 4)
            if kind == "lj":
                nb.setExceptionParameters(f14, 0, 3, 0, 1.5, 0.5 if i == 3 else 0.0)
            else:
                nb.setExceptionParameters(f14, 0, 3, q * q / 1.2 if i == 3 else 0, 1.5, 0)
            nb.setExceptionParameters(s14, 1, 4, 0, 1.5, 0)
            E, F = evaluate(fused(s, impl), xyz)
            if kind == "lj":
                x = 1.5 / r
                force, energy = 4.0 * (12 * x**12 - 6 * x**6) / r, 4.0 * (x**12 - x**6)
                scale = 0.5
            else:
                force, energy = ONE_4PI_EPS0 * q * q / r**2, ONE_4PI_EPS0 * q * q / r
                scale = 1 / 1.2
            if i == 3:
                force, energy = force * scale, energy * scale
            if i < 3 or (cutoff and r > cutoff):
                force = energy = 0.0
            d = (xyz[i] - xyz[0]) / r
            assert_vec(-force * d, F[0], TOL)
            assert_vec(force * d, F[i], TOL)
            assert_tol(energy, E, TOL)


def test_exclusions_and_14(impl):
    def xyz_of(i):
        xyz = np.array([[0, j, 0] for j in range(5)], float)
        xyz[i] = [1.0, 0, 0]
        return xyz

    chain_14(impl, NB.NoCutoff, 0.0, None, xyz_of, 2.0)


def test_cutoff_14(impl):
    chain_14(impl, NB.CutoffNonPeriodic, 3.5, 30.0, lambda i: np.array([[j, 0, 0] for j in range(5)], float), 0.7)


@pytest.mark.parametrize("rf", [50.0, 1.0], ids=["krf_nonzero", "krf_zero"])
def test_cutoff(impl, rf):
    """Both krf != 0 and krf == 0 (rfDielectric=1.0, the specialized OBC fast path)."""
    cutoff = 2.9
    s, _ = nb_system([(1.0, 1, 0)] * 3, NB.CutoffNonPeriodic, cutoff, rf=rf)
    E, F = evaluate(fused(s, impl), np.array([[0, 0, 0], [0, 2, 0], [0, 3, 0.0]]))
    krf = (1.0 / cutoff**3) * (rf - 1.0) / (2.0 * rf + 1.0)
    crf = (1.0 / cutoff) * (3.0 * rf) / (2.0 * rf + 1.0)
    force1 = ONE_4PI_EPS0 * (0.25 - 2.0 * krf * 2.0)
    force2 = ONE_4PI_EPS0 * (1.0 - 2.0 * krf * 1.0)
    assert_vec([0, -force1, 0], F[0], TOL)
    assert_vec([0, force1 - force2, 0], F[1], TOL)
    assert_vec([0, force2, 0], F[2], TOL)
    assert_tol(ONE_4PI_EPS0 * (0.5 + krf * 4.0 - crf) + ONE_4PI_EPS0 * (1.0 + krf * 1.0 - crf), E, TOL)


@pytest.mark.parametrize("rf", [78.3, 1.0])
def test_distinct_gb_and_nb_charges(impl, rf):
    """Exercises !sameQ path in pairPassOBC when GB charges differ from NonbondedForce charges."""
    if impl == "fast":
        require_avx512()
    rng = np.random.default_rng(7)
    n, cutoff, box = 24, 1.2, 3.0
    nb_q = rng.uniform(-0.8, 0.8, n)
    gb_q = rng.uniform(-0.8, 0.8, n)
    s, nb = nb_system([(float(nb_q[i]), 0.3, 0.4) for i in range(n)], NB.CutoffPeriodic, cutoff, box=box, rf=rf)
    gb = openmm.GBSAOBCForce()
    gb.setNonbondedMethod(openmm.GBSAOBCForce.CutoffPeriodic)
    gb.setCutoffDistance(cutoff)
    for i in range(n):
        gb.addParticle(float(gb_q[i]), 0.16, 0.85)
    s.addForce(gb)
    xyz = rng.uniform(0.0, box, (n, 3))
    E0, F0 = evaluate(context(s), xyz, box)
    E1, F1 = evaluate(context(fastgb.convert(s, impl=impl, nonbonded=True), "CPU"), xyz, box)
    m = metrics(E0, F0, E1, F1)
    tol = 1e-10 if impl == "reference" else 2e-5
    assert m["eps_F"] <= tol and m["dE_rel"] <= tol, m


def test_periodic(impl):
    cutoff, eps = 2.0, 78.3
    s, _ = nb_system([(1.0, 1, 0)] * 3, NB.CutoffPeriodic, cutoff, box=4.0, exceptions=[(0, 1, 0.0, 1.0, 0.0)])
    E, F = evaluate(fused(s, impl), np.array([[0, 0, 0], [2, 0, 0], [3, 0, 0.0]]), 4.0)
    krf = (1.0 / cutoff**3) * (eps - 1.0) / (2.0 * eps + 1.0)
    crf = (1.0 / cutoff) * (3.0 * eps) / (2.0 * eps + 1.0)
    force = ONE_4PI_EPS0 * (1.0 - 2.0 * krf * 1.0)
    assert_vec([force, 0, 0], F[0], TOL)
    assert_vec([-force, 0, 0], F[1], TOL)
    assert_vec([0, 0, 0], F[2], TOL)
    assert_tol(2 * ONE_4PI_EPS0 * (1.0 + krf * 1.0 - crf), E, TOL)


def test_periodic_exceptions(impl):
    xyz = np.array([[0, 0, 0], [3, 0, 0.0]])
    s, nb = nb_system([(1.0, 1, 0)] * 2, NB.CutoffPeriodic, 2.0, box=4.0, exceptions=[(0, 1, 1.0, 1.0, 0.0)])
    E, F = evaluate(fused(s, impl), xyz, 4.0)
    force = ONE_4PI_EPS0 / 9
    assert_vec([-force, 0, 0], F[0], TOL)
    assert_vec([force, 0, 0], F[1], TOL)
    assert_tol(ONE_4PI_EPS0 / 3, E, TOL)
    nb.setExceptionsUsePeriodicBoundaryConditions(True)
    ctx = fused(s, impl)
    E, F = evaluate(ctx, xyz, 4.0)
    assert_vec([ONE_4PI_EPS0, 0, 0], F[0], TOL)
    assert_vec([-ONE_4PI_EPS0, 0, 0], F[1], TOL)
    assert_tol(ONE_4PI_EPS0, E, TOL)


@pytest.mark.slow
@pytest.mark.parametrize("method", [NB.NoCutoff, NB.CutoffNonPeriodic, NB.CutoffPeriodic])
def test_large_system(method, impl):
    n_mol, box, cutoff, tol = 1600, 40.0, 2.0, 2e-3
    rng = np.random.default_rng(0)
    params = [
        p
        for i in range(n_mol)
        for p in (((-1.0, 0.2, 0.1), (1.0, 0.1, 0.1)) if i < n_mol // 2 else ((-1.0, 0.2, 0.2), (1.0, 0.1, 0.2)))
    ]
    s, _ = nb_system(
        params, method, cutoff, box=box, exceptions=[(2 * i, 2 * i + 1, 0.0, 0.15, 0.0) for i in range(n_mol)]
    )
    bonds = openmm.HarmonicBondForce()
    for i in range(n_mol):
        bonds.addBond(2 * i, 2 * i + 1, 1.0, 0.1)
    s.addForce(bonds)
    xyz = np.repeat(box * rng.random((n_mol, 3)), 2, axis=0)
    xyz[1::2, 0] += 1.0
    pbox = box if method == NB.CutoffPeriodic else None
    E, F = evaluate(fused(s, impl), xyz, pbox)
    E_ref, F_ref = evaluate(context(s), xyz, pbox)
    for k in range(len(xyz)):
        assert_vec(F_ref[k], F[k], tol)
    assert_tol(E_ref, E, tol)


def test_dispersion_correction(impl):
    grid = 5
    box = grid * 0.7
    cutoff = box / 3
    xyz = np.array([[i, j, k] for i in range(grid) for j in range(grid) for k in range(grid)], float) * box / grid
    n = len(xyz)

    def correction(params):
        s, nb = nb_system(params, NB.CutoffPeriodic, cutoff, box=box)
        on = evaluate(fused(s, impl), xyz, box)[0]
        nb.setUseDispersionCorrection(False)
        return on - evaluate(fused(s, impl), xyz, box)[0]

    term1, term2 = (0.5 * 1.1**12 / cutoff**9) / 9, (0.5 * 1.1**6 / cutoff**3) / 3
    assert_tol(8 * np.pi * n * n * (term1 - term2) / box**3, correction([(0, 1.1, 0.5)] * n), 1e-4)
    params = [(0, 1, 1) if i % 2 == 0 else (0, 1.1, 0.5) for i in range(n)]
    n2 = (n + 1) // 2
    n1 = n - n2
    term1 = (n1 * (n1 + 1) // 2) * (0.5 * 1.1**12 / cutoff**9) / 9 + (n2 * (n2 + 1) // 2) * (1 / cutoff**9) / 9
    term2 = (n1 * (n1 + 1) // 2) * (0.5 * 1.1**6 / cutoff**3) / 3 + (n2 * (n2 + 1) // 2) * (1 / cutoff**3) / 3
    sig, eps = 0.5 * (1 + 1.1), np.sqrt(0.5)
    term1 += n1 * n2 * (eps * sig**12 / cutoff**9) / 9
    term2 += n1 * n2 * (eps * sig**6 / cutoff**3) / 3
    pairs = n * (n + 1) // 2
    assert_tol(8 * np.pi * n * n * (term1 - term2) / pairs / box**3, correction(params), 1e-4)
