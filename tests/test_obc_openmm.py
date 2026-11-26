"""Port of OpenMM's TestGBSAOBCForce.h on fastgb (impl='reference' and 'fast', CPU platform)."""
import numpy as np
import openmm
import pytest

from conftest import require_avx512
from helpers import ONE_4PI_EPS0, assert_tol, assert_vec, context, evaluate, fastgb


def obc_system(charges, method=0, cutoff=1.0, box=None, nonbonded=True, **settings):
    s = openmm.System()
    gb, nb = openmm.GBSAOBCForce(), openmm.NonbondedForce()
    for q in charges:
        s.addParticle(1.0)
        gb.addParticle(q, 0.15, 1.0)
        nb.addParticle(q, 1.0, 0.0)
    for k, v in settings.items():
        getattr(gb, "set" + k)(v)
    for f in (gb, nb):
        f.setNonbondedMethod(method)
        f.setCutoffDistance(cutoff)
    s.addForce(gb)
    if nonbonded:
        s.addForce(nb)
    if box is not None:
        s.setDefaultPeriodicBoxVectors(*(openmm.Vec3(*(box if i == k else 0 for i in range(3))) for k in range(3)))
    return s, gb


def fast_context(system, impl):
    if impl == "fast":
        require_avx512()
    return context(fastgb.convert(system, impl=impl), "CPU")


def born_energy(q, radius, solute=1.0, solvent=78.3, surface=2.25936):
    b = radius - 0.009
    return (
        -0.5 * q * q * ONE_4PI_EPS0 * (1 / solute - 1 / solvent) / b
        + 4 * np.pi * surface * (radius + 0.14) ** 2 * (radius / b) ** 6
    )


pytestmark = pytest.mark.parametrize("impl", ["reference", "fast"])


@pytest.mark.parametrize("q,radius", [(0.5, 0.15), (0.4, 0.25)])
def test_single_particle(q, radius, impl):
    s, gb = obc_system([q])
    gb.setParticleParameters(0, q, radius, 1.0)
    E, _ = evaluate(fast_context(s, impl), np.zeros((1, 3)))
    assert_tol(born_energy(q, radius), E, 0.01)


def test_global_settings(impl):
    s, _ = obc_system([0.5], nonbonded=False, SoluteDielectric=2.1, SolventDielectric=35.0, SurfaceAreaEnergy=0.75)
    E, _ = evaluate(fast_context(s, impl), np.zeros((1, 3)))
    assert_tol(born_energy(0.5, 0.15, 2.1, 35.0, 0.75), E, 0.01)


def test_cutoff_and_periodic(impl):
    near = np.array([[0.0, 0, 0], [2, 0, 0]])
    far = near + [[0, 0, 0], [10, 0, 0]]
    F = {}
    for method, box in ((1, None), (2, 10.0)):
        ctx = fast_context(obc_system([-1, 1], method, 3.0, 10.0)[0], impl)
        for tag, xyz in (("near", near), ("far", far)):
            F[method, tag] = evaluate(ctx, xyz, box, energy=False)[1]
    for k in range(2):
        assert_vec(F[1, "near"][k], F[2, "near"][k], 0.01)
        assert_vec(F[1, "near"][k], F[2, "far"][k], 0.01)
        assert_vec(np.zeros(3), F[1, "far"][k], 0.01)


@pytest.mark.parametrize("method", [0, 1, 2])
@pytest.mark.parametrize("i", range(5, 11))
def test_force(i, method, impl):
    n = i**3
    grid = int(np.floor(0.5 + n ** (1 / 3)))
    box = (grid + 1) * 1.1 if method == 2 else None
    s, _ = obc_system([-1 if k % 2 == 0 else 1 for k in range(n)], method, 3.0, box)
    xyz = 1.1 * np.array(np.unravel_index(np.arange(n), (grid,) * 3), dtype=float).T
    xyz += 0.5 * np.random.default_rng(0).random((n, 3))
    ctx = fast_context(s, impl)
    E, F = evaluate(ctx, xyz, box)
    E_ref, F_ref = evaluate(context(s), xyz, box)
    norm = np.sqrt((F**2).sum())
    assert np.sqrt(((F - F_ref) ** 2).sum()) <= 0.001 * norm
    assert_tol(E, E_ref, 1e-3)
    if method == 0:
        delta = 0.3
        step = 0.5 * delta / norm
        E2, _ = evaluate(ctx, xyz - F * step)
        E3, _ = evaluate(ctx, xyz + F * step)
        assert_tol(E2, E3 + norm * delta, 1e-5)
