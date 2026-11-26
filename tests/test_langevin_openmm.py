"""Port of OpenMM's TestLangevinMiddleIntegrator.h onto FastLangevinMiddleIntegrator (Reference and CPU platforms,
both stock-force fallback and fused FastGBForce + FastBondedForce paths)."""
import numpy as np
import openmm
import pytest
from openmm import unit

from conftest import require_avx512
from helpers import fastgb
from fastgb.integrator import fused_integrator

BOLTZ = unit.BOLTZMANN_CONSTANT_kB.value_in_unit(unit.kilojoule / unit.kelvin) * unit.AVOGADRO_CONSTANT_NA._value
pytestmark = pytest.mark.parametrize("platform", ["Reference", "CPU"])


def integrator(temperature, friction, dt):
    require_avx512()
    return fused_integrator(openmm.LangevinMiddleIntegrator(temperature, friction, dt))


def make_context(system, integ, platform):
    props = {"Threads": "1"} if platform == "CPU" else {}
    return openmm.Context(system, integ, openmm.Platform.getPlatformByName(platform), props)


def _with_zero_gb(system):
    """Wrap system with a zero-contribution GBSAOBCForce and convert so the fused step(n) path runs."""
    s = openmm.XmlSerializer.clone(system)
    gb = openmm.GBSAOBCForce()
    gb.setSurfaceAreaEnergy(0.0)
    nb = next((f for f in s.getForces() if isinstance(f, openmm.NonbondedForce)), None)
    if nb is not None:
        gb.setNonbondedMethod(nb.getNonbondedMethod())
        gb.setCutoffDistance(nb.getCutoffDistance())
    for _ in range(s.getNumParticles()):
        gb.addParticle(0.0, 0.15, 1.0)
    s.addForce(gb)
    return fastgb.convert(s, impl="fast", nonbonded="auto", bonded=True)


@pytest.mark.parametrize("fused_forces", [False, True], ids=["fallback", "fused_forces"])
def test_single_bond(platform, fused_forces):
    s = openmm.System()
    s.addParticle(2.0)
    s.addParticle(2.0)
    bond = openmm.HarmonicBondForce()
    bond.addBond(0, 1, 1.5, 1)
    s.addForce(bond)
    if fused_forces:
        s = _with_zero_gb(s)
    integ = integrator(0, 0.1, 0.01)
    ctx = make_context(s, integ, platform)
    x0 = [openmm.Vec3(-1, 0, 0), openmm.Vec3(1, 0, 0)]
    ctx.setPositions(x0)
    freq = np.sqrt(1 - 0.05**2)
    for _ in range(1000):
        st = ctx.getState(getPositions=True, getVelocities=True)
        t = st.getTime()._value
        x, v = st.getPositions(asNumpy=True)._value, st.getVelocities(asNumpy=True)._value
        dist = 1.5 + 0.5 * np.exp(-0.05 * t) * np.cos(freq * t)
        speed = -0.5 * np.exp(-0.05 * t) * (0.05 * np.cos(freq * t) + freq * np.sin(freq * t))
        np.testing.assert_allclose(x, [[-0.5 * dist, 0, 0], [0.5 * dist, 0, 0]], atol=0.02 * max(0.5 * dist, 1))
        np.testing.assert_allclose(v, [[-0.5 * speed, 0, 0], [0.5 * speed, 0, 0]], atol=0.02)
        integ.step(1)
    integ.setFriction(0.0)
    ctx.setPositions(x0)
    st = ctx.getState(getEnergy=True)
    e0 = st.getKineticEnergy()._value + st.getPotentialEnergy()._value
    for _ in range(1000):
        st = ctx.getState(getEnergy=True)
        e = st.getKineticEnergy()._value + st.getPotentialEnergy()._value
        assert abs(e - e0) / max(abs(e0), 1) <= 0.01
        integ.step(1)


def charged_box(mass, q, sigma_eps, periodic):
    s, nb = openmm.System(), openmm.NonbondedForce()
    if periodic:
        s.setDefaultPeriodicBoxVectors(openmm.Vec3(5, 0, 0), openmm.Vec3(0, 5, 0), openmm.Vec3(0, 0, 5))
        nb.setNonbondedMethod(openmm.NonbondedForce.CutoffPeriodic)
    for i in range(8):
        s.addParticle(mass)
        nb.addParticle(q if i % 2 == 0 else -q, *sigma_eps)
    s.addForce(nb)
    x = [openmm.Vec3(2 if i % 2 == 0 else -2, 2 if i % 4 < 2 else -2, 2 if i < 4 else -2) for i in range(8)]
    return s, x


@pytest.mark.parametrize("fused_forces", [False, True], ids=["fallback", "fused_forces"])
def test_temperature(platform, fused_forces):
    temp = 100.0
    s, x = charged_box(2.0, 1.0, (1.0, 5.0), periodic=True)
    if fused_forces:
        s = _with_zero_gb(s)
    integ = integrator(temp, 3.0, 0.01)
    ctx = make_context(s, integ, platform)
    ctx.setPositions(x)
    integ.step(5000)
    steps, ke = 10000, 0.0
    for _ in range(steps):
        ke += ctx.getState(getEnergy=True).getKineticEnergy()._value
        integ.step(1)
    expected = 0.5 * 8 * 3 * BOLTZ * temp
    assert abs(ke / steps - expected) / expected <= 6 / np.sqrt(steps)


def test_constraints(platform):
    s, nb = openmm.System(), openmm.NonbondedForce()
    for i in range(8):
        s.addParticle(10.0)
        nb.addParticle(0.2 if i % 2 == 0 else -0.2, 0.5, 5.0)
    for a, b in ((0, 1), (1, 2), (2, 3), (4, 5), (6, 7)):
        s.addConstraint(a, b, 1.0)
    s.addForce(nb)
    integ = integrator(100.0, 2.0, 0.01)
    integ.setConstraintTolerance(1e-5)
    ctx = make_context(s, integ, platform)
    ctx.setPositions([openmm.Vec3(i // 2, (i + 1) // 2, 0) for i in range(8)])
    ctx.setVelocities([openmm.Vec3(*v) for v in np.random.default_rng(0).random((8, 3)) - 0.5])
    for _ in range(1000):
        x = ctx.getState(getPositions=True).getPositions(asNumpy=True)._value
        for k in range(s.getNumConstraints()):
            a, b, d = s.getConstraintParameters(k)
            assert abs(np.linalg.norm(x[a] - x[b]) - d._value) / max(d._value, 1) <= 1e-4
        integ.step(1)


def test_constrained_massless_particles(platform):
    s = openmm.System()
    s.addParticle(0.0)
    s.addParticle(1.0)
    s.addConstraint(0, 1, 1.5)
    with pytest.raises(openmm.OpenMMException):
        make_context(s, integrator(300.0, 2.0, 0.01), platform)
    s.setParticleMass(1, 0.0)
    integ = integrator(300.0, 2.0, 0.01)
    ctx = make_context(s, integ, platform)
    ctx.setPositions([openmm.Vec3(-1, 0, 0), openmm.Vec3(1, 0, 0)])
    ctx.setVelocitiesToTemperature(300.0)
    integ.step(1)
    assert ctx.getState(getVelocities=True).getVelocities()[0][0]._value == 0.0


def test_random_seed(platform):
    s, x = charged_box(2.0, 1.0, (1.0, 5.0), periodic=False)
    integ = integrator(100.0, 2.0, 0.01)
    ctx = make_context(s, integ, platform)

    def run(seed):
        integ.setRandomNumberSeed(seed)
        ctx.reinitialize()
        ctx.setPositions(x)
        ctx.setVelocities([openmm.Vec3(0, 0, 0)] * 8)
        integ.step(10)
        return ctx.getState(getPositions=True).getPositions(asNumpy=True)._value

    s1, s2, s3, s4 = run(5), run(5), run(10), run(10)
    np.testing.assert_allclose(s1, s2, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(s3, s4, rtol=1e-6, atol=1e-6)
    assert np.all(s1 != s3)


def test_initial_temperature(platform):
    n, target = 50000, 300.0
    s = openmm.System()
    for _ in range(n):
        s.addParticle(1.0)
    ctx = make_context(s, integrator(300, 25, 0.001), platform)
    ctx.setPositions(np.random.default_rng(0).random((n, 3)))
    ctx.setVelocitiesToTemperature(target)
    v = ctx.getState(getVelocities=True).getVelocities(asNumpy=True)._value
    temperature = 2 * (0.5 * (v**2).sum()) / (3 * n * BOLTZ)
    assert abs(temperature - target) / target <= 0.01


def test_force_groups(platform):
    s = openmm.System()
    s.addParticle(1.0)
    for expr, group in (("x", 1), ("y", 2)):
        f = openmm.CustomExternalForce(expr)
        f.addParticle(0)
        f.setForceGroup(group)
        s.addForce(f)
    integ = integrator(0.0, 1.0, 0.01)
    integ.setIntegrationForceGroups(1 << 1)
    ctx = make_context(s, integ, platform)
    ctx.setPositions([openmm.Vec3(0, 0, 0)])
    integ.step(1)
    x = ctx.getState(getPositions=True).getPositions()[0]._value
    assert x[0] < 0 and x[1] == 0 and x[2] == 0
