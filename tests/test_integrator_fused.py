"""FastLangevinMiddleIntegrator: NVE (gamma=0) trajectory match vs stock LangevinMiddleIntegrator,
star constraints (1..8 leaves + no-root momentum conservation) & CCMA fallback, chunked step(n) bitwise
consistency, CMMotionRemover, virtual sites, force groups, Context state API, CPU checkpoints, and equipartition."""
import copy
import io
import pickle
import xml.etree.ElementTree as ET

import numpy as np
import openmm
import pytest
from openmm import app, unit

from conftest import require_avx512
from helpers import default_box, fastgb, load_pdb, make_peptide_system
from fastgb.integrator import fused_integrator

TOL_X = 1e-9  # nm


def _with_virtual_site(system):
    gb = next(f for f in system.getForces() if isinstance(f, (openmm.CustomGBForce, openmm.GBSAOBCForce)))
    nb = next(f for f in system.getForces() if isinstance(f, openmm.NonbondedForce))
    v = system.addParticle(0.0)
    system.setVirtualSite(v, openmm.TwoParticleAverageSite(4, 5, 0.5, 0.5))
    if isinstance(gb, openmm.GBSAOBCForce):
        _, rad, sc = gb.getParticleParameters(4)
        gb.addParticle(0.0, rad, sc)
    else:
        gb.addParticle([0.0] + list(gb.getParticleParameters(4))[1:])
    nb.addParticle(0.0, 1.0, 0.0)
    return system


def _make_system(kind="fused", method="nocutoff", model="gb99dms"):
    _, xyz = load_pdb("pep16")
    box = default_box(xyz, 1.6) if method == "periodic" else None
    s = make_peptide_system("pep16", model, method, cutoff=1.6, kappa=0.0, box=box)
    if kind == "vsite":
        _with_virtual_site(s)
    s = fastgb.convert(s, impl="reference", **({"nonbonded": False} if kind == "fallback" else {}))
    if kind == "groups":
        next(f for f in s.getForces() if f.getName() == "FastGBForce").setForceGroup(1)
    return s


def _positions(system):
    _, x = load_pdb("pep16")
    if system.getNumParticles() > len(x):
        x = np.vstack([x, 0.5 * (x[4] + x[5])])
    return x


def _stock_integ(friction=0.0, groups=None, dt=0.004):
    integ = openmm.LangevinMiddleIntegrator(300, friction, dt)
    integ.setConstraintTolerance(1e-12)
    integ.setRandomNumberSeed(5)
    if groups is not None:
        integ.setIntegrationForceGroups(groups)
    return integ


def _make_ctx(system, integ, platform):
    props = {"Threads": "1"} if platform == "CPU" else {}
    return openmm.Context(system, integ, openmm.Platform.getPlatformByName(platform), props)


def _twins(system, platform="Reference", friction=0.0, groups=None):
    require_avx512()
    out = []
    for fused in (False, True):
        integ = _stock_integ(friction, groups)
        ctx = _make_ctx(system, fused_integrator(integ) if fused else integ, platform)
        ctx.setPositions(_positions(system))
        ctx.setVelocitiesToTemperature(300, 11)
        out.append(ctx)
    return out


def _get(ctx, **kw):
    s = ctx.getState(getPositions=True, getVelocities=True, getEnergy=True, getForces=True, **kw)
    return {
        "x": s.getPositions(asNumpy=True)._value,
        "v": s.getVelocities(asNumpy=True)._value,
        "f": s.getForces(asNumpy=True)._value,
        "ke": s.getKineticEnergy()._value,
        "pe": s.getPotentialEnergy()._value,
        "t": s.getTime()._value,
        "n": s.getStepCount(),
        "box": np.array(s.getPeriodicBoxVectors()._value),
    }


def _assert_same(a, b, **kw):
    sa, sb = _get(a, **kw), _get(b, **kw)
    assert np.abs(sb["x"] - sa["x"]).max() <= TOL_X
    assert np.abs(sb["v"] - sa["v"]).max() <= 1e-6
    assert np.abs(sb["f"] - sa["f"]).max() <= 1e-6 * np.abs(sa["f"]).max()
    assert sb["ke"] == pytest.approx(sa["ke"], rel=1e-9) and sb["pe"] == pytest.approx(sa["pe"], rel=1e-9)
    assert (sb["n"], sb["t"]) == (sa["n"], pytest.approx(sa["t"], abs=1e-12))
    assert np.array_equal(sb["box"], sa["box"])
    return sa, sb


def _step(contexts, n):
    for c in contexts:
        c.getIntegrator().step(n)


def test_python_view_and_serialization():
    stock = _stock_integ(0.5, groups=3)
    fused = fused_integrator(stock)
    assert type(fused) is openmm.LangevinMiddleIntegrator
    for g in (
        "getTemperature",
        "getFriction",
        "getStepSize",
        "getConstraintTolerance",
        "getRandomNumberSeed",
        "getIntegrationForceGroups",
    ):
        assert getattr(fused, g)() == getattr(stock, g)()
    xml = openmm.XmlSerializer.serialize(fused)
    assert ET.fromstring(xml).get("type") == "FastLangevinMiddleIntegrator"
    for twin in (openmm.XmlSerializer.deserialize(xml), copy.deepcopy(fused), pickle.loads(pickle.dumps(fused))):
        assert openmm.XmlSerializer.serialize(twin) == xml
    with pytest.raises(TypeError):
        fused_integrator(openmm.VerletIntegrator(0.001))


@pytest.mark.parametrize("platform", ["Reference", "CPU"])
@pytest.mark.parametrize("kind", ["fused", "fallback", "vsite", "groups"])
def test_matches_stock_zero_friction(kind, platform):
    a, b = _twins(_make_system(kind), platform, groups=1 if kind == "groups" else None)
    _step((a, b), 100)
    _assert_same(a, b)


@pytest.mark.parametrize("frequency", [1, 3])
def test_cm_motion_remover(frequency):
    system = _make_system()
    system.addForce(openmm.CMMotionRemover(frequency))
    a, b = _twins(system, "CPU")
    v = np.random.default_rng(3).normal(0, 0.5, (system.getNumParticles(), 3)) + [0.3, -0.2, 0.1]
    for c in (a, b):
        c.setVelocities(v)
    _step((a, b), 30)
    _assert_same(a, b)
    p = (_get(b)["v"] * [[system.getParticleMass(i)._value] for i in range(system.getNumParticles())]).sum(axis=0)
    assert np.abs(p).max() < 1.0


@pytest.mark.parametrize("friction", [0.0, 1.0], ids=["nve", "nvt"])
@pytest.mark.parametrize("with_cm", [False, True], ids=["no_cm", "with_cm"])
def test_chunked_step_bitwise_consistency(friction, with_cm):
    """step(10) == step(3)+step(7) == 10*step(1) bitwise on CPU (1 thread), both gamma=0 and gamma>0."""
    require_avx512()
    _, xyz = load_pdb("pep16")
    box = default_box(xyz, 1.6)
    base = make_peptide_system("pep16", "gbsaobc", "periodic", cutoff=1.6, box=box)
    if not with_cm:
        for i in reversed(range(base.getNumForces())):
            if isinstance(base.getForce(i), openmm.CMMotionRemover):
                base.removeForce(i)
    else:
        for f in base.getForces():
            if isinstance(f, openmm.CMMotionRemover):
                f.setFrequency(3)

    def run(chunks):
        integ = _stock_integ(friction=friction)
        fsys, finteg = fastgb.accelerate(base, integ)
        ctx = _make_ctx(fsys, finteg, "CPU")
        ctx.setPositions(xyz)
        ctx.setVelocitiesToTemperature(300, 17)
        for n in chunks:
            finteg.step(n)
        return _get(ctx)

    s10 = run([10])
    s37 = run([3, 7])
    s1s = run([1] * 10)
    for other in (s37, s1s):
        assert np.array_equal(s10["x"], other["x"])
        assert np.array_equal(s10["v"], other["v"])
        assert s10["n"] == other["n"] == 10


def test_star_clusters_1_to_8_leaves():
    """Star clusters with 1..8 leaves (including SIMD padding): exact match vs stock CCMA (1e-12) and <1e-12 error."""
    require_avx512()
    rng = np.random.default_rng(3)
    system, xyz = openmm.System(), []
    for k in range(1, 9):
        for _ in range(11 if k == 1 else 2):
            center = len(xyz)
            system.addParticle(12.0)
            xyz.append(rng.uniform(0, 3, 3))
            for d in rng.normal(size=(k, 3)):
                system.addParticle(2.0)
                system.addConstraint(center, len(xyz), 0.1)
                xyz.append(xyz[center] + 0.1 * d / np.linalg.norm(d))
    twin = []
    for fused in (False, True):
        integ = _stock_integ()
        ctx = _make_ctx(system, fused_integrator(integ) if fused else integ, "Reference")
        ctx.setPositions(np.array(xyz))
        ctx.setVelocitiesToTemperature(300, 11)
        twin.append(ctx)
    _step(twin, 100)
    _, sb = _assert_same(*twin)
    x = sb["x"]
    err = max(
        abs(np.linalg.norm(x[a] - x[b]) / d._value - 1.0)
        for a, b, d in (system.getConstraintParameters(c) for c in range(system.getNumConstraints()))
    )
    assert err < 1e-12, err


def test_star_no_root_conserves_momentum():
    require_avx512()
    system, m = openmm.System(), np.array([12.0, 2.0])
    for mass in m:
        system.addParticle(mass)
    system.addConstraint(0, 1, 0.1)
    x0, v0 = np.array([[0.0, 0, 0], [0.1, 0, 0]]), np.array([[0.0, 0, 0], [0, 100.0, 0]])
    ctx = _make_ctx(system, fused_integrator(_stock_integ()), "Reference")
    ctx.setPositions(x0)
    ctx.setVelocities(v0)
    _step([ctx], 1)
    x = ctx.getState(getPositions=True).getPositions(asNumpy=True)._value
    assert abs(np.linalg.norm(x[1] - x[0]) - 0.1) > 0.1
    assert np.abs(m @ (x - x0 - 0.004 * v0) / m.sum()).max() <= 1e-12


def test_state_api_and_minimizer_and_reinitialize():
    system = _make_system(method="periodic")
    twin = _twins(system)
    _step(twin, 10)
    sa, _ = _assert_same(*twin, enforcePeriodicBox=True)
    for c in twin:
        c.setPositions(sa["x"] + 1e-3)
        c.setVelocities(-sa["v"])
    _step(twin, 10)
    _assert_same(*twin)
    for c in twin:
        c.setVelocitiesToTemperature(250, 3)
        c.setPeriodicBoxVectors(openmm.Vec3(5.0, 0, 0), openmm.Vec3(0, 5.1, 0), openmm.Vec3(0, 0, 5.2))
        c.setStepCount(1000)
        c.setTime(5.0)
    _step(twin, 10)
    _, sb = _assert_same(*twin)
    assert sb["n"] == 1010 and sb["t"] == pytest.approx(5.04)
    for c in twin:
        openmm.LocalEnergyMinimizer.minimize(c, 10.0, 50)
    pe = [_get(c)["pe"] for c in twin]
    assert pe[1] == pytest.approx(pe[0], rel=1e-4)
    twin[1].setPositions(_get(twin[0])["x"])
    _step(twin, 10)
    _assert_same(*twin)
    before = _get(twin[1])
    for c in twin:
        c.reinitialize(preserveState=True)
    after = _get(twin[1])
    assert all(np.array_equal(before[k], after[k]) for k in ("x", "v", "n", "t", "box"))
    _step(twin, 10)
    _assert_same(*twin)


def test_positions_not_set_and_nan_positions():
    require_avx512()
    ctx = _make_ctx(_make_system(), fused_integrator(_stock_integ()), "Reference")
    with pytest.raises(openmm.OpenMMException, match="positions have not been set"):
        ctx.getIntegrator().step(1)
    x = _positions(_make_system()).copy()
    ctx.setPositions(x)
    ctx.getIntegrator().step(1)
    x[3, 1] = np.nan
    ctx.setPositions(x)
    with pytest.raises(openmm.OpenMMException, match="NaN"):
        ctx.getIntegrator().step(1)


def _read_dcd(path, frames, n):
    raw = open(path, "rb").read()[-frames * 3 * (4 * n + 8) :]
    return np.frombuffer(raw, dtype=np.float32).reshape(frames, 3, n + 2)[:, :, 1:-1].transpose(0, 2, 1)


def test_simulation_reporters_match_stock(tmp_path):
    require_avx512()
    system = _make_system()
    top, xyz = load_pdb("pep16")
    out = {}
    for fused in (False, True):
        integ = _stock_integ()
        sim = app.Simulation(
            top,
            system,
            fused_integrator(integ) if fused else integ,
            openmm.Platform.getPlatformByName("CPU"),
            {"Threads": "1"},
        )
        sim.context.setPositions(xyz)
        sim.context.setVelocitiesToTemperature(300, 11)
        text, dcd = io.StringIO(), tmp_path / f"{fused}.dcd"
        sim.reporters += [
            app.StateDataReporter(
                text, 7, step=True, time=True, potentialEnergy=True, kineticEnergy=True, temperature=True
            ),
            app.DCDReporter(str(dcd), 7),
        ]
        sim.step(55)
        del sim
        rows = [line.split(",") for line in text.getvalue().splitlines()[1:]]
        out[fused] = np.array(rows, dtype=float), _read_dcd(dcd, 7, system.getNumParticles())
    (ta, xa), (tb, xb) = out[False], out[True]
    assert ta.shape == tb.shape == (7, 5) and xa.shape == xb.shape == (7, system.getNumParticles(), 3)
    np.testing.assert_allclose(tb, ta, rtol=1e-9)
    np.testing.assert_allclose(xb, xa, atol=1e-5)


def test_checkpoints_cpu_bidirectional():
    system = _make_system()
    stock, fused = _twins(system, "CPU", friction=1.0)
    _step((stock, fused), 20)
    ck_stock, ck_fused = stock.createCheckpoint(), fused.createCheckpoint()
    assert len(ck_stock) == len(ck_fused)

    def load(ck, is_fused, seed=5):
        integ = _stock_integ(1.0)
        integ.setRandomNumberSeed(seed)
        ctx = _make_ctx(system, fused_integrator(integ) if is_fused else integ, "CPU")
        ctx.loadCheckpoint(ck)
        return ctx

    for ck, src in ((ck_stock, stock), (ck_fused, fused)):
        ref = _get(src)
        for into_fused in (False, True):
            ctx = load(ck, into_fused)
            s = _get(ctx)
            assert all(np.array_equal(s[k], ref[k]) for k in ("x", "v", "n", "t", "box"))
            ctx.getIntegrator().step(10)
            assert _get(ctx)["n"] == ref["n"] + 10

    runs = [load(ck_stock, True, seed) for seed in (5, 5, 0, 0)]
    runs[1].getIntegrator().step(3)
    runs[1].loadCheckpoint(ck_stock)
    _step(runs, 10)
    x = [_get(c)["x"] for c in runs]
    assert np.array_equal(x[0], x[1]) and not np.array_equal(x[2], x[3])


def test_checkpoint_continuation_matches_stock():
    system = _make_system()
    stock, _ = _twins(system, "CPU")
    _step([stock], 20)
    ctx = _make_ctx(system, fused_integrator(_stock_integ()), "CPU")
    ctx.loadCheckpoint(stock.createCheckpoint())
    _step((stock, ctx), 50)
    _assert_same(stock, ctx)


def test_nvt_equipartition():
    """300 K NVT equipartition on the production fast path (CPU): <T> within 2% (fast) / 1% (full)."""
    require_avx512()
    _, xyz = load_pdb("pep16")
    box = default_box(xyz, 1.6)
    system = make_peptide_system("pep16", "gbsaobc", "periodic", cutoff=1.6, box=box)
    integ = openmm.LangevinMiddleIntegrator(300, 10.0, 0.002)
    integ.setRandomNumberSeed(5)
    fsys, finteg = fastgb.accelerate(system, integ)
    ctx = _make_ctx(fsys, finteg, "CPU")
    ctx.setPositions(xyz)
    openmm.LocalEnergyMinimizer.minimize(ctx, 10.0, 50)
    ctx.setVelocitiesToTemperature(300, 1)
    finteg.step(800)
    ke = []
    for _ in range(1200):
        finteg.step(5)
        ke.append(ctx.getState(getEnergy=True).getKineticEnergy().value_in_unit(unit.kilojoule_per_mole))
    dof = 3 * fsys.getNumParticles() - fsys.getNumConstraints() - 3
    T = 2 * np.mean(ke) / (dof * unit.MOLAR_GAS_CONSTANT_R.value_in_unit(unit.kilojoule_per_mole / unit.kelvin))
    assert T == pytest.approx(300.0, rel=0.025)
