"""Port of OpenMM's TestCustomGBForce.h patterns onto supported CustomGBForce models (obc2xml, gbn2, gb99dms)."""
import numpy as np
import openmm
import pytest

from conftest import require_avx512
from helpers import (
    GB_GROUP,
    assert_tol,
    assert_vec,
    context,
    evaluate,
    fastgb,
    make_synthetic_gb,
    metrics,
    set_groups,
)


def _check_impl(model, impl):
    if impl == "fast":
        require_avx512()
    if impl == "scalar" and model == "obc2xml":
        pytest.skip("impl='scalar' is GBneck2-family only")


@pytest.mark.parametrize("model", ["obc2xml", "gbn2", "gb99dms"])
@pytest.mark.parametrize("kappa", [0.0, 0.7])
@pytest.mark.parametrize("sa", [True, False])
@pytest.mark.parametrize("impl", ["reference", "fast", "scalar"])
def test_single_particle_and_sa_kappa(model, kappa, sa, impl):
    _check_impl(model, impl)
    ps = [(0.6, 0.17, 0.85)]
    s = make_synthetic_gb(model, ps, method=0, kappa=kappa, sa=sa)
    E0, F0 = evaluate(context(s), np.zeros((1, 3)))
    E1, F1 = evaluate(context(fastgb.convert(s, impl=impl), "CPU"), np.zeros((1, 3)))
    tol = 1e-10 if impl == "reference" else 1e-6
    assert_tol(E0, E1, tol)
    assert_vec(F0[0], F1[0], tol)


@pytest.mark.parametrize("model", ["obc2xml", "gbn2", "gb99dms"])
@pytest.mark.parametrize("impl", ["reference", "fast", "scalar"])
def test_cutoff_and_periodic_orthorhombic(model, impl):
    """Non-cubic orthorhombic box: lattice-vector shift invariance & agreement with Reference."""
    _check_impl(model, impl)
    rng = np.random.default_rng(11)
    n, rc = 24, 1.1
    box = (2.5, 3.1, 3.7)
    ps = [(rng.uniform(-0.8, 0.8), rng.uniform(0.11, 0.21), rng.uniform(0.6, 1.3)) for _ in range(n)]
    xyz = rng.uniform(0.0, 1.0, (n, 3)) * np.array(box)
    s = make_synthetic_gb(model, ps, method=2, cutoff=rc, kappa=0.7, sa=True, box=box, nonbonded=True)
    conv = fastgb.convert(s, impl=impl, nonbonded=True)
    ref_ctx = context(s)
    fast_ctx = context(conv, "CPU")
    E0, F0 = evaluate(ref_ctx, xyz, box)
    E1, F1 = evaluate(fast_ctx, xyz, box)
    m = metrics(E0, F0, E1, F1)
    tol = 1e-10 if impl == "reference" else 2e-5
    assert m["eps_F"] <= tol and m["dE_rel"] <= tol, m

    # Shift each particle by random integer multiples of box vectors: energy/forces must match.
    shifts = rng.integers(-3, 4, size=(n, 3)) * np.array(box)
    E2, F2 = evaluate(fast_ctx, xyz + shifts, box)
    m_shift = metrics(E1, F1, E2, F2)
    assert m_shift["eps_F"] <= (1e-12 if impl == "reference" else 2e-5) and m_shift["dE_rel"] <= tol, m_shift


@pytest.mark.parametrize("model", ["gbn2", "gb99dms"])
@pytest.mark.parametrize("impl", ["reference", "fast", "scalar"])
def test_asymmetric_neck_table_lookup(model, impl):
    """Distinct (radius_i, radius_j) pair inside neck range exercises non-symmetric m0(ri, rj)/d0(ri, rj) entries."""
    _check_impl(model, impl)
    # Radii 0.12 (H) and 0.19 (C) at 0.35 nm sit well inside neckCut=0.68 with distinct neck table rows/cols.
    ps = [
        (0.5, 0.12, 1.4, 0.78, 0.80, 0.43),
        (-0.5, 0.19, 1.1, 0.75, 0.49, 0.21),
        (0.3, 0.18, -0.703469, 0.84, 0.90, 0.39),  # negative sulfur screen
    ]
    xyz = np.array([[0.0, 0.0, 0.0], [0.35, 0.0, 0.0], [0.18, 0.28, 0.05]])
    s = make_synthetic_gb(model, ps, method=0, kappa=0.7, sa=True)
    E0, F0 = evaluate(context(s), xyz)
    E1, F1 = evaluate(context(fastgb.convert(s, impl=impl), "CPU"), xyz)
    m = metrics(E0, F0, E1, F1)
    tol = 1e-10 if impl == "reference" else 1e-5
    assert m["eps_F"] <= tol and m["dE_rel"] <= tol, m


@pytest.mark.parametrize("model", ["obc2xml", "gbn2", "gb99dms"])
@pytest.mark.parametrize("impl", ["reference", "fast"])
def test_force_groups_and_energy_only(model, impl):
    _check_impl(model, impl)
    rng = np.random.default_rng(19)
    ps = [(rng.uniform(-0.6, 0.6), rng.uniform(0.12, 0.19), rng.uniform(0.7, 1.2)) for _ in range(20)]
    xyz = rng.uniform(0.0, 1.4, (20, 3))
    s = set_groups(make_synthetic_gb(model, ps, method=1, cutoff=1.2, kappa=0.7, sa=True, nonbonded=True))
    conv = fastgb.convert(s, impl=impl, nonbonded=False)
    ref_ctx = context(s)
    # LangevinMiddle avoids Verlet's implicit force evaluation on getEnergy-only requests.
    fast_ctx = openmm.Context(
        conv,
        openmm.LangevinMiddleIntegrator(300, 1.0, 1e-3),
        openmm.Platform.getPlatformByName("CPU"),
        {"Threads": "1"},
    )
    fast_ctx.setPositions(xyz)
    E_ref, F_ref = evaluate(ref_ctx, xyz, groups=1 << GB_GROUP)
    st_both = fast_ctx.getState(getEnergy=True, getForces=True, groups=1 << GB_GROUP)
    st_e = fast_ctx.getState(getEnergy=True, getForces=False, groups=1 << GB_GROUP)
    E_both = st_both.getPotentialEnergy()._value
    F_both = st_both.getForces(asNumpy=True)._value
    assert st_e.getPotentialEnergy()._value == E_both
    m = metrics(E_ref, F_ref, E_both, F_both)
    tol = 1e-10 if impl == "reference" else 1e-5
    assert m["eps_F"] <= tol and m["dE_rel"] <= tol, m
