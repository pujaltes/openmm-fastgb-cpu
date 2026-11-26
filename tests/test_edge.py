"""Boundary & edge torture tests: cluster-tail sizes N=1..65, Ivdw/engulfed/neck branches, rc +- 1 ULP,
L/2 and L~2*rc thresholds, pre-wrapped coordinates (+-1..5 L), t.wrap/t.inner, row-block skipping,
excluded-pair ring wrap + exclFar + exclNonEmpty, zero charges/LJ, and energy-only bit-exactness."""
import itertools
import json

import numpy as np
import openmm
import pytest
from openmm import unit

from conftest import require_avx512
from helpers import (
    GB_CLASSES,
    context,
    evaluate,
    fastgb,
    load_pdb,
    make_peptide_system,
    make_synthetic_gb,
    metrics,
)

OFF_OBC = 0.009
H = (0.788440, 0.798699, 0.437334)
REF_TOL = 1e-10
FAST_TOL = 1e-5


def _check(system, xyz, impl="reference", box=None):
    if impl == "fast":
        require_avx512()
    E0, F0 = evaluate(context(system, "Reference"), xyz, box)
    conv = fastgb.convert(system, impl=impl)
    E1, F1 = evaluate(context(conv, "CPU" if impl == "fast" else "Reference"), xyz, box)
    tol = REF_TOL if impl == "reference" else FAST_TOL
    scale_f = max(float(np.abs(F0).max()), 1.0)
    scale_e = max(abs(E0), 1.0)
    m = metrics(E0, F0, E1, F1)
    assert np.abs(F1 - F0).max() <= tol * scale_f, m
    assert abs(E1 - E0) <= tol * scale_e, m
    return m


# --- 1. Cluster-tail atom counts (1..65) covering SIMD widths 8/16, ROWS=4, HOLD=8 RowSums ---

@pytest.mark.parametrize("n", [1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65])
@pytest.mark.parametrize("model", ["gbsaobc", "gb99dms"])
@pytest.mark.parametrize("method", [1, 2], ids=["nonperiodic", "periodic"])
def test_cluster_tail_sizes(n, model, method):
    require_avx512()
    rng = np.random.default_rng(100 + n)
    rc = 1.0
    box = (2.2, 2.5, 2.8) if method == 2 else None
    ps = [
        (float(rng.normal(0, 0.5)), float(rng.uniform(0.11, 0.21)), float(rng.uniform(0.6, 1.3)))
        for _ in range(n)
    ]
    xyz = rng.uniform(0.0, 1.8, (n, 3))
    excs = [(i, i + 1, 0.0, 0.3, 0.0) for i in range(n - 1)]
    s = make_synthetic_gb(
        model,
        ps,
        method=method,
        cutoff=rc,
        kappa=0.7 if model == "gb99dms" else 0.0,
        box=box,
        nonbonded=True,
        exceptions=excs,
    )
    _check(s, xyz, impl="fast", box=box)


# --- 2. Ivdw, engulfed, on-condition, radius near offset, and neck-step branches ---

@pytest.mark.parametrize("model", ["gbn2", "gb99dms"])
@pytest.mark.parametrize("kappa", [0.0, 0.7])
@pytest.mark.parametrize(
    "case",
    ["zero_branch", "L_is_or", "engulfed_r_lt_sr", "negative_sr", "tiny_radius", "big_radius", "coincident_far"],
)
@pytest.mark.parametrize("impl", ["reference", "fast"])
def test_ivdw_branches(model, kappa, case, impl):
    off = GB_CLASSES[model].OFFSET
    A = (0.4, 0.20, 0.8, *H)
    if case == "zero_branch":
        r, ps = 0.06, [A, (-0.3, 0.10, 0.5, *H)]
        assert 0.06 + 0.5 * (0.10 - off) < 0.20 - off
    elif case == "L_is_or":
        r, ps = 0.20, [(0.4, 0.17, 0.8, *H), (-0.3, 0.18, 0.62, *H)]
    elif case == "engulfed_r_lt_sr":
        r, ps = 0.05, [(0.4, 0.10, 0.8, *H), (-0.3, 0.20, 0.95, *H)]
    elif case == "negative_sr":
        r, ps = 0.25, [(0.4, 0.18, -0.703469, *H), (-0.3, 0.15, 1.06, *H)]
    elif case == "tiny_radius":
        r, ps = 0.22, [(0.4, 0.06, 0.5, *H), (-0.3, 0.15, 0.5, *H)]
    elif case == "big_radius":
        r, ps = 0.30, [(0.4, 0.25, 0.5, *H), (-0.3, 0.21, 0.5, *H)]
    else:
        r, ps = 1.30, [A, (-0.3, 0.15, 0.7, *H)]
    xyz = np.array([[0.0, 0.0, 0.0], [r, 0.0, 0.0]])
    _check(make_synthetic_gb(model, ps, method=0, kappa=kappa), xyz, impl=impl)


@pytest.mark.parametrize("form", ["gbsaobc", "obc2xml"])
@pytest.mark.parametrize("sign,swap", list(itertools.product([-1, 1], [False, True])))
@pytest.mark.parametrize("impl", ["reference", "fast"])
def test_obc_engulfed_and_on_condition(form, sign, swap, impl):
    # Engulfed boundary
    S, B = (0.4, 0.12, 0.8), (-0.3, 0.2, 1.4)
    r_eng = (B[1] - OFF_OBC) * B[2] - (S[1] - OFF_OBC) + sign * 1e-9
    xyz = np.array([[0.0, 0, 0], [r_eng, 0, 0]])
    xyz, ps = (xyz[::-1], [B, S]) if swap else (xyz, [S, B])
    _check(make_synthetic_gb(form, ps), xyz, impl=impl)

    # Strict on-condition boundary
    B2, S2 = (0.4, 0.2, 0.8), (-0.3, 0.12, 0.5)
    r_on = (B2[1] - OFF_OBC) - (S2[1] - OFF_OBC) * S2[2] + sign * 1e-9
    xyz2 = np.array([[0.0, 0, 0], [r_on, 0, 0]])
    xyz2, ps2 = (xyz2[::-1], [S2, B2]) if swap else (xyz2, [B2, S2])
    _check(make_synthetic_gb(form, ps2), xyz2, impl=impl)


@pytest.mark.parametrize("form", ["gbsaobc", "obc2xml"])
@pytest.mark.parametrize("swap", [False, True])
def test_deeply_engulfed_fast(form, swap):
    xyz = np.array([[0.0, 0, 0], [0.1, 0, 0]])
    a, b = (0.4, 0.12, 0.8), (-0.3, 0.3, 1.5)
    xyz, ps = (xyz[::-1], [b, a]) if swap else (xyz, [a, b])
    _check(make_synthetic_gb(form, ps), xyz, impl="fast")


@pytest.mark.parametrize("model", ["gbn2", "gb99dms"])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("impl", ["reference", "fast"])
def test_neck_step_edge(model, sign, impl):
    ra, rb, neckcut = 0.17, 0.13, 0.68
    r = ra + rb + neckcut + sign * 1e-6
    xyz = np.array([[0.0, 0, 0], [r, 0, 0]])
    ps = [(0.4, ra, 0.8, *H), (-0.3, rb, 0.9, *H)]
    _check(make_synthetic_gb(model, ps, kappa=0.7), xyz, impl=impl)


@pytest.mark.parametrize("form", ["gbsaobc", "obc2xml"])
@pytest.mark.parametrize("excess", [1e-3, 1e-6])
@pytest.mark.parametrize("impl", ["reference", "fast"])
def test_radius_near_offset_and_at_offset(form, excess, impl):
    xyz = np.array([[0.0, 0, 0], [0.15, 0, 0], [0.1, 0.2, 0]])
    ps = [(0.3, OFF_OBC + excess, 0.8), (-0.5, 0.15, 0.8), (0.2, 0.12, 0.85)]
    _check(make_synthetic_gb(form, ps), xyz, impl=impl)
    with pytest.raises(fastgb.FastGBError, match="offset radii"):
        fastgb.convert(make_synthetic_gb(form, [(0.3, OFF_OBC, 0.8), (-0.5, 0.15, 0.8)]), impl="reference")


# --- 3. Cutoff +-1 ULP / fixCutoff2, L/2, L~2*rc, pre-wrapped coords, t.inner/t.wrap ---

@pytest.mark.parametrize("form", ["gbsaobc", "obc2xml", "gb99dms"])
@pytest.mark.parametrize("nonbonded", [False, True])
@pytest.mark.parametrize("method", [1, 2])
@pytest.mark.parametrize("delta", ["m1e6", "m1ulp", "exact", "p1ulp", "p1e6"])
@pytest.mark.parametrize("impl", ["reference", "fast"])
def test_cutoff_edge_and_band(form, nonbonded, method, delta, impl):
    """Exact r == rc, +-1 ULP, and +-1e-6 nm (fixCutoff2 band) across inclusive/exclusive cutoff conventions."""
    rc = 1.2
    x = {
        "m1e6": rc - 1e-6,
        "m1ulp": float(np.nextafter(rc, -np.inf)),
        "exact": rc,
        "p1ulp": float(np.nextafter(rc, np.inf)),
        "p1e6": rc + 1e-6,
    }[delta]
    box = 2 * rc * 1.005 if method == 2 else None
    xyz = np.array([[0.0, 0, 0], [x, 0, 0], [0.4, 0.3, 0.2]])
    ps = [(0.4, 0.17, 0.8), (-0.3, 0.13, 0.9), (0.2, 0.15, 0.7)]
    _check(make_synthetic_gb(form, ps, method, rc, box=box, nonbonded=nonbonded), xyz, impl=impl, box=box)


@pytest.mark.parametrize("form", ["gbsaobc", "obc2xml"])
@pytest.mark.parametrize("ulp", [-1, 0, 1])
def test_close_pair_at_cutoff(form, ulp):
    rc = 0.5
    x = rc if ulp == 0 else float(np.nextafter(rc, ulp * np.inf))
    s = make_synthetic_gb(form, [(0.4, 0.3, 1.0), (-0.3, 0.3, 1.0), (0.2, 0.15, 0.7)], 1, rc)
    _check(s, np.array([[0.0, 0, 0], [x, 0, 0], [0.2, 0.25, 0]]), impl="fast")


@pytest.mark.parametrize("form", ["gbsaobc", "obc2xml", "gb99dms"])
@pytest.mark.parametrize("dx", ["half", "half_minus", "half_plus", "across"])
@pytest.mark.parametrize("impl", ["reference", "fast"])
def test_minimum_image_at_half_box(form, dx, impl):
    rc = 1.0
    L = 2 * rc
    x = {"half": L / 2, "half_minus": L / 2 - 1e-6, "half_plus": L / 2 + 1e-6, "across": L - 0.02}[dx]
    xyz = np.array([[0.0, 0.3, 0.3], [x, 0.3, 0.3], [0.01, L - 0.05, 0.3], [L - 0.3, 0.02, L - 0.01]])
    ps = [(0.4, 0.17, 0.8), (-0.3, 0.13, 0.9), (0.2, 0.15, 0.7), (-0.1, 0.12, 1.4)]
    _check(make_synthetic_gb(form, ps, 2, rc, box=L, nonbonded=True), xyz, impl=impl, box=L)


@pytest.mark.parametrize("impl,form", [("fast", "gbsaobc"), ("reference", "gbsaobc"), ("scalar", "gb99dms")])
def test_box_below_2rc(impl, form):
    if impl == "fast":
        require_avx512()
    xyz = np.array([[0.0, 0, 0], [0.5, 0, 0]])

    def run(nonbonded, box, which=impl):
        s = make_synthetic_gb(form, [(0.4, 0.17, 0.8), (-0.3, 0.13, 0.9)], 2, 1.0, box=2.0, nonbonded=nonbonded)
        return evaluate(context(fastgb.convert(s, impl=which)), xyz, box)

    tol = FAST_TOL if impl == "scalar" else 0.0
    for nonbonded, box in ((True, float(np.nextafter(2.0, 0))), (False, 1.5)):
        (E, F), (E0, F0) = run(nonbonded, box), run(nonbonded, box, "reference")
        assert abs(E - E0) <= tol * abs(E0) and np.abs(F - F0).max() <= tol * np.abs(F0).max()
    with pytest.raises(openmm.OpenMMException, match="less than twice the nonbonded cutoff"):
        run(True, 1.999998)


@pytest.mark.parametrize("model", ["gbsaobc", "gb99dms"])
def test_prewrapped_multi_box_coordinates(model):
    """Atoms shifted by +-1..5 box lengths along orthorhombic axes must match Reference and unshifted coords."""
    require_avx512()
    rng = np.random.default_rng(23)
    n, rc = 35, 1.1
    box = (2.4, 2.9, 3.5)
    ps = [(float(rng.normal(0, 0.5)), float(rng.uniform(0.11, 0.2)), float(rng.uniform(0.7, 1.2))) for _ in range(n)]
    xyz = rng.uniform(0.0, 1.0, (n, 3)) * np.array(box)
    shifts = rng.integers(-5, 6, (n, 3)) * np.array(box)
    s = make_synthetic_gb(model, ps, 2, rc, kappa=0.7 if model == "gb99dms" else 0.0, box=box, nonbonded=True)
    _check(s, xyz + shifts, impl="fast", box=box)


@pytest.mark.parametrize("form", ["gbsaobc", "obc2xml"])
@pytest.mark.parametrize("box", [None, 10.0, 5.0], ids=["nonperiodic", "periodic", "wrap"])
@pytest.mark.parametrize("ulp", [-1, 0, 1])
def test_block_at_cutoff_and_profile(form, box, ulp, tmp_path, monkeypatch):
    """Row-block skipping (marked_B/marked_C via FASTGB_PROFILE) with only pair (4, 16) at r = rc +- 1 ULP."""
    require_avx512()
    rc = 1.2
    x = rc if ulp == 0 else float(np.nextafter(rc, ulp * np.inf))
    k, z = np.arange(16), np.zeros(16)
    xyz = np.zeros((32, 3))
    xyz[:16] = np.where(
        (k // 4 == 1)[:, None],
        np.c_[-0.3 * (k % 4), z, z],
        np.c_[-1.0 - 0.3 * (k % 4), 0.4 * (k // 4 - 1), z + 0.3],
    )
    xyz[16:] = np.c_[x + 0.3 * (k % 4), 0.3 * (k // 4), z]
    ps = [(0.0, 0.15, 0.8)] * 32
    ps[4], ps[16] = (0.5, 0.15, 0.8), (-0.5, 0.15, 0.8)
    monkeypatch.setenv("FASTGB_PROFILE", "1")
    monkeypatch.setenv("FASTGB_PROFILE_FILE", str(tmp_path / "prof.jsonl"))
    _check(make_synthetic_gb(form, ps, 1 if box is None else 2, rc, box=box, nonbonded=True), xyz, impl="fast", box=box)
    prof = json.loads((tmp_path / "prof.jsonl").read_text())
    blocks = 12 if box == 5.0 else 9
    assert prof["tiles"] == 3 and prof["marked_B"] == blocks and prof["marked_C"] == blocks, prof


def test_inner_tile_transition():
    """Off-diagonal tiles strictly inside cutoff - margin (t.inner=1) vs straddling cutoff (t.inner=0)."""
    require_avx512()
    rng = np.random.default_rng(31)
    rc, box = 2.0, 6.0
    c0 = rng.uniform(-0.1, 0.1, (16, 3))
    c_in = rng.uniform(-0.1, 0.1, (16, 3)) + np.array([1.2, 0.0, 0.0])     # max pair < 1.5 < rc - margin -> t.inner=1
    c_cut = rng.uniform(-0.1, 0.1, (16, 3)) + np.array([1.95, 0.0, 0.0])   # straddles rc -> t.inner=0
    xyz = np.vstack([c0, c_in, c_cut])
    ps = [(float(rng.normal(0, 0.5)), 0.15, 0.85) for _ in range(48)]
    s = make_synthetic_gb("gbsaobc", ps, 2, rc, box=box, nonbonded=True)
    _check(s, xyz, impl="fast", box=box)


# --- 4. Exclusions: cutoff, exclLoop/noExclLoop, exW=64 ring wrap, exclFar, exclNonEmpty ---

@pytest.mark.parametrize("form", ["gbsaobc", "obc2xml"])
@pytest.mark.parametrize("box", [None, 10.0], ids=["nonperiodic", "periodic"])
@pytest.mark.parametrize("ulp", [-1, 0, 1])
@pytest.mark.parametrize("loop", [None, "1"], ids=["exclLoop", "noExclLoop"])
def test_excluded_at_cutoff(form, box, ulp, loop, monkeypatch):
    require_avx512()
    if loop:
        monkeypatch.setenv("FASTGB_NO_EXCL_LOOP", loop)
    else:
        monkeypatch.delenv("FASTGB_NO_EXCL_LOOP", raising=False)
    rc = 1.2
    x = rc if ulp == 0 else float(np.nextafter(rc, ulp * np.inf))
    xyz = np.array(
        [
            [0, 0, 0],
            [x, 0, 0],
            [0.15, 0.1, 0],
            [0.3, 0, 0.1],
            [1.7, 0, 0],
            [0.1, 0.3, 0],
            [0.4, 0.2, 0],
            [0.3, 0.4, 0.2],
            [2.5, 0.1, 0],
        ],
        float,
    )
    ps = [(0.3, 0.15, 0.8), (-0.3, 0.12, 0.9)] * 4 + [(0.2, 0.5, 1.0)]
    ps[4] = (0.3, 0.5, 1.0)
    excs = [
        (i, j, 0.0, 0.3, 0.0)
        for i, j in [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (2, 5), (3, 6), (4, 8), (5, 6), (5, 7), (6, 7), (7, 8)]
    ]
    s = make_synthetic_gb(form, ps, 1 if box is None else 2, rc, box=box, nonbonded=True, exceptions=excs)
    _check(s, xyz, impl="fast", box=box)


@pytest.mark.parametrize("form", ["gbsaobc", "obc2xml"])
@pytest.mark.parametrize("long_range", [False, True], ids=["chain_ring", "disulfide_exclFar"])
def test_excluded_ring_and_exclfar_and_empty_band(form, long_range):
    """300-atom hairpin: wraps exW=64 slot ring; long_range adds (0,299) & (12,287) beyond exclW (exclFar out-of-order);
    band slots without exclusions exercise exclNonEmpty == 0."""
    require_avx512()
    k = np.arange(150)
    xyz = np.r_[np.c_[0.18 * k, 0 * k, 0 * k], np.c_[0.18 * k[::-1], 0 * k + 0.4, 0 * k + 0.05]]
    ps = [(0.3 * (-1) ** a, 0.15, 0.8) for a in range(300)]
    for a in (0, 12, 287, 299):
        ps[a] = (0.3, 0.3, 1.0)
    # Include a gap with zero exclusions on cluster 5 (atoms 80..95) so exclNonEmpty == 0 slots occur inside exclW,
    # using a non-clashing sigma (0.14 nm < 0.18 nm spacing) on those unexcluded atoms.
    pairs = [(a, a + d) for a in range(300) for d in (1, 2) if a + d < 300 and not (80 <= a < 96)]
    if long_range:
        pairs += [(12, 287), (0, 299)]
    excs = [(i, j, 0.0, 0.3, 0.0) for i, j in pairs]
    nbp = [(p[0], 0.14 if 80 <= i < 96 else 0.3, 0.5) for i, p in enumerate(ps)]
    s = make_synthetic_gb(form, ps, method=0, nonbonded=True, nb_particles=nbp, exceptions=excs)
    _check(s, xyz, impl="fast")


# --- 5. Zero charges / zero LJ and energy-only bit-exactness ---

@pytest.mark.parametrize("model", ["gbsaobc", "gb99dms"])
def test_zero_charges_and_zero_lj(model):
    require_avx512()
    rng = np.random.default_rng(5)
    n = 20
    ps = [(0.0, float(rng.uniform(0.12, 0.2)), 0.85) for _ in range(n)]
    nbp = [(0.0, 0.3, 0.0) for _ in range(n)]
    xyz = rng.uniform(0, 1.0, (n, 3))
    s = make_synthetic_gb(model, ps, method=1, cutoff=1.2, sa=True, nonbonded=True, nb_particles=nbp)
    _check(s, xyz, impl="fast")


@pytest.mark.parametrize("model", ["gbsaobc", "gb99dms"])
def test_energy_only_bit_exact(model):
    require_avx512()
    _, xyz = load_pdb("edge9")
    s = make_peptide_system("edge9", model, "nonperiodic", kappa=0.7 if model == "gb99dms" else 0.0)
    ctx = openmm.Context(
        fastgb.convert(s),
        openmm.LangevinMiddleIntegrator(300, 1, 1e-3),
        openmm.Platform.getPlatformByName("Reference"),
    )
    ctx.setPositions(xyz * unit.nanometer)
    E = [ctx.getState(getEnergy=True, getForces=forces).getPotentialEnergy() for forces in (True, False)]
    assert E[0] == E[1], E
