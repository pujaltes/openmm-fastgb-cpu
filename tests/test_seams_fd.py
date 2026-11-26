"""4-point finite-difference force checks (-dE/dx == F) across all piecewise/SIMD seams:
- close-pair / engulfed boundary
- Ivdw polynomial seams: SERIES2 (u=0.0095), SERIES3 (u=0.040), SERIES4 (u=0.050), SERIES (u=0.25)
- Pass B OBC far-block seam: arg2 = -r^2/(4 B1 B2) * log2(e) = -3.00
- neck step, cutoff, and realistic peptide configurations."""
import numpy as np
import openmm
import pytest

from conftest import require_avx512
from helpers import (
    GB_GROUP,
    context,
    default_box,
    evaluate,
    fastgb,
    finite_diff_4pt,
    load_pdb,
    make_peptide_system,
    make_synthetic_gb,
    metrics,
    near_kink,
    set_groups,
)

H = 1e-4


def _assert_fd_and_ref(system, xyz, atoms, impl, box=None, groups=-1, fd_rel=1e-5, ref_tol=1e-5, h=None):
    if impl == "fast":
        require_avx512()
    has_nb = any(isinstance(f, openmm.NonbondedForce) for f in system.getForces())
    conv = fastgb.convert(system, impl=impl, nonbonded=(has_nb and groups == -1), bonded=(groups == -1))
    ctx = context(conv, "CPU" if impl == "fast" else "Reference")
    E, F = evaluate(ctx, xyz, box, groups=groups)
    E_ref, F_ref = evaluate(context(system, "Reference"), xyz, box, groups=groups)
    m = metrics(E_ref, F_ref, E, F)
    assert m["eps_F"] <= ref_tol and m["dE_rel"] <= ref_tol, m
    step = h if h is not None else (H if impl == "reference" else 5e-4)
    fd = finite_diff_4pt(ctx, xyz, atoms, box=box, groups=groups, h=step)
    Fa = F[atoms]
    rel = float(np.sqrt(((fd - Fa) ** 2).sum() / max((Fa**2).sum(), 1e-300)))
    assert rel <= fd_rel, (rel, fd, Fa)


@pytest.mark.parametrize("umax", [0.0095, 0.040, 0.050, 0.25], ids=["SERIES2", "SERIES3", "SERIES4", "SERIES8"])
@pytest.mark.parametrize("side", [-1, 1], ids=["below_umax", "above_umax"])
@pytest.mark.parametrize("model", ["gbsaobc", "gbn2"])
@pytest.mark.parametrize("impl", ["reference", "fast"])
def test_series_polynomial_seams(umax, side, model, impl):
    """Two 16-atom clusters separated so u = (sr/r)^2 straddles each series threshold (SERIES2/3/4/8)."""
    sr_eff = 0.14
    off = 0.009 if model == "gbsaobc" else 0.0195141
    rad = sr_eff / 0.85 + off
    # Distance r where (sr/r)^2 == umax * (1 + side * 0.08): strictly on one side of the tile threshold
    u_target = umax * (1.0 + side * 0.08)
    r_sep = sr_eff / np.sqrt(u_target)
    rng = np.random.default_rng(42)
    c0 = rng.uniform(-0.04, 0.04, (16, 3))
    c1 = rng.uniform(-0.04, 0.04, (16, 3)) + np.array([r_sep, 0.0, 0.0])
    xyz = np.vstack([c0, c1])
    ps = [(0.5 if i % 2 == 0 else -0.5, rad, 0.85) for i in range(32)]
    s = make_synthetic_gb(model, ps, method=0, kappa=0.0, sa=True, nonbonded=False)
    atoms = [0, 1, 16, 17]
    _assert_fd_and_ref(
        s,
        xyz,
        atoms,
        impl,
        fd_rel=1e-6 if impl == "reference" else 2.5e-4,
        ref_tol=1e-10 if impl == "reference" else 1e-5,
    )


@pytest.mark.parametrize("arg2_target", [-3.3, -3.03, -2.97, -2.6], ids=["far", "just_far", "just_near", "near"])
@pytest.mark.parametrize("impl", ["reference", "fast"])
def test_pass_b_obc_far_block_seam(arg2_target, impl):
    """Pass B OBC far-block branch (maxArg <= -3.00 -> certified deg-3 (1+u)^(-3/2)) with fused NonbondedForce."""
    # Non-overlapping 4x2x2 clusters (0.4 nm spacing, avoiding LJ clashes) separated so inter-cluster arg2 straddles -3.00.
    B_est = 0.165
    r_sep = np.sqrt(-4.0 * B_est * B_est * arg2_target / np.log2(np.e))
    grid = np.array([[0.4 * ix, 0.4 * iy, 0.4 * iz] for ix in range(4) for iy in range(2) for iz in range(2)], float)
    grid -= grid.mean(axis=0)
    c0 = grid
    c1 = grid + np.array([r_sep + 1.2, 0.0, 0.0])  # closest pair between clusters sits right at r_sep
    xyz = np.vstack([c0, c1])
    ps = [(0.6 if i % 2 == 0 else -0.6, 0.16, 0.8) for i in range(32)]
    s = make_synthetic_gb(
        "gbsaobc", ps, method=1, cutoff=3.5, sa=True, nonbonded=True, rf_dielectric=1.0
    )
    _assert_fd_and_ref(
        s,
        xyz,
        [0, 5, 16, 21],
        impl,
        fd_rel=1e-6 if impl == "reference" else 2.5e-4,
        ref_tol=1e-10 if impl == "reference" else 2e-5,
    )


@pytest.mark.parametrize("model", ["obc2xml", "gbn2", "gb99dms"])
@pytest.mark.parametrize("impl", ["reference", "fast"])
def test_close_pair_and_neck_seams_fd(model, impl):
    """FD check across close-pair exactBatch region (r < or + |sr| and L=or vs L=|r-sr|) and neck region."""
    ps = [
        (0.5, 0.18, 0.85),
        (-0.5, 0.15, 0.90),
        (0.3, 0.16, -0.703469 if model == "gb99dms" else 0.80),
        (-0.3, 0.14, 1.10),
    ]
    # Pair (0,1) at 0.23 nm (close/exactBatch), (0,2) at 0.55 nm (neck active), (0,3) at 1.05 nm (neck off)
    xyz = np.array([[0.0, 0.0, 0.0], [0.23, 0.0, 0.0], [0.0, 0.55, 0.0], [0.0, 0.0, 1.05]])
    s = make_synthetic_gb(model, ps, method=1, cutoff=1.4, kappa=0.7 if model != "obc2xml" else 0.0, sa=True)
    _assert_fd_and_ref(
        s,
        xyz,
        [0, 1, 2, 3],
        impl,
        fd_rel=1e-6 if impl == "reference" else 2.5e-4,
        ref_tol=1e-10 if impl == "reference" else 1e-5,
    )


@pytest.mark.parametrize("model", ["gbsaobc", "obc2xml", "gbn2", "gb99dms"])
@pytest.mark.parametrize("method", ["nocutoff", "periodic"])
@pytest.mark.parametrize("impl", ["reference", "fast"])
def test_peptide_finite_differences(model, method, impl):
    """4-point FD on >= 25 kink-free atoms of edge9 (and pep16 for gbsaobc/gb99dms) against GB-group forces."""
    if impl == "fast":
        require_avx512()
    top_name = "pep16" if model in ("gbsaobc", "gb99dms") and method == "periodic" else "edge9"
    _, xyz = load_pdb(top_name)
    rc = 1.6
    box = default_box(xyz, rc) if method == "periodic" else None
    kappa = 0.7 if model in ("gbn2", "gb99dms") else 0.0
    orig = set_groups(make_peptide_system(top_name, model, method, cutoff=rc, kappa=kappa, box=box))
    gb = next(f for f in orig.getForces() if f.getForceGroup() == GB_GROUP)
    info = fastgb.parse_gbsaobc(gb) if isinstance(gb, openmm.GBSAOBCForce) else fastgb.parse_customgb(gb)
    P = info["particles"]
    rc_eff = info["cutoff"] if info["method"] else None

    def engulfed(a):
        d = xyz - xyz[a]
        if box is not None:
            L = np.broadcast_to(np.asarray(box, float), (3,))
            d -= L * np.round(d / L)
        r = np.sqrt((d**2).sum(1))
        r[a] = np.inf
        return bool(np.any(P[a, 1] < P[:, 2] - r) or np.any(P[:, 1] < P[a, 2] - r))

    step = H if impl == "reference" else 5e-4
    rng = np.random.default_rng(len(xyz))
    atoms = [
        int(a)
        for a in rng.permutation(len(xyz))
        if not engulfed(a)
        and not near_kink(a, xyz, box, P, rc_eff, info["model"]["neckCut"], info["model"]["offset"], margin=5 * step)
    ][:25]
    assert len(atoms) >= 15

    conv = set_groups(fastgb.convert(orig, impl=impl, nonbonded=False, bonded=False))
    ctx = context(conv, "CPU" if impl == "fast" else "Reference")
    _, F = evaluate(ctx, xyz, box, groups=1 << GB_GROUP)
    fd = finite_diff_4pt(ctx, xyz, atoms, box=box, groups=1 << GB_GROUP, h=step)
    Fa = F[atoms]
    rel = float(np.sqrt(((fd - Fa) ** 2).sum() / (Fa**2).sum()))
    worst = float(np.abs(fd - Fa).max() / np.sqrt((F**2).sum(1).mean()))
    lim_rel = 1e-6 if impl == "reference" else 2.5e-4
    lim_worst = 1e-5 if impl == "reference" else 5e-4
    assert rel < lim_rel and worst < lim_worst, (top_name, model, method, impl, rel, worst)
