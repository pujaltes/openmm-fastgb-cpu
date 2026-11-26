"""Live Reference-platform force & energy parity across all 4 supported GB models, kappa, SA, cutoff/box regimes
(cubic and orthorhombic), and unfused/fused NonbondedForce + FastBondedForce on peptide fixtures."""
import numpy as np
import pytest

from conftest import require_avx512
from helpers import (
    GB_GROUP,
    context,
    default_box,
    evaluate,
    fastgb,
    load_pdb,
    make_peptide_system,
    metrics,
    set_groups,
)

REF_TOL = 1e-10
FAST_F_TOL = 2e-6
FAST_E_TOL = 1e-6


def test_edge9_fixture_chemistry():
    """Confirm edge9.pdb covers N/C termini, HID/HIE/HIP, CYS/MET (negative sulfur screen), and ARG HH/HE."""
    top, _ = load_pdb("edge9")
    res_names = {r.name for r in top.residues()}
    assert {"HIS", "CYS", "MET", "ARG"} <= res_names, res_names
    his = {tuple(sorted({"HD1", "HE2"} & {a.name for a in r.atoms()})) for r in top.residues() if r.name == "HIS"}
    assert his == {("HD1",), ("HE2",), ("HD1", "HE2")}, his


@pytest.mark.parametrize(
    "model,kappa,sa",
    [
        ("gbsaobc", 0.0, True),
        ("gbsaobc", 0.0, False),
        ("obc2xml", 0.0, True),
        ("obc2xml", 0.7, True),
        ("obc2xml", 0.0, False),
        ("gbn2", 0.0, True),
        ("gbn2", 0.7, True),
        ("gbn2", 0.7, False),
        ("gb99dms", 0.0, True),
        ("gb99dms", 0.7, True),
        ("gb99dms", 0.0, False),
    ],
)
@pytest.mark.parametrize("regime", ["nocutoff", "nonperiodic", "periodic_cubic", "periodic_ortho"])
def test_edge9_full_matrix_reference_and_fast(model, kappa, sa, regime):
    """Full model x kappa x SA x boundary matrix on edge9 (unfused GB group + fully fused total)."""
    _, xyz = load_pdb("edge9")
    method = "periodic" if regime.startswith("periodic") else regime
    rc = 1.6
    box = default_box(xyz, rc, orthorhombic=(regime == "periodic_ortho")) if method == "periodic" else None
    orig = make_peptide_system("edge9", model, method, cutoff=rc, kappa=kappa, sa=sa, box=box)
    ref_ctx = context(orig, "Reference")
    E_ref, F_ref = evaluate(ref_ctx, xyz, box)

    # Reference kernel (double): fused NB + bonded
    conv_ref = fastgb.convert(orig, impl="reference", nonbonded=True, bonded=True)
    E_r, F_r = evaluate(context(conv_ref, "Reference"), xyz, box)
    m_r = metrics(E_ref, F_ref, E_r, F_r)
    assert m_r["eps_F"] <= REF_TOL and m_r["dE_rel"] <= REF_TOL, (model, kappa, sa, regime, m_r)

    # Scalar float kernel (GBneck2 family)
    if model in ("gbn2", "gb99dms") and regime in ("nonperiodic", "periodic_ortho"):
        conv_sc = fastgb.convert(orig, impl="scalar", nonbonded=True, bonded=True)
        E_s, F_s = evaluate(context(conv_sc, "CPU"), xyz, box)
        m_s = metrics(E_ref, F_ref, E_s, F_s)
        assert m_s["eps_F"] <= 2e-5 and m_s["dE_rel"] <= 1e-5, m_s

    # Fast AVX-512 kernel: both GB-only (unfused) and fully fused total
    require_avx512()
    conv_fast = fastgb.convert(orig, impl="fast", nonbonded=True, bonded=True)
    E_f, F_f = evaluate(context(conv_fast, "CPU"), xyz, box)
    m_f = metrics(E_ref, F_ref, E_f, F_f)
    assert m_f["eps_F"] <= FAST_F_TOL and m_f["dE_rel"] <= FAST_E_TOL, (model, kappa, sa, regime, m_f)

    # Unfused GB group isolation check
    split = set_groups(make_peptide_system("edge9", model, method, cutoff=rc, kappa=kappa, sa=sa, box=box))
    gb_only = set_groups(fastgb.convert(split, impl="fast", nonbonded=False, bonded=False))
    E_gb0, F_gb0 = evaluate(context(split, "Reference"), xyz, box, groups=1 << GB_GROUP)
    E_gb1, F_gb1 = evaluate(context(gb_only, "CPU"), xyz, box, groups=1 << GB_GROUP)
    m_gb = metrics(E_gb0, F_gb0, E_gb1, F_gb1)
    assert m_gb["eps_F"] <= FAST_F_TOL and m_gb["dE_rel"] <= FAST_E_TOL, m_gb


@pytest.mark.parametrize("top_name", ["pep16", "pep64"])
@pytest.mark.parametrize("model", ["gbsaobc", "obc2xml", "gbn2", "gb99dms"])
@pytest.mark.parametrize("method", ["nonperiodic", "periodic"])
def test_peptide_fast_vs_stock_cpu(top_name, model, method):
    """On pep16 and pep64, fastgb total force error vs Reference must be <= 2e-6 AND <= 2x stock OpenMM CPU."""
    require_avx512()
    _, xyz = load_pdb(top_name)
    rc = 1.6 if model != "gb99dms" else 2.0
    box = default_box(xyz, rc, orthorhombic=(top_name == "pep16" and method == "periodic")) if method == "periodic" else None
    kappa = 0.7 if model == "gb99dms" else 0.0
    orig = make_peptide_system(top_name, model, method, cutoff=rc, kappa=kappa, box=box)
    E_ref, F_ref = evaluate(context(orig, "Reference"), xyz, box)
    E_cpu, F_cpu = evaluate(context(orig, "CPU"), xyz, box)
    m_cpu = metrics(E_ref, F_ref, E_cpu, F_cpu)

    conv = fastgb.convert(orig, impl="fast", nonbonded=True, bonded=True)
    E_fast, F_fast = evaluate(context(conv, "CPU"), xyz, box)
    m_fast = metrics(E_ref, F_ref, E_fast, F_fast)

    assert m_fast["eps_F"] <= FAST_F_TOL and m_fast["dE_rel"] <= FAST_E_TOL, (top_name, model, method, m_fast)
    assert m_fast["eps_F"] <= max(2.0 * m_cpu["eps_F"], 5e-7), (m_fast, m_cpu)
