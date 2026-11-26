"""convert(): template matching rejects mutations and unsupported models, preserves structure/groups,
round-trips XML serialization, and keeps FastBondedForce angles visible to OpenMM CCMA."""
import copy
import xml.etree.ElementTree as ET

import numpy as np
import openmm
import pytest
from openmm import unit
from openmm.app import ForceField

from helpers import (
    context,
    evaluate,
    fastgb,
    load_pdb,
    make_peptide_system,
    make_synthetic_gb,
)


def gbforce(s):
    return next(f for f in s.getForces() if isinstance(f, (openmm.CustomGBForce, openmm.GBSAOBCForce)))


def mutate_value(i, old, new):
    def fn(f):
        name, expr, t = f.getComputedValueParameters(i)
        assert old in expr, (old, expr)
        f.setComputedValueParameters(i, name, expr.replace(old, new, 1), t)

    return fn


def mutate_term(i, old, new):
    def fn(f):
        expr, t = f.getEnergyTermParameters(i)
        assert old in expr, (old, expr)
        f.setEnergyTermParameters(i, expr.replace(old, new, 1), t)

    return fn


MUTATIONS = {
    "neck_poly_100": mutate_value(0, "1+100*(r-", "1+101*(r-"),
    "neck_poly_6": mutate_value(0, "1000000*(r-getd0(radindex1,radindex2))^6", "1000000*(r-getd0(radindex1,radindex2))^4"),
    "neck_index_order": mutate_value(0, "getm0(radindex1,radindex2)", "getm0(radindex2,radindex1)"),
    "ivdw_max_min": mutate_value(0, "L=max(or1, D)", "L=min(or1, D)"),
    "ivdw_quarter": mutate_value(0, "0.25*(r-sr2^2/r)", "0.26*(r-sr2^2/r)"),
    "ivdw_step_arg": mutate_value(0, "step(r+sr2-or1)", "step(r+sr2-or2)"),
    "ivdw_log": mutate_value(0, "0.5*log(L/U)/r", "0.5*log(U/L)/r"),
    "neck_cut_expr": mutate_value(0, "neckCut=0.68", "neckCut=0.68*1"),
    "I_offset_mismatch": mutate_value(0, "; offset=", "; offset=1"),
    "B_tanh": mutate_value(1, "tanh(", "sinh("),
    "B_cubic": mutate_value(1, "gamma*psi^3", "gamma*psi^2"),
    "B_offset_mismatch": mutate_value(1, "offset=0", "offset=1"),
    "self_power": mutate_term(0, "charge^2/B", "charge^2/B^2"),
    "self_kappa_expr": mutate_term(0, "exp(-kappa*B)", "exp(-2*kappa*B)"),
    "self_kappa_value": mutate_term(0, "kappa=0.7", "kappa=0.8"),
    "self_constant": mutate_term(0, "-0.5*138.935485", "-0.5*138.935456"),
    "sa_power": mutate_term(1, "(radius/B)^6", "(radius/B)^4"),
    "sa_offset": mutate_term(1, "radius=or+offset", "radius=or+2*offset"),
    "pair_shift_form": mutate_term(2, "*(1/f-", "*(2/f-"),
    "pair_f": mutate_term(2, "exp(-r^2/(4*B1*B2))", "exp(-r^2/(2*B1*B2))"),
    "pair_dielectric": mutate_term(2, "solventDielectric=78.5", "solventDielectric=80"),
}

OBC_MUTATIONS = {
    "ivdw_max_min": mutate_value(0, "L=max(or1, D)", "L=min(or1, D)"),
    "ivdw_step_arg": mutate_value(0, "step(r+sr2-or1)", "step(r+sr2-or2)"),
    "ivdw_log": mutate_value(0, "0.5*log(L/U)/r", "0.5*log(U/L)/r"),
    "B_alpha": mutate_value(1, "tanh(psi-", "tanh(0.8*psi-"),
    "B_quadratic_sign": mutate_value(1, "psi-0.8*psi^2", "psi+0.8*psi^2"),
    "B_cubic": mutate_value(1, "4.85*psi^3", "4.85*psi^2"),
    "B_offset_mismatch": mutate_value(1, "offset=0.009", "offset=0.01"),
    "self_power": mutate_term(0, "charge^2/B", "charge^2/B^2"),
    "sa_probe_power": mutate_term(1, "(radius+0.14)^2", "(radius+0.14)^3"),
    "pair_f": mutate_term(2, "exp(-r^2/(4*B1*B2))", "exp(-r^2/(2*B1*B2))"),
    "param_name": lambda f: f.setPerParticleParameterName(2, "sr2"),
    "neck_tables": lambda f: f.addTabulatedFunction("getm0", openmm.Discrete2DFunction(1, 1, [0.0])),
}


@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_rejects_gbneck2_mutation(name):
    s = make_peptide_system("edge9", "gb99dms", "nonperiodic", kappa=0.7)
    MUTATIONS[name](gbforce(s))
    with pytest.raises(fastgb.FastGBError):
        fastgb.convert(s, impl="reference", nonbonded=False)


@pytest.mark.parametrize("name", sorted(OBC_MUTATIONS))
def test_rejects_obc2_mutation(name):
    s = make_peptide_system("edge9", "obc2xml", "nocutoff")
    OBC_MUTATIONS[name](gbforce(s))
    with pytest.raises(fastgb.FastGBError):
        fastgb.convert(s, impl="reference", nonbonded=False)


@pytest.mark.parametrize("model", ["gbsaobc", "obc2xml", "gbn2", "gb99dms"])
@pytest.mark.parametrize("method", ["nocutoff", "nonperiodic", "periodic"])
def test_unmutated_accepted(model, method):
    _, xyz = load_pdb("edge9")
    kappas = [0.0] if model == "gbsaobc" else [0.0, 0.7]
    for kappa in kappas:
        s = make_peptide_system("edge9", model, method, kappa=kappa)
        c = fastgb.convert(s, impl="reference", check_positions=xyz, check_tol=1e-10)
        names = [f.getName() for f in c.getForces()]
        assert "FastGBForce" in names
        assert not {"CustomGBForce", "GBSAOBCForce", "NonbondedForce"} & set(names)


@pytest.mark.parametrize(
    "name",
    [
        "computation_type",
        "pair_term_type",
        "global_parameter",
        "param_name",
        "extra_term",
        "extra_table",
        "table_not_square",
        "radindex_fraction",
        "two_gb_forces",
        "kappa_noexp_mismatch",
        "negative_kappa",
    ],
)
def test_rejects_structure(name):
    s = make_peptide_system("edge9", "gb99dms", "nonperiodic", kappa=0.7)
    f = gbforce(s)
    if name == "computation_type":
        n, e, _ = f.getComputedValueParameters(0)
        f.setComputedValueParameters(0, n, e, openmm.CustomGBForce.ParticlePair)
    elif name == "pair_term_type":
        e, _ = f.getEnergyTermParameters(2)
        f.setEnergyTermParameters(2, e, openmm.CustomGBForce.ParticlePair)
    elif name == "global_parameter":
        f.addGlobalParameter("lambda", 1.0)
    elif name == "param_name":
        f.setPerParticleParameterName(1, "orad")
    elif name == "extra_term":
        f.addEnergyTerm("0*B", openmm.CustomGBForce.SingleParticle)
    elif name == "extra_table":
        f.addTabulatedFunction("extra", openmm.Discrete1DFunction([0.0, 1.0]))
    elif name == "table_not_square":
        idx = [f.getTabulatedFunctionName(i) for i in range(f.getNumTabulatedFunctions())].index("getm0")
        nx, ny, v = f.getTabulatedFunction(idx).getFunctionParameters()
        f.getTabulatedFunction(idx).setFunctionParameters(nx * ny, 1, v)
    elif name == "radindex_fraction":
        p = list(f.getParticleParameters(0))
        p[6] += 0.5
        f.setParticleParameters(0, p)
    elif name == "two_gb_forces":
        s.addForce(copy.deepcopy(f))
    elif name == "kappa_noexp_mismatch":
        s = make_peptide_system("edge9", "gb99dms", "nonperiodic", kappa=0.0)
        f = gbforce(s)
        for i in (0, 1, 2):
            e, t = f.getEnergyTermParameters(i)
            f.setEnergyTermParameters(i, e.replace("kappa=0;", "kappa=0.7;"), t)
    elif name == "negative_kappa":
        for i in (0, 1, 2):
            e, t = f.getEnergyTermParameters(i)
            f.setEnergyTermParameters(i, e.replace("kappa=0.7;", "kappa=-0.1;"), t)
    with pytest.raises(fastgb.FastGBError):
        fastgb.convert(s, impl="reference")


@pytest.mark.parametrize("xml", ["gbn.xml", "obc1.xml"])
def test_rejects_other_models(xml):
    top, _ = load_pdb("edge9")
    s = ForceField("amber/protein.ff14SBonlysc.xml", f"implicit/{xml}").createSystem(top)
    with pytest.raises(fastgb.FastGBError):
        fastgb.convert(s, impl="reference")


def test_gbsaobc_rejections():
    s = make_peptide_system("edge9", "gbsaobc", "nocutoff")
    other = make_peptide_system("edge9", "obc2xml", "nocutoff")
    s.addForce(copy.deepcopy(gbforce(other)))
    with pytest.raises(fastgb.FastGBError, match="exactly one"):
        fastgb.convert(s, impl="reference")
    for setter in ("setSoluteDielectric", "setSolventDielectric"):
        s = make_peptide_system("edge9", "gbsaobc", "nocutoff")
        getattr(gbforce(s), setter)(0.0)
        with pytest.raises(fastgb.FastGBError, match="dielectric"):
            fastgb.convert(s, impl="reference")


@pytest.mark.parametrize("form", ["obc2xml", "gbsaobc"])
def test_obc2_scalar_rejected(form):
    with pytest.raises(fastgb.FastGBError, match="impl='scalar'"):
        fastgb.convert(make_peptide_system("edge9", form, "nocutoff"), impl="scalar")


def test_gbsaobc_scalar_engine_rejected_via_xml():
    xml = openmm.XmlSerializer.serialize(
        fastgb.convert(make_peptide_system("edge9", "gbsaobc", "nocutoff"), impl="reference")
    )
    with pytest.raises(openmm.OpenMMException, match="GBSAOBCForce semantics"):
        context(openmm.XmlSerializer.deserialize(xml.replace('impl="reference"', 'impl="scalar"')))


def test_triclinic_box_rejected():
    s = make_synthetic_gb("gbsaobc", [(0.4, 0.15, 0.8), (-0.4, 0.15, 0.8)], method=2, cutoff=1.0, box=3.0)
    s.setDefaultPeriodicBoxVectors(openmm.Vec3(3, 0, 0), openmm.Vec3(0.5, 3, 0), openmm.Vec3(0, 0, 3))
    conv = fastgb.convert(s, impl="reference")
    with pytest.raises(openmm.OpenMMException, match="rectangular"):
        context(conv)


@pytest.mark.parametrize("form", ["gb99dms", "obc2xml", "gbsaobc"])
def test_structure_preserved_and_serialization(form):
    _, xyz = load_pdb("edge9")
    s = make_peptide_system("edge9", form, "nonperiodic", kappa=0.7 if form == "gb99dms" else 0.0)
    for i, f in enumerate(s.getForces()):
        f.setForceGroup(i % 3)
    gb_index = next(
        i for i, f in enumerate(s.getForces()) if isinstance(f, (openmm.CustomGBForce, openmm.GBSAOBCForce))
    )
    c = fastgb.convert(s, impl="reference", check_positions=xyz, nonbonded=False, bonded=False)
    assert c.getNumForces() == s.getNumForces()
    for i, (a, b) in enumerate(zip(s.getForces(), c.getForces())):
        assert a.getForceGroup() == b.getForceGroup()
        if i != gb_index:
            assert openmm.XmlSerializer.serialize(a) == openmm.XmlSerializer.serialize(b)
        else:
            assert b.getName() == "FastGBForce"
    xml = openmm.XmlSerializer.serialize(c)
    el = ET.fromstring(xml).find("Forces/Force[@type='FastGBForce']")
    assert el.get("version") == ("3" if form == "gbsaobc" else "2")
    assert el.find("Model").get("gbsaobc") == ("1" if form == "gbsaobc" else None)
    c2 = openmm.XmlSerializer.deserialize(xml)
    assert openmm.XmlSerializer.serialize(c2) == xml
    E1, F1 = evaluate(context(c), xyz)
    E2, F2 = evaluate(context(c2), xyz)
    assert E1 == E2 and np.array_equal(F1, F2)


def test_self_check_raises():
    _, xyz = load_pdb("edge9")
    s = make_peptide_system("edge9", "gb99dms", "nonperiodic", kappa=0.7)
    with pytest.raises(fastgb.FastGBError):
        fastgb.convert(s, impl="reference", check_positions=xyz, check_tol=0.0)


def test_nonbonded_fusion_rules():
    _, xyz = load_pdb("edge9")
    s = make_peptide_system("edge9", "gbsaobc", "nonperiodic")
    c = fastgb.convert(s, impl="reference", check_positions=xyz, bonded=False)
    assert c.getNumForces() == s.getNumForces() - 1
    assert not any(isinstance(f, openmm.NonbondedForce) for f in c.getForces())
    nb = next(f for f in s.getForces() if isinstance(f, openmm.NonbondedForce))
    nb.setForceGroup(3)
    with pytest.warns(UserWarning):
        c = fastgb.convert(s, impl="reference")
    assert any(isinstance(f, openmm.NonbondedForce) for f in c.getForces())
    with pytest.raises(fastgb.FastGBError):
        fastgb.convert(s, impl="reference", nonbonded=True)
    nb.setForceGroup(0)
    nb.setUseSwitchingFunction(True)
    nb.setSwitchingDistance(1.4)
    with pytest.raises(fastgb.FastGBError):
        fastgb.convert(s, impl="reference", nonbonded=True)


def test_bonded_angles_visible_to_constraints_and_update_rejected():
    """CCMA reads equilibrium angles from HarmonicAngleForce: FastBondedForce subclasses it so constrained Verlet
    steps match stock to rounding, while updateParametersInContext raises."""
    _, xyz = load_pdb("edge9")
    s = make_peptide_system("edge9", "gbsaobc", "nonperiodic")
    c = fastgb.convert(s, impl="reference", nonbonded=False, bonded=True)
    bf = next(f for f in c.getForces() if f.getName() == "FastBondedForce")
    assert isinstance(bf, openmm.HarmonicAngleForce)
    out = []
    for sys_ in (s, c):
        integ = openmm.VerletIntegrator(1 * unit.femtosecond)
        ctx = openmm.Context(sys_, integ, openmm.Platform.getPlatformByName("Reference"))
        ctx.setPositions(xyz * unit.nanometer)
        ctx.setVelocitiesToTemperature(300 * unit.kelvin, 7)
        integ.step(10)
        out.append(ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer))
    assert np.abs(out[0] - out[1]).max() < 1e-12

    ctx = context(c)
    with pytest.raises(openmm.OpenMMException):
        bf.updateParametersInContext(ctx)


def test_bonded_folding_groups_and_serialization():
    _, xyz = load_pdb("edge9")
    s = make_peptide_system("edge9", "gb99dms", "nonperiodic", kappa=0.7)
    c = fastgb.convert(s, impl="reference", check_positions=xyz, nonbonded=True, bonded=True, check_tol=1e-9)
    names = [f.getName() for f in c.getForces()]
    assert names.count("FastBondedForce") == 1
    assert not set(names) & {"HarmonicBondForce", "HarmonicAngleForce", "PeriodicTorsionForce", "NonbondedForce"}
    c2 = openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(c))
    assert openmm.XmlSerializer.serialize(c2) == openmm.XmlSerializer.serialize(c)
    E1, F1 = evaluate(context(c), xyz)
    E2, F2 = evaluate(context(c2), xyz)
    assert E1 == E2 and np.array_equal(F1, F2)

    tors = next(f for f in s.getForces() if isinstance(f, openmm.PeriodicTorsionForce))
    tors.setForceGroup(2)
    with pytest.warns(UserWarning):
        c = fastgb.convert(s, impl="reference", nonbonded=True, bonded=True)
    assert "PeriodicTorsionForce" in [f.getName() for f in c.getForces()]
