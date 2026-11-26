"""fastgb: compiled OBC2 / GBneck2 / GB99dms implicit solvent for OpenMM 8.x (CPU and Reference platforms).

    import fastgb
    system = fastgb.convert(system, check_positions=positions)   # returns a converted copy
    system, integrator = fastgb.accelerate(system, integrator)   # + fused forces and fused LangevinMiddle (CPU)

The plugin library is loaded into the running OpenMM with Platform.loadPluginLibrary; nothing in the OpenMM
installation changes."""
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import openmm
from openmm import unit

from . import templates as T
from .integrator import fused_integrator
from .templates import FastGBError

__version__ = "0.1.0"
__all__ = [
    "__version__",
    "accelerate",
    "convert",
    "GroupEnergies",
    "load",
    "parse_customgb",
    "parse_gbsaobc",
    "FastGBError",
]


def _find_lib():
    """FASTGB_LIB, else libFastGB.so next to this package (installed wheel), else repo build/install trees."""
    if os.environ.get("FASTGB_LIB"):
        return os.environ["FASTGB_LIB"]
    here = Path(__file__).resolve().parent
    repo = here.parents[1]
    for cand in (here / "libFastGB.so", repo / "build/libFastGB.so", repo / "install/lib/libFastGB.so"):
        if cand.exists():
            return str(cand)
    raise ImportError("fastgb: libFastGB.so not found (build the plugin or set FASTGB_LIB)")


_LIB = _find_lib()
_loaded = False


def load():
    """Load the plugin library once (registers the kernels on CPU/Reference and the XML serialization proxies)."""
    global _loaded
    if not _loaded:
        openmm.Platform.loadPluginLibrary(_LIB)
        _loaded = True


load()


_METHODS = {openmm.CustomGBForce.NoCutoff: 0, openmm.CustomGBForce.CutoffNonPeriodic: 1,
            openmm.CustomGBForce.CutoffPeriodic: 2}


def _same(values, what):
    vals = [v for v in values if v is not None]
    if any(v != vals[0] for v in vals):
        raise FastGBError(f"inconsistent {what} across expressions: {vals}")
    return vals[0]


def parse_customgb(force):
    """Read a GBneck2-family or OBC2 CustomGBForce into a dict, or raise FastGBError/TemplateMismatch if it is anything
    else. OBC2 is GBneck2 without the neck: a 1x1 zero neck table and alpha, beta, gamma from its B expression."""
    if not isinstance(force, openmm.CustomGBForce):
        raise FastGBError("not a CustomGBForce")
    names = [force.getPerParticleParameterName(i) for i in range(force.getNumPerParticleParameters())]
    obc = names == T.OBC_PARTICLE_PARAMS
    if not obc and names != T.PARTICLE_PARAMS:
        raise FastGBError(f"per-particle parameters {names} != {T.PARTICLE_PARAMS} or {T.OBC_PARTICLE_PARAMS}")
    if force.getNumGlobalParameters() or force.getNumEnergyParameterDerivatives():
        raise FastGBError("global parameters / parameter derivatives are not supported")
    if force.getNonbondedMethod() not in _METHODS:
        raise FastGBError(f"unsupported nonbonded method {force.getNonbondedMethod()}")
    method = _METHODS[force.getNonbondedMethod()]
    cut = method != 0
    cutoff = force.getCutoffDistance().value_in_unit(unit.nanometer)

    # Tabulated neck functions
    tabs = {force.getTabulatedFunctionName(i): force.getTabulatedFunction(i) for i in range(force.getNumTabulatedFunctions())}
    want = set() if obc else {"getd0", "getm0"}
    if set(tabs) != want:
        raise FastGBError(f"tabulated functions {sorted(tabs)} != {sorted(want)}")
    tables = {"getd0": (1, [0.0]), "getm0": (1, [0.0])} if obc else {}
    for key, fn in tabs.items():
        if not isinstance(fn, openmm.Discrete2DFunction):
            raise FastGBError(f"{key} is not a Discrete2DFunction")
        nx, ny, vals = fn.getFunctionParameters()
        if nx != ny or len(vals) != nx * ny:
            raise FastGBError(f"{key}: table is not n x n")
        tables[key] = (nx, [float(v) for v in vals])
    n = _same([tables["getd0"][0], tables["getm0"][0]], "neck table size")

    # Computed values
    if force.getNumComputedValues() != 2:
        raise FastGBError("expected exactly 2 computed values (I, B)")
    (nI, eI, tI), (nB, eB, tB) = (force.getComputedValueParameters(i) for i in range(2))
    if (nI, tI, nB, tB) != ("I", openmm.CustomGBForce.ParticlePairNoExclusions, "B", openmm.CustomGBForce.SingleParticle):
        raise FastGBError("computed values must be I (ParticlePairNoExclusions) then B (SingleParticle)")
    pI = T.match(T.IVDW if obc else T.I_EXPR, eI, "computed value I")
    pB = T.match(T.OBC_B_EXPR if obc else T.B_EXPR, eB, "computed value B")

    # Energy terms: self, [SA], pair
    terms = [force.getEnergyTermParameters(i) for i in range(force.getNumEnergyTerms())]
    if len(terms) not in (2, 3):
        raise FastGBError("expected 2 or 3 energy terms (self, [SA], pair)")
    params = T.PARAMS_CUT if cut else T.PARAMS
    (e_self, t_self), (e_pair, t_pair) = terms[0], terms[-1]
    if t_self != openmm.CustomGBForce.SingleParticle or t_pair != openmm.CustomGBForce.ParticlePairNoExclusions:
        raise FastGBError("energy term computation types do not match the template")
    form_self, pS = T.match_any({"exp": T.SELF_EXP + params, "noexp": T.SELF_NOEXP + params}, e_self, "self energy")
    tail = T.PAIR_TAIL_CUT if cut else T.PAIR_TAIL_NOCUT
    form_pair, pP = T.match_any({"exp": T.PAIR_EXP + tail + params, "noexp": T.PAIR_NOEXP + tail + params}, e_pair,
                                "pair energy")
    pSA = None
    if len(terms) == 3:
        e_sa, t_sa = terms[1]
        if t_sa != openmm.CustomGBForce.SingleParticle:
            raise FastGBError("SA term must be SingleParticle")
        pSA = T.match(T.SA_EXPR + params, e_sa, "SA energy")
    if form_self != form_pair:
        raise FastGBError("self and pair terms disagree on the salt (kappa) form")
    allp = [pS, pP] + ([pSA] if pSA else [])
    model = {
        "offset": _same([pI.get("offset"), pB["offset"]] + [p["offset"] for p in allp], "offset"),
        "neckScale": pI.get("neckScale", 0.0), "neckCut": pI.get("neckCut", 0.0),
        "gbConstant": _same([pS["gbConstant"], pP["gbConstant"]], "GB Coulomb constant"),
        "soluteDielectric": _same([p["soluteDielectric"] for p in allp], "soluteDielectric"),
        "solventDielectric": _same([p["solventDielectric"] for p in allp], "solventDielectric"),
        "kappa": _same([p["kappa"] for p in allp], "kappa"),
        "useSA": 1.0 if pSA else 0.0,
    }
    if form_self == "noexp" and model["kappa"] != 0:
        raise FastGBError("kappa != 0 but the energy terms have no salt screening")
    if model["kappa"] < 0:
        raise FastGBError("kappa < 0")
    if pSA:
        model["saFactor"], model["probeRadius"] = pSA["saFactor"], pSA["probeRadius"]
    if cut:
        model["pairShift"] = pP["pairShift"]
        c = _same([p["cutoff"] for p in allp], "cutoff parameter")
        if abs(c - cutoff) > 1e-12 * cutoff:
            raise FastGBError(f"cutoff in expressions ({c}) != force cutoff ({cutoff})")

    # Particles
    parts = np.array([force.getParticleParameters(i) for i in range(force.getNumParticles())], dtype=float)
    if obc:
        parts = np.array([(q, orr, sr, 1.0, pB["beta"], pB["gamma"], 0) for q, orr, sr in parts], dtype=float)
    if parts.size and (np.any(parts[:, 6] != np.round(parts[:, 6])) or parts[:, 6].min() < 0 or parts[:, 6].max() >= n):
        raise FastGBError("radindex must be an integer in [0, n)")
    if parts.size and np.any(parts[:, 1] <= 0):
        raise FastGBError("offset radii must be positive")
    return {"model": model, "method": method, "cutoff": cutoff, "n": n, "m0": tables["getm0"][1],
            "d0": tables["getd0"][1], "particles": parts}


def parse_gbsaobc(force):
    """Read a built-in GBSAOBCForce into a parse_customgb dict with model["gbsaobc"] = 1: the kernel then reproduces the
    Reference platform's semantics (engulfed term, inclusive cutoff, ONE_4PI_EPS0, no kappa). The OBC-II constants
    and the ACE probe radius are hard-coded in OpenMM (platforms/reference/src/SimTKReference/ObcParameters.cpp)."""
    offset = 0.009
    parts = []
    for i in range(force.getNumParticles()):
        q, radius, scale = force.getParticleParameters(i)
        orr = radius.value_in_unit(unit.nanometer) - offset
        parts.append((q.value_in_unit(unit.elementary_charge), orr, orr * scale, 1.0, 0.8, 4.85, 0))
    parts = np.array(parts, dtype=float)
    if parts.size and np.any(parts[:, 1] <= 0):
        raise FastGBError("offset radii must be positive (radius > 0.009 nm)")
    if not (force.getSoluteDielectric() and force.getSolventDielectric()):
        raise FastGBError("zero solute or solvent dielectric is not supported")
    method = _METHODS[force.getNonbondedMethod()]  # GBSAOBCForce's enum values equal CustomGBForce's
    cutoff = force.getCutoffDistance().value_in_unit(unit.nanometer)
    sa = force.getSurfaceAreaEnergy().value_in_unit(unit.kilojoule_per_mole / unit.nanometer ** 2)
    model = {"gbsaobc": 1.0, "offset": offset, "neckScale": 0.0, "neckCut": 0.0,
             "soluteDielectric": force.getSoluteDielectric(), "solventDielectric": force.getSolventDielectric(),
             "kappa": 0.0, "useSA": 1.0, "saFactor": 4 * np.pi * sa, "probeRadius": 0.14}
    if method:
        model["pairShift"] = 1 / cutoff
    return {"model": model, "method": method, "cutoff": cutoff, "n": 1, "m0": [0.0], "d0": [0.0], "particles": parts}


def parse_nonbonded(el, gb_info, gb_group):
    """Read a serialized NonbondedForce element for fusion, or raise FastGBError if it can't be reproduced exactly."""
    a = el.attrib
    if int(a["method"]) != gb_info["method"]:
        raise FastGBError(f"NonbondedForce method {a['method']} != GB method {gb_info['method']}")
    if gb_info["method"] != 0 and float(a["cutoff"]) != gb_info["cutoff"]:
        raise FastGBError(f"NonbondedForce cutoff {a['cutoff']} != GB cutoff {gb_info['cutoff']}")
    if a.get("useSwitchingFunction", "0") != "0":
        raise FastGBError("NonbondedForce switching function is not supported (use nonbonded=False)")
    if a.get("includeDirectSpace", "1") != "1":
        raise FastGBError("NonbondedForce without direct space is not supported")
    if int(a["forceGroup"]) != gb_group:
        raise FastGBError("NonbondedForce and the GB force are in different force groups (use nonbonded=False)")
    for tag in ("GlobalParameters", "ParticleOffsets", "ExceptionOffsets"):
        sub = el.find(tag)
        if sub is not None and len(sub):
            raise FastGBError(f"NonbondedForce {tag} are not supported (use nonbonded=False)")
    parts = [(float(p.get("q")), float(p.get("sig")), float(p.get("eps"))) for p in el.find("Particles")]
    if len(parts) != len(gb_info["particles"]):
        raise FastGBError("NonbondedForce and the GB force have different particle counts")
    exc = [(int(e.get("p1")), int(e.get("p2")), float(e.get("q")), float(e.get("sig")), float(e.get("eps")))
           for e in el.find("Exceptions")]
    model = {"nbReactionFieldDielectric": float(a["rfDielectric"]),
             "nbDispersionCorrection": 1.0 if a.get("dispersionCorrection", "1") == "1" else 0.0,
             "nbExceptionsPeriodic": 1.0 if a.get("exceptionsUsePeriodic", "0") == "1" else 0.0}
    return {"particles": parts, "exceptions": exc, "model": model}


def _fastgb_element(info, impl, group, name="FastGBForce", nb=None):
    r = repr
    version = "3" if "gbsaobc" in info["model"] else "2"
    el = ET.Element("Force", {"type": "FastGBForce", "version": version, "forceGroup": str(group), "name": name,
                              "method": str(info["method"]), "cutoff": r(float(info["cutoff"])), "impl": impl})
    model = dict(info["model"], **(nb["model"] if nb else {}))
    ET.SubElement(el, "Model", {k: r(float(v)) for k, v in model.items()})
    neck = ET.SubElement(el, "Neck", {"n": str(info["n"])})
    for m0, d0 in zip(info["m0"], info["d0"]):
        ET.SubElement(neck, "E", {"m0": r(m0), "d0": r(d0)})
    if nb:
        nbp = ET.SubElement(el, "NBParticles")
        for q, sig, eps in nb["particles"]:
            ET.SubElement(nbp, "P", {"q": r(q), "sig": r(sig), "eps": r(eps)})
        exc = ET.SubElement(el, "Exceptions")
        for p1, p2, q, sig, eps in nb["exceptions"]:
            ET.SubElement(exc, "E", {"p1": str(p1), "p2": str(p2), "q": r(q), "sig": r(sig), "eps": r(eps)})
    parts = ET.SubElement(el, "Particles")
    for q, orr, sr, a, b, g, ri in info["particles"]:
        ET.SubElement(parts, "P", {"q": r(float(q)), "or": r(float(orr)), "sr": r(float(sr)), "a": r(float(a)),
                                   "b": r(float(b)), "g": r(float(g)), "ri": str(int(ri))})
    return el


_BONDED = ("HarmonicBondForce", "HarmonicAngleForce", "PeriodicTorsionForce")


def _fold_bonded(forces):
    """Replace the HarmonicBond/HarmonicAngle/PeriodicTorsion force elements by one FastBondedForce element (at the
    position of the first). Only if all are in one force group and none uses periodic boundary conditions."""
    els = [e for e in forces if e.get("type") in _BONDED]
    if not els:
        return False
    groups = {e.get("forceGroup", "0") for e in els}
    if len(groups) != 1 or any(e.get("usesPeriodic", "0") != "0" for e in els):
        import warnings
        warnings.warn("fastgb: bonded forces left unfused (different force groups or periodic)")
        return False
    out = ET.Element("Force", {"type": "FastBondedForce", "version": "1", "forceGroup": groups.pop(),
                               "name": "FastBondedForce"})
    bonds, angles, tors = (ET.SubElement(out, t) for t in ("Bonds", "Angles", "Torsions"))
    for e in els:
        t = e.get("type")
        if t == "HarmonicBondForce":
            for b in e.find("Bonds"):
                ET.SubElement(bonds, "B", {"p1": b.get("p1"), "p2": b.get("p2"), "d": b.get("d"), "k": b.get("k")})
        elif t == "HarmonicAngleForce":
            for a in e.find("Angles"):
                ET.SubElement(angles, "A", {k: a.get(k) for k in ("p1", "p2", "p3", "a", "k")})
        else:
            for q in e.find("Torsions"):
                ET.SubElement(tors, "T", {"p1": q.get("p1"), "p2": q.get("p2"), "p3": q.get("p3"), "p4": q.get("p4"),
                                          "n": q.get("periodicity"), "ph": q.get("phase"), "k": q.get("k")})
    first = list(forces).index(els[0])
    for e in els:
        forces.remove(e)
    forces.insert(first, out)
    return True


def convert(system, impl="fast", check_positions=None, check_box=None, check_tol=None, nonbonded="auto",
            bonded=True):
    """Return a copy of `system` with its GB force replaced by a FastGBForce (same force group, same position in the
    force list): a GB99dms/GBneck2/OBC2 CustomGBForce, which must match its template exactly, or a GBSAOBCForce.

    nonbonded: True folds the (single) NonbondedForce into the FastGBForce and removes it; it must use the
    same method, cutoff and force group and no switching function or parameter offsets, else FastGBError. "auto" (default)
    fuses when that is possible and otherwise leaves the NonbondedForce untouched (with a warning). False never fuses.
    bonded: True (default) also replaces HarmonicBondForce + HarmonicAngleForce + PeriodicTorsionForce by one
    FastBondedForce (same formulas, double precision) when they share a force group and are non-periodic.

    check_positions: if given (N x 3, nm or Quantity), evaluate original and converted Systems on the Reference platform
    and raise FastGBError unless total forces/energy agree (rel. RMS force error <= check_tol; default 1e-9 for
    impl='reference', 2e-5 for impl='fast')."""
    gb = [i for i, f in enumerate(system.getForces()) if isinstance(f, (openmm.CustomGBForce, openmm.GBSAOBCForce))]
    if len(gb) != 1:
        raise FastGBError(f"expected exactly one CustomGBForce or GBSAOBCForce, found {len(gb)}")
    force = system.getForce(gb[0])
    obc = isinstance(force, openmm.GBSAOBCForce)
    info = parse_gbsaobc(force) if obc else parse_customgb(force)
    if impl == "scalar" and not info["model"]["neckScale"]:
        raise FastGBError("impl='scalar' supports only GBneck2-family models (use 'fast' or 'reference' for OBC2)")
    root = ET.fromstring(openmm.XmlSerializer.serialize(system))
    forces = root.find("Forces")
    elements = list(forces)
    old = elements[gb[0]]
    if old.get("type") != ("GBSAOBCForce" if obc else "CustomGBForce"):
        raise FastGBError("System XML force order does not match getForces()")
    nb = None
    if nonbonded:
        nbi = [i for i, f in enumerate(system.getForces()) if isinstance(f, openmm.NonbondedForce)]
        try:
            if len(nbi) != 1:
                raise FastGBError(f"expected exactly one NonbondedForce, found {len(nbi)} (use nonbonded=False)")
            if elements[nbi[0]].get("type") != "NonbondedForce":
                raise FastGBError("System XML force order does not match getForces()")
            nb = parse_nonbonded(elements[nbi[0]], info, force.getForceGroup())
        except FastGBError as e:
            if nonbonded is True or (nbi and "force order" in str(e)):
                raise
            if nbi:
                import warnings
                warnings.warn(f"fastgb: NonbondedForce left unfused ({e})")
    forces.remove(old)
    forces.insert(gb[0], _fastgb_element(info, impl, force.getForceGroup(), nb=nb))
    if nb:
        forces.remove(elements[nbi[0]])
    if bonded:
        _fold_bonded(forces)
    new = openmm.XmlSerializer.deserialize(ET.tostring(root, encoding="unicode"))
    if check_positions is not None:
        tol = check_tol if check_tol is not None else (1e-9 if impl == "reference" else 2e-5)
        err = compare_systems(system, new, check_positions, check_box)
        if not (err["eps_F"] <= tol and err["dE_rel"] <= tol):
            raise FastGBError(f"self-check failed: {err} (tolerance {tol})")
    return new


def compare_systems(sys_a, sys_b, positions, box=None, platform="Reference"):
    """Total energy/force agreement of two Systems at `positions` (a = oracle)."""
    if isinstance(positions, unit.Quantity):
        positions = positions.value_in_unit(unit.nanometer)
    positions = np.asarray(positions, dtype=float)
    out = []
    for s in (sys_a, sys_b):
        ctx = openmm.Context(s, openmm.VerletIntegrator(1e-3), openmm.Platform.getPlatformByName(platform))
        if box is not None:
            ctx.setPeriodicBoxVectors(*box)
        ctx.setPositions(positions * unit.nanometer)
        st = ctx.getState(getEnergy=True, getForces=True)
        out.append((st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
                    st.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)))
        del ctx
    (Ea, Fa), (Eb, Fb) = out
    dF2, F2 = ((Fb - Fa) ** 2).sum(1), (Fa ** 2).sum(1)
    return {"eps_F": float(np.sqrt(dF2.sum() / F2.sum())), "eps_max": float(np.sqrt(dF2.max() / F2.mean())),
            "dE": float(abs(Eb - Ea)), "dE_rel": float(abs(Eb - Ea) / max(abs(Ea), 1e-300))}


def accelerate(system, integrator, check_positions=None, check_box=None):
    """Production fast path: return copies (system, integrator) with the GB force, the NonbondedForce and the bonded
    forces fused (`convert(..., nonbonded=True, bonded=True)`, FastGBError if NonbondedForce can't be fused) and the
    LangevinMiddleIntegrator replaced by the fused one (`integrator.fused_integrator`). Use them on the CPU platform.
    Checkpoints are interchangeable with stock CPU-platform ones in both directions. check_positions/check_box: as in
    `convert` (Reference-platform self-check of the converted System)."""
    return (convert(system, nonbonded=True, bonded=True, check_positions=check_positions, check_box=check_box),
            fused_integrator(integrator))


class GroupEnergies:
    """Potential energy per force group of the ORIGINAL System on the stock CPU platform (Threads=1), for the output
    frames of an accelerated run (its fused force holds the GB, NonbondedForce and bonded terms in one group):

        energies = fastgb.GroupEnergies(system)        # the System before accelerate(); it is not modified
        e = energies(state)                            # {group: kJ/mol} at a State's positions and box

    One stock evaluation per group per call (pep128 at rc 2.0: ~0.1 s), so call it at output frames only."""

    def __init__(self, system):
        s = openmm.XmlSerializer.clone(system)
        self.groups = sorted({f.getForceGroup() for f in s.getForces()})
        self.ctx = openmm.Context(s, openmm.VerletIntegrator(1e-3), openmm.Platform.getPlatformByName("CPU"),
                                  {"Threads": "1"})

    def __call__(self, state):
        self.ctx.setPeriodicBoxVectors(*state.getPeriodicBoxVectors())
        self.ctx.setPositions(state.getPositions())
        return {g: self.ctx.getState(getEnergy=True, groups=1 << g).getPotentialEnergy().value_in_unit(
            unit.kilojoule_per_mole) for g in self.groups}

