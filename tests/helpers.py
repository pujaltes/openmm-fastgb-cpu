"""Self-contained fixtures, live OpenMM system builders, and error metrics for the fastgb test suite."""
from __future__ import annotations

import functools
import os
import sys
from pathlib import Path

import numpy as np
import openmm
from openmm import CustomGBForce, Discrete2DFunction, Vec3, unit
from openmm.app import CutoffNonPeriodic, CutoffPeriodic, ForceField, HBonds, NoCutoff, PDBFile
from openmm.app import element as E
from openmm.app.internal.customgbforces import (
    CustomAmberGBForceBase,
    GBSAGBn2Force,
    GBSAGBnForce,
    GBSAOBC2Force,
    _get_bonded_atom_list,
    _is_carboxylateO,
    d0 as _NECK_D0,
    m0 as _NECK_M0,
    strip_unit,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import fastgb  # noqa: E402

KJ = unit.kilojoule_per_mole
KJNM = unit.kilojoule_per_mole / unit.nanometer
ONE_4PI_EPS0 = 138.935456
GB_GROUP = 1

METHODS = {
    "nocutoff": NoCutoff,
    "nonperiodic": CutoffNonPeriodic,
    "periodic": CutoffPeriodic,
}
METHOD_INT = {
    "nocutoff": 0,
    "nonperiodic": 1,
    "periodic": 2,
}


# --- Synthetic GB99dms CustomGBForce builder (built directly on OpenMM's GBSAGBnForce + m0/d0 tables) ---
_DMS_PARAMS = {
    "offset": 0.01950032304540001,
    "neck_scale": 0.8525460058739273,
    "neck_cut": 0.68,
    "sa_factor": 28.39173596498432,
    "probe_radius": 0.1342615168475475,
    "r_H": 0.12431155150559531,
    "r_HN": 0.12495600492443133,
    "r_C": 0.1820975451752329,
    "r_N": 0.15299680048060646,
    "r_O": 0.14264850748499994,
    "r_OCAR": 0.13018105583306167,
    "s_H": 1.4267033020371602,
    "s_C": 1.1041041533658995,
    "s_N": 0.7363834295448773,
    "s_O": 1.0662087812940164,
    "s_S": -0.703469,
}


class GBSAGBnDMSForce(GBSAGBnForce):
    """GB99dms CustomGBForce (same mathematical template as GBSAGBn2Force with GB99dms constants & S screen < 0)."""

    OFFSET = _DMS_PARAMS["offset"]
    _atom_params = {
        E.hydrogen: [0.7878659702296458, 0.7994845728420896, 0.43611425862180264],
        E.carbon: [0.7497530282343098, 0.4866673040092332, 0.21442991828640992],
        E.nitrogen: [0.5072727795381, 0.3181302458476401, 0.19064572090416443],
        E.oxygen: [0.8365388032199226, 0.8993230955577642, 0.3892252467826497],
        E.sulfur: [0.8365388032199226, 0.8993230955577642, 0.3892252467826497],
    }
    _default_params = [1.0, 0.8, 4.851]

    @classmethod
    def getStandardParameters(cls, topology):
        bonded = _get_bonded_atom_list(topology)
        screens = {
            E.hydrogen: _DMS_PARAMS["s_H"],
            E.carbon: _DMS_PARAMS["s_C"],
            E.nitrogen: _DMS_PARAMS["s_N"],
            E.oxygen: _DMS_PARAMS["s_O"],
            E.sulfur: _DMS_PARAMS["s_S"],
        }
        const_r = {
            E.nitrogen: _DMS_PARAMS["r_N"],
            E.oxygen: _DMS_PARAMS["r_O"],
            E.fluorine: 0.15,
            E.phosphorus: 0.185,
            E.sulfur: 0.18,
            E.chlorine: 0.17,
        }
        out = []
        for atom in topology.atoms():
            el = atom.element
            if el is E.hydrogen:
                r = _DMS_PARAMS["r_HN"] if (bonded[atom] and bonded[atom][0].element is E.nitrogen) else _DMS_PARAMS["r_H"]
                if atom.residue.name == "ARG" and (atom.name.startswith("HH") or atom.name.startswith("HE")):
                    r = 0.117
            elif el is E.carbon:
                r = _DMS_PARAMS["r_C"]
            else:
                r = const_r.get(el, 0.15)
            if _is_carboxylateO(atom, bonded):
                r = _DMS_PARAMS["r_OCAR"]
            s = screens.get(el, 0.5)
            abg = cls._atom_params.get(el, cls._default_params)
            out.append([r, s, abg[0], abg[1], abg[2]])
        return out

    def _addEnergyTerms(self):
        for p in ("charge", "or", "sr", "alpha", "beta", "gamma", "radindex"):
            self.addPerParticleParameter(p)
        n = len(self._uniqueRadii)
        self.addTabulatedFunction("getd0", Discrete2DFunction(n, n, self._createUniqueTable(_NECK_D0)))
        self.addTabulatedFunction("getm0", Discrete2DFunction(n, n, self._createUniqueTable(_NECK_M0)))
        self.addComputedValue(
            "I",
            "Ivdw+neckScale*Ineck;"
            "Ineck=step(radius1+radius2+neckCut-r)*getm0(radindex1,radindex2)/"
            "(1+100*(r-getd0(radindex1,radindex2))^2+0.3*1000000*(r-getd0(radindex1,radindex2))^6);"
            "Ivdw=select(step(r+sr2-or1), 0.5*(1/L-1/U+0.25*(r-sr2^2/r)*(1/(U^2)-1/(L^2))+0.5*log(L/U)/r), 0);"
            "U=r+sr2;L=max(or1, D);D=abs(r-sr2);radius1=or1+offset; radius2=or2+offset;"
            f"neckScale={_DMS_PARAMS['neck_scale']}; neckCut={_DMS_PARAMS['neck_cut']}; offset={self.OFFSET}",
            CustomGBForce.ParticlePairNoExclusions,
        )
        self.addComputedValue(
            "B",
            f"1/(1/or-tanh(alpha*psi-beta*psi^2+gamma*psi^3)/radius);psi=I*or; radius=or+offset; offset={self.OFFSET}",
            CustomGBForce.SingleParticle,
        )
        cutoff = strip_unit(self.cutoff, unit.nanometer)
        kappa = strip_unit(self.kappa, unit.nanometer**-1)
        params = (
            f"; solventDielectric={self.solventDielectric:.16g}; soluteDielectric={self.soluteDielectric:.16g}"
            f"; kappa={kappa:.16g}; offset={self.OFFSET:.16g}"
        )
        if cutoff is not None:
            params += f"; cutoff={cutoff:.16g}"
        if kappa > 0:
            self.addEnergyTerm(
                "-0.5*138.935485*(1/soluteDielectric-exp(-kappa*B)/solventDielectric)*charge^2/B" + params,
                CustomGBForce.SingleParticle,
            )
        else:
            self.addEnergyTerm(
                "-0.5*138.935485*(1/soluteDielectric-1/solventDielectric)*charge^2/B" + params,
                CustomGBForce.SingleParticle,
            )
        if self.SA == "ACE":
            self.addEnergyTerm(
                f"{_DMS_PARAMS['sa_factor']}*(radius+{_DMS_PARAMS['probe_radius']})^2*(radius/B)^6; radius=or+offset"
                + params,
                CustomGBForce.SingleParticle,
            )
        elif self.SA is not None:
            raise ValueError(f"Unknown SA: {self.SA}")
        pair_head = (
            "-138.935485*(1/soluteDielectric-exp(-kappa*f)/solventDielectric)*charge1*charge2"
            if kappa > 0
            else "-138.935485*(1/soluteDielectric-1/solventDielectric)*charge1*charge2"
        )
        pair_tail = (
            "/f;f=sqrt(r^2+B1*B2*exp(-r^2/(4*B1*B2)))"
            if cutoff is None
            else f"*(1/f-{1.0 / cutoff});f=sqrt(r^2+B1*B2*exp(-r^2/(4*B1*B2)))"
        )
        self.addEnergyTerm(pair_head + pair_tail + params, CustomGBForce.ParticlePairNoExclusions)


GB_CLASSES = {"gbn2": GBSAGBn2Force, "gb99dms": GBSAGBnDMSForce}


@functools.lru_cache(None)
def load_pdb(name: str):
    """Load tests/fixtures/<name>.pdb -> (Topology, xyz_nm float64)."""
    pdb = PDBFile(str(FIXTURES / f"{name}.pdb"))
    xyz = pdb.getPositions(asNumpy=True).value_in_unit(unit.nanometer).astype(np.float64)
    return pdb.topology, xyz


def box_vectors(box):
    """Convert scalar L or 3-tuple (Lx, Ly, Lz) (nm) into 3 OpenMM Vec3s."""
    if np.ndim(box) == 0:
        Lx = Ly = Lz = float(box)
    else:
        Lx, Ly, Lz = (float(v) for v in box)
    return Vec3(Lx, 0.0, 0.0), Vec3(0.0, Ly, 0.0), Vec3(0.0, 0.0, Lz)


def default_box(xyz: np.ndarray, cutoff: float, orthorhombic: bool = False):
    """Safe periodic box (>= 2.02*cutoff and >= span + 1.0 nm)."""
    span = np.ptp(xyz, axis=0)
    base = np.maximum(span + 1.0, 2.02 * cutoff)
    if orthorhombic:
        return (float(base[0]), float(base[1] + 0.55), float(base[2] + 1.15))
    L = float(base.max())
    return L


def make_peptide_system(
    name: str,
    model: str = "gbsaobc",
    method: str = "nonperiodic",
    cutoff: float = 1.6,
    kappa: float = 0.0,
    sa: bool = True,
    box=None,
    constraints=HBonds,
    hydrogen_mass: float | None = 4.0,
    rf_dielectric: float | None = None,
):
    """Build a peptide System using only OpenMM built-in force fields + GBSAGBnDMSForce.

    model: 'gbsaobc', 'obc2xml', 'gbn2', 'gb99dms'.
    """
    top, xyz = load_pdb(name)
    kw = {"nonbondedMethod": METHODS[method], "constraints": constraints}
    if hydrogen_mass is not None:
        kw["hydrogenMass"] = hydrogen_mass * unit.amu
    if method != "nocutoff":
        kw["nonbondedCutoff"] = cutoff * unit.nanometer
    if method == "periodic":
        b = box if box is not None else default_box(xyz, cutoff)
        top_copy = PDBFile(str(FIXTURES / f"{name}.pdb")).topology
        top_copy.setPeriodicBoxVectors([v * unit.nanometer for v in box_vectors(b)])
        top = top_copy

    if model in ("gbsaobc", "obc2xml"):
        if model == "gbsaobc" and kappa != 0.0:
            raise ValueError("GBSAOBCForce does not support nonzero kappa")
        ff = ForceField("amber/protein.ff14SBonlysc.xml", "implicit/obc2.xml")
        s = ff.createSystem(
            top,
            implicitSolventKappa=kappa / unit.nanometer,
            **kw,
        )
        idx, cgb = next((i, f) for i, f in enumerate(s.getForces()) if isinstance(f, CustomGBForce))
        nb = next(f for f in s.getForces() if isinstance(f, openmm.NonbondedForce))
        if not sa and model == "obc2xml":
            # Rebuild CustomGBForce with SA=None
            gb = GBSAOBC2Force(
                solventDielectric=78.5,
                soluteDielectric=1.0,
                SA=None,
                cutoff=None if method == "nocutoff" else cutoff * unit.nanometer,
                kappa=kappa / unit.nanometer,
            )
            for k, (radius, scale) in enumerate(GBSAOBC2Force.getStandardParameters(top)):
                q = nb.getParticleParameters(k)[0].value_in_unit(unit.elementary_charge)
                gb.addParticle([q, radius, scale])
            gb.finalize()
            gb.setNonbondedMethod(cgb.getNonbondedMethod())
            gb.setCutoffDistance(cgb.getCutoffDistance())
            s.removeForce(idx)
            s.addForce(gb)
        elif model == "gbsaobc":
            gb = openmm.GBSAOBCForce()
            gb.setSolventDielectric(78.5)
            gb.setSoluteDielectric(1.0)
            if not sa:
                gb.setSurfaceAreaEnergy(0.0)
            gb.setNonbondedMethod(cgb.getNonbondedMethod())
            gb.setCutoffDistance(cgb.getCutoffDistance())
            for k, (radius, scale) in enumerate(GBSAOBC2Force.getStandardParameters(top)):
                gb.addParticle(nb.getParticleParameters(k)[0], radius, scale)
            s.removeForce(idx)
            s.addForce(gb)
    elif model == "gbn2":
        ff = ForceField("amber/protein.ff14SBonlysc.xml", "implicit/gbn2.xml")
        s = ff.createSystem(top, implicitSolventKappa=kappa / unit.nanometer, **kw)
        if not sa:
            idx, cgb = next((i, f) for i, f in enumerate(s.getForces()) if isinstance(f, CustomGBForce))
            nb = next(f for f in s.getForces() if isinstance(f, openmm.NonbondedForce))
            gb = GBSAGBn2Force(
                solventDielectric=78.5,
                soluteDielectric=1.0,
                SA=None,
                cutoff=None if method == "nocutoff" else cutoff * unit.nanometer,
                kappa=kappa / unit.nanometer,
            )
            for k, p in enumerate(GBSAGBn2Force.getStandardParameters(top)):
                q = nb.getParticleParameters(k)[0].value_in_unit(unit.elementary_charge)
                gb.addParticle([q, *p])
            gb.finalize()
            gb.setNonbondedMethod(cgb.getNonbondedMethod())
            gb.setCutoffDistance(cgb.getCutoffDistance())
            s.removeForce(idx)
            s.addForce(gb)
    elif model == "gb99dms":
        ff = ForceField("amber/protein.ff14SBonlysc.xml")
        s = ff.createSystem(top, **kw)
        nb = next(f for f in s.getForces() if isinstance(f, openmm.NonbondedForce))
        nb.setReactionFieldDielectric(1.0)
        gb = GBSAGBnDMSForce(
            solventDielectric=78.5,
            soluteDielectric=1.0,
            SA="ACE" if sa else None,
            cutoff=None if method == "nocutoff" else cutoff * unit.nanometer,
            kappa=kappa / unit.nanometer,
        )
        for k, p in enumerate(GBSAGBnDMSForce.getStandardParameters(top)):
            q = nb.getParticleParameters(k)[0].value_in_unit(unit.elementary_charge)
            gb.addParticle([q, *p])
        gb.finalize()
        gb.setNonbondedMethod(METHOD_INT[method])
        if method != "nocutoff":
            gb.setCutoffDistance(cutoff * unit.nanometer)
        s.addForce(gb)
    else:
        raise ValueError(f"unknown model {model}")

    if rf_dielectric is not None:
        nb = next(f for f in s.getForces() if isinstance(f, openmm.NonbondedForce))
        nb.setReactionFieldDielectric(rf_dielectric)
    if method == "periodic":
        b = box if box is not None else default_box(xyz, cutoff)
        s.setDefaultPeriodicBoxVectors(*box_vectors(b))
    return s


def make_synthetic_gb(
    model: str,
    particles,
    method: int = 0,
    cutoff: float = 1.0,
    kappa: float = 0.0,
    sa: bool = True,
    box=None,
    nonbonded: bool = False,
    nb_particles=None,
    rf_dielectric: float | None = None,
    exceptions=(),
    exceptions_periodic: bool = False,
    dispersion: bool = True,
):
    """Build a synthetic System with any of the 4 GB models (+ optional NonbondedForce).

    For 'gbsaobc'/'obc2xml': particles are (q, radius_nm, scale).
    For 'gbn2'/'gb99dms': particles are (q, radius_nm, screen, alpha, beta, gamma) or (q, radius_nm, scale).
    """
    H = (0.788440, 0.798699, 0.437334)
    if model == "gbsaobc":
        gb = openmm.GBSAOBCForce()
        if not sa:
            gb.setSurfaceAreaEnergy(0.0)
        for p in particles:
            gb.addParticle(p[0], p[1], p[2])
    elif model == "obc2xml":
        gb = GBSAOBC2Force(
            solventDielectric=78.5,
            soluteDielectric=1.0,
            SA="ACE" if sa else None,
            cutoff=None if method == 0 else cutoff,
            kappa=kappa,
        )
        for p in particles:
            gb.addParticle([p[0], p[1], p[2]])
        gb.finalize()
    elif model in GB_CLASSES:
        gb = GB_CLASSES[model](
            solventDielectric=78.5,
            soluteDielectric=1.0,
            SA="ACE" if sa else None,
            cutoff=None if method == 0 else cutoff,
            kappa=kappa,
        )
        for p in particles:
            row = list(p) if len(p) == 6 else [p[0], p[1], p[2], *H]
            CustomAmberGBForceBase.addParticle(gb, row)
        gb.finalize()
    else:
        raise ValueError(f"unknown model {model}")

    gb.setNonbondedMethod(method)
    if method != 0:
        gb.setCutoffDistance(cutoff)

    s = openmm.System()
    for _ in particles:
        s.addParticle(1.0)
    s.addForce(gb)
    if nonbonded:
        nb = openmm.NonbondedForce()
        nbp = nb_particles if nb_particles is not None else [(p[0], 0.3, 0.5) for p in particles]
        for q, sig, eps in nbp:
            nb.addParticle(q, sig, eps)
        nb.setNonbondedMethod(method)
        if method != 0:
            nb.setCutoffDistance(cutoff)
        if rf_dielectric is not None:
            nb.setReactionFieldDielectric(rf_dielectric)
        nb.setUseDispersionCorrection(dispersion)
        nb.setExceptionsUsePeriodicBoundaryConditions(exceptions_periodic)
        for exc in exceptions:
            nb.addException(*exc)
        s.addForce(nb)
    if box is not None:
        s.setDefaultPeriodicBoxVectors(*box_vectors(box))
    return s


def is_gb(f) -> bool:
    return isinstance(f, (openmm.CustomGBForce, openmm.GBSAOBCForce)) or f.getName() == "FastGBForce"


def set_groups(system, nb_with_gb: bool = False):
    for f in system.getForces():
        gb = is_gb(f) or (nb_with_gb and isinstance(f, openmm.NonbondedForce))
        f.setForceGroup(GB_GROUP if gb else 0)
    return system


def context(system, platform: str = "Reference"):
    props = {"Threads": "1"} if platform == "CPU" else {}
    return openmm.Context(system, openmm.VerletIntegrator(1e-3), openmm.Platform.getPlatformByName(platform), props)


def evaluate(ctx, xyz, box=None, groups: int = -1, energy: bool = True):
    if box is not None:
        ctx.setPeriodicBoxVectors(*box_vectors(box))
    ctx.setPositions(np.asarray(xyz, dtype=np.float64) * unit.nanometer)
    st = ctx.getState(getEnergy=energy, getForces=True, groups=groups)
    e = st.getPotentialEnergy().value_in_unit(KJ) if energy else None
    f = st.getForces(asNumpy=True).value_in_unit(KJNM)
    return e, f


def metrics(E_ref, F_ref, E, F):
    dF2 = ((F - F_ref) ** 2).sum(1)
    F2 = (F_ref**2).sum(1)
    denom = float(F2.sum())
    rms = float(np.sqrt(F2.mean())) if F2.size else 1.0
    return {
        "eps_F": float(np.sqrt(dF2.sum() / max(denom, 1e-300))),
        "eps_max": float(np.sqrt(dF2.max()) / max(rms, 1e-300)),
        "dE": float(abs(E - E_ref)),
        "dE_rel": float(abs(E - E_ref) / max(abs(E_ref), 1e-300)),
    }


def assert_tol(expected: float, found: float, tol: float):
    assert abs(expected - found) / max(abs(expected), 1.0) <= tol, (expected, found)


def assert_vec(expected, found, tol: float):
    expected = np.asarray(expected, dtype=float)
    assert np.all(np.abs(expected - found) / max(np.linalg.norm(expected), 1.0) <= tol), (expected, found)


def finite_diff_4pt(ctx, xyz, atoms, box=None, groups: int = -1, h: float = 1e-4):
    """4-point central finite difference -dE/dx for selected atom indices."""
    xyz = np.asarray(xyz, dtype=np.float64)
    fd = np.zeros((len(atoms), 3), dtype=np.float64)
    for k, a in enumerate(atoms):
        for c in range(3):
            es = []
            for step in (2, 1, -1, -2):
                x = xyz.copy()
                x[a, c] += step * h
                es.append(evaluate(ctx, x, box, groups=groups, energy=True)[0])
            fd[k, c] = -(-es[0] + 8 * es[1] - 8 * es[2] + es[3]) / (12 * h)
    return fd


def near_kink(a, xyz, box, P, rc, neckcut, offset, margin: float = 5e-4):
    """True if any pair (a, j) lies within `margin` of a GB kink/discontinuity."""
    d = xyz - xyz[a]
    if box is not None:
        L = np.broadcast_to(np.asarray(box, dtype=float), (3,))
        d -= L * np.round(d / L)
    r = np.sqrt((d**2).sum(1))
    keep = np.arange(len(r)) != a
    r, orr, sr = r[keep], P[keep, 1], P[keep, 2]
    ora, sra = P[a, 1], P[a, 2]
    zeros = [
        np.abs(r - sr) - ora,
        np.abs(r - sra) - orr,
        r + sr - ora,
        r + sra - orr,
        r - sr,
        r - sra,
    ]
    if neckcut > 0:
        zeros.append(r - (ora + orr + 2 * offset + neckcut))
    if rc:
        zeros.append(r - rc)
    return any(bool((np.abs(z) < margin).any()) for z in zeros)
