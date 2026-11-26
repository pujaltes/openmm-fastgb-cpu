"""Exact templates of the CustomGBForce expressions that OpenMM's GBSAGBn2Force (implicit/gbn2.xml), GBSAOBC2Force
(implicit/obc2.xml) and GB99dms.xml's GBSAGBnDMSForce generate (openmm/app/internal/customgbforces.py, GB99dms.xml
<Script>). Numbers are holes {name}; everything else must match character for character. Any mismatch raises: silent
substitution of a different model is rejected explicitly."""
import re

NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"

IVDW = ("select(step(r+sr2-or1), 0.5*(1/L-1/U+0.25*(r-sr2^2/r)*(1/(U^2)-1/(L^2))+0.5*log(L/U)/r), 0);"
        "U=r+sr2;"
        "L=max(or1, D);"
        "D=abs(r-sr2)")
I_EXPR = ("Ivdw+neckScale*Ineck;"
          "Ineck=step(radius1+radius2+neckCut-r)*getm0(radindex1,radindex2)/(1+100*(r-getd0(radindex1,radindex2))^2+"
          "0.3*1000000*(r-getd0(radindex1,radindex2))^6);"
          "Ivdw=" + IVDW + ";"
          "radius1=or1+offset; radius2=or2+offset;"
          "neckScale={neckScale}; neckCut={neckCut}; offset={offset}")
B_EXPR = "1/(1/or-tanh(alpha*psi-beta*psi^2+gamma*psi^3)/radius);psi=I*or; radius=or+offset; offset={offset}"
# OBC2 (GBSAOBC2Force): I = IVDW (no neck); alpha = 1, beta and gamma are numbers in B.
OBC_B_EXPR = "1/(1/or-tanh(psi-{beta}*psi^2+{gamma}*psi^3)/radius);psi=I*or; radius=or+offset; offset={offset}"
PARAMS = "; solventDielectric={solventDielectric}; soluteDielectric={soluteDielectric}; kappa={kappa}; offset={offset}"
PARAMS_CUT = PARAMS + "; cutoff={cutoff}"
SELF_EXP = "-0.5*{gbConstant}*(1/soluteDielectric-exp(-kappa*B)/solventDielectric)*charge^2/B"
SELF_NOEXP = "-0.5*{gbConstant}*(1/soluteDielectric-1/solventDielectric)*charge^2/B"
SA_EXPR = "{saFactor}*(radius+{probeRadius})^2*(radius/B)^6; radius=or+offset"
F_DEF = "f=sqrt(r^2+B1*B2*exp(-r^2/(4*B1*B2)))"
PAIR_EXP = "-{gbConstant}*(1/soluteDielectric-exp(-kappa*f)/solventDielectric)*charge1*charge2"
PAIR_NOEXP = "-{gbConstant}*(1/soluteDielectric-1/solventDielectric)*charge1*charge2"
PAIR_TAIL_NOCUT = "/f;" + F_DEF
PAIR_TAIL_CUT = "*(1/f-{pairShift});" + F_DEF

PARTICLE_PARAMS = ["charge", "or", "sr", "alpha", "beta", "gamma", "radindex"]
OBC_PARTICLE_PARAMS = ["charge", "or", "sr"]


class FastGBError(ValueError):
    pass


class TemplateMismatch(FastGBError):
    pass


def _regex(template):
    parts = re.split(r"\{(\w+)\}", template)
    out, names = [], []
    for k, p in enumerate(parts):
        if k % 2:
            if p in names:  # repeated hole: must have identical text
                out.append(f"(?P={p})")
            else:
                out.append(f"(?P<{p}>{NUM})")
                names.append(p)
        else:
            out.append(re.escape(p))
    return re.compile("^" + "".join(out) + "$")


def match(template, text, what):
    """Return {hole: float} if `text` matches `template` exactly, else raise TemplateMismatch."""
    m = _regex(template).match(text)
    if m is None:
        raise TemplateMismatch(f"{what}: expression does not match the GBneck2/GB99dms template:\n  {text}")
    return {k: float(v) for k, v in m.groupdict().items()}


def match_any(templates, text, what):
    for key, t in templates.items():
        try:
            return key, match(t, text, what)
        except TemplateMismatch:
            pass
    raise TemplateMismatch(f"{what}: expression does not match any GBneck2/GB99dms template:\n  {text}")
