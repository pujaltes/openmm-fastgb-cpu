"""Fused LangevinMiddle integrator: step(n) runs n MD steps in one C++ call (Reference/CPU platforms).

    from fastgb.integrator import fused_integrator
    integrator = fused_integrator(openmm.LangevinMiddleIntegrator(300*kelvin, 1/picosecond, 2*femtoseconds))

The result is a LangevinMiddleIntegrator to Python (same parameters, getters and setters)."""
import xml.etree.ElementTree as ET

import openmm


def fused_integrator(integ):
    """A FastLangevinMiddleIntegrator with the parameters of LangevinMiddleIntegrator `integ`."""
    if type(integ) is not openmm.LangevinMiddleIntegrator:
        raise TypeError(f"expected a LangevinMiddleIntegrator, got {type(integ).__name__}")
    root = ET.fromstring(openmm.XmlSerializer.serialize(integ))
    root.set("type", "FastLangevinMiddleIntegrator")
    return openmm.XmlSerializer.deserialize(ET.tostring(root, encoding="unicode"))
