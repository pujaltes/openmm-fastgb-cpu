"""fastgb.accelerate, GroupEnergies, and end-to-end Simulation lifecycle (XML deserialize -> box override ->
minimize -> equilibrate -> checkpoint -> stepCount/time reset -> buffered-State DCD + StateDataReporter ->
checkpoint resume + SIGTERM clean boundary stop)."""
import io
import os
import signal
import struct
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
import openmm
import pytest
from openmm import Platform, Vec3, XmlSerializer, app, unit

from conftest import ROOT, require_avx512
from helpers import default_box, fastgb, load_pdb, make_peptide_system


def _prod_recipe():
    top, xyz = load_pdb("pep16")
    box = default_box(xyz, 1.6)
    system = make_peptide_system("pep16", "gbsaobc", "periodic", cutoff=1.6, box=box)
    integ = openmm.LangevinMiddleIntegrator(300 * unit.kelvin, 0.3 / unit.picosecond, 4 * unit.femtosecond)
    integ.setRandomNumberSeed(7)
    return top, system, integ, xyz, box


def _cpu(system, integrator):
    return openmm.Context(system, integrator, Platform.getPlatformByName("CPU"), {"Threads": "1"})


def _state(ctx):
    s = ctx.getState(getPositions=True, getVelocities=True, getEnergy=True)
    return (
        s.getStepCount(),
        s.getPositions(asNumpy=True)._value,
        s.getVelocities(asNumpy=True)._value,
        s.getPotentialEnergy()._value,
    )


def test_accelerate_checkpoints_both_ways():
    require_avx512()
    _, system, integ, xyz, _ = _prod_recipe()
    before = XmlSerializer.serialize(system), XmlSerializer.serialize(integ)
    fsys, finteg = fastgb.accelerate(system, integ, check_positions=xyz)
    assert (XmlSerializer.serialize(system), XmlSerializer.serialize(integ)) == before
    assert sorted(f.getName() for f in fsys.getForces()) == ["CMMotionRemover", "FastBondedForce", "FastGBForce"]
    assert type(finteg) is openmm.LangevinMiddleIntegrator
    assert ET.fromstring(XmlSerializer.serialize(finteg)).get("type") == "FastLangevinMiddleIntegrator"

    stock = _cpu(system, integ)
    stock.setPositions(xyz)
    stock.setVelocitiesToTemperature(300, 1)
    integ.step(10)
    fast = _cpu(fsys, finteg)
    fast.loadCheckpoint(stock.createCheckpoint())
    (n0, x0, v0, e0), (n1, x1, v1, e1) = _state(stock), _state(fast)
    assert n1 == n0 == 10 and np.array_equal(x1, x0) and np.array_equal(v1, v0)
    assert abs(e1 - e0) <= 1e-5 * abs(e0)

    finteg.step(10)
    back = _cpu(system, openmm.LangevinMiddleIntegrator(300, 0.3, 0.004))
    back.loadCheckpoint(fast.createCheckpoint())
    (n0, x0, v0, _), (n1, x1, v1, _) = _state(fast), _state(back)
    assert n1 == n0 == 20 and np.array_equal(x1, x0) and np.array_equal(v1, v0)
    back.getIntegrator().step(10)
    assert np.isfinite(_state(back)[3])


def test_accelerate_requires_nonbonded_fusion():
    _, system, integ, _, _ = _prod_recipe()
    next(f for f in system.getForces() if isinstance(f, openmm.NonbondedForce)).setForceGroup(1)
    with pytest.raises(fastgb.FastGBError, match="different force groups"):
        fastgb.accelerate(system, integ)


def test_group_energies():
    require_avx512()
    _, system, integ, xyz, _ = _prod_recipe()
    for f in system.getForces():
        nb = isinstance(f, (openmm.NonbondedForce, openmm.GBSAOBCForce, openmm.CustomGBForce))
        bonded = isinstance(f, (openmm.HarmonicBondForce, openmm.HarmonicAngleForce, openmm.PeriodicTorsionForce))
        f.setForceGroup(1 if nb else 2 if bonded else 3)
    energies = fastgb.GroupEnergies(system)
    fast_system, fast_integ = fastgb.accelerate(system, integ)
    ctx = _cpu(fast_system, fast_integ)
    ctx.setPositions(xyz * unit.nanometer)
    fast_integ.step(10)
    st = ctx.getState(getPositions=True)
    e = energies(st)
    ref = _cpu(system, openmm.VerletIntegrator(1e-3))
    ref.setPeriodicBoxVectors(*st.getPeriodicBoxVectors())
    ref.setPositions(st.getPositions())
    assert sorted(e) == sorted({f.getForceGroup() for f in system.getForces()})
    for g, v in e.items():
        assert v == ref.getState(getEnergy=True, groups=1 << g).getPotentialEnergy()._value


class _BufferedStateDCD:
    """Minimal generic OpenMM reporter that buffers immutable State objects across step(n) calls before writing."""

    def __init__(self, path, interval, flush_interval, append=False):
        self._path, self._interval, self._flush, self._append = path, interval, flush_interval, append
        self._dcd = None
        self._buf = []

    def describeNextReport(self, sim):
        return {"steps": self._interval - sim.currentStep % self._interval, "periodic": None, "include": ["positions"]}

    def report(self, sim, state):
        self._buf.append(state)
        if sim.currentStep % self._flush == 0:
            self.flush(sim)

    def flush(self, sim):
        if not self._buf:
            return
        if self._dcd is None:
            self._dcd = app.DCDReporter(str(self._path), self._interval, append=self._append)
        for st in self._buf:
            self._dcd.report(sim, st)
        self._dcd._out.flush()
        self._buf.clear()


def _dcd_frames(path):
    with open(path, "rb") as f:
        return int(struct.unpack("<i", f.read(12)[8:12])[0])


def test_simulation_buffered_reporter_and_resume_lifecycle(tmp_path):
    """Generic OpenMM production lifecycle: XML -> per-rep box -> accelerate -> minimize -> equil -> ckpt ->
    setStepCount(0)/setTime(0) -> buffered State DCD + StateDataReporter -> save/reload ckpt -> resume."""
    require_avx512()
    top, system, integ, xyz, box = _prod_recipe()
    sys_xml = XmlSerializer.serialize(system)
    int_xml = XmlSerializer.serialize(integ)

    def build_sim():
        s = XmlSerializer.deserialize(sys_xml)
        i = XmlSerializer.deserialize(int_xml)
        L = box + 0.25
        vecs = [Vec3(L, 0, 0), Vec3(0, L, 0), Vec3(0, 0, L)] * unit.nanometer
        s.setDefaultPeriodicBoxVectors(*vecs)
        top_copy = app.PDBFile(str(ROOT / "tests/fixtures/pep16.pdb")).topology
        top_copy.setPeriodicBoxVectors(vecs)
        fs, fi = fastgb.accelerate(s, i)
        return app.Simulation(top_copy, fs, fi, Platform.getPlatformByName("CPU"), {"Threads": "1"})

    # 1. Minimize + equilibrate + save equilibrated checkpoint
    sim = build_sim()
    sim.context.setPositions(xyz * unit.nanometer)
    sim.minimizeEnergy(maxIterations=50)
    sim.context.setVelocitiesToTemperature(300 * unit.kelvin, 13)
    sim.step(20)
    eq_ckpt = tmp_path / "equil.ckpt"
    sim.saveCheckpoint(str(eq_ckpt))
    del sim

    # 2. Load equil checkpoint, reset stepCount & time, run buffered DCD + StateDataReporter
    sim = build_sim()
    sim.loadCheckpoint(str(eq_ckpt))
    sim.context.setStepCount(0)
    sim.context.setTime(0.0 * unit.picoseconds)
    sim.currentStep = 0
    dcd_path = tmp_path / "prod.dcd"
    log_buf = io.StringIO()
    buf_dcd = _BufferedStateDCD(dcd_path, interval=10, flush_interval=20, append=False)
    sim.reporters = [
        buf_dcd,
        app.StateDataReporter(log_buf, 10, step=True, time=True, potentialEnergy=True, kineticEnergy=True, temperature=True),
    ]
    sim.step(20)  # 2 frames flushed
    prod_ckpt = tmp_path / "prod.ckpt"
    sim.saveCheckpoint(str(prod_ckpt))
    sim.step(10)  # 1 un-flushed buffered frame (simulates crash before next flush)
    del sim
    assert _dcd_frames(dcd_path) == 2

    # 3. Resume from prod.ckpt into same DCD (append=True) and finish 2 more frames
    sim = build_sim()
    sim.loadCheckpoint(str(prod_ckpt))
    done = sim.context.getState().getStepCount()
    assert done == 20
    sim.currentStep = done
    buf_dcd2 = _BufferedStateDCD(dcd_path, interval=10, flush_interval=20, append=True)
    sim.reporters = [buf_dcd2]
    sim.step(20)
    buf_dcd2.flush(sim)
    del sim
    assert _dcd_frames(dcd_path) == 4


_SIGTERM_SCRIPT = r"""
import signal, sys, openmm
from openmm import Platform, unit
from openmm.app import Simulation
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, sys.argv[2])
import fastgb
from helpers import default_box, load_pdb, make_peptide_system

stop = False
def _on_term(*_):
    global stop
    stop = True
signal.signal(signal.SIGTERM, _on_term)

top, xyz = load_pdb("pep16")
box = default_box(xyz, 1.6)
s = make_peptide_system("pep16", "gbsaobc", "periodic", cutoff=1.6, box=box)
integ = openmm.LangevinMiddleIntegrator(300, 0.3, 0.004)
fs, fi = fastgb.accelerate(s, integ)
sim = Simulation(top, fs, fi, Platform.getPlatformByName("CPU"), {"Threads": "1"})
sim.context.setPositions(xyz * unit.nanometer)
sim.context.setVelocitiesToTemperature(300 * unit.kelvin, 3)

ready = sys.argv[3]
with open(ready, "w") as f:
    f.write("ready\n")
for _ in range(200):
    if stop:
        sim.saveCheckpoint(sys.argv[4])
        sys.exit(75)
    sim.step(50)
sys.exit(0)
"""


def test_sigterm_clean_boundary_stop(tmp_path):
    """SIGTERM during fused sim.step(n) does not corrupt workers or crash; process flushes & exits 75 cleanly."""
    require_avx512()
    ready = tmp_path / "ready"
    ckpt = tmp_path / "stop.ckpt"
    proc = subprocess.Popen(
        [sys.executable, "-c", _SIGTERM_SCRIPT, str(ROOT / "python"), str(ROOT / "tests"), str(ready), str(ckpt)],
        env=dict(os.environ, FASTGB_THREADS="2"),
    )
    deadline = time.time() + 30
    while not ready.exists() and time.time() < deadline:
        assert proc.poll() is None
        time.sleep(0.05)
    assert ready.exists()
    time.sleep(0.05)
    proc.send_signal(signal.SIGTERM)
    rc = proc.wait(timeout=30)
    assert rc == 75 and ckpt.exists() and ckpt.stat().st_size > 0
