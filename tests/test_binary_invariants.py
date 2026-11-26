"""Static binary & codegen invariant guards (via objdump -d):
1. SPR hot kernels (bornPassImpl<..., false> and pairPassOBC) must emit ZERO `vrcp14ps %zmm` instructions
   (which trigger CORE_POWER.LVL2 turbo drop on Sapphire Rapids).
2. Baseline translation units (ExactGeometry/FastCommon, thread Pool, Reference/Scalar engines, OpenMM API
   and XML proxies) must emit ZERO AVX-512 instructions (%zmm / %k0..k7) so non-AVX-512 CPUs never SIGILL."""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from conftest import ROOT
import fastgb


def _objdump_symbols(path: Path) -> dict[str, list[str]]:
    if not shutil.which("objdump"):
        pytest.skip("objdump not available")
    out = subprocess.check_output(["objdump", "-d", "-C", str(path)], text=True, stderr=subprocess.DEVNULL)
    funcs: dict[str, list[str]] = {}
    cur = None
    hdr = re.compile(r"^[0-9a-f]+ <(.+)>:$")
    for line in out.splitlines():
        m = hdr.match(line)
        if m:
            cur = m.group(1)
            funcs[cur] = []
        elif cur is not None:
            funcs[cur].append(line)
    return funcs


def test_spr_hot_kernels_have_zero_vrcp14ps_zmm():
    """SPR-dispatched OBC2 Born (NECK=false, USE_RCP=false) and pairPassOBC must not emit vrcp14ps on %zmm."""
    lib = Path(fastgb._LIB)
    funcs = _objdump_symbols(lib)
    checked = 0
    for name, lines in funcs.items():
        # bornPassImpl<PER, CUT, NECK, DERIV, USE_RCP>: NECK=false, USE_RCP=false are the SPR OBC2 Born hot paths.
        is_spr_obc_born = bool(
            re.search(r"Avx512GBEngine::bornPassImpl<(?:true|false), (?:true|false), false, (?:true|false), false>\(", name)
        )
        is_pair_obc = "Avx512GBEngine::pairPassOBC<" in name
        if is_spr_obc_born or is_pair_obc:
            checked += 1
            bad = [ln for ln in lines if "vrcp14ps" in ln and "%zmm" in ln]
            assert not bad, f"SPR turbo regression: vrcp14ps %zmm found in {name}:\n" + "\n".join(bad[:5])
    assert checked >= 12, f"expected >= 12 SPR OBC2 Born + pairPassOBC instantiations, found {checked}"


def test_baseline_tus_have_zero_avx512_instructions():
    """Non-AVX-512 TUs must contain zero %zmm registers (safe to import and run impl='reference' on any x86-64 CPU)."""
    lib = Path(fastgb._LIB)
    # 1. Check baseline object files directly when present in build/
    obj_dir = ROOT / "build" / "CMakeFiles" / "FastGB.dir"
    baseline_objs = [
        obj_dir / "platforms/reference/src/FastCommon.cpp.o",
        obj_dir / "platforms/reference/src/ReferenceGBEngine.cpp.o",
        obj_dir / "platforms/reference/src/ScalarGBEngine.cpp.o",
        obj_dir / "platforms/reference/src/FastGBEngine.cpp.o",
        obj_dir / "platforms/reference/src/FastGBKernelFactory.cpp.o",
        obj_dir / "platforms/reference/src/BondedKernel.cpp.o",
        obj_dir / "platforms/reference/src/LangevinCore.cpp.o",
        obj_dir / "platforms/reference/src/FastLangevinMiddleIntegrator.cpp.o",
        obj_dir / "platforms/fast/src/mt/Pool.cpp.o",
        obj_dir / "openmmapi/src/FastGBForce.cpp.o",
        obj_dir / "openmmapi/src/FastGBForceImpl.cpp.o",
        obj_dir / "openmmapi/src/FastBondedForce.cpp.o",
        obj_dir / "serialization/src/FastGBForceProxy.cpp.o",
        obj_dir / "serialization/src/FastIntegratorProxy.cpp.o",
    ]
    checked_objs = 0
    for obj in baseline_objs:
        if obj.exists():
            checked_objs += 1
            text = subprocess.check_output(["objdump", "-d", str(obj)], text=True, stderr=subprocess.DEVNULL)
            bad = [ln for ln in text.splitlines() if "%zmm" in ln]
            assert not bad, f"AVX-512 %zmm found in baseline TU {obj.name}:\n" + "\n".join(bad[:5])

    # 2. Always verify key baseline symbols inside libFastGB.so itself (works for wheel installs without build/)
    funcs = _objdump_symbols(lib)
    baseline_prefixes = (
        "FastGB::ExactGeometry::",
        "FastGB::FastStatic::",
        "FastGB::FastStep::",
        "FastGB::mt::",
        "FastGB::makeReferenceEngine(",
        "FastGB::makeScalarEngine(",
        "FastGB::makeFastEngine(",
        "FastGB::FastGBForce::",
        "FastGB::FastBondedForce::",
        "registerKernelFactories",
        "registerFastGBSerializationProxies",
        "registerFastIntegratorProxy",
    )
    checked_syms = 0
    for name, lines in funcs.items():
        if name.startswith(baseline_prefixes):
            checked_syms += 1
            bad = [ln for ln in lines if "%zmm" in ln]
            assert not bad, f"AVX-512 %zmm found in baseline symbol {name}:\n" + "\n".join(bad[:5])
    assert checked_syms >= 10, f"expected >= 10 baseline symbols in {lib}, found {checked_syms}"
