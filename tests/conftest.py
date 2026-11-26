"""Pytest configuration: AVX-512 availability gate and test path setup."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PY_SRC = str(ROOT / "python")
if PY_SRC not in sys.path:
    sys.path.insert(0, PY_SRC)
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")


def _detect_avx512() -> bool:
    try:
        flags = set(Path("/proc/cpuinfo").read_text().split())
    except OSError:
        return False
    return {"avx512f", "avx512bw", "avx512dq", "avx512vl"} <= flags


HAS_AVX512 = _detect_avx512()
REQUIRE_AVX512 = os.environ.get("FASTGB_REQUIRE_AVX512") == "1"


def require_avx512():
    """Skip AVX-512 tests on non-AVX-512 CPUs unless FASTGB_REQUIRE_AVX512=1."""
    if not HAS_AVX512:
        if REQUIRE_AVX512:
            pytest.fail("FASTGB_REQUIRE_AVX512=1 but host CPU lacks AVX-512 F/BW/DQ/VL")
        pytest.skip("host CPU lacks AVX-512 F/BW/DQ/VL")
