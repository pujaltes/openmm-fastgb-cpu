"""Tile list of FastStep::prepare (via kbench --tiles) vs exact pairwise definition: bitwise identical (ci, cj),
shifts, and flags (neck/close/far4), plus float minimum-image safety for every non-wrap tile."""
import os
import subprocess
from pathlib import Path

import numpy as np
import openmm
import pytest

from conftest import ROOT, require_avx512
from helpers import default_box, fastgb, load_pdb, make_peptide_system

CL = 16
MARGIN = 1e-3


def _kbench_env():
    env = dict(os.environ)
    lib_dir = Path(openmm.version.openmm_library_path)
    libstd = lib_dir / "libstdc++.so.6"
    if libstd.exists():
        # Ensure conda's libstdc++ wins even when a cluster Spack GCC baked an older RPATH first.
        env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
        env["LD_PRELOAD"] = f"{libstd}:{env['LD_PRELOAD']}" if env.get("LD_PRELOAD") else str(libstd)
    return env


@pytest.fixture(scope="module")
def kbench():
    require_avx512()
    for cand in (ROOT / "build" / "kbench", Path("build/kbench")):
        if cand.exists():
            return str(cand)
    pytest.skip("kbench binary not built (configure with -DFASTGB_BUILD_TOOLS=ON)")


def run_tiles(kbench_bin, xml, frames, tmp_path):
    pos = tmp_path / "pos.bin"
    pos.write_bytes(
        b"".join(
            np.append(x.ravel(), box if box is not None else [0.0] * 3).astype("<f8").tobytes() for x, box in frames
        )
    )
    out = tmp_path / "tiles.txt"
    subprocess.run(
        [kbench_bin, str(xml), str(pos), "--frames", str(len(frames)), "--tiles", str(out)],
        check=True,
        env=_kbench_env(),
    )
    head, rest = out.read_text().split("\n", 1)
    cutoff, neck, rneck, *cl = head.split()
    rows = [np.array([line.split() for line in b.splitlines()], dtype=float) for b in rest.split("\n\n")[: len(frames)]]
    return (float(cutoff), int(neck), np.float32(rneck), np.array(cl, dtype=np.float32).reshape(-1, 2)), rows


def reference(xyz, box, cutoff, neck, rneck, cl):
    n = len(xyz)
    nc = -(-n // CL)
    L = np.asarray(box, dtype=float) if box is not None else None
    A = xyz[::CL]
    d = xyz - np.repeat(A, CL, axis=0)[:n]
    if L is not None:
        d -= L * np.rint(d / L)
    d = np.concatenate([d, np.zeros((nc * CL - n, 3))]).reshape(nc, CL, 3)
    lo, hi = np.minimum(d.min(axis=1), 0.0), np.maximum(d.max(axis=1), 0.0)
    rc = cutoff + MARGIN
    rn = float(rneck) + MARGIN if neck else 0.0
    far4 = cl[:, 1] / np.sqrt(np.float32(0.05)) * np.float32(1.001) + np.float32(1e-4)
    out = []
    for ci in range(nc):
        for cj in range(ci, nc):
            gap2, sh = 0.0, np.zeros(3)
            for k in range(3):
                sh[k] = A[cj, k] - A[ci, k]
                if L is not None:
                    sh[k] -= L[k] * np.rint(sh[k] / L[k])
                ci_c, ci_h = 0.5 * (lo[ci, k] + hi[ci, k]), 0.5 * (hi[ci, k] - lo[ci, k])
                cj_c, cj_h = sh[k] + 0.5 * (lo[cj, k] + hi[cj, k]), 0.5 * (hi[cj, k] - lo[cj, k])
                dc = cj_c - ci_c
                if L is not None:
                    dc -= L[k] * np.rint(dc / L[k])
                g = max(0.0, abs(dc) - ci_h - cj_h)
                gap2 += g * g
            if ci != cj and gap2 >= rc * rc:
                continue
            (oi, si), (oj, sj) = cl[ci], cl[cj]
            rcl = float(max(max(oi + sj, oj + si), 2 * max(si, sj)) * np.float32(1.001) + np.float32(1e-4)) + MARGIN
            r4 = float(max(far4[ci], far4[cj]))
            nk, close = gap2 < rn * rn, gap2 < rcl * rcl
            out.append([ci, cj, *sh, nk, close, gap2 >= r4 * r4 and not nk and not close])
    return np.array(out, dtype=float), d


def own_image(d, n, box, tiles):
    xf, iLf = d.astype(np.float32), (1.0 / np.asarray(box)).astype(np.float32)
    ok = []
    for ci, cj, sx, sy, sz in tiles[:, :5]:
        ci, cj = int(ci), int(cj)
        sh = np.array([sx, sy, sz], dtype=np.float32)
        dx = (xf[cj][None, :, :] + sh) - xf[ci][:, None, :]
        i, j = np.meshgrid(ci * CL + np.arange(CL), cj * CL + np.arange(CL), indexing="ij")
        valid = (i < n) & (j < n) & ((ci != cj) | (j > i))
        ok.append(bool((np.rint(dx * iLf)[valid] == 0).all()))
    return np.array(ok)


def configs(xyz, rng):
    n = len(xyz)
    centres = np.repeat(rng.uniform(0, 1, (-(-n // CL), 3)), CL, axis=0)[:n]
    compact = lambda L: centres * L + rng.uniform(-0.4, 0.4, (n, 3)) / np.sqrt(3)
    box = np.array([4.1, 5.3, 6.7])
    return {
        "periodic": [
            (xyz, np.array([4.02] * 3)),
            (compact(box) + box * rng.integers(-3, 4, (n, 3)), box),
            (rng.uniform(0, 1, (n, 3)) * box, box),
        ],
        "nonperiodic": [(xyz, None), (compact(12.0), None), (rng.uniform(0, 3, (n, 3)), None)],
    }


def _check_tiles(kbench_bin, xml, frames, tmp_path, periodic):
    head, got = run_tiles(kbench_bin, xml, frames, tmp_path)
    for (x, box), tiles in zip(frames, got):
        ref, d = reference(x, box if periodic else None, *head)
        assert np.array_equal(tiles[:, :2], ref[:, :2]), "tile set or order"
        assert np.array_equal(tiles[:, 2:5], ref[:, 2:5]), "shifts"
        assert np.array_equal(tiles[:, 5:8], ref[:, 5:8]), "neck/close/far4"
        wrap = tiles[:, 8].astype(bool)
        assert periodic or not wrap.any()
        if periodic:
            assert own_image(d, len(x), box, tiles[~wrap]).all(), "non-wrap tile has lane in another image"
    return got


@pytest.mark.parametrize("model", ["gbsaobc", "gb99dms"])
@pytest.mark.parametrize("method", ["periodic", "nonperiodic"])
def test_tiles(kbench, tmp_path, model, method):
    _, xyz = load_pdb("pep16")
    rc = 2.0
    box = default_box(xyz, rc) if method == "periodic" else None
    s = fastgb.convert(make_peptide_system("pep16", model, method, cutoff=rc, box=box))
    xml = tmp_path / f"pep16_{model}_{method}.xml"
    xml.write_text(openmm.XmlSerializer.serialize(s))
    frames = configs(xyz, np.random.default_rng(7))[method]
    tiles = _check_tiles(kbench, xml, frames, tmp_path, method == "periodic")
    wrap = np.concatenate(tiles)[:, 8]
    assert method == "nonperiodic" or 0 < wrap.sum() < len(wrap)


def test_tiles_nocutoff(kbench, tmp_path):
    _, xyz = load_pdb("pep16")
    s = fastgb.convert(make_peptide_system("pep16", "gbsaobc", "nocutoff"))
    xml = tmp_path / "nocutoff.xml"
    xml.write_text(openmm.XmlSerializer.serialize(s))
    frames = configs(xyz, np.random.default_rng(8))["nonperiodic"]
    nc = -(-len(xyz) // CL)
    assert all(len(tiles) == nc * (nc + 1) // 2 for tiles in _check_tiles(kbench, xml, frames, tmp_path, False))
