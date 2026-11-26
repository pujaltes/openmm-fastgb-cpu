"""Gaussian RNG of FastLangevinMiddleIntegrator (8 xoshiro256++ streams + Marsaglia polar on AVX-512).
Default test runs 6e6 draws (~0.5 s); @pytest.mark.slow runs 1.02e8 draws."""
import math

import numpy as np
import openmm
import pytest
from openmm import unit

from conftest import require_avx512
import helpers  # noqa: F401
from fastgb.integrator import fused_integrator

SIGMA = math.sqrt(unit.MOLAR_GAS_CONSTANT_R.value_in_unit(unit.kilojoule_per_mole / unit.kelvin) * 300)
LAGS = range(1, 11)


def _stream(seed, steps, n):
    require_avx512()
    system = openmm.System()
    for _ in range(n):
        system.addParticle(1.0)
    integ = openmm.LangevinMiddleIntegrator(300, 1e6, 0.004)  # exp(-4000) == 0
    integ.setRandomNumberSeed(seed)
    integ = fused_integrator(integ)
    ctx = openmm.Context(system, integ, openmm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(np.zeros((n, 3)))
    for _ in range(steps):
        integ.step(1)
        yield ctx.getState(getVelocities=True).getVelocities(asNumpy=True)._value.ravel() / SIGMA


def _check_moments(n, steps, tol_moment, tol_rho):
    count, power, lag, prev = 0, np.zeros(5), np.zeros(len(LAGS) + 1), None
    tail = np.zeros(2)
    for g in _stream(seed=17, steps=steps, n=n):
        count += g.size
        power += [np.sum(g**k) for k in range(5)]
        lag[:-1] += [np.dot(g[:-k], g[k:]) for k in LAGS]
        if prev is not None:
            lag[-1] += np.dot(prev, g)
        prev = g
        tail += [np.count_nonzero(np.abs(g) > 3), np.count_nonzero(np.abs(g) > 4.5)]
    mean, m2, m3, m4 = power[1:] / count
    var = m2 - mean**2
    assert abs(mean) < tol_moment and abs(var - 1) < tol_moment
    assert abs(m3 / var**1.5) < tol_moment * 2 and abs(m4 / var**2 - 3) < tol_moment * 4
    rho = lag / (count - np.array([*LAGS, 3 * n])) / var
    assert np.abs(rho).max() < tol_rho, rho
    expect = count * np.array([math.erfc(t / math.sqrt(2)) for t in (3, 4.5)])
    assert np.all(np.abs(tail - expect) < 5 * np.sqrt(np.maximum(expect, 1.0))), (tail, expect)


def test_moments_and_autocorrelation_fast():
    _check_moments(n=200_000, steps=10, tol_moment=3e-3, tol_rho=3e-3)


@pytest.mark.slow
def test_moments_and_autocorrelation_1e8():
    _check_moments(n=1_000_000, steps=34, tol_moment=1e-3, tol_rho=1e-3)


def test_seeds_and_independence():
    assert np.array_equal(next(_stream(1, 1, 1000)), next(_stream(1, 1, 1000)))
    corr = sum(np.dot(a, b) for a, b in zip(_stream(1, 5, 200_000), _stream(2, 5, 200_000))) / (15 * 200_000)
    assert abs(corr) < 3e-3, corr


@pytest.mark.parametrize("n", [1, 5, 8, 13])
def test_small_systems_no_repeated_lanes(n):
    g = np.concatenate(list(_stream(3, 200, n)))
    assert np.isfinite(g).all() and abs(g.mean()) < 5 / math.sqrt(g.size)
    assert np.unique(g).size == g.size
