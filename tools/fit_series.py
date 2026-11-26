"""Fit the far-field Ivdw polynomials used by the fast kernel.
In the region r >= or_i + |sr_j| (so L = r - s, U = r + s and the select is on), with t = s/r, u = t^2:
  Ivdw     =  s^3/r^4 * P(u),  P(u) = sum_{k>=1} k/(2k+1) u^(k-1)
  dIvdw/dr = -s^3/r^5 * Q(u),  Q(u) = 4P + 2uP' = sum_{k>=1} 2k(k+1)/(2k+1) u^(k-1)
Both are fitted in u in [0, U_MAX] by relative-error least squares on Chebyshev nodes; prints C++ arrays."""
import mpmath as mp
import numpy as np

mp.mp.dps = 50
U_MAX, DEG = 0.25, 8


def series(u, coef):
    return sum(coef(k) * mp.mpf(u) ** (k - 1) for k in range(1, 300))


P = lambda u: series(u, lambda k: mp.mpf(k) / (2 * k + 1))
Q = lambda u: series(u, lambda k: mp.mpf(2 * k * (k + 1)) / (2 * k + 1))
x = np.cos(np.pi * (np.arange(600) + 0.5) / 600) * 0.5 * U_MAX + 0.5 * U_MAX
xt = np.linspace(0, U_MAX, 2001)
for name, fn in (("P", P), ("Q", Q)):
    f = np.array([float(fn(v)) for v in x])
    V = np.vander(x, DEG + 1, increasing=True)
    c, *_ = np.linalg.lstsq(V / f[:, None], np.ones_like(f), rcond=None)
    ft = np.array([float(fn(v)) for v in xt])
    err64 = np.abs(np.polyval(c[::-1], xt) / ft - 1).max()
    # float32 Horner with FMA emulated in double then rounded
    c32 = c.astype(np.float32)
    acc = np.full(xt.shape, c32[-1], dtype=np.float32)
    for ck in c32[-2::-1]:
        acc = (acc.astype(np.float64) * xt.astype(np.float32).astype(np.float64) + np.float64(ck)).astype(np.float32)
    err32 = np.abs(acc / ft - 1).max()
    print(f"// {name}: degree {DEG} on u in [0, {U_MAX}]: max rel err {err64:.1e} (double), {err32:.1e} (float Horner)")
    print(f"static const float SERIES_{name}[{DEG + 1}] = {{" + ", ".join(f"{float(v):.9e}f" for v in c32) + "};")
