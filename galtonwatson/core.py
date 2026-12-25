"""Exact small-scale models for critical Galton-Watson processes.

Motivated by Ya. M. Khusanbaev, "Small deviation probabilities and
functional limit theorems for reduced critical Galton-Watson processes
with possibly infinite variance", arXiv:2612.40840 (abstract only; the
asymptotic formulae and Skorokhod-space limit theorems of the paper are
NOT reproduced here).  This lab formalises the surrounding finite-time
objects exactly and measures how the classical limits are approached:

* survival probability  P(Z_t > 0) ~ 2 / (sigma^2 t)   (Kolmogorov),
* Yaglom limit  Z_t / t | Z_t > 0  =>  Exp(mean sigma^2 / 2),
* small deviations  P(Z_t = k) ~ c_k / t^2  for fixed k,
* the reduced process  Z_{s,n} = #{ancestors at time s with descendants
  alive at time n}, its exact law by binomial thinning, and its
  conditional geometric limit given survival,
* two-sided conditioning on the final population Z_n,
* infinite-variance (Slack) regime via truncated heavy tails, and how
  truncation destroys it,
* extinction-time tail and truncated mean.

Rational quantities are exact ``Fraction``s.  Large-time distributions
are floats obtained by evaluating the iterated probability generating
function on roots of unity and inverting with an FFT (aliasing tail is
negligible at the sizes used and is cross-checked against exact DP).
Standard library only.
"""

from __future__ import annotations

import cmath
import math
from fractions import Fraction
from math import comb

# ---------------------------------------------------------------------------
# Offspring distributions (finite support, exact)
# ---------------------------------------------------------------------------

#: Critical binary splitting: 0 or 2 children, variance 1, lattice span 2.
BINARY = {0: Fraction(1, 2), 2: Fraction(1, 2)}
#: Uniform on {0,1,2}: mean 1, variance 2/3, span 1.
UNIFORM3 = {0: Fraction(1, 3), 1: Fraction(1, 3), 2: Fraction(1, 3)}
#: Subcritical / supercritical ablations of BINARY.
BINARY_SUB = {0: Fraction(11, 20), 2: Fraction(9, 20)}   # mean 0.9
BINARY_SUPER = {0: Fraction(9, 20), 2: Fraction(11, 20)}  # mean 1.1


def mean(dist) -> Fraction:
    return sum(k * p for k, p in dist.items())


def variance(dist) -> Fraction:
    m = mean(dist)
    return sum(p * (k - m) ** 2 for k, p in dist.items())


def pgf(dist, s):
    """Probability generating function f(s) = E[s^X] (float/complex s)."""
    return sum(float(p) * s ** k for k, p in dist.items())


def pgf_poisson(s):
    """Poisson(1) offspring: mean 1, variance 1, span 1."""
    return cmath.exp(s - 1) if isinstance(s, complex) else math.exp(s - 1)


def pgf_geometric(s):
    """Geometric offspring P(X=k) = 2^{-(k+1)}: mean 1, variance 2.

    f(s) = 1 / (2 - s).  Its iterates are closed form:
    f^{o t}(0) = t / (t + 1), so P(Z_t > 0) = 1 / (t + 1) exactly.
    """
    return 1.0 / (2.0 - s)


# ---------------------------------------------------------------------------
# Extinction / survival by pgf iteration
# ---------------------------------------------------------------------------

def extinction_prob(pgf_fn, t: int) -> float:
    """q_t = P(Z_t = 0) = f^{o t}(0), computed by iteration."""
    q = 0.0
    for _ in range(t):
        q = pgf_fn(q)
    return q


def survival_prob(pgf_fn, t: int) -> float:
    return 1.0 - extinction_prob(pgf_fn, t)


# ---------------------------------------------------------------------------
# Exact distribution of Z_t (Fraction DP by polynomial composition)
# ---------------------------------------------------------------------------

def dist_exact(dist, t: int):
    """Exact law of Z_t as a list of Fractions (index = population).

    pgf_{k+1}(s) = pgf_k(f(s)); coefficients by composing the polynomial
    pgf_k with the offspring polynomial f.  Feasible for t <= ~10 when
    max offspring is 2 (support <= 2^t).
    """
    cur = [Fraction(0), Fraction(1)]  # Z_0 = 1
    maxk = max(dist)
    for _ in range(t):
        nxt = [Fraction(0)] * ((len(cur) - 1) * maxk + 1)
        power = [Fraction(1)]  # f^0
        for pm in cur:
            if pm:
                for i, c in enumerate(power):
                    if c:
                        nxt[i] += pm * c
            new = [Fraction(0)] * (len(power) + maxk)
            for i, c in enumerate(power):
                if c:
                    for k, p in dist.items():
                        new[i + k] += c * p
            power = new
        cur = nxt
    return cur


# ---------------------------------------------------------------------------
# Large-time distribution via FFT of the iterated pgf
# ---------------------------------------------------------------------------

def _fft(a, invert=False):
    n = len(a)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j |= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    length = 2
    while length <= n:
        ang = 2 * math.pi / length * (1 if invert else -1)
        wlen = cmath.exp(1j * ang)
        for i in range(0, n, length):
            w = 1 + 0j
            half = length // 2
            for j in range(half):
                u = a[i + j]
                v = a[i + j + half] * w
                a[i + j] = u + v
                a[i + j + half] = u - v
                w *= wlen
        length <<= 1
    if invert:
        for i in range(n):
            a[i] /= n
    return a


def dist_fft(pgf_fn, t: int, size: int = 8192):
    """Float law of Z_t (truncated/aliased at ``size``).

    pgf_t = f^{o t}; evaluate it pointwise on the ``size``-th roots of
    unity by iterating f on each root, then invert the DFT.  Coefficient
    k receives the true P(Z_t = k) plus aliasing from k + size, k + 2*size,
    ... which is negligible for the t used here (conditional mean ~ t/2).
    """
    vals = [cmath.exp(2j * math.pi * i / size) for i in range(size)]
    for _ in range(t):
        vals = [pgf_fn(v) for v in vals]
    # vals[i] = sum_k c_k exp(2 pi i * i k / size): recover c by the
    # forward DFT (negative exponent) divided by size.
    coeffs = _fft(vals, invert=False)
    return [c.real / size for c in coeffs]


# ---------------------------------------------------------------------------
# Reduced process Z_{s,n}
# ---------------------------------------------------------------------------

def reduced_dist_exact(dist, s: int, n: int):
    """Exact law of the reduced process Z_{s,n} (0 <= s <= n).

    Given Z_s = m, each of the m ancestors independently has descendants
    alive at time n with probability rho = P(Z_{n-s} > 0), so
    Z_{s,n} | Z_s = m ~ Binomial(m, rho).  Mixing over the exact law of
    Z_s gives the exact law.  In particular P(Z_{s,n} = 0) = P(Z_n = 0)
    and E[Z_{s,n}] = rho (since E[Z_s] = 1 in the critical case).
    """
    if not 0 <= s <= n:
        raise ValueError("need 0 <= s <= n")
    dist_s = dist_exact(dist, s)
    rho = 1 - dist_exact(dist, n - s)[0]
    out = [Fraction(0)] * (len(dist_s))
    for m, pm in enumerate(dist_s):
        if not pm:
            continue
        for r in range(m + 1):
            out[r] += pm * comb(m, r) * rho ** r * (1 - rho) ** (m - r)
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    return out


def reduced_dist_float(pgf_fn, s: int, n: int, size: int = 4096):
    """Float law of Z_{s,n} by binomial thinning of the FFT law of Z_s.

    Use for larger s, where exact Fraction binomial mixing blows up
    (rho has denominator ~2^{2^{n-s}} for binary splitting).
    """
    dist_s = dist_fft(pgf_fn, s, size=size)
    rho = survival_prob(pgf_fn, n - s)
    out = [0.0] * 256
    for m, pm in enumerate(dist_s):
        if pm < 1e-16 or m == 0:
            if m == 0:
                out[0] += pm
            continue
        # Binomial(m, rho) pmf by recurrence
        term = (1.0 - rho) ** m
        for r in range(min(m, 255) + 1):
            if r > 0:
                term *= (m - r + 1) / r * rho / (1.0 - rho)
            out[r] += pm * term
    while len(out) > 1 and out[-1] < 1e-18:
        out.pop()
    return out


def reduced_conditional_mean(pgf_fn, s: int, n: int) -> float:
    """E[Z_{s,n} | Z_n > 0] = P(Z_{n-s} > 0) / P(Z_n > 0) (critical).

    As s, n -> infinity with s/n -> u this tends to 1 / (1 - u), the
    mean of the limiting Geometric(1 - u) law on {1, 2, ...}.
    """
    return survival_prob(pgf_fn, n - s) / survival_prob(pgf_fn, n)


# ---------------------------------------------------------------------------
# Joint law of (Z_{s,n}, Z_n) for two-sided conditioning (float DP)
# ---------------------------------------------------------------------------

def joint_reduced_total(dist, s: int, n: int, cap_total: int = 160,
                        cap_r: int = 40, cap_m: int = 90):
    """Float joint law P(Z_{s,n} = r, Z_n = y) as dict {(r, y): prob}.

    Each ancestor at time s contributes (1{Y>0}, Y) with Y ~ Z_{n-s}
    (exact law, float).  The joint law is the mixture over m = Z_s of
    the m-fold convolution of that one-ancestor law.  Caps truncate
    negligible tails; marginals are cross-checked in the tests.
    """
    dist_s = [float(p) for p in dist_exact(dist, s)]
    dist_y = [float(p) for p in dist_exact(dist, n - s)]
    # one-ancestor joint law, sparse
    one = [(0, 0, dist_y[0])]
    for y in range(1, min(len(dist_y), cap_total + 1)):
        if dist_y[y] > 0:
            one.append((1, y, dist_y[y]))
    joint = {}
    cur = {(0, 0): 1.0}  # 0 ancestors
    for m in range(0, min(len(dist_s), cap_m + 1)):
        pm = dist_s[m] if m < len(dist_s) else 0.0
        if pm > 0:
            for key, v in cur.items():
                joint[key] = joint.get(key, 0.0) + pm * v
        # add one more ancestor
        nxt = {}
        for (r, y), v in cur.items():
            for dr, dy, p in one:
                nr, ny = r + dr, y + dy
                if nr <= cap_r and ny <= cap_total:
                    nxt[(nr, ny)] = nxt.get((nr, ny), 0.0) + v * p
        cur = {k: v for k, v in nxt.items() if v > 1e-18}
        if not cur:
            break
    return joint


def conditional_reduced_mean(joint, lo: int, hi: int) -> float:
    """E[Z_{s,n} | lo <= Z_n <= hi] from a joint law dict."""
    num = sum(r * v for (r, y), v in joint.items() if lo <= y <= hi)
    den = sum(v for (r, y), v in joint.items() if lo <= y <= hi)
    return num / den


def conditional_prob(joint, lo: int, hi: int) -> float:
    return sum(v for (r, y), v in joint.items() if lo <= y <= hi)


# ---------------------------------------------------------------------------
# Heavy-tailed offspring (infinite-variance regime, truncated)
# ---------------------------------------------------------------------------

def heavy_tail(alpha: float, cap: int = 60000, tail_mean: float = 0.5):
    """Offspring law with P(X=k) ~ c k^{-(1+alpha)} for 2 <= k <= cap.

    The tail constant is chosen so the tail contributes ``tail_mean`` to
    E[X]; P(X=1) = 1 - tail_mean and P(X=0) makes up the rest, so
    E[X] = 1 exactly (for the truncated law).  For 1 < alpha < 2 the
    untruncated law has infinite variance and Slack's theorem gives
    P(Z_t > 0) ~ const * t^{-1/(alpha-1)}; truncation at ``cap`` makes
    the variance finite (huge), so the power law is only an intermediate
    regime.  Returns (p0, p1, ks, ps, variance).
    """
    ks = list(range(2, cap + 1))
    ws = [k ** (-(1.0 + alpha)) for k in ks]
    mw = math.fsum(k * w for k, w in zip(ks, ws))
    c = tail_mean / mw
    ps = [c * w for w in ws]
    p1 = 1.0 - tail_mean
    p0 = 1.0 - p1 - math.fsum(ps)
    var = p1 + math.fsum(p * k * k for k, p in zip(ks, ps)) - 1.0
    return p0, p1, ks, ps, var


def heavy_survival(alpha: float, times, cap: int = 60000):
    """Survival probabilities at the given times for the truncated
    heavy-tailed law, by pgf iteration with an adaptive cutoff
    (terms with q^k below 1e-300 are skipped)."""
    p0, p1, ks, ps, _ = heavy_tail(alpha, cap=cap)
    wanted = set(times)
    out = {}
    q = 0.0
    for t in range(1, max(times) + 1):
        u = 1.0 - q
        kmax = cap if u <= 0 else min(cap, int(60.0 / u) + 2)
        s = p0 + p1 * q + math.fsum(
            p * q ** k for k, p in zip(ks, ps) if k <= kmax)
        q = s
        if t in wanted:
            out[t] = 1.0 - q
    return out


# ---------------------------------------------------------------------------
# Extinction time
# ---------------------------------------------------------------------------

def truncated_extinction_mean(pgf_fn, horizon: int) -> float:
    """E[min(T, horizon)] where T = extinction time.

    E[min(T, M)] = sum_{t<M} P(T > t) = sum_{t<M} P(Z_t > 0), with
    P(Z_0 > 0) = 1.  Since P(Z_t > 0) ~ 2/(sigma^2 t), this grows like
    (2/sigma^2) log M and E[T] = infinity in the critical case.
    """
    total = 1.0  # t = 0
    q = 0.0
    for _ in range(1, horizon):
        q = pgf_fn(q)
        total += 1.0 - q
    return total
