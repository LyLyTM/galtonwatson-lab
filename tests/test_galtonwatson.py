import math
import unittest
from fractions import Fraction

from galtonwatson.core import (
    BINARY, BINARY_SUB, BINARY_SUPER, UNIFORM3,
    conditional_prob, conditional_reduced_mean, dist_exact, dist_fft,
    extinction_prob, heavy_survival, heavy_tail, joint_reduced_total,
    mean, pgf, pgf_geometric, pgf_poisson, reduced_conditional_mean,
    reduced_dist_exact, reduced_dist_float, survival_prob, truncated_extinction_mean, variance,
)

BIN = lambda s: pgf(BINARY, s)
UNI = lambda s: pgf(UNIFORM3, s)


class TestOffspring(unittest.TestCase):
    def test_means_and_variances(self):
        self.assertEqual(mean(BINARY), 1)
        self.assertEqual(variance(BINARY), 1)
        self.assertEqual(mean(UNIFORM3), 1)
        self.assertEqual(variance(UNIFORM3), Fraction(2, 3))
        self.assertEqual(mean(BINARY_SUB), Fraction(9, 10))
        self.assertEqual(mean(BINARY_SUPER), Fraction(11, 10))


class TestExactDist(unittest.TestCase):
    def test_probabilities_sum_to_one(self):
        for dist in (BINARY, UNIFORM3):
            for t in range(0, 9):
                self.assertEqual(sum(dist_exact(dist, t)), 1)

    def test_mean_and_variance_of_Zt(self):
        # Critical: E[Z_t] = 1, Var(Z_t) = sigma^2 t exactly.
        for dist in (BINARY, UNIFORM3):
            sig2 = variance(dist)
            for t in range(1, 9):
                d = dist_exact(dist, t)
                m = sum(k * p for k, p in enumerate(d))
                v = sum(p * (k - m) ** 2 for k, p in enumerate(d))
                self.assertEqual(m, 1)
                self.assertEqual(v, sig2 * t)

    def test_binary_parity(self):
        # Binary splitting: Z_t is even for every t >= 1.
        d = dist_exact(BINARY, 7)
        for k in range(1, len(d), 2):
            self.assertEqual(d[k], 0)

    def test_extinction_matches_exact(self):
        for t in range(1, 11):
            exact = float(dist_exact(BINARY, t)[0])
            self.assertAlmostEqual(extinction_prob(BIN, t), exact, places=12)


class TestSurvivalAsymptotics(unittest.TestCase):
    def test_geometric_closed_form(self):
        # Geometric offspring: P(Z_t > 0) = 1/(t+1) exactly.
        for t in (1, 2, 5, 10, 100, 400):
            self.assertAlmostEqual(
                survival_prob(pgf_geometric, t), 1.0 / (t + 1), places=12)

    def test_kolmogorov_limit_binary(self):
        # t * P(Z_t > 0) increases towards 2/sigma^2 = 2.
        vals = [t * survival_prob(BIN, t) for t in (10, 50, 100, 200, 400)]
        self.assertEqual(vals, sorted(vals))
        self.assertTrue(1.95 < vals[-1] < 2.0)

    def test_kolmogorov_limit_uniform3(self):
        # 2/sigma^2 = 3.
        v = 400 * survival_prob(UNI, 400)
        self.assertTrue(2.9 < v < 3.0)

    def test_universality_same_variance(self):
        # Poisson(1) and binary both have sigma^2 = 1: survival ratio -> 1.
        r100 = survival_prob(pgf_poisson, 100) / survival_prob(BIN, 100)
        r400 = survival_prob(pgf_poisson, 400) / survival_prob(BIN, 400)
        self.assertTrue(1.0 < r400 < r100 < 1.05)

    def test_subcritical_exponential_decay(self):
        sub = lambda s: pgf(BINARY_SUB, s)
        ratio = survival_prob(sub, 200) / survival_prob(sub, 100)
        self.assertLess(ratio, 0.01)  # far faster than critical 100/200

    def test_supercritical_plateau(self):
        sup = lambda s: pgf(BINARY_SUPER, s)
        # Extinction prob is the smaller root of q = 9/20 + 11/20 q^2,
        # i.e. q = 9/11, so survival tends to 2/11.
        self.assertAlmostEqual(survival_prob(sup, 400), 2.0 / 11.0, places=9)


class TestFFTDist(unittest.TestCase):
    def test_fft_matches_exact(self):
        exact = dist_exact(BINARY, 8)
        approx = dist_fft(BIN, 8, size=1024)
        for k in range(0, 64):
            self.assertAlmostEqual(approx[k], float(exact[k]), places=9)

    def test_yaglom_limit(self):
        # P(Z_t <= t/2 | Z_t > 0) -> 1 - exp(-1) for binary (sigma^2=1,
        # Exp mean 1/2, so P(Z_t/t <= 1/2) -> 1 - e^{-1}).
        t = 200
        d = dist_fft(BIN, t)
        surv = 1.0 - d[0]
        cdf = sum(d[1:t // 2 + 1]) / surv
        self.assertTrue(0.58 < cdf < 0.6322)
        # Conditional mean / t -> sigma^2 / 2 = 1/2 from above.
        cond_mean = 1.0 / surv
        self.assertTrue(0.5 < cond_mean / t < 0.53)

    def test_small_deviation_fixed_k(self):
        # P(Z_t = 2) ~ c / t^2 with c = 8 for binary: span 2 doubles the
        # Yaglom density factor (2/sigma^2) and survival ~ 2/t, so
        # c = 2 (span) * 2 (density) * 2 (survival) = 8.  Convergence is
        # slow; t^2 P(Z_t=2) is still only ~5 at t = 100.
        vals = []
        for t in (20, 40, 100):
            d = dist_fft(BIN, t)
            vals.append(t * t * d[2])
        self.assertEqual(vals, sorted(vals))
        self.assertTrue(4.8 < vals[-1] < 5.2)
        self.assertLess(vals[-1], 8.0)


class TestReducedProcess(unittest.TestCase):
    def test_reduced_zero_iff_extinct(self):
        for s, n in ((2, 5), (3, 7), (5, 9)):
            red = reduced_dist_exact(BINARY, s, n)
            self.assertEqual(red[0], dist_exact(BINARY, n)[0])

    def test_reduced_mean_identity(self):
        # E[Z_{s,n}] = P(Z_{n-s} > 0) exactly (critical).
        for s, n in ((2, 5), (4, 9), (6, 10)):
            red = reduced_dist_exact(BINARY, s, n)
            m = sum(r * p for r, p in enumerate(red))
            rho = 1 - dist_exact(BINARY, n - s)[0]
            self.assertEqual(m, rho)

    def test_reduced_sums_to_one(self):
        red = reduced_dist_exact(UNIFORM3, 4, 8)
        self.assertEqual(sum(red), 1)

    def test_conditional_mean_limit(self):
        # E[Z_{s,n} | Z_n > 0] -> 1/(1-u), u = s/n, from below.
        for s, n in ((10, 20), (20, 40), (40, 80)):
            v = reduced_conditional_mean(BIN, s, n)
            self.assertLess(v, 2.0)
        v80 = reduced_conditional_mean(BIN, 40, 80)
        v20 = reduced_conditional_mean(BIN, 10, 20)
        self.assertLess(v20, v80)
        self.assertTrue(1.85 < v80 < 2.0)

    def test_conditional_law_near_geometric(self):
        # P(Z_{s,n} = 1 | Z_n > 0) decreases towards 1 - u = 1/2.
        probs = []
        for s, n in ((5, 10), (8, 16), (20, 40)):
            red = reduced_dist_float(BIN, s, n)
            surv = 1 - red[0]
            probs.append(red[1] / surv)
        self.assertTrue(0.5 < probs[2] < probs[1] < probs[0] < 0.65)


class TestJointTwoSided(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.joint = joint_reduced_total(
            BINARY, 8, 16, cap_total=80, cap_r=24, cap_m=48)

    def test_marginal_total_matches_fft(self):
        exact = dist_fft(BIN, 16, size=4096)
        for y in (0, 2, 4, 6, 10, 20):
            marg = sum(v for (r, yy), v in self.joint.items() if yy == y)
            self.assertAlmostEqual(marg, exact[y], places=6)

    def test_marginal_reduced_matches_float(self):
        exact = reduced_dist_float(BIN, 8, 16)
        for r in range(0, 6):
            marg = sum(v for (rr, y), v in self.joint.items() if rr == r)
            self.assertAlmostEqual(marg, exact[r], places=6)

    def test_small_final_population_fewer_ancestors(self):
        # Two-sided restriction Z_n small (but positive) forces the
        # reduced count down versus conditioning on survival alone.
        small = conditional_reduced_mean(self.joint, 2, 6)
        surv_only = conditional_reduced_mean(self.joint, 2, 80)
        large = conditional_reduced_mean(self.joint, 24, 80)
        self.assertLess(small, surv_only)
        self.assertLess(surv_only, large)

    def test_conditional_prob_positive(self):
        self.assertGreater(conditional_prob(self.joint, 2, 6), 0.0)


class TestHeavyTail(unittest.TestCase):
    def test_construction_mean_one(self):
        p0, p1, ks, ps, var = heavy_tail(1.5, cap=20000)
        total = p0 + p1 + math.fsum(ps)
        mean_x = p1 + math.fsum(p * k for k, p in zip(ks, ps))
        self.assertAlmostEqual(total, 1.0, places=12)
        self.assertAlmostEqual(mean_x, 1.0, places=9)
        self.assertGreater(var, 50.0)  # huge but finite (truncated)

    def test_slack_slope_intermediate_regime(self):
        # alpha = 1.5: Slack exponent -1/(alpha-1) = -2.  Log-log slope
        # of survival between t=40 and t=80 should be near -2, much
        # steeper than the finite-variance -1.
        surv = heavy_survival(1.5, [40, 80])
        slope = math.log(surv[80] / surv[40]) / math.log(2.0)
        self.assertTrue(-2.1 < slope < -1.7)

    def test_heavier_tail_faster_decay(self):
        s125 = heavy_survival(1.25, [40])[40]
        s15 = heavy_survival(1.5, [40])[40]
        s_bin = survival_prob(BIN, 40)
        self.assertLess(s125, s15)
        self.assertLess(s15, s_bin)


class TestExtinctionTime(unittest.TestCase):
    def test_truncated_mean_log_growth(self):
        # E[min(T,M)] ~ 2 log M for binary; increments per doubling -> 2 ln 2.
        e100 = truncated_extinction_mean(BIN, 100)
        e200 = truncated_extinction_mean(BIN, 200)
        e400 = truncated_extinction_mean(BIN, 400)
        inc1, inc2 = e200 - e100, e400 - e200
        self.assertLess(inc1, inc2)
        self.assertTrue(1.2 < inc2 < 2 * math.log(2))

    def test_median_extinction_small(self):
        # P(T > t) = P(Z_t > 0) crosses 1/2 at t = 1 for binary
        # (survival at t=1 is exactly 1/2), yet E[T] = infinity.
        self.assertEqual(survival_prob(BIN, 1), 0.5)
        self.assertLess(survival_prob(BIN, 2), 0.5)


if __name__ == "__main__":
    unittest.main()
