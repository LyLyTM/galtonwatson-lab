"""Benchmark tables for galtonwatson-lab.  Run: python3 -m benchmarks.bench"""

import math
import time

from galtonwatson.core import (
    BINARY, BINARY_SUB, BINARY_SUPER, UNIFORM3,
    conditional_prob, conditional_reduced_mean, dist_exact, dist_fft,
    heavy_survival, heavy_tail, joint_reduced_total, pgf, pgf_geometric,
    pgf_poisson, reduced_conditional_mean, reduced_dist_float,
    survival_prob, truncated_extinction_mean, variance,
)

BIN = lambda s: pgf(BINARY, s)
UNI = lambda s: pgf(UNIFORM3, s)


def table1_survival():
    print("== 1. Survival: t * P(Z_t > 0) -> 2/sigma^2 ==")
    print("   binary sigma2=1 (limit 2), uniform3 sigma2=2/3 (limit 3),")
    print("   Poisson sigma2=1 (limit 2), geometric sigma2=2 (limit 1, exact t/(t+1))")
    for t in (5, 10, 20, 50, 100, 200, 400):
        print(f"  t={t:4d}  binary {t*survival_prob(BIN,t):.4f}  "
              f"uniform3 {t*survival_prob(UNI,t):.4f}  "
              f"poisson {t*survival_prob(pgf_poisson,t):.4f}  "
              f"geometric {t*survival_prob(pgf_geometric,t):.4f}")


def table2_yaglom():
    print("== 2. Yaglom limit, binary: Z_t/t | Z_t>0 => Exp(mean 1/2) ==")
    for t in (20, 40, 100, 200):
        d = dist_fft(BIN, t)
        surv = 1.0 - d[0]
        cdf_half = sum(d[1:t // 2 + 1]) / surv
        cdf_one = sum(d[1:t + 1]) / surv
        print(f"  t={t:4d}  E[Z_t|surv]/t={1.0/(t*surv):.4f} (limit 0.5)  "
              f"P(Z_t<=t/2|surv)={cdf_half:.4f} (limit {1-math.exp(-1):.4f})  "
              f"P(Z_t<=t|surv)={cdf_one:.4f} (limit {1-math.exp(-2):.4f})")


def table3_small_deviation():
    print("== 3. Small deviations: t^2 P(Z_t = k), fixed k ==")
    print("   binary (span 2): limit 8 for even k>=2; uniform3/Poisson")
    print("   (span 1): limits 9 and 4.  Convergence is slow.")
    for t in (10, 20, 40, 100, 200):
        db = dist_fft(BIN, t)
        du = dist_fft(UNI, t)
        dp = dist_fft(pgf_poisson, t)
        print(f"  t={t:4d}  binary k=2: {t*t*db[2]:.3f}  k=4: {t*t*db[4]:.3f}  "
              f"uniform3 k=1: {t*t*du[1]:.3f}  poisson k=1: {t*t*dp[1]:.3f}")


def table4_reduced_mean():
    print("== 4. Reduced process conditional mean E[Z_{s,n}|Z_n>0] -> 1/(1-u) ==")
    for u_num, u_den in ((1, 4), (1, 2), (3, 4)):
        row = []
        for n in (20, 40, 80, 160):
            s = n * u_num // u_den
            row.append(f"n={n}: {reduced_conditional_mean(BIN, s, n):.4f}")
        print(f"  u={u_num/u_den:.2f} limit {1/(1-u_num/u_den):.4f}  " + "  ".join(row))


def table5_reduced_law():
    print("== 5. Reduced law vs limiting Geometric(1-u) on {1,2,...}, u=1/2 ==")
    for s, n in ((5, 10), (10, 20), (20, 40)):
        red = reduced_dist_float(BIN, s, n)
        surv = 1.0 - red[0]
        cond = [red[r] / surv for r in range(1, 7)]
        geom = [0.5 ** r for r in range(1, 7)]
        tv = 0.5 * (sum(abs(a - b) for a, b in zip(cond, geom))
                    + abs((1 - sum(cond)) - (1 - sum(geom))))
        print(f"  s={s:3d} n={n:3d}  cond={[round(c,4) for c in cond]}  TV={tv:.4f}")


def table6_two_sided():
    print("== 6. Two-sided conditioning on Z_n (binary, s=8, n=16) ==")
    joint = joint_reduced_total(BINARY, 8, 16, cap_total=80, cap_r=24, cap_m=48)
    for lo, hi, label in ((2, 4, "Z_n in [2,4]   small deviation"),
                          (2, 8, "Z_n in [2,8]"),
                          (2, 80, "Z_n >= 2       survival only"),
                          (10, 20, "Z_n in [10,20]"),
                          (24, 80, "Z_n >= 24      large")):
        print(f"  {label:32s} P={conditional_prob(joint, lo, hi):.4f}  "
              f"E[Z_{{8,16}}|cond]={conditional_reduced_mean(joint, lo, hi):.4f}")


def table7_heavy_tail():
    print("== 7. Heavy tails: survival decay, Slack exponent -1/(alpha-1) ==")
    times = [10, 20, 40, 80, 160]
    for alpha in (1.25, 1.5, 1.75):
        _, _, _, _, var = heavy_tail(alpha)
        surv = heavy_survival(alpha, times)
        slopes = [math.log(surv[b] / surv[a]) / math.log(b / a)
                  for a, b in zip(times, times[1:])]
        print(f"  alpha={alpha} truncated var={var:.0f} theory slope "
              f"{-1/(alpha-1):.2f}  surv=" +
              " ".join(f"{surv[t]:.5f}" for t in times) +
              "  slopes=" + " ".join(f"{x:.2f}" for x in slopes))
    print(f"  binary (finite var) surv=" +
          " ".join(f"{survival_prob(BIN,t):.5f}" for t in times))


def table8_extinction_time():
    print("== 8. Extinction time T (binary): median 1, E[T] = infinity ==")
    for m in (10, 100, 1000, 10000):
        e = truncated_extinction_mean(BIN, m)
        print(f"  E[min(T,{m:6d})] = {e:.4f}   2 ln M = {2*math.log(m):.4f}   "
              f"ratio = {e/(2*math.log(m)):.4f}")


def table9_ablation_mean():
    print("== 9. Ablation: mean != 1 destroys the critical regime ==")
    sub = lambda s: pgf(BINARY_SUB, s)
    sup = lambda s: pgf(BINARY_SUPER, s)
    for t in (10, 50, 100, 200):
        print(f"  t={t:4d}  subcritical(0.9) surv={survival_prob(sub,t):.6f}  "
              f"critical surv={survival_prob(BIN,t):.6f}  "
              f"supercritical(1.1) surv={survival_prob(sup,t):.6f} (limit 2/11=0.1818)")


def table10_exact_vs_fft():
    print("== 10. Exact Fraction DP vs FFT float law (binary) ==")
    for t in (6, 8, 10):
        exact = dist_exact(BINARY, t)
        approx = dist_fft(BIN, t, size=4096)
        err = max(abs(approx[k] - float(exact[k])) for k in range(len(exact)))
        print(f"  t={t:3d}  support<={2**t:5d}  max|fft-exact|={err:.2e}  "
              f"P(Z_t=0) exact={float(exact[0]):.6f}")
    print(f"  variances: binary {variance(BINARY)}, uniform3 {variance(UNIFORM3)}")


def main():
    start = time.time()
    for fn in (table1_survival, table2_yaglom, table3_small_deviation,
               table4_reduced_mean, table5_reduced_law, table6_two_sided,
               table7_heavy_tail, table8_extinction_time,
               table9_ablation_mean, table10_exact_vs_fft):
        fn()
    print(f"total {time.time()-start:.1f}s")


if __name__ == "__main__":
    main()
