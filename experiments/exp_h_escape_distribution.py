"""
Exp H: Escape time distribution with statistical test.

Setup:
  Loss: L(theta) = 0.5*(theta1^2 - theta2^2)  [saddle at origin, lam_min=-2]
  Stochastic gradient noise: sigma=0.1
  Many random initializations near the saddle (within epsilon ball, epsilon=1e-3)
  Define "escaped" when ||theta|| > R_esc = 1.0

Run N_trials initializations for SGD, TGLGD (alpha in {0.3, 0.5, 0.7, 0.9}, M=5).
Record escape time T_esc for each trial (capped at T_max=5000).
Statistical tests:
  - Mann-Whitney U test (SGD vs each TGLGD): p-value, direction
  - Kolmogorov-Smirnov test on escape time distributions
  - Median escape times with 95% bootstrap confidence intervals

Outputs:
  figH1_escape_distributions.png  -- KDE/histogram of escape times
  figH2_median_escape.png         -- median + CI bar plot
  figH3_ks_test.png               -- p-value heatmap
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from itertools import product

np.random.seed(42)

# ── GL weights ────────────────────────────────────────────────────────────────
def gl_weights(alpha, M):
    w = [1.0]
    for k in range(1, M + 1):
        w.append(w[-1] * (1.0 - (1.0 + alpha) / k))
    return np.array(w)

# ── Stochastic saddle escape simulation ───────────────────────────────────────
def escape_time_tglgd(alpha, M, eta, sigma, R_esc, T_max, rng):
    """
    Single trial: TGLGD on L(theta)=0.5*(theta1^2 - theta2^2).
    gradient = (theta1, -theta2) + sigma*noise.
    Returns escape time (steps until ||theta|| > R_esc), capped at T_max.
    """
    w = gl_weights(alpha, M)
    # initialise history: tiny random perturbation
    eps0 = 1e-3
    theta = rng.standard_normal(2) * eps0
    history = [theta.copy() for _ in range(M + 1)]

    for t in range(T_max):
        # compute GL update
        update = np.zeros(2)
        for k in range(M + 1):
            g_k = np.array([history[k][0], -history[k][1]])  # det gradient
            g_k += rng.standard_normal(2) * sigma              # noise
            update += w[k] * g_k

        theta_new = history[0] - eta * update
        history = [theta_new] + history[:M]

        if np.linalg.norm(theta_new) > R_esc:
            return t + 1

    return T_max  # censored

def escape_time_sgd(eta, sigma, R_esc, T_max, rng):
    eps0 = 1e-3
    theta = rng.standard_normal(2) * eps0

    for t in range(T_max):
        g = np.array([theta[0], -theta[1]]) + rng.standard_normal(2) * sigma
        theta = theta - eta * g
        if np.linalg.norm(theta) > R_esc:
            return t + 1

    return T_max

# ── Config ────────────────────────────────────────────────────────────────────
ETA    = 0.05
SIGMA  = 0.1
R_ESC  = 1.0
T_MAX  = 5000
N_TRIALS = 500
ALPHAS = [0.3, 0.5, 0.7, 0.9]
M_FIXED = 5

rng = np.random.default_rng(42)

# ── Run simulations ───────────────────────────────────────────────────────────
print(f"Running {N_TRIALS} trials each (T_max={T_MAX})...")

sgd_times = np.array([escape_time_sgd(ETA, SIGMA, R_ESC, T_MAX, rng)
                       for _ in range(N_TRIALS)])
print(f"  SGD: median={np.median(sgd_times):.1f}, "
      f"mean={np.mean(sgd_times):.1f}, "
      f"censored={np.sum(sgd_times==T_MAX)}")

tglgd_times = {}
for alpha in ALPHAS:
    times = np.array([escape_time_tglgd(alpha, M_FIXED, ETA, SIGMA, R_ESC, T_MAX, rng)
                      for _ in range(N_TRIALS)])
    tglgd_times[alpha] = times
    print(f"  TGLGD α={alpha}, M={M_FIXED}: "
          f"median={np.median(times):.1f}, "
          f"mean={np.mean(times):.1f}, "
          f"censored={np.sum(times==T_MAX)}")

# ── Statistical tests ─────────────────────────────────────────────────────────
print("\nStatistical tests (SGD vs TGLGD):")
print(f"{'alpha':>6} {'MW_U':>10} {'MW_p':>10} {'KS_stat':>10} {'KS_p':>10} {'direction':>12}")
test_results = {}
for alpha in ALPHAS:
    t = tglgd_times[alpha]
    mw = stats.mannwhitneyu(sgd_times, t, alternative='two-sided')
    ks = stats.ks_2samp(sgd_times, t)
    direction = 'TGLGD>SGD' if np.median(t) > np.median(sgd_times) else 'TGLGD<SGD'
    test_results[alpha] = {'mw_stat': mw.statistic, 'mw_p': mw.pvalue,
                           'ks_stat': ks.statistic, 'ks_p': ks.pvalue,
                           'direction': direction}
    print(f"{alpha:6.1f} {mw.statistic:10.1f} {mw.pvalue:10.4f} "
          f"{ks.statistic:10.4f} {ks.pvalue:10.4f} {direction:>12}")

# ── Bootstrap median CI ───────────────────────────────────────────────────────
def bootstrap_median_ci(data, n_boot=2000, ci=0.95, rng_seed=0):
    rng_b = np.random.default_rng(rng_seed)
    boot_medians = [np.median(rng_b.choice(data, size=len(data), replace=True))
                    for _ in range(n_boot)]
    lo = np.percentile(boot_medians, (1 - ci) / 2 * 100)
    hi = np.percentile(boot_medians, (1 + ci) / 2 * 100)
    return np.median(data), lo, hi

sgd_med, sgd_lo, sgd_hi = bootstrap_median_ci(sgd_times)
ci_results = {'SGD': (sgd_med, sgd_lo, sgd_hi)}
for alpha in ALPHAS:
    ci_results[f'α={alpha}'] = bootstrap_median_ci(tglgd_times[alpha])

# ── Figure H1: escape time distributions ─────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
axes = axes.flatten()

colors = plt.cm.tab10(np.linspace(0, 0.9, len(ALPHAS)))
bins = np.linspace(0, T_MAX, 60)

for ai, alpha in enumerate(ALPHAS):
    ax = axes[ai]
    ax.hist(sgd_times, bins=bins, alpha=0.5, color='black', label='SGD', density=True)
    ax.hist(tglgd_times[alpha], bins=bins, alpha=0.6,
            color=colors[ai], label=f'TGLGD α={alpha}', density=True)
    ax.axvline(np.median(sgd_times), color='black', ls='--', lw=1.5)
    ax.axvline(np.median(tglgd_times[alpha]), color=colors[ai], ls='--', lw=1.5)
    r = test_results[alpha]
    ax.set_title(f'α={alpha}, M={M_FIXED}\n'
                 f'MW p={r["mw_p"]:.3f}, KS p={r["ks_p"]:.3f} ({r["direction"]})')
    ax.set_xlabel('Escape time (steps)')
    ax.set_ylabel('Density')
    ax.legend(fontsize=8)

fig.suptitle(f'Exp H: Stochastic saddle escape distributions\n'
             f'(σ={SIGMA}, η={ETA}, R={R_ESC}, N={N_TRIALS} trials each)', fontsize=11)
fig.tight_layout()
fig.savefig('figH1_escape_distributions.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("\nSaved figH1_escape_distributions.png")

# ── Figure H2: median escape time + bootstrap CI ─────────────────────────────
fig2, ax = plt.subplots(figsize=(8, 5))
labels = ['SGD'] + [f'α={a}' for a in ALPHAS]
meds   = [ci_results[k][0] for k in labels]
los    = [ci_results[k][1] for k in labels]
his    = [ci_results[k][2] for k in labels]
errs   = [[m - l for m, l in zip(meds, los)],
          [h - m for m, h in zip(meds, his)]]
bar_colors = ['black'] + [plt.cm.tab10(np.linspace(0, 0.9, len(ALPHAS)))[i]
                           for i in range(len(ALPHAS))]
xs = range(len(labels))
ax.bar(xs, meds, color=bar_colors, alpha=0.75)
ax.errorbar(xs, meds, yerr=errs, fmt='none', color='black', capsize=5, lw=1.5)
ax.axhline(sgd_med, color='black', ls='--', lw=1.2, alpha=0.5)
ax.set_xticks(list(xs))
ax.set_xticklabels(labels)
ax.set_ylabel('Median escape time (steps)')
ax.set_title(f'Exp H: Median stochastic escape time + 95% bootstrap CI\n'
             f'(M={M_FIXED}, σ={SIGMA}, η={ETA})')
fig2.tight_layout()
fig2.savefig('figH2_median_escape.png', dpi=150, bbox_inches='tight')
plt.close(fig2)
print("Saved figH2_median_escape.png")

# ── Figure H3: p-value summary (-log10 scale) ────────────────────────────────
fig3, ax = plt.subplots(figsize=(8, 4))
mw_ps = [test_results[a]['mw_p'] for a in ALPHAS]
ks_ps = [test_results[a]['ks_p'] for a in ALPHAS]
# clamp to machine epsilon to avoid log(0)
eps = np.finfo(float).tiny
mw_log = [-np.log10(max(p, eps)) for p in mw_ps]
ks_log = [-np.log10(max(p, eps)) for p in ks_ps]
xpos  = np.arange(len(ALPHAS))
ax.bar(xpos - 0.2, mw_log, 0.35, label='Mann-Whitney U', alpha=0.8)
ax.bar(xpos + 0.2, ks_log, 0.35, label='KS test', alpha=0.8)
# significance threshold: -log10(0.05) ≈ 1.30
ax.axhline(-np.log10(0.05), color='r', ls='--', lw=1.5,
           label=r'$p=0.05$ threshold')
ax.set_xticks(xpos)
ax.set_xticklabels([f'α={a}' for a in ALPHAS])
ax.set_ylabel(r'$-\log_{10}(p)$  (higher = more significant)')
ax.set_title(f'Exp H: Statistical significance (SGD vs TGLGD, M={M_FIXED})\n'
             r'Bars above red dashed line: significant at 5% level')
ax.legend()
fig3.tight_layout()
fig3.savefig('figH3_pvalue_summary.png', dpi=150, bbox_inches='tight')
plt.close(fig3)
print("Saved figH3_pvalue_summary.png")

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n=== Summary ===")
print(f"SGD median escape: {sgd_med:.1f} steps")
for alpha in ALPHAS:
    med = np.median(tglgd_times[alpha])
    r = test_results[alpha]
    rel = (med - sgd_med) / sgd_med * 100
    print(f"TGLGD α={alpha}: median={med:.1f} ({rel:+.1f}% vs SGD), "
          f"MW p={r['mw_p']:.4f}, {r['direction']}")
