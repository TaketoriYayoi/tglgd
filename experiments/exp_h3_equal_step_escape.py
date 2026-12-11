"""
Exp H3: Equal effective step saddle escape.

Same saddle L(theta)=0.5*(theta1^2 - theta2^2), sigma=0.1.
Compare SGD vs TGLGD at equal EFFECTIVE step:
  eta_eq = eta_SGD / (2 - S_M)  so eta_eq*(2-S_M) = eta_SGD.

N_TRIALS=500, T_MAX=5000, alpha in {0.3,0.5,0.7,0.9}, M=5.
Statistical tests: Mann-Whitney U, KS.

This separates step-size compression from memory effect in saddle escape.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

np.random.seed(123)

def gl_weights(alpha, M):
    w = [1.0]
    for k in range(1, M + 1):
        w.append(w[-1] * (1.0 - (1.0 + alpha) / k))
    return np.array(w)

def SM(alpha, M):
    return float(np.sum(np.abs(gl_weights(alpha, M))))

def escape_time_tglgd(alpha, M, eta_nom, sigma, R_esc, T_max, rng):
    w = gl_weights(alpha, M)
    eps0 = 1e-3
    theta = rng.standard_normal(2) * eps0
    history = [theta.copy() for _ in range(M + 1)]
    for t in range(T_max):
        update = np.zeros(2)
        for k in range(M + 1):
            g_k = np.array([history[k][0], -history[k][1]])
            g_k += rng.standard_normal(2) * sigma
            update += w[k] * g_k
        theta_new = history[0] - eta_nom * update
        history = [theta_new] + history[:M]
        if np.linalg.norm(theta_new) > R_esc:
            return t + 1
    return T_max

def escape_time_sgd(eta, sigma, R_esc, T_max, rng):
    eps0 = 1e-3
    theta = rng.standard_normal(2) * eps0
    for t in range(T_max):
        g = np.array([theta[0], -theta[1]]) + rng.standard_normal(2) * sigma
        theta = theta - eta * g
        if np.linalg.norm(theta) > R_esc:
            return t + 1
    return T_max

ETA_SGD  = 0.05
SIGMA    = 0.1
R_ESC    = 1.0
T_MAX    = 5000
N_TRIALS = 500
ALPHAS   = [0.3, 0.5, 0.7, 0.9]
M_FIXED  = 5

rng = np.random.default_rng(123)

print(f"Running {N_TRIALS} trials (T_max={T_MAX}, sigma={SIGMA})...")
sgd_times = np.array([escape_time_sgd(ETA_SGD, SIGMA, R_ESC, T_MAX, rng)
                      for _ in range(N_TRIALS)])
print(f"  SGD (eta={ETA_SGD}): median={np.median(sgd_times):.1f}, "
      f"censored={np.sum(sgd_times==T_MAX)}")

results = {}
sm_vals = {}
for alpha in ALPHAS:
    sm = SM(alpha, M_FIXED)
    eff_factor = 2.0 - sm
    eta_eq = ETA_SGD / eff_factor
    sm_vals[alpha] = sm
    print(f"  TGLGD alpha={alpha}, SM={sm:.4f}, eta_eq={eta_eq:.4f}")
    times = np.array([escape_time_tglgd(alpha, M_FIXED, eta_eq, SIGMA, R_ESC, T_MAX, rng)
                      for _ in range(N_TRIALS)])
    results[alpha] = times
    mw = stats.mannwhitneyu(sgd_times, times, alternative='two-sided')
    ks = stats.ks_2samp(sgd_times, times)
    direction = 'TGLGD>SGD' if np.median(times) > np.median(sgd_times) else 'TGLGD<=SGD'
    print(f"    median={np.median(times):.1f}, censored={np.sum(times==T_MAX)}, "
          f"MW p={mw.pvalue:.4f}, KS p={ks.pvalue:.4f}, {direction}")

# --- Figure: median escape times comparison --------------------------------
def bootstrap_median_ci(data, n_boot=2000, seed=0):
    rng_b = np.random.default_rng(seed)
    boot = [np.median(rng_b.choice(data, size=len(data), replace=True))
            for _ in range(n_boot)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return np.median(data), lo, hi

sgd_med, sgd_lo, sgd_hi = bootstrap_median_ci(sgd_times)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# left: bar chart of median escape times
labels = ['SGD'] + [f'α={a}' for a in ALPHAS]
meds, los, his = [], [], []
for lbl, alpha in zip(labels, [None]+ALPHAS):
    if alpha is None:
        m, l, h = sgd_med, sgd_lo, sgd_hi
    else:
        m, l, h = bootstrap_median_ci(results[alpha])
    meds.append(m); los.append(l); his.append(h)

colors = ['black'] + list(plt.cm.tab10(np.linspace(0, 0.4, len(ALPHAS))))
errs = [[m-l for m,l in zip(meds,los)], [h-m for m,h in zip(meds,his)]]
xs = range(len(labels))
axes[0].bar(xs, meds, color=colors, alpha=0.8)
axes[0].errorbar(xs, meds, yerr=errs, fmt='none', color='black', capsize=4)
axes[0].axhline(sgd_med, color='k', ls='--', lw=1.2, alpha=0.5)
axes[0].set_xticks(list(xs))
axes[0].set_xticklabels(labels)
axes[0].set_ylabel('Median escape time (steps)')
axes[0].set_title(f'Exp H3: Equal effective step saddle escape\n'
                  f'(M={M_FIXED}, σ={SIGMA}, η_eff={ETA_SGD})')

# right: ratio TGLGD/SGD vs alpha
ratios = [np.median(results[a]) / sgd_med for a in ALPHAS]
axes[1].bar(range(len(ALPHAS)), ratios,
            color=list(plt.cm.tab10(np.linspace(0, 0.4, len(ALPHAS)))), alpha=0.8)
axes[1].axhline(1.0, color='k', ls='--', lw=1.5, label='SGD = 1')
axes[1].set_xticks(range(len(ALPHAS)))
axes[1].set_xticklabels([f'α={a}' for a in ALPHAS])
axes[1].set_ylabel('Median escape ratio (TGLGD/SGD)')
axes[1].set_title('Escape ratio at equal effective step\n(>1 means memory drag persists)')
axes[1].legend()

fig.tight_layout()
fig.savefig('figH3_equal_step_escape.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("\nSaved figH3_equal_step_escape.png")

print("\n=== Summary (equal effective step) ===")
print(f"SGD median: {sgd_med:.1f}")
for alpha in ALPHAS:
    med = np.median(results[alpha])
    rel = (med - sgd_med) / sgd_med * 100
    print(f"TGLGD α={alpha}: median={med:.1f} ({rel:+.1f}% vs SGD), "
          f"eta_eq={ETA_SGD/(2-sm_vals[alpha]):.4f}")
