"""
Exp H2: Sigma sweep for stochastic saddle escape.

Same setup as Exp H but varying sigma in {0.01, 0.1, 0.5, 1.0, 2.0}.
Fixed alpha=0.9, M=5 (the case with largest deterministic drag).
Also runs alpha=0.5 for comparison.

Goal: find the noise level at which stochastic amplification can overcome
deterministic history drag, i.e., where TGLGD escape time approaches or
falls below SGD's.

Outputs:
  figH2a_sigma_sweep_median.png  -- median escape time vs sigma (TGLGD vs SGD)
  figH2b_sigma_sweep_ratio.png   -- TGLGD/SGD median ratio vs sigma (log scale)
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

np.random.seed(42)

def gl_weights(alpha, M):
    w = [1.0]
    for k in range(1, M + 1):
        w.append(w[-1] * (1.0 - (1.0 + alpha) / k))
    return np.array(w)

def escape_time_tglgd(alpha, M, eta, sigma, R_esc, T_max, rng):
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
        theta_new = history[0] - eta * update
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

ETA      = 0.05
R_ESC    = 1.0
T_MAX    = 10000
N_TRIALS = 500
SIGMAS   = [0.01, 0.1, 0.5, 1.0, 2.0]
CONFIGS  = [(0.5, 5), (0.9, 5)]  # (alpha, M)

rng = np.random.default_rng(42)

results = {}  # key: (alpha, M, sigma) or ('SGD', sigma)

for sigma in SIGMAS:
    print(f"\nsigma={sigma}")
    sgd_t = np.array([escape_time_sgd(ETA, sigma, R_ESC, T_MAX, rng)
                      for _ in range(N_TRIALS)])
    results[('SGD', sigma)] = sgd_t
    print(f"  SGD: median={np.median(sgd_t):.1f}, censored={np.sum(sgd_t==T_MAX)}")

    for alpha, M in CONFIGS:
        t_arr = np.array([escape_time_tglgd(alpha, M, ETA, sigma, R_ESC, T_MAX, rng)
                          for _ in range(N_TRIALS)])
        results[(alpha, M, sigma)] = t_arr
        mw = stats.mannwhitneyu(sgd_t, t_arr, alternative='two-sided')
        direction = 'TGLGD>SGD' if np.median(t_arr) > np.median(sgd_t) else 'TGLGD<SGD'
        print(f"  TGLGD α={alpha},M={M}: median={np.median(t_arr):.1f}, "
              f"censored={np.sum(t_arr==T_MAX)}, MW p={mw.pvalue:.4f}, {direction}")

# ── Figure H2a: median escape time vs sigma ───────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
colors = {'SGD': 'black', (0.5, 5): 'tab:blue', (0.9, 5): 'tab:red'}
markers = {'SGD': 'o', (0.5, 5): 's', (0.9, 5): '^'}
labels  = {'SGD': 'SGD', (0.5, 5): r'TGLGD $\alpha=0.5$, M=5',
           (0.9, 5): r'TGLGD $\alpha=0.9$, M=5'}

for key, c, mk, lb in [
    ('SGD', 'black', 'o', 'SGD'),
    ((0.5, 5), 'tab:blue', 's', r'TGLGD $\alpha=0.5$, M=5'),
    ((0.9, 5), 'tab:red', '^', r'TGLGD $\alpha=0.9$, M=5'),
]:
    meds = []
    for sigma in SIGMAS:
        if key == 'SGD':
            meds.append(np.median(results[('SGD', sigma)]))
        else:
            meds.append(np.median(results[(key[0], key[1], sigma)]))
    ax.semilogy(SIGMAS, meds, marker=mk, color=c, lw=1.8, ms=7, label=lb)

ax.set_xlabel(r'Noise level $\sigma$')
ax.set_ylabel('Median escape time (steps, log scale)')
ax.set_title(r'Exp H2: Median saddle escape time vs.\ $\sigma$' '\n'
             r'($\eta=0.05$, $R_{\rm esc}=1$, $N=500$ trials)')
ax.legend()
ax.set_xticks(SIGMAS)
ax.set_xticklabels([str(s) for s in SIGMAS])
fig.tight_layout()
fig.savefig('figH2a_sigma_sweep_median.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("\nSaved figH2a_sigma_sweep_median.png")

# ── Figure H2b: TGLGD/SGD ratio vs sigma ──────────────────────────────────────
fig2, ax2 = plt.subplots(figsize=(8, 5))
for alpha, M, c, mk, lb in [
    (0.5, 5, 'tab:blue', 's', r'TGLGD $\alpha=0.5$, M=5'),
    (0.9, 5, 'tab:red', '^', r'TGLGD $\alpha=0.9$, M=5'),
]:
    ratios = []
    for sigma in SIGMAS:
        sgd_med  = np.median(results[('SGD', sigma)])
        tgld_med = np.median(results[(alpha, M, sigma)])
        ratios.append(tgld_med / sgd_med)
    ax2.semilogy(SIGMAS, ratios, marker=mk, color=c, lw=1.8, ms=7, label=lb)

ax2.axhline(1.0, color='k', ls='--', lw=1.2, label='TGLGD = SGD')
ax2.set_xlabel(r'Noise level $\sigma$')
ax2.set_ylabel('Median escape ratio TGLGD/SGD (log scale)')
ax2.set_title(r'Exp H2: TGLGD/SGD escape ratio vs.\ $\sigma$' '\n'
              'Ratio < 1 means TGLGD escapes faster')
ax2.legend()
ax2.set_xticks(SIGMAS)
ax2.set_xticklabels([str(s) for s in SIGMAS])
fig2.tight_layout()
fig2.savefig('figH2b_sigma_sweep_ratio.png', dpi=150, bbox_inches='tight')
plt.close(fig2)
print("Saved figH2b_sigma_sweep_ratio.png")

# ── Summary table ─────────────────────────────────────────────────────────────
print("\n=== Summary: TGLGD/SGD median escape ratio ===")
print(f"{'sigma':>6}  {'α=0.5,M=5':>12}  {'α=0.9,M=5':>12}")
for sigma in SIGMAS:
    sgd_med = np.median(results[('SGD', sigma)])
    r05 = np.median(results[(0.5, 5, sigma)]) / sgd_med
    r09 = np.median(results[(0.9, 5, sigma)]) / sgd_med
    print(f"{sigma:6.2f}  {r05:12.3f}  {r09:12.3f}")
