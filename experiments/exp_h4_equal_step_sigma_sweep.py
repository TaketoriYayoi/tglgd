"""
Exp H4: Sigma sweep under equal effective step size.

Combines Exp H2 (sigma sweep) and Exp H3 (equal effective step).
For each sigma, TGLGD uses eta_eq = eta_SGD / (2 - S_M) so that the
effective step eta*(2-S_M) equals eta_SGD for all (alpha, M).

This answers: at equal effective step, does the crossover sigma move?
Expected: since equal effective step already reverses the direction
(TGLGD faster at sigma=0.1), the crossover may vanish or shift to
very small sigma.

Configurations: alpha in {0.5, 0.9}, M=5.
sigma in {0.01, 0.05, 0.1, 0.3, 0.5, 1.0, 2.0}.

Outputs:
  figH4a_equal_step_sigma_median.png  -- median escape time vs sigma
  figH4b_equal_step_sigma_ratio.png   -- TGLGD/SGD ratio vs sigma
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

np.random.seed(99)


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
R_ESC    = 1.0
T_MAX    = 10000
N_TRIALS = 500
SIGMAS   = [0.01, 0.05, 0.1, 0.3, 0.5, 1.0, 2.0]
CONFIGS  = [(0.5, 5), (0.9, 5)]

rng = np.random.default_rng(99)

# precompute equal effective step sizes
sm_vals = {(a, M): SM(a, M) for a, M in CONFIGS}
eta_eq  = {(a, M): ETA_SGD / (2.0 - sm_vals[(a, M)]) for a, M in CONFIGS}
for (a, M), sm in sm_vals.items():
    print(f"alpha={a}, M={M}: SM={sm:.4f}, eta_eq={eta_eq[(a,M)]:.4f} "
          f"(SGD eta={ETA_SGD})")

results = {}   # key: ('SGD', sigma) or (alpha, M, sigma)

for sigma in SIGMAS:
    print(f"\nsigma={sigma}")
    sgd_t = np.array([escape_time_sgd(ETA_SGD, sigma, R_ESC, T_MAX, rng)
                      for _ in range(N_TRIALS)])
    results[('SGD', sigma)] = sgd_t
    print(f"  SGD eta={ETA_SGD}: median={np.median(sgd_t):.1f}, "
          f"censored={np.sum(sgd_t==T_MAX)}")

    for alpha, M in CONFIGS:
        t_arr = np.array([
            escape_time_tglgd(alpha, M, eta_eq[(alpha, M)], sigma,
                              R_ESC, T_MAX, rng)
            for _ in range(N_TRIALS)
        ])
        results[(alpha, M, sigma)] = t_arr
        mw  = stats.mannwhitneyu(sgd_t, t_arr, alternative='two-sided')
        direction = 'TGLGD<SGD' if np.median(t_arr) < np.median(sgd_t) else 'TGLGD>=SGD'
        print(f"  TGLGD α={alpha},M={M} (eta_eq={eta_eq[(alpha,M)]:.4f}): "
              f"median={np.median(t_arr):.1f}, censored={np.sum(t_arr==T_MAX)}, "
              f"MW p={mw.pvalue:.4f}, {direction}")

# ── Figure H4a: median escape time vs sigma ──────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
ax.semilogy(SIGMAS, [np.median(results[('SGD', s)]) for s in SIGMAS],
            'o-', color='black', lw=1.8, ms=7, label='SGD')
for alpha, M, c, mk in [(0.5, 5, 'tab:blue', 's'), (0.9, 5, 'tab:red', '^')]:
    meds = [np.median(results[(alpha, M, s)]) for s in SIGMAS]
    ax.semilogy(SIGMAS, meds, marker=mk, color=c, lw=1.8, ms=7,
                label=rf'TGLGD $\alpha={alpha}$, M={M} (equal eff. step)')

ax.set_xlabel(r'Noise level $\sigma$')
ax.set_ylabel('Median escape time (steps, log scale)')
ax.set_title(r'Exp H4: Median saddle escape time vs.\ $\sigma$, equal effective step'
             '\n'
             r'($\eta_{\rm eff}=0.05$ for all, $N=500$ trials)')
ax.legend()
ax.set_xticks(SIGMAS)
ax.set_xticklabels([str(s) for s in SIGMAS])
fig.tight_layout()
fig.savefig('figH4a_equal_step_sigma_median.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("\nSaved figH4a_equal_step_sigma_median.png")

# ── Figure H4b: TGLGD/SGD ratio vs sigma ─────────────────────────────────────
fig2, ax2 = plt.subplots(figsize=(8, 5))
for alpha, M, c, mk in [(0.5, 5, 'tab:blue', 's'), (0.9, 5, 'tab:red', '^')]:
    ratios = []
    for sigma in SIGMAS:
        sgd_med  = np.median(results[('SGD', sigma)])
        tgld_med = np.median(results[(alpha, M, sigma)])
        ratios.append(tgld_med / sgd_med)
    ax2.semilogy(SIGMAS, ratios, marker=mk, color=c, lw=1.8, ms=7,
                 label=rf'TGLGD $\alpha={alpha}$, M={M}')

ax2.axhline(1.0, color='k', ls='--', lw=1.2, label='TGLGD = SGD')
ax2.set_xlabel(r'Noise level $\sigma$')
ax2.set_ylabel('Median escape ratio TGLGD/SGD (log scale)')
ax2.set_title(r'Exp H4: TGLGD/SGD escape ratio vs.\ $\sigma$, equal effective step'
              '\nRatio < 1 means TGLGD escapes faster')
ax2.legend()
ax2.set_xticks(SIGMAS)
ax2.set_xticklabels([str(s) for s in SIGMAS])
fig2.tight_layout()
fig2.savefig('figH4b_equal_step_sigma_ratio.png', dpi=150, bbox_inches='tight')
plt.close(fig2)
print("Saved figH4b_equal_step_sigma_ratio.png")

# ── Summary table ─────────────────────────────────────────────────────────────
print("\n=== Summary: TGLGD/SGD median escape ratio (equal effective step) ===")
print(f"{'sigma':>6}  {'α=0.5,M=5':>12}  {'α=0.9,M=5':>12}")
for sigma in SIGMAS:
    sgd_med = np.median(results[('SGD', sigma)])
    r05 = np.median(results[(0.5, 5, sigma)]) / sgd_med
    r09 = np.median(results[(0.9, 5, sigma)]) / sgd_med
    flag05 = '*' if r05 < 1.0 else ' '
    flag09 = '*' if r09 < 1.0 else ' '
    print(f"{sigma:6.2f}  {r05:11.3f}{flag05}  {r09:11.3f}{flag09}")
print("(* = TGLGD faster than SGD)")
