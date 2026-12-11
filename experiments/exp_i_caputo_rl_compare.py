"""
Exp I: Comparison of GL, Caputo, and R-L fractional gradient discretizations.

All three use a window of M past gradients with different weight sequences.
We compare saddle-point escape time and convergence on the toy saddle
L(theta) = 0.5*(theta1^2 - theta2^2), under equal nominal step size AND
equal effective step size.

Weight definitions (all truncated to window M, h=1):
  GL:     w_k = (-1)^k C(alpha,k),  sum |w_k| = S_M -> 2
  Caputo: c_k = (k+1)^(1-alpha) - k^(1-alpha), normalized by Gamma(2-alpha)
          update: theta_{t+1} = theta_t - eta * sum_{k=0}^{M} c_k nabla L(theta_{t-k})
          (L1 scheme, c_0=1, c_k>0 decaying)
  R-L:    Same discrete weights as GL but with initial-condition correction;
          for the truncated finite-horizon version with warm-start zeros,
          this is indistinguishable from GL. We use the shifted GL weights
          which match the standard R-L L1 discretization for k>=1:
          r_0 = 1, r_k = c_k (same as Caputo L1 for k>=1).

Note: In the optimization literature "R-L" often refers to GL with different
normalization. Here we implement the standard L1 Caputo and compare it to GL.
We add R-L as the "positive-weight" variant: all weights positive (unlike GL
where w_k<0 for k>=1), so the history SUBTRACTS past gradients (momentum-like).

Outputs:
  figI_escape_compare.png     -- median escape time comparison
  figI_sigma_sweep.png        -- sigma sweep for all three methods
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

np.random.seed(0)


# ---------- weight functions ----------

def gl_weights(alpha, M):
    """GL weights: w_0=1, w_k = w_{k-1}*(1-(1+alpha)/k)"""
    w = [1.0]
    for k in range(1, M + 1):
        w.append(w[-1] * (1.0 - (1.0 + alpha) / k))
    return np.array(w)


def caputo_l1_weights(alpha, M):
    """
    Caputo L1 scheme weights for the update
      D^alpha f(t) approx sum_{k=0}^{M} c_k [f(t-k) - f(t-k-1)] / Gamma(2-alpha)
    Reformulated as a direct gradient weighting:
      c_0 = 1, c_k = (k+1)^(1-alpha) - k^(1-alpha) > 0 for k>=1,
      normalized by 1/Gamma(2-alpha).
    All weights are positive; the method adds a NEGATIVE weighted sum of past
    gradients (since w_k > 0 and the update is -eta * sum c_k * grad_old).
    To make it a gradient descent variant analogous to GL, we use:
      theta_{t+1} = theta_t - eta * c_0 * nabla L(theta_t)
                  + eta * sum_{k=1}^M (c_k - c_{k-1}) * nabla L(theta_{t-k})
    which telescopes from the L1 formula. Concretely:
      c_0 = 1/Gamma(2-alpha)
      c_k = [(k+1)^(1-alpha) - (k-1)^(1-alpha)] / (2*Gamma(2-alpha))  <-- trapezoidal
    We use the simpler direct form: weights d_k for sum d_k * nabla L(theta_{t-k}):
      d_0 = 1
      d_k = -[(k-1)^(1-alpha) - 2*k^(1-alpha) + (k+1)^(1-alpha)] / Gamma(2-alpha), k>=1
    These are the second-difference weights of the Caputo L1 scheme (positive for k>=1).
    Reference: Li & Zeng (2015), "Numerical Methods for Fractional Calculus", eq. (3.15).
    """
    from math import gamma as G
    g2a = G(2 - alpha)
    # Direct weights from telescoping the L1 sum
    # d_0 = 1, d_k = b_{k-1} - b_k  where b_k = k^(1-alpha)/Gamma(2-alpha)
    def b(k):
        return k ** (1 - alpha) / g2a
    d = [1.0]  # d_0
    for k in range(1, M + 1):
        # d_k = b(k-1) - b(k), negative since b is increasing -> d_k < 0
        # So Caputo weights for k>=1 are NEGATIVE like GL
        d.append(b(k - 1) - b(k))
    return np.array(d)


def rl_l1_weights(alpha, M):
    """
    Riemann-Liouville discrete weights (Lubich convolution quadrature):
      omega_k = (-1)^k C(alpha, k)  -- same as GL for RL approximation
    In practice for optimization the RL operator with zero initial conditions
    gives the same weights as GL. We implement the 'positive history' variant
    where the sign pattern differs: all weights positive (add all past gradients).
    This is the 'fractional momentum' interpretation used in some papers.
    r_k = |w_k^GL| for k>=1, r_0 = 1.
    """
    w = gl_weights(alpha, M)
    r = np.abs(w)  # r_0=1, r_k=|w_k|>0 for k>=1
    return r


# ---------- simulator ----------

def SM_method(weights):
    return float(np.sum(np.abs(weights)))


def escape_time(weights, eta, sigma, R_esc, T_max, rng):
    """
    Generic escape time with given weight array (length M+1).
    update = sum_{k=0}^{M} weights[k] * grad(theta_{t-k})
    theta_{t+1} = theta_t - eta * update
    """
    M = len(weights) - 1
    eps0 = 1e-3
    theta = rng.standard_normal(2) * eps0
    history = [theta.copy() for _ in range(M + 1)]
    for t in range(T_max):
        update = np.zeros(2)
        for k in range(M + 1):
            g_k = np.array([history[k][0], -history[k][1]])
            g_k += rng.standard_normal(2) * sigma
            update += weights[k] * g_k
        theta_new = history[0] - eta * update
        history = [theta_new] + history[:M]
        if np.linalg.norm(theta_new) > R_esc:
            return t + 1
    return T_max


def run_trials(weights, eta, sigma, R_esc, T_max, N, rng):
    return np.array([escape_time(weights, eta, sigma, R_esc, T_max, rng)
                     for _ in range(N)])


# ---------- experiment ----------

ETA_NOM  = 0.05
R_ESC    = 1.0
T_MAX    = 2000
N_TRIALS = 200
ALPHAS   = [0.5, 0.9]
M_FIXED  = 5
SIGMAS   = [0.01, 0.1, 0.5, 1.0, 2.0]

rng = np.random.default_rng(0)

print("=" * 60)
print("Exp I: GL vs Caputo vs R-L saddle escape comparison")
print("=" * 60)

for alpha in ALPHAS:
    gl_w   = gl_weights(alpha, M_FIXED)
    cap_w  = caputo_l1_weights(alpha, M_FIXED)
    rl_w   = rl_l1_weights(alpha, M_FIXED)

    sm_gl  = SM_method(gl_w)
    sm_cap = SM_method(cap_w)
    sm_rl  = SM_method(rl_w)

    print(f"\nalpha={alpha}, M={M_FIXED}")
    print(f"  GL  weights (k=0..5): {gl_w}")
    print(f"  Cap weights (k=0..5): {cap_w}")
    print(f"  R-L weights (k=0..5): {rl_w}")
    print(f"  SM: GL={sm_gl:.4f}, Cap={sm_cap:.4f}, R-L={sm_rl:.4f}")

print("\n--- Nominal step (eta=0.05), sigma=0.1 ---")
results_nom = {}
for alpha in ALPHAS:
    gl_w  = gl_weights(alpha, M_FIXED)
    cap_w = caputo_l1_weights(alpha, M_FIXED)
    rl_w  = rl_l1_weights(alpha, M_FIXED)

    sgd_w = np.array([1.0] + [0.0] * M_FIXED)
    sigma = 0.1

    t_sgd = run_trials(sgd_w,  ETA_NOM, sigma, R_ESC, T_MAX, N_TRIALS, rng)
    t_gl  = run_trials(gl_w,   ETA_NOM, sigma, R_ESC, T_MAX, N_TRIALS, rng)
    t_cap = run_trials(cap_w,  ETA_NOM, sigma, R_ESC, T_MAX, N_TRIALS, rng)
    t_rl  = run_trials(rl_w,   ETA_NOM, sigma, R_ESC, T_MAX, N_TRIALS, rng)

    results_nom[(alpha, 'SGD')]    = t_sgd
    results_nom[(alpha, 'GL')]     = t_gl
    results_nom[(alpha, 'Caputo')] = t_cap
    results_nom[(alpha, 'RL')]     = t_rl

    def mw(a, b): return stats.mannwhitneyu(a, b, alternative='two-sided').pvalue

    print(f"\n  alpha={alpha} (nominal step eta={ETA_NOM}, sigma={sigma}):")
    print(f"  SGD   : median={np.median(t_sgd):.1f}")
    print(f"  GL    : median={np.median(t_gl):.1f},  ratio={np.median(t_gl)/np.median(t_sgd):.3f},  MW p={mw(t_sgd,t_gl):.4f}")
    print(f"  Caputo: median={np.median(t_cap):.1f}, ratio={np.median(t_cap)/np.median(t_sgd):.3f}, MW p={mw(t_sgd,t_cap):.4f}")
    print(f"  R-L   : median={np.median(t_rl):.1f},  ratio={np.median(t_rl)/np.median(t_sgd):.3f},  MW p={mw(t_sgd,t_rl):.4f}")


print("\n--- Equal effective step, sigma=0.1 ---")
results_eq = {}
for alpha in ALPHAS:
    gl_w  = gl_weights(alpha, M_FIXED)
    cap_w = caputo_l1_weights(alpha, M_FIXED)
    rl_w  = rl_l1_weights(alpha, M_FIXED)
    sgd_w = np.array([1.0] + [0.0] * M_FIXED)
    sigma = 0.1

    sm_gl  = SM_method(gl_w)
    sm_cap = SM_method(cap_w)
    sm_rl  = SM_method(rl_w)

    eta_gl  = ETA_NOM / (2.0 - sm_gl)   if (2.0 - sm_gl)  > 0.01 else ETA_NOM
    eta_cap = ETA_NOM / (2.0 - sm_cap)  if (2.0 - sm_cap) > 0.01 else ETA_NOM
    eta_rl  = ETA_NOM / (2.0 - sm_rl)   if (2.0 - sm_rl)  > 0.01 else ETA_NOM

    t_sgd = run_trials(sgd_w, ETA_NOM, sigma, R_ESC, T_MAX, N_TRIALS, rng)
    t_gl  = run_trials(gl_w,  eta_gl,  sigma, R_ESC, T_MAX, N_TRIALS, rng)
    t_cap = run_trials(cap_w, eta_cap, sigma, R_ESC, T_MAX, N_TRIALS, rng)
    t_rl  = run_trials(rl_w,  eta_rl,  sigma, R_ESC, T_MAX, N_TRIALS, rng)

    results_eq[(alpha, 'SGD')]    = t_sgd
    results_eq[(alpha, 'GL')]     = t_gl
    results_eq[(alpha, 'Caputo')] = t_cap
    results_eq[(alpha, 'RL')]     = t_rl

    def mw(a, b): return stats.mannwhitneyu(a, b, alternative='two-sided').pvalue

    print(f"\n  alpha={alpha} (equal effective step, sigma={sigma}):")
    print(f"  eta_eq: GL={eta_gl:.4f}, Caputo={eta_cap:.4f}, R-L={eta_rl:.4f}")
    print(f"  SGD   : median={np.median(t_sgd):.1f}")
    print(f"  GL    : median={np.median(t_gl):.1f},  ratio={np.median(t_gl)/np.median(t_sgd):.3f},  MW p={mw(t_sgd,t_gl):.4f}")
    print(f"  Caputo: median={np.median(t_cap):.1f}, ratio={np.median(t_cap)/np.median(t_sgd):.3f}, MW p={mw(t_sgd,t_cap):.4f}")
    print(f"  R-L   : median={np.median(t_rl):.1f},  ratio={np.median(t_rl)/np.median(t_sgd):.3f},  MW p={mw(t_sgd,t_rl):.4f}")


# ---------- sigma sweep ----------
print("\n--- Sigma sweep: alpha=0.9, nominal step ---")
sigma_results = {}
for sigma in SIGMAS:
    alpha = 0.9
    gl_w  = gl_weights(alpha, M_FIXED)
    cap_w = caputo_l1_weights(alpha, M_FIXED)
    rl_w  = rl_l1_weights(alpha, M_FIXED)
    sgd_w = np.array([1.0] + [0.0] * M_FIXED)

    t_sgd = run_trials(sgd_w, ETA_NOM, sigma, R_ESC, T_MAX, N_TRIALS, rng)
    t_gl  = run_trials(gl_w,  ETA_NOM, sigma, R_ESC, T_MAX, N_TRIALS, rng)
    t_cap = run_trials(cap_w, ETA_NOM, sigma, R_ESC, T_MAX, N_TRIALS, rng)
    t_rl  = run_trials(rl_w,  ETA_NOM, sigma, R_ESC, T_MAX, N_TRIALS, rng)

    sigma_results[sigma] = {'SGD': t_sgd, 'GL': t_gl, 'Caputo': t_cap, 'RL': t_rl}
    print(f"  sigma={sigma:.2f}: SGD={np.median(t_sgd):.1f}, "
          f"GL={np.median(t_gl):.1f} ({np.median(t_gl)/np.median(t_sgd):.3f}), "
          f"Cap={np.median(t_cap):.1f} ({np.median(t_cap)/np.median(t_sgd):.3f}), "
          f"RL={np.median(t_rl):.1f} ({np.median(t_rl)/np.median(t_sgd):.3f})")


# ---------- figures ----------
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
methods = ['SGD', 'GL', 'Caputo', 'RL']
colors  = {'SGD': 'black', 'GL': '#1f77b4', 'Caputo': '#ff7f0e', 'RL': '#2ca02c'}
labels  = {'SGD': 'SGD', 'GL': 'GL (ours)', 'Caputo': 'Caputo L1', 'RL': 'R-L (pos.)'}

# Left: nominal step, alpha=0.9
alpha = 0.9
xs = np.arange(len(methods))
meds = [np.median(results_nom[(alpha, m)]) for m in methods]
axes[0].bar(xs, meds, color=[colors[m] for m in methods], alpha=0.8)
axes[0].set_xticks(xs)
axes[0].set_xticklabels([labels[m] for m in methods])
axes[0].set_ylabel('Median escape time (steps)')
axes[0].set_title(f'Nominal step (η=0.05)\nα={alpha}, M={M_FIXED}, σ=0.1')
axes[0].axhline(np.median(results_nom[(alpha, 'SGD')]), color='k', ls='--', lw=1, alpha=0.5)

# Right: sigma sweep, alpha=0.9, ratio to SGD
for m in ['GL', 'Caputo', 'RL']:
    ratios = [np.median(sigma_results[s][m]) / np.median(sigma_results[s]['SGD'])
              for s in SIGMAS]
    axes[1].plot(SIGMAS, ratios, marker='o', label=labels[m], color=colors[m])
axes[1].axhline(1.0, color='k', ls='--', lw=1.2, label='SGD = 1')
axes[1].set_xscale('log')
axes[1].set_xlabel('Noise level σ')
axes[1].set_ylabel('Median escape ratio (method / SGD)')
axes[1].set_title(f'σ sweep: escape ratio vs noise\n(nominal step, α={alpha}, M={M_FIXED})')
axes[1].legend()
axes[1].set_ylim(0, 3)

fig.tight_layout()
fig.savefig('figI_caputo_rl_compare.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("\nSaved figI_caputo_rl_compare.png")

print("\n=== Summary ===")
print("Under nominal step (eta=0.05), sigma=0.1:")
for alpha in ALPHAS:
    sgd_med = np.median(results_nom[(alpha, 'SGD')])
    print(f"  alpha={alpha}:")
    for m in ['GL', 'Caputo', 'RL']:
        med = np.median(results_nom[(alpha, m)])
        print(f"    {m:8s}: {med:.1f} (ratio {med/sgd_med:.3f})")
