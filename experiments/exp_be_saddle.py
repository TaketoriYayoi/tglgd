"""
Exp B: Synthetic saddle escape -- theory vs experiment spectral radius
Exp E: alpha sweep for saddle escape speed (Conjecture validation)

Loss: L(theta) = theta_1^2 - theta_2^2, saddle at origin, lambda_min = -2.
Linearization is exact here (quadratic loss).
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from itertools import product

# ── GL weights ────────────────────────────────────────────────────────────────

def gl_weights(alpha, M):
    """Return w_0, ..., w_M as a numpy array."""
    w = np.zeros(M + 1)
    w[0] = 1.0
    for k in range(1, M + 1):
        w[k] = w[k-1] * (k - 1 - alpha) / k
    return w

# ── Theoretical spectral radius via companion matrix ──────────────────────────

def spectral_radius_theory(alpha, M, eta, lam_min):
    """Spectral radius of A_TGLGD from the companion matrix."""
    w = gl_weights(alpha, M)
    # Companion matrix for the recurrence of size (M+1)
    # xi_{t+1} = (1 - eta*lam_min*w_0)*xi_t
    #           - eta*lam_min * sum_{k=1}^M w_k * xi_{t-k}
    # Since lam_min < 0: -eta*lam_min = eta*|lam_min|
    n = M + 1
    A = np.zeros((n, n))
    # First row: coefficients of xi_t, xi_{t-1}, ..., xi_{t-M}
    A[0, 0] = 1.0 - eta * lam_min * w[0]  # = 1 + eta*|lam_min|
    for k in range(1, M + 1):
        A[0, k] = -eta * lam_min * w[k]   # = eta*|lam_min|*|w_k| (w_k<0)
    # Shift rows
    for i in range(1, n):
        A[i, i-1] = 1.0
    eigvals = np.linalg.eigvals(A)
    return np.max(np.abs(eigvals))

# SGD spectral radius (simple scalar)
def spectral_radius_sgd(eta, lam_min):
    return 1.0 + eta * abs(lam_min)

# ── TGLGD update on saddle ────────────────────────────────────────────────────

def run_saddle(alpha, M, eta, lam_min, T=500, eps0=1e-4):
    """
    Run TGLGD on the unstable eigendirection of the saddle.
    Returns array of ||xi_t|| for t=0..T.
    """
    w = gl_weights(alpha, M)
    # History: xi_{t}, xi_{t-1}, ..., xi_{t-M}
    # Initialize: xi_0 = eps0, history = eps0 (padding)
    history = np.full(M + 1, eps0)  # history[0] = current, history[k] = k steps ago
    norms = [eps0]
    for _ in range(T):
        # D = sum_{k=0}^M w_k * lam_min * xi_{t-k}
        D = sum(w[k] * lam_min * history[k] for k in range(M + 1))
        xi_new = history[0] - eta * D
        # Shift history
        history = np.roll(history, 1)
        history[0] = xi_new
        norms.append(abs(xi_new))
    return np.array(norms)

def fit_spectral_radius(norms, T_fit_start=100):
    """Fit exponential growth rate from log|xi_t| ~ t*log(rho)."""
    t = np.arange(T_fit_start, len(norms))
    log_norms = np.log(np.clip(norms[T_fit_start:], 1e-300, None))
    if np.any(np.isinf(log_norms)) or len(t) < 2:
        return np.nan
    coeffs = np.polyfit(t, log_norms, 1)
    return np.exp(coeffs[0])  # rho_hat = e^slope

# ── Exp B: theory vs experiment ───────────────────────────────────────────────

def run_exp_B():
    lam_min = -2.0
    eta = 0.05
    T = 800
    alphas = [0.3, 0.5, 0.7, 0.9]
    Ms = [1, 2, 5, 10]

    rho_theory_list = []
    rho_exp_list = []
    labels = []

    for alpha, M in product(alphas, Ms):
        rho_th = spectral_radius_theory(alpha, M, eta, lam_min)
        norms = run_saddle(alpha, M, eta, lam_min, T=T)
        rho_ex = fit_spectral_radius(norms, T_fit_start=T//2)
        rho_theory_list.append(rho_th)
        rho_exp_list.append(rho_ex)
        labels.append(f"α={alpha},M={M}")

    rho_sgd = spectral_radius_sgd(eta, lam_min)

    # ── Figure B1: theory vs experiment scatter ───────────────────────────────
    fig, ax = plt.subplots(figsize=(5.5, 5))
    colors = cm.plasma(np.linspace(0.1, 0.9, len(alphas)))
    color_map = {a: c for a, c in zip(alphas, colors)}

    for i, (alpha, M) in enumerate(product(alphas, Ms)):
        ax.scatter(rho_theory_list[i], rho_exp_list[i],
                   color=color_map[alpha], s=60, zorder=3,
                   label=f'α={alpha}' if M == Ms[0] else '')

    # Diagonal
    all_rho = [r for r in rho_theory_list + rho_exp_list if not np.isnan(r)]
    lo, hi = min(all_rho) * 0.98, max(all_rho) * 1.02
    ax.plot([lo, hi], [lo, hi], 'k--', lw=1, label='y = x')
    ax.axvline(rho_sgd, color='gray', lw=0.8, linestyle=':', label=f'ρ_SGD={rho_sgd:.3f}')
    ax.axhline(rho_sgd, color='gray', lw=0.8, linestyle=':')

    ax.set_xlabel('Theoretical spectral radius $\\rho_{\\mathrm{theory}}$', fontsize=11)
    ax.set_ylabel('Empirical spectral radius $\\hat{\\rho}$', fontsize=11)
    ax.set_title('Exp B: Theory vs.\ Experiment (Saddle Escape)', fontsize=11)
    ax.legend(fontsize=8, ncol=2)
    ax.set_aspect('equal')
    plt.tight_layout()
    plt.savefig('experiments/figB1_theory_vs_experiment.png', dpi=150)
    plt.close()
    print("Saved figB1_theory_vs_experiment")

    # Print table
    print(f"\n{'alpha':>6} {'M':>4} {'rho_theory':>12} {'rho_exp':>10} {'g_theory':>10} {'g<1?':>6}")
    print("-" * 55)
    for i, (alpha, M) in enumerate(product(alphas, Ms)):
        g = rho_theory_list[i] / rho_sgd
        print(f"{alpha:>6.1f} {M:>4d} {rho_theory_list[i]:>12.6f} "
              f"{rho_exp_list[i]:>10.6f} {g:>10.6f} {'Yes' if g<1 else 'No ':>6}")

    # ── Figure B2: norm growth curves for M=5 ────────────────────────────────
    fig, ax = plt.subplots(figsize=(6, 4))
    M_plot = 5
    norms_sgd = run_saddle(1.0, 0, eta, lam_min, T=T)  # SGD = M=0

    for alpha, color in zip(alphas, colors):
        norms = run_saddle(alpha, M_plot, eta, lam_min, T=T)
        ax.semilogy(norms, color=color, label=f'TGLGD α={alpha}')
    ax.semilogy(norms_sgd, 'k-', lw=2, label='SGD')

    ax.set_xlabel('Step $t$', fontsize=11)
    ax.set_ylabel('$\\|\\xi_t\\|$ (log scale)', fontsize=11)
    ax.set_title(f'Exp B: Saddle escape trajectories ($M={M_plot}$)', fontsize=11)
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig('experiments/figB2_escape_trajectories.png', dpi=150)
    plt.close()
    print("Saved figB2_escape_trajectories")

    return rho_sgd

# ── Exp E: alpha sweep for escape speed ───────────────────────────────────────

def run_exp_E(rho_sgd):
    lam_min = -2.0
    eta = 0.05
    T = 1000
    threshold = 1.0  # escape when ||xi_t|| >= threshold
    eps0 = 1e-4
    Ms = [1, 5, 10]
    alphas_sweep = np.linspace(0.05, 0.95, 40)

    fig, axes = plt.subplots(1, len(Ms), figsize=(13, 4), sharey=False)

    for ax, M in zip(axes, Ms):
        escape_steps = []
        rho_theory_vals = []
        for alpha in alphas_sweep:
            norms = run_saddle(alpha, M, eta, lam_min, T=T, eps0=eps0)
            # Steps to reach threshold
            idx = np.where(norms >= threshold)[0]
            escape_steps.append(idx[0] if len(idx) > 0 else T + 1)
            rho_theory_vals.append(spectral_radius_theory(alpha, M, eta, lam_min))

        escape_steps = np.array(escape_steps, dtype=float)
        rho_theory_vals = np.array(rho_theory_vals)

        # SGD baseline
        norms_sgd = run_saddle(1.0, 0, eta, lam_min, T=T, eps0=eps0)
        idx_sgd = np.where(norms_sgd >= threshold)[0]
        sgd_steps = idx_sgd[0] if len(idx_sgd) > 0 else T + 1

        ax2 = ax.twinx()
        ax.plot(alphas_sweep, escape_steps, 'b-o', ms=3, label='Escape steps')
        ax.axhline(sgd_steps, color='k', linestyle='--', lw=1.2, label='SGD baseline')
        ax2.plot(alphas_sweep, rho_theory_vals / rho_sgd, 'r--', lw=1.5,
                 label='$g = \\rho_{\\mathrm{TGLGD}}/\\rho_{\\mathrm{SGD}}$')
        ax2.axhline(1.0, color='gray', linestyle=':', lw=1)

        ax.set_xlabel('$\\alpha$', fontsize=11)
        ax.set_ylabel('Steps to escape', fontsize=10, color='b')
        ax2.set_ylabel('$g(\\alpha, M)$', fontsize=10, color='r')
        ax.set_title(f'$M={M}$', fontsize=11)
        ax.tick_params(axis='y', colors='b')
        ax2.tick_params(axis='y', colors='r')

        lines1, labs1 = ax.get_legend_handles_labels()
        lines2, labs2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labs1 + labs2, fontsize=7, loc='upper right')

    fig.suptitle('Exp E: $\\alpha$ sweep — escape steps vs theoretical $g(\\alpha, M)$',
                 fontsize=12)
    plt.tight_layout()
    plt.savefig('experiments/figE1_alpha_sweep.png', dpi=150)
    plt.close()
    print("Saved figE1_alpha_sweep")

# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    rho_sgd = run_exp_B()
    run_exp_E(rho_sgd)
    print("\nAll Exp B and E figures saved to experiments/")
