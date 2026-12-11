"""
Exp A: GL Weight Theoretical Properties
- Log-log plot of |w_k| vs k with theoretical upper bound alpha * k^{-alpha-1}
- S_M vs M curves for various alpha, with M_sat markers
- M_sat(alpha, eps) heatmap
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy.special import gamma
from math import ceil

plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'legend.fontsize': 10,
    'figure.dpi': 150,
})

# ── GL weights ────────────────────────────────────────────────────────────────

def gl_weights(alpha, M):
    """Compute GL weights w_0, ..., w_M via stable recurrence."""
    w = np.zeros(M + 1)
    w[0] = 1.0
    for k in range(1, M + 1):
        w[k] = w[k-1] * (1.0 - (1.0 + alpha) / k)
    return w

def S_M(alpha, M):
    w = gl_weights(alpha, M)
    return np.sum(np.abs(w))

def M_sat(alpha, eps):
    """Smallest M such that S_M >= 2 - eps, via brute-force search up to 10^5."""
    target = 2.0 - eps
    w0 = 1.0
    s = w0
    w_prev = w0
    for k in range(1, 100001):
        w_k = w_prev * (1.0 - (1.0 + alpha) / k)
        s += abs(w_k)
        w_prev = w_k
        if s >= target:
            return k
    return 100001  # did not converge within budget


# ── Figure 1: |w_k| log-log + theoretical bound ───────────────────────────────

fig1, ax1 = plt.subplots(figsize=(6, 4.5))

alphas_plot = [0.1, 0.3, 0.5, 0.7, 0.9]
colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(alphas_plot)))
K = 200
ks = np.arange(1, K + 1)

for alpha, col in zip(alphas_plot, colors):
    w = gl_weights(alpha, K)
    abs_w = np.abs(w[1:])  # k=1..K
    bound = alpha * ks ** (-alpha - 1)
    ax1.plot(ks, abs_w,   color=col, lw=1.5, label=f'$\\alpha={alpha}$')
    ax1.plot(ks, bound,   color=col, lw=1.0, ls='--', alpha=0.6)

# Dummy lines for legend
ax1.plot([], [], 'k-',  lw=1.5, label='$|w_k^{(\\alpha)}|$ (exact)')
ax1.plot([], [], 'k--', lw=1.0, alpha=0.7, label='$\\alpha k^{-\\alpha-1}$ (bound)')

ax1.set_xscale('log')
ax1.set_yscale('log')
ax1.set_xlabel('$k$')
ax1.set_ylabel('$|w_k^{(\\alpha)}|$')
ax1.set_title('GL weight decay vs theoretical upper bound (Lemma 1)')
ax1.legend(ncol=2, fontsize=9)
ax1.grid(True, which='both', alpha=0.3)
fig1.tight_layout()
fig1.savefig('C:/Users/LENOVO/Desktop/n/experiments/figA1_weight_decay.pdf')
fig1.savefig('C:/Users/LENOVO/Desktop/n/experiments/figA1_weight_decay.png')
print("Saved figA1_weight_decay")


# ── Figure 2: S_M vs M, M_sat markers ─────────────────────────────────────────

fig2, ax2 = plt.subplots(figsize=(6, 4.5))

M_max = 500
Ms = np.arange(0, M_max + 1)
eps_target = 0.1  # M_sat defined as S_M >= 2 - 0.1

for alpha, col in zip(alphas_plot, colors):
    w = gl_weights(alpha, M_max)
    SM_vals = np.cumsum(np.abs(w))  # S_0, S_1, ..., S_{M_max}
    ax2.plot(Ms, SM_vals, color=col, lw=1.8, label=f'$\\alpha={alpha}$')
    # Mark M_sat
    msat = M_sat(alpha, eps_target)
    if msat <= M_max:
        ax2.axvline(msat, color=col, lw=0.8, ls=':')
        ax2.scatter([msat], [2 - eps_target], color=col, s=40, zorder=5)

ax2.axhline(2.0, color='black', lw=1.0, ls='--', label='$S_\\infty = 2$')
ax2.axhline(2 - eps_target, color='gray', lw=0.8, ls=':', label=f'$2-\\varepsilon={2-eps_target}$')
ax2.set_xlabel('$M$')
ax2.set_ylabel('$S_M^{(\\alpha)}$')
ax2.set_title('Partial weight sum $S_M^{(\\alpha)} \\nearrow 2$ (Lemma 2)')
ax2.legend(fontsize=9)
ax2.set_xlim(0, M_max)
ax2.set_ylim(0.9, 2.05)
ax2.grid(True, alpha=0.3)
fig2.tight_layout()
fig2.savefig('C:/Users/LENOVO/Desktop/n/experiments/figA2_SM_convergence.pdf')
fig2.savefig('C:/Users/LENOVO/Desktop/n/experiments/figA2_SM_convergence.png')
print("Saved figA2_SM_convergence")


# ── Figure 3: M_sat(alpha, eps) heatmap ───────────────────────────────────────

alpha_grid = np.linspace(0.05, 0.95, 40)
eps_grid   = np.array([0.01, 0.05, 0.1, 0.2, 0.3, 0.5])

Msat_matrix = np.zeros((len(alpha_grid), len(eps_grid)))
for i, a in enumerate(alpha_grid):
    for j, e in enumerate(eps_grid):
        Msat_matrix[i, j] = M_sat(a, e)

# Cap for display
Msat_display = np.minimum(Msat_matrix, 5000)

fig3, ax3 = plt.subplots(figsize=(7, 5))
im = ax3.imshow(
    Msat_display.T,
    origin='lower',
    aspect='auto',
    extent=[alpha_grid[0], alpha_grid[-1], 0, len(eps_grid)],
    cmap='plasma',
    norm=mcolors.LogNorm(vmin=1, vmax=5000),
)
ax3.set_yticks(np.arange(len(eps_grid)) + 0.5)
ax3.set_yticklabels([f'$\\varepsilon={e}$' for e in eps_grid])
ax3.set_xlabel('$\\alpha$')
ax3.set_title('$M_{\\mathrm{sat}}(\\alpha;\\varepsilon)$ — required window size (capped at 5000)')
cbar = fig3.colorbar(im, ax=ax3)
cbar.set_label('$M_{\\mathrm{sat}}$')

# Annotate theoretical upper bound contour: eps^{-1/alpha}
for j, e in enumerate(eps_grid):
    theory = e ** (-1.0 / alpha_grid)
    theory_clipped = np.minimum(theory, 5000)
    # map M to color-axis pixel: log scale, so just overlay as line
    # We need to convert M values to the image y-coordinate (0..len(eps_grid))
    # but this is a single eps row; just annotate with text instead
    pass  # heatmap is sufficient; theory bound shown analytically in paper

fig3.tight_layout()
fig3.savefig('C:/Users/LENOVO/Desktop/n/experiments/figA3_Msat_heatmap.pdf')
fig3.savefig('C:/Users/LENOVO/Desktop/n/experiments/figA3_Msat_heatmap.png')
print("Saved figA3_Msat_heatmap")


# ── Print numerical M_sat table ───────────────────────────────────────────────

print("\nM_sat numerical table (eps=0.1):")
print(f"{'alpha':>8} | {'M_sat (exact)':>14} | {'ceil(eps^{-1/alpha})':>20}")
print("-" * 48)
for a in [0.9, 0.7, 0.5, 0.3, 0.1]:
    ms = M_sat(a, 0.1)
    theory = ceil(0.1 ** (-1.0 / a))
    print(f"{a:>8.1f} | {ms:>14d} | {theory:>20d}")

print("\nAll figures saved to experiments/")
