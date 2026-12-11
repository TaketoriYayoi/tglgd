"""
Exp C: Empirical Validation of Assumptions A5 and A6
Two test beds:
  1. Quadratic: L(theta) = 0.5 * theta^T H theta, random PSD H (condition numbers 2, 10, 100)
  2. 2-layer Tanh MLP on MNIST (CPU, ~5-10 min)

Measures along full training trajectory:
  rho_hat_t = sum_{k=1}^M |w_k| <grad_{t-k}, grad_t> / ||grad_t||^2
  kappa_hat_t = max_{s<=t} ||grad_s||^2 / ||grad_t||^2

Reports: time series, histograms, 95th percentiles -> empirical rho_max, kappa_0
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import os

OUT = "experiments"
os.makedirs(OUT, exist_ok=True)

# ── GL weights ────────────────────────────────────────────────────────────────

def gl_weights(alpha, M):
    w = np.zeros(M + 1)
    w[0] = 1.0
    for k in range(1, M + 1):
        w[k] = w[k-1] * (k - 1 - alpha) / k
    return w  # w[0]=1, w[k]<0 for k>=1, alpha in (0,1)

# ── Assumption statistics ─────────────────────────────────────────────────────

def compute_assumption_stats(grad_history, w, current_grad):
    """
    grad_history: list of past gradients [g_{t-M}, ..., g_{t-1}], each shape (d,)
    current_grad: g_t, shape (d,)
    w: GL weights array of length M+1
    Returns rho_hat_t, kappa_hat_t (relative to running max passed externally)
    """
    M = len(w) - 1
    norm_sq = np.dot(current_grad, current_grad)
    if norm_sq < 1e-30:
        return 0.0

    rho_num = 0.0
    for k in range(1, M + 1):
        if k <= len(grad_history):
            g_past = grad_history[-k]  # g_{t-k}
            rho_num += abs(w[k]) * np.dot(g_past, current_grad)

    rho_hat = rho_num / norm_sq
    return rho_hat

# ══════════════════════════════════════════════════════════════════════════════
# TEST BED 1: Quadratic loss
# ══════════════════════════════════════════════════════════════════════════════

def run_quadratic(kappa_H, d=50, T=2000, alpha=0.7, M=5, eta=0.01, seed=42):
    """
    L(theta) = 0.5 * theta^T H theta
    H is PSD with condition number kappa_H
    grad = H theta (exact)
    """
    rng = np.random.default_rng(seed)

    # Build H with prescribed condition number
    eigvals = np.concatenate([
        np.array([1.0, float(kappa_H)]),
        rng.uniform(1.0, float(kappa_H), d - 2)
    ])
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    H = Q @ np.diag(eigvals) @ Q.T

    w = gl_weights(alpha, M)
    theta = rng.standard_normal(d) * 0.1

    grad_history = []   # stores past gradients (most recent last)
    rho_hats = []
    kappa_hats = []
    grad_norms_sq = []
    running_max = 0.0

    for t in range(T):
        g = H @ theta  # exact gradient
        g_norm_sq = float(np.dot(g, g))
        grad_norms_sq.append(g_norm_sq)
        running_max = max(running_max, g_norm_sq)

        kappa_hat = running_max / g_norm_sq if g_norm_sq > 1e-30 else 1.0
        kappa_hats.append(kappa_hat)

        if len(grad_history) >= 1:
            rho_hat = compute_assumption_stats(grad_history, w, g)
        else:
            rho_hat = 0.0
        rho_hats.append(rho_hat)

        # TGLGD update
        D = w[0] * g
        for k in range(1, M + 1):
            if k <= len(grad_history):
                D = D + w[k] * grad_history[-k]
        theta = theta - eta * D

        grad_history.append(g.copy())
        if len(grad_history) > M:
            grad_history.pop(0)

    return np.array(rho_hats), np.array(kappa_hats), np.array(grad_norms_sq)


# ══════════════════════════════════════════════════════════════════════════════
# TEST BED 2: 2-layer Tanh MLP on MNIST
# ══════════════════════════════════════════════════════════════════════════════

class TanhMLP(nn.Module):
    def __init__(self, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 10)
        )

    def forward(self, x):
        return self.net(x)


def get_flat_grad(model):
    grads = []
    for p in model.parameters():
        if p.grad is not None:
            grads.append(p.grad.detach().cpu().numpy().ravel())
    return np.concatenate(grads) if grads else np.zeros(1)


def run_mlp_mnist(alpha=0.7, M=5, eta=0.05, epochs=5, batch_size=256, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_data = datasets.MNIST(
        root='data', train=True, download=True, transform=transform
    )
    loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)

    model = TanhMLP(hidden=256)
    criterion = nn.CrossEntropyLoss()

    w = gl_weights(alpha, M)
    grad_history = []
    rho_hats = []
    kappa_hats = []
    grad_norms_sq = []
    running_max = 0.0

    # Flatten parameter list for TGLGD
    params = list(model.parameters())

    step = 0
    for epoch in range(epochs):
        for x_batch, y_batch in loader:
            model.zero_grad()
            loss = criterion(model(x_batch), y_batch)
            loss.backward()

            g = get_flat_grad(model)
            g_norm_sq = float(np.dot(g, g))
            grad_norms_sq.append(g_norm_sq)
            running_max = max(running_max, g_norm_sq)

            kappa_hat = running_max / g_norm_sq if g_norm_sq > 1e-30 else 1.0
            kappa_hats.append(kappa_hat)

            if len(grad_history) >= 1:
                rho_hat = compute_assumption_stats(grad_history, w, g)
            else:
                rho_hat = 0.0
            rho_hats.append(rho_hat)

            # TGLGD parameter update
            # D_flat = sum_k w_k * grad_{t-k}
            D_flat = w[0] * g
            for k in range(1, M + 1):
                if k <= len(grad_history):
                    D_flat = D_flat + w[k] * grad_history[-k]

            # Apply update to model parameters
            offset = 0
            with torch.no_grad():
                for p in params:
                    n = p.numel()
                    p -= eta * torch.tensor(
                        D_flat[offset:offset+n].reshape(p.shape),
                        dtype=p.dtype
                    )
                    offset += n

            grad_history.append(g.copy())
            if len(grad_history) > M:
                grad_history.pop(0)

            step += 1

        print(f"  Epoch {epoch+1}/{epochs}, step {step}, "
              f"loss={loss.item():.4f}, "
              f"rho_95p={np.percentile(rho_hats, 95):.4f}, rho_max={np.max(rho_hats):.4f}, "
              f"kappa_95p={np.percentile(kappa_hats, 95):.2f}, kappa_max={np.max(kappa_hats):.2f}")

    return (np.array(rho_hats), np.array(kappa_hats),
            np.array(grad_norms_sq))


# ══════════════════════════════════════════════════════════════════════════════
# PLOTTING
# ══════════════════════════════════════════════════════════════════════════════

def _is_deterministic(label):
    return 'quadratic' in label.lower() or 'quad' in label.lower()


def plot_quadratic_results(results_dict):
    """results_dict: {kappa_H: (rho_hats, kappa_hats, grad_norms_sq)}

    figC1: two rows.
      Row 0: rho_hat time series (linear y-axis, both scale well).
      Row 1: kappa_hat time series on log y-axis (explodes to 1e26 as gradients
             vanish -- this is mathematically expected, not a code error; see
             A6-finite-horizon remark in paper).
    """
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    cond_numbers = sorted(results_dict.keys())

    for col, kH in enumerate(cond_numbers):
        rho_h, kappa_h, gnorms = results_dict[kH]
        T = len(rho_h)
        ts = np.arange(T)

        # ── Row 0: rho_hat (linear, bounded) ──────────────────────────────
        ax = axes[0, col]
        ax.plot(ts, rho_h, color='steelblue', lw=0.8, alpha=0.7,
                label=r'$\hat\rho_t$')
        r95 = np.percentile(rho_h, 95)
        ax.axhline(r95, color='steelblue', ls='--', lw=1.2,
                   label=f'95th pct = {r95:.3f}')
        ax.axhline(1.0, color='black', ls=':', lw=0.8, label='A5 boundary = 1')
        ax.set_title(f'$\\hat{{\\rho}}_t$, cond(H)={kH}', fontsize=10)
        ax.set_xlabel('Step $t$')
        ax.set_ylabel(r'$\hat\rho_t$')
        ax.set_ylim(-0.05, 1.15)
        ax.legend(fontsize=7)

        # ── Row 1: kappa_hat (log scale -- diverges as ||grad||->0) ───────
        ax2 = axes[1, col]
        kappa_pos = np.clip(kappa_h, 1.0, None)
        ax2.semilogy(ts, kappa_pos, color='tomato', lw=0.8, alpha=0.7,
                     label=r'$\hat\kappa_t$')
        k95 = np.percentile(kappa_h, 95)
        ax2.axhline(max(k95, 1.0), color='tomato', ls='--', lw=1.2,
                    label=f'95th pct = {k95:.2e}')
        ax2.set_title(
            f'$\\hat{{\\kappa}}_t$ (log), cond(H)={kH}\n'
            r'Diverges as $\|\nabla L\|\to 0$ (expected)',
            fontsize=9
        )
        ax2.set_xlabel('Step $t$')
        ax2.set_ylabel(r'$\hat\kappa_t$ (log scale)')
        ax2.legend(fontsize=7)

    plt.suptitle(
        r'Exp C (Quadratic, $\alpha=0.7$, $M=5$): '
        r'$\hat\rho_t$ bounded (A5 $\checkmark$); '
        r'$\hat\kappa_t$ diverges as gradients vanish (A6 finite-horizon)',
        fontsize=10
    )
    plt.tight_layout()
    path = f"{OUT}/figC1_quadratic_assumptions.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved figC1_quadratic_assumptions")


def plot_alpha_comparison(all_results, label):
    """all_results: {alpha: (rho_hats, kappa_hats, ...)}

    For quadratic results kappa explodes (log scale + annotation).
    For MLP/stochastic results kappa is well-behaved (linear scale).
    """
    det = _is_deterministic(label)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(all_results)))

    for (alpha, res), c in zip(sorted(all_results.items()), colors):
        rho_h, kappa_h = res[0], res[1]
        r95 = np.percentile(rho_h, 95)
        k95 = np.percentile(kappa_h, 95)

        # ── left: rho_hat histogram ────────────────────────────────────────
        # In deterministic quadratic, rho_hat converges to a fixed point
        # (Dirac-delta-like). Use narrower bins and annotate.
        ax0 = axes[0]
        vals_rho = rho_h[np.isfinite(rho_h)]
        ax0.hist(vals_rho, bins=60, alpha=0.55, color=c, density=True,
                 label=fr'$\alpha={alpha}$, 95p={r95:.3f}')
        ax0.axvline(r95, color=c, ls='--', lw=1.0, alpha=0.8)

        # ── right: kappa_hat ───────────────────────────────────────────────
        ax1 = axes[1]
        if det:
            # Use log-scale histogram; clip to [1, 1e30] to avoid -inf in log
            vals_k = np.clip(kappa_h, 1.0, 1e30)
            log_k = np.log10(vals_k)
            ax1.hist(log_k, bins=60, alpha=0.55, color=c, density=True,
                     label=fr'$\alpha={alpha}$, 95p={k95:.2e}')
            ax1.axvline(np.log10(max(k95, 1.0)), color=c, ls='--', lw=1.0,
                        alpha=0.8)
        else:
            ax1.hist(kappa_h, bins=60, alpha=0.55, color=c, density=True,
                     label=fr'$\alpha={alpha}$, 95p={k95:.2f}')
            ax1.axvline(k95, color=c, ls='--', lw=1.0, alpha=0.8)

    # ── left axis labels ───────────────────────────────────────────────────
    axes[0].set_xlabel(r'$\hat\rho_t$')
    axes[0].set_ylabel('Density')
    axes[0].set_title(
        r'Distribution of $\hat\rho_t$' + ('\n(narrow = asymptotic regime)' if det else '')
    )
    axes[0].axvline(1.0, color='black', ls=':', lw=0.9, label='A5 boundary')
    axes[0].legend(fontsize=8)

    # ── right axis labels ──────────────────────────────────────────────────
    if det:
        axes[1].set_xlabel(r'$\log_{10}\,\hat\kappa_t$')
        axes[1].set_title(
            r'Distribution of $\hat\kappa_t$ (log$_{10}$ scale)' + '\n'
            r'Diverges as $\|\nabla L\|\to 0$; A6 holds only on finite horizon'
        )
        axes[1].text(0.02, 0.97,
            'Each spike = one $\\alpha$-value\n'
            '(deterministic gradient → fixed ratio)',
            transform=axes[1].transAxes, fontsize=7,
            va='top', ha='left',
            bbox=dict(boxstyle='round,pad=0.3', fc='lightyellow', alpha=0.8))
    else:
        axes[1].set_xlabel(r'$\hat\kappa_t$')
        axes[1].set_title(
            r'Distribution of $\hat\kappa_t$' + '\n(bounded by stochastic noise floor)'
        )
    axes[1].set_ylabel('Density')
    axes[1].legend(fontsize=8)

    plt.suptitle(f'Exp C ({label}): A5/A6 empirical constants across α (M=5)',
                 fontsize=11)
    plt.tight_layout()
    tag = label.lower().replace(' ', '_')
    path = f"{OUT}/figC2_{tag}_alpha_comparison.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved figC2_{tag}_alpha_comparison")


def print_summary_table(results_dict, label):
    print(f"\n{'='*65}")
    print(f"  {label}: 95th-percentile summary (M=5)")
    print(f"{'='*65}")
    print(f"  {'alpha':>6} | {'rho_max (95p)':>14} | {'kappa_0 (95p)':>14} | A5 ok? | A6 ok?")
    print(f"  {'-'*6}-+-{'-'*14}-+-{'-'*14}-+--------+-------")
    for alpha in sorted(results_dict.keys()):
        rho_h, kappa_h = results_dict[alpha][:2]
        r95 = np.percentile(rho_h, 95)
        k95 = np.percentile(kappa_h, 95)
        a5 = "Yes" if r95 < 1.0 else "NO"
        a6 = "Yes" if k95 < 100 else "CHECK"
        print(f"  {alpha:>6.1f} | {r95:>14.4f} | {k95:>14.2f} | {a5:^6}  | {a6:^7}")
    print()


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # ── Part 1: Quadratic ──────────────────────────────────────────────────
    print("Running Exp C Part 1: Quadratic loss...")
    quad_results = {}
    for kH in [2, 10, 100]:
        print(f"  cond(H) = {kH}")
        quad_results[kH] = run_quadratic(kH, d=50, T=2000, alpha=0.7, M=5)

    plot_quadratic_results(quad_results)

    # Summary across alpha values (fixed cond=10)
    quad_alpha_results = {}
    for alpha in [0.3, 0.5, 0.7, 0.9]:
        quad_alpha_results[alpha] = run_quadratic(10, d=50, T=2000, alpha=alpha, M=5)

    plot_alpha_comparison(quad_alpha_results, "Quadratic cond10")
    print_summary_table(quad_alpha_results, "Quadratic (cond=10)")

    # ── Part 2: MLP on MNIST ───────────────────────────────────────────────
    print("\nRunning Exp C Part 2: MLP on MNIST...")
    mlp_alpha_results = {}
    for alpha in [0.3, 0.5, 0.7, 0.9]:
        print(f"\n  alpha = {alpha}")
        mlp_alpha_results[alpha] = run_mlp_mnist(
            alpha=alpha, M=5, eta=0.05, epochs=5, batch_size=256
        )

    plot_alpha_comparison(mlp_alpha_results, "MLP MNIST")
    print_summary_table(mlp_alpha_results, "MLP MNIST")

    # ── Final combined summary figure (rho_hat only) ──────────────────────
    # Note: quadratic row may show near-Dirac distributions (asymptotic regime,
    # not a code error). We use narrow bins and annotate the 95th percentile.
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
    alphas = [0.3, 0.5, 0.7, 0.9]
    colors = ['#2166ac', '#4dac26', '#d01c8b', '#f1a340']

    for row, (label_str, res_dict, is_det) in enumerate([
        ("Quadratic (cond=10)", quad_alpha_results, True),
        ("MLP MNIST",           mlp_alpha_results,  False)
    ]):
        for col, (alpha, c) in enumerate(zip(alphas, colors)):
            rho_h = res_dict[alpha][0]
            ax = axes[row, col]
            r95 = np.percentile(rho_h, 95)

            vals = rho_h[np.isfinite(rho_h)]
            vmin, vmax = vals.min(), vals.max()
            span = vmax - vmin

            if span < 1e-6:
                # Effectively a point mass (deterministic asymptotic regime)
                ax.axvline(vmin, color=c, lw=2.5, label=f'value≈{vmin:.4f}')
                ax.set_xlim(max(0, vmin - 0.1), min(1.5, vmin + 0.1))
                ax.text(0.5, 0.6,
                    'Near-Dirac:\nDeterministic\nasymptotic regime',
                    transform=ax.transAxes, fontsize=7, ha='center',
                    bbox=dict(boxstyle='round,pad=0.3', fc='lightyellow', alpha=0.85))
            else:
                ax.hist(vals, bins=60, color=c, alpha=0.75, density=True)
                ax.axvline(r95, color='black', ls='--', lw=1.5)

            ax.axvline(1.0, color='gray', ls=':', lw=0.9, label='A5 boundary')
            ax.set_xlim(left=max(ax.get_xlim()[0], -0.05))
            ax.set_xlabel(r'$\hat\rho_t$', fontsize=9)
            ax.set_title(
                f'{label_str}\n' + r'$\alpha=' + f'{alpha}$, 95p={r95:.3f}',
                fontsize=8
            )
            ax.legend(fontsize=6, loc='upper left')
            if col == 0:
                ax.set_ylabel('Density')

        # Row annotation
        row_label = ('Deterministic quadratic\n(near-Dirac = asymptotic convergence regime)'
                     if is_det else 'Stochastic (MNIST mini-batch)')
        axes[row, 0].annotate(
            row_label, xy=(-0.35, 0.5), xycoords='axes fraction',
            fontsize=8, rotation=90, va='center', ha='center',
            color='dimgray'
        )

    plt.suptitle(
        r'Exp C: Empirical $\hat\rho_t$ — A5 holds iff 95th pct $< 1$ (dashed line).'
        '\nQuadratic: near-Dirac due to deterministic convergence (not a code error).',
        fontsize=10
    )
    plt.tight_layout()
    path = f"{OUT}/figC3_combined_rho_histograms.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved figC3_combined_rho_histograms")

    print("\nExp C complete.")
